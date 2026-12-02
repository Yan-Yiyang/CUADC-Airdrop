"""SITL 飞控参数账本与操作手启动步骤。"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

from airdrop import Config, TelemetryBroker
from airdrop.telemetry._operations import get_operation_gate

from .sitl_geometry import TAKEOFF_ALT_M

LOGGER = logging.getLogger("sitl_recon")
PARAM_RPC_TIMEOUT_S = 15.0


def _write_param(thread: Any, name: str, value: int, *, recovery: bool = False) -> None:
    """在 MAVSDK 命令线程上写入单条飞控整数参数（同步等待结果）。"""

    def _write() -> None:
        thread.require_drone().param.set_param_int(name, value)

    get_operation_gate(thread).run(
        thread.submit,
        _write,
        timeout=PARAM_RPC_TIMEOUT_S,
        label=f"写飞控参数 {name}",
        mutating=True,
        recovery=recovery,
    )


def read_param(thread: Any, name: str) -> int:
    """在 MAVSDK 命令线程上读取单条飞控整数参数。"""

    def _read() -> int:
        return int(thread.require_drone().param.get_param_int(name))

    return get_operation_gate(thread).run(
        thread.submit,
        _read,
        timeout=PARAM_RPC_TIMEOUT_S,
        label=f"读飞控参数 {name}",
        mutating=False,
    )


def zero_test_params(
    thread: Any,
    names: tuple[str, ...] = ("NAV_DLL_ACT", "NAV_RCL_ACT"),
    *,
    ledger: dict[str, int],
) -> dict[str, int]:
    """将 SITL 仿真所需的 failsafe 参数临时置 0，返回原值账本供收尾还原。

    * ``NAV_DLL_ACT``：SITL 无人值守时避免数据链超时触发 failsafe 接管；
    * ``NAV_RCL_ACT``：SITL 无遥控器输入，避免 RC 丢失默认触发返航。

    起飞/降落项必需检查（``MIS_TKO_LAND_REQ``）在仿真机型配置中固定为 0，
    不在此处动态修改。
    """
    for name in names:
        value = read_param(thread, name)
        ledger.setdefault(name, value)
        _write_param(thread, name, 0)
    return ledger


def restore_params(thread: Any, values: dict[str, int]) -> None:
    """还原全部测试参数；单项失败不阻断其它恢复，并在最后报告失败。"""
    failures: list[tuple[str, int, Exception]] = []
    for name, value in values.items():
        try:
            _write_param(thread, name, value, recovery=True)
            LOGGER.info("飞控参数 %s 已还原为 %s", name, value)
        except Exception as exc:  # noqa: BLE001 - 尽量恢复其它参数，再汇总失败
            failures.append((name, value, exc))
            LOGGER.warning("还原飞控参数 %s 失败，原值 %s 仍在账本中", name, value)
    if failures:
        names = ", ".join(name for name, _value, _exc in failures)
        raise RuntimeError(f"恢复 SITL 参数失败：{names}") from failures[0][2]


def start_status_text_logger(thread: Any) -> None:
    """订阅 PX4 的 STATUSTEXT 状态文本并写入日志，不下发任何控制指令。"""

    def _start() -> None:
        drone = thread.require_drone()
        drone.telemetry.subscribe_status_text(
            lambda message, _ud=None: LOGGER.info("PX4: %s", message.text)
        )

    thread.submit(_start).result(timeout=10.0)


def takeoff_items(config: Config) -> tuple[Any, ...]:
    """构造只含起飞项的任务：位置取侦查航线首点、高度取 :data:`TAKEOFF_ALT_M`。"""
    from airdrop import MissionItem, build_recon_mission

    first = next((item for item in build_recon_mission(config) if item.is_positional), None)
    if first is None:
        raise ValueError("SITL 起飞需要侦查计划中至少一个有位置的任务项")
    # PX4 的 NAV_TAKEOFF 存储和回读忽略 param1/2/3，统一返回 0。
    # 在 SITL 适配层显式构造其规范值，避免无效字段触发严格回读校验。
    item = MissionItem.takeoff(float(first.lat), float(first.lon), TAKEOFF_ALT_M, pitch_deg=0.0)
    return (replace(item, param2=0.0, param3=0.0),)


def operator_takeoff(
    config: Config, controller: Any, thread: Any, broker: TelemetryBroker
) -> int | None:
    """自动执行 SITL 起飞准备：上传单起飞项任务 → 解锁 → 启动 → 等待离地。

    返回 ``None`` 表示已在空中；否则返回对应退出码（4 未解锁 / 5 未进任务模式 / 6 未离地）。
    """
    from airdrop import command_name

    disarm = thread.send_command({"name": "disarm"}, timeout=15.0)
    LOGGER.info("起跑前 disarm：%s", "OK" if disarm.success else f"跳过（{disarm.error}）")
    start_status_text_logger(thread)

    items = takeoff_items(config)
    uploaded = controller.upload_mission(items)
    LOGGER.info("起飞任务已上传：%d 项（首项 %s）", uploaded, command_name(items[0].command))

    arm = thread.send_command({"name": "arm"}, timeout=30.0)
    if not arm.success:
        LOGGER.error("解锁指令被拒：%s（请检查飞控预检提示）", arm.error)
        return 4

    def _is_armed() -> bool:
        return bool(thread.require_drone().telemetry.armed())

    if not wait_for(
        lambda: thread.submit(_is_armed).result(timeout=5.0),
        20.0,
        "解锁生效",
    ):
        LOGGER.error("解锁指令被接受但飞机未处于解锁状态")
        return 4
    LOGGER.info("已解锁")

    controller.start_mission()
    if not wait_for(controller.in_mission_mode, 20.0, "进入任务模式"):
        LOGGER.error("启动后 20s 没进任务模式")
        return 5
    if not wait_for(
        lambda: (
            bool(broker.get_snapshot().in_air)
            or (broker.get_snapshot().relative_altitude_m or 0.0) >= 5.0
        ),
        60.0,
        "起飞",
    ):
        LOGGER.error("60s 内没有起飞")
        return 6
    LOGGER.info("已起飞（SITL 起飞步骤完成）")
    return None


def wait_for(predicate, timeout_s: float, what: str, *, interval_s: float = 0.2) -> bool:
    """轮询等待条件成立；超时返回 False。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if predicate():
                return True
        except Exception:
            LOGGER.debug("%s：查询失败，继续等", what, exc_info=True)
        time.sleep(interval_s)
    return False
