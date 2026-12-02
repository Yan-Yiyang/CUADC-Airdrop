"""任务级飞控控制：mission_raw 上传/回读/启动、hold/rtl、gripper 投放与 NED 原点查询。

本模块将 MAVSDK 的 ``mission_raw`` / ``gripper`` / ``action`` / ``telemetry`` 插件
封装为面向任务状态机的同步动作接口（:class:`MissionController` 协议）。

任务项统一采用 :class:`airdrop.mission.items.MissionItem`（MAVLink 原始指令与参数），
经由 ``mission_raw`` 通道上传与启动，避免高层 ``mission`` 插件改写固定翼降落项。

失败语义：
- 控制失败或命令执行结果未知时抛出 :class:`ControllerError`（超时不证明远端未执行）；
- 查询类方法返回 ``None`` / ``False`` 表示状态已读到但条件尚未满足。

本模块不在导入期读取配置，按需通过 :meth:`DroneController.from_config` 装配，避免
与 :mod:`airdrop.config` 产生循环导入。
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

from mavsdk.plugins.mission_raw import MissionItem as RawMissionItem

from ._mission_sync import mission_raw_transfer_lock
from ._operations import get_operation_gate

if TYPE_CHECKING:  # 仅类型标注：避免 telemetry ↔ config/mission 循环导入
    from ..config import Config, GripperConfig
    from ..mission.items import MissionItem
    from .mavsdk_thread import MavsdkThread

LOGGER = logging.getLogger(__name__)

__all__ = [
    "MISSION_TYPE_MISSION",
    "ControllerError",
    "DroneController",
    "DryRunController",
    "MissionController",
    "NedOrigin",
    "to_raw_item",
]

#: MAVLink ``mission_type``：0 = 普通任务（不使用 fence / rally）。
MISSION_TYPE_MISSION = 0
_GLOBAL_FRAME_EQUIVALENTS = frozenset({0, 5})
_RELATIVE_ALT_FRAME_EQUIVALENTS = frozenset({3, 6})


class ControllerError(RuntimeError):
    """任务级控制失败（未连接、飞控拒绝、上传/回读不一致或超时）。"""


class NedOrigin(NamedTuple):
    """NED 原点（``GPS_GLOBAL_ORIGIN``）。

    字段顺序为 ``(lat_deg, lon_deg, alt_m)``，与 :class:`airdrop.georef.LLARef`
    相反，构造时应显式按关键字传参。
    """

    lat_deg: float
    lon_deg: float
    alt_m: float


def to_raw_item(item: MissionItem, index: int) -> RawMissionItem:
    """将业务任务项转换为 MAVSDK ``mission_raw.MissionItem``（纯函数，离线可测）。

    约定不变量：
    - 仅第 0 项设置 ``current=1``，其余项为 0，以满足飞控校验；
    - ``autocontinue`` 编码为整数 ``0`` / ``1``；
    - ``NAV_LAND`` 未指定的 ``param1``–``param3`` 规范化为 ``0.0`` 以匹配 PX4 存储语义，
      ``param4`` 及其他命令未指定参数保持 ``NaN``。
    """
    from ..mission.items import MAV_CMD_NAV_LAND

    params = [float(item.param1), float(item.param2), float(item.param3), float(item.param4)]
    if int(item.command) == MAV_CMD_NAV_LAND:
        params[:3] = [0.0 if math.isnan(value) else value for value in params[:3]]
    return RawMissionItem(
        seq=int(index),
        frame=int(item.frame),
        command=int(item.command),
        current=1 if index == 0 else 0,
        autocontinue=1 if item.autocontinue else 0,
        param1=params[0],
        param2=params[1],
        param3=params[2],
        param4=params[3],
        x=int(round(float(item.lat) * 1e7)),
        y=int(round(float(item.lon) * 1e7)),
        z=float(item.alt_m),
        mission_type=MISSION_TYPE_MISSION,
    )


def _same_float(expected: float, actual: float, *, tolerance: float = 1e-5) -> bool:
    """比较 float32 传输回读值；未指定的 NaN 参数按 NaN 对等处理。"""
    expected_value = float(expected)
    actual_value = float(actual)
    if math.isnan(expected_value) or math.isnan(actual_value):
        return math.isnan(expected_value) and math.isnan(actual_value)
    return math.isclose(expected_value, actual_value, rel_tol=tolerance, abs_tol=tolerance)


@runtime_checkable
class MissionController(Protocol):
    """任务状态机依赖的控制器协议。

    失败语义同 :class:`DroneController`：命令失败抛出 :class:`ControllerError`，
    查询方法返回当前可观测状态。
    """

    def upload_mission(self, items: Sequence[MissionItem], /) -> int: ...

    def start_mission(self) -> None: ...

    def in_mission_mode(self) -> bool: ...

    def hold(self) -> None: ...

    def rtl(self) -> None: ...

    def gripper_release(self) -> bool: ...

    def request_origin(self) -> NedOrigin | None: ...

    def mission_finished(self) -> bool: ...


class DroneController:
    """MAVSDK 任务级控制器（纯同步阻塞 API，可从任意线程调用）。

    参数
    ----
    thread:
        已连接的 :class:`MavsdkThread`（或提供 ``submit`` / ``require_drone`` 的替身）。
    gripper_instance / gripper_enabled / release_settle_s:
        来自 :class:`~airdrop.config.GripperConfig`；``enabled=False`` 时
        :meth:`gripper_release` 仅记录日志并返回 ``False``。
    timeout:
        单次操作或成组命令的等待预算（秒），包含排队与前序操作收尾等待。
    on_event:
        ``(kind, data)`` 事件回调；回调异常不影响控制流程。
    sleep:
        投放后稳定等待所用的睡眠函数（测试可替换为假时钟）。
    """

    def __init__(
        self,
        thread: "MavsdkThread",
        *,
        gripper_instance: int = 0,
        gripper_enabled: bool = True,
        release_settle_s: float = 0.5,
        timeout: float = 30.0,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._thread = thread
        self._gripper_instance = int(gripper_instance)
        self._gripper_enabled = bool(gripper_enabled)
        self._release_settle_s = max(float(release_settle_s), 0.0)
        self._timeout = float(timeout)
        self._on_event = on_event
        self._sleep = sleep
        # 同一 MAVSDK 线程上的全部控制器及 send_command 共用门控。
        self._gate = get_operation_gate(thread)

    @classmethod
    def from_config(
        cls,
        config: "Config",
        thread: "MavsdkThread",
        *,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> "DroneController":
        """按 :class:`~airdrop.config.Config` 装配控制器实例。"""
        gripper: "GripperConfig" = config.gripper
        return cls(
            thread,
            gripper_instance=gripper.instance,
            gripper_enabled=gripper.enabled,
            release_settle_s=gripper.release_settle_s,
            timeout=timeout,
            on_event=on_event,
            sleep=sleep,
        )

    # ------------------------------------------------------------------
    # mission
    # ------------------------------------------------------------------
    def upload_mission(self, items: Sequence[MissionItem], /) -> int:
        """上传任务并逐项回读校验，返回上传的任务项数量。

        空任务直接拒绝上传；上传后立即经 ``mission_raw.download_mission`` 回读，
        核验序号、命令、坐标系、参数与经纬高一致后才视为成功。
        """
        specs = tuple(items)
        if not specs:
            raise ControllerError("任务项为空，拒绝上传")
        with self._sequence("上传任务"):
            self._run(
                lambda: self._upload(specs),
                "上传任务",
                on_cancel=self._cancel_upload,
            )
            self._verify_upload(specs)
        self._emit(
            "mission_upload",
            {
                "count": len(specs),
                "items": [item.as_dict() for item in specs],
            },
        )
        LOGGER.info("任务已上传并回读校验通过：%d 个任务项", len(specs))
        return len(specs)

    def _upload(self, specs: tuple[MissionItem, ...]) -> None:
        drone = self._thread.require_drone()
        with mission_raw_transfer_lock(drone):
            drone.mission_raw.upload_mission(
                [to_raw_item(item, index) for index, item in enumerate(specs)]
            )

    def _download(self) -> list[RawMissionItem]:
        drone = self._thread.require_drone()
        with mission_raw_transfer_lock(drone):
            return list(drone.mission_raw.download_mission())

    def _cancel_upload(self) -> None:
        drone = self._thread.require_drone()
        cancel = getattr(drone.mission_raw, "cancel_mission_upload", None)
        if callable(cancel):
            cancel()

    def _cancel_download(self) -> None:
        drone = self._thread.require_drone()
        cancel = getattr(drone.mission_raw, "cancel_mission_download", None)
        if callable(cancel):
            cancel()

    def _verify_upload(self, specs: tuple[MissionItem, ...]) -> None:
        """按发送端 raw 编码回读比对；允许 PX4 等价 INT 高度基准帧规范化。"""
        from ..mission.items import command_name  # 惰性导入：避免 telemetry ↔ mission 成环

        stored = self._run(
            self._download,
            "回读任务",
            mutating=False,
            on_cancel=self._cancel_download,
        )
        if len(stored) != len(specs):
            raise ControllerError(
                f"上传后回读：飞控上有 {len(stored)} 项，我们发了 {len(specs)} 项"
            )
        problems: list[str] = []
        for index, (sent, got) in enumerate(zip(specs, stored, strict=True)):
            expected = to_raw_item(sent, index)
            if int(got.seq) != index:
                problems.append(f"第 {index} 项seq不符：发 {index}、回读 {got.seq}")
            if int(got.command) != int(sent.command):
                problems.append(
                    f"第 {index} 项命令 {sent.command}({command_name(sent.command)}) "
                    f"→ 飞控 {got.command}({command_name(got.command)})"
                )
                continue
            expected_frame = int(expected.frame)
            actual_frame = int(got.frame)
            frame_matches = actual_frame == expected_frame
            if sent.is_positional:
                frame_matches = (
                    frame_matches
                    or (
                        expected_frame in _GLOBAL_FRAME_EQUIVALENTS
                        and actual_frame in _GLOBAL_FRAME_EQUIVALENTS
                    )
                    or (
                        expected_frame in _RELATIVE_ALT_FRAME_EQUIVALENTS
                        and actual_frame in _RELATIVE_ALT_FRAME_EQUIVALENTS
                    )
                )
            if not frame_matches:
                problems.append(f"第 {index} 项frame不符：发 {expected_frame}、回读 {actual_frame}")
            if int(got.autocontinue) != int(expected.autocontinue):
                problems.append(
                    f"第 {index} 项autocontinue不符：发 {int(sent.autocontinue)}、"
                    f"回读 {got.autocontinue}"
                )
            if int(got.mission_type) != int(expected.mission_type):
                problems.append(
                    f"第 {index} 项mission_type不符：发 {expected.mission_type}、"
                    f"回读 {got.mission_type}"
                )
            for field_name in ("param1", "param2", "param3", "param4"):
                expected_value = float(getattr(expected, field_name))
                actual = float(getattr(got, field_name))
                if not _same_float(expected_value, actual):
                    problems.append(
                        f"第 {index} 项{field_name}不符：发 {expected_value!r}、回读 {actual!r}"
                    )
            if not sent.is_positional:
                continue
            lat, lon, alt = got.x / 1e7, got.y / 1e7, float(got.z)
            if (
                not math.isfinite(lat)
                or not math.isfinite(lon)
                or not math.isfinite(alt)
                or abs(lat - expected.x / 1e7) > 2e-7
                or abs(lon - expected.y / 1e7) > 2e-7
                or abs(alt - float(expected.z)) > 0.01
            ):
                problems.append(
                    f"第 {index} 项位置不符：发 ({sent.lat:.7f}, {sent.lon:.7f}, {sent.alt_m:.2f})、"
                    f"回读 ({lat:.7f}, {lon:.7f}, {alt:.2f})"
                )
        if problems:
            raise ControllerError("上传后回读不一致：" + "；".join(problems))

    def start_mission(self) -> None:
        """先将当前任务项复位到第 0 项，再经 ``mission_raw.start_mission`` 启动任务。

        在 PX4 上重复启动相同内容的任务时，飞控不会自动清除已完成的任务项锁存；
        显式复位第 0 项可确保重新从首项切入 ``MISSION`` 模式。是否真正进入任务模式
        由调用方通过 :meth:`in_mission_mode` 正向确认。
        """
        with self._sequence("启动任务"):
            self._run(self._rewind, "复位任务项")
            self._run(self._start, "启动任务")
        self._emit("mission_start", {})
        LOGGER.info("任务已启动（已复位到第 0 项）")

    def _rewind(self) -> None:
        drone = self._thread.require_drone()
        drone.mission_raw.set_current_mission_item(0)

    def _start(self) -> None:
        drone = self._thread.require_drone()
        drone.mission_raw.start_mission()

    def in_mission_mode(self) -> bool:
        """根据遥测快照中的 ``flight_mode`` 判断飞控是否处于 ``MISSION`` 模式。"""
        snapshot = self._thread.get_snapshot()
        if snapshot.flight_mode is None:
            raise ControllerError("还没有飞行模式（flight_mode 流未就绪）")
        return snapshot.flight_mode == "MISSION"

    def wait_pending(self, *, timeout: float | None = None) -> None:
        """等待共享命令门控中的在途操作真实返回。"""
        try:
            self._gate.wait_idle(timeout)
        except Exception as exc:
            raise ControllerError(f"等待命令收尾失败：{exc}") from exc

    def mission_finished(self) -> bool:
        """根据遥测快照判断任务是否已完成（``mission_current >= mission_total``）。

        进度由 :class:`~airdrop.telemetry._mission_sync.MissionSync` 基于代数隔离与
        非终态门控写入快照，可兼顾本端上传与操作手经外部地面站上传的航线，避免
        ``mission_raw.is_mission_finished()`` 在未下载外部航线时恒报未完成或误判
        上一条任务的陈旧终态。
        """
        snapshot = self._thread.get_snapshot()
        current, total = snapshot.mission_current, snapshot.mission_total
        if current is None or total is None or int(total) <= 0:
            raise ControllerError("还没有任务进度（mission_raw 进度流未就绪）")
        return int(current) >= int(total)

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------
    def hold(self) -> None:
        """切入原地盘旋模式（固定翼为 LOITER），用于处理等待与中止恢复。"""
        self._run(self._hold, "hold", recovery=True)
        self._emit("hold", {})

    def _hold(self) -> None:
        drone = self._thread.require_drone()
        drone.action.hold()

    def rtl(self) -> None:
        """下发返航指令（``abort_action="rtl"`` 时使用）。"""
        self._run(self._rtl, "返航", recovery=True)
        self._emit("rtl", {})

    def _rtl(self) -> None:
        drone = self._thread.require_drone()
        drone.action.return_to_launch()

    def gripper_release(self) -> bool:
        """下发投放指令，返回是否实际发出了投放动作。

        ``gripper_enabled=False`` 时仅记录日志与事件并返回 ``False``。
        """
        if not self._gripper_enabled:
            LOGGER.warning("gripper 未启用（GripperConfig.enabled=False），本次不投放")
            self._emit("gripper_skipped", {"reason": "disabled"})
            return False
        self._run(self._release, "投放（gripper.release）")
        self._emit("gripper_release", {"instance": self._gripper_instance})
        LOGGER.warning("已发出投放指令（gripper instance=%d）", self._gripper_instance)
        if self._release_settle_s > 0:
            # 留出执行机构动作窗口，降低后续指令被飞控返回 BUSY 的概率。
            self._sleep(self._release_settle_s)
        return True

    def _release(self) -> None:
        drone = self._thread.require_drone()
        drone.gripper.release(self._gripper_instance)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def request_origin(self) -> NedOrigin | None:
        """实时查询 NED 原点（``GPS_GLOBAL_ORIGIN``）；尚未就绪时返回 ``None``。"""
        try:
            origin = self._run(self._query_origin, "查询 NED 原点", mutating=False)
        except ControllerError as exc:
            LOGGER.info("NED 原点尚不可用：%s", exc)
            return None
        return NedOrigin(
            lat_deg=float(origin.latitude_deg),
            lon_deg=float(origin.longitude_deg),
            alt_m=float(origin.altitude_m),
        )

    def _query_origin(self) -> Any:
        drone = self._thread.require_drone()
        return drone.telemetry.get_gps_global_origin()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def _sequence(self, what: str) -> Iterator[None]:
        """成组操作共享同一门控锁与截止时间，防止其他控制器穿插执行。"""
        try:
            with self._gate.transaction(self._timeout, what):
                yield
        except ControllerError:
            raise
        except Exception as exc:
            raise ControllerError(f"{what}：{exc}") from exc

    def _run(
        self,
        factory: Callable[[], Any],
        what: str,
        *,
        mutating: bool = True,
        recovery: bool = False,
        on_cancel: Callable[[], None] | None = None,
    ) -> Any:
        """经共享门控提交同步调用；超时请求本地取消，不代表远端变更已撤销。"""
        try:
            return self._gate.run(
                self._thread.submit,
                factory,
                timeout=self._timeout,
                label=what,
                mutating=mutating,
                recovery=recovery,
                on_cancel=on_cancel,
            )
        except Exception as exc:
            raise ControllerError(f"{what}：{exc}") from exc

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(kind, data)
        except Exception:
            LOGGER.exception("写入控制事件失败（控制继续）")


class DryRunController:
    """演练用控制器：航线与飞行动作照常下发，仅拦截投放指令并记录事件。"""

    def __init__(
        self,
        inner: MissionController,
        *,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._inner = inner
        self._on_event = on_event
        self.releases = 0

    @property
    def simulated(self) -> bool:
        """标记本控制器仅演练投放、不驱动投放机构。"""
        return True

    def upload_mission(self, items: Sequence[MissionItem], /) -> int:
        return self._inner.upload_mission(items)

    def start_mission(self) -> None:
        self._inner.start_mission()

    def in_mission_mode(self) -> bool:
        return self._inner.in_mission_mode()

    def wait_pending(self, *, timeout: float | None = None) -> None:
        wait_pending = getattr(self._inner, "wait_pending", None)
        if wait_pending is not None:
            wait_pending(timeout=timeout)

    def hold(self) -> None:
        self._inner.hold()

    def rtl(self) -> None:
        self._inner.rtl()

    def request_origin(self) -> NedOrigin | None:
        return self._inner.request_origin()

    def mission_finished(self) -> bool:
        return self._inner.mission_finished()

    def gripper_release(self) -> bool:
        self.releases += 1
        LOGGER.warning(
            "演练模式：拦截投放指令（第 %d 次），仅记录事件不下发",
            self.releases,
        )
        if self._on_event is not None:
            try:
                self._on_event("drop_dry_run", {"count": self.releases})
            except Exception:
                LOGGER.exception("写入演练事件失败（控制继续）")
        return True
