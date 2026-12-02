"""专用的 MAVSDK 原生同步/回调工作线程。

基于 MAVSDK 4.x 原生 C 绑定构建双线程模型，对外暴露同步且线程安全的 API：

* ``mavsdk-cmd``：单线程命令队列，在 :meth:`MavsdkThread.start` 启动并在
  :meth:`MavsdkThread.stop` 排空关闭，串行执行所有阻塞式控制与参数调用；
* ``mavsdk-supervisor``：连接监督线程，在 :meth:`MavsdkThread.connect` 启动，
  负责创建 :class:`mavsdk.Mavsdk` 实例、建立连接与可选 MAVLink 转发链路、
  注册原生遥测/状态回调、运行 :class:`MissionSync` 与周期刷新 NED 原点，并在
  断连或停止时按确定顺序退订回调、排空在途命令并销毁底层会话资源。
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from mavsdk import ComponentType, Configuration, ForwardingOption, Mavsdk, System
from mavsdk.plugins.action import Action, ActionError
from mavsdk.plugins.gripper import Gripper
from mavsdk.plugins.mavlink_direct import MavlinkDirect
from mavsdk.plugins.mission_raw import MissionRaw
from mavsdk.plugins.param import Param
from mavsdk.plugins.telemetry import GpsGlobalOrigin, Telemetry, TelemetryError

from ._mission_sync import MissionSync
from ._operations import OperationGate
from ._sdk_logging import acquire_sdk_log_bridge
from .broker import SUPPORTED_QUERY_MODES, TelemetryBroker
from .models import Command, CommandResult, TelemetrySnapshot

if TYPE_CHECKING:  # 仅类型标注用，避免 telemetry → config 的运行时依赖
    from ..config import TelemetryConfig

LOGGER = logging.getLogger(__name__)

#: 会话退出时等待 MissionSync 停止及在途命令排空的上限（秒）。
RELEASE_TIMEOUT_S = 5.0

#: TIMESYNC 状态事件的最短周期上报间隔（秒）；``synced`` 状态变化时立即上报。
TIMESYNC_EVENT_INTERVAL_S = 5.0

type _CmdItem = tuple[Callable[[], Any], concurrent.futures.Future[Any]]


def _error_code(exc: BaseException) -> str | None:
    """从 MAVSDK 异常中提取结果枚举名称（如 ``COMMAND_DENIED``）。"""
    code = getattr(exc, "result", None)
    if code is None:
        return None
    return getattr(code, "name", None) or str(code)


def _should_report_overflow(count: int) -> bool:
    """在 1/2/4/8/... 次或每 100 次触发限频上报。"""
    return count > 0 and ((count & (count - 1)) == 0 or count % 100 == 0)


@dataclass
class DroneSession:
    """单次 MAVSDK 连接会话及其全部插件实例（不含冗余 ``Mission`` 插件）。"""

    mavsdk: Mavsdk
    system: System
    telemetry: Telemetry
    action: Action
    mission_raw: MissionRaw
    gripper: Gripper
    param: Param
    mavlink_direct: MavlinkDirect

    @classmethod
    def from_system(cls, mavsdk: Mavsdk, system: System) -> DroneSession:
        """由已发现的飞控 :class:`mavsdk.System` 装配完整会话插件。"""
        return cls(
            mavsdk=mavsdk,
            system=system,
            telemetry=Telemetry(system),
            action=Action(system),
            mission_raw=MissionRaw(system),
            gripper=Gripper(system),
            param=Param(system),
            mavlink_direct=MavlinkDirect(system),
        )


class MavsdkThread:
    """在专用后台线程中管理 MAVSDK 原生连接会话、遥测回调与串行命令队列。

    参数
    ----
    broker:
        遥测代理，缺省时自动创建。
    system_address:
        MAVSDK 主连接地址，默认 ``udpin://0.0.0.0:14540``。
    forward_addresses:
        可选 MAVLink 转发地址列表；非空时对主连接及所有转发地址启用
        ``ForwardingOption.ON``。
    enable_timesync:
        连接后是否启用 ``TIMESYNC`` 并订阅时钟偏移与 RTT 诊断状态。
    connect_timeout:
        等待首个飞控上线的超时时间（秒）。
    wait_for_health:
        连接后是否等待全局位置与返航点健康检查通过。
    health_timeout:
        等待健康检查通过的超时时间（秒）。
    require_health_for_actions:
        是否在 ``arm`` / ``takeoff`` 前强制等待健康检查通过。
    origin_refresh_interval:
        NED 原点后台刷新周期（秒）。
    reconnect:
        断连或会话异常结束时是否自动重连。
    reconnect_delay:
        重连前的等待时间（秒）。
    on_event:
        可选事件回调 ``(kind, data)``，用于上报 ``timesync`` 与
        ``mavsdk_callback_overflow`` 诊断事件。
    """

    #: 允许经 ``send_command`` 下发的指令名
    SUPPORTED_COMMANDS: ClassVar[set[str]] = {
        "arm",
        "arm_force",
        "disarm",
        "takeoff",
        "land",
        "hold",
        "kill",
        "rtl",
        "return_to_launch",
        "set_takeoff_altitude",
        "set_return_to_launch_altitude",
        "set_current_speed",
        "get_snapshot_at",
        "get_gps_global_origin",
    }

    def __init__(  # noqa: PLR0913 - 连接/转发/速率/诊断参数均带默认值且按名传入
        self,
        broker: TelemetryBroker | None = None,
        system_address: str = "udpin://0.0.0.0:14540",
        *,
        forward_addresses: tuple[str, ...] = (),
        enable_timesync: bool = True,
        connect_timeout: float = 30.0,
        wait_for_health: bool = False,
        health_timeout: float = 30.0,
        require_health_for_actions: bool = False,
        origin_refresh_interval: float = 5.0,
        reconnect: bool = True,
        reconnect_delay: float = 5.0,
        position_rate_hz: float | None = None,
        position_velocity_ned_rate_hz: float | None = None,
        attitude_rate_hz: float | None = None,
        quaternion_rate_hz: float | None = None,
        source_time_alignment: bool | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        thread_name: str = "mavsdk-thread",
    ) -> None:
        if broker is None:
            broker = TelemetryBroker(
                source_time_alignment=True
                if source_time_alignment is None
                else source_time_alignment
            )
        elif (
            source_time_alignment is not None
            and source_time_alignment != broker.source_time_alignment
        ):
            raise ValueError("MavsdkThread 与 TelemetryBroker 的 source_time_alignment 配置不一致")

        self.broker = broker
        self.system_address = system_address
        self.forward_addresses = tuple(forward_addresses)
        self.enable_timesync = bool(enable_timesync)
        self.connect_timeout = connect_timeout
        self.wait_for_health = wait_for_health
        self.health_timeout = health_timeout
        self.require_health_for_actions = require_health_for_actions
        self.origin_refresh_interval = origin_refresh_interval
        self.reconnect = reconnect
        self.reconnect_delay = reconnect_delay
        # 遥测速率（None 或非正数表示不下发，沿用飞控默认）。
        self.position_rate_hz = position_rate_hz
        self.position_velocity_ned_rate_hz = position_velocity_ned_rate_hz
        self.attitude_rate_hz = attitude_rate_hz
        self.quaternion_rate_hz = quaternion_rate_hz
        self.source_time_alignment = self.broker.source_time_alignment
        self._on_event = on_event
        self._thread_name = thread_name

        self._cmd_lock = threading.Lock()
        self._cmd_thread: threading.Thread | None = None
        self._cmd_queue: queue.Queue[_CmdItem | None] | None = None
        self._cmd_accepting = False

        self._supervisor_lock = threading.Lock()
        self._supervisor: threading.Thread | None = None
        self._wake_lock = threading.Lock()
        self._active_wake: threading.Event | None = None

        self._drone: DroneSession | None = None
        self._started = threading.Event()
        self._ready = threading.Event()
        self._stop_requested = threading.Event()
        self._operation_gate = OperationGate()

        self._stats_lock = threading.Lock()
        self._callback_overflow_count = 0

    # ------------------------------------------------------------------
    # 配置入口
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: "TelemetryConfig",
        *,
        broker: TelemetryBroker | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        thread_name: str = "mavsdk-thread",
    ) -> "MavsdkThread":
        """按 :class:`airdrop.config.TelemetryConfig` 装配工作线程实例。"""
        return cls(
            broker=broker,
            system_address=config.system_address,
            forward_addresses=config.forward_addresses,
            enable_timesync=config.enable_timesync,
            connect_timeout=config.connect_timeout,
            wait_for_health=config.wait_for_health,
            health_timeout=config.health_timeout,
            require_health_for_actions=config.require_health_for_actions,
            origin_refresh_interval=config.origin_refresh_interval,
            reconnect=config.reconnect,
            reconnect_delay=config.reconnect_delay,
            position_rate_hz=config.position_rate_hz,
            position_velocity_ned_rate_hz=config.position_velocity_ned_rate_hz,
            attitude_rate_hz=config.attitude_rate_hz,
            quaternion_rate_hz=config.quaternion_rate_hz,
            source_time_alignment=config.source_time_alignment,
            on_event=on_event,
            thread_name=thread_name,
        )

    # ------------------------------------------------------------------
    # 状态属性与生命周期
    # ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        """飞控是否已连接并就绪。"""
        return self._ready.is_set()

    @property
    def callback_overflow_count(self) -> int:
        """当前实例累计观测到的 MAVSDK 回调队列溢出次数。"""
        with self._stats_lock:
            return self._callback_overflow_count

    def start(self, timeout: float = 5.0) -> None:
        """启动串行命令执行线程 ``mavsdk-cmd``（幂等）。"""
        with self._cmd_lock:
            if self._cmd_thread is not None and self._cmd_thread.is_alive():
                return
            self._cmd_accepting = True
            cmd_queue: queue.Queue[_CmdItem | None] = queue.Queue()
            self._cmd_queue = cmd_queue
            self._started.clear()
            thread = threading.Thread(
                target=self._run_cmd_loop,
                args=(cmd_queue,),
                name=f"{self._thread_name}-cmd",
                daemon=True,
            )
            self._cmd_thread = thread
            thread.start()
        if not self._started.wait(timeout):
            raise RuntimeError("MAVSDK 命令线程未能启动")

    def stop(self, timeout: float = 5.0) -> None:
        """停止连接监督、遥测订阅与命令线程，并等待全部后台线程退出。"""
        # 与 connect() 共用 _supervisor_lock，避免停止期间并发拉起新监督线程。
        with self._supervisor_lock:
            self._stop_requested.set()
            self._wake_active()
            supervisor = self._supervisor
            if supervisor is not None and supervisor is not threading.current_thread():
                supervisor.join(timeout=timeout)
                if supervisor.is_alive():
                    LOGGER.warning(
                        "MAVSDK 监督线程未在 %.1fs 内退出，保留引用（可再调 stop()）",
                        timeout,
                    )
                else:
                    self._supervisor = None
            elif supervisor is None:
                self._supervisor = None

        with self._cmd_lock:
            self._cmd_accepting = False
            cmd_queue = self._cmd_queue
            cmd_thread = self._cmd_thread
            if cmd_queue is not None and cmd_thread is not None and cmd_thread.is_alive():
                cmd_queue.put(None)

        thread_exited = True
        if cmd_thread is not None and cmd_thread is not threading.current_thread():
            cmd_thread.join(timeout=timeout)
            if cmd_thread.is_alive():
                thread_exited = False
                LOGGER.warning(
                    "MAVSDK 命令线程未在 %.1fs 内退出，保留引用（可再调 stop()）",
                    timeout,
                )
            else:
                with self._cmd_lock:
                    if self._cmd_thread is cmd_thread:
                        self._cmd_thread = None
                        self._cmd_queue = None

        self._drone = None
        self._ready.clear()
        if thread_exited:
            self._started.clear()

    def connect(
        self,
        system_address: str | None = None,
        timeout: float | None = None,
    ) -> DroneSession:
        """连接飞控并等待遥测就绪（同步方法，可从任意线程调用）。"""
        self.start()
        target_address = system_address or self.system_address
        with self._supervisor_lock:
            if self._supervisor is None or not self._supervisor.is_alive():
                self._stop_requested.clear()
                self._ready.clear()
                supervisor = threading.Thread(
                    target=self._serve,
                    args=(target_address,),
                    name=f"{self._thread_name}-supervisor",
                    daemon=True,
                )
                self._supervisor = supervisor
                supervisor.start()

        wait = (
            timeout if timeout is not None else (self.connect_timeout + self.health_timeout + 15.0)
        )
        if not self._ready.wait(wait):
            raise TimeoutError(f"在 {wait:.0f}s 内未能连接飞机")
        return self.require_drone()

    # ------------------------------------------------------------------
    # 遥测 / 指令接口
    # ------------------------------------------------------------------
    def get_snapshot(self) -> TelemetrySnapshot:
        """返回最新遥测快照副本（线程安全）。"""
        return self.broker.get_snapshot()

    def get_snapshot_at(
        self,
        timestamp: float,
        mode: str = "interpolate",
    ) -> TelemetrySnapshot | None:
        """按时间戳查询历史快照（线程安全）。"""
        return self.broker.get_snapshot_at(timestamp, mode)

    def get_gps_global_origin(self, timeout: float = 10.0) -> GpsGlobalOrigin:
        """实时查询本地 NED 坐标系原点（GPS_GLOBAL_ORIGIN）并写入快照。"""
        return self._operation_gate.run(
            self.submit,
            self._query_origin,
            timeout=timeout,
            label="查询 NED 原点",
            mutating=False,
        )

    def send_command(
        self,
        command: Command | dict[str, Any],
        timeout: float = 30.0,
    ) -> CommandResult:
        """串行发送指令；超时触发本地取消并锁存变更结果未知状态。"""
        if isinstance(command, dict):
            command = Command.from_dict(command)

        if command.name not in self.SUPPORTED_COMMANDS:
            return CommandResult(
                id=command.id,
                name=command.name,
                success=False,
                error=f"不支持的指令: {command.name}",
            )

        try:
            return self._operation_gate.run(
                self.submit,
                lambda: self._execute_command(command),
                timeout=timeout,
                label=command.name,
                mutating=command.name not in {"get_snapshot_at", "get_gps_global_origin"},
                recovery=command.name in {"hold", "rtl", "return_to_launch"},
            )
        except Exception as exc:  # noqa: BLE001 - 统一转换为 CommandResult 失败返回
            return CommandResult(
                id=command.id,
                name=command.name,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                data={
                    "result_unknown": self._operation_gate.state_unknown,
                    "result": _error_code(exc.__cause__ or exc),
                },
            )

    def submit[T](self, fn: Callable[[], T]) -> concurrent.futures.Future[T]:
        """向单线程命令队列投递纯同步可调用对象。

        调用方可通过 ``future.result(timeout=...)`` 等待执行完成；业务控制指令应经
        :class:`~airdrop.telemetry.controller.DroneController` 或 :meth:`send_command`
        进入共享命令门控。
        """
        self.start(timeout=self._operation_gate.remaining_timeout(5.0))
        self._operation_gate.remaining_timeout(5.0)
        future: concurrent.futures.Future[T] = concurrent.futures.Future()
        with self._cmd_lock:
            cmd_queue = self._cmd_queue
            if (
                not self._cmd_accepting
                or cmd_queue is None
                or self._cmd_thread is None
                or not self._cmd_thread.is_alive()
            ):
                raise RuntimeError("MAVSDK 命令线程不可用")
            cmd_queue.put((fn, future))
        return future

    # ------------------------------------------------------------------
    # 内部：命令队列线程与唤醒辅助
    # ------------------------------------------------------------------
    def _run_cmd_loop(self, cmd_queue: queue.Queue[_CmdItem | None]) -> None:
        self._started.set()
        LOGGER.info("MAVSDK 命令线程 %s 已启动", threading.current_thread().name)
        while True:
            item = cmd_queue.get()
            if item is None:
                break
            fn, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn()
            except BaseException as exc:  # noqa: BLE001 - 将异常完整传回 Future 调用方
                future.set_exception(exc)
            else:
                future.set_result(result)

    def _set_active_wake(self, event: threading.Event) -> None:
        with self._wake_lock:
            self._active_wake = event
            if self._stop_requested.is_set():
                event.set()

    def _clear_active_wake(self, event: threading.Event) -> None:
        with self._wake_lock:
            if self._active_wake is event:
                self._active_wake = None

    def _wake_active(self) -> None:
        with self._wake_lock:
            event = self._active_wake
        if event is not None:
            event.set()

    # ------------------------------------------------------------------
    # 内部：诊断事件与日志溢出回调
    # ------------------------------------------------------------------
    def _emit_event(self, kind: str, data: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(kind, data)
        except Exception:
            LOGGER.debug("上报 MAVSDK 事件失败（已忽略）：%s", kind, exc_info=True)

    def _on_sdk_callback_overflow(self, message: str) -> None:
        """处理 MAVSDK 原生回调队列溢出通知：递增计数并按限频告警上报。"""
        with self._stats_lock:
            self._callback_overflow_count += 1
            count = self._callback_overflow_count
        if _should_report_overflow(count):
            LOGGER.warning("MAVSDK 回调队列溢出（累计 %d 次）：%s", count, message)
            self._emit_event(
                "mavsdk_callback_overflow",
                {"count": count, "message": message},
            )

    # ------------------------------------------------------------------
    # 内部：监督循环（连接 → 订阅采集 → 断开 → 按配置重连）
    # ------------------------------------------------------------------
    def _serve(self, address: str) -> None:
        while not self._stop_requested.is_set():
            try:
                self._run_session(address)
            except Exception:
                LOGGER.exception("MAVSDK 连接/运行失败")

            if self._stop_requested.is_set() or not self.reconnect:
                break

            LOGGER.info("%.1fs 后尝试重连 ...", self.reconnect_delay)
            if self._stop_requested.wait(self.reconnect_delay):
                break

    def _run_session(self, address: str) -> None:  # noqa: PLR0912, PLR0915 - 完整会话装配与确定性收尾保持线性可读
        """执行一次完整连接会话，退出时按确定顺序退订回调并释放底层资源。"""
        release_log_bridge: Callable[[], None] | None = None
        config: Configuration | None = None
        mavsdk: Mavsdk | None = None
        session: DroneSession | None = None
        mission_sync: MissionSync | None = None
        unsubscribers: list[Callable[[], None]] = []
        session_ended = threading.Event()

        try:
            release_log_bridge = acquire_sdk_log_bridge(self._on_sdk_callback_overflow)
            if self._stop_requested.is_set():
                return

            config = Configuration.create_with_component_type(ComponentType.GROUND_STATION)
            mavsdk = Mavsdk(config)
            self._configure_connections(mavsdk, address)

            system = self._discover_autopilot(mavsdk)
            if system is None:
                if self._stop_requested.is_set():
                    return
                raise TimeoutError("等待飞控连接状态超时")

            session = DroneSession.from_system(mavsdk, system)
            self._drone = session

            # 先注册断连回调再立即复查 is_connected，消除发现与订阅之间的瞬断竞态。
            def on_connection(connected: bool, _ud: Any = None) -> None:
                if not connected:
                    self._ready.clear()
                    session_ended.set()
                    self._wake_active()

            conn_handle = system.subscribe_is_connected(on_connection)
            if conn_handle is not None:

                def unsub_conn() -> None:
                    system.unsubscribe_is_connected(conn_handle)

                unsubscribers.append(unsub_conn)
            if not system.is_connected():
                raise RuntimeError("飞控连接在建立连接监听前已断开")

            LOGGER.info("飞控已连接：%s", address)

            if self.wait_for_health:
                self._wait_healthy(session, session_ended=session_ended)
                LOGGER.info("飞控健康检查通过")

            if self.enable_timesync:
                self._setup_timesync(session, unsubscribers, session_ended)

            self._apply_telemetry_rates(session)
            self._subscribe_telemetry_streams(session, unsubscribers, session_ended)

            mission_sync = MissionSync(session.mission_raw, self.broker, drone=session)
            mission_sync.start()

            origin_in_flight = threading.Event()
            self._request_origin_async(session, session_ended, origin_in_flight)

            if self._stop_requested.is_set() or session_ended.is_set():
                return
            self._ready.set()
            LOGGER.info("遥测采集已启动")

            self._wait_session_loop(session, session_ended, origin_in_flight)
        finally:
            session_ended.set()
            self._clear_active_wake(session_ended)
            self._ready.clear()
            self._drone = None
            # 退订操作在无 Python 状态锁的上下文执行，允许 C++ 安全等待运行中的回调返回。
            for unsubscribe in reversed(unsubscribers):
                try:
                    unsubscribe()
                except Exception:
                    LOGGER.debug("退订 MAVSDK 回调句柄失败", exc_info=True)
            if mission_sync is not None:
                try:
                    mission_sync.stop(timeout=RELEASE_TIMEOUT_S)
                except Exception:
                    LOGGER.exception("停止 MissionSync 失败")
            try:
                self._operation_gate.wait_idle(timeout=RELEASE_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001 - 记录排空超时并继续销毁会话
                LOGGER.warning("等待在途 MAVSDK 命令收尾超时：%s", exc)
            if mavsdk is not None:
                try:
                    mavsdk.destroy()
                except Exception:
                    LOGGER.exception("释放 Mavsdk 实例失败")
            if config is not None:
                try:
                    config.destroy()
                except Exception:
                    LOGGER.exception("释放 Mavsdk Configuration 失败")
            # 会话彻底销毁后再作废历史，消除在途异步回调污染重置后 broker 的窗口，
            # 同时避免重连窗口使用上一会话数据外推。
            self.broker.reset()
            if release_log_bridge is not None:
                release_log_bridge()

    def _configure_connections(self, mavsdk: Mavsdk, address: str) -> None:
        """建立主连接；配置转发目标时对主地址与各转发地址统一开启转发。"""
        if self.forward_addresses:
            mavsdk.add_any_connection_with_handle_and_forwarding(address, ForwardingOption.ON)
            for forward_url in self.forward_addresses:
                mavsdk.add_any_connection_with_handle_and_forwarding(
                    forward_url, ForwardingOption.ON
                )
        else:
            mavsdk.add_any_connection_with_handle(address)

    def _discover_autopilot(self, mavsdk: Mavsdk) -> System | None:
        """通过 ``first_autopilot_async`` 等待飞控发现，收到停止信号时立即取消等待。"""
        wake = threading.Event()
        resolved = threading.Event()
        result_lock = threading.Lock()
        found: dict[str, System | None] = {"system": None}

        def on_found(system: System | None, _ud: Any = None) -> None:
            with result_lock:
                found["system"] = system
            resolved.set()
            wake.set()

        self._set_active_wake(wake)
        handle: Any = None
        try:
            if self._stop_requested.is_set():
                return None
            handle = mavsdk.first_autopilot_async(self.connect_timeout, on_found)
            deadline = time.monotonic() + max(self.connect_timeout, 0.0) + 0.5
            while not resolved.is_set() and not self._stop_requested.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wake.wait(min(0.1, remaining))
                wake.clear()
            with result_lock:
                return found["system"]
        finally:
            self._clear_active_wake(wake)
            if handle is not None:
                try:
                    mavsdk.cancel_first_autopilot(handle)
                except Exception:
                    LOGGER.debug("取消 first_autopilot 等待失败", exc_info=True)

    def _wait_healthy(
        self,
        drone: DroneSession,
        *,
        session_ended: threading.Event | None = None,
    ) -> None:
        """等待全局位置与返航点健康检查通过，超时后退订并抛出 ``TimeoutError``。"""

        def is_ok(health: Any) -> bool:
            return bool(
                getattr(health, "is_global_position_ok", False)
                and getattr(health, "is_home_position_ok", False)
            )

        if is_ok(drone.telemetry.health()):
            return

        ready = threading.Event()
        wake = threading.Event()

        def on_health(health: Any, _ud: Any = None) -> None:
            if is_ok(health):
                ready.set()
                wake.set()

        handle = drone.telemetry.subscribe_health(on_health)
        if session_ended is not None:
            self._set_active_wake(wake)
        try:
            # 订阅后再复查一次当前状态，避免状态在首次检查与订阅之间刚好变绿。
            if is_ok(drone.telemetry.health()):
                return
            deadline = time.monotonic() + self.health_timeout
            while not ready.is_set():
                if self._stop_requested.is_set():
                    raise RuntimeError("等待飞控健康检查期间收到停止请求")
                if session_ended is not None and session_ended.is_set():
                    raise RuntimeError("等待飞控健康检查期间连接已断开")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"飞控健康检查未在 {self.health_timeout:.0f}s 内通过")
                wake.wait(min(0.1, remaining))
                wake.clear()
        finally:
            if session_ended is not None:
                self._clear_active_wake(wake)
            unsub = getattr(drone.telemetry, "unsubscribe_health", None)
            if callable(unsub) and handle is not None:
                try:
                    unsub(handle)
                except Exception:
                    LOGGER.debug("退订 health 回调失败", exc_info=True)

    def _setup_timesync(
        self,
        session: DroneSession,
        unsubscribers: list[Callable[[], None]],
        session_ended: threading.Event,
    ) -> None:
        """启用并订阅 ``TIMESYNC`` 诊断流；不支持时按可选流降级。"""
        state_lock = threading.Lock()
        last_synced: bool | None = None
        last_emit_mono = 0.0

        def on_timesync(status: Any, _ud: Any = None) -> None:
            nonlocal last_synced, last_emit_mono
            if session_ended.is_set():
                return
            try:
                self.broker.update_timesync_status(status)
                synced = bool(status.synced)
                offset_ns = int(status.offset_ns)
                rtt_ns = int(status.rtt_ns)
            except Exception:
                LOGGER.debug("处理 timesync 状态回调失败", exc_info=True)
                return

            now = time.monotonic()
            with state_lock:
                should_emit = (
                    last_synced is None
                    or synced != last_synced
                    or now - last_emit_mono >= TIMESYNC_EVENT_INTERVAL_S
                )
                if should_emit:
                    last_synced = synced
                    last_emit_mono = now
            if should_emit:
                self._emit_event(
                    "timesync",
                    {"synced": synced, "offset_ns": offset_ns, "rtt_ns": rtt_ns},
                )

        try:
            session.system.enable_timesync()
            handle = session.system.subscribe_timesync_status(on_timesync)
        except Exception as exc:  # noqa: BLE001 - timesync 为可选诊断流，失败时降级
            LOGGER.info("可选遥测流 timesync 不可用（%s），跳过链路时钟诊断", exc)
            return

        if handle is not None:

            def unsub_timesync() -> None:
                session.system.unsubscribe_timesync_status(handle)

            unsubscribers.append(unsub_timesync)

    def _apply_telemetry_rates(self, drone: Any) -> None:
        """连接就绪后下发遥测速率；单条失败仅记警告、不中断连接。"""
        wanted = (
            ("position", self.position_rate_hz, drone.telemetry.set_rate_position),
            (
                "position_velocity_ned",
                self.position_velocity_ned_rate_hz,
                drone.telemetry.set_rate_position_velocity_ned,
            ),
            ("attitude_euler", self.attitude_rate_hz, drone.telemetry.set_rate_attitude_euler),
            (
                "attitude_quaternion",
                self.quaternion_rate_hz,
                drone.telemetry.set_rate_attitude_quaternion,
            ),
        )
        for name, rate, setter in wanted:
            if rate is None or rate <= 0:
                continue
            try:
                setter(rate)
                LOGGER.info("遥测速率已设置：%s = %.1f Hz", name, rate)
            except Exception as exc:  # noqa: BLE001 - 单条速率设置失败不阻塞其它流
                LOGGER.warning("设置遥测速率失败（%s=%.1fHz）：%s", name, rate, exc)

    def _subscribe_telemetry_streams(
        self,
        session: DroneSession,
        unsubscribers: list[Callable[[], None]],
        session_ended: threading.Event,
    ) -> None:
        """注册核心与可选遥测回调，并将退订闭包登记到 ``unsubscribers``。"""
        telemetry = session.telemetry

        def register(subscribe_fn: Any, unsubscribe_fn: Any, callback: Any, *args: Any) -> None:
            handle = subscribe_fn(*args, callback)
            if handle is not None and callable(unsubscribe_fn):

                def unsub() -> None:
                    unsubscribe_fn(handle)

                unsubscribers.append(unsub)

        def on_position(position: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_global_position(position)

        def on_home(home: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_home_position(home)

        def on_attitude_euler(euler: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_attitude_euler(euler)

        def on_attitude_quaternion(quaternion: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_attitude_quaternion(quaternion)

        def on_position_velocity_ned(pv: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_local_position_velocity(pv.position, pv.velocity)

        def on_local_position_ned(message: Any, _ud: Any = None) -> None:
            if session_ended.is_set():
                return
            try:
                row = json.loads(message.fields_json)
                stamp = int(row["time_boot_ms"])
                self.broker.update_local_position_velocity(
                    SimpleNamespace(north_m=row["x"], east_m=row["y"], down_m=row["z"]),
                    SimpleNamespace(north_m_s=row["vx"], east_m_s=row["vy"], down_m_s=row["vz"]),
                    timestamp_us=stamp * 1000,
                )
            except Exception:
                LOGGER.exception("解析 LOCAL_POSITION_NED 消息失败")

        register(telemetry.subscribe_position, telemetry.unsubscribe_position, on_position)
        register(telemetry.subscribe_home, telemetry.unsubscribe_home, on_home)
        register(
            telemetry.subscribe_attitude_euler,
            telemetry.unsubscribe_attitude_euler,
            on_attitude_euler,
        )
        register(
            telemetry.subscribe_attitude_quaternion,
            telemetry.unsubscribe_attitude_quaternion,
            on_attitude_quaternion,
        )
        if self.source_time_alignment:
            register(
                session.mavlink_direct.subscribe_message,
                session.mavlink_direct.unsubscribe_message,
                on_local_position_ned,
                "LOCAL_POSITION_NED",
            )
        else:
            register(
                telemetry.subscribe_position_velocity_ned,
                telemetry.unsubscribe_position_velocity_ned,
                on_position_velocity_ned,
            )

        def on_wind(wind: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_wind(wind)

        def on_flight_mode(mode: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_flight_mode(mode)

        def on_in_air(in_air: Any, _ud: Any = None) -> None:
            if not session_ended.is_set():
                self.broker.update_in_air(in_air)

        for name, sub, unsub, cb in (
            ("wind", telemetry.subscribe_wind, telemetry.unsubscribe_wind, on_wind),
            (
                "flight_mode",
                telemetry.subscribe_flight_mode,
                telemetry.unsubscribe_flight_mode,
                on_flight_mode,
            ),
            ("in_air", telemetry.subscribe_in_air, telemetry.unsubscribe_in_air, on_in_air),
        ):
            try:
                register(sub, unsub, cb)
            except Exception as exc:  # noqa: BLE001 - 可选遥测流不可用时仅降级
                LOGGER.info("可选遥测流 %s 不可用（%s），相关功能降级", name, exc)

    def _wait_session_loop(
        self,
        session: DroneSession,
        session_ended: threading.Event,
        origin_in_flight: threading.Event,
    ) -> None:
        """保持会话运行并周期性非阻塞刷新 NED 原点。"""
        interval = max(self.origin_refresh_interval, 0.1)
        self._set_active_wake(session_ended)
        while not self._stop_requested.is_set() and not session_ended.is_set():
            if session_ended.wait(interval):
                break
            if self._stop_requested.is_set() or session_ended.is_set():
                break
            self._request_origin_async(session, session_ended, origin_in_flight)

    # ------------------------------------------------------------------
    # 内部：NED 原点（GPS_GLOBAL_ORIGIN）
    # ------------------------------------------------------------------
    def _request_origin_async(
        self,
        session: DroneSession,
        session_ended: threading.Event,
        in_flight: threading.Event,
    ) -> None:
        """异步请求 NED 原点，避免无原点响应时在 C 层长时间阻塞建连或停止。"""
        if self._stop_requested.is_set() or session_ended.is_set():
            return
        get_origin_async = getattr(session.telemetry, "get_gps_global_origin_async", None)
        if not callable(get_origin_async):
            self._publish_origin(session)
            return
        if in_flight.is_set():
            return
        in_flight.set()

        def on_origin(result: Any, origin: Any = None, _ud: Any = None) -> None:
            try:
                if self._stop_requested.is_set() or session_ended.is_set():
                    return
                if getattr(result, "name", None) != "SUCCESS" or origin is None:
                    LOGGER.debug("异步获取 GPS 全局原点失败：%s", result)
                    return
                if self._drone is not session:
                    return
                self.broker.update_gps_global_origin(origin)
            except Exception:
                LOGGER.debug("处理 GPS 全局原点异步回调失败", exc_info=True)
            finally:
                in_flight.clear()

        try:
            get_origin_async(on_origin)
        except Exception as exc:  # noqa: BLE001 - 单次异步原点请求失败不中断会话
            in_flight.clear()
            LOGGER.debug("发起异步获取 GPS 全局原点失败：%s", exc)

    def _publish_origin(self, drone: Any) -> bool:
        """同步查询 NED 原点并写入遥测代理；失败或连接已切换时返回 False。"""
        try:
            origin = drone.telemetry.get_gps_global_origin()
        except Exception as exc:  # noqa: BLE001 - 原点可能尚未就绪，保留快照旧值
            LOGGER.debug("获取 GPS 全局原点失败：%s", exc)
            return False
        if self._drone is not drone:
            return False
        self.broker.update_gps_global_origin(origin)
        return True

    def _query_origin(self) -> GpsGlobalOrigin:
        drone = self.require_drone()
        try:
            origin = drone.telemetry.get_gps_global_origin()
        except Exception as exc:
            raise RuntimeError("无法获取 NED 原点（GPS_GLOBAL_ORIGIN）") from exc
        if self._drone is not drone:
            raise RuntimeError("原点查询所属连接已结束")
        self.broker.update_gps_global_origin(origin)
        return origin

    # ------------------------------------------------------------------
    # 内部：指令执行
    # ------------------------------------------------------------------
    def require_drone(self) -> DroneSession:
        """返回当前已连接的 :class:`DroneSession`；未连接时抛出 ``RuntimeError``。"""
        drone = self._drone
        if drone is None:
            raise RuntimeError("MAVSDK 尚未连接")
        return drone

    def _execute_command(self, command: Command) -> CommandResult:
        try:
            data = self._dispatch(command.name, command.params)
            return CommandResult(
                id=command.id,
                name=command.name,
                success=True,
                data=data,
            )
        except (ActionError, TelemetryError) as exc:
            if _error_code(exc) == "TIMEOUT":
                # 插件超时同样无法确认远端未执行，交由共享门控锁存未知状态。
                raise
            LOGGER.warning("指令 %s 被拒绝：%s", command.name, exc)
            return CommandResult(
                id=command.id,
                name=command.name,
                success=False,
                error=str(exc),
                data={"result": _error_code(exc)},
            )
        except TimeoutError:
            raise
        except Exception as exc:
            LOGGER.exception("指令 %s 执行失败", command.name)
            return CommandResult(
                id=command.id,
                name=command.name,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _dispatch(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        drone = self.require_drone()

        if name == "get_snapshot_at":
            return self._query_snapshot_at(params)
        if name == "get_gps_global_origin":
            return self._origin_info(drone)

        if name in ("arm", "takeoff") and self.require_health_for_actions:
            self._wait_healthy(drone)

        self._run_action(drone, name, params)
        return {"name": name, "params": params}

    def _query_snapshot_at(self, params: dict[str, Any]) -> dict[str, Any]:
        timestamp = float(params["timestamp"])
        mode = str(params.get("mode", "interpolate"))
        if mode not in SUPPORTED_QUERY_MODES:
            raise ValueError(f"不支持的查询模式: {mode}，可选 {sorted(SUPPORTED_QUERY_MODES)}")
        snapshot = self.broker.get_snapshot_at(timestamp, mode)
        if snapshot is None:
            raise RuntimeError("没有可用于查询的遥测历史")
        return {"timestamp": timestamp, "snapshot": snapshot.as_dict()}

    def _origin_info(self, drone: Any) -> dict[str, Any]:
        self._publish_origin(drone)  # 失败时回退到快照中的旧值
        snapshot = self.broker.get_snapshot()
        if snapshot.origin_latitude_deg is None:
            raise RuntimeError("无法获取 NED 原点（GPS_GLOBAL_ORIGIN）")
        return {
            "origin": {
                "latitude_deg": snapshot.origin_latitude_deg,
                "longitude_deg": snapshot.origin_longitude_deg,
                "altitude_m": snapshot.origin_altitude_m,
            }
        }

    @staticmethod
    def _run_action(drone: Any, name: str, params: dict[str, Any]) -> None:
        action = drone.action
        if name == "arm":
            action.arm()
        elif name == "arm_force":
            action.arm_force()
        elif name == "disarm":
            action.disarm()
        elif name == "takeoff":
            action.takeoff()
        elif name == "land":
            action.land()
        elif name == "hold":
            action.hold()
        elif name == "kill":
            action.kill()
        elif name in ("rtl", "return_to_launch"):
            action.return_to_launch()
        elif name == "set_takeoff_altitude":
            action.set_takeoff_altitude(float(params["altitude_m"]))
        elif name == "set_return_to_launch_altitude":
            action.set_return_to_launch_altitude(float(params["relative_altitude_m"]))
        elif name == "set_current_speed":
            action.set_current_speed(float(params["speed_m_s"]))
        else:  # 已被 SUPPORTED_COMMANDS 拦截
            raise ValueError(f"不支持的指令: {name}")
