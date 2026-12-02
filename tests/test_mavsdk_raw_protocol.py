"""基于真实 ``cmavsdk`` 与 ``raw://`` 内存总线的协议栈集成回归测试。

本套件不依赖外部 SITL、WSL 或固定网络端口，直接使用 MAVSDK 4.3.0 原生
``raw://`` 通道与内置服务端插件（``MissionRawServer`` / ``ActionServer`` /
``TelemetryServer`` / ``MavlinkDirect``）验证完整 MAVLink 协议交互。

线程安全约定：
- 严禁在 ``subscribe_raw_bytes_to_be_sent`` 回调中同步调用对端
  ``pass_received_raw_bytes``，否则双向应答会在原生互斥量上死锁；
- 全部原始字节经 ``queue.Queue`` 由独立守护泵线程异步投递；
- 所有 ``Mavsdk``、``Configuration`` 与工作线程均在 ``finally`` 中显式销毁与停止。
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import queue
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from mavsdk import ComponentType, Configuration, ForwardingOption, LogLevel, Mavsdk
from mavsdk.plugins.action_server import ActionServer, AllowableFlightModes
from mavsdk.plugins.action_server import FlightMode as ServerFlightMode
from mavsdk.plugins.mavlink_direct import MavlinkDirect, MavlinkMessage
from mavsdk.plugins.mission_raw import MissionItem as RawMissionItem
from mavsdk.plugins.mission_raw import MissionRaw
from mavsdk.plugins.mission_raw_server import MissionRawServer
from mavsdk.plugins.telemetry_server import Heading as ServerHeading
from mavsdk.plugins.telemetry_server import Position as ServerPosition
from mavsdk.plugins.telemetry_server import TelemetryServer
from mavsdk.plugins.telemetry_server import VelocityNed as ServerVelocityNed

from airdrop.mission.items import MissionItem
from airdrop.telemetry import DroneController, MavsdkThread, TelemetryBroker
from airdrop.telemetry._sdk_logging import SDK_LOGGER, handle_sdk_log
from airdrop.telemetry.models import quaternion_to_euler_deg

pytestmark = pytest.mark.integration


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 5.0, step: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


class _RawBus:
    """进程内异步 MAVLink 字节总线，避免在发送回调中同步回注导致死锁。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._nodes: dict[Mavsdk, Any] = {}
        self._dropped_sources: set[Mavsdk] = set()
        self._queue: queue.Queue[tuple[Mavsdk, bytes] | None] = queue.Queue()
        self._stop = threading.Event()
        self._pump = threading.Thread(target=self._run, name="raw-mavlink-pump", daemon=True)
        self._pump.start()

    def attach(self, node: Mavsdk) -> None:
        with self._lock:
            if node in self._nodes:
                return
            handle = node.subscribe_raw_bytes_to_be_sent(
                lambda data, src=node: self._enqueue(src, data)
            )
            self._nodes[node] = handle

    def detach(self, node: Mavsdk) -> None:
        with self._lock:
            handle = self._nodes.pop(node, None)
            self._dropped_sources.discard(node)
        if handle is not None:
            with contextlib.suppress(Exception):
                node.unsubscribe_raw_bytes_to_be_sent(handle)

    def set_drop_from(self, node: Mavsdk, dropped: bool) -> None:
        with self._lock:
            if dropped:
                self._dropped_sources.add(node)
            else:
                self._dropped_sources.discard(node)

    def _enqueue(self, src: Mavsdk, data: bytes) -> None:
        if not self._stop.is_set():
            self._queue.put((src, data))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                return
            src, data = item
            with self._lock:
                if src in self._dropped_sources:
                    continue
                targets = [node for node in self._nodes if node is not src]
            for target in targets:
                with contextlib.suppress(Exception):
                    target.pass_received_raw_bytes(data)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            items = list(self._nodes.items())
            self._nodes.clear()
            self._dropped_sources.clear()
        for node, handle in items:
            with contextlib.suppress(Exception):
                node.unsubscribe_raw_bytes_to_be_sent(handle)
        self._queue.put(None)
        self._pump.join(timeout=2.0)
        assert not self._pump.is_alive(), "raw:// 字节泵线程未在期限内退出"


def _bind_mavsdk_thread_to_bus(monkeypatch: pytest.MonkeyPatch, bus: _RawBus) -> None:
    """将 ``MavsdkThread`` 创建的真实 ``Mavsdk`` 实例挂载到内存 ``_RawBus``。"""
    import airdrop.telemetry.mavsdk_thread as mt

    class _BusAttachedMavsdk(Mavsdk):
        def add_any_connection_with_handle(self, connection_url: str) -> Any:
            handle = super().add_any_connection_with_handle(connection_url)
            if connection_url == "raw://":
                bus.attach(self)
            return handle

        def add_any_connection_with_handle_and_forwarding(
            self, connection_url: str, forwarding_option: ForwardingOption
        ) -> Any:
            handle = super().add_any_connection_with_handle_and_forwarding(
                connection_url, forwarding_option
            )
            if connection_url == "raw://":
                bus.attach(self)
            return handle

        def destroy(self) -> None:
            bus.detach(self)
            super().destroy()

    monkeypatch.setattr(mt, "Mavsdk", _BusAttachedMavsdk)


def _create_raw_autopilot(bus: _RawBus) -> tuple[Configuration, Mavsdk, Any]:
    """创建挂载到 ``_RawBus`` 的真实 MAVSDK 飞控端实例及 ``AUTOPILOT`` 服务端组件。"""
    cfg = Configuration.create_with_component_type(ComponentType.AUTOPILOT)
    ap = Mavsdk(cfg)
    ap.add_any_connection_with_handle("raw://")
    bus.attach(ap)
    component = ap.server_component_by_type(ComponentType.AUTOPILOT)
    assert component is not None
    return cfg, ap, component


def _allocate_loopback_udp_port() -> int:
    """向操作系统申请一个临时空闲回环 UDP 端口，避免固定端口冲突。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def test_mavsdk_thread_raw_connect_disconnect_reconnect_and_fast_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实 ``MavsdkThread`` 经 ``raw://`` 完成建连、心跳过期断连、自动重连与快速停止。"""
    bus = _RawBus()
    _bind_mavsdk_thread_to_bus(monkeypatch, bus)
    ap_cfg, ap, component = _create_raw_autopilot(bus)
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    mav = MavsdkThread(
        broker=broker,
        system_address="raw://",
        connect_timeout=5.0,
        reconnect=True,
        reconnect_delay=0.1,
        enable_timesync=False,
        source_time_alignment=False,
        origin_refresh_interval=1.0,
    )
    try:
        telemetry_server = TelemetryServer(component)
        first_session = mav.connect(timeout=6.0)
        assert mav.connected
        assert first_session.system.is_connected()

        telemetry_server.publish_position(
            ServerPosition(47.0, 8.0, 500.0, 10.0),
            ServerVelocityNed(1.0, 0.0, 0.0),
            ServerHeading(90.0),
        )
        assert _wait_until(lambda: broker.get_snapshot().latitude_deg is not None, timeout=3.0)
        assert broker.history_span() is not None

        # 截断飞控心跳，等待原生 MAVSDK 心跳超时（约 3 秒）触发断连与历史清空。
        bus.set_drop_from(ap, True)
        assert _wait_until(lambda: not mav.connected, timeout=8.0), "停止心跳后未检测到断连"
        assert _wait_until(lambda: broker.history_span() is None, timeout=2.0)

        # 恢复飞控心跳，验证自动重连建立全新会话。
        bus.set_drop_from(ap, False)
        assert _wait_until(lambda: mav.connected, timeout=6.0), "恢复心跳后未自动重连"
        assert mav.require_drone() is not first_session

        # stop() 应确定性退订、销毁底层实例并快速返回。
        started = time.monotonic()
        mav.stop(timeout=3.0)
        elapsed = time.monotonic() - started
        assert not mav.connected
        assert elapsed < 1.5, f"stop() 释放过慢：{elapsed:.2f}s"
    finally:
        mav.stop(timeout=3.0)
        bus.close()
        ap.destroy()
        ap_cfg.destroy()


def test_drone_controller_raw_mission_upload_readback_and_start_mission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``DroneController`` 通过真实 ``MissionRaw`` ↔ ``MissionRawServer`` 完成上传、回读与启动。"""
    bus = _RawBus()
    _bind_mavsdk_thread_to_bus(monkeypatch, bus)
    ap_cfg, ap, component = _create_raw_autopilot(bus)
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    mav = MavsdkThread(
        broker=broker,
        system_address="raw://",
        connect_timeout=5.0,
        reconnect=False,
        enable_timesync=False,
        source_time_alignment=False,
    )
    try:
        mission_server = MissionRawServer(component)
        action_server = ActionServer(component)
        action_server.set_allowable_flight_modes(
            AllowableFlightModes(True, True, True, True, True, True, True)
        )

        incoming_counts: list[int] = []
        current_items: list[int] = []
        mode_changes: list[ServerFlightMode] = []
        mission_server.subscribe_incoming_mission(
            lambda _res, plan, _ud=None: incoming_counts.append(len(plan.mission_items))
        )
        mission_server.subscribe_current_item_changed(
            lambda item, _ud=None: current_items.append(int(item.seq))
        )
        action_server.subscribe_flight_mode_change(
            lambda _res, mode, _ud=None: mode_changes.append(mode)
        )

        session = mav.connect(timeout=6.0)
        assert not hasattr(session, "mission"), "会话不应再实例化冗余 Mission 插件"

        controller = DroneController(mav, timeout=5.0)
        plan = (
            MissionItem.waypoint(47.0, 8.0, 20.0),
            MissionItem.waypoint(47.001, 8.001, 25.0),
        )
        uploaded = controller.upload_mission(plan)
        assert uploaded == 2
        assert _wait_until(lambda: incoming_counts == [2], timeout=3.0)

        controller.start_mission()
        assert _wait_until(lambda: ServerFlightMode.MISSION in mode_changes, timeout=3.0)
        assert 0 in current_items, "启动前必须先将当前任务项复位至第 0 项"
    finally:
        mav.stop(timeout=3.0)
        bus.close()
        ap.destroy()
        ap_cfg.destroy()


def test_mission_raw_is_mission_finished_boundary_own_upload_vs_external_client() -> None:
    """对照固定 ``MissionRaw.is_mission_finished()`` 边界：本端上传为 True，外部未下载客户端恒为 False。"""
    bus = _RawBus()
    ap_cfg, ap, component = _create_raw_autopilot(bus)
    uploader_cfg = Configuration.create_manual(245, 190, True)
    observer_cfg = Configuration.create_manual(246, 190, True)
    uploader = Mavsdk(uploader_cfg)
    observer = Mavsdk(observer_cfg)
    try:
        uploader.add_any_connection_with_handle("raw://")
        observer.add_any_connection_with_handle("raw://")
        bus.attach(uploader)
        bus.attach(observer)

        mission_server = MissionRawServer(component)
        mission_server.subscribe_incoming_mission(lambda _res, _plan, _ud=None: None)

        sys_uploader = uploader.first_autopilot(5.0)
        sys_observer = observer.first_autopilot(5.0)
        assert sys_uploader is not None and sys_observer is not None

        mr_uploader = MissionRaw(sys_uploader)
        mr_observer = MissionRaw(sys_observer)
        items = [
            RawMissionItem(
                seq=0,
                frame=3,
                command=16,
                current=1,
                autocontinue=1,
                x=470_000_000,
                y=80_000_000,
                z=20.0,
                mission_type=0,
            ),
            RawMissionItem(
                seq=1,
                frame=3,
                command=16,
                current=0,
                autocontinue=1,
                x=470_010_000,
                y=80_000_000,
                z=20.0,
                mission_type=0,
            ),
        ]
        mr_uploader.upload_mission(items)
        assert _wait_until(lambda: mr_uploader.mission_progress().total == 2, timeout=3.0)

        # 飞控依次完成两个任务项。
        mission_server.set_current_item_complete()
        assert _wait_until(lambda: mr_uploader.mission_progress().current == 1, timeout=3.0)
        assert mr_uploader.is_mission_finished() is False

        mission_server.set_current_item_complete()
        assert _wait_until(lambda: mr_uploader.is_mission_finished() is True, timeout=3.0)
        uploader_progress = mr_uploader.mission_progress()
        assert (uploader_progress.current, uploader_progress.total) == (2, 2)

        # 外部新客户端未执行 download_mission 前，total 恒为 0 且 is_mission_finished 为 False。
        assert _wait_until(lambda: mr_observer.mission_progress().current == 2, timeout=3.0)
        observer_progress = mr_observer.mission_progress()
        assert observer_progress.total == 0
        assert mr_observer.is_mission_finished() is False
    finally:
        bus.close()
        observer.destroy()
        uploader.destroy()
        ap.destroy()
        observer_cfg.destroy()
        uploader_cfg.destroy()
        ap_cfg.destroy()


def test_mavlink_direct_source_time_alignment_and_quaternion_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实 ``MavlinkDirect`` 接收 ``LOCAL_POSITION_NED`` 源时标与四元数姿态流并完成对齐插值。"""
    bus = _RawBus()
    _bind_mavsdk_thread_to_bus(monkeypatch, bus)
    ap_cfg, ap, _component = _create_raw_autopilot(bus)
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=True)
    mav = MavsdkThread(
        broker=broker,
        system_address="raw://",
        connect_timeout=5.0,
        reconnect=False,
        enable_timesync=False,
        source_time_alignment=True,
    )
    try:
        mav.connect(timeout=6.0)
        assert _wait_until(lambda: len(ap.get_systems()) > 0, timeout=3.0)
        ap_direct = MavlinkDirect(ap.get_systems()[0])

        # 发送第 1 组同源时标（1000 ms）的位置与单位四元数。
        ap_direct.send_message(
            MavlinkMessage(
                "LOCAL_POSITION_NED",
                1,
                1,
                0,
                0,
                json.dumps(
                    {
                        "time_boot_ms": 1000,
                        "x": 10.0,
                        "y": 20.0,
                        "z": -30.0,
                        "vx": 20.0,
                        "vy": 0.0,
                        "vz": 0.0,
                    }
                ),
            )
        )
        ap_direct.send_message(
            MavlinkMessage(
                "ATTITUDE_QUATERNION",
                1,
                1,
                0,
                0,
                json.dumps(
                    {
                        "time_boot_ms": 1000,
                        "q1": 1.0,
                        "q2": 0.0,
                        "q3": 0.0,
                        "q4": 0.0,
                        "rollspeed": 0.0,
                        "pitchspeed": 0.0,
                        "yawspeed": 0.0,
                        "repr_offset_q": [0.0, 0.0, 0.0, 0.0],
                    }
                ),
            )
        )
        assert _wait_until(
            lambda: (
                broker.get_snapshot().position_timestamp_us == 1_000_000
                and broker.get_snapshot().quaternion_timestamp_us == 1_000_000
            ),
            timeout=3.0,
        )
        t1 = broker.get_snapshot().quaternion_received_at
        assert t1 is not None

        time.sleep(0.05)

        # 发送第 2 组同源时标（1100 ms）的位置与绕 Z 轴 90° 四元数。
        half_sqrt2 = math.sqrt(0.5)
        ap_direct.send_message(
            MavlinkMessage(
                "LOCAL_POSITION_NED",
                1,
                1,
                0,
                0,
                json.dumps(
                    {
                        "time_boot_ms": 1100,
                        "x": 12.0,
                        "y": 20.0,
                        "z": -30.0,
                        "vx": 20.0,
                        "vy": 0.0,
                        "vz": 0.0,
                    }
                ),
            )
        )
        ap_direct.send_message(
            MavlinkMessage(
                "ATTITUDE_QUATERNION",
                1,
                1,
                0,
                0,
                json.dumps(
                    {
                        "time_boot_ms": 1100,
                        "q1": half_sqrt2,
                        "q2": 0.0,
                        "q3": 0.0,
                        "q4": half_sqrt2,
                        "rollspeed": 0.0,
                        "pitchspeed": 0.0,
                        "yawspeed": 0.0,
                        "repr_offset_q": [0.0, 0.0, 0.0, 0.0],
                    }
                ),
            )
        )
        assert _wait_until(
            lambda: (
                broker.get_snapshot().position_timestamp_us == 1_100_000
                and broker.get_snapshot().quaternion_timestamp_us == 1_100_000
            ),
            timeout=3.0,
        )
        latest = broker.get_snapshot()
        assert latest.north_m == pytest.approx(12.0)
        assert latest.east_m == pytest.approx(20.0)
        assert latest.down_m == pytest.approx(-30.0)
        assert latest.quaternion_w == pytest.approx(half_sqrt2, abs=1e-4)
        assert latest.quaternion_z == pytest.approx(half_sqrt2, abs=1e-4)
        assert (
            latest.quaternion_w is not None
            and latest.quaternion_x is not None
            and latest.quaternion_y is not None
            and latest.quaternion_z is not None
            and latest.roll_deg is not None
            and latest.pitch_deg is not None
            and latest.yaw_deg is not None
        )
        assert (latest.roll_deg, latest.pitch_deg, latest.yaw_deg) == pytest.approx(
            quaternion_to_euler_deg(
                latest.quaternion_w,
                latest.quaternion_x,
                latest.quaternion_y,
                latest.quaternion_z,
            ),
            abs=1e-6,
        )
        assert latest.yaw_deg == pytest.approx(90.0, abs=1e-2)
        t2 = latest.quaternion_received_at
        assert t2 is not None and t2 > t1

        aligned = broker.get_snapshot_at((t1 + t2) / 2.0, mode="interpolate")
        assert aligned is not None
        assert aligned.alignment_source_timestamp_us is not None
        assert 1_000_000 <= aligned.alignment_source_timestamp_us <= 1_100_000
        assert aligned.north_m == pytest.approx(11.0, abs=0.2)
        assert aligned.yaw_deg == pytest.approx(45.0, abs=2.0)
        assert (
            aligned.quaternion_w is not None
            and aligned.quaternion_x is not None
            and aligned.quaternion_y is not None
            and aligned.quaternion_z is not None
            and aligned.roll_deg is not None
            and aligned.pitch_deg is not None
            and aligned.yaw_deg is not None
        )
        assert (aligned.roll_deg, aligned.pitch_deg, aligned.yaw_deg) == pytest.approx(
            quaternion_to_euler_deg(
                aligned.quaternion_w,
                aligned.quaternion_x,
                aligned.quaternion_y,
                aligned.quaternion_z,
            ),
            abs=1e-6,
        )

        # 再发送一组三维耦合姿态四元数（不发送欧拉角 ATTITUDE），验证自动派生全部三个欧拉角。
        hr, hp, hy = math.radians(20.0) / 2.0, math.radians(-15.0) / 2.0, math.radians(60.0) / 2.0
        cr, sr = math.cos(hr), math.sin(hr)
        cp, sp = math.cos(hp), math.sin(hp)
        cy, sy = math.cos(hy), math.sin(hy)
        q1 = cr * cp * cy + sr * sp * sy
        q2 = sr * cp * cy - cr * sp * sy
        q3 = cr * sp * cy + sr * cp * sy
        q4 = cr * cp * sy - sr * sp * cy
        ap_direct.send_message(
            MavlinkMessage(
                "ATTITUDE_QUATERNION",
                1,
                1,
                0,
                0,
                json.dumps(
                    {
                        "time_boot_ms": 1200,
                        "q1": q1,
                        "q2": q2,
                        "q3": q3,
                        "q4": q4,
                        "rollspeed": 0.0,
                        "pitchspeed": 0.0,
                        "yawspeed": 0.0,
                        "repr_offset_q": [0.0, 0.0, 0.0, 0.0],
                    }
                ),
            )
        )
        assert _wait_until(
            lambda: broker.get_snapshot().quaternion_timestamp_us == 1_200_000,
            timeout=3.0,
        )
        coupled = broker.get_snapshot()
        assert (
            coupled.quaternion_w is not None
            and coupled.quaternion_x is not None
            and coupled.quaternion_y is not None
            and coupled.quaternion_z is not None
            and coupled.roll_deg is not None
            and coupled.pitch_deg is not None
            and coupled.yaw_deg is not None
        )
        assert (coupled.roll_deg, coupled.pitch_deg, coupled.yaw_deg) == pytest.approx(
            quaternion_to_euler_deg(
                coupled.quaternion_w,
                coupled.quaternion_x,
                coupled.quaternion_y,
                coupled.quaternion_z,
            ),
            abs=1e-6,
        )
        assert coupled.roll_deg == pytest.approx(20.0, abs=1e-2)
        assert coupled.pitch_deg == pytest.approx(-15.0, abs=1e-2)
        assert coupled.yaw_deg == pytest.approx(60.0, abs=1e-2)
    finally:
        mav.stop(timeout=3.0)
        bus.close()
        ap.destroy()
        ap_cfg.destroy()


def test_forwarding_option_on_bridges_autopilot_airdrop_and_third_party_gcs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ForwardingOption.ON`` 应打通 AP ↔ ``MavsdkThread`` ↔ 第三方地面站双向转发。

    MAVSDK 单实例仅允许一条 ``raw://`` 连接，因此 AP ↔ ``MavsdkThread`` 走内存
    ``raw://``，``MavsdkThread`` ↔ 第三方 GCS 走操作系统分配的临时回环端口并在
    ``finally`` 中立即销毁释放。
    """
    bus = _RawBus()
    _bind_mavsdk_thread_to_bus(monkeypatch, bus)
    ap_cfg, ap, component = _create_raw_autopilot(bus)
    port = _allocate_loopback_udp_port()

    gcs_cfg = Configuration.create_manual(246, 190, True)
    gcs = Mavsdk(gcs_cfg)
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    mav = MavsdkThread(
        broker=broker,
        system_address="raw://",
        forward_addresses=(f"udpout://127.0.0.1:{port}",),
        connect_timeout=5.0,
        reconnect=False,
        enable_timesync=False,
        source_time_alignment=False,
    )
    try:
        mission_server = MissionRawServer(component)
        received_missions: list[int] = []
        mission_server.subscribe_incoming_mission(
            lambda _res, plan, _ud=None: received_missions.append(len(plan.mission_items))
        )

        gcs.add_any_connection_with_handle(f"udpin://127.0.0.1:{port}")
        mav.connect(timeout=6.0)
        assert mav.connected

        # 第三方 GCS 经 airdrop 转发发现飞控，并反向经 airdrop 上传航线到飞控。
        gcs_ap = gcs.first_autopilot(5.0)
        assert gcs_ap is not None and gcs_ap.get_system_id() == 1
        gcs_mission = MissionRaw(gcs_ap)
        gcs_mission.upload_mission(
            [
                RawMissionItem(
                    seq=0,
                    frame=3,
                    command=16,
                    current=1,
                    autocontinue=1,
                    x=470_000_000,
                    y=80_000_000,
                    z=30.0,
                    mission_type=0,
                )
            ]
        )
        assert _wait_until(lambda: received_missions == [1], timeout=3.0)
    finally:
        mav.stop(timeout=3.0)
        gcs.destroy()
        gcs_cfg.destroy()
        bus.close()
        ap.destroy()
        ap_cfg.destroy()


def test_mavsdk_log_subscribe_bridge_and_overflow_counter_in_live_session(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """真实 ``raw://`` 会话期间自动安装 ``mavsdk.log_subscribe`` 桥接并统计回调队列溢出。"""
    bus = _RawBus()
    _bind_mavsdk_thread_to_bus(monkeypatch, bus)
    ap_cfg, ap, _component = _create_raw_autopilot(bus)
    events: list[tuple[str, dict[str, Any]]] = []
    mav = MavsdkThread(
        broker=TelemetryBroker(history_interval=0.0, source_time_alignment=False),
        system_address="raw://",
        connect_timeout=5.0,
        reconnect=False,
        enable_timesync=False,
        source_time_alignment=False,
        on_event=lambda kind, data: events.append((kind, data)),
    )
    try:
        with caplog.at_level(logging.DEBUG, logger=SDK_LOGGER.name):
            mav.connect(timeout=6.0)
            assert mav.connected
            assert any(
                "MAVSDK version" in rec.message or "Discovered component" in rec.message
                for rec in caplog.records
            ), "真实 cmavsdk 日志应已桥接至 airdrop.telemetry.mavsdk"

            # 模拟 C++ 回调队列溢出日志，核验实例计数递增与限频事件落盘。
            for idx in range(4):
                assert (
                    handle_sdk_log(
                        LogLevel.WARN,
                        f"User callback queue overflown (sample {idx + 1})",
                        "mavsdk_impl.cpp",
                        200,
                    )
                    is True
                )
            assert mav.callback_overflow_count == 4
            overflow_counts = [
                data["count"] for kind, data in events if kind == "mavsdk_callback_overflow"
            ]
            assert overflow_counts == [1, 2, 4]
    finally:
        mav.stop(timeout=3.0)
        bus.close()
        ap.destroy()
        ap_cfg.destroy()

    # 会话停止释放桥接后，不再继续累计已退出实例的溢出计数。
    handle_sdk_log(LogLevel.WARN, "User callback queue overflown after stop", None, 0)
    assert mav.callback_overflow_count == 4
