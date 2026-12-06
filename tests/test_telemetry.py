"""MAVSDK 基础设施与遥测代理回归测试。

不需要真实飞控：遥测代理与模型采用最小替身构造数据，MAVSDK 线程验证纯同步启停、
连接转发装配、速率下发、会话销毁、日志桥接与回调溢出统计等关键不变量。
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from mavsdk import ForwardingOption, LogLevel, TimesyncStatus
from mavsdk.plugins.telemetry import FlightMode

from airdrop import Command, MavsdkThread, TelemetryBroker, TelemetrySnapshot
from airdrop.config import TelemetryConfig
from airdrop.georef.camera import euler_to_matrix
from airdrop.georef.project import quaternion_to_matrix
from airdrop.telemetry.models import quaternion_to_euler_deg


class Fake:
    """最小 MAVSDK 对象替身。

    测试按需动态挂载字段（如 ``p.latitude_deg = ...``），显式声明动态属性
    以满足静态类型检查器。
    """

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any: ...
        def __setattr__(self, name: str, value: Any) -> None: ...


def make_position(lat, lon, abs_alt, rel_alt):
    p = Fake()
    p.latitude_deg = lat
    p.longitude_deg = lon
    p.absolute_altitude_m = abs_alt
    p.relative_altitude_m = rel_alt
    return p


def make_quat(
    w: float,
    x: float,
    y: float,
    z: float,
    ts_us: int | None = None,
) -> Fake:
    q = Fake()
    q.w = w
    q.x = x
    q.y = y
    q.z = z
    if ts_us is not None:
        q.timestamp_us = ts_us
    return q


def euler_to_quat_tuple(
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> tuple[float, float, float, float]:
    """按 3-2-1（Z-Y-X）约定将欧拉角转换为单位四元数 ``(w, x, y, z)``。"""
    half_r = math.radians(roll_deg) * 0.5
    half_p = math.radians(pitch_deg) * 0.5
    half_y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(half_r), math.sin(half_r)
    cp, sp = math.cos(half_p), math.sin(half_p)
    cy, sy = math.cos(half_y), math.sin(half_y)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def make_quat_from_euler(
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    ts_us: int | None = None,
) -> Fake:
    w, x, y, z = euler_to_quat_tuple(roll_deg, pitch_deg, yaw_deg)
    return make_quat(w, x, y, z, ts_us=ts_us)


def make_wind(x, y, z, alt_msl=100.0):
    """MAVSDK ``Wind`` 的字段名是 ``wind_x/y/z_ned_m_s``（x=北、y=东、z=地）。"""
    w = Fake()
    w.wind_x_ned_m_s = x
    w.wind_y_ned_m_s = y
    w.wind_z_ned_m_s = z
    w.wind_altitude_msl_m = alt_msl
    return w


def test_wind_fields_are_published_and_interpolated(broker: TelemetryBroker) -> None:
    """风估计是可选流，进入快照后应与其他数值字段一样支持查询与线性内插。"""
    assert broker.get_snapshot().wind_north_m_s is None, "没有风估计时应当是 None"

    s1 = broker.update_wind(make_wind(2.0, -1.0, 0.5))
    assert broker.get_snapshot().wind_north_m_s == pytest.approx(2.0)
    assert broker.get_snapshot().wind_east_m_s == pytest.approx(-1.0)
    assert broker.get_snapshot().wind_down_m_s == pytest.approx(0.5)

    time.sleep(0.01)
    s2 = broker.update_wind(make_wind(6.0, -3.0, 1.5))
    mid = (s1.timestamp + s2.timestamp) / 2
    interp = broker.get_snapshot_at(mid, mode="interpolate")
    assert interp is not None
    assert interp.wind_north_m_s == pytest.approx(4.0, abs=0.5), "风也该线性内插"
    assert interp.wind_east_m_s == pytest.approx(-2.0, abs=0.5)


def test_wind_fields_survive_json_round_trip() -> None:
    """回放依赖 as_dict 重建快照，风估计字段必须完整保留。"""
    snapshot = TelemetrySnapshot(timestamp=1.0)
    snapshot.update_wind(make_wind(3.0, 4.0, 0.0))
    payload = json.loads(json.dumps(snapshot.as_dict()))
    assert payload["wind_north_m_s"] == pytest.approx(3.0)
    assert payload["wind_east_m_s"] == pytest.approx(4.0)
    restored = TelemetrySnapshot(
        **{k: v for k, v in payload.items() if k in TelemetrySnapshot.__dataclass_fields__}
    )
    assert restored.wind_north_m_s == pytest.approx(3.0)


def test_flight_mode_int_enum_maps_to_name_not_integer(broker: TelemetryBroker) -> None:
    """MAVSDK 4.x ``FlightMode`` 为 ``IntEnum``，必须映射为枚举名而非数字字符串。"""
    assert str(FlightMode.MISSION) == "4"

    broker.update_flight_mode(FlightMode.MISSION)
    assert broker.get_snapshot().flight_mode == "MISSION"

    broker.update_flight_mode(FlightMode.HOLD)
    assert broker.get_snapshot().flight_mode == "HOLD"

    broker.update_flight_mode(SimpleNamespace(name="RETURN_TO_LAUNCH"))
    assert broker.get_snapshot().flight_mode == "RETURN_TO_LAUNCH"

    broker.update_flight_mode("FlightMode.LAND")
    assert broker.get_snapshot().flight_mode == "LAND"


def test_timesync_status_published_round_tripped_and_never_interpolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TIMESYNC 状态进入快照并可 JSON 往返，但离散与纳秒字段绝不参与线性插值。"""
    import airdrop.telemetry.broker as broker_mod

    broker = TelemetryBroker(history_maxlen=64, history_interval=0.0)
    empty = broker.get_snapshot()
    assert empty.timesync_synced is None
    assert empty.timesync_offset_ns is None
    assert empty.timesync_rtt_ns is None
    assert empty.timesync_received_at is None

    s1 = broker.update_timesync_status(
        TimesyncStatus(synced=True, offset_ns=1_500_000, rtt_ns=250_000)
    )
    assert s1.timesync_synced is True
    assert s1.timesync_offset_ns == 1_500_000
    assert s1.timesync_rtt_ns == 250_000
    assert s1.timesync_received_at == s1.timestamp

    # 其他遥测流更新不应刷新 timesync_received_at。
    after_pos = broker.update_global_position(make_position(47.0, 8.0, 500.0, 10.0))
    assert after_pos.timesync_received_at == s1.timesync_received_at

    time.sleep(0.01)
    s2 = broker.update_timesync_status(
        TimesyncStatus(synced=False, offset_ns=3_500_000, rtt_ns=950_000)
    )
    mid = broker.get_snapshot_at((s1.timestamp + s2.timestamp) / 2, mode="interpolate")
    assert mid is not None
    assert mid.timesync_synced is True
    assert type(mid.timesync_offset_ns) is int
    assert mid.timesync_offset_ns == 1_500_000
    assert type(mid.timesync_rtt_ns) is int
    assert mid.timesync_rtt_ns == 250_000
    assert mid.timesync_received_at == s1.timesync_received_at

    # 外推取右端原值，同样保持离散类型。
    extrap = broker.get_snapshot_at(s2.timestamp + 1.0, mode="interpolate")
    assert extrap is not None
    assert extrap.timesync_synced is False
    assert extrap.timesync_offset_ns == 3_500_000
    assert extrap.timesync_rtt_ns == 950_000

    # JSON 往返保留全部 4 个字段。
    payload = json.loads(json.dumps(s1.as_dict()))
    restored = TelemetrySnapshot(
        **{k: v for k, v in payload.items() if k in TelemetrySnapshot.__dataclass_fields__}
    )
    assert restored.timesync_synced is True
    assert restored.timesync_offset_ns == 1_500_000
    assert restored.timesync_rtt_ns == 250_000
    assert restored.timesync_received_at == pytest.approx(s1.timesync_received_at)

    # 墙钟回退时，非 timesync 流更新必须清空陈旧的 timesync_received_at。
    wall = iter((200.0, 199.0))
    mono = iter((10.0, 10.1))
    monkeypatch.setattr(
        broker_mod,
        "time",
        SimpleNamespace(
            time=lambda: next(wall),
            monotonic=lambda: next(mono),
            strftime=time.strftime,
            localtime=time.localtime,
        ),
    )
    rollback_broker = TelemetryBroker(history_maxlen=16, history_interval=0.0)
    first = rollback_broker.update_timesync_status(
        TimesyncStatus(synced=True, offset_ns=100, rtt_ns=50)
    )
    assert first.timesync_received_at == 200.0
    second = rollback_broker.update_global_position(make_position(47.0, 8.0, 500.0, 10.0))
    assert second.timesync_received_at is None


def test_in_air_stream_is_published_to_the_snapshot(broker: TelemetryBroker) -> None:
    """``in_air`` 是可选流，未收到数据时必须保持 ``None`` 而非默认 ``False``。"""
    assert broker.get_snapshot().in_air is None, "没有这条流时必须是 None，别默认 False"

    pushed: list[bool | None] = []
    broker.subscribe(lambda snapshot: pushed.append(snapshot.in_air))

    broker.update_in_air(True)
    assert broker.get_snapshot().in_air is True
    assert broker._history[-1].in_air is True, "也要进历史，回放/按时刻查询才看得到"

    broker.update_in_air(0)  # 飞控侧偶尔给 0/1，统一按 bool 归一
    assert broker.get_snapshot().in_air is False
    nearest = broker.get_snapshot_at(time.time(), mode="nearest")
    assert nearest is not None and nearest.in_air is False
    assert pushed[-2:] == [True, False], "订阅推送也要带上这个字段"


def test_in_air_survives_json_round_trip() -> None:
    """回放依赖 ``as_dict`` 重建快照，``in_air`` 字段必须完整保留。"""
    snapshot = TelemetrySnapshot(timestamp=1.0, in_air=True)
    payload = json.loads(json.dumps(snapshot.as_dict()))
    assert payload["in_air"] is True
    restored = TelemetrySnapshot(
        **{k: v for k, v in payload.items() if k in TelemetrySnapshot.__dataclass_fields__}
    )
    assert restored.in_air is True


def test_position_velocity_receive_time_is_only_refreshed_by_its_stream(
    broker: TelemetryBroker,
) -> None:
    position = SimpleNamespace(north_m=1.0, east_m=2.0, down_m=-3.0)
    velocity = SimpleNamespace(north_m_s=4.0, east_m_s=5.0, down_m_s=6.0)
    received = broker.update_local_position_velocity(position, velocity)
    assert received.position_velocity_received_at == received.timestamp

    refreshed = broker.update_attitude_quaternion(make_quat_from_euler(1.0, 2.0, 3.0))
    assert refreshed.timestamp >= received.timestamp
    assert refreshed.position_velocity_received_at == received.position_velocity_received_at
    nearest = broker.get_snapshot_at(refreshed.timestamp, mode="nearest")
    assert nearest is not None
    assert nearest.position_velocity_received_at == received.position_velocity_received_at

    broker.reset()
    assert broker.get_snapshot().position_velocity_received_at is None


def test_complete_offline_publish_infers_position_velocity_receive_time() -> None:
    snapshot = TelemetrySnapshot(
        timestamp=123.0,
        north_m=1.0,
        east_m=2.0,
        down_m=3.0,
        vx_m_s=4.0,
        vy_m_s=5.0,
        vz_m_s=6.0,
    )
    published = TelemetryBroker().publish(snapshot)
    assert published.position_velocity_received_at == 123.0


def test_broker_snapshot_interpolation_subscribe(broker: TelemetryBroker, received: list) -> None:
    s1 = broker.update_global_position(make_position(47.0, 8.0, 500.0, 10.0))

    snap = broker.get_snapshot()
    assert snap.latitude_deg == 47.0
    snap.latitude_deg = 0.0  # 修改副本不影响仓库
    assert broker.get_snapshot().latitude_deg == 47.0

    time.sleep(0.01)
    s2 = broker.update_global_position(make_position(49.0, 9.0, 600.0, 20.0))

    # 线性内插
    mid = (s1.timestamp + s2.timestamp) / 2
    interp = broker.get_snapshot_at(mid, mode="interpolate")
    assert interp is not None
    assert interp.latitude_deg is not None
    assert 47.4 < interp.latitude_deg < 48.6

    # nearest
    nearest = broker.get_snapshot_at(s1.timestamp, mode="nearest")
    assert nearest is not None and nearest.latitude_deg == 47.0

    # 订阅推送（前两次 yaw 为 None）
    assert received == [None, None]
    broker.update_attitude_quaternion(make_quat_from_euler(1.0, 2.0, 90.0, ts_us=123))
    assert received[-1] == pytest.approx(90.0, abs=1e-6)

    broker.reset()
    assert broker.get_snapshot_at(time.time()) is None
    assert not broker.get_snapshot().is_valid()


def test_wait_next_snapshot(broker: TelemetryBroker) -> None:
    got: list = []

    def waiter() -> None:
        got.append(
            broker.wait_next_snapshot(
                timeout=2.0,
                predicate=lambda s: s.roll_deg is not None and s.roll_deg > 5,
            )
        )

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.1)
    broker.update_attitude_quaternion(make_quat_from_euler(10.0, 0.0, 45.0, ts_us=456))
    thread.join(timeout=3.0)

    assert got and got[0] is not None
    assert got[0].roll_deg == pytest.approx(10.0, abs=1e-6)
    assert got[0].yaw_deg == pytest.approx(45.0, abs=1e-6)


def test_query_mode_validation(broker: TelemetryBroker) -> None:
    broker.update_global_position(make_position(47.0, 8.0, 500.0, 10.0))
    with pytest.raises(ValueError, match="不支持的查询模式"):
        broker.get_snapshot_at(time.time(), mode="bilinear")
    empty = TelemetryBroker()
    with pytest.raises(ValueError, match="不支持的查询模式"):
        empty.get_snapshot_at(time.time(), mode="bilinear")
    assert empty.get_snapshot_at(time.time(), mode="nearest") is None


def test_history_throttle() -> None:
    broker = TelemetryBroker(history_maxlen=100, history_interval=0.05)
    for i in range(5):
        broker.update_global_position(make_position(47.0 + i, 8.0, 500.0, 10.0))
    assert len(broker._history) == 1

    time.sleep(0.06)
    broker.update_global_position(make_position(52.0, 8.0, 500.0, 10.0))
    assert len(broker._history) == 2
    assert broker.get_snapshot().latitude_deg == 52.0

    broker.reset()
    broker.update_global_position(make_position(47.0, 8.0, 500.0, 10.0))
    assert len(broker._history) == 1


def test_angle_wrap_interpolation() -> None:
    broker = TelemetryBroker(history_maxlen=100, history_interval=0.0)
    s1 = broker.update_attitude_quaternion(make_quat_from_euler(0.0, 0.0, 179.0, ts_us=1))
    time.sleep(0.01)
    s2 = broker.update_attitude_quaternion(make_quat_from_euler(0.0, 0.0, -179.0, ts_us=2))

    # 179° 与 -179° 的中点应接近 ±180°，而不是朴素线性插值得到的 0°
    snap = broker.get_snapshot_at((s1.timestamp + s2.timestamp) / 2)
    assert snap is not None and snap.yaw_deg is not None
    assert abs(abs(snap.yaw_deg) - 180.0) < 1.0
    assert (
        snap.roll_deg is not None
        and snap.pitch_deg is not None
        and snap.quaternion_w is not None
        and snap.quaternion_x is not None
        and snap.quaternion_y is not None
        and snap.quaternion_z is not None
    )
    assert np.allclose(
        euler_to_matrix(snap.roll_deg, snap.pitch_deg, snap.yaw_deg),
        quaternion_to_matrix(
            snap.quaternion_w, snap.quaternion_x, snap.quaternion_y, snap.quaternion_z
        ),
        atol=1e-9,
    )


def test_wall_clock_regression_does_not_freeze_or_corrupt_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """墙钟回退时不得让历史停写或留下乱序样本。"""
    import airdrop.telemetry.broker as broker_mod

    base = 1_700_000_000.0
    wall = {"t": base}
    mono = {"t": 1000.0}
    monkeypatch.setattr(
        broker_mod,
        "time",
        SimpleNamespace(
            time=lambda: wall["t"],
            monotonic=lambda: mono["t"],
            strftime=time.strftime,
            localtime=time.localtime,
        ),
    )
    broker = TelemetryBroker(history_maxlen=200, history_interval=0.1)
    for i in range(20):
        wall["t"] = base + i * 0.1
        mono["t"] = 1000.0 + i * 0.1
        broker.update_global_position(make_position(30.0 + i * 0.001, 8.0, 500.0, 10.0))
    assert len(broker._history) > 5, "正常情况下历史应当增长"

    # 墙钟回退 1 小时，单调钟照常前进。
    for i in range(20):
        wall["t"] = base - 3600.0 + i * 0.1
        mono["t"] = 1002.0 + i * 0.1
        broker.update_global_position(make_position(31.0 + i * 0.001, 8.0, 500.0, 10.0))

    stamps = [s.timestamp for s in broker._history]
    assert stamps == sorted(stamps), f"历史乱序：{stamps}"
    assert len(broker._history) > 5, "墙钟回退后历史停写了（节流判据用错了时钟）"


def test_late_origin_results_cannot_overwrite_a_new_connection() -> None:
    """旧会话迟到的原点查询结果不得覆盖新会话的 NED 原点。"""
    broker = TelemetryBroker()
    mav = MavsdkThread(broker=broker)
    origin_a = SimpleNamespace(latitude_deg=1.0, longitude_deg=2.0, altitude_m=3.0)
    origin_a_late_publish = SimpleNamespace(latitude_deg=11.0, longitude_deg=12.0, altitude_m=13.0)
    origin_a_late_query = SimpleNamespace(latitude_deg=21.0, longitude_deg=22.0, altitude_m=23.0)
    origin_b = SimpleNamespace(latitude_deg=31.0, longitude_deg=32.0, altitude_m=33.0)

    drone_a = Fake()
    drone_a.telemetry = Fake()
    drone_a.telemetry.get_gps_global_origin = lambda: origin_a
    mav._drone = cast(Any, drone_a)
    assert not mav.connected
    assert mav._publish_origin(drone_a) is True
    assert broker.get_snapshot().origin_latitude_deg == 1.0

    started = [threading.Event(), threading.Event()]
    releases = [threading.Event(), threading.Event()]
    late_results = [origin_a_late_publish, origin_a_late_query]
    index_lock = threading.Lock()
    call_index = 0

    def delayed_origin() -> Any:
        nonlocal call_index
        with index_lock:
            idx = call_index
            call_index += 1
        started[idx].set()
        releases[idx].wait(timeout=2.0)
        return late_results[idx]

    drone_a.telemetry.get_gps_global_origin = delayed_origin

    publish_future: concurrent.futures.Future[bool] = concurrent.futures.Future()
    query_future: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def run_old_publish() -> None:
        try:
            publish_future.set_result(mav._publish_origin(drone_a))
        except BaseException as exc:  # noqa: BLE001 - 透传线程异常
            publish_future.set_exception(exc)

    def run_old_query() -> None:
        try:
            query_future.set_result(mav._query_origin())
        except BaseException as exc:  # noqa: BLE001 - 透传线程异常
            query_future.set_exception(exc)

    t1 = threading.Thread(target=run_old_publish, daemon=True)
    t2 = threading.Thread(target=run_old_query, daemon=True)
    t1.start()
    t2.start()
    try:
        assert started[0].wait(1.0) and started[1].wait(1.0)

        # 模拟 A 会话结束、清空代理并建立全新 B 会话。
        mav._drone = None
        broker.reset()
        drone_b = Fake()
        drone_b.telemetry = Fake()
        drone_b.telemetry.get_gps_global_origin = lambda: origin_b
        mav._drone = cast(Any, drone_b)
        assert mav._publish_origin(drone_b) is True
        assert mav._query_origin() is origin_b
        assert broker.get_snapshot().origin_latitude_deg == 31.0

        releases[0].set()
        releases[1].set()
        assert publish_future.result(timeout=1.0) is False
        with pytest.raises(RuntimeError, match="原点查询所属连接已结束"):
            query_future.result(timeout=1.0)
        snapshot = broker.get_snapshot()
        assert snapshot.origin_latitude_deg == 31.0
        assert snapshot.origin_longitude_deg == 32.0
        assert snapshot.origin_altitude_m == 33.0
    finally:
        releases[0].set()
        releases[1].set()
        t1.join(timeout=1.0)
        t2.join(timeout=1.0)


def test_stop_takes_the_supervisor_lock_that_connect_holds() -> None:
    """``stop()`` 必须与 ``connect()`` 共享 ``_supervisor_lock``，防止并发拉起新监督线程。"""
    mav = MavsdkThread(reconnect=False)
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def blocker() -> None:
        with mav._supervisor_lock:
            entered.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=blocker, daemon=True)
    holder.start()
    assert entered.wait(timeout=5.0), "前置条件：先占住 _supervisor_lock"

    def stopper() -> None:
        mav.stop(timeout=0.1)
        done.set()

    worker = threading.Thread(target=stopper, daemon=True)
    worker.start()
    time.sleep(0.2)
    assert not done.is_set(), "stop() 没有等 _supervisor_lock —— 与 connect() 存在竞态"

    release.set()
    assert done.wait(timeout=5.0), "释放锁后 stop() 应当完成"
    holder.join(timeout=2.0)
    worker.join(timeout=2.0)


def test_broker_history_is_discarded_when_a_session_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """会话一结束即清空遥测代理历史，重连窗口内不得继续拿旧历史外推。"""
    from airdrop.telemetry import mavsdk_thread as mt

    broker = TelemetryBroker(history_maxlen=50, history_interval=0.0)
    mav = mt.MavsdkThread(broker=broker, reconnect=False)
    broker.publish(TelemetrySnapshot(timestamp=100.0, north_m=1.0))
    broker.publish(TelemetrySnapshot(timestamp=100.1, north_m=2.0))
    assert broker.history_span() is not None, "前置条件：会话期间历史是有的"

    destroyed_configs: list[bool] = []

    class FakeConfig:
        @classmethod
        def create_with_component_type(cls, _comp_type: Any) -> FakeConfig:
            return cls()

        def destroy(self) -> None:
            destroyed_configs.append(True)

    def boom(_cfg: Any) -> Any:
        raise RuntimeError("模拟原生会话创建失败")

    monkeypatch.setattr(mt, "Configuration", FakeConfig)
    monkeypatch.setattr(mt, "Mavsdk", boom)
    monkeypatch.setattr(mt, "acquire_sdk_log_bridge", lambda _cb=None: lambda: None)

    mav._serve("udpin://0.0.0.0:14540")

    assert broker.history_span() is None, "会话结束后历史必须已作废（不能跨会话外推）"
    assert mav.connected is False
    assert destroyed_configs == [True], "失败路径也必须释放 Configuration"


def test_discrete_fields_are_never_interpolated() -> None:
    """``in_air`` / ``mission_current`` / ``mission_total`` 均为离散量，不得参与线性插值。"""
    broker = TelemetryBroker(history_maxlen=100, history_interval=0.0)
    broker._history.append(
        TelemetrySnapshot(
            timestamp=1.0, in_air=True, mission_current=2, mission_total=4, roll_deg=10.0
        )
    )
    broker._history.append(
        TelemetrySnapshot(
            timestamp=2.0, in_air=False, mission_current=4, mission_total=4, roll_deg=20.0
        )
    )

    mid = broker.get_snapshot_at(1.5)
    assert mid is not None
    assert mid.in_air is True, f"in_air 内插成了 {mid.in_air!r}（必须是 bool）"
    assert isinstance(mid.mission_current, int)
    assert mid.mission_current == 2, f"mission_current 内插成了 {mid.mission_current!r}"
    assert mid.mission_total == 4
    assert mid.roll_deg == pytest.approx(15.0)

    after = broker.get_snapshot_at(3.0)
    assert after is not None and after.in_air is False


def test_quaternion_slerp() -> None:
    broker = TelemetryBroker(history_maxlen=100, history_interval=0.0)
    s1 = broker.update_attitude_quaternion(make_quat(1.0, 0.0, 0.0, 0.0))
    time.sleep(0.01)
    s2 = broker.update_attitude_quaternion(make_quat(0.0, 0.0, 0.0, 1.0))

    snap = broker.get_snapshot_at((s1.timestamp + s2.timestamp) / 2)
    assert snap is not None
    assert snap.quaternion_w == pytest.approx(math.sqrt(0.5), abs=0.01)
    assert snap.quaternion_z == pytest.approx(math.sqrt(0.5), abs=0.01)
    assert snap.quaternion_x is not None and snap.quaternion_y is not None
    norm = math.sqrt(
        snap.quaternion_w**2 + snap.quaternion_x**2 + snap.quaternion_y**2 + snap.quaternion_z**2
    )
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_quaternion_sign_flip() -> None:
    """q 与 -q 表示同一姿态：slerp 走最短路径，不能坍缩成零向量。"""
    broker = TelemetryBroker(history_maxlen=100, history_interval=0.0)
    s1 = broker.update_attitude_quaternion(make_quat(1.0, 0.0, 0.0, 0.0))
    time.sleep(0.01)
    s2 = broker.update_attitude_quaternion(make_quat(-1.0, 0.0, 0.0, 0.0))

    snap = broker.get_snapshot_at((s1.timestamp + s2.timestamp) / 2)
    assert snap is not None and snap.quaternion_w is not None
    assert abs(abs(snap.quaternion_w) - 1.0) < 0.01


def test_single_quaternion_architecture_removes_legacy_euler_interfaces() -> None:
    """姿态流收敛至单四元数后，不得残留欧拉角更新接口、独立欧拉时标与速率参数。"""
    assert not hasattr(TelemetrySnapshot, "update_attitude_euler")
    assert not hasattr(TelemetryBroker, "update_attitude_euler")
    assert "attitude_timestamp_us" not in TelemetrySnapshot.__dataclass_fields__
    assert not hasattr(MavsdkThread(), "attitude_rate_hz")


def test_quaternion_to_euler_deg_covers_sign_non_unit_wrap_and_gimbal_lock() -> None:
    """``quaternion_to_euler_deg`` 在反号、非单位、±180° 航向跨界与 ±90° 奇异点处均与旋转矩阵等价。"""
    regular_cases = [
        (0.0, 0.0, 0.0),
        (15.0, -20.0, 45.0),
        (-35.0, 42.0, -135.0),
        (170.0, 10.0, -175.0),
        # ±180° 航向跨界
        (0.0, 0.0, 179.9),
        (0.0, 0.0, -179.9),
        (0.0, 0.0, 180.0),
        (12.0, -8.0, 179.5),
        (12.0, -8.0, -179.5),
    ]
    for roll_deg, pitch_deg, yaw_deg in regular_cases:
        q = euler_to_quat_tuple(roll_deg, pitch_deg, yaw_deg)
        euler = quaternion_to_euler_deg(*q)
        neg_euler = quaternion_to_euler_deg(*(-c for c in q))
        scaled_euler = quaternion_to_euler_deg(*(3.7 * c for c in q))

        assert np.allclose(euler_to_matrix(*euler), quaternion_to_matrix(*q), atol=1e-9)
        assert np.allclose(euler_to_matrix(*neg_euler), quaternion_to_matrix(*q), atol=1e-9)
        assert scaled_euler == pytest.approx(euler, abs=1e-9)
        assert neg_euler == pytest.approx(euler, abs=1e-9)

    # 非单位四元数写入快照时应归一化存储，并同步派生一致的欧拉角。
    q_unit = euler_to_quat_tuple(18.0, -24.0, 132.0)
    snap = TelemetrySnapshot()
    snap.update_attitude_quaternion(make_quat(*(4.5 * c for c in q_unit), ts_us=789))
    assert snap.quaternion_timestamp_us == 789
    assert (
        snap.quaternion_w is not None
        and snap.quaternion_x is not None
        and snap.quaternion_y is not None
        and snap.quaternion_z is not None
        and snap.roll_deg is not None
        and snap.pitch_deg is not None
        and snap.yaw_deg is not None
    )
    stored_norm = math.hypot(
        snap.quaternion_w, snap.quaternion_x, snap.quaternion_y, snap.quaternion_z
    )
    assert stored_norm == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(
        euler_to_matrix(snap.roll_deg, snap.pitch_deg, snap.yaw_deg),
        quaternion_to_matrix(*q_unit),
        atol=1e-9,
    )

    # ±90° 俯仰万向节锁奇异点（含精确奇异点与近奇异点）均应给出有限值且旋转矩阵等价。
    exact_gimbal_cases = [
        (0.0, 90.0, 0.0),
        (25.0, 90.0, -40.0),
        (-60.0, 90.0, 130.0),
        (0.0, -90.0, 0.0),
        (35.0, -90.0, 70.0),
        (-110.0, -90.0, -150.0),
    ]
    for roll_deg, pitch_deg, yaw_deg in exact_gimbal_cases:
        q = euler_to_quat_tuple(roll_deg, pitch_deg, yaw_deg)
        for variant in (q, tuple(-c for c in q), tuple(2.5 * c for c in q)):
            got = quaternion_to_euler_deg(*variant)
            assert all(math.isfinite(angle) for angle in got)
            assert got[0] == pytest.approx(0.0, abs=1e-9)
            assert got[1] == pytest.approx(pitch_deg, abs=1e-9)
            assert np.allclose(euler_to_matrix(*got), quaternion_to_matrix(*variant), atol=1e-9)

    for roll_deg, pitch_deg, yaw_deg in (
        (18.0, 90.0 - 1e-7, -55.0),
        (-22.0, -90.0 + 1e-7, 125.0),
    ):
        q = euler_to_quat_tuple(roll_deg, pitch_deg, yaw_deg)
        got = quaternion_to_euler_deg(*q)
        assert all(math.isfinite(angle) for angle in got)
        assert np.allclose(euler_to_matrix(*got), quaternion_to_matrix(*q), atol=1e-6)


def test_invalid_quaternions_rejected_and_do_not_pollute_broker_history(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """零模长、近零与非有限四元数应被拒绝，代理侧仅限频告警且不污染快照和历史。"""
    invalid_samples = [
        (0.0, 0.0, 0.0, 0.0),
        (1e-13, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0, 0.0),
        (1.0, float("nan"), 0.0, 0.0),
        (float("inf"), 0.0, 0.0, 0.0),
        (0.0, 0.0, float("-inf"), 0.0),
    ]
    for bad in invalid_samples:
        with pytest.raises(ValueError):
            quaternion_to_euler_deg(*bad)
        snap = TelemetrySnapshot()
        with pytest.raises(ValueError):
            snap.update_attitude_quaternion(make_quat(*bad, ts_us=123))
        assert snap.quaternion_w is None and snap.yaw_deg is None

    broker = TelemetryBroker(history_maxlen=16, history_interval=0.0)
    valid = broker.update_attitude_quaternion(make_quat_from_euler(12.0, -18.0, 65.0, ts_us=1000))
    assert len(broker._history) == 1

    with caplog.at_level(logging.WARNING, logger="airdrop.telemetry.broker"):
        for idx, bad in enumerate(invalid_samples):
            returned = broker.update_attitude_quaternion(make_quat(*bad, ts_us=2000 + idx))
            assert returned.quaternion_w == valid.quaternion_w
            assert returned.quaternion_x == valid.quaternion_x
            assert returned.quaternion_y == valid.quaternion_y
            assert returned.quaternion_z == valid.quaternion_z
            assert returned.roll_deg == valid.roll_deg
            assert returned.pitch_deg == valid.pitch_deg
            assert returned.yaw_deg == valid.yaw_deg
            assert returned.quaternion_timestamp_us == 1000

    assert len(broker._history) == 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "四元数" in r.message]
    assert len(warnings) == 1, "连续非法四元数样本应走限频告警而非每帧刷屏"


def test_broker_blend_locked_euler_strictly_matches_slerped_quaternion() -> None:
    """墙钟内插 ``_blend_locked`` 产出的欧拉角必须与 slerp 后四元数换算结果严格一致。"""
    pairs = [
        ((25.0, -30.0, 170.0), (-20.0, 40.0, -165.0)),
        ((30.0, 82.0, -140.0), (-15.0, 90.0, 50.0)),
    ]
    for start_euler, end_euler in pairs:
        broker = TelemetryBroker(
            history_maxlen=16, history_interval=0.0, source_time_alignment=False
        )
        s1 = broker.update_attitude_quaternion(make_quat_from_euler(*start_euler, ts_us=1000))
        time.sleep(0.02)
        s2 = broker.update_attitude_quaternion(make_quat_from_euler(*end_euler, ts_us=2000))
        assert s2.timestamp > s1.timestamp

        for frac in (0.25, 0.5, 0.75):
            snap = broker.get_snapshot_at(
                s1.timestamp + frac * (s2.timestamp - s1.timestamp),
                mode="interpolate",
            )
            assert snap is not None
            assert (
                snap.quaternion_w is not None
                and snap.quaternion_x is not None
                and snap.quaternion_y is not None
                and snap.quaternion_z is not None
                and snap.roll_deg is not None
                and snap.pitch_deg is not None
                and snap.yaw_deg is not None
            )
            expected = quaternion_to_euler_deg(
                snap.quaternion_w,
                snap.quaternion_x,
                snap.quaternion_y,
                snap.quaternion_z,
            )
            assert (snap.roll_deg, snap.pitch_deg, snap.yaw_deg) == pytest.approx(
                expected, abs=1e-9
            )
            assert np.allclose(
                euler_to_matrix(snap.roll_deg, snap.pitch_deg, snap.yaw_deg),
                quaternion_to_matrix(
                    snap.quaternion_w,
                    snap.quaternion_x,
                    snap.quaternion_y,
                    snap.quaternion_z,
                ),
                atol=1e-9,
            )


def test_history_bisect_at_scale() -> None:
    """写满 1200 条历史并触发驱逐后，区间内插、nearest 与两端外推仍保持精确。"""
    broker = TelemetryBroker(history_maxlen=1200, history_interval=0.0)
    for i in range(1500):
        broker.update_global_position(make_position(40.0 + i * 0.001, 8.0, 500.0 + i, 10.0))
        time.sleep(0.0002)
    assert len(broker._history) == 1200

    target = broker._history[500]
    snap = broker.get_snapshot_at(target.timestamp)
    assert snap is not None
    assert snap.latitude_deg == pytest.approx(target.latitude_deg, abs=1e-9)
    nearest = broker.get_snapshot_at(target.timestamp, mode="nearest")
    assert nearest is not None and nearest.latitude_deg == target.latitude_deg

    left, right = broker._history[700], broker._history[701]
    assert left.latitude_deg is not None and right.latitude_deg is not None
    snap = broker.get_snapshot_at((left.timestamp + right.timestamp) / 2)
    assert snap is not None and snap.latitude_deg is not None
    lo, hi = sorted((left.latitude_deg, right.latitude_deg))
    assert lo - 1e-9 <= snap.latitude_deg <= hi + 1e-9

    assert broker.get_snapshot_at(broker._history[0].timestamp - 10.0) is not None
    assert broker.get_snapshot_at(broker._history[-1].timestamp + 10.0) is not None
    near_first = broker.get_snapshot_at(broker._history[0].timestamp - 10.0, mode="nearest")
    assert near_first is not None and near_first.latitude_deg == broker._history[0].latitude_deg


def test_mavsdk_thread_lifecycle_and_errors() -> None:
    broker = TelemetryBroker()
    mav = MavsdkThread(broker=broker, reconnect=False)
    assert not hasattr(mav, "_loop"), "纯同步架构不应残留 asyncio 事件循环属性"
    assert not hasattr(mav, "_release_drone"), "4.x 不应残留旧 mavsdk_server 释放补丁"
    mav.start()
    try:
        r1 = mav.send_command(Command("no_such_command"), timeout=5.0)
        assert not r1.success and r1.error is not None and "不支持" in r1.error

        r2 = mav.send_command(Command("arm"), timeout=5.0)
        assert not r2.success and r2.error is not None and "尚未连接" in r2.error
        assert not mav.connected
    finally:
        mav.stop()

    # 重复 start/stop 也应正常工作。
    mav.start()
    mav.stop()


def test_mavsdk_and_config_destroyed_on_session_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """会话异常或超时退出时，必须按序销毁 Mavsdk、Configuration 并释放日志桥接。"""
    import airdrop.telemetry.mavsdk_thread as mt

    events: list[str] = []

    class FakeConfig:
        @classmethod
        def create_with_component_type(cls, _comp_type: Any) -> FakeConfig:
            return cls()

        def destroy(self) -> None:
            events.append("config.destroy")

    class FakeMavsdk:
        def __init__(self, _cfg: Any) -> None:
            pass

        def add_any_connection_with_handle(self, _url: str) -> Any:
            raise RuntimeError("connect failed (fake)")

        def destroy(self) -> None:
            events.append("mavsdk.destroy")

    monkeypatch.setattr(mt, "Configuration", FakeConfig)
    monkeypatch.setattr(mt, "Mavsdk", FakeMavsdk)
    monkeypatch.setattr(
        mt,
        "acquire_sdk_log_bridge",
        lambda _cb=None: lambda: events.append("log_bridge.release"),
    )

    mav = mt.MavsdkThread(reconnect=False)
    mav._serve("udpin://127.0.0.1:1")
    mav.stop()

    assert events == ["mavsdk.destroy", "config.destroy", "log_bridge.release"]


def test_stop_interrupts_autopilot_discovery_and_destroys_promptly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """在长时间等待飞控发现期间调用 ``stop()``，必须立即取消发现并快速销毁会话。"""
    import airdrop.telemetry.mavsdk_thread as mt

    discovery_started = threading.Event()
    cancelled: list[Any] = []
    destroyed: list[str] = []

    class FakeConfig:
        @classmethod
        def create_with_component_type(cls, _comp_type: Any) -> FakeConfig:
            return cls()

        def destroy(self) -> None:
            destroyed.append("config")

    class FakeMavsdk:
        def __init__(self, _cfg: Any) -> None:
            pass

        def add_any_connection_with_handle(self, _url: str) -> str:
            return "conn-handle"

        def first_autopilot_async(self, _timeout: float, _cb: Any) -> str:
            discovery_started.set()
            return "discover-handle"

        def cancel_first_autopilot(self, handle: Any) -> None:
            cancelled.append(handle)

        def destroy(self) -> None:
            destroyed.append("mavsdk")

    monkeypatch.setattr(mt, "Configuration", FakeConfig)
    monkeypatch.setattr(mt, "Mavsdk", FakeMavsdk)
    monkeypatch.setattr(mt, "acquire_sdk_log_bridge", lambda _cb=None: lambda: None)

    mav = mt.MavsdkThread(connect_timeout=30.0, reconnect=False)
    mav.start()
    with mav._supervisor_lock:
        mav._stop_requested.clear()
        sup = threading.Thread(target=mav._serve, args=("udpin://127.0.0.1:1",), daemon=True)
        mav._supervisor = sup
        sup.start()

    assert discovery_started.wait(1.0), "监督线程未进入 first_autopilot_async"
    started = time.monotonic()
    mav.stop(timeout=2.0)
    elapsed = time.monotonic() - started

    assert elapsed < 0.5, f"stop() 耗时过长：{elapsed:.2f}s"
    assert cancelled == ["discover-handle"]
    assert destroyed == ["mavsdk", "config"]


def test_forward_addresses_connection_assembly() -> None:
    """``forward_addresses`` 为空用普通连接；非空时对主连接与全部转发端均启用 ``ForwardingOption.ON``。"""

    class RecorderMavsdk:
        def __init__(self) -> None:
            self.plain: list[str] = []
            self.forwarded: list[tuple[str, ForwardingOption]] = []

        def add_any_connection_with_handle(self, url: str) -> str:
            self.plain.append(url)
            return url

        def add_any_connection_with_handle_and_forwarding(
            self, url: str, option: ForwardingOption
        ) -> str:
            self.forwarded.append((url, option))
            return url

    plain_sdk = RecorderMavsdk()
    plain_thread = MavsdkThread(system_address="udpin://0.0.0.0:14540", forward_addresses=())
    plain_thread._configure_connections(cast(Any, plain_sdk), "udpin://0.0.0.0:14540")
    assert plain_sdk.plain == ["udpin://0.0.0.0:14540"]
    assert plain_sdk.forwarded == []

    fwd_sdk = RecorderMavsdk()
    events: list[tuple[str, dict[str, Any]]] = []
    cfg = TelemetryConfig(
        system_address="udpin://0.0.0.0:14540",
        forward_addresses=("udpout://127.0.0.1:14550", "udpout://127.0.0.1:14551"),
        enable_timesync=False,
    )
    fwd_thread = MavsdkThread.from_config(
        cfg,
        broker=TelemetryBroker(source_time_alignment=cfg.source_time_alignment),
        on_event=lambda kind, data: events.append((kind, data)),
    )
    assert fwd_thread.forward_addresses == (
        "udpout://127.0.0.1:14550",
        "udpout://127.0.0.1:14551",
    )
    assert fwd_thread.enable_timesync is False
    fwd_thread._configure_connections(cast(Any, fwd_sdk), cfg.system_address)
    assert fwd_sdk.plain == []
    assert fwd_sdk.forwarded == [
        ("udpin://0.0.0.0:14540", ForwardingOption.ON),
        ("udpout://127.0.0.1:14550", ForwardingOption.ON),
        ("udpout://127.0.0.1:14551", ForwardingOption.ON),
    ]


def test_sdk_log_bridge_maps_levels_reference_counts_and_notifies_overflow(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """日志桥接应映射级别、返回 True 抑制标准输出、按引用计数订阅并在溢出时容错上报。"""
    import mavsdk

    from airdrop.telemetry._sdk_logging import (
        SDK_LOGGER,
        acquire_sdk_log_bridge,
        handle_sdk_log,
    )

    subscribed: list[Any] = []
    unsubscribed: list[bool] = []
    monkeypatch.setattr(mavsdk, "log_subscribe", subscribed.append)
    monkeypatch.setattr(mavsdk, "log_unsubscribe", lambda: unsubscribed.append(True))

    seen_a: list[str] = []
    events: list[tuple[str, dict[str, Any]]] = []
    mav = MavsdkThread(on_event=lambda kind, data: events.append((kind, data)))

    def broken_listener(_msg: str) -> None:
        raise RuntimeError("监听器异常不应影响其他监听者")

    rel_a = acquire_sdk_log_bridge(seen_a.append)
    rel_broken = acquire_sdk_log_bridge(broken_listener)
    rel_mav = acquire_sdk_log_bridge(mav._on_sdk_callback_overflow)
    try:
        assert len(subscribed) == 1, "首次 acquire 才应调用 log_subscribe"
        assert unsubscribed == []

        with caplog.at_level(logging.DEBUG, logger=SDK_LOGGER.name):
            assert handle_sdk_log(LogLevel.DEBUG, "dbg", "core.cpp", 10) is True
            assert handle_sdk_log(1, "info-msg", None, 0) is True
            assert handle_sdk_log(LogLevel.ERROR, "err-msg", "core.cpp", 20) is True
            for i in range(5):
                assert (
                    handle_sdk_log(
                        LogLevel.WARN,
                        f"User callback queue overflown #{i + 1}",
                        "mavsdk_impl.cpp",
                        99,
                    )
                    is True
                )

        assert any(r.levelno == logging.DEBUG and "dbg" in r.message for r in caplog.records)
        assert any(r.levelno == logging.INFO and "info-msg" in r.message for r in caplog.records)
        assert any(r.levelno == logging.ERROR and "err-msg" in r.message for r in caplog.records)
        assert len(seen_a) == 5
        assert mav.callback_overflow_count == 5
        # 1/2/4 命中限频上报，3/5 不重复刷事件。
        assert [data["count"] for kind, data in events if kind == "mavsdk_callback_overflow"] == [
            1,
            2,
            4,
        ]
    finally:
        rel_a()
        rel_a()  # 幂等释放不重复递减计数
        assert unsubscribed == []
        rel_broken()
        assert unsubscribed == []
        rel_mav()
        assert len(unsubscribed) == 1, "最后一个引用释放后应调用一次 log_unsubscribe"

    # 释放后再收到溢出日志，不再通知已注销实例。
    handle_sdk_log(LogLevel.WARN, "User callback queue overflown late", None, 0)
    assert mav.callback_overflow_count == 5


# ----------------------------------------------------------------------
# 连接就绪后下发遥测速率（set_rate_*，纯同步，仅 3 条流）
# ----------------------------------------------------------------------
def test_apply_telemetry_rates_calls_set_rate_with_configured_hz() -> None:
    """_apply_telemetry_rates 仅下发位置、NED 位置速度与姿态四元数 3 条速率流。"""
    calls: dict[str, float] = {}

    class _T:
        def set_rate_position(self, rate: float) -> None:
            calls["position"] = rate

        def set_rate_position_velocity_ned(self, rate: float) -> None:
            calls["pvn"] = rate

        def set_rate_attitude_euler(self, rate: float) -> None:
            calls["euler"] = rate

        def set_rate_attitude_quaternion(self, rate: float) -> None:
            calls["quat"] = rate

    class FakeDrone:
        telemetry = _T()

    config = TelemetryConfig(
        position_rate_hz=10.0,
        position_velocity_ned_rate_hz=12.0,
        quaternion_rate_hz=100.0,
    )
    mav = MavsdkThread.from_config(
        config, broker=TelemetryBroker(source_time_alignment=config.source_time_alignment)
    )
    mav._apply_telemetry_rates(FakeDrone())

    assert calls == {"position": 10.0, "pvn": 12.0, "quat": 100.0}
    assert "euler" not in calls


def test_apply_telemetry_rates_skips_when_rate_is_none() -> None:
    """默认 None 时不下发（沿用飞控默认速率）。"""
    calls: list[str] = []

    class _T:
        def set_rate_position(self, _rate: float) -> None:
            calls.append("position")

        def set_rate_position_velocity_ned(self, _rate: float) -> None:
            calls.append("pvn")

        def set_rate_attitude_euler(self, _rate: float) -> None:
            calls.append("euler")

        def set_rate_attitude_quaternion(self, _rate: float) -> None:
            calls.append("quat")

    class FakeDrone:
        telemetry = _T()

    mav = MavsdkThread()  # 全部 rate=None
    mav._apply_telemetry_rates(FakeDrone())
    assert calls == []


def test_apply_telemetry_rates_swallows_individual_failures() -> None:
    """单条 set_rate 失败不应影响其余 2 条流下发，且不请求欧拉角速率。"""
    calls: list[str] = []

    class _T:
        def set_rate_position(self, _rate: float) -> None:
            calls.append("position")

        def set_rate_position_velocity_ned(self, _rate: float) -> None:
            raise RuntimeError("firmware not supported")

        def set_rate_attitude_euler(self, _rate: float) -> None:
            calls.append("euler")

        def set_rate_attitude_quaternion(self, _rate: float) -> None:
            calls.append("quat")

    class FakeDrone:
        telemetry = _T()

    config = TelemetryConfig(
        position_rate_hz=10.0,
        position_velocity_ned_rate_hz=10.0,
        quaternion_rate_hz=30.0,
    )
    mav = MavsdkThread.from_config(
        config, broker=TelemetryBroker(source_time_alignment=config.source_time_alignment)
    )
    mav._apply_telemetry_rates(FakeDrone())
    assert calls == ["position", "quat"]
