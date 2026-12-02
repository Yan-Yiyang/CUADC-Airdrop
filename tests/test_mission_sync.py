"""mission_raw 纯同步任务同步与连接会话重同步回归测试。"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from mavsdk.plugins.mission_raw import MissionRawError, MissionRawResult

from airdrop.telemetry import TelemetryBroker, TelemetrySnapshot
from airdrop.telemetry._mission_sync import MissionSync, mission_raw_transfer_lock


def _eventually(predicate: Callable[[], bool], *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail("同步状态未在预期时间内更新")


class SimpleProgress:
    def __init__(self, *, current: int, total: int) -> None:
        self.current = current
        self.total = total


def _item() -> object:
    return object()


class FakeMissionRaw:
    """可控的纯同步 mission_raw 替身，模拟 4.3.0 回调与异步下载接口。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_handle = 1
        self.changed_subs: dict[int, Callable[..., None]] = {}
        self.progress_subs: dict[int, Callable[..., None]] = {}
        self.progress_history: list[Callable[..., None]] = []
        self.unsubscribed_changed: list[int] = []
        self.unsubscribed_progress: list[int] = []
        self.downloads: list[list[Any]] = []
        self.download_started: queue.Queue[threading.Event] = queue.Queue()
        self.download_results: queue.Queue[Any] = queue.Queue()
        self.upload_calls = 0
        self.clear_calls = 0
        self.cancel_calls = 0
        self.cancel_started = threading.Event()
        self.finish_cancel = threading.Event()
        self.finish_cancel.set()
        self._stop = threading.Event()

    def subscribe_mission_changed(self, callback: Callable[..., None]) -> int:
        with self._lock:
            handle = self._next_handle
            self._next_handle += 1
            self.changed_subs[handle] = callback
            return handle

    def unsubscribe_mission_changed(self, handle: int) -> None:
        with self._lock:
            self.changed_subs.pop(handle, None)
            self.unsubscribed_changed.append(handle)

    def subscribe_mission_progress(self, callback: Callable[..., None]) -> int:
        with self._lock:
            handle = self._next_handle
            self._next_handle += 1
            self.progress_subs[handle] = callback
            self.progress_history.append(callback)
            return handle

    def unsubscribe_mission_progress(self, handle: int) -> None:
        with self._lock:
            self.progress_subs.pop(handle, None)
            self.unsubscribed_progress.append(handle)

    def emit_changed(self, changed: bool = True) -> None:
        with self._lock:
            callbacks = tuple(self.changed_subs.values())
        for cb in callbacks:
            cb(changed, None)

    def emit_progress(self, progress: SimpleProgress) -> None:
        with self._lock:
            callbacks = tuple(self.progress_subs.values())
        for cb in callbacks:
            cb(progress, None)

    def download_mission_async(self, callback: Callable[..., None]) -> None:
        with self._lock:
            self.downloads.append([])
            slot = len(self.downloads) - 1
        started = threading.Event()
        started.set()
        self.download_started.put(started)

        def worker() -> None:
            while not self._stop.is_set():
                try:
                    item = self.download_results.get(timeout=0.02)
                except queue.Empty:
                    continue
                if isinstance(item, BaseException | MissionRawResult):
                    callback(item, [], None)
                else:
                    items = list(item)
                    with self._lock:
                        self.downloads[slot] = items
                    callback(MissionRawResult.SUCCESS, items, None)
                return

        threading.Thread(target=worker, daemon=True).start()

    def upload_mission(self, _items: list[Any]) -> None:
        self.upload_calls += 1

    def clear_mission(self) -> None:
        self.clear_calls += 1

    def cancel_mission_download(self) -> None:
        self.cancel_calls += 1
        self.cancel_started.set()
        self.finish_cancel.wait(timeout=2.0)

    def close(self) -> None:
        self._stop.set()


class FakeNoopTelemetry:
    """最小遥测替身，满足 ``MavsdkThread._run_session`` 速率下发、原点与流订阅。"""

    def __init__(self, on_subscribe_position: Callable[[], None] | None = None) -> None:
        self.unsubscribed: list[str] = []
        self._on_subscribe_position = on_subscribe_position

    def get_gps_global_origin(self) -> Any:
        raise RuntimeError("origin not ready")

    def set_rate_position(self, _rate: float) -> None:
        return None

    def set_rate_position_velocity_ned(self, _rate: float) -> None:
        return None

    def set_rate_attitude_euler(self, _rate: float) -> None:
        return None

    def set_rate_attitude_quaternion(self, _rate: float) -> None:
        return None

    def subscribe_position(self, _cb: Any) -> str:
        if self._on_subscribe_position is not None:
            self._on_subscribe_position()
        return "pos"

    def unsubscribe_position(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_home(self, _cb: Any) -> str:
        return "home"

    def unsubscribe_home(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_attitude_euler(self, _cb: Any) -> str:
        return "euler"

    def unsubscribe_attitude_euler(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_attitude_quaternion(self, _cb: Any) -> str:
        return "quat"

    def unsubscribe_attitude_quaternion(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_position_velocity_ned(self, _cb: Any) -> str:
        return "pvn"

    def unsubscribe_position_velocity_ned(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_wind(self, _cb: Any) -> str:
        return "wind"

    def unsubscribe_wind(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_flight_mode(self, _cb: Any) -> str:
        return "mode"

    def unsubscribe_flight_mode(self, handle: str) -> None:
        self.unsubscribed.append(handle)

    def subscribe_in_air(self, _cb: Any) -> str:
        return "in_air"

    def unsubscribe_in_air(self, handle: str) -> None:
        self.unsubscribed.append(handle)


class FakeSystem:
    """可控的 4.x ``System`` 替身，支持模拟断连通知与瞬断竞态。"""

    def __init__(self, *, initially_connected: bool = True) -> None:
        self._connected = initially_connected
        self._conn_cb: Callable[..., None] | None = None
        self.watch_started = threading.Event()
        self.watch_closed = threading.Event()
        self.timesync_enabled = False
        self.timesync_unsubscribed = False

    def is_connected(self) -> bool:
        return self._connected

    def subscribe_is_connected(self, cb: Callable[..., None]) -> str:
        self._conn_cb = cb
        self.watch_started.set()
        return "conn-handle"

    def unsubscribe_is_connected(self, _handle: Any) -> None:
        self._conn_cb = None
        self.watch_closed.set()

    def enable_timesync(self) -> None:
        self.timesync_enabled = True

    def subscribe_timesync_status(self, _cb: Callable[..., None]) -> str:
        return "ts-handle"

    def unsubscribe_timesync_status(self, _handle: Any) -> None:
        self.timesync_unsubscribed = True

    def disconnect(self) -> None:
        self._connected = False
        cb = self._conn_cb
        if cb is not None:
            cb(False, None)


def test_initial_sync_counts_mission_and_ignores_old_terminal_progress() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    raw.download_results.put([_item(), _item(), _item()])
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 3)
        _eventually(lambda: len(raw.progress_subs) == 1)
        assert broker.get_snapshot().mission_current is None

        # 未见到非终态前，直接收到 current == total 的陈旧终态必须丢弃。
        raw.emit_progress(SimpleProgress(current=3, total=3))
        assert broker.get_snapshot().mission_current is None

        raw.emit_progress(SimpleProgress(current=1, total=3))
        assert broker.get_snapshot().mission_current == 1

        raw.emit_progress(SimpleProgress(current=3, total=3))
        assert broker.get_snapshot().mission_current == 3
        assert len(raw.downloads) == 1
        assert raw.upload_calls == raw.clear_calls == 0
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_change_during_download_discards_old_generation_and_retries_latest() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    download_started = [threading.Event(), threading.Event(), threading.Event()]

    def gated_download_async(callback: Callable[..., None]) -> None:
        with raw._lock:
            raw.downloads.append([])
            slot = len(raw.downloads) - 1
        download_started[slot].set()

        def worker() -> None:
            result = raw.download_results.get(timeout=2.0)
            items = list(result)
            with raw._lock:
                raw.downloads[slot] = items
            callback(MissionRawResult.SUCCESS, items, None)

        threading.Thread(target=worker, daemon=True).start()

    raw.download_mission_async = gated_download_async  # type: ignore[method-assign]
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        assert download_started[0].wait(1.0)
        raw.download_results.put([_item(), _item()])
        _eventually(lambda: broker.get_snapshot().mission_total == 2)

        # 旧代下载在途时再次变更：中间代结果必须丢弃，只保留最后一代。
        raw.emit_changed(True)
        assert download_started[1].wait(1.0)
        raw.emit_changed(True)
        raw.download_results.put([_item(), _item(), _item()])
        assert download_started[2].wait(1.0)
        assert broker.get_snapshot().mission_total is None

        raw.download_results.put([_item(), _item(), _item(), _item()])
        _eventually(lambda: broker.get_snapshot().mission_total == 4)
        assert broker.get_snapshot().mission_current is None
        assert len(raw.downloads) == 3
        assert raw.upload_calls == raw.clear_calls == 0
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_empty_mission_and_failed_download_retry_without_faking_empty() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        raw.download_started.get(timeout=1.0)
        raw.download_results.put(MissionRawError(MissionRawResult.BUSY, "fake"))
        raw.download_started.get(timeout=1.0)
        assert broker.get_snapshot().mission_total is None

        raw.download_results.put(MissionRawError(MissionRawResult.TIMEOUT, "fake"))
        raw.download_started.get(timeout=1.0)
        assert broker.get_snapshot().mission_total is None

        raw.download_results.put(MissionRawError(MissionRawResult.NO_MISSION_AVAILABLE, "fake"))
        _eventually(lambda: broker.get_snapshot().mission_total == 0)
        assert broker.get_snapshot().mission_current is None

        # 直接以回调结果枚举返回 NO_MISSION_AVAILABLE 也应折算为空任务。
        raw.emit_changed(True)
        raw.download_started.get(timeout=1.0)
        raw.download_results.put(MissionRawResult.NO_MISSION_AVAILABLE)
        _eventually(lambda: broker.get_snapshot().mission_total == 0)
        raw.emit_progress(SimpleProgress(current=0, total=0))
        assert broker.get_snapshot().mission_current is None
        assert raw.upload_calls == raw.clear_calls == 0
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_stop_cancels_inflight_download_and_clears_subscriptions() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        raw.download_started.get(timeout=1.0)
        sync.stop(timeout=2.0)
        assert raw.cancel_calls == 1
        assert raw.changed_subs == {}
        assert raw.progress_subs == {}
        assert len(raw.unsubscribed_changed) == 1
        assert broker.get_snapshot().mission_total is None
        assert raw.upload_calls == raw.clear_calls == 0
    finally:
        raw.close()


def test_new_generation_subscribes_after_count_and_ignores_late_old_progress() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    raw.download_results.put([_item(), _item(), _item()])
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 3)
        _eventually(lambda: len(raw.progress_history) == 1)
        stale_cb = raw.progress_history[0]

        raw.emit_changed(True)
        _eventually(lambda: broker.get_snapshot().mission_total is None)
        _eventually(lambda: len(raw.downloads) >= 2)
        raw.download_results.put([_item(), _item(), _item()])
        _eventually(lambda: len(raw.progress_history) == 2)

        # 旧代订阅的迟到回调即使条数相同，也必须被代数隔离丢弃。
        stale_cb(SimpleProgress(current=1, total=3), None)
        stale_cb(SimpleProgress(current=3, total=3), None)
        assert broker.get_snapshot().mission_current is None

        raw.emit_progress(SimpleProgress(current=0, total=3))
        assert broker.get_snapshot().mission_current == 0
        raw.emit_progress(SimpleProgress(current=3, total=3))
        assert broker.get_snapshot().mission_current == 3
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_progress_total_mismatch_clears_and_resynchronizes() -> None:
    """进度流回报的 total 与已回读项数不一致时，必须作废并触发重新回读。"""
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    raw.download_results.put([_item(), _item()])
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
        _eventually(lambda: len(raw.progress_subs) == 1)

        raw.emit_progress(SimpleProgress(current=0, total=4))
        assert broker.get_snapshot().mission_total is None
        assert broker.get_snapshot().mission_current is None

        _eventually(lambda: len(raw.downloads) == 2)
        raw.download_results.put([_item(), _item(), _item(), _item()])
        _eventually(lambda: broker.get_snapshot().mission_total == 4)
        assert len(raw.unsubscribed_progress) >= 1
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_out_of_range_progress_cannot_unlock_terminal_completion() -> None:
    raw = FakeMissionRaw()
    broker = TelemetryBroker()
    raw.download_results.put([_item(), _item()])
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
        _eventually(lambda: len(raw.progress_subs) == 1)
        raw.emit_progress(SimpleProgress(current=-1, total=2))
        raw.emit_progress(SimpleProgress(current=3, total=2))
        raw.emit_progress(SimpleProgress(current=2, total=2))
        assert broker.get_snapshot().mission_current is None
    finally:
        sync.stop(timeout=2.0)
        raw.close()


def test_stop_keeps_transfer_lock_until_server_cancel_finishes() -> None:
    raw = FakeMissionRaw()
    drone = SimpleNamespace()
    lock = mission_raw_transfer_lock(drone)
    assert isinstance(lock, type(threading.Lock()))
    raw.finish_cancel.clear()
    sync = MissionSync(raw, TelemetryBroker(), drone=drone, download_timeout=60.0, retry_delay=0.01)
    sync.start()
    stopper = threading.Thread(target=sync.stop, kwargs={"timeout": 2.0}, daemon=True)
    try:
        raw.download_started.get(timeout=1.0)
        stopper.start()
        assert raw.cancel_started.wait(1.0)
        assert lock.locked(), "取消下载未完成前必须持续持有传输锁"
        assert lock.acquire(blocking=False) is False

        raw.finish_cancel.set()
        stopper.join(timeout=2.0)
        assert not stopper.is_alive()
        assert not lock.locked()
        assert lock.acquire(timeout=0.1) is True
        lock.release()
    finally:
        raw.finish_cancel.set()
        raw.close()


def test_timeout_cleanup_keeps_transfer_lock_when_stop_races_cancel() -> None:
    raw = FakeMissionRaw()
    raw.finish_cancel.clear()
    drone = SimpleNamespace()
    lock = mission_raw_transfer_lock(drone)
    sync = MissionSync(raw, TelemetryBroker(), drone=drone, download_timeout=0.02, retry_delay=0.01)
    sync.start()
    stopper = threading.Thread(target=sync.stop, kwargs={"timeout": 2.0}, daemon=True)
    try:
        raw.download_started.get(timeout=1.0)
        assert raw.cancel_started.wait(1.0)
        stopper.start()
        time.sleep(0.02)
        assert lock.locked(), "超时取消未收尾前，并发 stop 不得让传输锁提前释放"

        raw.finish_cancel.set()
        stopper.join(timeout=2.0)
        assert not stopper.is_alive()
        assert raw.cancel_calls == 1
        assert not lock.locked()
    finally:
        raw.finish_cancel.set()
        raw.close()


def test_stop_during_old_progress_unsubscribe_does_not_deadlock() -> None:
    """退订旧进度句柄在 ``_state_lock`` 外执行，并发 ``stop()`` 不得死锁。"""
    raw = FakeMissionRaw()
    raw.download_results.put([_item(), _item()])
    cleanup_started = threading.Event()
    finish_cleanup = threading.Event()
    original_unsub = raw.unsubscribe_mission_progress

    def delayed_unsub(handle: int) -> None:
        cleanup_started.set()
        finish_cleanup.wait(timeout=2.0)
        original_unsub(handle)

    raw.unsubscribe_mission_progress = delayed_unsub  # type: ignore[method-assign]
    broker = TelemetryBroker()
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    stopper = threading.Thread(target=sync.stop, kwargs={"timeout": 2.0}, daemon=True)
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
        _eventually(lambda: len(raw.progress_subs) == 1)

        raw.emit_changed(True)
        assert cleanup_started.wait(1.0)
        stopper.start()
        time.sleep(0.02)
        finish_cleanup.set()
        stopper.join(timeout=2.0)
        assert not stopper.is_alive()
        assert broker.get_snapshot().mission_total is None
    finally:
        finish_cleanup.set()
        sync.stop(timeout=2.0)
        raw.close()


def test_blocking_download_fallback_works_without_download_async() -> None:
    """仅暴露阻塞 ``download_mission()`` 的测试替身也应被 ``MissionSync`` 兼容。"""

    class BlockingOnlyMissionRaw:
        def __init__(self) -> None:
            self.changed_cb: Callable[..., None] | None = None
            self.progress_cb: Callable[..., None] | None = None

        def subscribe_mission_changed(self, cb: Callable[..., None]) -> str:
            self.changed_cb = cb
            return "chg"

        def unsubscribe_mission_changed(self, _h: str) -> None:
            self.changed_cb = None

        def subscribe_mission_progress(self, cb: Callable[..., None]) -> str:
            self.progress_cb = cb
            return "prg"

        def unsubscribe_mission_progress(self, _h: str) -> None:
            self.progress_cb = None

        def download_mission(self) -> list[object]:
            return [_item(), _item()]

    raw = BlockingOnlyMissionRaw()
    broker = TelemetryBroker()
    sync = MissionSync(raw, broker, retry_delay=0.01)
    sync.start()
    try:
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
    finally:
        sync.stop(timeout=2.0)


def _install_fake_session_stack(
    monkeypatch: pytest.MonkeyPatch,
    sessions: list[tuple[FakeSystem, FakeMissionRaw, FakeNoopTelemetry]],
) -> tuple[list[str], list[str]]:
    """为 ``MavsdkThread._run_session`` 注入纯同步替身栈，记录销毁轨迹。"""
    import airdrop.telemetry.mavsdk_thread as mt

    destroyed_configs: list[str] = []
    destroyed_mavsdks: list[str] = []
    pending = iter(sessions)

    class FakeConfig:
        @classmethod
        def create_with_component_type(cls, _comp_type: Any) -> FakeConfig:
            return cls()

        def destroy(self) -> None:
            destroyed_configs.append("config")

    class FakeMavsdk:
        def __init__(self, _cfg: Any) -> None:
            self._bundle = next(pending)

        def add_any_connection_with_handle(self, _url: str) -> str:
            return "conn"

        def first_autopilot_async(self, _timeout: float, cb: Callable[..., None]) -> str:
            system = self._bundle[0]
            threading.Thread(target=lambda: cb(system), daemon=True).start()
            return "disc"

        def cancel_first_autopilot(self, _handle: Any) -> None:
            return None

        def destroy(self) -> None:
            destroyed_mavsdks.append("mavsdk")

    def fake_from_system(mavsdk: Any, system: Any) -> Any:
        _sys, raw, telemetry = mavsdk._bundle
        assert system is _sys
        return SimpleNamespace(
            mavsdk=mavsdk,
            system=system,
            telemetry=telemetry,
            action=SimpleNamespace(),
            mission_raw=raw,
            gripper=SimpleNamespace(),
            param=SimpleNamespace(),
            mavlink_direct=SimpleNamespace(
                subscribe_message=lambda _name, _cb: "md",
                unsubscribe_message=lambda _h: None,
            ),
        )

    monkeypatch.setattr(mt, "Configuration", FakeConfig)
    monkeypatch.setattr(mt, "Mavsdk", FakeMavsdk)
    monkeypatch.setattr(mt.DroneSession, "from_system", staticmethod(fake_from_system))
    monkeypatch.setattr(mt, "acquire_sdk_log_bridge", lambda _cb=None: lambda: None)
    return destroyed_configs, destroyed_mavsdks


def test_disconnected_system_ends_session_clears_progress_and_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """连接回调上报 False 时，会话必须结束、退订句柄并清空进度与历史。"""
    from airdrop.telemetry.mavsdk_thread import MavsdkThread

    raw = FakeMissionRaw()
    raw.download_results.put([_item(), _item()])
    system = FakeSystem(initially_connected=True)
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    position_subscribed = threading.Event()

    def seed_position() -> None:
        broker.publish(TelemetrySnapshot(timestamp=100.0, north_m=1.0))
        broker.publish(TelemetrySnapshot(timestamp=100.1, north_m=2.0))
        position_subscribed.set()

    telemetry = FakeNoopTelemetry(on_subscribe_position=seed_position)
    destroyed_configs, destroyed_mavsdks = _install_fake_session_stack(
        monkeypatch, [(system, raw, telemetry)]
    )

    mav = MavsdkThread(
        broker=broker,
        reconnect=False,
        source_time_alignment=False,
        origin_refresh_interval=0.1,
    )
    runner = threading.Thread(target=mav._run_session, args=("udpin://127.0.0.1:1",), daemon=True)
    runner.start()
    try:
        assert system.watch_started.wait(1.0)
        assert position_subscribed.wait(1.0)
        _eventually(lambda: mav.connected)
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
        _eventually(lambda: len(raw.progress_subs) == 1)
        raw.emit_progress(SimpleProgress(current=1, total=2))
        assert broker.get_snapshot().mission_current == 1
        assert broker.history_span() is not None

        system.disconnect()
        runner.join(timeout=2.0)
        assert not runner.is_alive()
    finally:
        system.disconnect()
        raw.close()

    assert system.watch_closed.is_set()
    assert not mav.connected
    assert broker.history_span() is None
    snapshot = broker.get_snapshot()
    assert snapshot.mission_current is None and snapshot.mission_total is None
    assert destroyed_mavsdks == ["mavsdk"]
    assert destroyed_configs == ["config"]
    assert raw.upload_calls == raw.clear_calls == 0


def test_instant_disconnect_race_before_subscribe_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """在发现飞控与注册监听之间瞬间断连时，复查 ``is_connected()`` 必须立即终止会话。"""
    from airdrop.telemetry.mavsdk_thread import MavsdkThread

    raw = FakeMissionRaw()
    system = FakeSystem(initially_connected=False)
    telemetry = FakeNoopTelemetry()
    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    broker.publish(TelemetrySnapshot(timestamp=10.0, north_m=4.0))
    broker.update_mission_progress(1, 3)

    destroyed_configs, destroyed_mavsdks = _install_fake_session_stack(
        monkeypatch, [(system, raw, telemetry)]
    )
    mav = MavsdkThread(broker=broker, reconnect=False, source_time_alignment=False)
    try:
        with pytest.raises(RuntimeError, match="已断开"):
            mav._run_session("udpin://127.0.0.1:1")
    finally:
        raw.close()

    assert system.watch_closed.is_set()
    assert not mav.connected
    assert broker.history_span() is None
    snapshot = broker.get_snapshot()
    assert snapshot.mission_current is None and snapshot.mission_total is None
    assert destroyed_mavsdks == ["mavsdk"]
    assert destroyed_configs == ["config"]


def test_reconnect_uses_new_session_and_resynchronizes_mission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """断连自动重连后必须创建全新会话、独立销毁旧会话并重新同步任务项数。"""
    from airdrop.telemetry.mavsdk_thread import MavsdkThread

    first_raw = FakeMissionRaw()
    first_raw.download_results.put([_item()])
    second_raw = FakeMissionRaw()
    second_raw.download_results.put([_item(), _item()])
    first_sys = FakeSystem(initially_connected=True)
    second_sys = FakeSystem(initially_connected=True)

    destroyed_configs, destroyed_mavsdks = _install_fake_session_stack(
        monkeypatch,
        [
            (first_sys, first_raw, FakeNoopTelemetry()),
            (second_sys, second_raw, FakeNoopTelemetry()),
        ],
    )

    broker = TelemetryBroker(history_interval=0.0, source_time_alignment=False)
    mav = MavsdkThread(
        broker=broker,
        reconnect=True,
        reconnect_delay=0.01,
        source_time_alignment=False,
        origin_refresh_interval=0.1,
    )
    try:
        mav.connect("udpin://127.0.0.1:1", timeout=2.0)
        assert first_sys.watch_started.wait(1.0)
        _eventually(lambda: broker.get_snapshot().mission_total == 1)
        _eventually(lambda: len(first_raw.progress_subs) == 1)
        first_raw.emit_progress(SimpleProgress(current=0, total=1))
        assert broker.get_snapshot().mission_current == 0

        # 触发第一条会话断连，验证监督线程自动重连第二条会话并重同步。
        first_sys.disconnect()
        assert second_sys.watch_started.wait(2.0)
        _eventually(lambda: broker.get_snapshot().mission_total == 2)
        _eventually(lambda: len(second_raw.progress_subs) == 1)
        assert len(first_raw.downloads) == 1
        assert len(second_raw.downloads) == 1
        second_raw.emit_progress(SimpleProgress(current=1, total=2))
        assert broker.get_snapshot().mission_current == 1
    finally:
        mav.stop(timeout=2.0)
        first_raw.close()
        second_raw.close()

    assert first_sys.watch_closed.is_set()
    assert second_sys.watch_closed.is_set()
    assert destroyed_mavsdks == ["mavsdk", "mavsdk"]
    assert destroyed_configs == ["config", "config"]
    snapshot = broker.get_snapshot()
    assert broker.history_span() is None
    assert snapshot.mission_current is None and snapshot.mission_total is None
    assert first_raw.upload_calls == first_raw.clear_calls == 0
    assert second_raw.upload_calls == second_raw.clear_calls == 0
