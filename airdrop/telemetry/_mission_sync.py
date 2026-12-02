"""mission_raw 任务只读同步与同连接的传输串行化。"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from typing import Any

from .broker import TelemetryBroker

LOGGER = logging.getLogger(__name__)
_TRANSFER_LOCKS: weakref.WeakKeyDictionary[Any, threading.Lock] = weakref.WeakKeyDictionary()
_TRANSFER_LOCKS_GUARD = threading.Lock()

_DOWNLOAD_POLL_STEP_S = 0.01
_CANCEL_CALLBACK_WAIT_S = 0.2


def _result_name(value: Any) -> str | None:
    """提取结果枚举的名称字段。"""
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else None


def mission_raw_transfer_lock(drone: Any) -> threading.Lock:
    """返回此 MAVSDK 连接会话共用的 ``mission_raw`` 传输锁。"""
    with _TRANSFER_LOCKS_GUARD:
        try:
            lock = _TRANSFER_LOCKS.get(drone)
            if lock is None:
                lock = threading.Lock()
                _TRANSFER_LOCKS[drone] = lock
            return lock
        except TypeError:  # 不可弱引用的测试替身对象
            lock = getattr(drone, "_airdrop_mission_raw_lock", None)
            if lock is None:
                lock = threading.Lock()
                drone._airdrop_mission_raw_lock = lock  # noqa: SLF001 - 每个假连接保存独立传输锁
            return lock


class MissionSync:
    """按变更通知回读任务项数，并以代数隔离过期任务进度。

    锁序与死锁不变量：
    - ``_state_lock`` 仅保护内存状态与 ``broker`` 写入；
    - 严禁在持有 ``_state_lock`` 时调用任何 MAVSDK 原生 ``subscribe_*`` /
      ``unsubscribe_*`` / ``download_*`` / ``cancel_*`` 接口，因为原生退订会等待
      正在执行的回调返回；
    - 回调中触发重同步时仅更新状态并置位事件，由后台 ``mission-sync`` 线程在锁外
      完成旧句柄退订与新句柄订阅。
    """

    def __init__(
        self,
        mission_raw: Any,
        broker: TelemetryBroker,
        *,
        drone: Any | None = None,
        retry_delay: float = 0.5,
        download_timeout: float = 15.0,
    ) -> None:
        self._mission_raw = mission_raw
        self._broker = broker
        self._lock = mission_raw_transfer_lock(drone) if drone is not None else threading.Lock()
        self._retry_delay = max(0.01, float(retry_delay))
        self._download_timeout = float(download_timeout)

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._changed_event = threading.Event()
        self._progress_event = threading.Event()
        self._wake_event = threading.Event()

        self._generation = 0
        self._synced_generation: int | None = None
        self._item_count: int | None = None
        self._saw_nonterminal = False
        self._changed_handle: Any = None
        self._progress_handle: Any = None
        self._progress_generation: int | None = None
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        """启动任务同步订阅与后台下载线程（幂等）。"""
        with self._state_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._generation += 1
            self._synced_generation = None
            self._item_count = None
            self._saw_nonterminal = False
            self._broker.clear_mission_progress()
            self._changed_event.set()
            self._progress_event.clear()
            self._wake_event.set()

        changed_handle = self._mission_raw.subscribe_mission_changed(self._on_mission_changed)

        stale_handle: Any = None
        with self._state_lock:
            if self._stop_event.is_set():
                stale_handle = changed_handle
            else:
                self._changed_handle = changed_handle
                worker = threading.Thread(
                    target=self._run_loop,
                    name="mavsdk-mission-sync",
                    daemon=True,
                )
                self._worker = worker
                worker.start()

        if stale_handle is not None:
            self._unsubscribe_changed(stale_handle)

    def stop(self, timeout: float = 5.0) -> None:
        """停止同步线程、退订回调并清空任务进度（幂等，可从任意线程调用）。"""
        self._stop_event.set()
        self._wake_event.set()

        with self._state_lock:
            changed_handle, self._changed_handle = self._changed_handle, None
            progress_handle, self._progress_handle = self._progress_handle, None
            self._progress_generation = None
            worker = self._worker

        self._unsubscribe_changed(changed_handle)
        self._unsubscribe_progress(progress_handle)

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=timeout)
            if worker.is_alive():
                LOGGER.warning("MissionSync 后台线程未在 %.1fs 内退出", timeout)

        with self._state_lock:
            residual_changed, self._changed_handle = self._changed_handle, None
            residual_progress, self._progress_handle = self._progress_handle, None
            self._progress_generation = None
            if worker is None or not worker.is_alive():
                self._worker = None
            self._synced_generation = None
            self._item_count = None
            self._saw_nonterminal = False
            self._broker.clear_mission_progress()

        self._unsubscribe_changed(residual_changed)
        self._unsubscribe_progress(residual_progress)

    # ------------------------------------------------------------------
    # 回调入口（不在回调内调用任何 C++ 订阅/退订接口）
    # ------------------------------------------------------------------
    def _on_mission_changed(self, changed: Any, _user_data: Any = None) -> None:
        if not changed:
            return
        with self._state_lock:
            if self._stop_event.is_set():
                return
            self._invalidate_locked()

    def _handle_progress(self, generation: int, count: int, progress: Any) -> None:
        with self._state_lock:
            if self._stop_event.is_set():
                return
            if generation != self._generation or self._synced_generation != generation:
                return
            current = int(progress.current)
            total = int(progress.total)
            if not 0 <= current <= total:
                return
            if total != count:
                self._invalidate_locked()
                return
            if current < total:
                self._saw_nonterminal = True
                self._broker.update_mission_progress(current, total)
            elif self._saw_nonterminal:
                self._broker.update_mission_progress(current, total)

    def _invalidate_locked(self) -> None:
        """在持有 ``_state_lock`` 时递增代数并请求后台线程重同步。"""
        self._generation += 1
        self._synced_generation = None
        self._item_count = None
        self._saw_nonterminal = False
        self._broker.clear_mission_progress()
        self._progress_event.set()
        self._changed_event.set()
        self._wake_event.set()

    # ------------------------------------------------------------------
    # 后台工作循环
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._progress_event.clear()
            self._sync_progress_subscription()

            if not self._changed_event.is_set():
                self._wake_event.wait(timeout=0.1)
                self._wake_event.clear()
                continue

            self._changed_event.clear()
            with self._state_lock:
                generation = self._generation

            try:
                items = self._download_mission_items()
            except Exception as exc:  # noqa: BLE001 — 按结果码区分空任务与可重试错误
                if self._stop_event.is_set():
                    break
                if self._no_mission_available(exc):
                    items = []
                else:
                    LOGGER.debug("mission_raw 下载任务失败，将重试：%s", exc)
                    self._wait_retry(generation)
                    continue

            if items is None or self._stop_event.is_set():
                break

            with self._state_lock:
                if self._stop_event.is_set() or generation != self._generation:
                    continue
                self._item_count = len(items)
                self._synced_generation = generation
                self._saw_nonterminal = False
                self._broker.update_mission_count(self._item_count)
                self._progress_event.set()

            self._sync_progress_subscription()

    def _wait_retry(self, generation: int) -> None:
        """在重试退避期间响应停止信号或新任务变更事件。"""
        deadline = time.monotonic() + self._retry_delay
        while not self._stop_event.is_set():
            with self._state_lock:
                if self._generation != generation:
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._state_lock:
                    if not self._stop_event.is_set() and self._generation == generation:
                        self._changed_event.set()
                        self._wake_event.set()
                return
            self._wake_event.wait(min(0.05, remaining))
            self._wake_event.clear()

    def _sync_progress_subscription(self) -> None:
        """在状态锁外按需退订过期进度句柄，并为已确认代数注册新订阅。"""
        stale_handle: Any = None
        target: tuple[int, int] | None = None

        with self._state_lock:
            if self._progress_handle is not None and (
                self._stop_event.is_set()
                or self._progress_generation != self._synced_generation
                or self._synced_generation != self._generation
            ):
                stale_handle, self._progress_handle = self._progress_handle, None
                self._progress_generation = None

        if stale_handle is not None:
            self._unsubscribe_progress(stale_handle)

        with self._state_lock:
            if (
                not self._stop_event.is_set()
                and self._progress_handle is None
                and self._synced_generation is not None
                and self._synced_generation == self._generation
                and self._item_count is not None
            ):
                target = (self._synced_generation, self._item_count)

        if target is None:
            return

        gen, count = target
        try:
            handle = self._mission_raw.subscribe_mission_progress(
                lambda progress, _ud=None, g=gen, c=count: self._handle_progress(g, c, progress)
            )
        except Exception:
            LOGGER.debug("订阅 mission_progress 失败", exc_info=True)
            return

        discard_handle: Any = None
        with self._state_lock:
            if (
                self._stop_event.is_set()
                or self._generation != gen
                or self._synced_generation != gen
                or self._progress_handle is not None
            ):
                discard_handle = handle
            else:
                self._progress_handle = handle
                self._progress_generation = gen

        if discard_handle is not None:
            self._unsubscribe_progress(discard_handle)

    def _download_mission_items(self) -> list[Any] | None:
        """在传输锁内回读任务项；返回 ``None`` 表示因停止请求中止。"""
        with self._lock:
            if self._stop_event.is_set():
                return None
            download_async = getattr(self._mission_raw, "download_mission_async", None)
            if callable(download_async):
                return self._download_async_locked(download_async)
            return self._download_blocking_locked()

    def _download_async_locked(self, download_async: Any) -> list[Any] | None:
        done = threading.Event()
        outcome: dict[str, Any] = {}

        def on_download(result: Any, items: Any = None, _user_data: Any = None) -> None:
            outcome["result"] = result
            outcome["items"] = items
            done.set()

        download_async(on_download)
        stopped = self._wait_download_event(done)
        if not done.is_set():
            # 仍在传输锁内取消并有限等待回调收尾，避免释放锁时传输尚未中止。
            self._cancel_download_locked(done)
            if stopped:
                return None
            raise TimeoutError("mission_raw 下载任务超时")

        result = outcome.get("result")
        if isinstance(result, BaseException):
            raise result
        name = _result_name(result)
        if name == "SUCCESS":
            return list(outcome.get("items") or ())
        if self._no_mission_available(result):
            return []
        if name == "TRANSFER_CANCELLED" and self._stop_event.is_set():
            return None
        raise RuntimeError(f"mission_raw 下载任务失败：{name or result!r}")

    def _download_blocking_locked(self) -> list[Any] | None:
        """兼容仅提供阻塞 ``download_mission()`` 的测试替身。"""
        done = threading.Event()
        box: dict[str, Any] = {}

        def runner() -> None:
            try:
                box["items"] = list(self._mission_raw.download_mission())
            except BaseException as exc:  # noqa: BLE001 — 透传同步下载异常
                box["error"] = exc
            finally:
                done.set()

        threading.Thread(
            target=runner,
            name="mavsdk-mission-download",
            daemon=True,
        ).start()
        stopped = self._wait_download_event(done)
        if not done.is_set():
            self._cancel_download_locked(done)
            if stopped:
                return None
            raise TimeoutError("mission_raw 下载任务超时")
        if "error" in box:
            raise box["error"]
        return list(box.get("items") or ())

    def _wait_download_event(self, done: threading.Event) -> bool:
        """分段等待下载完成，及时响应停止信号与超时；返回是否因停止中断。"""
        deadline = time.monotonic() + self._download_timeout
        while not done.is_set():
            if self._stop_event.is_set():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            done.wait(min(_DOWNLOAD_POLL_STEP_S, remaining))
        return False

    def _cancel_download_locked(self, done: threading.Event) -> None:
        """在传输锁内取消下载并有限等待回调/工作线程收尾。"""
        cancel = getattr(self._mission_raw, "cancel_mission_download", None)
        if callable(cancel):
            try:
                cancel()
            except Exception as exc:  # noqa: BLE001 — 取消失败不掩盖原始超时或停止
                LOGGER.debug("取消 mission_raw 下载未确认：%s", exc)
        if not done.is_set():
            done.wait(timeout=_CANCEL_CALLBACK_WAIT_S)

    @staticmethod
    def _no_mission_available(exc_or_result: Any) -> bool:
        """仅把明确的无任务响应折算为空；其余错误必须重试。"""
        if _result_name(exc_or_result) == "NO_MISSION_AVAILABLE":
            return True
        result = getattr(exc_or_result, "result", None)
        return _result_name(result) == "NO_MISSION_AVAILABLE"

    def _unsubscribe_changed(self, handle: Any) -> None:
        if handle is None:
            return
        unsub = getattr(self._mission_raw, "unsubscribe_mission_changed", None)
        if callable(unsub):
            try:
                unsub(handle)
            except Exception:
                LOGGER.debug("退订 mission_changed 失败", exc_info=True)

    def _unsubscribe_progress(self, handle: Any) -> None:
        if handle is None:
            return
        unsub = getattr(self._mission_raw, "unsubscribe_mission_progress", None)
        if callable(unsub):
            try:
                unsub(handle)
            except Exception:
                LOGGER.debug("退订 mission_progress 失败", exc_info=True)
