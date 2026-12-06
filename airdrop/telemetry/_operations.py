"""飞控命令的同步等待、取消收尾与结果未知门控，不负责连接或遥测流。"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

LOGGER = logging.getLogger(__name__)

_CANCEL_HOOK_JOIN_S = 0.02


class OperationTimeout(TimeoutError):
    """等待预算耗尽或 SDK 自身超时；不能据此判断远端没有执行。"""


def _sdk_timeout(error: BaseException) -> bool:
    """识别 Python 超时与 MAVSDK 插件的 TIMEOUT 结果，不导入重依赖。"""
    result = getattr(error, "result", None)
    return isinstance(error, TimeoutError) or getattr(result, "name", None) == "TIMEOUT"


class _Operation:
    """单次同步命令包装项；仅在底层调用真实返回后置位 ``finished``。"""

    def __init__(self, on_cancel: Callable[[], None] | None = None) -> None:
        self.finished = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self._state_lock = threading.Lock()
        self._cancel_requested = False
        self._started = False
        self._on_cancel = on_cancel

    def invoke(self, factory: Callable[[], Any]) -> None:
        """在命令线程上执行同步动作；启动前已请求取消则跳过执行。"""
        try:
            with self._state_lock:
                if self._cancel_requested:
                    self.error = concurrent.futures.CancelledError()
                    return
                self._started = True
            self.result = factory()
        except BaseException as exc:  # noqa: BLE001 — 将取消与异常完整传回同步调用方
            self.error = exc
        finally:
            self.finished.set()

    def cancel(self) -> None:
        """最多触发一次可选取消钩子，不阻塞调用方且绝不伪造 ``finished``。"""
        with self._state_lock:
            if self._cancel_requested or self.finished.is_set():
                return
            self._cancel_requested = True
            on_cancel = self._on_cancel if self._started else None
            self._on_cancel = None
        if on_cancel is not None:
            worker = threading.Thread(
                target=self._run_cancel,
                args=(on_cancel,),
                name="mavsdk-op-cancel",
                daemon=True,
            )
            worker.start()
            worker.join(timeout=_CANCEL_HOOK_JOIN_S)

    @staticmethod
    def _run_cancel(on_cancel: Callable[[], None]) -> None:
        try:
            on_cancel()
        except Exception:
            LOGGER.debug("触发操作取消钩子失败", exc_info=True)


class OperationGate:
    """同一线程对象共用门控；结果未知不会随重连或恢复指令自动清除。"""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._scope = threading.local()
        self._active: _Operation | None = None
        self._unknown = threading.Event()

    @property
    def state_unknown(self) -> bool:
        """是否存在结果未确认的变更型命令。"""
        return self._unknown.is_set()

    def remaining_timeout(self, default: float) -> float:
        """将当前事务的剩余预算传给同步启动；无外层事务时沿用默认值。"""
        deadline = getattr(self._scope, "deadline", None)
        if deadline is None:
            return default
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OperationTimeout("等待预算已耗尽，本次调用未提交")
        return min(default, remaining)

    def wait_idle(self, timeout: float | None = None) -> None:
        """等待在途命令真实返回，不把调用方超时或取消当作收尾证据。"""
        if timeout is not None:
            timeout = float(timeout)
            if not math.isfinite(timeout) or not 0 <= timeout <= threading.TIMEOUT_MAX:
                raise ValueError("timeout 必须是有限、非负且可等待的秒数")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            acquired = (
                self.lock.acquire() if remaining is None else self.lock.acquire(timeout=remaining)
            )
            if not acquired:
                raise OperationTimeout("等待任务命令锁收尾超时")
            try:
                active = self._active
                if active is None:
                    return
                if active.finished.is_set():
                    self._active = None
                    continue
            finally:
                self.lock.release()
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not active.finished.wait(remaining):
                raise OperationTimeout("等待在途操作实际收尾超时")

    @contextlib.contextmanager
    def transaction(self, timeout: float, label: str) -> Iterator[float]:
        """成组命令共用可重入锁与截止时间；后台收尾绝不获取此锁。"""
        timeout = float(timeout)
        if not math.isfinite(timeout) or not 0 <= timeout <= threading.TIMEOUT_MAX:
            raise ValueError("timeout 必须是有限、非负且可等待的秒数")
        previous = getattr(self._scope, "deadline", None)
        deadline = time.monotonic() + timeout
        if previous is not None:
            deadline = min(deadline, previous)
        if not self.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise OperationTimeout(f"{label}：等待命令锁超时，本次调用未提交")
        try:
            self._scope.deadline = deadline
            yield deadline
        finally:
            self._scope.deadline = previous
            self.lock.release()

    def run(
        self,
        submit: Callable[[Callable[[], Any]], concurrent.futures.Future[Any]],
        factory: Callable[[], Any],
        *,
        timeout: float,
        label: str,
        mutating: bool,
        recovery: bool = False,
        on_cancel: Callable[[], None] | None = None,
    ) -> Any:
        """在门控下串行提交同步命令并限时等待真实返回。"""
        with self.transaction(timeout, label) as deadline:
            if self._active is not None:
                if not self._active.finished.wait(max(0.0, deadline - time.monotonic())):
                    raise OperationTimeout(f"{label}：等待前序操作收尾超时，本次调用未提交")
                self._active = None
            if self.state_unknown and mutating and not recovery:
                raise RuntimeError("先前飞控命令结果未知，拒绝继续修改状态；请先核对远端状态")
            if time.monotonic() >= deadline:
                raise OperationTimeout(f"{label}：等待预算已耗尽，本次调用未提交")

            operation = _Operation(on_cancel=on_cancel)
            self._active = operation
            try:
                submit(lambda: operation.invoke(factory))
            except BaseException:
                # submit 失败表示尚未进入执行队列；factory 未被调用。
                self._active = None
                raise
            try:
                finished = operation.finished.wait(max(0.0, deadline - time.monotonic()))
            except BaseException:
                operation.cancel()
                if mutating:
                    self._unknown.set()
                raise
            if not finished:
                operation.cancel()
                if mutating:
                    self._unknown.set()
                meaning = "飞控执行结果未知" if mutating else "查询没有结果"
                raise OperationTimeout(
                    f"{label}：{timeout:g}s 内没有结果（等待超时）；{meaning}；"
                    "已请求本地取消，不代表远端已撤销"
                )
            self._active = None
            error = operation.error
            if error is None:
                return operation.result
            if _sdk_timeout(error):
                if mutating:
                    self._unknown.set()
                meaning = "飞控执行结果未知" if mutating else "查询没有结果"
                raise OperationTimeout(f"{label}：SDK 调用超时；{meaning}") from error
            if isinstance(error, concurrent.futures.CancelledError):
                if mutating:
                    self._unknown.set()
                meaning = "飞控执行结果未知" if mutating else "查询未完成"
                raise RuntimeError(f"{label}：本地调用已取消；{meaning}") from error
            raise error


_CREATION_LOCK = threading.Lock()


def get_operation_gate(thread: Any) -> OperationGate:
    """返回或创建线程对象上的共享命令门控（兼容仅实现 submit 的注入替身）。"""
    with _CREATION_LOCK:
        gate = getattr(thread, "_operation_gate", None)
        if gate is None:
            gate = OperationGate()
            thread._operation_gate = gate  # noqa: SLF001 — 同模块族共享私有门控
        return gate
