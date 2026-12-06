"""MAVSDK 原生日志桥接与回调队列溢出监测。

本模块遵循重依赖惰性导入约定：模块顶层不导入 ``mavsdk``，仅在首个活跃会话调用
:func:`acquire_sdk_log_bridge` 时按需订阅原生日志回调，并在最后一个会话释放时退订。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

__all__ = [
    "SDK_LOGGER",
    "acquire_sdk_log_bridge",
    "handle_sdk_log",
]

SDK_LOGGER = logging.getLogger("airdrop.telemetry.mavsdk")

_OVERFLOW_MARKER = "callback queue overflow"

_LEVEL_BY_INT: dict[int, int] = {
    0: logging.DEBUG,
    1: logging.INFO,
    2: logging.WARNING,
    3: logging.ERROR,
}

_LEVEL_BY_NAME: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


def _resolve_log_level(level: Any) -> int:
    """将 MAVSDK ``LogLevel`` 枚举或整型级别映射为标准库 ``logging`` 级别。"""
    name = getattr(level, "name", None)
    if isinstance(name, str):
        mapped = _LEVEL_BY_NAME.get(name.upper())
        if mapped is not None:
            return mapped
    if isinstance(level, int) and not isinstance(level, bool):
        return _LEVEL_BY_INT.get(level, logging.INFO)
    if isinstance(level, str):
        mapped = _LEVEL_BY_NAME.get(level.upper())
        if mapped is not None:
            return mapped
    return logging.INFO


class _SdkLogBridge:
    """线程安全、引用计数的进程级 MAVSDK 日志订阅协调器。

    锁序不变量：``_subscription_lock`` 仅串行化原生 ``log_subscribe`` / ``log_unsubscribe``
    调用，且调用原生接口前先释放 ``_state_lock``；C++ 日志回调线程仅获取 ``_state_lock``
    快照监听者列表并在锁外派发，避免与原生日志内部互斥量形成 AB-BA 死锁。
    """

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._subscription_lock = threading.Lock()
        self._refcount = 0
        self._subscribed = False
        self._overflow_listeners: dict[object, Callable[[str], None]] = {}

    def snapshot_listeners(self) -> tuple[Callable[[str], None], ...]:
        """在状态锁内复制当前已注册的回调溢出监听者。"""
        with self._state_lock:
            return tuple(self._overflow_listeners.values())

    def acquire(
        self,
        on_overflow: Callable[[str], None] | None = None,
    ) -> Callable[[], None]:
        """增加桥接引用计数并在 0 → 1 转换时注册原生日志回调。"""
        token = object()
        with self._subscription_lock:
            with self._state_lock:
                if on_overflow is not None:
                    self._overflow_listeners[token] = on_overflow
                self._refcount += 1
                should_subscribe = self._refcount == 1 and not self._subscribed

            if should_subscribe:
                try:
                    from mavsdk import log_subscribe

                    log_subscribe(handle_sdk_log)
                except Exception:
                    with self._state_lock:
                        self._refcount = max(0, self._refcount - 1)
                        self._overflow_listeners.pop(token, None)
                    raise
                self._subscribed = True

        released = False

        def release() -> None:
            nonlocal released
            with self._subscription_lock:
                with self._state_lock:
                    if released:
                        return
                    released = True
                    self._overflow_listeners.pop(token, None)
                    if self._refcount > 0:
                        self._refcount -= 1
                    should_unsubscribe = self._refcount == 0 and self._subscribed

                if should_unsubscribe:
                    self._subscribed = False
                    try:
                        import mavsdk

                        mavsdk.log_unsubscribe()
                    except Exception:
                        SDK_LOGGER.debug("退订 MAVSDK 原生日志回调失败", exc_info=True)

        return release


_BRIDGE = _SdkLogBridge()


def handle_sdk_log(
    level: Any,
    message: str,
    file_path: str | None,
    line: int,
) -> bool:
    """将 MAVSDK 原生日志转入标准日志系统并通知回调队列溢出监听者。

    参数
    ----
    level:
        MAVSDK ``LogLevel`` 枚举或整型级别（``0=DEBUG``、``1=INFO``、``2=WARN``、``3=ERROR``）。
    message:
        原始日志消息文本。
    file_path:
        原生源码路径（可为 ``None``）。
    line:
        原生源码行号。

    返回
    ----
    bool:
        恒返回 ``True``，抑制 MAVSDK 原生库向标准输出直接打印日志。
    """
    text = "" if message is None else str(message)
    py_level = _resolve_log_level(level)
    if file_path:
        SDK_LOGGER.log(py_level, "%s (%s:%s)", text, file_path, line)
    else:
        SDK_LOGGER.log(py_level, "%s", text)

    if _OVERFLOW_MARKER in text.lower():
        for listener in _BRIDGE.snapshot_listeners():
            try:
                listener(text)
            except Exception:
                SDK_LOGGER.debug("MAVSDK 回调队列溢出监听执行失败", exc_info=True)
    return True


def acquire_sdk_log_bridge(
    on_overflow: Callable[[str], None] | None = None,
) -> Callable[[], None]:
    """获取进程级 MAVSDK 日志桥接并返回幂等释放函数。

    引用计数由 0 增至 1 时按需导入并调用 ``mavsdk.log_subscribe(handle_sdk_log)``；
    当所有持有方均调用返回的 ``release()`` 后，按需调用 ``mavsdk.log_unsubscribe()``。
    """
    return _BRIDGE.acquire(on_overflow)
