"""线程安全的进程内遥测代理。

MAVSDK 的每条遥测流通过各自回调独立推送；本代理把这些分散的更新
合并成一份"最新快照"，作为同进程内飞机状态的唯一数据源。其他线程可以：

* 通过 :meth:`TelemetryBroker.get_snapshot` 读取最新快照的副本；
* 通过 :meth:`TelemetryBroker.subscribe` 订阅推送回调；
* 通过 :meth:`TelemetryBroker.get_snapshot_at` 按时间戳查询历史（内插/外推）。
"""

from __future__ import annotations

import bisect
import copy
import logging
import math
import operator
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import fields
from typing import Any

from ._source_history import SourceHistory
from .models import TelemetrySnapshot, quaternion_to_euler_deg

LOGGER = logging.getLogger(__name__)

SnapshotCallback = Callable[[TelemetrySnapshot], None]

# get_snapshot_at 支持的查询模式
SUPPORTED_QUERY_MODES = frozenset({"interpolate", "nearest"})

# 无效四元数告警限频间隔（秒）
_INVALID_QUATERNION_WARN_INTERVAL_S = 5.0
_QUATERNION_MIN_NORM = 1e-12

# 时间估计时不参与数值内插的时间类与诊断字段
_SKIP_INTERP_FIELDS = {
    "timestamp",
    "position_velocity_received_at",
    "position_timestamp_us",
    "quaternion_timestamp_us",
    "quaternion_received_at",
    "alignment_source_timestamp_us",
    "timesync_synced",
    "timesync_offset_ns",
    "timesync_rtt_ns",
    "timesync_received_at",
}

# 离散量字段：不是连续量，内插出来的是无意义的小数。**必须显式排除**——
# 下面那道 isinstance(a, (int, float)) 闸门拦不住它们，因为 bool 是 int 的子类：
#   in_air: True → False 会内插出 0.5（真值）⇒ "等起飞"判据把过渡窗口判成在空中
#   mission_current: 2 → 4 会内插出 3.0 ⇒ int(3.0) 让任务完成判定提前一格
# 取 copy_from 那一端的原值（内插取 left、外推取 right），语义与"只有一端有值"一致。
_DISCRETE_FIELDS = frozenset(
    {
        "in_air",
        "mission_current",
        "mission_total",
        "position_velocity_received_at",
        "timesync_synced",
        "timesync_offset_ns",
        "timesync_rtt_ns",
    }
)

# 欧拉角字段：混合时必须走"最短弧"，否则 179° → -179° 会错误地经过 0°
_ANGULAR_FIELDS = frozenset({"roll_deg", "pitch_deg", "yaw_deg"})

# 四元数字段：线性混合会破坏单位模长，必须用球面插值（slerp）
_QUATERNION_FIELDS = (
    "quaternion_w",
    "quaternion_x",
    "quaternion_y",
    "quaternion_z",
)
_QUATERNION_FIELD_SET = frozenset(_QUATERNION_FIELDS)

# bisect 的 key：让二分查找直接作用在历史 deque 上，避免每次查询
# 都重建整张时间列表（n=1200 时是每次查询一次 O(n) 分配）。
_snapshot_timestamp = operator.attrgetter("timestamp")


def _lerp_angle_deg(a: float, b: float, ratio: float) -> float:
    """角度按最短弧混合（单位：度），结果归一化到 (-180, 180]。

    解决 ±180° 环绕：179° 与 -179° 的中点是 ±180°，而不是 0°。
    ``ratio`` 超出 [0, 1] 时沿同一方向外推。
    """
    delta = (b - a + 180.0) % 360.0 - 180.0
    value = (a + delta * ratio + 180.0) % 360.0 - 180.0
    return 180.0 if value == -180.0 else value


def _slerp_fields(
    left: TelemetrySnapshot,
    right: TelemetrySnapshot,
    ratio: float,
) -> tuple[float, float, float, float] | None:
    """对两条快照的四元数做球面插值（slerp）；任一端缺失或无效时返回 None。

    自动处理符号翻转（q 与 -q 表示同一姿态）；``ratio`` 超出 [0, 1]
    时沿同一圆弧外推。
    """
    raw0 = [getattr(left, name) for name in _QUATERNION_FIELDS]
    raw1 = [getattr(right, name) for name in _QUATERNION_FIELDS]
    if any(value is None or not math.isfinite(value) for value in raw0 + raw1):
        return None
    norm0 = math.hypot(*raw0)
    norm1 = math.hypot(*raw1)
    if norm0 < _QUATERNION_MIN_NORM or norm1 < _QUATERNION_MIN_NORM:
        return None
    q0 = [value / norm0 for value in raw0]
    q1 = [value / norm1 for value in raw1]

    dot = sum(a * b for a, b in zip(q0, q1, strict=True))
    if dot < 0.0:  # 取反其中一端，保证走最短路径
        q1 = [-value for value in q1]
        dot = -dot

    if dot > 0.9995:  # 夹角极小：线性混合后重新归一化即可
        blended = [a + (b - a) * ratio for a, b in zip(q0, q1, strict=True)]
        norm = math.hypot(*blended)
        if norm < _QUATERNION_MIN_NORM:
            return None
        return (
            blended[0] / norm,
            blended[1] / norm,
            blended[2] / norm,
            blended[3] / norm,
        )

    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    scale0 = math.sin((1.0 - ratio) * theta) / sin_theta
    scale1 = math.sin(ratio * theta) / sin_theta
    result = [scale0 * a + scale1 * b for a, b in zip(q0, q1, strict=True)]
    return result[0], result[1], result[2], result[3]


class TelemetryBroker:
    """线程安全的最新遥测快照仓库。

    快照更新通过可重入锁串行化，订阅者在快照更新完成后被调用。

    历史按固定采样率写入（``history_interval``，默认 0.1 秒）：多条高频
    遥测流在这里被合并成均匀的快照序列，默认 1200 条历史约覆盖 2 分钟；
    设为 0 表示每次遥测更新都写入历史。最新快照与订阅推送不受采样率
    限制，总是实时的。

    ``TelemetrySnapshot`` 的字段全部是标量，因此传递副本时浅拷贝就足够：
    调用方修改副本不会影响仓库内容，开销也远小于深拷贝。
    """

    def __init__(
        self,
        history_maxlen: int = 1200,
        history_interval: float = 0.1,
        source_time_alignment: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._latest = TelemetrySnapshot()
        self._history: deque[TelemetrySnapshot] = deque(maxlen=history_maxlen)
        self._history_interval = max(history_interval, 0.0)
        self._last_history_timestamp = 0.0
        #: 节流用的**单调**影子时钟。墙钟（``time.time()``）只用来打时间戳——
        #: 快照的时间轴必须与视频帧的 ``time.time()`` 同轴，不能换。但节流判据
        #: 不能用它：Windows 上受 NTP/手动改表/虚拟机时间同步影响，墙钟**可以
        #: 往回跳**（本项目的 SITL 就在 WSL 虚拟机里跑，回跳是家常便饭），而
        #: ``now - _last >= interval`` 一旦遇上回退就会在接下来整段时间里恒为假
        #: ⇒ 历史**彻底停止增长**，而 connected 仍是 True、align() 也不报错。
        self._last_history_mono = 0.0
        self._subscribers: list[SnapshotCallback] = []
        self.source_time_alignment = source_time_alignment
        self._source_history = SourceHistory(history_maxlen)
        self._invalid_quaternion_count = 0
        self._last_invalid_quaternion_warn_mono = float("-inf")

    # ------------------------------------------------------------------
    # 读取接口
    # ------------------------------------------------------------------
    def get_snapshot(self) -> TelemetrySnapshot:
        """返回最新快照的副本（可安全修改）。"""
        with self._lock:
            return copy.copy(self._latest)

    def get_snapshot_at(
        self,
        timestamp: float,
        mode: str = "interpolate",
    ) -> TelemetrySnapshot | None:
        """按时间戳获取飞机状态。

        参数
        ----
        timestamp:
            查询时间戳，单位秒，与 ``TelemetrySnapshot.timestamp`` 使用同一时间轴
            （默认是 ``time.time()`` 的本地墙钟时间）。
        mode:
            ``"interpolate"``（默认）：在历史数据之间线性内插，超出历史范围时线性外推；
            ``"nearest"``：直接返回时间上最接近的一条历史快照。

        返回
        ----
        对应时刻的快照；历史为空时返回 None。非法 ``mode`` 抛 ``ValueError``
        （与历史是否为空无关）。

        启用 ``source_time_alignment`` 时，位置与姿态按各自源时标查询；钟域映射
        仍以 Windows 四元数接收时轴为基准。缺源字段、超出源历史或间隔过大时
        返回 None，不向旧的合并快照静默降级。视频延时仍需单独标定。
        """
        if mode not in SUPPORTED_QUERY_MODES:  # 先校验模式：错误语义不该随历史有无而变
            raise ValueError(f"不支持的查询模式: {mode}，可选 {sorted(SUPPORTED_QUERY_MODES)}")
        with self._lock:
            if not self._history:
                return None

            if mode == "nearest":
                result = copy.copy(self._nearest_snapshot_locked(timestamp))
            else:
                result = copy.copy(self._evaluate_snapshot_locked(timestamp))
            if self.source_time_alignment:
                return self._source_history.evaluate(
                    timestamp, result, self._blend_locked, mode=mode
                )
            return result

    def history_span(self) -> tuple[float, float] | None:
        """返回历史覆盖的时间范围 ``(最早, 最新)``；历史为空时返回 None。

        调用方据此判断 :meth:`get_snapshot_at` 给出的结果是不是外推出来的
        （查询时刻落在范围之外），例如 :mod:`airdrop.video.align` 用它在
        帧-遥测对齐时标记"这一刻没有可信遥测"。
        """
        with self._lock:
            if not self._history:
                return None
            return self._history[0].timestamp, self._history[-1].timestamp

    def wait_history_until(
        self,
        timestamp: float,
        timeout: float | None = None,
    ) -> bool:
        """阻塞直到**历史**覆盖到 ``timestamp``（最新一条的时间戳 ≥ 它）。

        给帧-遥测对齐用：当画面的拍摄时刻比手上最新的遥测还新时，先等一小会儿
        让遥测追上，这样就能**内插**而不是外推（见
        :mod:`airdrop.video.align` 的 ``max_wait``）。

        为什么以历史为准而不是最新快照：内插只吃历史。若只等最新快照，
        节流写入的 0.1s 间隔仍会让查询落在外推区间里。

        返回 ``True`` 表示历史已覆盖该时刻；超时返回 ``False``。
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                if self._history and self._history[-1].timestamp >= timestamp:
                    return True
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                self._condition.wait(remaining)

    def wait_snapshot_at(self, timestamp: float, timeout: float | None = None) -> bool:
        """等待源时标模式下该时刻的完整位置与姿态变得可查询。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                if self._history:
                    base = self._evaluate_snapshot_locked(timestamp)
                    if (
                        self._source_history.evaluate(timestamp, base, self._blend_locked)
                        is not None
                    ):
                        return True
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                self._condition.wait(remaining)

    def wait_next_snapshot(
        self,
        timeout: float | None = None,
        predicate: Callable[[TelemetrySnapshot], bool] | None = None,
    ) -> TelemetrySnapshot | None:
        """阻塞直到快照满足 ``predicate``。

        如果 ``predicate`` 为 None，则任何快照都会被接受。
        返回快照副本；超时返回 None。
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                snapshot = copy.copy(self._latest)
                if predicate is None or predicate(snapshot):
                    return snapshot
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                self._condition.wait(remaining)

    # ------------------------------------------------------------------
    # 订阅接口
    # ------------------------------------------------------------------
    def subscribe(self, callback: SnapshotCallback) -> None:
        """注册一个回调，每次有新快照时都会被调用。

        回调运行在发布（MAVSDK 工作）线程中，因此不能长时间阻塞，也不能抛异常。
        每个订阅者拿到的是独立副本，可以随意修改。
        """
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: SnapshotCallback) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    # ------------------------------------------------------------------
    # 写入接口（由 MAVSDK 工作线程调用）
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空已保存的快照和历史。在建立新连接前调用。"""
        with self._condition:
            self._latest = TelemetrySnapshot()
            self._history.clear()
            self._source_history.clear()
            self._last_history_timestamp = 0.0
            self._last_history_mono = 0.0
            self._invalid_quaternion_count = 0
            self._last_invalid_quaternion_warn_mono = float("-inf")
            self._condition.notify_all()

    def update_global_position(self, position: Any) -> TelemetrySnapshot:
        """发布一个 MAVSDK 全局 ``Position`` 更新。"""
        return self._update(lambda s: s.update_global_position(position))

    def update_home_position(self, position: Any) -> TelemetrySnapshot:
        """发布一个 MAVSDK HOME ``Position`` 更新。"""
        return self._update(lambda s: s.update_home_position(position))

    def update_gps_global_origin(self, origin: Any) -> TelemetrySnapshot:
        """发布一个 MAVSDK ``GpsGlobalOrigin``（NED 原点）更新。"""
        return self._update(lambda s: s.update_gps_global_origin(origin))

    def update_local_position_velocity(
        self, position_ned: Any, velocity_ned: Any, *, timestamp_us: int | None = None
    ) -> TelemetrySnapshot:
        """发布一个 MAVSDK 本地位置 + 速度更新。"""

        def update(snapshot: TelemetrySnapshot) -> None:
            snapshot.update_local_position_velocity(position_ned, velocity_ned)
            snapshot.position_timestamp_us = timestamp_us

        return self._update(
            update,
            position_velocity_received=True,
        )

    def update_attitude_quaternion(self, quaternion: Any) -> TelemetrySnapshot:
        """发布一个 MAVSDK 四元数姿态更新；无效样本记录限频告警并保留当前快照。"""
        try:
            return self._update(
                lambda s: s.update_attitude_quaternion(quaternion),
                quaternion_received=True,
            )
        except ValueError as exc:
            with self._lock:
                self._invalid_quaternion_count += 1
                count = self._invalid_quaternion_count
                now = time.monotonic()
                should_warn = (
                    now - self._last_invalid_quaternion_warn_mono
                    >= _INVALID_QUATERNION_WARN_INTERVAL_S
                )
                if should_warn:
                    self._last_invalid_quaternion_warn_mono = now
                snapshot = copy.copy(self._latest)
            if should_warn:
                LOGGER.warning("丢弃无效四元数姿态样本（累计 %d 次）：%s", count, exc)
            return snapshot

    def update_wind(self, wind: Any) -> TelemetrySnapshot:
        """发布一个 MAVSDK 风估计更新（可选流；没有它时投放判据按零风降级）。"""
        return self._update(lambda s: s.update_wind(wind))

    def update_mission_progress(self, current: int, total: int) -> TelemetrySnapshot:
        """发布一次任务进度更新（可选流；状态机靠它判断"任务是否飞完"）。"""
        return self._update(lambda s: s.update_mission_progress(current, total))

    def clear_mission_progress(self) -> TelemetrySnapshot:
        """清除任务进度字段，不影响其它遥测快照。"""
        return self._update(lambda s: s.clear_mission_progress())

    def update_mission_count(self, total: int) -> TelemetrySnapshot:
        """发布已回读确认的任务项数，并使任务进度保持未知。"""
        return self._update(lambda s: s.update_mission_count(total))

    def update_flight_mode(self, mode: Any) -> TelemetrySnapshot:
        """发布一次飞行模式更新（可选流；状态机靠它确认"真的进了任务模式"）。"""
        return self._update(lambda s: s.update_flight_mode(mode))

    def update_in_air(self, in_air: Any) -> TelemetrySnapshot:
        """发布一次"是否在空中"更新（可选流；状态机的等起飞门用它）。"""
        return self._update(lambda s: s.update_in_air(in_air))

    def update_timesync_status(self, status: Any) -> TelemetrySnapshot:
        """发布一次 MAVSDK ``TIMESYNC`` 时间同步诊断更新（可选流）。"""
        return self._update(
            lambda s: s.update_timesync_status(status),
            timesync_received=True,
        )

    def publish(self, snapshot: TelemetrySnapshot) -> TelemetrySnapshot:
        """直接发布一条**完整快照**（保留它自己的 ``timestamp``、不做节流）。

        给"离线回填"用：:class:`~airdrop.record.replay.TelemetryPacer` 把飞行
        目录里 ``telemetry.jsonl`` 的快照按**原始时间戳**按序灌回来，于是
        ``get_snapshot_at`` 能在与当时完全一致的时间轴上查询——回放与实飞
        走同一条对齐/解算代码，不需要为离线模式开分支。

        与 ``update_*`` 的区别：那些方法从 MAVSDK 消息更新**单个字段**、时间戳
        取当前墙钟；本方法要求调用方自己保证 ``timestamp`` 单调递增，且**每次
        调用都进历史**（不看 ``history_interval``）——回填的时间轴不能像实时流
        那样被采样节流修改。
        """
        return self._update_from_snapshot(snapshot)

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    def _update_from_snapshot(self, snapshot: TelemetrySnapshot) -> TelemetrySnapshot:
        """把整条快照作为最新值 + 历史写入，时间戳原样保留。"""
        with self._condition:
            record = copy.copy(snapshot)
            if record.position_velocity_received_at is None and all(
                value is not None and math.isfinite(value)
                for value in (
                    record.north_m,
                    record.east_m,
                    record.down_m,
                    record.vx_m_s,
                    record.vy_m_s,
                    record.vz_m_s,
                )
            ):
                record.position_velocity_received_at = record.timestamp
            self._latest = record
            self._source_history.add(record)
            self._history.append(record)
            self._last_history_timestamp = record.timestamp
            # 锁内复制订阅者列表，避免遍历时与 subscribe/unsubscribe 竞态
            subscribers = tuple(self._subscribers)
            self._condition.notify_all()

        for callback in subscribers:
            try:
                callback(copy.copy(record))
            except Exception:
                LOGGER.exception("遥测订阅回调执行失败")

        return record

    def _update(
        self,
        mutator: Callable[[TelemetrySnapshot], None],
        *,
        position_velocity_received: bool = False,
        quaternion_received: bool = False,
        timesync_received: bool = False,
    ) -> TelemetrySnapshot:
        with self._condition:
            previous_timestamp = self._latest.timestamp
            snapshot = copy.copy(self._latest)
            mutator(snapshot)
            snapshot.timestamp = time.time()
            if position_velocity_received:
                snapshot.position_velocity_received_at = snapshot.timestamp
            if quaternion_received:
                snapshot.quaternion_received_at = snapshot.timestamp
            if timesync_received:
                snapshot.timesync_received_at = snapshot.timestamp
            self._latest = snapshot
            # 墙钟回退 ⇒ 历史不再是升序，而内插的正确性完全建立在升序上
            # （_evaluate_snapshot_locked 用 history[0]/history[-1] 当最小/最大）。
            # 乱序历史没法信任，清掉比留着算错好；顺带把节流影子钟归零，
            # 免得又停写。
            if snapshot.timestamp < previous_timestamp:
                LOGGER.warning(
                    "墙钟回退 %.3fs（%s → %s）：已清空遥测历史以免内插拿到乱序数据",
                    previous_timestamp - snapshot.timestamp,
                    time.strftime("%H:%M:%S", time.localtime(previous_timestamp)),
                    time.strftime("%H:%M:%S", time.localtime(snapshot.timestamp)),
                )
                self._history.clear()
                self._source_history.clear()
                self._last_history_timestamp = 0.0
                self._last_history_mono = 0.0
                if not position_velocity_received:
                    snapshot.position_velocity_received_at = None
                if not quaternion_received:
                    snapshot.quaternion_received_at = None
                if not timesync_received:
                    snapshot.timesync_received_at = None
            self._source_history.add(snapshot)
            # 历史按固定采样率写入：各条高频遥测流在此合并成均匀序列。
            # 节流用单调钟，墙钟只负责打时间戳。
            mono = time.monotonic()
            if mono - self._last_history_mono >= self._history_interval:
                self._history.append(snapshot)
                self._last_history_timestamp = snapshot.timestamp
                self._last_history_mono = mono
            # 锁内复制订阅者列表，避免遍历时与 subscribe/unsubscribe 竞态。
            subscribers = tuple(self._subscribers)
            self._condition.notify_all()

        for callback in subscribers:
            try:
                callback(copy.copy(snapshot))
            except Exception:
                LOGGER.exception("遥测订阅回调执行失败")

        return snapshot

    # ------------------------------------------------------------------
    # 内部：按时间戳查询
    # ------------------------------------------------------------------
    def _nearest_snapshot_locked(self, timestamp: float) -> TelemetrySnapshot:
        history = self._history
        idx = bisect.bisect_left(history, timestamp, key=_snapshot_timestamp)
        if idx == 0:
            return history[0]
        if idx >= len(history):
            return history[-1]
        left = history[idx - 1]
        right = history[idx]
        if abs(timestamp - left.timestamp) <= abs(right.timestamp - timestamp):
            return left
        return right

    def _evaluate_snapshot_locked(self, timestamp: float) -> TelemetrySnapshot:
        history = self._history
        first = history[0]
        last = history[-1]

        # 早于最早历史：用最早两条向后外推
        if timestamp <= first.timestamp:
            if len(history) < 2:
                return copy.copy(first)
            return self._blend_locked(
                history[0],
                history[1],
                timestamp,
                copy_from=history[1],
            )

        # 晚于最新历史：用最新两条向前外推
        if timestamp >= last.timestamp:
            if len(history) < 2:
                return copy.copy(last)
            return self._blend_locked(
                history[-2],
                history[-1],
                timestamp,
                copy_from=history[-1],
            )

        # 在历史范围内：内插。bisect 的 key 参数直接探测快照时间戳，
        # 只有这个分支才需要二分，两个外推分支连查找都不用做。
        idx = bisect.bisect_right(history, timestamp, key=_snapshot_timestamp)
        left = history[idx - 1]
        right = history[idx]
        return self._blend_locked(left, right, timestamp, copy_from=left)

    @staticmethod
    def _blend_locked(
        left: TelemetrySnapshot,
        right: TelemetrySnapshot,
        timestamp: float,
        *,
        copy_from: TelemetrySnapshot,
    ) -> TelemetrySnapshot:
        """按时间戳混合两条相邻快照。

        数值字段线性混合；欧拉角走最短弧；四元数做 slerp。
        ``copy_from`` 决定只有一端有值的字段取自哪条快照（内插取 left、
        外推取 right）；混合比例落在 [0, 1] 之外时即为外推。
        """
        result = copy.copy(copy_from)
        result.timestamp = timestamp
        dt = right.timestamp - left.timestamp
        if dt == 0:
            return result
        ratio = (timestamp - left.timestamp) / dt

        for f in fields(TelemetrySnapshot):
            name = f.name
            if (
                name in _SKIP_INTERP_FIELDS
                or name in _QUATERNION_FIELD_SET
                or name in _DISCRETE_FIELDS
            ):
                continue
            a = getattr(left, name)
            b = getattr(right, name)
            if a is None or b is None:
                continue
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                continue
            if name in _ANGULAR_FIELDS:
                setattr(result, name, _lerp_angle_deg(a, b, ratio))
            else:
                setattr(result, name, a + (b - a) * ratio)

        quaternion = _slerp_fields(left, right, ratio)
        if quaternion is not None:
            (
                result.quaternion_w,
                result.quaternion_x,
                result.quaternion_y,
                result.quaternion_z,
            ) = quaternion
            (
                result.roll_deg,
                result.pitch_deg,
                result.yaw_deg,
            ) = quaternion_to_euler_deg(*quaternion)
        return result
