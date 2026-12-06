"""MAVSDK 工作线程、遥测代理和外部桥接共享的数据模型。"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

_QUATERNION_MIN_NORM = 1e-12
_GIMBAL_LOCK_SIN_PITCH = 1.0 - 1e-12


def _normalize_quaternion(
    w: float, x: float, y: float, z: float
) -> tuple[float, float, float, float]:
    """校验并单位化四元数；含非有限值或模长过小时抛出 ``ValueError``。"""
    qw = float(w)
    qx = float(x)
    qy = float(y)
    qz = float(z)
    if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
        raise ValueError(f"四元数包含非有限分量: {(qw, qx, qy, qz)!r}")
    norm = math.hypot(qw, qx, qy, qz)
    if not math.isfinite(norm) or norm < _QUATERNION_MIN_NORM:
        raise ValueError(f"四元数模长无效: {norm!r}")
    return qw / norm, qx / norm, qy / norm, qz / norm


def quaternion_to_euler_deg(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """将四元数按 3-2-1（Z-Y-X）约定换算为欧拉角 ``(roll_deg, pitch_deg, yaw_deg)``。

    与 :func:`airdrop.georef.camera.euler_to_matrix` 及
    :func:`airdrop.georef.project.quaternion_to_matrix` 保持一致；输入先校验并单位化，
    含非有限值或模长小于 ``1e-12`` 时抛出 ``ValueError``。在俯仰角接近 ±90° 的
    万向节锁奇异点处采用 ``roll=0`` 稳健分支，保证对应旋转矩阵等价。
    """
    qw, qx, qy, qz = _normalize_quaternion(w, x, y, z)
    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= _GIMBAL_LOCK_SIN_PITCH:
        roll = 0.0
        pitch = math.copysign(math.pi / 2.0, sinp)
        yaw = math.atan2(-(2.0 * (qx * qy - qz * qw)), 1.0 - 2.0 * (qx * qx + qz * qz))
    else:
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


@dataclass
class TelemetrySnapshot:
    """最新的同步飞机状态快照。

    ``timestamp`` 是快照组装完成时的本地墙钟时间。
    MAVSDK 提供的时间戳（如有）会单独保留。
    所有字段都是可选的；``is_valid()`` 用于判断是否已经收到任何遥测数据。
    """

    timestamp: float = field(default_factory=time.time)

    # 世界/全局坐标
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    absolute_altitude_m: float | None = None
    relative_altitude_m: float | None = None

    # 本地坐标（NED，单位：米）
    north_m: float | None = None
    east_m: float | None = None
    down_m: float | None = None

    # 速度（NED，单位：米/秒）
    vx_m_s: float | None = None
    vy_m_s: float | None = None
    vz_m_s: float | None = None

    # 姿态（欧拉角，单位：度）
    roll_deg: float | None = None
    pitch_deg: float | None = None
    yaw_deg: float | None = None

    # 姿态（四元数）
    quaternion_w: float | None = None
    quaternion_x: float | None = None
    quaternion_y: float | None = None
    quaternion_z: float | None = None

    # HOME 点 GPS 坐标（不一定等于 NED 原点）
    home_latitude_deg: float | None = None
    home_longitude_deg: float | None = None
    home_absolute_altitude_m: float | None = None
    home_relative_altitude_m: float | None = None

    # 本地 NED 坐标系原点（GPS_GLOBAL_ORIGIN / ref_lat, ref_lon, ref_alt）
    origin_latitude_deg: float | None = None
    origin_longitude_deg: float | None = None
    origin_altitude_m: float | None = None

    # 风估计（NED，单位：米/秒）——来自 MAVSDK ``telemetry.wind()`` 的可选流，
    # 飞控没有风估计时一直是 None（投放判据会降级成零风并记日志，见 ballistics）。
    wind_north_m_s: float | None = None
    wind_east_m_s: float | None = None
    wind_down_m_s: float | None = None

    # MAVSDK 时间戳（系统启动后的微秒数），仅在可用时填充
    #: 姿态四元数源时标（统一姿态时标）。
    quaternion_timestamp_us: int | None = None
    quaternion_received_at: float | None = None
    #: LOCAL_POSITION_NED 的飞控启动时标。
    position_timestamp_us: int | None = None
    #: 字段内插使用的共同源时刻；不是相机曝光时间。
    alignment_source_timestamp_us: int | None = None
    #: 任务进度（PX4 ``MISSION_CURRENT``）：``mission_current == mission_total`` 即飞完
    mission_current: int | None = None
    mission_total: int | None = None
    #: 飞行模式（MAVSDK ``FlightMode`` 的名字，如 ``"MISSION"`` / ``"HOLD"``）
    flight_mode: str | None = None
    #: 是否在空中（MAVSDK ``in_air``）：状态机的"等起飞"门用它
    in_air: bool | None = None
    #: 本地接收位置/速度合流消息的墙钟时刻；不代表飞控采样时间。
    position_velocity_received_at: float | None = None
    #: MAVSDK ``TIMESYNC`` 链路时间同步诊断（未启用或尚未完成同步时为空）
    timesync_synced: bool | None = None
    timesync_offset_ns: int | None = None
    timesync_rtt_ns: int | None = None
    timesync_received_at: float | None = None

    def update_global_position(self, position: Any) -> None:
        """从 MAVSDK ``Telemetry.Position`` 对象复制字段。"""
        self.latitude_deg = float(position.latitude_deg)
        self.longitude_deg = float(position.longitude_deg)
        self.absolute_altitude_m = float(position.absolute_altitude_m)
        self.relative_altitude_m = float(position.relative_altitude_m)

    def update_home_position(self, position: Any) -> None:
        """从 MAVSDK ``Telemetry.Position`` 对象复制 HOME 点字段。"""
        self.home_latitude_deg = float(position.latitude_deg)
        self.home_longitude_deg = float(position.longitude_deg)
        self.home_absolute_altitude_m = float(position.absolute_altitude_m)
        self.home_relative_altitude_m = float(position.relative_altitude_m)

    def update_gps_global_origin(self, origin: Any) -> None:
        """从 MAVSDK ``GpsGlobalOrigin`` 对象复制 NED 原点字段。"""
        self.origin_latitude_deg = float(origin.latitude_deg)
        self.origin_longitude_deg = float(origin.longitude_deg)
        self.origin_altitude_m = float(origin.altitude_m)

    def update_local_position_velocity(self, position_ned: Any, velocity_ned: Any) -> None:
        """从 MAVSDK ``PositionNed`` 和 ``VelocityNed`` 对象复制字段。"""
        self.north_m = float(position_ned.north_m)
        self.east_m = float(position_ned.east_m)
        self.down_m = float(position_ned.down_m)
        self.vx_m_s = float(velocity_ned.north_m_s)
        self.vy_m_s = float(velocity_ned.east_m_s)
        self.vz_m_s = float(velocity_ned.down_m_s)

    def update_wind(self, wind: Any) -> None:
        """从 MAVSDK ``Wind`` 对象复制风估计字段。

        ⚠ MAVSDK 的字段名是 ``wind_x/y/z_ned_m_s``（x=北、y=东、z=地），
        与快照里的 ``vx/vy/vz_m_s`` 命名习惯不同——这里显式对齐到 north/east/down。
        """
        self.wind_north_m_s = float(wind.wind_x_ned_m_s)
        self.wind_east_m_s = float(wind.wind_y_ned_m_s)
        self.wind_down_m_s = float(wind.wind_z_ned_m_s)

    def update_mission_progress(self, current: int, total: int) -> None:
        """任务进度（PX4 ``MISSION_CURRENT``）。

        ⚠ 语义来自 MAVSDK：``current`` 是0 基的任务项下标，``current == total``
        表示任务飞完。任务项一律走 ``mission_raw`` 上传，所以进度也只能从这里来——
        MAVSDK ``mission`` 插件的 ``is_mission_finished()`` 依赖它自己上传过的任务，
        走 raw 之后它对任务一无所知（实测：飞控已 "Mission finished, loitering"，
        它仍然回 ``False``）。
        """
        self.mission_current = int(current)
        self.mission_total = int(total)

    def clear_mission_progress(self) -> None:
        """使当前任务进度失效，避免新任务沿用旧任务状态。"""
        self.mission_current = None
        self.mission_total = None

    def update_mission_count(self, total: int) -> None:
        """发布已从飞控回读确认的任务项数，进度仍保持未知。"""
        self.mission_current = None
        self.mission_total = int(total)

    def update_flight_mode(self, mode: Any) -> None:
        """将飞行模式（MAVSDK ``FlightMode`` 枚举或名称）规范化为字符串名称。

        ``start_mission()`` 返回成功并不保证飞控进入任务模式；状态机依赖本字段
        对 ``"MISSION"`` 等飞行模式做正向确认（见 :meth:`MissionRunner._tick_recon`）。
        """
        name = getattr(mode, "name", None)
        if isinstance(name, str) and name:
            self.flight_mode = name
        else:
            self.flight_mode = str(mode).split(".")[-1]

    def update_in_air(self, in_air: Any) -> None:
        """是否在空中（可选流）。

        正式任务的"等起飞"就靠它：只有真的离地才进侦查（在停机坪上就上传并启动
        侦查航线，等于让飞机在地面就想执行任务）。
        """
        self.in_air = bool(in_air)

    def update_timesync_status(self, status: Any) -> None:
        """从 MAVSDK ``TimesyncStatus`` 对象复制链路时间同步诊断字段。"""
        self.timesync_synced = bool(status.synced)
        self.timesync_offset_ns = int(status.offset_ns)
        self.timesync_rtt_ns = int(status.rtt_ns)

    def update_attitude_quaternion(self, quaternion: Any) -> None:
        """从 MAVSDK ``Quaternion`` 校验并单位化四元数，同步派生欧拉角。

        收到非有限或模长过小的四元数时抛出 ``ValueError``，不修改已有快照字段。
        """
        qw, qx, qy, qz = _normalize_quaternion(
            quaternion.w,
            quaternion.x,
            quaternion.y,
            quaternion.z,
        )
        roll_deg, pitch_deg, yaw_deg = quaternion_to_euler_deg(qw, qx, qy, qz)
        stamp = getattr(quaternion, "timestamp_us", None)
        timestamp_us = None if stamp is None else int(stamp)
        self.quaternion_w = qw
        self.quaternion_x = qx
        self.quaternion_y = qy
        self.quaternion_z = qz
        self.roll_deg = roll_deg
        self.pitch_deg = pitch_deg
        self.yaw_deg = yaw_deg
        self.quaternion_timestamp_us = timestamp_us

    def is_valid(self) -> bool:
        """当至少存在一个位置/速度/姿态值时返回 True。"""
        return any(
            value is not None
            for value in (
                self.latitude_deg,
                self.north_m,
                self.vx_m_s,
                self.roll_deg,
                self.quaternion_w,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Command:
    """发送到 MAVSDK 工作线程的指令。

    ``name`` 是受支持指令之一（参见 ``MavsdkThread``）。
    ``params`` 包含该指令特有的关键字参数。
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Command:
        return cls(
            name=str(data["name"]),
            params=dict(data.get("params") or {}),
            id=str(data.get("id") or uuid.uuid4().hex),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommandResult:
    """在 MAVSDK 工作线程中执行 :class:`Command` 的结果。"""

    id: str
    name: str
    success: bool
    error: str | None = None
    data: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommandResult:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            success=bool(data["success"]),
            error=data.get("error"),
            data=data.get("data"),
            timestamp=float(data.get("timestamp", time.time())),
        )
