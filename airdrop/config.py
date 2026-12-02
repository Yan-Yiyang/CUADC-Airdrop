"""CUADC固定翼无人机侦查与打击控制项目：全局配置——全部参数的唯一集中处。

约定
----
- 全部为 frozen dataclass（可用 ``dataclasses.replace`` 派生变体）；
- **不使用命令行参数**：要改参数就改这里，或在构造 :class:`Config` 时显式传；
- 每个字段注明单位与来源（实测值 / 标定产出 / 占位待微调）；
- :class:`Config` 是装配点，各模块从它取自己的配置片段，模块内部不散落魔法数字；
- ``Config.validated()`` 做取值域检查（异常在启动前暴露，而不是飞到一半才发现）。

字段来源与现状
--------------
- ``video.telemetry_lag``：按具体相机与接收链路标定；**标定流程步骤二会给出实测值并覆盖**
  （标定用**收到帧的时刻**测量，给的是绝对对齐量 = 视频链路延时 − 遥测链路延时，可直接回填）；
- ``ballistics``：350ml 矿泉水瓶的占位参数，**需投放试验微调**；
- ``overfly.leg_length_m``：保证平飞的段长，**需实验验证**；
- ``perception.mode`` / ``targeting.selection_rule``：**起飞前按任务选定**。
"""

from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from .video.source import HM30_DEFAULT_RTSP, VideoConfig

__all__ = [
    "AlignConfig",
    "BallisticsConfig",
    "CameraConfig",
    "Config",
    "DropConfig",
    "GripperConfig",
    "GroundConfig",
    "MissionConfig",
    "OverflyConfig",
    "PerceptionConfig",
    "QgcVideoConfig",
    "RecordConfig",
    "RoutesConfig",
    "TargetingConfig",
    "TelemetryConfig",
    "Waypoint",
]

# ---------------------------------------------------------------- 取值域
PERCEPTION_MODES = frozenset({"ocr", "cls12"})
INFERENCE_BACKENDS = frozenset({"trt", "pytorch"})
TRT_DEFAULT_YOLO_MODEL = "models/trt/best2_736x1280_fp16.engine"
TRT_DEFAULT_OCR_DET_MODEL = "models/trt/PP-OCRv6_det_medium_fp16.engine"
TRT_DEFAULT_OCR_REC_MODEL = "models/trt/PP-OCRv6_rec_medium_fp16.engine"
PYTORCH_DEFAULT_YOLO_MODEL = "models/best2.pt"
PYTORCH_DEFAULT_OCR_DET_MODEL = "PP-OCRv6_det_medium.pth"
PYTORCH_DEFAULT_OCR_REC_MODEL = "PP-OCRv6_rec_medium.pth"
TARGET_COLORS = frozenset({"blue", "red"})
SELECTION_RULES = frozenset({"median", "max"})
ALIGN_TIMEOUT_ACTIONS = frozenset({"drop"})
WIND_SOURCES = frozenset({"telemetry", "zero"})
ABORT_ACTIONS = frozenset({"hold", "rtl", "none"})
#: 侦查航线由谁上传：operator = 操作手在 QGC 上传并启动（正式任务）；auto = 本包上传（自动测试）
RECON_UPLOAD_MODES = frozenset({"operator", "auto"})


# ---------------------------------------------------------------- 遥测与控制
def _validate_mavsdk_address(address: object, field_name: str) -> str:
    """校验 MAVSDK 连接或转发地址为非空、无首尾空白且含方案分隔符的字符串。"""
    if (
        not isinstance(address, str)
        or not address
        or address != address.strip()
        or "://" not in address
        or address.startswith("://")
    ):
        raise ValueError(
            f"{field_name} 必须为非空、无首尾空白且包含 '://' 的地址字符串: {address!r}"
        )
    return address


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    """MAVSDK 连接、转发、时间同步、遥测订阅速率与历史缓冲。

    速率字段是**请求给飞控的上发频率**。它们直接决定帧-遥测内插的上限精度：
    固定翼 15~20 m/s 平飞时，位置流 1Hz 的内插误差是米级，10Hz 降到分米级；
    姿态流变化更快，20m 高度下 1° 姿态误差 ≈0.35m 地面误差，所以要求 ≥30Hz。
    姿态统一订阅单四元数流（``quaternion_rate_hz``），欧拉角由归一化四元数派生。
    速率由 :class:`~airdrop.telemetry.MavsdkThread` 在连接就绪后经 ``set_rate_*``
    统一下发（见其 ``_apply_telemetry_rates``）；单条速率失败只记日志，不中断连接。

    ``forward_addresses`` 预留 MAVSDK 内置 MAVLink 转发目标列表；非空时对主连接与
    全部转发地址均启用转发模式。``enable_timesync`` 控制建连后是否启用
    MAVSDK ``TIMESYNC`` 链路时延与时钟偏移诊断。
    """

    system_address: str = "udpin://0.0.0.0:14540"
    forward_addresses: tuple[str, ...] = ()
    enable_timesync: bool = True
    connect_timeout: float = 30.0
    wait_for_health: bool = False
    health_timeout: float = 30.0
    require_health_for_actions: bool = False
    origin_refresh_interval: float = 5.0
    reconnect: bool = True
    reconnect_delay: float = 5.0

    # 遥测订阅速率（Hz）；姿态仅请求四元数流，欧拉角由四元数统一派生
    position_rate_hz: float = 10.0
    position_velocity_ned_rate_hz: float = 10.0
    quaternion_rate_hz: float = 30.0
    # 正式路径按字段源时标对齐；False 仅用于复现旧接收时刻混合的缺陷。
    source_time_alignment: bool = True

    # 历史缓冲：按固定间隔入库（0 = 每次更新都入库）
    history_interval: float = 0.1
    history_maxlen: int = 1200


# ---------------------------------------------------------------- 视频接收
@dataclass(frozen=True, slots=True)
class AlignConfig:
    """帧-遥测对齐。

    ``max_wait``：拍摄时刻晚于最新遥测时最多等待多久（秒）——等到了就内插，
    超时按 ``on_timeout`` 处理（"drop" = 丢弃该帧）。
    """

    mode: str = "interpolate"
    max_wait: float = 1.0
    on_timeout: str = "drop"
    max_extrapolation: float | None = None


# ---------------------------------------------------------------- 视频处理
@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    """视频处理（YOLO + RapidOCR）。**起飞前按任务选模式**。

    - ``mode="ocr"``：YOLO 检出目标框 → 裁剪 → RapidOCR 读印刷数字（编码 00–99）；
    - ``mode="cls12"``：YOLO 12 类直出编号（1–12），无 OCR 环节。

    三条要求：

    1. **``mode="cls12"`` 需要 12 类检测权重**（编号直接来自 YOLO 类别）：权重是单类
       ``target`` 时该模式编号恒为 1——要跑 ``cls12`` 请换成 12 类权重，否则用 ``mode="ocr"``。
    2. **默认推理后端为 TensorRT 离线引擎**：默认路径指向本机经 ``build-trt --target all``
       构建并带伴随清单发布的 ``models/trt/*.engine``；引擎或清单缺失、摘要/环境不匹配时直接报错，
       不做静默回退。需切换 PyTorch 备用权重（``models/best2.pt`` 与 ``models/ppocr/*.pth``）时，
       显式传入 ``--backend pytorch`` 或覆盖对应模型路径。
    3. **``device`` 必须显式给定**：不依赖 ultralytics 的自动检测
       （自动检测会选中 ``cuda:0``，显式指定零成本地固定设备）。
    """

    mode: str = "ocr"
    # YOLO 检测权重（默认 TensorRT 静态 FP16 引擎；可由 --backend pytorch 或显式路径切换为 .pt）
    model_path: str = TRT_DEFAULT_YOLO_MODEL
    device: str = "0"
    conf_threshold: float = 0.25
    imgsz: int = 1280  # YOLO 推理输入尺寸
    opencv_threads: int = 4  # YOLO 导入后恢复 OpenCV 线程数

    # OCR 引擎及本地权重配置（默认 TensorRT FP16 引擎；字典仍位于 models/ppocr）。
    models_dir: str = "models/ppocr"
    det_model: str = TRT_DEFAULT_OCR_DET_MODEL
    rec_model: str = TRT_DEFAULT_OCR_REC_MODEL
    rec_keys: str = "ppocrv6_dict.txt"
    ocr_use_cuda: bool = True

    # OCR 目标形态（实战规格：五边形=正方形+等边三角形，边长 1m）
    target_color: str = "blue"  # blue / red
    target_side_length_m: float = 1.0
    min_side_px: float = 10.0
    max_side_px: float = 400.0
    ocr_conf_threshold: float = 0.6
    ocr_workers: int = 2
    #: OCR 积压告警阈值；待处理裁切图保存在磁盘，请求队列只传有界文件引用。
    ocr_queue_size: int = 500
    # 保留旧字段以兼容配置文件；当前 OCR 逐帧送检，这两个字段不再参与运行时判定。
    ocr_dedupe_s: float = 0.0
    ocr_dedupe_px: float = 0.0

    # 处理落后监控（全帧处理，不抽帧）
    lag_warn_frames: int = 900

    def ocr_engine_config(self):
        """装配 OCR 引擎参数（返回 :class:`~airdrop.perception.OcrEngineConfig`）。"""
        from .perception import OcrEngineConfig

        return OcrEngineConfig(
            model_dir=self.models_dir,
            det_model=self.det_model,
            rec_model=self.rec_model,
            rec_keys=self.rec_keys,
            use_cuda=self.ocr_use_cuda,
        )

    def to_pipeline_config(self, camera=None):
        """装配 :class:`~airdrop.perception.PerceptionWorker` 需要的参数切片。

        ``camera`` 是已载入的 :class:`~airdrop.georef.CameraModel`（可为 None）。
        给了它，检测器就走**预计算 remap** 快路径（比逐帧 undistort 快 3~5 倍），
        并在 ``Detection.extra["undistorted"]`` 上打标记让 georef 不再逐点去畸变；
        同时把 ``calib_size`` 带过去，让"帧尺寸与标定不符"能被拒掉而不是拿错
        内参硬套。不给就退回逐帧 undistortPoints（功能正确，只是慢）。
        """
        from .perception import PerceptionConfigLike

        matrix = None if camera is None else camera.camera_matrix
        dist = None if camera is None else camera.dist_coeffs
        calib_size = None if camera is None else camera.image_size

        return PerceptionConfigLike(
            mode=self.mode,
            model_path=self.model_path,
            device=self.device,
            conf_threshold=self.conf_threshold,
            imgsz=self.imgsz,
            target_color=self.target_color,
            ocr_conf_threshold=self.ocr_conf_threshold,
            ocr_workers=self.ocr_workers,
            ocr_queue_size=self.ocr_queue_size,
            ocr_dedupe_s=self.ocr_dedupe_s,
            ocr_dedupe_px=self.ocr_dedupe_px,
            min_side_px=self.min_side_px,
            max_side_px=self.max_side_px,
            engine=self.ocr_engine_config(),
            camera_matrix=matrix,
            dist_coeffs=dist,
            calib_size=None if calib_size is None else (int(calib_size[0]), int(calib_size[1])),
        )


# ---------------------------------------------------------------- 坐标处理
@dataclass(frozen=True, slots=True)
class CameraConfig:
    """相机模型（内参 + 相机→机身外参），由标定流程产出后加载。"""

    calib_file: str = "camera_calib.json"
    undistort: bool = True
    #: 标定文件缺失时的回退图像尺寸（用于粗估内参；正式任务必须先标定）
    fallback_width: int = 1280
    fallback_height: int = 720

    def load_model(self):
        """按 :attr:`calib_file` 装配 :class:`~airdrop.georef.CameraModel`。"""
        from .georef import load_camera_model

        return load_camera_model(
            self.calib_file,
            fallback_size=(self.fallback_width, self.fallback_height),
        )


@dataclass(frozen=True, slots=True)
class GroundConfig:
    """地面假设。

    平地假设下目标地面高程由**地面点 GPS 与 NED 原点的高差**换算：
    ``ground_z = 原点海拔 - 地面点海拔``（NED 的 z 向下为正）。
    """

    flat: bool = True
    ground_point_lat: float | None = None
    ground_point_lon: float | None = None
    ground_point_alt: float | None = None

    def ground_z(self, origin_alt_m: float | None) -> float | None:
        """地面在 NED 下的 z（向下为正）；缺参数时返回 None。

        ``ground_z = 原点海拔 − 地面点海拔``：三者同高时 ground_z=0，
        地面比原点高时 ground_z 为负（NED 里向上是负）。参数不全**不猜**，
        由调用方决定是否记事件日志。
        """
        if origin_alt_m is None or self.ground_point_alt is None:
            return None
        return float(origin_alt_m) - float(self.ground_point_alt)


# ---------------------------------------------------------------- 目标统计
@dataclass(frozen=True, slots=True)
class TargetingConfig:
    """聚类与结果筛选（scikit-learn DBSCAN）。

    ``selection_rule``：跨聚类标签取中位数（``"median"``，在**去重后**的编号上取，下中位）
    或最大值（``"max"``）对应的类，
    **起飞前按任务选定**，代码不做隐式回退。结果坐标 = 类内成员坐标均值。
    """

    eps_m: float = 1.5  # 聚类半径；应结合目标间距与观测误差配置
    min_samples: int = 2  # 噪声点（label=-1）剔除
    selection_rule: str = "median"
    weight_by_confidence: bool = False  # 开时按置信度加权（聚类与均值同时加权）
    require_label: bool = True  # 只考虑有有效编码的类


# ---------------------------------------------------------------- 弹道与投放
@dataclass(frozen=True, slots=True)
class BallisticsConfig:
    """二次阻力弹道（RK 数值积分）。

    ⚠ **质量是称出来的**（台秤/天平实测，别当待估参数）；``drag_coefficient`` 与
    ``cross_area_m2`` 只以 ``Cd·A`` 的乘积影响弹道，单靠落点数据分不开——固定面积、
    **靠投放试验反演 Cd**（`tools/fit_ballistics.py`，见 :mod:`airdrop.ballistics.fit`）。

    空气密度以**真实海拔**为基准（飞行取 GPS 原点/地面点海拔，反演取投放记录里的
    原点，见 ``BallisticsModel.predict_impact`` 的 ``ground_altitude_m``）：
    ``air_density_isa=False``（默认）在投放海拔算一次常密度；``True`` 则逐级随海拔变化。
    """

    mass_kg: float = 0.365  # **实测称重**（占位值仅用于跑通链路）
    drag_coefficient: float = 0.6  # 投放试验反演（占位值）
    cross_area_m2: float = 0.004  # 几何量（卡尺/投影面积）
    gravity: float = 9.80665
    rk_dt: float = 0.005
    # False（默认）= 在投放（初始）海拔上算一次常密度、全弹道共用；
    # True = 逐级按"地面海拔 + 离地高度"求 ISA 密度（贵 26~30%，高海拔/大落差时更准）
    air_density_isa: bool = False
    wind_source: str = "telemetry"  # telemetry（PX4 风估计）/ zero


@dataclass(frozen=True, slots=True)
class DropConfig:
    """正常投放优先，预测过零后按近靶和沿向距离两级兜底。"""

    radius_m: float = 2.0
    delay_s: float = 0.0  # 指令→离机延迟（状态前推补偿）
    force_after_pass: bool = True
    evaluation_hz: float = 20.0
    fallback_after_m: float = 5.0  # 预测沿航向误差超过该距离后兜底
    post_cross_radius_m: float = 5.0  # 预测确认过零后，当前落点进入该半径则近靶兜底


@dataclass(frozen=True, slots=True)
class OverflyConfig:
    """飞掠航线几何（按空域配置；段长需实验验证）。"""

    heading_deg: float = 0.0
    altitude_m: float = 20.0
    leg_length_m: float = 200.0


@dataclass(frozen=True, slots=True)
class GripperConfig:
    """MAVSDK gripper 投放（PX4 侧需预先配置 gripper 输出）。

    ``instance`` 是 gripper 实例号（MAVSDK ``gripper.release(instance)``）；
    ``release_settle_s`` 是投放指令之后给伺服/挂架留的动作时间——这段时间里
    紧接着的下一条指令容易被飞控以 BUSY 拒绝，等一等更稳。
    """

    enabled: bool = True
    instance: int = 0
    release_settle_s: float = 0.5


# ---------------------------------------------------------------- 航线
@dataclass(frozen=True, slots=True)
class Waypoint:
    """任务航点（WGS84）。``acceptance_radius_m`` 为 0 表示用飞控默认。"""

    lat: float
    lon: float
    alt_m: float
    acceptance_radius_m: float = 0.0


@dataclass(frozen=True, slots=True)
class RoutesConfig:
    """预设航线：侦查段与降落段，**每条腿二选一**（配置航点 或 QGC ``.plan``）。

    * ``recon_route`` / ``recon_plan``：侦查段。plan 模式下是操作手在 QGroundControl
      里画好、另存为 ``.plan`` 的完整航线，本包**原样使用**（不自动补起飞项）；
    * ``landing_route`` / ``land_plan``：飞掠段**之后**要飞的那一段（返航 + 降落）。
      plan 模式下飞掠段插在它前面，合成一条任务上传——"必须让飞控认可的降落剖面"
      因此由画航线的人（QGC）负责；
    * ``backup_point``：没有目标时的备用投放点（Q11）；
    * ``fw_land_angle_deg``：飞控参数 ``FW_LND_ANG``（默认 8.0）。降落预检用它算
      允许的最大下滑角（:func:`airdrop.mission.plan_file.check_fixed_wing_landing`），
      飞机改过这个参数就要同步，否则预检会与飞控的判断不一致。

    一条腿同时给两个来源会在 :meth:`Config.validated` 里报错：让其中一个**静默**优先
    比报错危险得多（飞的可能不是你以为的那条航线）。
    """

    recon_route: tuple[Waypoint, ...] = ()
    backup_point: Waypoint | None = None
    landing_route: tuple[Waypoint, ...] = ()
    #: QGC ``.plan`` 路径（相对仓库根或绝对路径）；空串 = 不用 plan
    recon_plan: str = ""
    land_plan: str = ""
    fw_land_angle_deg: float = 8.0


# ---------------------------------------------------------------- 任务编排
@dataclass(frozen=True, slots=True)
class MissionConfig:
    """任务状态机（计划 4.7）。

    时长类参数都是**上限兜底**：正常流程靠事件推进（mission 完成、出结果），
    只有卡住时才由这些上限把状态机推进到 `ABORT`——所以宁可给宽一点，
    也不要让它去替飞控做决定。

    ``abort_action``：进入 `ABORT` 时下的安全动作——``"hold"``（盘旋，默认，
    把飞机留在空中交给操作手）、``"rtl"``（返航）、``"none"``（什么都不下，
    用于演练/仿真）。链路本身断了时这条指令也发不出去，那种情况交给飞控自己的
    failsafe。

    ``takeoff_first`` / ``land_last``：侦查航线首个航点带**起飞项**（固定翼起飞
    由它承担，计划 4.1）、降落航线末航点带**降落项**。

    ``require_airborne``：``WAIT_AIRBORNE`` 那道门的逃生开关。默认为 ``True``
    （正式任务：必须等飞机真的在空中）；``False`` 时该状态**立即放行**，并记一条
    ``airborne_skipped`` 事件 + WARNING 日志——**只给地面演练/离线测试用**。
    """

    tick_hz: float = 20.0
    init_max_s: float = 30.0  # 等遥测 + NED 原点
    recon_max_s: float = 600.0  # 侦查航线（约 1 分钟）的兜底上限
    hold_process_max_s: float = 10.0  # HOLD_PROCESS 等结果的上限（计划 4.7）
    #: 至少等这么久再接受"没有结果"的判断——否则缓冲里还没被消费的帧会被当成"没看到目标"
    hold_process_min_s: float = 2.0
    land_max_s: float = 900.0  # 飞掠段 + 降落航线的兜底上限
    #: 上传并启动后，等多久确认"飞控真的进了任务模式"（见 MissionRunner 的启动确认）。
    #: 飞控可能拒绝模式切换却仍然回 ACK：不确认的话飞机一直盘旋，要等到状态超时才失败。
    mission_start_timeout_s: float = 20.0
    #: ``WAIT_AIRBORNE`` 等"飞机在空中"的上限与判据：
    #: 以遥测 ``in_air`` 为主，取不到时用 ``relative_altitude_m >= airborne_alt_m`` 兜底
    airborne_timeout_s: float = 1800.0
    airborne_alt_m: float = 5.0
    #: ``False`` = 不等飞机起飞就放行 ``WAIT_AIRBORNE``（**地面演练/测试开关**，正式任务必须为 True）
    require_airborne: bool = True
    #: 侦查航线谁上传：``"operator"``（默认，正式任务：操作手在 QGC 上传并启动）/ ``"auto"``
    recon_upload: str = "operator"
    #: 遥测超过这么久没更新就按链路故障处理（对齐侧 1s 就丢帧了，这里留两次余量）
    telemetry_stale_s: float = 5.0
    abort_action: str = "hold"
    takeoff_first: bool = True
    land_last: bool = True
    #: 是否在侦查后执行目标飞掠与投放阶段。
    drop_stage: bool = True
    #: 投放飞掠后是否装入并执行降落航线。
    auto_land: bool = True


# ---------------------------------------------------------------- 起飞前自检
@dataclass(frozen=True, slots=True)
class PreflightConfig:
    """起飞前自检（正式任务流程的第一步：**载入模型 → 视频自检**）。

    每一项都能单独关掉——测试/SITL 里常常没有相机、没有模型：

    * ``load_detector`` / ``load_ocr`` / ``load_camera``：分别载入 YOLO 权重、
      OCR 权重与字典、相机标定；
    * ``check_video``：视频自检（``video_probe_s`` 窗口内新增至少 ``video_min_frames`` 帧；
      最新帧接收时间须在窗口内，画面分辨率须与有效标定尺寸一致）；
    * ``max_s``：整个预检的总上限。

    ⚠ **关掉 ≠ 通过**：被关掉的检查会记一条 ``preflight`` 事件（``ok=None``），
    正式任务起飞前核一眼就知道哪几项没有把关。
    """

    load_detector: bool = True
    load_ocr: bool = True
    load_camera: bool = True
    check_video: bool = True
    #: 视频探测窗口（秒）与窗口内要求的最少帧数
    video_probe_s: float = 5.0
    video_min_frames: int = 10
    #: 可选的起飞前冷读像素一致性抽检开关；默认关闭，仅用于新相机/解码器环境防呆
    verify_cold_read: bool = False
    cold_read_sample_frames: int = 2
    #: 预检总上限（超过就算失败，避免卡在载入上不动）
    max_s: float = 120.0


# ---------------------------------------------------------------- 记录与回放
@dataclass(frozen=True, slots=True)
class RecordConfig:
    """飞行记录（文本日志/遥测/检测/事件/投放/视频帧）与回放。"""

    dir: str = "flights"
    video: bool = True  # 落盘缓冲内的 jpeg（零重编码）
    telemetry_hz: float = 10.0  # 0 表示订阅并记录每次已接纳的快照更新
    event_eval_hz: float = 5.0  # 释放评估摘要频率


@dataclass(frozen=True, slots=True)
class QgcVideoConfig:
    """可选的 QGC 实时视频发布配置。"""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 5602
    transport: str = "rtp"
    fps: float = 30.0
    bitrate_kbps: int = 2500
    ffmpeg_executable: str | None = None
    history_frames: int = 8
    cloud_max: int = 2000
    eta_window_s: float = 2.0
    write_timeout_s: float = 3.0
    shutdown_timeout_s: float = 5.0
    restart_delay_s: float = 1.0
    max_restarts: int = 3

    def validated(self) -> QgcVideoConfig:  # noqa: PLR0912 - 各参数各自验证便于定位
        """验证网络地址、RTP 端口对与编码参数。"""
        if (
            not isinstance(self.host, str)
            or not self.host
            or any(
                char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:%[]"
                for char in self.host
            )
        ):
            raise ValueError("qgc_video.host 必须是主机名或 IP 地址")
        if self.host.lower() != "localhost":
            bracketed = self.host.startswith("[") and self.host.endswith("]")
            if (self.host.startswith("[") or self.host.endswith("]")) and not bracketed:
                raise ValueError("qgc_video.host 的 IPv6 方括号不匹配")
            address = self.host[1:-1] if bracketed else self.host
            address_part, separator, zone = address.partition("%")
            if separator and not zone:
                raise ValueError("qgc_video.host IPv6 区域标识不能为空")
            try:
                ipaddress.ip_address(address_part)
            except ValueError:
                if ":" in address or separator or bracketed:
                    raise ValueError("qgc_video.host IP 地址格式无效") from None
                hostname = self.host[:-1] if self.host.endswith(".") else self.host
                labels = hostname.split(".")
                if (
                    len(hostname) > 253
                    or all(label.isdecimal() for label in labels)
                    or any(
                        len(label) > 63
                        or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label) is None
                        for label in labels
                    )
                ):
                    raise ValueError("qgc_video.host 主机名格式无效") from None
        if self.transport not in {"rtp", "mpegts"}:
            raise ValueError("qgc_video.transport 只支持 rtp 或 mpegts")
        if not 1 <= self.port <= 65535:
            raise ValueError("qgc_video.port 必须在 1 到 65535 之间")
        if self.transport == "rtp" and self.port == 65535:
            raise ValueError("RTP 视频端口必须留出后续 RTCP 端口")
        if not math.isfinite(self.fps) or not 0 < self.fps <= 60:
            raise ValueError("qgc_video.fps 必须在 (0, 60] 范围内")
        if self.bitrate_kbps < 64 or self.bitrate_kbps > 100_000:
            raise ValueError("qgc_video.bitrate_kbps 必须在 64 到 100000 之间")
        for name, value, minimum in (
            ("history_frames", self.history_frames, 1),
            ("cloud_max", self.cloud_max, 1),
            ("max_restarts", self.max_restarts, 0),
        ):
            if value < minimum:
                raise ValueError(f"qgc_video.{name} 必须大于等于 {minimum}")
        for name in ("eta_window_s", "write_timeout_s", "shutdown_timeout_s", "restart_delay_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"qgc_video.{name} 必须是正的有限秒数")
        if self.ffmpeg_executable is not None and not self.ffmpeg_executable.strip():
            raise ValueError("qgc_video.ffmpeg_executable 不能为空字符串")
        return self


# ---------------------------------------------------------------- 顶层装配
@dataclass(frozen=True, slots=True)
class Config:
    """整个系统的配置装配点。"""

    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    video: VideoConfig = field(default_factory=lambda: VideoConfig(url=HM30_DEFAULT_RTSP))
    align: AlignConfig = field(default_factory=AlignConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    ground: GroundConfig = field(default_factory=GroundConfig)
    targeting: TargetingConfig = field(default_factory=TargetingConfig)
    ballistics: BallisticsConfig = field(default_factory=BallisticsConfig)
    drop: DropConfig = field(default_factory=DropConfig)
    overfly: OverflyConfig = field(default_factory=OverflyConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    routes: RoutesConfig = field(default_factory=RoutesConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    preflight: PreflightConfig = field(default_factory=PreflightConfig)
    record: RecordConfig = field(default_factory=RecordConfig)
    qgc_video: QgcVideoConfig = field(default_factory=QgcVideoConfig)

    def validated(self) -> Config:  # noqa: PLR0912, PLR0915 - 逐片段取值域检查保持串行可读
        """取值域检查：不合法就抛错，别等飞到一半才发现。"""
        if self.perception.mode not in PERCEPTION_MODES:
            raise ValueError(
                f"perception.mode 只支持 {sorted(PERCEPTION_MODES)}: {self.perception.mode!r}"
            )
        if self.perception.target_color not in TARGET_COLORS:
            raise ValueError(
                f"perception.target_color 只支持 {sorted(TARGET_COLORS)}: "
                f"{self.perception.target_color!r}"
            )
        if self.targeting.selection_rule not in SELECTION_RULES:
            raise ValueError(
                f"targeting.selection_rule 只支持 {sorted(SELECTION_RULES)}: "
                f"{self.targeting.selection_rule!r}"
            )
        if self.align.on_timeout not in ALIGN_TIMEOUT_ACTIONS:
            raise ValueError(
                f"align.on_timeout 只支持 {sorted(ALIGN_TIMEOUT_ACTIONS)}: "
                f"{self.align.on_timeout!r}"
            )
        if self.ballistics.wind_source not in WIND_SOURCES:
            raise ValueError(
                f"ballistics.wind_source 只支持 {sorted(WIND_SOURCES)}: "
                f"{self.ballistics.wind_source!r}"
            )
        self._validated_ballistics()
        self._validated_perception_backends()
        self._validated_telemetry()
        if not math.isfinite(self.record.telemetry_hz) or self.record.telemetry_hz < 0:
            raise ValueError(f"record.telemetry_hz 必须为有限非负数: {self.record.telemetry_hz}")
        if self.perception.ocr_workers < 1:
            raise ValueError(f"perception.ocr_workers 至少为 1: {self.perception.ocr_workers}")
        if self.perception.ocr_queue_size < 1:
            raise ValueError(
                f"perception.ocr_queue_size 至少为 1: {self.perception.ocr_queue_size}"
            )
        if type(self.perception.opencv_threads) is not int or self.perception.opencv_threads < 1:
            raise ValueError(
                "perception.opencv_threads 必须是至少为 1 的整数: "
                f"{self.perception.opencv_threads!r}"
            )
        if self.perception.imgsz < 32:
            raise ValueError(f"perception.imgsz 太小: {self.perception.imgsz}")
        if self.perception.min_side_px >= self.perception.max_side_px:
            raise ValueError(
                "perception 像素边长区间无效: "
                f"{self.perception.min_side_px} >= {self.perception.max_side_px}"
            )
        if self.perception.ocr_dedupe_s < 0 or self.perception.ocr_dedupe_px < 0:
            raise ValueError("perception 去重阈值不能为负")
        if self.targeting.eps_m <= 0:
            raise ValueError(f"targeting.eps_m 必须为正: {self.targeting.eps_m}")
        if self.drop.radius_m <= 0:
            raise ValueError(f"drop.radius_m 必须为正: {self.drop.radius_m}")
        if not math.isfinite(self.drop.fallback_after_m) or self.drop.fallback_after_m <= 0:
            raise ValueError(f"drop.fallback_after_m 必须是有限正数: {self.drop.fallback_after_m}")
        if not math.isfinite(self.drop.post_cross_radius_m) or self.drop.post_cross_radius_m <= 0:
            raise ValueError(
                f"drop.post_cross_radius_m 必须是有限正数: {self.drop.post_cross_radius_m}"
            )
        if self.mission.abort_action not in ABORT_ACTIONS:
            raise ValueError(
                f"mission.abort_action 只支持 {sorted(ABORT_ACTIONS)}: "
                f"{self.mission.abort_action!r}"
            )
        if self.mission.tick_hz <= 0:
            raise ValueError(f"mission.tick_hz 必须为正: {self.mission.tick_hz}")
        for name in (
            "init_max_s",
            "recon_max_s",
            "land_max_s",
            "mission_start_timeout_s",
            "airborne_timeout_s",
            "telemetry_stale_s",
        ):
            value = getattr(self.mission, name)
            if value <= 0:
                raise ValueError(f"mission.{name} 必须为正: {value}")
        if self.mission.hold_process_max_s < 0 or self.mission.hold_process_min_s < 0:
            raise ValueError("mission 的 HOLD_PROCESS 时长不能为负")
        if self.mission.hold_process_min_s > self.mission.hold_process_max_s:
            raise ValueError(
                "mission.hold_process_min_s 不能大于 hold_process_max_s: "
                f"{self.mission.hold_process_min_s} > {self.mission.hold_process_max_s}"
            )
        if self.gripper.instance < 0:
            raise ValueError(f"gripper.instance 不能为负: {self.gripper.instance}")
        if self.gripper.release_settle_s < 0:
            raise ValueError(f"gripper.release_settle_s 不能为负: {self.gripper.release_settle_s}")
        if self.routes.recon_route and self.routes.recon_plan:
            raise ValueError(
                "侦查段只能二选一：routes.recon_route（配置航点）与 "
                f"routes.recon_plan（{self.routes.recon_plan}）同时给了"
            )
        if self.routes.landing_route and self.routes.land_plan:
            raise ValueError(
                "降落段只能二选一：routes.landing_route（配置航点）与 "
                f"routes.land_plan（{self.routes.land_plan}）同时给了"
            )
        if not 0.0 < self.routes.fw_land_angle_deg <= 45.0:
            raise ValueError(
                f"routes.fw_land_angle_deg 应在 (0, 45] 度：{self.routes.fw_land_angle_deg}"
            )
        if self.mission.recon_upload not in RECON_UPLOAD_MODES:
            raise ValueError(
                f"mission.recon_upload 只支持 {sorted(RECON_UPLOAD_MODES)}: "
                f"{self.mission.recon_upload!r}"
            )
        if self.mission.airborne_alt_m < 0:
            raise ValueError(f"mission.airborne_alt_m 不能为负：{self.mission.airborne_alt_m}")
        if self.preflight.video_probe_s <= 0 or self.preflight.max_s <= 0:
            raise ValueError(
                "preflight.video_probe_s / max_s 必须为正："
                f"{self.preflight.video_probe_s} / {self.preflight.max_s}"
            )
        if self.preflight.video_min_frames < 1:
            raise ValueError(
                f"preflight.video_min_frames 至少为 1：{self.preflight.video_min_frames}"
            )
        if self.preflight.cold_read_sample_frames < 1:
            raise ValueError(
                "preflight.cold_read_sample_frames 至少为 1："
                f"{self.preflight.cold_read_sample_frames}"
            )
        self.video.validated()
        self.qgc_video.validated()
        return self

    def _validated_telemetry(self) -> None:
        """校验遥测连接地址、转发地址、时间同步开关与订阅速率。"""
        t = self.telemetry
        system_address = _validate_mavsdk_address(t.system_address, "telemetry.system_address")
        if type(t.forward_addresses) is not tuple:
            raise ValueError(
                f"telemetry.forward_addresses 必须为 tuple[str, ...]: {t.forward_addresses!r}"
            )
        seen: set[str] = {system_address}
        for index, address in enumerate(t.forward_addresses):
            validated = _validate_mavsdk_address(address, f"telemetry.forward_addresses[{index}]")
            if validated == system_address:
                raise ValueError(
                    f"telemetry.forward_addresses[{index}] 不能与 telemetry.system_address 重复: "
                    f"{validated!r}"
                )
            if validated in seen:
                raise ValueError(f"telemetry.forward_addresses 存在重复地址: {validated!r}")
            seen.add(validated)
        if type(t.enable_timesync) is not bool:
            raise ValueError(f"telemetry.enable_timesync 必须为布尔值: {t.enable_timesync!r}")
        for name in (
            "position_rate_hz",
            "position_velocity_ned_rate_hz",
            "quaternion_rate_hz",
        ):
            value = getattr(t, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"telemetry.{name} 必须为有限非负数: {value}")

    def _validated_ballistics(self) -> None:
        """弹道参数的取值域检查（单独一个方法，好让 ``validated`` 保持扁平）。

        ``gravity`` 必须为正值；否则弹道不会按预期穿过地面，预测会持续到达
        积分时限并且投放判据无法获得有效结果。
        """
        b = self.ballistics
        if b.mass_kg <= 0:
            raise ValueError(f"ballistics.mass_kg 必须为正: {b.mass_kg}")
        if b.gravity <= 0:
            raise ValueError(f"ballistics.gravity 必须为正: {b.gravity}")
        if b.drag_coefficient < 0:
            raise ValueError(f"ballistics.drag_coefficient 不能为负: {b.drag_coefficient}")
        if b.cross_area_m2 < 0:
            raise ValueError(f"ballistics.cross_area_m2 不能为负: {b.cross_area_m2}")
        if b.rk_dt <= 0:
            raise ValueError(f"ballistics.rk_dt 必须为正: {b.rk_dt}")

    def _validated_perception_backends(self) -> None:
        """基于后缀与设备配置校验 YOLO / OCR 推理后端契约（不触发重库导入）。"""
        p = self.perception
        if not isinstance(p.model_path, str) or not p.model_path.strip():
            raise ValueError(f"perception.model_path 不能为空: {p.model_path!r}")
        model_suffix = Path(p.model_path).suffix.lower()
        if model_suffix not in (".pt", ".engine"):
            raise ValueError(f"perception.model_path 仅支持 .pt 或 .engine 权重: {p.model_path!r}")
        if model_suffix == ".engine":
            from .perception.trt_runtime import parse_cuda_device_id

            parse_cuda_device_id(p.device)

        if not isinstance(p.det_model, str) or not p.det_model.strip():
            raise ValueError(f"perception.det_model 不能为空: {p.det_model!r}")
        if not isinstance(p.rec_model, str) or not p.rec_model.strip():
            raise ValueError(f"perception.rec_model 不能为空: {p.rec_model!r}")
        det_suffix = Path(p.det_model).suffix.lower()
        rec_suffix = Path(p.rec_model).suffix.lower()
        if det_suffix not in (".pth", ".engine") or rec_suffix not in (".pth", ".engine"):
            raise ValueError(
                "perception.det_model 与 rec_model 仅支持 .pth 或 .engine 权重: "
                f"{p.det_model!r} / {p.rec_model!r}"
            )
        if det_suffix != rec_suffix:
            raise ValueError(
                "perception.det_model 与 rec_model 必须同为 .pth 或同为 .engine: "
                f"{p.det_model!r} / {p.rec_model!r}"
            )
        if det_suffix == ".engine" and p.ocr_use_cuda is not True:
            raise ValueError(
                "perception.det_model / rec_model 使用 .engine 时必须启用 perception.ocr_use_cuda"
            )

    def replace(self, **changes) -> "Config":
        """派生新配置（浅层替换顶层片段）。"""
        return replace(self, **changes)
