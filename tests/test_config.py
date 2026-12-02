"""配置装配与取值域校验测试。

配置是"起飞前唯一的参数入口"，所以校验必须在启动前把非法值拦下来
（而不是飞到一半才发现 selection_rule 写错）。
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from airdrop import (
    AlignConfig,
    BallisticsConfig,
    Config,
    DropConfig,
    GripperConfig,
    MissionConfig,
    PerceptionConfig,
    PreflightConfig,
    TargetingConfig,
    TelemetryConfig,
    VideoConfig,
)
from airdrop.config import (
    PYTORCH_DEFAULT_OCR_DET_MODEL,
    PYTORCH_DEFAULT_OCR_REC_MODEL,
    PYTORCH_DEFAULT_YOLO_MODEL,
    RECON_UPLOAD_MODES,
    TRT_DEFAULT_OCR_DET_MODEL,
    TRT_DEFAULT_OCR_REC_MODEL,
    TRT_DEFAULT_YOLO_MODEL,
)


def test_default_config_is_valid() -> None:
    """默认配置必须直接可用（默认值即"能跑"的那一组）。"""
    cfg = Config().validated()
    assert cfg.perception.mode == "ocr"
    assert cfg.perception.model_path == TRT_DEFAULT_YOLO_MODEL
    assert cfg.perception.det_model == TRT_DEFAULT_OCR_DET_MODEL
    assert cfg.perception.rec_model == TRT_DEFAULT_OCR_REC_MODEL
    assert cfg.perception.models_dir == "models/ppocr"
    assert cfg.perception.ocr_use_cuda is True
    assert PYTORCH_DEFAULT_YOLO_MODEL.endswith(".pt")
    assert PYTORCH_DEFAULT_OCR_DET_MODEL.endswith(".pth")
    assert PYTORCH_DEFAULT_OCR_REC_MODEL.endswith(".pth")
    assert cfg.perception.opencv_threads == 4
    assert cfg.targeting.selection_rule == "median"
    assert cfg.align.max_wait == 1.0
    assert cfg.align.on_timeout == "drop"
    assert cfg.drop.radius_m == 2.0
    assert cfg.drop.force_after_pass is True
    assert cfg.drop.fallback_after_m == 5.0
    assert cfg.drop.post_cross_radius_m == 5.0
    assert cfg.overfly.altitude_m == 20.0
    assert cfg.video.telemetry_lag > 0
    assert cfg.telemetry.forward_addresses == ()
    assert cfg.telemetry.enable_timesync is True


def test_mission_config_defaults_match_plan() -> None:
    """计划 4.7 写死的几个数：HOLD_PROCESS 上限 10s、判据 20Hz、超时兜底。"""
    mission = MissionConfig()
    assert mission.hold_process_max_s == 10.0
    assert mission.tick_hz == 20.0 == Config().drop.evaluation_hz
    assert mission.abort_action == "hold"
    assert mission.takeoff_first and mission.land_last
    assert mission.telemetry_stale_s > Config().align.max_wait, (
        "状态机的链路看门狗要比对齐的超时宽——单帧同步不上不该把整个任务判失败"
    )
    assert Config().gripper.instance == 0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"perception": PerceptionConfig(mode="cls100")}, "perception.mode"),
        ({"perception": PerceptionConfig(target_color="green")}, "target_color"),
        ({"targeting": TargetingConfig(selection_rule="mode")}, "selection_rule"),
        ({"targeting": TargetingConfig(eps_m=0.0)}, "eps_m"),
        ({"perception": PerceptionConfig(ocr_workers=0)}, "ocr_workers"),
        ({"perception": PerceptionConfig(opencv_threads=0)}, "opencv_threads"),
        ({"perception": PerceptionConfig(opencv_threads=-1)}, "opencv_threads"),
        ({"perception": PerceptionConfig(opencv_threads=2.0)}, "opencv_threads"),
        ({"perception": PerceptionConfig(opencv_threads=True)}, "opencv_threads"),
        ({"perception": PerceptionConfig(imgsz=16)}, "imgsz"),
        ({"align": AlignConfig(on_timeout="skip")}, "on_timeout"),
        ({"ballistics": BallisticsConfig(wind_source="manual")}, "wind_source"),
        ({"mission": MissionConfig(abort_action="land")}, "abort_action"),
        ({"mission": MissionConfig(tick_hz=0.0)}, "tick_hz"),
        ({"mission": MissionConfig(recon_max_s=-1.0)}, "recon_max_s"),
        ({"mission": MissionConfig(hold_process_min_s=20.0)}, "hold_process_min_s"),
        ({"mission": MissionConfig(recon_upload="manual")}, "recon_upload"),
        ({"mission": MissionConfig(airborne_alt_m=-1.0)}, "airborne_alt_m"),
        ({"mission": MissionConfig(airborne_timeout_s=0.0)}, "airborne_timeout_s"),
        ({"preflight": PreflightConfig(video_min_frames=0)}, "video_min_frames"),
        ({"preflight": PreflightConfig(cold_read_sample_frames=0)}, "cold_read_sample_frames"),
        ({"preflight": PreflightConfig(video_probe_s=0.0)}, "video_probe_s"),
        ({"preflight": PreflightConfig(max_s=-1.0)}, "max_s"),
        ({"gripper": GripperConfig(instance=-1)}, "gripper.instance"),
        ({"gripper": GripperConfig(release_settle_s=-0.5)}, "release_settle_s"),
        ({"drop": DropConfig(fallback_after_m=0.0)}, "fallback_after_m"),
        ({"drop": DropConfig(fallback_after_m=float("nan"))}, "fallback_after_m"),
        ({"drop": DropConfig(post_cross_radius_m=0.0)}, "post_cross_radius_m"),
        ({"drop": DropConfig(post_cross_radius_m=float("nan"))}, "post_cross_radius_m"),
        ({"telemetry": TelemetryConfig(system_address="")}, "system_address"),
        ({"telemetry": TelemetryConfig(system_address="   ")}, "system_address"),
        ({"telemetry": TelemetryConfig(system_address=" udpin://0.0.0.0:14540")}, "system_address"),
        ({"telemetry": TelemetryConfig(system_address="udpin://0.0.0.0:14540 ")}, "system_address"),
        ({"telemetry": TelemetryConfig(system_address="127.0.0.1:14540")}, "system_address"),
        ({"telemetry": TelemetryConfig(system_address=cast(Any, 14540))}, "system_address"),
        ({"telemetry": TelemetryConfig(forward_addresses=("",))}, "forward_addresses"),
        (
            {"telemetry": TelemetryConfig(forward_addresses=(" udpout://127.0.0.1:14550",))},
            "forward_addresses",
        ),
        (
            {"telemetry": TelemetryConfig(forward_addresses=("127.0.0.1:14550",))},
            "forward_addresses",
        ),
        (
            {
                "telemetry": TelemetryConfig(
                    forward_addresses=("udpout://127.0.0.1:14550", "udpout://127.0.0.1:14550")
                )
            },
            "forward_addresses",
        ),
        (
            {
                "telemetry": TelemetryConfig(
                    system_address="udpin://0.0.0.0:14540",
                    forward_addresses=("udpin://0.0.0.0:14540",),
                )
            },
            "forward_addresses",
        ),
        (
            {
                "telemetry": TelemetryConfig(
                    forward_addresses=cast(Any, ["udpout://127.0.0.1:14550"])
                )
            },
            "forward_addresses",
        ),
        ({"telemetry": TelemetryConfig(enable_timesync=cast(Any, 1))}, "enable_timesync"),
        ({"telemetry": TelemetryConfig(enable_timesync=cast(Any, "true"))}, "enable_timesync"),
    ],
)
def test_invalid_values_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Config(**changes).validated()


def test_invalid_video_config_rejected() -> None:
    """VideoConfig 自己的校验也要被 Config.validated() 带出来。"""
    bad = Config(video=VideoConfig(transport="quic"))
    with pytest.raises(ValueError, match="传输层"):
        bad.validated()


def test_telemetry_config_defaults_match_requirement() -> None:
    """速率下限是内插精度的前提（见 plan 4.x）：位置 ≥10Hz、姿态四元数 ≥30Hz。"""
    tel = TelemetryConfig()
    assert tel.position_velocity_ned_rate_hz >= 10.0
    assert tel.quaternion_rate_hz >= 30.0
    assert not hasattr(tel, "attitude_rate_hz")
    assert "attitude_rate_hz" not in TelemetryConfig.__dataclass_fields__
    assert tel.history_interval > 0.0
    assert tel.forward_addresses == ()
    assert tel.enable_timesync is True


def test_telemetry_forwarding_and_timesync_valid_values_accepted() -> None:
    """合法的转发地址元组与时间同步布尔开关应通过配置校验。"""
    cfg = Config(
        telemetry=TelemetryConfig(
            system_address="udpin://0.0.0.0:14540",
            forward_addresses=("udpout://127.0.0.1:14550", "udpout://127.0.0.1:14551"),
            enable_timesync=False,
        )
    ).validated()
    assert cfg.telemetry.forward_addresses == (
        "udpout://127.0.0.1:14550",
        "udpout://127.0.0.1:14551",
    )
    assert cfg.telemetry.enable_timesync is False


def test_preflight_and_airborne_defaults_match_the_new_flow() -> None:
    """正式流程的三个默认值："检查全开"、"等起飞"、"侦查航线人工上传"。

    它们都是安全侧的默认：默认不放过任何一项检查、默认不在停机坪上进侦查、
    默认不覆盖操作手画好的侦查航线（``auto`` 只给自动测试用）。
    """
    preflight = PreflightConfig()
    assert preflight.load_detector and preflight.load_ocr and preflight.load_camera
    assert preflight.check_video
    assert preflight.video_probe_s > 0 and preflight.video_min_frames >= 1
    assert preflight.max_s >= preflight.video_probe_s

    mission = MissionConfig()
    assert mission.recon_upload == "operator", "默认必须等操作手在 QGC 上传并启动"
    assert mission.drop_stage is True
    assert mission.auto_land is True
    assert mission.airborne_alt_m > 0.0, "收不到 in_air 时的兜底判据要有非零门限"
    assert mission.airborne_timeout_s > 0.0
    assert frozenset({"operator", "auto"}) == RECON_UPLOAD_MODES


def test_require_airborne_defaults_to_true() -> None:
    """``require_airborne`` 默认 True：正式任务必须等飞机真的在空中。

    ``False`` 是地面演练/离线测试的临时放行开关（``WAIT_AIRBORNE`` 立即放行 + 记
    ``airborne_skipped``），默认值绝不能反过来——那等于让飞机在停机坪上开始侦查。
    """
    assert MissionConfig().require_airborne is True
    assert Config().mission.require_airborne is True
