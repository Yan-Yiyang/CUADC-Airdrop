# CUADC固定翼无人机侦查与打击控制项目：项目手册（用户 / 代码审查者 / 维护者）

> 版本：`airdrop.__version__` = **3.0.0**；本文档面向 v3.0.0 的代码状态。
> 本文所有**签名与默认值**来自机器自省（`python -m airdrop.run dump-api` 产出 `docs/api_reference.md`），
> **不是手抄**；字段语义、失败语义与流程说明由人工逐文件核对源码后写出，
> 关键处以 `文件:行号` 或 `模块.函数` 标注。
> 文中所有 `airdrop.*` 形式的引用都经过核验：能真正 `import` + `getattr` 解析到。
> §3 的代表性装配示例由 `tests/test_handbook.py` 验证，算法行为由各模块专项回归验证；文档一致性由
> `python -m airdrop.run check-docs` 把关（参数齐全 / 引用可解析 / 产物文件名齐全 / 无编造参数名）。

## 0. 这份文档怎么用

### 0.1 三条阅读路径

| 你是 | 从哪读起 | 目的 |
| --- | --- | --- |
| **用户**（要飞一次任务 / 跑一次投放试验） | [§5 输入与输出](#5-输入与输出) → [§6 使用流程](#6-使用流程) → [§8 常见问题与排障](#8-常见问题与排障) | 知道要准备什么、敲哪条命令、产物在哪、出错看什么 |
| **代码审查者**（评估这份实现能不能用） | [§7 代码审查速查](#7-代码审查速查) → [§2 数据流与模块依赖](#2-数据流与模块依赖) → [§3 模块逐个说明](#3-模块逐个说明) | 找不变量、失败语义、注入点、边界条件 |
| **维护者**（改代码 / 加功能） | [§3 模块逐个说明](#3-模块逐个说明) → [§4 参数总表](#4-参数总表) → [§9 已知边界与未验证项](#9-已知边界与未验证项) | 知道改哪一处、哪些参数会影响什么、哪些结论没验证过 |

### 0.2 与其它文档的分工（冲突时以谁为准）

| 文档 | 讲什么 | 权威性 |
| --- | --- | --- |
| `README.md` | 怎么用：安装、四条入口、配置速览、安全提示 | 使用口径 |
| **本文档** `docs/handbook.md` | 全景手册：目录、数据流、逐模块调用方法、参数总表、输入输出、流程、审查清单、排障 | 使用 + 审查口径 |
| `AGENTS.md` | 面向 AI 智能体的执行约束、代码入口与按需阅读索引 | 智能体工作指南 |
| `docs/calibration_opencv.md` | 三步标定与 OpenCV 问题及易错点记录（方程、判据与后端约束） | **实测口径** |
| `docs/video_hm30_ffmpeg.md` | 图传接收、冷热存储与排障 | **实测口径** |
| `docs/perception_ocr.md` | 检测/OCR 细节：转正形态门限、Cls 权重命名与方向诊断 | **实测口径** |
| `docs/ballistics_fit.md` | 投放记录与反演：可辨识性判据、σ、留一验证 | **实测口径** |

**冲突时的优先级**：当前代码、配置与测试 > 相关专题文档 > 本手册 > `AGENTS.md`/`README.md` 的概述性描述。
本文档刻意**不复制**专题笔记里的长篇实测结论，只给一行指针——要动那条链路前先读笔记。

### 0.3 一分钟了解这个项目

固定翼无人机（PX4 + MAVSDK）"先侦查后空投"：

```
起飞 → 预设侦查航线（约 1 分钟）→ 盘旋 hold
     → 感知（YOLO 检测 + OCR 读编号）→ 像素→NED 坐标解算 → 目标统计（聚类 + 选唯一）
     ├─ 有结果 → 飞掠航点（航向/高度/段长按配置）+ 降落航线，合并上传
     └─ 无结果 → 以备用点为目标生成同样航点
     → 飞掠段：预测沿向过零且横向合格时优先投；过零后进入近靶半径或沿向距离兜底
     → 沿降落航线返航降落
全程：飞行目录（文本日志/遥测/检测/事件/投放/视频帧）写入磁盘，飞后可回放迭代
投放后：量出实际落点 → 反演弹道参数（质量是称出来的，反演识别的是 κ=Cd·A/m）
```

---

## 1. 仓库目录总览

### 1.1 顶层布局

| 路径 | 用途 | 关键文件 | 进 git？ |
| --- | --- | --- | --- |
| `airdrop/` | 唯一的运行时代码包（按职责拆分子包，见 §3） | `__init__.py`（公开 API 统一导出）、`config.py`（全部参数） | 是 |
| `airdrop/config.py` | **全部参数的唯一集中处**（frozen dataclass + 取值域校验） | `Config`、`Config.validated` | 是 |
| `tools/` | 一次性离线工具（**纯库模块**：文件内常量 = 默认值，暴露 `build_config(**覆盖)` / `main(**kwargs)`；命令行解析归 §6.2 的 `airdrop/run.py`） | `fetch_models.py`、`fit_ballistics.py`、`dump_api.py`、`check_docs.py`、性能诊断工具 | 是 |
| `airdrop/runtime/` | real/SITL 在线任务、运行参数、共享组件与生命周期；离线回放复用感知组件 | `options.py`、`components.py`、`session.py` | 是 |
| `airdrop/run.py` | **主仓命令行入口**：argparse 子命令 → 关键字覆盖到各入口的 `build_config`/`main`（见 §6.2） | `run.py`、`airdrop/_lazy.py`（PEP 562 惰性导出） | 是 |
| `tests/` | pytest 套件，按 fast/offline/platform/all 分层选择 | `conftest.py`、`test_e2e.py`、`test_fit.py`、`test_plan.py`、`test_tool_repositories.py` | 是 |
| `docs/` | 按职责组织的专题说明与本手册 | `handbook.md`、`simulation_world.md`、`calibration_opencv.md`、`video_hm30_ffmpeg.md`、`perception_ocr.md`、`ballistics_fit.md` | 是 |
| `vendor/airdrop-sim/` | **仿真模块**：世界（生成产物：两个 `.sdf` + 网格/贴图）+ 带下视相机的机型 + PX4 airframe + 装机/启动脚本；生成器是 `vendor/airdrop-sim/airdrop_sim/make_world.py`，布局与启动见 [`simulation_world.md`](simulation_world.md)，模块说明见 [`../vendor/airdrop-sim/README.md`](../vendor/airdrop-sim/README.md) | `vendor/airdrop-sim/airdrop_sim/assets/worlds/cuadc/cuadc_recon_strike_r1.sdf`、`r2.sdf` | 是 |
| `routes/` | 操作手本地 `.plan` 航线，按配置导入 | `recon.plan`、`land.plan`（由使用者准备） | 说明文件入库；航线忽略 |
| `models/` | 本地模型权重与字典（**字典入库、权重不入库**） | `best2.pt`、`ppocr/*.pth`、`ppocr/ppocrv6_dict.txt` | 字典是；权重否 |
| `.venv/` | 项目虚拟环境（由 uv 管理） | — | 否 |
| `PX4-Autopilot-1.17.0/` | PX4 固件源码，**仅供查阅，禁止当项目代码修改** | — | 否 |
| `qgroundcontrol-master/` | QGC 地面站源码，同上（`MissionManager/LandingComplexItem.cc` 是 `.plan` 复杂项展开的权威依据） | — | 否 |
| `flights/` | **运行期产物**：`record.dir` 默认值，每次飞行一个子目录 | 见 §5.1 | 否（已 ignore） |
| 飞行记录目录内 `crops/`、`ocr_spool/` | 裁切 JPG、JSONL 索引及 OCR 磁盘积压 | — | 随飞行记录保留 |
| pytest `tmp_path` | 测试用的系统临时工作目录，每个用例隔离（见 §5.6） | — | 否 |
| `.idea/`、`.vscode/` | 常见编辑器配置目录 | — | 否（已 ignore） |

### 1.2 `airdrop/` 包内布局

| 子包 / 模块 | 一句话职责 | 关键类型 |
| --- | --- | --- |
| `airdrop/telemetry/` | 遥测与控制：MAVSDK 工作线程、线程安全代理、任务级控制器 | `MavsdkThread`、`TelemetryBroker`、`TelemetrySnapshot`、`DroneController`、`MissionController`、`NedOrigin` |
| `airdrop/video/` | 图传接收：PyAV 单路采集、帧-遥测对齐与冷热存储 | `Hm30VideoSource`、`FrameTelemetryAligner`、`AlignedSample`、`AlignmentBuffer`、`AlignmentWriter`、`BufferedFrame` |
| `airdrop/record/` | 记录与回放：飞行目录写入磁盘、按原时间轴重放 | `FlightRecorder`、`EventLog`、`DropWriter`、`DetectionWriter`、`ReplayVideoSource`、`TelemetryPacer`、`FlightLog` |
| `airdrop/perception/` | 视频处理：YOLO 检测 +（OCR 读编号 \| 12 类直出） | `Detector`、`DetectionBatch`、`OpenCvPostProcess`、`OcrEngine`、`OcrWorkerPool`、`PerceptionWorker`、`Detection` |
| `airdrop/georef/` | 坐标处理：像素 → NED（视线与地面求交）→ WGS84 | `CameraModel`、`pixel_to_ned`、`cross_check_by_side`、`LLARef`、`wgs84_to_ned` |
| `airdrop/targeting/` | 目标统计：DBSCAN 聚类 + 按编号选唯一结果 | `TargetPoint`、`Cluster`、`TargetingResult`、`analyze` |
| `airdrop/ballistics/` | 弹道与投放：落点预测、投放判据、投放记录与参数反演 | `BallisticsModel`、`ReleaseJudge`、`DropRecord`、`fit_ballistics` |
| `airdrop/mission/` | 任务编排：状态机、任务项、QGC 航线解析、航线规划、坐标解算、主循环 | `MissionState`、`MissionRunner`、`MissionItem`、`load_plan`、`check_fixed_wing_landing`、`build_drop_mission`、`TargetTracker` |
| `airdrop/preflight.py` | 起飞前自检：载入模型（detector/ocr/camera）→ 视频自检（各项可关） | `Preflight`、`PreflightCheck`、`PreflightError`、`PreflightLike`、`PreflightConfig` |
| `airdrop/mission/items.py` | **任务项的唯一表示**（MAVLink 级：command/frame/params/位置）与 `MAV_CMD_*`/`MAV_FRAME_*` 常量 | `MissionItem`、`UNSET`、`command_name` |
| `airdrop/mission/plan_file.py` | QGC `.plan` 解析（含复杂项展开）+ 固定翼降落预检（纯 JSON，离线） | `load_plan`、`QgcPlan`、`PlanError`、`check_fixed_wing_landing` |
| `airdrop/config.py` | 全部配置参数（冻结 dataclass） | `Config` 及各配置片段 |

### 1.3 版本控制忽略约定

`.gitignore` 的主要规则如下：

| 规则 | 覆盖范围 |
| --- | --- |
| `models/**/*.pt` / `*.pth` / `*.onnx` / `*.engine` / `models/trt/` | YOLO、PP-OCR 源权重与本机编译的 TensorRT 引擎及伴随清单**不入库**；`models/**/.gitkeep` 保留 |
| `!models/**/.gitkeep` + 字典例外 | `models/ppocr/ppocrv6_dict.txt`、`ppocrv6_tiny_dict.txt` **入库**，用于固定识别字符集 |
| `log/`、`_cropdiag/`、`_e2e/`、`*.log` | 排故产物与文本日志 |
| `flights/` | **飞行记录产物**（`FlightRecorder` 的输出目录） |
| `.coverage*`、`coverage.xml`、`htmlcov/` | 覆盖率产物 |
| `.venv/`、`__pycache__/`、`*.py[cod]`、`.pytest_cache/` 等 | 环境与缓存 |
| `.*-tmp/`、`pytest-cache-files-*/` | 本地临时演练目录与测试缓存目录 |
| `PX4-Autopilot-1.17.0/`、`qgroundcontrol-master/` | 第三方参考源码目录 |

注意：

* **`camera_calib.json`（标定产物）未被 `.gitignore` 忽略**：属于随任务使用的标定配置，是否入库由使用方自行决定（本仓库默认不入库、也不忽略）。
* `flights/` 与操作手 `.plan` 航线文件均默认忽略；实际任务需自行记录所用航线版本或散列，仓库不分发具体场地航线。

### 1.4 `models/` 目录与模型文件（文件是否可用以实际安装为准）

| 文件 | 进 git | 用途 |
| --- | --- | --- |
| `models/.gitkeep` | 是 | 目录占位 |
| `models/best2.pt` | 否 | YOLO 源权重与 PyTorch 备用权重（单类 `target`，供 `build-trt` 与 `--backend pytorch` 使用） |
| `models/ppocr/PP-OCRv6_det_medium.pth` | 否 | OCR 文本检测源权重与 PyTorch 备用权重 |
| `models/ppocr/PP-OCRv6_rec_medium.pth` | 否 | OCR 文本识别源权重与 PyTorch 备用权重 |
| `models/trt/*.engine` 与 `*.engine.manifest.json` | 否 | 默认 TensorRT FP16 离线引擎及伴随清单（由 `build-trt --target all` 在本机离线生成） |
| `models/ppocr/PP-OCRv6_{det,rec}_{small,tiny}.pth` | 否 | 备选尺度（`OcrEngineConfig` 可切换） |
| `models/ppocr/ch_ptocr_mobile_v2.0_cls_mobile.pth` | 否 | 方向分类 TORCH 版（须保持 RapidOCR 的 `ptocr` 拼写，不可改名） |
| `models/ppocr/ppocrv6_dict.txt` | **是** | 识别字符集字典（固定识别字符集） |
| `models/ppocr/ppocrv6_tiny_dict.txt` | **是** | tiny 模型字典 |

取权重：`python -m airdrop.run fetch-models`（**只复制、不联网**；源路径是文件内常量，可由 `--source-dir` 覆盖）。
> Cls 权重命名与方向诊断说明见 [docs/perception_ocr.md](perception_ocr.md)。

---

## 2. 数据流与模块依赖

### 2.1 端到端流水线（实飞与回放共用）

```
 ┌──────────────┐        ┌──────────────┐
 │ SIYI 相机     │  RTSP  │ HM30 地面端   │  透明桥接 192.168.144.0/24
 │ 192.168.144.25│──────▶│ (以太网桥)    │
 └──────────────┘        └──────┬───────┘
                                │ rtsp://192.168.144.25:8554/main.264
                    ┌───────────▼─────────────────────────────┐
                    │ airdrop.video.source.Hm30VideoSource     │  1 个采集线程 + PyAV 子进程
                    │  · add_sink(逐帧，一帧不落)  · read()/latest()(允许丢帧)
                    └───────────┬─────────────────────────────┘
                                │ VideoFrame(index, image, timestamp, lag)
                    ┌───────────▼─────────────────────────────┐
                    │ airdrop.video.align.FrameTelemetryAligner│  拍摄时刻 = timestamp − lag
                    │  查 broker 历史（interpolate/nearest）    │
                    └───────────┬─────────────────────────────┘
                                │ AlignedSample(frame, snapshot, timestamp, lag, mode)
                    ┌───────────▼─────────────────────────────┐
                    │ airdrop.video.buffer.AlignmentBuffer     │  BGR 热区 + TS 历史区
                    │  AlignmentWriter 是标准 sink 接法         │  写者 1、读者 N（各自游标）
                    └───┬───────────────────────┬─────────────┘
      wait_new(逐帧)    │                       │ wait_new(逐帧)
        ┌───────────────▼──────────┐   ┌────────▼──────────────────────────┐
        │ perception.PerceptionWorker│  │ record.FlightRecorder              │
        │  YOLO 全帧检测             │  │  video/*.ts + frames_index.jsonl│
        │  ocr: 裁剪→去重→OCR 进程池 │  │  telemetry.jsonl（10Hz 节流）        │
        │  cls12: 类别直出编号       │  │  events.jsonl / drops.jsonl / flight.log│
        └───────────────┬───────────┘   └────────────────────────────────────┘
                        │ Detection(frame_index, capture_timestamp, pixel, code, telemetry)
        ┌───────────────▼───────────┐
        │ mission.TargetTracker      │  georef.pixel_to_ned（拍摄时刻遥测）
        │  + 边长互校（默认关）       │  + 去畸变只做一次（按 Detection.extra 判断）
        └───────────────┬───────────┘
                        │ TargetPoint(north_m, east_m, capture_timestamp, code, confidence)
        ┌───────────────▼───────────┐
        │ targeting.analyze          │  DBSCAN 聚类 → 类内编号众数 → 跨类 median/max 选唯一
        └───────────────┬───────────┘
                        │ TargetingResult(selected, clusters, noise, rejected)
        ┌───────────────▼───────────────────────────────────────────────┐
        │ mission.MissionRunner（INIT→PREFLIGHT→WAIT_AIRBORNE→RECON→…→DONE）│
        │  · mission.planner: 侦查航线 / 飞掠 [entry,exit] + 降落航线合并上传 │
        │  · telemetry.controller.DroneController: 上传/启动/hold/rtl/投放   │
        │  · ballistics.ReleaseJudge: 沿向过零且横向合格优先；过零后近靶或距离兜底 │
        │  · on_drop → record.DropWriter: drops.jsonl（投放瞬间状态）        │
        └───────────────────────────────────────────────────────────────┘
                        │ （事后）
        ┌───────────────▼───────────┐
        │ 实测落点 impacts.jsonl     │ → ballistics.fit.fit_ballistics → ballistics_fit.json
        └───────────────────────────┘
```

关键点：**从 `AlignmentBuffer` 往右的所有环节，实飞与离线回放走的是同一条代码路径**——
回放时 `ReplayVideoSource` 顶替 `Hm30VideoSource`、`TelemetryPacer` 把录下来的遥测按
**原始时间戳**逐步灌进 broker（见 §3.3），于是对齐、解算、聚类、判据**一行都不用改**
（`airdrop.record.replay` 的模块 docstring 把这条设计意图写在最前面）。

正式在线与 runtime 回放共用原始帧缓存配置和模型预热函数。回放严格恢复
`config_snapshot.json`，再应用显式命令行覆盖；只接受具备统一尺寸的 TS 帧索引。
回放不接飞控或上传任务，离线通过不代表完整飞行验收。缓存、推理改动需同时验证在线和回放。

### 2.2 模块依赖关系

| 模块 | 依赖谁 | 被谁依赖 |
| --- | --- | --- |
| `airdrop.config` | `airdrop.video.source`（仅取 `VideoConfig` 与 HM30 默认地址）、`airdrop.perception`/`airdrop.georef`（惰性导入，避免导入环） | 几乎所有模块 |
| `airdrop.telemetry.models` | 无（纯 dataclass + `time`/`uuid`） | telemetry / video / perception / record / mission |
| `airdrop.telemetry.broker` | `models` | video.align / record（recorder + replay）/ runtime / tests |
| `airdrop.telemetry.mavsdk_thread` | `models`、`broker`、`_operations`、`_mission_sync`、`_sdk_logging`、`mavsdk`（4.3.0+ 原生 C 绑定） | runtime；`controller` 通过它下发指令 |
| `airdrop.telemetry.controller` | `models`、`mavsdk_thread`（经 `submit`）、`mavsdk` 的 `mission_raw`/`gripper`/`action` | `mission.runner`（按 `MissionController` 协议） |
| `airdrop.video.source` | `VideoConfig`（本模块定义）、PyAV 子进程 | `record.replay`（同接口）、runtime |
| `airdrop.video.align` | `broker`、`VideoFrame`、`AlignConfig` 语义 | `video.buffer.AlignmentWriter`、`record.replay` |
| `airdrop.video.buffer` | `align.AlignedSample`、cv2/numpy | `perception.pipeline`、`record.recorder` |
| `airdrop.record.recorder` | `broker`、`buffer`、`ballistics.drops.DropRecord` | runtime（`on_event`/`on_drop`/`detections`） |
| `airdrop.record.replay` | `broker`、`buffer`（可选）、`video.source` 的接口形状 | 离线回放入口、tests.test_replay |
| `airdrop.perception.detector` | ultralytics（**惰性导入**）、`georef` 相机矩阵（可选去畸变） | `perception.pipeline` |
| `airdrop.perception.cropproc` | rapidocr（惰性）、cv2 | `perception.pipeline`（OCR 进程内调用） |
| `airdrop.perception.ocr_worker` | `multiprocessing`、`cropproc` | `perception.pipeline`（`OcrWorkerPool`） |
| `airdrop.perception.pipeline` | `buffer`、`detector`、`ocr_worker` | `mission.targets.PerceptionTargetSource` |
| `airdrop.georef.camera` | numpy、cv2（去畸变）、标定 JSON | `georef.project`、`mission.targets`、runtime |
| `airdrop.georef.project` | `camera`、numpy | `mission.targets`、`georef.__init__` |
| `airdrop.georef.geo` | pyproj（模块级建 transformer） | `mission.planner`、`ballistics.drops`、runtime |
| `airdrop.targeting.cluster` | scikit-learn（DBSCAN） | `mission.targets`、runtime |
| `airdrop.ballistics.model` | numpy 无关（纯 math）、`config.BallisticsConfig` | `ballistics.release`、`ballistics.drops`、`ballistics.fit` |
| `airdrop.ballistics.release` | `model`、`config.DropConfig`、`telemetry.models` | `mission.runner`（按 `ReleaseJudgeLike` 协议） |
| `airdrop.ballistics.drops` | `config`、`georef`（原点换算/姿态）、`model` | `ballistics.fit`、`record.recorder`、`mission.runner` |
| `airdrop.ballistics.fit` | scipy（`least_squares`）、`drops`、`model` | `tools.fit_ballistics` |
| `airdrop.mission.states` | `config`?（否，纯标准库） | `mission.runner` |
| `airdrop.mission.items` | 无（纯标准库；**不导入 telemetry**，避免成环） | `mission.planner`、`mission.plan_file`、`telemetry.controller`（仅类型标注 + 惰性导入 `command_name`）、`airdrop/__init__` |
| `airdrop.mission.plan_file` | `mission.items`（纯 JSON，不碰 MAVSDK/网络） | `mission.planner`、`tests/test_plan.py` |
| `airdrop.mission.planner` | `config`、`georef.geo`、`mission.items`、`mission.plan_file` | `mission.runner` |
| `airdrop.mission.targets` | `perception`（协议）、`georef`、`targeting` | `mission.runner`、runtime |
| `airdrop.mission.runner` | `states`、`planner`、`broker`、`controller` 协议、`judge` 协议 | runtime、`tools`（无） |

依赖方向是**单向**的：`config → telemetry/video/georef/targeting/ballistics → perception/record → mission → runtime/tools`。
三个刻意的"反向"依赖都用**惰性导入**绕开：`config.PerceptionConfig.ocr_engine_config` /
`to_pipeline_config` 在函数内部导入 perception；`config.CameraConfig.load_model` 在函数内导入 georef；
`telemetry.controller` 只在**类型标注**下导入 `mission.items.MissionItem`，运行时在 `_verify_upload`
函数体内才导入 `command_name`（否则 `telemetry ↔ mission` 会成环）。
原因写在 `airdrop/config.py:153`、`:165`、`:198` 与 `airdrop/telemetry/controller.py` 的模块 docstring。

### 2.3 并发模型（谁拥有哪些线程/进程）

| 组件 | 形态 | 谁创建 | 生命周期 |
| --- | --- | --- | --- |
| `MavsdkThread` | **2 个后台线程 + 进程内 C++ 回调线程**：`mavsdk-cmd`（串行执行阻塞控制与查询）与 `mavsdk-supervisor`（建连、重连与周期刷新原点）；遥测通过 MAVSDK 4.x 原生 C 绑定在进程内回调直写 `TelemetryBroker`（不拉起外部服务进程，不占用固定本地控制端口）；会话内按需起 `mission-sync` 只读同步线程 | 调用方 `MavsdkThread.from_config(...)` + `.start()` / `.connect()` | `.stop()` 按序退订 C++ 句柄、停 `MissionSync`、排空在途调用并调用 `mavsdk.destroy()` 确定性释放连接与端口（§7 第 1 条） |
| `Hm30VideoSource` | **1 个采集线程 + 1 个 PyAV 子进程** | `Hm30VideoSource(config)` 构造时起线程，`.start()` 起流 | `.stop()` 杀子进程并 join 线程 |
| `AlignmentBuffer` | 无自己的线程：写者是采集线程（经 `AlignmentWriter`），读者是各自线程/主线程 | 调用方 | 随进程 |
| `PerceptionWorker` | **1 个工作线程 + N 个 OCR 进程**（`ocr_workers`，默认 2） | `.start()` | `.stop()` 停线程并收进程池 |
| `FlightRecorder` | **2 个写盘线程**（`recorder-frames`、`recorder-telemetry`，daemon） | `.start(broker=…, buffer=…)` | `.stop()` join + 关文件 |
| `ReplayVideoSource` | **1 个回放线程**（`replay-video`） | `.start()` | `.stop()` |
| `MissionRunner` | **不自己起线程**：`run()` 是普通循环，`update()` 可单拍驱动 | 调用方 | 调用方决定 |
| `DroneController` | 无线程：所有指令经共享 `OperationGate` 串行投递至 `MavsdkThread.submit`（`mavsdk-cmd` 线程）执行 | 调用方 | 随进程 |

边界与约定：

* **跨线程只传不可变值或拷贝**：`TelemetrySnapshot` 是 dataclass、字段全标量，broker 里
  publish/get 都做浅拷贝；`BufferedFrame.image` 是拷贝出来的 ndarray（§7 第 9 条）。
* **跨进程边界隔离**：PyAV 视频采集运行在独立子进程，经有界共享帧槽向主进程交付图像；OCR 进程池通过磁盘 `ocr_spool/` 与有界文件引用/结果队列通信，避免重型识别与采集解码阻塞主循环。
* **配置不可变**：`config` 为冻结 dataclass，构造后不可变；避免跨线程共享可变业务状态。
* **主帧路径非阻塞**：OCR 在独立进程池执行，事件/检测写盘与视频采集线程相互隔离。

---

## 3. 模块逐个说明

每节给出：职责与关键类型 → **调用方法（签名）** → **最小可运行示例**（离线、不碰硬件；
其中五个装配示例在 `tests/test_handbook.py` 维护，手写用例不自动提取本节原文）→ 注入点/协议 →
失败语义 → 易错点与指针。

### 3.1 `airdrop.telemetry` —— 遥测与控制

**职责**：把 MAVSDK 原生回调的各条遥测流合并成"一份最新飞机状态"，并把任务级动作（上传任务、启动、
hold、rtl、投放、查原点）包成同步方法。关键类型：`airdrop.telemetry.models.TelemetrySnapshot`、
`airdrop.telemetry.broker.TelemetryBroker`、`airdrop.telemetry.mavsdk_thread.MavsdkThread`、
`airdrop.telemetry.controller.DroneController`。

#### 3.1.1 `TelemetryBroker`（线程安全的进程内代理）

```python
TelemetryBroker(history_maxlen: int = 1200, history_interval: float = 0.1)
```

| 方法 | 说明 |
| --- | --- |
| `get_snapshot` | 最新快照的**副本**（可安全修改） |
| `get_snapshot_at(timestamp, mode='interpolate')` | 按时间查历史：`interpolate` 范围内线性内插 / 范围外外推（四元数 SLERP 后经 `quaternion_to_euler_deg` 同步派生欧拉角），`nearest` 取最近；`mode` 只接受 `SUPPORTED_QUERY_MODES` 里的值（`timesync_*` 等离散/诊断字段不参与线性插值） |
| `history_span` | 历史覆盖的 `(最早, 最新)`；空历史返回 None |
| `wait_history_until(timestamp, timeout=None)` | 阻塞直到历史覆盖到该时刻（对齐器用它等遥测追上） |
| `wait_next_snapshot(timeout=None, predicate=None)` | 阻塞等到满足 `predicate` 的下一条快照 |
| `subscribe(callback)` / `unsubscribe(callback)` | 新快照推送（回调在**发布线程**里调用，必须快） |
| `update_local_position_velocity(position_ned, velocity_ned)`、`update_attitude_quaternion(quaternion)`、`update_timesync_status(status)` 等 `update_*` | 送入一条 MAVSDK 风格的更新，返回合并后的快照（`update_attitude_quaternion` 校验并归一化四元数后同步派生 `roll_deg`/`pitch_deg`/`yaw_deg`，无效四元数记限频告警并丢弃，不污染历史） |
| `publish(snapshot)` | 直接发布一条**完整快照**（保留它自己的 `timestamp`、不节流）——回放用它 |
| `reset` | 清空快照与历史（重连前调用） |

**最小示例**：

```python
import time
from types import SimpleNamespace
from airdrop import TelemetryBroker

broker = TelemetryBroker(history_maxlen=1200, history_interval=0.0)
position = SimpleNamespace(north_m=100.0, east_m=200.0, down_m=-50.0)
velocity = SimpleNamespace(north_m_s=15.0, east_m_s=0.0, down_m_s=0.0)
snapshot = broker.update_local_position_velocity(position, velocity)

print(snapshot.north_m, snapshot.east_m, snapshot.vx_m_s)  # 100.0 200.0 15.0
print(broker.get_snapshot_at(snapshot.timestamp, mode="nearest").north_m)  # 100.0
```

**失败语义**：不抛错。历史为空 → `history_span()` 返回 None、`get_snapshot_at` 返回 None、
`wait_*` 返回 False/None。**没有数据就是 None，不编一个默认值**。

**易错点**：`history_interval` 是**入库节流**（默认 0.1s ≈ 10Hz），历史最多 `history_maxlen`
条（默认 1200 条 ≈ 2 分钟）；最新快照与订阅推送不受节流影响。查询用
`bisect(key=operator.attrgetter("timestamp"))` 直接探测 deque（§7 第 2 条）。

#### 3.1.2 `MavsdkThread`（MAVSDK 原生连接与工作线程）

```python
MavsdkThread.from_config(config, *, broker=None, on_event=None, thread_name="mavsdk-thread")
MavsdkThread(broker=None, system_address="udpin://0.0.0.0:14540", *,
             forward_addresses=(), enable_timesync=True,
             connect_timeout=30.0, wait_for_health=False, health_timeout=30.0,
             require_health_for_actions=False, origin_refresh_interval=5.0,
             reconnect=True, reconnect_delay=5.0,
             position_rate_hz=None, position_velocity_ned_rate_hz=None,
             quaternion_rate_hz=None,
             source_time_alignment=None, on_event=None,
             thread_name="mavsdk-thread")
```

| 方法 / 属性 | 说明 |
| --- | --- |
| `start(timeout=5.0)` / `stop(timeout=5.0)` | 起/停 `mavsdk-cmd` 命令线程与 `mavsdk-supervisor` 监督线程（幂等）；`stop()` 按序退订 C++ 句柄、停 `MissionSync`、排空在途调用并销毁原生会话 |
| `connect(system_address=None, timeout=None)` | 启动 `mavsdk-supervisor` 连接飞控并等待就绪（同步方法，任意线程可调），返回当前连接会话对象 |
| `get_snapshot` / `get_snapshot_at(timestamp, mode='interpolate')` | 线程安全的快捷查询 |
| `get_gps_global_origin(timeout=10.0)` | 实时查询 NED 原点并写入快照 |
| `send_command(command, timeout=30.0)` | 经共享 `OperationGate` 串行发一条 `Command` 并等 `CommandResult` |
| `submit(fn)` | 将纯同步可调用对象 `fn: Callable[[], T]` 投递到 `mavsdk-cmd` 线程串行执行，返回 `concurrent.futures.Future` |
| `require_drone()` | 返回当前已连接的会话对象（持有 `mavsdk`、`system` 及 `telemetry`/`action`/`mission_raw`/`gripper`/`param`/`mavlink_direct` 插件）；未连接时**抛出** |
| `callback_overflow_count`（只读属性） | 经 `mavsdk.log_subscribe` 监测到的 C++ 回调队列溢出累计次数 |

**原生同步/回调架构与核心流**：基于 MAVSDK 4.3.0+ 进程内原生 C 绑定运行（不拉起外部服务进程，
不占用固定本地控制端口）。`mavsdk-supervisor` 线程负责创建 `Mavsdk` 实例、
调用 `first_autopilot_async` 等待发现飞控（停止时立即取消）、可选等待健康检查、下发 3 条遥测速率
（`position`、`position_velocity_ned`、`attitude_quaternion`）、
注册 C++ 订阅回调并周期调用 `get_gps_global_origin_async()` 非阻塞刷新 NED 原点（带在途防重叠守卫，
避免无原点响应时阻塞建连与退出；主动调用 `MavsdkThread.get_gps_global_origin()` 仍为同步阻塞查询）；连接状态由
`system.subscribe_is_connected` 监测（注册后立即复查 `system.is_connected()` 消除瞬断竞态），
断连后按配置自动重连。当 `forward_addresses` 非空时，主连接地址与全部转发地址均启用
`ForwardingOption.ON`，预留与 QGC 共享底层串口或 UDP 链路的能力。

核心遥测回调（`position`、`home`、`LOCAL_POSITION_NED` 或 `position_velocity_ned`、
`attitude_quaternion`）直接运行在 MAVSDK C++ 回调线程上，微秒级写入 `TelemetryBroker` 与记录器内存
有界队列，不执行磁盘 I/O，消除排队抖动。姿态流已收敛为单四元数订阅，以 `quaternion_timestamp_us`
作为唯一姿态源时标；实时快照、历史 SLERP 插值与源时标对齐三处统一经 `quaternion_to_euler_deg`
从归一化四元数派生 `roll_deg`/`pitch_deg`/`yaw_deg`。可选流包括 `wind`、`flight_mode`（兼容 4.x
`FlightMode(IntEnum)`，统一解析枚举名供状态机确认进入 `MISSION`）、`in_air` 与 `timesync_status`；
可选流不可用只记日志，不中断会话（无风估计时投放判据按零风降级并记一次日志）。

**`TIMESYNC` 链路诊断与 SDK 日志桥接**：当 `enable_timesync=True` 时，建连后调用
`system.enable_timesync()` 并订阅 `timesync_status`，将 `timesync_synced`、`timesync_offset_ns`、
`timesync_rtt_ns` 与 `timesync_received_at` 写入 `TelemetrySnapshot`（供 `telemetry.jsonl` 记录，
不参与线性插值），并在同步状态变化或周期节流时经 `on_event("timesync", ...)` 写入 `events.jsonl`。
会话期间通过线程安全、引用计数的 `mavsdk.log_subscribe` 桥接器（惰性加载，不影响轻量入口）将
MAVSDK C++ 日志转发至 `logging.getLogger("airdrop.telemetry.mavsdk")` 并抑制默认 stdout 输出；
检测到 `"callback queue overflow"` 告警时自动递增 `callback_overflow_count`、输出告警日志并限频
经 `on_event("mavsdk_callback_overflow", ...)` 落盘。会话退出时严格按序在锁外退订全部 C++ 句柄、
停止 `MissionSync`、等待 `OperationGate` 排空在途调用、调用 `mavsdk.destroy()` 同步释放底层连接与端口，
随后调用 `broker.reset()` 作废旧历史（避免在途异步回调在销毁前写回旧数据），最后释放日志桥接。

`mission_raw` 的任务进度和变化通知由独立同步器 `MissionSync`（后台 `mission-sync` 线程）管理：
在每条连接会话启动时只读下载一次任务；收到 `subscribe_mission_changed` 的 `True` 通知后递增代数、
清空快照中的任务进度并在锁外退订旧进度句柄后合并触发后续下载。下载成功后，`mission_total` 表示回读
确认的任务项数，`mission_current` 保持未知，直到本次回读之后建立的进度订阅先观察到非终态进度，才接受
完成状态。任务项为空或 SDK 明确返回 `NO_MISSION_AVAILABLE` 时计数为 0；BUSY、TIMEOUT 和其它传输
错误保持未知并退避重试，不会折算为空。后台下载与控制器上传及上传后回读共用连接内 `threading.Lock`
传输锁，超时或停止时在锁内调用 `cancel_mission_download()` 并等待下载收尾后才释放锁。该路径只读，
不调用 `upload_mission()` 或清空飞控任务；`recon_upload="operator"` 时由操作手在 QGC 上传的任务仍由
操作手管理。

MAVSDK 提供的变化通知与进度没有任务 ID，因此程序无法证明订阅重建后收到的 SDK 缓存进度属于
哪一条任务。新回读后的首条完成进度会保守保持未知，直到观察到非终态进度；这能挡住常见的旧
完成状态残留，但不能识别所有同长度任务切换后的缓存序列。

**验证边界**：只读任务同步需要覆盖初次下载、不同项数及同项数替换、断连重建与任务进度。离线
`raw://` 回归与历史仿真结果不代替当前版本现场通信和真实任务验收。

#### 3.1.3 `DroneController`（任务级控制）

```python
DroneController.from_config(config, thread, *, on_event=None, timeout=30.0, sleep=time.sleep)
DroneController(thread, *, gripper_instance=0, gripper_enabled=True,
                release_settle_s=0.5, timeout=30.0, on_event=None, sleep=time.sleep)
```

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `upload_mission(items, /)` | `int` | 上传任务（覆盖飞控上的旧任务），返回任务项数；**走 `mission_raw`** 并**回读校验**（数量、命令、坐标系、位置、继续标志及参数逐项比对，浮点量化容差与 NaN 对等处理；位置帧仅接受同高度基准的 INT 帧等价，`NAV_LAND` 未指定 param1–3 按 PX4 存储值 0 校验；不一致抛错） |
| `start_mission()` | None | 启动任务：**先 `mission_raw.set_current_mission_item(0)` 复位，再调用 `mission_raw.start_mission()` 启动**（移除冗余 `Mission` 插件依赖；先复位防止同 CRC 的旧任务停在 `HOLD`） |
| `in_mission_mode()` | `bool` | 飞控**是否真的**在任务模式（读快照 `flight_mode`）；流未就绪 → 抛 `ControllerError` |
| `mission_finished()` | `bool` | 是否飞完（读 `MissionSync` 维护的快照 `mission_current >= mission_total`）；进度流未就绪 → 抛 `ControllerError` |
| `hold()` / `rtl()` | None | 盘旋 / 返航 |
| `gripper_release()` | `bool` | 是否**真的发出了**投放指令（`GripperConfig.enabled=False` 时返回 False） |
| `request_origin()` | `NedOrigin \| None` | 实时查 NED 原点；未就绪返回 None |

**注入点/协议**：`airdrop.telemetry.controller.MissionController` 是 `Protocol`——状态机只依赖
它的八个方法，离线测试用假控制器（`tests/test_mission.py` 的 `FakeController`）。
`to_raw_item(item, index)` 是纯函数（`MissionItem` → MAVSDK `mission_raw.MissionItem`），可离线断言；它给第 0 项置
`current=1`（全 0 会被 MAVSDK 判 `CURRENT_INVALID`），`autocontinue` 传 **int**（`0`/`1`）。

**任务启动切换与完成判据边界**：`MissionRaw.start_mission()` 发送的 MAVLink 模式切换指令与原 `Mission.start_mission()` 一致，控制器直接切换至 `mission_raw.start_mission()` 并移除冗余 `Mission` 插件依赖。任务完成判据则**不改用** `MissionRaw.is_mission_finished()`：该接口仅在本客户端自行上传或已下载任务时能识别末项到达；当 `recon_upload="operator"`（操作手经 QGC 上传航线）时，客户端在下载任务前恒报 `total=0` / `False`，且无法区分上一条任务的陈旧终态（`current == total`）与本条任务的真实完成。因此 `mission_finished()` 继续沿用 `MissionSync` 的代数隔离与非终态先见门控，读取快照 `mission_current >= mission_total`。

**失败语义（贯穿全项目的约定）**：

* **命令**（上传/启动/hold/rtl/投放）失败 → 抛 `airdrop.telemetry.controller.ControllerError`；
* **查询**（`mission_finished` / `request_origin`）没有结果 → 返回 `False` / `None`，
  **不抛错**（"读到了、但确实还没有"）；而"快照里根本没有这个字段"（进度/模式流未就绪）算**查询失败**，
  抛 `ControllerError`，由 `MissionRunner._query` 记一次日志并按默认值继续；
* `MissionItem` 的"没用到"参数填 `float('nan')`（`UNSET`），**0 是有意义的值**（接受半径 0 = 用飞控默认、
  盘旋 0 秒）；位置是否合法只对 `is_positional` 的命令校验（`DO_LAND_START` 这类指令项不带坐标）。

**命令超时与取消**：等待超时不代表飞控未执行。程序对在途操作置位取消标记，对支持传输中止的操作
（如 `mission_raw` 上传与下载）触发一次性 `on_cancel` 钩子（`cancel_mission_upload` /
`cancel_mission_download`），并保留在途操作直到 `mavsdk-cmd` 线程中的底层 C++ 调用真正返回；
取消请求或 `Future` 的状态都不作为收尾完成的证据。同一 `MavsdkThread` 上的控制器与
`send_command` 共用 `OperationGate` 串行门控，避免绕过在途操作。排队、等待旧操作收尾及成组调用
（上传/回读、复位/启动）共用等待预算；成功投放后的 `release_settle_s` 机械等待另行计算。

- 改变状态的命令超时后锁存“结果未知”，不自动重试，也不继续普通状态修改命令。
- `hold` / `rtl` 可作为明确的恢复动作，只读查询也可继续；它们必须先等旧操作在 `mavsdk-cmd` 线程本地收尾，
  等待收尾与执行新操作共用该操作的等待预算，超时明确失败。本地遥测快照读取不受此限制。
- 恢复动作返回成功不会清除旧命令的未知结果，也不证明旧命令在飞控端已撤销。
  应先核对飞控状态，再重建 `MavsdkThread` 与控制器；仅重建同一线程上的控制器不会解除锁存。
- 通用 `submit(fn)` 是底层同步调用投递接口，不承担命令门控；业务命令应经控制器或 `send_command` 调用。

离线回归见 `tests/test_command_timeouts.py`，使用纯同步 `OperationGate` 与假插件验证取消钩子及收尾顺序，
不把这类测试当作真实飞控执行或撤销的证明。

#### 3.1.4 `DryRunController`（演练包装器）

```python
DryRunController(inner: MissionController, *, on_event=None)
```

**只拦投放**：`gripper_release()` 记事件 `drop_dry_run`、返回 True；航线/hold/rtl/查询全部
委托给 `inner`。用途：SITL 与"不装弹"演练能走完整状态机（SITL 里没有 gripper 硬件，
投放被拒会让状态机按失败进 ABORT）。**真机装弹时绝不能使用。**

> 遥测会话与释放实现见 `airdrop/telemetry/mavsdk_thread.py`；任务项上传与查询实现见
> `airdrop/telemetry/controller.py`。

### 3.2 `airdrop.video` —— 图传接收、对齐与缓冲

#### 3.2.1 `Hm30VideoSource`（PyAV 采集子进程）

```python
Hm30VideoSource(config: VideoConfig | None = None)
open_hm30_video(config=None, *, autostart=True) -> Hm30VideoSource
```

| 方法 | 说明 |
| --- | --- |
| `add_sink(sink)` / `remove_sink(sink)` | 注册**每帧**回调（在采集线程里调用，**一帧不落**） |
| `start()` / `stop(timeout=5.0)` | 启动/停止拉流（幂等；超时会强制回收采集子进程） |
| `wait_ready(timeout=10.0)` | 等到第一帧；超时 False |
| `read(timeout=None)` | 阻塞等**下一帧新画面**（实时路径，允许跳帧，跳帧计入 `stats.dropped`） |
| `latest()` | 立刻返回最新一帧（不等待） |
| `iter_frames(timeout=1.0)` | 迭代新帧，连续超时即结束 |
| `stats` | `airdrop.video.source.VideoStats`：`state` / `frames` / `dropped` / `reconnects` / `fps` / `last_error` |

**两条路别混用**：推理与写入磁盘要接 `add_sink`（经 `AlignmentWriter` 进缓冲）；`read()`/`latest()`
只保证"当前这一帧"，慢消费者会丢中间帧。

#### 3.2.2 `FrameTelemetryAligner`（按拍摄时刻取遥测）

```python
FrameTelemetryAligner(broker, lag=None, mode="interpolate",
                      max_extrapolation=None, max_wait=0.0, on_timeout="drop")
align(frame: VideoFrame | None) -> AlignedSample | None
```

`拍摄时刻 = frame.timestamp − lag`（`lag` 为 None 时采用帧自带的 `frame.lag`）。
返回 None 的四种情况：帧为 None；历史为空；查询时刻比历史新且等满 `max_wait` 仍未追上
（`on_timeout="drop"`）；超出 `max_extrapolation` 的硬保护。
`AlignedSample` 带 `extrapolated` / `offset`，如实标记这次查询是不是外推。

**最小示例**（注意帧的“收到时间”须比遥测晚 `lag` 秒，否则历史未覆盖拍摄时刻，
对齐器将等待 `max_wait` 后丢帧并记录警告日志）：

```python
import time
import numpy as np
from types import SimpleNamespace
from airdrop import (
    AlignmentBuffer,
    AlignmentWriter,
    FrameTelemetryAligner,
    TelemetryBroker,
    VideoFrame,
)

broker = TelemetryBroker()
broker.update_local_position_velocity(
    SimpleNamespace(north_m=100.0, east_m=200.0, down_m=-50.0),
    SimpleNamespace(north_m_s=15.0, east_m_s=0.0, down_m_s=0.0),
)
aligner = FrameTelemetryAligner(broker, max_wait=0.5)
buffer = AlignmentBuffer(capacity=8, storage="jpeg")
writer = AlignmentWriter(buffer, aligner)  # 标准 sink 接法

frame = VideoFrame(
    index=1,
    image=np.zeros((180, 320, 3), dtype=np.uint8),
    timestamp=broker.get_snapshot().timestamp + 0.15,
    lag=0.15,
)
writer(frame)  # 逐帧回调里被调用
record = buffer.latest()
print(record.index, record.snapshot.north_m, writer.stats())  # 1 100.0 (1, 0)
```

#### 3.2.3 `AlignmentBuffer` / `AlignmentWriter`（环形缓冲）

```python
AlignmentBuffer(capacity=5400, *, storage="jpeg", jpeg_quality=80, max_bytes=None)
AlignmentWriter(buffer, aligner, *, defer_until_airborne=False)  # 可调用对象：__call__(frame)
```

| 方法 | 说明 |
| --- | --- |
| `put(sample)` | 存入一条对齐结果（内部会拷贝图像），返回 `BufferedFrame` |
| `latest()` / `at(index)` / `latest_index()` / `indices()` | 取最新 / 按序号取 / 序号范围 |
| `iter_between(start=None, end=None, *, batch=16)` | 按时间区间分批迭代历史帧 |
| `wait_new(after_index=0, timeout=None, *, cancel_event=None)` | 等一条更新记录，返回**最早**满足条件的那条（读者各自持游标）；取消事件已置位时返回 `None` |
| `wake_waiters()` | 仅唤醒等待线程，让它们检查各自的取消事件；不改缓存或读者游标 |
| `read_jpeg_bytes(index)` | JPEG 缓冲模式的内部读取接口 |
| `clear()` | 清空（不影响已发出的记录对象） |
| `AlignmentWriter.stats()` | `(written, skipped)`：`skipped` 只因"该时刻取不到遥测"增加 |
| `AlignmentWriter.begin_after(source_index)` | 开启延迟写入，只接收源帧序号大于 cutoff 的帧；可传回调在 writer 锁内读取 cutoff，首次调用后幂等 |
| `AlignmentWriter.seal()` | 停止接纳新帧；已接纳在途帧仍完成对齐与入缓冲，且 writer 不可再次开启 |
| `BufferStats` | `storage` / `capacity` / `max_bytes` / `frames` / `put` / `evicted` / `bytes` / `last_index` / `hot_bytes` / `cold_frames` / `cold_committed` / `cold_reads` |

独立构造 `AlignmentBuffer` 的默认存储仍为 `jpeg`；正式采集任务显式采用 raw 热区和 TS 冷区。热区按消费者消费进度与约 1 秒窗口保留 BGR，硬上限 128 MiB；历史图像共享 64 MiB LRU，两者额度独立。热帧是否允许释放由写端 TS 刷盘提交水位与分段生命周期决定，正常实时追帧直接命中热区而无需后台反复冷读；未提交的热帧不会释放，积压超过上限时明确报错。`freeze` 固定截止帧、共享缓存和存储租约，并使用独立解码游标；需要主动核验冷读逐像素一致性时可显式调用 `verify_cold_read()` 或开启 `PreflightConfig.verify_cold_read`。缓存额度不包括返回图像、当前解码帧及编解码器工作集。`capacity_for(fps=30.0, seconds=180.0)` 和 `raw_frame_bytes(width, height, channels=3)` 分别计算帧数与原始帧字节数。

正式任务装配可延迟接收至起飞判定后；延迟期间视频源的 `latest()` 与统计仍可用于预览和预检，但帧不对齐、不入缓冲，也不会被感知或记录器消费。被动采集与回放默认立即接收。

**易错点**：跨帧持有 `VideoFrame.image` 应先 `.copy()`；缓冲区负责持有已接纳帧，`raw` 模式读到的 image 是只读视图。采集时间参考已改为 PyAV 解码就绪时刻，切换后须重新标定或实测确认 `telemetry_lag`，此时刻仍不是相机曝光时间。

### 3.3 `airdrop.record` —— 记录与回放

#### 3.3.1 `FlightRecorder`（飞行目录写入磁盘）

```python
FlightRecorder(config: Config, *, base_dir: str | Path | None = None)
start(*, broker: TelemetryBroker, buffer: AlignmentBuffer, ts_video=False) -> FlightRecorder
stop(timeout: float = 5.0) -> None
stats() -> RecorderStats | None
events      -> EventLog          # events.jsonl 写入器（未启动时抛 RuntimeError）
detections  -> DetectionWriter   # detections.jsonl
drops       -> DropWriter        # drops.jsonl
flight_dir  -> Path | None
```

启动行为：在 `record.dir` 下建 `flights/<YYYYMMDD-HHMMSS>/`（重名自动追加 `-1`/`-2`）→
写 `config_snapshot.json` → 打开七个文件 → 给 root logger 挂 `FileHandler`（任何模块的
`logger.info` 都自动进 `flight.log`）→ 起 2 个写盘线程。**幂等**：重复 `start` 直接返回；
`stop` 后再 `start` 会报错（要新建实例）。

启动失败会回滚已打开文件、日志处理器和已启动线程，保留失败目录供排查。
停止时固定尾帧索引，排空截止前的可读帧；应先停止视频生产，再调用 `stop`。
`timeout` 是两条线程共同的等待预算。超时仍保留线程与文件，`is_running` 在后台线程
存活时仍为真，稍后再次 `stop` 完成收尾。`frames_skipped` 包含驱逐、解码缺失、
编码及写盘失败，最终事件也记录该计数。JSONL 编码失败返回 `False`，后续有效记录仍可写入。

正式视频采集任务调用 `start(..., ts_video=True)`，将视频流写入 `video/segment-*.ts`；`frames_index.jsonl` 保存帧序号、分段、PTS、随机访问点、尺寸、时间及对齐遥测。断流重连创建新段。未开启飞行记录时使用临时冷存储，仅在采集结束、消费者排空且全部冻结视图租约释放后清理；清理失败或异常退出时保留并报告。更多使用与异常恢复说明见 [运行说明](runtime.md)。

独立调用记录器且未启用 `ts_video` 时，当前接口仍可能创建 `frames/`；正式视频采集任务使用上述 TS 文件。

#### 3.3.2 `ReplayVideoSource`（与实飞源同接口）

```python
ReplayVideoSource(flight_dir, *, speed=0.0, telemetry=None, buffer=None,
                  repeat=False, strict=None, tail_s=0.0)
```

`speed=0` 全速（批量回归）/ `1.0` 原速。与 `Hm30VideoSource` **同一套公开接口**
（`add_sink`/`read`/`latest`/`stats`/`iter_frames`/`stop`/`wait_ready`），换进去即可。
`sink` 路径一帧不落；`read()` 仍允许跳帧（计入 `stats.dropped`，回放里叫 `skipped` 的是
"素材缺文件/解码失败"）。缺帧恢复由 `strict` 控制；sink 异常始终让回放以
`state="error"` 结束。默认 `strict=None` 在完整航次启用严格模式，异常收尾时告警并保留可验证的数据前缀；`strict=False` 明确允许跳过坏素材。

#### 3.3.3 `load_broker_from_log` / `TelemetryPacer`（原时间轴回填）

```python
load_broker_from_log(flight_dir, *, broker=None, history_maxlen=0, ahead_s=0.5)
    -> tuple[TelemetryBroker, TelemetryPacer]
TelemetryPacer(broker, snapshots, *, ahead_s=0.5, tail_warn_s=5.0)
    · publish_until(timestamp) -> int      # 发布 ≤ timestamp + ahead_s 的快照
    · finish(capture_timestamp) -> int     # 按需把覆盖补到某帧：投递每帧前调用（尾部缺失时延伸）
    · cover_to() -> float                  # 当前已推进到的时间
```

刻意**不一次性灌完**：由回放源在投递每帧之前按帧时刻推进，使该帧拍摄时刻必然落在历史区间内
（内插命中），同时"遥测追不上"这类行为仍然可复现。`history_maxlen=0` 表示不限长，
`history_interval` 固定为 0（回填时间轴不能被采样节流改动）。

#### 3.3.4 `FlightLog` / `FrameRecord`（飞行目录只读视图）

```python
FlightLog.open(flight_dir) -> FlightLog      # 解析 frames_index.jsonl（遥测按需流式读）
FlightLog.time_span() -> tuple[float, float] | None
FlightLog.iter_telemetry() -> Iterator[TelemetrySnapshot]
```

异常：`airdrop.record.replay.FlightLogError`（目录不可用/缺遥测）、
`airdrop.record.replay.FrameIndexError`（`frames_index.jsonl` 损坏：时间戳不递增、字段缺失）。
`iter_telemetry()` 对**坏行只记 warning 跳过**（一段素材不该因最后一行被截断而整份作废）。

### 3.4 `airdrop.perception` —— 检测、裁剪转正与 OCR

| 文件 | 内容 |
| --- | --- |
| `airdrop.perception.models` | `PixelBox`、`Detection`（贯穿全项目的观测载体） |
| `airdrop.perception.detector` | `Detector`（YOLO 双后端封装，默认 `.engine` TensorRT，备用 `.pt` Ultralytics 惰性导入）、`DetectionBatch`、`DetectorConfig` |
| `airdrop.perception.cropproc` | `OpenCvPostProcess`（裁剪图 → 五边形定位 → 转正 → OCR）、`OcrEngine`（默认 TensorRT `.engine`，备用 RapidOCR TORCH `.pth`）、`OcrEngineConfig`、`CropResult`、`OcrText`、`OcrOrientation` |
| `airdrop.perception.number` | `correct_ocr_number`：OCR 原始串 → 00–99 整数（`OCR_CHAR_MAP` 字符映射） |
| `airdrop.perception.ocr_worker` | `OcrWorkerPool`（OCR 独立进程池）、`OcrRequest`、`OcrResult`、`ocr_worker_main` |
| `airdrop.perception.pipeline` | `PerceptionWorker`（逐帧主循环）、`PerceptionStats`、`PerceptionConfigLike` |

#### 3.4.1 两个数据模型

`PixelBox` 是像素矩形，字段 `x1`、`y1`、`x2`、`y2`（浮点，允许越界），另有属性 `width`、`height`、`area`、`center` 与方法 `clipped(width, height)`、`expanded(ratio, width, height)`、`as_dict()`。

`Detection` 是一次检测的完整记录（字段与默认值）：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `frame_index` | 必填 | 帧号（来自缓冲，全局递增） |
| `capture_timestamp` | 必填 | **拍摄时刻**（不是收到时刻） |
| `pixel` | 必填 | 目标中心像素 `(x, y)` |
| `box` | 必填 | `PixelBox` |
| `confidence` | 必填 | 检测置信度 |
| `telemetry` | 必填 | 该拍摄时刻的 `TelemetrySnapshot` |
| `code` | `None` | 目标编号（`cls12` 来自 YOLO 类别，`ocr` 来自 OCR） |
| `side_px` | `0.0` | 目标边长像素（`ocr` 模式下由转正结果给出） |
| `raw_text` | `''` | OCR 原始串（纠错前） |
| `ocr_confidence` | `0.0` | OCR 置信度 |
| `mode` | `''` | 产生它的模式（`ocr` / `cls12`） |
| `extra` | 空字典 | 检测器写入 `undistorted`（是否已纠正）和 `image_size`（画面宽、高）。送入 `TargetTracker` 定位时必须提供尺寸，JSON 中为二元素列表。 |

属性 `has_code`（`code is not None`）与 `as_dict()`（键：`frame_index`、`capture_timestamp`、`pixel`、`box`、`confidence`、`code`、`side_px`、`raw_text`、`ocr_confidence`、`mode`、`telemetry`、`extra`；`telemetry` 内嵌 `timestamp`、`latitude_deg`、`longitude_deg`、`absolute_altitude_m`、`north_m`、`east_m`、`down_m`、`roll_deg`、`pitch_deg`、`yaw_deg`，`extra` 为空时不出现）。`detections.jsonl` 与回放素材里写的就是这个字典。

#### 3.4.2 `Detector` —— YOLO 封装

```python
Detector(config: DetectorConfig | None = None)
DetectorConfig(model_path='models/trt/best2_736x1280_fp16.engine', device='0',
               conf_threshold=0.25, iou_threshold=0.45, imgsz=1280,
               max_detections=300, half=True, crop_expand_ratio=0.2,
               camera_matrix=None, dist_coeffs=None, undistort=True,
               calib_size=None)
```

方法：

| 方法 | 说明 |
| --- | --- |
| `load()` | 按后缀分发 `.engine`（TensorRT 离线引擎，核验伴随清单 SHA256 与本机运行环境，不导入 `ultralytics`）或 `.pt`（惰性 `import ultralytics`）；引擎/清单缺失或环境不匹配直接报错并提示运行 `build-trt --target all` 或切换 `--backend pytorch`，不做静默回退；并发调用串行化，返回自身 |
| `warmup(width, height)` | 用一张空图跑一次，避免首帧卡顿；返回是否成功 |
| `prepare_undistort(width, height, *, force=False)` | 预计算 remap 映射表；**映射表锁定在标定分辨率上**，尺寸不符直接返回 `False` 并告警 |
| `undistort(image)` | 返回 `(纠正后图像, 是否真的纠正了)` |
| `detect(image, *, frame_index=0, capture_timestamp=0.0, telemetry=None, mode='', undistort=None)` | 返回 `DetectionBatch(image, detections, undistorted)`；已知尺寸不符时抛 `FrameSizeMismatchError`，提示输入与标定尺寸并终止本次运行，不加载或运行模型 |
| `crop(batch, detection)` | 按 `crop_expand_ratio` 外扩取目标裁剪图（交给后处理） |
| `crop_with_bounds(batch, detection)` | 返回外扩并裁至画面内的图像，以及它在输入图像中的半开范围 `(x1, y1, x2, y2)`。感知工作器用这组坐标记录裁剪位置。 |
| `replace_config(**changes)` | 派生一个新检测器（改 `conf_threshold` 等做 A/B） |

三个必须知道的行为：

- **`device` 显式指定**（默认 `'0'`），确保运行设备由配置决定。
- 权重与类别名称会在加载成功后一起发布；同一 `Detector` 的并发初始化会串行化。已经开始的模型构造无法强制中断。
- **去畸变用预计算 remap**，复用映射表以避免逐帧建表。`detect` 在推理前检查 `calib_size`（缺失时使用已建映射表的尺寸），不匹配就抛异常终止处理；关闭去畸变也不能绕过。感知线程锁存错误，`raise_if_failed()` 交给主线程：回放停止生产并返回 1；完整任务和 SITL 侦查通过 `MissionRunner(health_check=...)` 每拍检查，进入 ABORT 并执行配置的收尾动作。修正标定后重新启动，不逐帧跳过等尺寸恢复。单独调用底层 `undistort` 仍保留返回原图和 `False` 的行为，不代表尺寸已核对通过。
- `detect` 写入 `Detection.extra["undistorted"]` 和 `image_size`，供解算端核对。改变分辨率时，需把显式缩放/重新标定的同一相机模型交给检测器和 `TargetTracker`；`force=True` 仅重建映射表，不负责换算内参。

#### 3.4.3 `OpenCvPostProcess` —— 裁剪图后处理

```python
OpenCvPostProcess(color='blue', ocr_conf_threshold=0.6, *, engine=None,
                  engine_config=None, target_side_px=300.0, max_upscale=10.0)
```

类常量（调门限前先读 [`docs/perception_ocr.md`](perception_ocr.md)）：

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `HOUSE_APEX_ANGLE_DEG` | `60.0` | 五边形顶角期望值（等边三角形内角） |
| `HOUSE_APEX_ANGLE_TOL_DEG` | `15.0` | 顶角容差（实测近侧余量只有 1.4°） |
| `BLUE_S_MIN_LEVELS` | `(100, 60, 40, 20)` | 蓝色掩码饱和度逐级回退 |
| `RED_S_MIN_LEVELS` | `(100, 80, 60, 40, 20)` | 红色掩码饱和度逐级回退 |

处理顺序（`cropproc.py` 模块 docstring 有完整版）：

1. 去噪 → 等比放大到短边 `target_side_px`（上限 `max_upscale` 倍）；
2. 颜色掩码（HSV `inRange`），饱和度级别从高到低逐个回退；
3. 形态学 + 凸包 + `approxPolyDP` 确定性扫描 `epsilon=3..40` 找五边形；
4. 几何转正（**平行边法**为主、最小内角法兜底），顶角形态判据（60°±15°）拒绝假房子；
5. **彩图**整图 OCR（v6 检测模型对灰度图检不出文本框）；
6. 单数字框按行聚类拼两位 → `correct_ocr_number` 纠错，至少识别出两位才接受 → 按编号数值加权（10–99 ×1.15、00–09 ×0.6）。

三个接口：

| 方法 | 说明 |
| --- | --- |
| `warmup()` | 预热 OCR；返回是否成功 |
| `edge_detection()` | **读 `self.image` 而不是参数**，返回 `(approx, ok)`，并设置 `self.s_min`（实际生效的饱和度级别） |
| `recognize(image)` | 完整后处理（含 OCR），返回 `CropResult` |
| `visualize(image)` | 返回 `(画了辅助线的图, CropResult)`，排障用 |

`CropResult` 字段：`number`（纠错后的编号）、`side_px`、`rectified`（转正后的图）、`raw_text`、`confidence`、`saturation_level`、`stage`（走到哪一步）、`house_ok`（形态判据是否通过）。

用 `edge_detection()` 单测几何时要注意：它是**实例方法且没有图像参数**，必须先 `post.image = image`（内部 `recognize`/`visualize` 会自己设）。

```python
"""五边形定位（纯几何，不需要 OCR 权重）。"""

import cv2
import numpy as np
from airdrop.perception import OpenCvPostProcess

image = np.zeros((320, 320, 3), dtype=np.uint8)
side, left, top = 100, 110, 180  # 正方形左上角
apex_y = int(top - side * (3**0.5) / 2)  # 等边三角形顶角
pentagon = np.array(
    [
        [left, top + side],
        [left + side, top + side],
        [left + side, top],
        [left + side // 2, apex_y],
        [left, top],
    ],
    dtype=np.int32,
)
cv2.fillPoly(image, [pentagon], (255, 0, 0))  # BGR：纯蓝
post = OpenCvPostProcess(color="blue")
post.image = image  # edge_detection 用 self.image
approx, ok = post.edge_detection()
print("五边形顶点 %d 个，ok=%s（s_min=%d）" % (len(approx), ok, post.s_min))
```

示例输出：`五边形顶点 5 个，ok=True（s_min=100）`。

#### 3.4.4 `OcrEngine` 与 `OcrEngineConfig`

`OcrEngine(config: OcrEngineConfig | None = None)`，方法：`ensure()`（按后缀惰性加载 TensorRT `.engine` 或 RapidOCR TORCH `.pth` 实例；TensorRT 缺失引擎/清单或校验失败直接报错并提示运行 `build-trt --target all` 或 `--backend pytorch`，不做静默回退）、`cls_providers()`（当前可用的方向分类后端）、`classify_orientation(image)`（返回 `OcrOrientation(label, score)`；**诊断/调试入口**，正式流程不调用，仅 PyTorch `.pth` 后端启用 `cls_engine='torch'` 时可用）、`warmup(size=320)`、`read_text(image)`（返回 `list[OcrText]`，每项 `box`/`text`/`score`）。

> **方向分类（Cls）的定位**：只用于**检查/调试**（几何转正的交叉验证与排故）。正式链路
> 的方向由几何转正决定（平行边法 + 顶角 `60°±15°` 门限），所以 `cls_autorotate` 默认 `False`、
> `cls_engine` 默认 `'off'`（诊断交叉验证时须使用 `.pth` 权重并显式传 `'torch'`，全程使用 PyTorch 后端，不加载 ONNX 模型）。

`OcrEngineConfig` 默认值（走 `airdrop.perception.cropproc`）：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `model_dir` | `'models/ppocr'` | 字典与纯文件名权重默认目录 |
| `det_model` | `'models/trt/PP-OCRv6_det_medium_fp16.engine'` | 文本检测权重（默认 TensorRT；备用为 `'PP-OCRv6_det_medium.pth'`） |
| `rec_model` | `'models/trt/PP-OCRv6_rec_medium_fp16.engine'` | 文本识别权重（默认 TensorRT；备用为 `'PP-OCRv6_rec_medium.pth'`） |
| `rec_keys` | `'ppocrv6_dict.txt'` | 字符集字典（在 git 里） |
| `cls_engine` | `'off'` | 方向分类开关与后端（`'off'`/`'torch'`）；默认关闭，诊断时显式设为 `'torch'` |
| `cls_torch_model` | `'ch_ptocr_mobile_v2.0_cls_mobile.pth'` | TORCH 版分类权重（须保持 RapidOCR 的 `ptocr` 命名） |
| `cls_use_cuda` | `True` | 分类是否用 CUDA |
| `cls_thresh` | `0.9` | 方向判定阈值 |
| `cls_autorotate` | `False` | **默认关闭**：方向分类仅作诊断/交叉验证，不参与正式识别——正式链路的方向由几何转正（顶角 60°±15° 门限）保证；显式设为 `True` 时才按分类结果旋转倒置文本行 |
| `use_cuda` | `True` | det/rec 是否用 CUDA |
| `det_max_side_len` | `960` | 检测输入有效长边上限（0 为不限，非 0 须 ≥ 736；约束狭长裁切图显存尖峰并还原框坐标） |
| `device_id` | `0` | GPU 序号 |
| `text_score` | `0.1` | RapidOCR 的 `Global.text_score` |
| `rec_batch_num` | `6` | 识别批大小 |
| `log_level` | `'error'` | RapidOCR 日志级别 |

方向分类权重命名约定见 [`docs/perception_ocr.md`](perception_ocr.md)：TORCH 版方向分类权重文件名须保持 RapidOCR 的 `ch_ptocr_` 拼写。

#### 3.4.5 `OcrWorkerPool` —— OCR 独立进程池

```python
OcrWorkerPool(workers=2, *, queue_size=500, config: dict | None = None)
# start(timeout=120.0) / stop(timeout=5.0) / submit(crop, *, frame_index, capture_timestamp, payload=None)
# poll(timeout=0.0) / drain()
```

- `submit` 先将 PNG 无损裁切图与请求元数据写入磁盘，进程请求队列只传有界文件引用；结果队列也有界并阻塞回压。成功关联结果后清理请求文件。启动/恢复时流式扫描磁盘积压一次并重建 SQLite 磁盘顺序索引；运行期间只查询下一个编号，跳过空洞无需逐号探测，也不把积压请求载入内存。sidecar 与 ack 标记仍是恢复依据，索引可重建。`queue_size` 是**积压告警阈值**，不是内存队列容量；超阈值告警同时仍保留磁盘请求。`PerceptionStats.ocr_dropped` 记录丢弃数。
- OCR 放独立进程的原因：单次裁剪转正与 OCR 推理耗时较长，若置于感知主循环内会直接阻塞逐帧检测；进程初始化参数经 `config`（字典）传给 `ocr_worker_main`。
- `start` 并行启动所有进程，等待每个进程完成模型预热并确认就绪才返回；120 秒是整池初始化总时限。预热返回 `False`、初始化异常、进程提前退出或超时均失败，并回收本轮已启动进程。`PerceptionWorker.start()` 将错误传给自检，不能仅凭进程已创建就报告通过。初始化消息使用独立队列，不混入识别结果，也不增加逐帧消息。重启使用新队列并重置队列统计，防止旧退出哨兵或结果进入新一轮。
- Windows 是 spawn 语义：**入口脚本必须放在 `if __name__ == "__main__":` 之下**，否则子进程会重复导入主模块。受限沙箱里命名管道不可用，进程池会起不来（见 §8）。

#### 3.4.6 `PerceptionWorker` —— 逐帧主循环

```python
PerceptionWorker(config: PerceptionConfigLike, *, buffer: AlignmentBuffer,
                 detector=None, pool=None, start_index=0)
# start() / drain(timeout=120.0) / stop(timeout=10.0) / poll_result(timeout=0.0) / drain_results()
# iter_results(timeout=0.5) / set_result_callback(callback)
```

- `buffer` 必须是 `AlignmentBuffer`（不是别的可迭代对象）：worker 用 `wait_new` 逐帧跟随，**一帧不落**。`start_index` 决定从哪一帧开始（断点续跑用）。
- `wait_new` 可用 keyword-only 的 `cancel_event` 取消无限等待；置位事件后调用 `wake_waiters()`。取消只影响传入该事件的读者，其他读者和后续写入不受影响。
- `detector` / `pool` 可注入：传假对象即可离线测整条流水线（`tests/test_perception.py` 正是这么做的），这也是它们存在的理由。
- 收尾先停止生产者，再调用 `drain(timeout=120.0)` 等待既有帧和 OCR 回填；它不消费结果队列，成功后仍需抽取结果再 `stop()`。超时、未启动或处理失败返回 `False`。`finish_input()` 冻结成功后会取消旧缓冲等待并切换到冻结快照；`stop()` 会取消当前代际的等待并唤醒缓冲。`stop()` 超时会保留工作线程和池，避免并发操作正在使用的池。
- `PerceptionConfigLike` 只要求这些字段：`mode`、`model_path`、`device`、`conf_threshold`、`imgsz`、`target_color`、`ocr_conf_threshold`、`ocr_workers`、`ocr_queue_size`、`ocr_dedupe_s`、`ocr_dedupe_px`、`min_side_px`、`max_side_px`、`engine`（默认 `None`）。真实的参数类是 `PerceptionConfig`，字段更多（见 §4）。

两种模式：

| `mode` | 行为 |
| --- | --- |
| `'ocr'` | 检测 → 裁剪 → 送 OCR 进程池；编号来自 OCR（`correct_ocr_number` 纠错），边长来自转正结果 |
| `'cls12'` | 检测 → **类别直接当编号**，不裁剪、不启动 OCR 池；`extra` 里带类别信息 |

其余行为约定：

- **边长过滤**：`side_px` 不在 `min_side_px` 与 `max_side_px` 之间的检测被丢弃并计入 `invalid_side`（默认 10–400 px）。
- **OCR 逐帧送检**：默认不启用跨帧去重，避免运动模糊导致唯一清晰帧被跳过；显式打开 `ocr_dedupe_s` / `ocr_dedupe_px` 时，才按时间和像素窗口合并相邻重复请求。OCR 图片与元数据放在磁盘，mp 请求/结果队列有界；检测业务结果队列保持不丢弃策略并在积压时告警。
- **编号覆盖规则**：只有 `cls12` 的类别直出才写编号；OCR 结果回填时不会清掉已存在的编号（否则跨帧投票会被打乱）。
- 单帧异常不终止循环：记日志并写进 `PerceptionStats.last_error`。
- `PerceptionStats` 字段：`frames`（处理的帧数）、`detections`、`with_code`、`submitted`（送 OCR 次数）、`deduped`、`results`、`invalid_side`、`ocr_dropped`（队列丢弃数——不丢弃策略下恒为 0，保留作监控）、`lag_frames`、`last_error`。

```python
"""感知主循环（cls12 模式 + 注入假检测器）：缓冲 → 检测 → Detection。"""

import time
import numpy as np
from airdrop import (
    AlignedSample,
    AlignmentBuffer,
    Detection,
    DetectionBatch,
    PixelBox,
    TelemetrySnapshot,
    VideoFrame,
)
from airdrop.perception import PerceptionConfigLike, PerceptionWorker

buffer = AlignmentBuffer(capacity=4, storage="raw")
snapshot = TelemetrySnapshot(timestamp=time.time())
snapshot.north_m, snapshot.east_m, snapshot.down_m = 100.0, 200.0, -50.0
snapshot.vx_m_s = snapshot.vy_m_s = snapshot.vz_m_s = 0.0
for index in (1, 2, 3):
    frame = VideoFrame(
        index=index, image=np.zeros((180, 320, 3), dtype=np.uint8), timestamp=time.time(), lag=0.15
    )
    buffer.put(
        AlignedSample(
            frame=frame, snapshot=snapshot, timestamp=frame.timestamp, lag=0.15, mode="interpolate"
        )
    )


class _FakeDetector:  # 真项目里换成 Detector()
    def load(self):
        return self

    def detect(
        self,
        image,
        *,
        frame_index=0,
        capture_timestamp=0.0,
        telemetry=None,
        mode="",
        undistort=None,
    ):
        detection = Detection(
            frame_index=frame_index,
            capture_timestamp=capture_timestamp,
            pixel=(160.0, 90.0),
            box=PixelBox(150.0, 80.0, 170.0, 100.0),
            confidence=0.9,
            telemetry=telemetry,
            code=7,
            mode=mode,
        )
        return DetectionBatch(image=image, detections=(detection,), undistorted=False)


worker = PerceptionWorker(
    PerceptionConfigLike(mode="cls12"), buffer=buffer, detector=_FakeDetector()
)
worker.start()
try:
    deadline, results = time.time() + 5.0, []
    while time.time() < deadline and len(results) < 3:
        results.extend(worker.drain_results())
        time.sleep(0.05)
finally:
    worker.stop()
print("结果 %d 条，编号 %s" % (len(results), [d.code for d in results]))
```

示例输出：`结果 3 条，编号 [7, 7, 7]`。

### 3.5 `airdrop.georef` —— 像素到 NED 坐标

| 文件 | 内容 |
| --- | --- |
| `airdrop.georef.camera` | `CameraModel`、`default_camera_model`、`load_camera_model`、`rotation_x/y/z`、`euler_to_matrix` |
| `airdrop.georef.project` | 去畸变、像素 → 视线 → 地面交点、边长法估深与交叉验证 |
| `airdrop.georef.geo` | `LLARef`、`wgs84_to_ned`、`ned_to_wgs84`、`ned_distance` |

#### 3.5.1 `CameraModel`

```python
CameraModel(camera_matrix, dist_coeffs=<全零>, r_bc=<DEFAULT_R_BC>, t_bc=<零向量>,
            image_size=None, telemetry_lag=None, source=None)
```

| 成员 | 说明 |
| --- | --- |
| `camera_matrix` | 3×3 内参 |
| `dist_coeffs` | 畸变系数（OpenCV 顺序，默认全零） |
| `r_bc` | 相机系 → 机体系旋转（3×3），默认 `DEFAULT_R_BC`：光轴沿机体 z（朝下）、图像 x 向右、图像 y 向下 |
| `t_bc` | 相机在机体系里的安装位置（杆臂），默认零 |
| `image_size` | 标定分辨率 `(宽, 高)` |
| `telemetry_lag` | 标定出的链路延时（可为 `None`） |
| `source` | 来源说明（`'default'` / 标定文件路径等） |
| 属性/方法 | `fx`、`fy`、`cx`、`cy`、`focal_px`、`principal_point()`、`is_calibrated()`、`scaled(scale)` |

两个构造入口：

- `default_camera_model(width=1280, height=720)`：按默认视场角估算的占位内参（`is_calibrated()` 为 `False`），仅用于未标定场景跑通接口，定位精度依赖真实标定。
- `load_camera_model(path, *, fallback_size=(1280, 720))`：读标定工具写出的相机文件；有效标定必须包含 `R_bc`。文件缺失或无效时返回未标定的默认模型，`fallback_size` 指定该默认模型的尺寸。

#### 3.5.2 像素 → 坐标

| 函数 | 返回 |
| --- | --- |
| `undistort_pixel(pixel, camera)` | `(x, y)` 去畸变后的像素（无畸变时原样返回） |
| `pixel_to_ray_ned(pixel, *, camera, quaternion=None, euler_deg=None, undistort=True)` | 机体 NED 系下的单位视线向量 `(x, y, z)` |
| `pixel_to_ned(pixel, *, camera, ground_z, position_ned, quaternion=None, euler_deg=None, undistort=True)` | `GroundIntersection` |

`pixel_to_ned` 必需的两个"外部输入"是**飞机在原点 NED 系里的位置** `position_ned`（通常取快照的 `north_m`、`east_m`、`down_m`）与**地面高度** `ground_z`；姿态给四元数或欧拉角其中之一即可（两个都不给按单位姿态处理）。

`GroundIntersection` 字段：`ok`、`ned`（交点）、`reason`（失败原因）、`depth_m`（沿光轴的深度）、`distance_h_m`（相对飞机的水平距离）、`ray_ned`、`cam_origin_ned`（含杆臂修正后的相机位置）。失败语义是**显式返回 `ok=False` 且 `ned=None`**，绝不编一个坐标出来，`reason` 有两种：

- `视线朝上或接近水平` / `视线与地面夹角过小`：视线向下的分量 ≤ `MIN_DOWN_COS`（`0.05`），地面无限远或在背后；
- `解出的距离非正（…），检查 ground_z 与高度符号`：地面在相机上方，通常是 `ground_z` 或 `down_m` 符号弄反。

#### 3.5.3 边长法（独立第二来源）

目标物理边长已知时（`target_side_length_m`，默认 1.0 m），可以用像素边长独立估深度并与交点法互相验证：

| 函数 | 返回 |
| --- | --- |
| `estimate_depth_by_side(side_px, *, camera, side_m, quaternion=None, euler_deg=None)` | 深度估计，无法估算返回 `None` |
| `cross_check_by_side(*, side_px, side_m, depth_by_intersection_m, camera, tolerance=0.25, quaternion=None, euler_deg=None)` | `SideLengthCheck(ok, depth_by_side_m, depth_by_intersection_m, relative_error, reason)` |

`tolerance` 是相对误差门限（默认 0.25 = 25%）。**这个检查默认只当诊断**：`TargetTracker` 只记事件与计数，不剔点（见 §3.8.5）。

#### 3.5.4 姿态与经纬度

- `quaternion_to_matrix(w, x, y, z, *, normalize_input=True)`、`euler_to_matrix(roll_deg, pitch_deg, yaw_deg)`、`rotation_x/y/z(angle_deg)`、`normalize(vector)`。约定：欧拉角是**机体到 NED** 的旋转，顺序 roll → pitch → yaw。
- `LLARef(lon_deg, lat_deg, alt_m)`（注意字段顺序是**经度在前**）、`wgs84_to_ned(lon, lat, alt, ref)`、`ned_to_wgs84(ned, ref)`、`ned_distance(a, b)`。经纬度换算走 `pyproj`，`ref` 既可以是 `LLARef` 也可以是 `(lon, lat, alt)` 三元组。

**像素与内参保持一致，去畸变只做一次**：检测器 remap 的输出保留标定矩阵 K，不另改焦距/主点或裁剪画面；下游使用同一相机模型反投影。若以后更换输出矩阵，必须同步传递对应模型。映射表按分辨率缓存，逐帧复用。纠正后的图像可能包含无源像素对应的黑边，不能通过隐式裁剪消除。`Detector.detect` 在 `Detection.extra["undistorted"]` 中记录是否已纠正，`TargetTracker(undistort=None)` 据此避免重复去畸变；手动调用 `pixel_to_ned` 时由 `undistort=` 显式控制。

```python
"""坐标解算：水平朝下看 + 主点像素 ⇒ 目标就在飞机正下方。"""

from airdrop import cross_check_by_side, default_camera_model, pixel_to_ned

camera = default_camera_model(320, 180)
result = pixel_to_ned(
    camera.principal_point(),
    camera=camera,
    ground_z=0.0,
    position_ned=(100.0, 200.0, -50.0),
    quaternion=(1.0, 0.0, 0.0, 0.0),
)
print("地面交点 NED:", result.ned, "深度 %.1f m" % result.depth_m)

# 边长法独立估深度：取与 50 m 自洽的像素边长做交叉验证
side_px = float(camera.camera_matrix[0, 0]) * 1.0 / result.depth_m
check = cross_check_by_side(
    side_px=side_px,
    side_m=1.0,
    depth_by_intersection_m=result.depth_m,
    camera=camera,
    quaternion=(1.0, 0.0, 0.0, 0.0),
)
print("边长法 ok=%s 相对误差 %.4f（side_px=%.2f）" % (check.ok, check.relative_error, side_px))
```

示例输出：`地面交点 NED: (100.0, 200.0, 0.0) 深度 50.0 m`；`边长法交叉验证 ok=True 相对误差 0.0000（side_px=5.54）`。

### 3.6 `airdrop.targeting` —— 目标统计（多点 → 唯一结果）

| 文件 | 内容 |
| --- | --- |
| `airdrop.targeting.models` | `TargetPoint`、`Cluster`、`TargetingResult` |
| `airdrop.targeting.cluster` | `cluster_points`、`select_cluster`、`analyze`（实飞与回放共用的唯一入口） |

三个模型：

| 类型 | 字段 |
| --- | --- |
| `TargetPoint` | `north_m`、`east_m`、`capture_timestamp`、`frame_index=-1`、`code=None`、`confidence=1.0`、`down_m=0.0` |
| `Cluster` | `label`、`members`（成员序号）、`north_m`、`east_m`、`code`、`confidence` |
| `TargetingResult` | `selection_rule`、`clusters`（全部候选类）、`selected`（唯一结果）、`noise`（DBSCAN 噪声点）、`rejected`（被剔除的点） |

`TargetingResult` 有 `code` / `north_m` / `east_m` 之类的透传属性（`selected` 为 `None` 时相应为 `None`），判空请用 `result.selected is None`。

```python
analyze(points: Sequence[TargetPoint], config: TargetingConfig) -> TargetingResult
cluster_points(points, config) -> (clusters, noise, rejected)
select_cluster(clusters, config) -> Cluster | None
```

流程与取舍见 `airdrop/targeting/cluster.py` 的模块说明及对应测试：

1. **先排序**：输入按 `(capture_timestamp, frame_index)` 排序后再聚类——DBSCAN 的标签号依赖到达顺序，不排序结果不可复现。
2. **先剔病态点**：坐标非有限（georef 病态给出 `inf`/`nan`）的点进 `rejected` 并计数，不参与聚类。
3. **DBSCAN**（`eps_m` 默认 0.75、`min_samples` 默认 2）：两条实测语义必须记住——`eps` 边界是**闭区间**（恰好等于 `eps` 的两点相连）；`sample_weight` 是**绝对权重**，直接进核心点判据 `Σw ≥ min_samples`，所以按置信度加权时必须先归一到均值 1（代码里用 `MIN_WEIGHT=1e-6` 兜零）。
4. **类标签取类内编号众数**；坐标取类内均值。
5. **跨类选唯一结果**：`selection_rule='median'`（在**去重后的编号**上取**下中位**）或 `'max'`（取最大标签）。只有**带编号**的类能参与（`None` 取不了中位数）；`require_label=False` 时无编号的类仍留在 `clusters` 里供核对，但不会被选中。⚠ 中位数按**去重编号**取：同一编号可能分裂成多个类（同一目标看到多次、野点另成一类），按"类"取中位会让重复编号改变结果。
6. **结果唯一性**：同一标签出现多个类时按"成员多 → 置信度高 → 坐标"定序，保证结果稳定。

```python
"""目标统计：DBSCAN 聚类 + 类内编号众数。"""

from airdrop import TargetPoint, TargetingConfig, analyze

points = [
    TargetPoint(north_m=10.0, east_m=20.0, capture_timestamp=1.0, frame_index=1, code=56),
    TargetPoint(north_m=10.2, east_m=20.1, capture_timestamp=1.1, frame_index=2, code=56),
    TargetPoint(north_m=10.1, east_m=19.9, capture_timestamp=1.2, frame_index=3, code=12),
    TargetPoint(north_m=80.0, east_m=90.0, capture_timestamp=1.3, frame_index=4, code=7),
]
result = analyze(points, TargetingConfig(eps_m=0.75, min_samples=2))
print("选中编号 %s @ NED (%.2f, %.2f)" % (result.code, result.north_m, result.east_m))
print(
    "候选类 %d 个，噪声 %d，剔除 %d"
    % (len(result.clusters), len(result.noise), len(result.rejected))
)
```

示例输出：`选中编号 56 @ NED (10.10, 20.00)`；`候选类 1 个，噪声 1，剔除 0`（第四点离得太远，成了噪声；读 12 的那帧投给了 56，众数生效）。

### 3.7 `airdrop.ballistics` —— 弹道、投放判据、投放记录与反演

| 文件 | 内容 |
| --- | --- |
| `airdrop.ballistics.model` | `BallisticsModel`（二次阻力 + RK4）、`Impact`、`isa_air_density`、`wind_from_snapshot` |
| `airdrop.ballistics.release` | `ReleaseJudge`、`ReleaseDecision`、`heading_unit_vector` |
| `airdrop.ballistics.drops` | `DropRecord`、`DropSample`、`ImpactMeasurement` 及读写/配对/重算函数 |
| `airdrop.ballistics.fit` | `FitConfig`、`FitResult`、`DropResidual`、`fit_ballistics` |

#### 3.7.1 `BallisticsModel`

```python
BallisticsModel(config: BallisticsConfig)        # 参数见 §4.2
drag_factor(velocity_rel, height_m, *, ground_altitude_m=0.0) -> float
terminal_velocity(height_m=0.0, *, ground_altitude_m=0.0) -> float
predict_impact(position_ned, velocity_ned, *, ground_z=0.0,
               ground_altitude_m=0.0, wind=(0.0, 0.0, 0.0)) -> Impact
```

`Impact` 字段：`ok`、`ned`（落点）、`flight_time_s`、`speed_m_s`、`reason`。失败**不编落点**：起点已在地面以下 → `reason='below_ground'`；积分超过 `MAX_FLIGHT_TIME_S`（120 s）仍未落地 → `reason='timeout'`；两种都是 `ok=False`、`ned=None`。

模型要点：

- 阻力按空气相对速度算，风作为空气速度参与；**密度基准是真实海拔**：`ground_altitude_m` 是地面平面的海拔（飞行时由 `MissionRunner` 传 GPS 原点/地面点海拔，反演时取投放记录的 `origin.alt_m − ground_z`）。关闭 `air_density_isa`（默认）时在**投放（初始）海拔**上算一次 ISA 密度、全弹道共用；打开后按 `ground_altitude_m + 离地高度` **逐级**求值（贵 26–30%，高海拔/大落差时更准）。不再有"地面=海平面"的假设；记录缺原点时退回 0，反演报告会告警。
- 定步长 RK4（`rk_dt` 默认 0.005 s）；**落点用线性插值定在穿越地面的瞬间**，不是"第一个 z ≥ 地面的步"。
- `wind_from_snapshot(snapshot, config)`：`wind_source='telemetry'` 时从快照取风；**取不到返回 `None`**，刻意与"风确实是 0"区分开；调用方按零风降级并只记一次日志。

#### 3.7.2 `ReleaseJudge` —— 投放判据

```python
ReleaseJudge(config: DropConfig, ballistics: BallisticsModel, overfly_heading_deg: float,
             ground_z=0.0, ground_altitude_m=0.0, wind_ned=None, on_event=None, summary_hz=5.0)
update(snapshot, target_ned, *, ground_z=None, ground_altitude_m=None,
       wind_ned=None, now=None) -> ReleaseDecision
reset()
```

`ReleaseDecision` 字段：`should_release`、`reason`、`timestamp`、`predicted`（预测落点）、`horizontal_error_m`（预测落点到目标的二维水平距离）、`along_track_error_m`、`cross_track_error_m`、`passed_target`、`approached`、`prediction_crossed_target`、`release_position`、`delay_s`。QGC 的“实时预测误差”显示这个二维距离；正常投放按沿向过零和横向容限判断，过零后的近靶分支则使用二维距离门限。`passed_target` 与 `approached` 保持旧的飞机位置诊断语义，不驱动新兜底；`prediction_crossed_target` 才表示本轮有效预测曾从负沿向误差过零。

判定逻辑：

1. 投影坐标固定使用配置飞掠航向：`u=(cosψ,sinψ)`，`r=(-sinψ,cosψ)`。预测落点与目标的水平差为 `e`，沿向 `s=e·u`、横向 `c=e·r`。正常投放优先：连续新鲜样本从 `s<0` 过零到 `s>=0` 且 `abs(c)<=radius_m` 时以 `reason='predict'` 投放；`radius_m` 是横向容限，不是圆形半径。过零前第一样本已为正不会投，恰为零的首样本可作为正常投放；重复位置速度时间戳不会消费过零样本；
2. 本轮已真实观测预测沿向误差从负值过零到非负后，当前有效预测落点进入 `post_cross_radius_m`（默认 5 米，含边界）水平半径内时执行 `reason='near_target'`。这项近靶兜底独立于 `force_after_pass`；首样为零或已在正侧都不会武装它；
3. `force_after_pass=True` 时，已锁存本轮预测沿向过零后，当前有效预测 `s>fallback_after_m` 执行 `reason='fallback'`。默认阈值为 5 米，严格大于；该距离兜底不根据飞机当前位置或 `passed_target` 触发。输入无效、逆向、时间倒退或间隔超过 0.5 秒、目标/原点/航向/地面变化会清除连续性与过零锁存。在线位置速度时间使用独立接收时间，离线完整快照缺该字段时使用快照 `timestamp`；二者必须与 `now` 同单位。回放素材若没有位置速度专属接收时间，必须提供按原时间轴递增且与评估时钟一致的 `timestamp`；
4. **一次投放即锁存**：投过之后不再触发，`reset()` 才能重新武装，预测过零状态也一并清零；
5. `delay_s` 的状态前推是一阶近似（位置 += 速度 × 延迟），不做加速度二次项；
6. 摘要按 `SUMMARY_HZ`（5 Hz）落事件日志，触发瞬间写完整预测（落点/飞行时间/二维水平误差/沿向误差/横向误差/前推后位置）。`on_event` 签名 `(kind, data)`，接 recorder 的标准写法是 `lambda kind, data: recorder.events.emit(kind, **data)`；事件写盘失败**不影响判据**。

#### 3.7.3 `drops` —— 投放记录与实测落点

| 名称 | 说明 |
| --- | --- |
| `DropRecord` | 一次投放的完整瞬间状态（见下表） |
| `DropSample` | 配对结果：`record` + `impact_ned` + `impact_source` + `label` |
| `ImpactMeasurement` | 实测落点：`index`、`lat_deg`/`lon_deg`/`alt_m` 或 `north_m`/`east_m`/`down_m`、`note` |
| `append_drop(path, record)` | 追加一条到 `drops.jsonl` |
| `load_drops(path)` / `load_impacts(path)` | 读回元组 |
| `match_impacts(records, measurements=())` | 按序号配对（缺失即报错，不猜） |
| `write_impact_template(path, records)` | 生成待填的实测落点模板 |
| `release_conditions(record, *, delay_s=None, offset_body_m=None)` | 求出释放瞬间的（位置, 速度） |
| `resolve_wind(record, *, scale=1.0)` | 取出该次投放的风（可缩放） |
| `predict_record_impact(record, model, *, delay_s=None, offset_body_m=None, wind_scale=1.0, ground_z=None, ground_altitude_m=None)` | 用给定模型重算落点，返回 `Impact`（密度基准缺省取记录原点海拔） |
| `attitude_matrix(record)` | 由四元数或欧拉角还原姿态矩阵（都没有则 `None`） |

`DropRecord` 字段分四组：

- 身份与时刻：`index`、`timestamp`、`reason`、`delay_s`；
- 投放瞬间状态：`position_ned`、`velocity_ned`、`ground_z`、`roll_deg`、`pitch_deg`、`yaw_deg`、`quaternion_wxyz`、`wind_ned`、`origin`、`target_ned`；
- 当时的预测：`release_position_ned`、`predicted_impact_ned`、`predicted_flight_time_s`、`predicted_error_m`；
- 参数与实测：`ballistics`（当时用的参数快照）、`impact_ned`、`impact_source`。

属性/方法：`from_snapshot(...)`（从遥测快照建记录）、`from_dict`/`as_dict`、`height_agl_m`、`ground_altitude_m`（地面海拔 = `origin.alt_m − ground_z`，密度的基准）、`horizontal_speed_m_s`、`heading_deg`、`euler_deg`。文件名常量：`DROPS_NAME='drops.jsonl'`、`IMPACTS_JSONL_NAME='impacts.jsonl'`、`IMPACTS_CSV_NAME='impacts.csv'`。

#### 3.7.4 `fit` —— 弹道参数反演

```python
fit_ballistics(samples: Sequence[DropSample], config: FitConfig | None = None) -> FitResult
FIT_PARAMETERS = ('drag_coefficient', 'cross_area_m2', 'release_delay_s', 'wind_scale')
```

`FitConfig` 默认只拟合阻力系数（`fit_drag_coefficient=True`，其余三个 `False`），并带上下界与这些开关：

`drag_coefficient_bounds=(0.05, 3.0)`、`cross_area_bounds=(0.0001, 0.5)`、`release_delay_bounds=(-1.0, 2.0)`、`wind_scale_bounds=(0.0, 3.0)`、`release_offset_body_m=(0, 0, 0)`、`max_condition_number=10000`、`allow_underdetermined=False`、`allow_ill_conditioned=False`、`leave_one_out=True`、`loss='linear'`、`f_scale=1.0`、`max_nfev=200`、`diff_step=1e-4`。

`FitResult` 关键字段：`ok`、`reliable`、`reason`、`fitted`（实际拟合的参数名）、`parameters`、`ballistics`（拟合后的参数对象）、`release_delay_s`、`wind_scale`、`drag_k_per_m`（κ = Cd·A/m）、`drag_area_m2`、`drag_area_sigma_m2`、`n_samples`、`n_equations`、`dof`、`rms_error_m`、`max_error_m`、`bias_north_m`、`bias_east_m`、`per_drop`（`DropResidual` 列表）、`sigma`、`correlation`、`condition_number`、`at_bound`、`leave_one_out_rms_m`、`leave_one_out_max_m`、`leave_one_out_errors_m`、`warnings`、`nfev`。

四条必须记住的结论（完整推导在 [`docs/ballistics_fit.md`](ballistics_fit.md)）：

- **质量是称出来的，不进反演**：数据能识别的只有 κ = Cd·A/m 一个数，所以质量填错多少，Cd 与 Cd·A 就跟着错多少，κ 不变。
- **同高同速下 Cd 与释放延迟不可辨识**（条件数实测 1.06e10，会被直接拒绝）：要分开就得把速度或高度拉开；有风反而容易分离。
- **密度基准取记录的原点海拔**（`origin.alt_m − ground_z`，见 §3.7.1；缺原点退回 0 并在 `FitResult.warnings` 告警）：同一站点自洽；改过密度基准（或换站点/海拔）后重跑旧数据，Cd 会按密度差等比变化。
- 有常数偏差时先看 `bias_north_m`/`bias_east_m`，别急着加参数。

运行入口：`python -m airdrop.run fit-ballistics`（见 §6.2；`tools/fit_ballistics.py` 里的常量就是默认值）。

```python
"""弹道 + 投放判据：沿向过零时正常投放，另保留距离兜底。"""

import time
from airdrop import BallisticsModel, Config, DropConfig, ReleaseJudge, TelemetrySnapshot

model = BallisticsModel(Config().ballistics)
impact = model.predict_impact((0.0, 0.0, -20.0), (18.0, 0.0, 0.0), ground_z=0.0)
print("落点 %s，飞行时间 %.2fs" % (impact.ned, impact.flight_time_s))

judge = ReleaseJudge(DropConfig(radius_m=2.0), model, overfly_heading_deg=90.0)
target = (0.0, 0.0, 0.0)
before = TelemetrySnapshot(timestamp=time.time())
before.north_m, before.east_m, before.down_m = 0.0, -36.0, -20.0
before.vx_m_s, before.vy_m_s, before.vz_m_s = 0.0, 18.0, 0.0
judge.update(before, target, now=before.timestamp)  # 预测落点仍在目标前方
snapshot = TelemetrySnapshot(timestamp=before.timestamp + 0.1)
snapshot.north_m, snapshot.east_m, snapshot.down_m = 0.0, -34.0, -20.0
snapshot.vx_m_s, snapshot.vy_m_s, snapshot.vz_m_s = 0.0, 18.0, 0.0
decision = judge.update(snapshot, target, now=snapshot.timestamp)  # 新鲜预测从负值过零
print(
    "判据: should_release=%s reason=%s 误差 %.2f m"
    % (decision.should_release, decision.reason, decision.horizontal_error_m or -1.0)
)
```

示例输出：`落点 (34.5662493172948, 0.0, 0.0)，飞行时间 2.07s`；第二拍预测落点约为 `(0, 0.57, 0)`，沿向从负值过零，`reason='predict'`（同时 stderr 会有一条"遥测里没有风估计…按零风预测"的提示，属预期）。

```python
"""投放记录 + 反演：合成两条样本，反演出 Cd。"""

from dataclasses import replace
from airdrop import (
    BallisticsModel,
    Config,
    DropRecord,
    DropSample,
    FitConfig,
    fit_ballistics,
    predict_record_impact,
)

truth = replace(Config().ballistics, drag_coefficient=0.8)  # 真值 Cd=0.8
true_model = BallisticsModel(truth)
records = [
    DropRecord(
        index=i,
        timestamp=1000.0 + i,
        position_ned=(100.0, 200.0, -height),
        velocity_ned=(speed, 0.0, -1.0),
        ground_z=0.0,
        delay_s=0.05,
        ballistics=Config().ballistics,
    )  # 记录里存的是占位参数
    for i, (height, speed) in enumerate([(25.0, 12.0), (45.0, 20.0)], start=1)
]
samples = []
for record in records:
    impact = predict_record_impact(record, true_model, delay_s=0.05)
    assert impact.ok and impact.ned is not None
    samples.append(DropSample(record=record, impact_ned=impact.ned, label=f"#{record.index}"))

result = fit_ballistics(samples, FitConfig())
print("ok=%s reliable=%s（拟合参数 %s）" % (result.ok, result.reliable, list(result.fitted)))
print(
    "Cd=%.4f（真值 0.8），κ=Cd·A/m=%.5f，RMS=%.1e m"
    % (result.parameters["drag_coefficient"], result.drag_k_per_m, result.rms_error_m)
)
```

示例输出：`ok=True reliable=True（拟合参数 ['drag_coefficient']）`；`Cd=0.8000（真值 0.8），κ=Cd·A/m=0.00877，RMS=4.5e-13 m`。

### 3.8 `airdrop.mission` —— 状态机、航线、目标跟踪与主循环

| 文件 | 内容 |
| --- | --- |
| `airdrop.mission.items` | `MissionItem`（**MAVLink 级任务项**）、`MAV_CMD_*`/`MAV_FRAME_*` 常量、`UNSET`、`command_name` |
| `airdrop.mission.plan_file` | QGC `.plan` 解析（含 `fwLandingPattern` 复杂项展开）、`QgcPlan`、`PlanError`、`check_fixed_wing_landing` |
| `airdrop.mission.states` | `MissionState`、`TRANSITIONS`、`TERMINAL_STATES`、`MissionStateMachine`、`MissionTransition`、`InvalidTransition`、`emit_event` |
| `airdrop.mission.planner` | 纯函数：侦查航线、飞掠 entry/exit、飞掠+降落合并任务、WGS84↔NED |
| `airdrop.mission.targets` | `TargetTracker`（检测 → 目标点 → 统计）、`PerceptionTargetSource`（包成主循环要的两个回调） |
| `airdrop.mission.runner` | `MissionRunner`（状态推进）、`MissionStats`、`MissionMonitor` 与注入协议 |
| `airdrop.mission.transfer` | 上传、回读、激活的后台顺序执行、协作取消与真实收尾 |

#### 3.8.1 `states` —— 状态与合法转移

`MissionState`（`StrEnum`）：`INIT`、`PREFLIGHT`、`WAIT_AIRBORNE`、`RECON`、`HOLD_PROCESS`、`OVERFLY`、`LAND`、`DONE`、`ABORT`。

`TRANSITIONS` 是**唯一**的合法边表（改流程只改这一处）：

| 从 | 可到 |
| --- | --- |
| `INIT` | `PREFLIGHT`、`ABORT` |
| `PREFLIGHT` | `WAIT_AIRBORNE`、`ABORT` |
| `WAIT_AIRBORNE` | `RECON`、`ABORT` |
| `RECON` | `HOLD_PROCESS`、`ABORT` |
| `HOLD_PROCESS` | `OVERFLY`、`DONE`、`ABORT` |
| `OVERFLY` | `LAND`、`DONE`、`ABORT` |
| `LAND` | `DONE`、`ABORT` |
| `DONE` / `ABORT` | 无（`TERMINAL_STATES`） |

```python
MissionStateMachine(state=MissionState.INIT, on_event=None, history=[])
  .transition(to_state, *, reason='', now=None) -> MissionTransition
  .can_transition(to_state) -> bool
MissionTransition(from_state, to_state, timestamp, reason='')
InvalidTransition        # 非法转移抛它，且**状态不变**
emit_event(on_event, kind, data)   # on_event 为空时是空操作
```

每次成功转移记一条 `state` 事件（含 `from_state`/`to_state`/`reason`/`timestamp`），recorder 抓到的就是它。

#### 3.8.2 `items` —— 任务项的唯一表示（MAVLink 级）

```python
MissionItem(command, lat=0.0, lon=0.0, alt_m=0.0, frame=MAV_FRAME_GLOBAL_RELATIVE_ALT,
            param1=UNSET, param2=UNSET, param3=UNSET, param4=UNSET,
            autocontinue=True, do_jump_id=0)
  .waypoint(lat, lon, alt_m, *, acceptance_radius_m=None, frame=..., yaw_deg=None)
  .takeoff(lat, lon, alt_m, *, pitch_deg=15.0, yaw_deg=None, frame=...)
  .land(lat, lon, *, alt_m=0.0, frame=...)
  .from_waypoint(waypoint, *, land=False)
  .is_positional -> bool
  .as_dict() -> dict                 # 含 command_name，便于日志阅读
command_name(command) -> str         # 16 → 'NAV_WAYPOINT'；未知命令回十进制字符串
```

- **为什么不用 MAVSDK 的 `MissionItem`**：那层翻译会把 `vehicle_action=LAND` 的**一项拆成两项**
  （同坐标 `NAV_WAYPOINT` + `NAV_LAND`），PX4 固定翼的可行性检查随即拒掉**整条任务**
  （`the approach waypoint must be above the landing point`），而 `start_mission()` 仍回成功。
  任务项一律走 `mission_raw` 之后，这层翻译就不存在了（见 §7 第 31/32 条）。
- `UNSET`（`float('nan')`）表示"不指定"；**0 是有意义的值**——`NAV_WAYPOINT` 的 `param2=0` 表示
  "用飞控参数 `NAV_ACC_RAD`"，与"接受半径 0 米"不是一回事。
- 生成航点默认 `DEFAULT_WAYPOINT_ACCEPTANCE_M = 3.0`（米，与旧实现里 MAVSDK `UNSET` 的实际落值
  一致，换实现不能让"到点判据"悄悄变宽）。⚠ 固定翼上 3 米偏紧（见 §9.1）；QGC `.plan` 里的航点
  自带各自的 `param2`，**原样使用**。
- `is_positional` 只对带坐标的命令为真（`NAV_WAYPOINT`、`NAV_LOITER_UNLIM`、`NAV_LOITER_TIME`、
  `NAV_LAND`、`NAV_TAKEOFF`、`NAV_LOITER_TO_ALT`），`DO_LAND_START` 这类指令项不在内——
  它的位置字段是 0，**不能**拿去判"纬度非法"。
- 高度口径由 `frame` 决定：`MAV_FRAME_GLOBAL_RELATIVE_ALT`（默认）是相对起飞点，
  `MAV_FRAME_GLOBAL` 是海拔。
- 模块级常量：`MAV_CMD_NAV_WAYPOINT`(16)、`MAV_CMD_NAV_LOITER_UNLIM`(17)、`MAV_CMD_NAV_LOITER_TIME`(19)、
  `MAV_CMD_NAV_LAND`(21)、`MAV_CMD_NAV_TAKEOFF`(22)、`MAV_CMD_NAV_LOITER_TO_ALT`(31)、
  `MAV_CMD_DO_CHANGE_SPEED`(178)、`MAV_CMD_DO_LAND_START`(189)、`MAV_CMD_DO_SET_CAM_TRIGG_DIST`(206)、
  `MAV_CMD_IMAGE_STOP_CAPTURE`(2001)、`MAV_CMD_VIDEO_STOP_CAPTURE`(2501)；
  `MAV_FRAME_GLOBAL`(0)、`MAV_FRAME_MISSION`(2)、`MAV_FRAME_GLOBAL_RELATIVE_ALT`(3)、
  `MAV_FRAME_GLOBAL_TERRAIN_ALT`(10)（都在 §4.17 有表）。

#### 3.8.3 `plan_file` —— QGC `.plan` 解析 + 固定翼降落预检

```python
load_plan(path) -> QgcPlan            # 纯 JSON：不连飞控、不需要 MAVSDK
QgcPlan(path, items, vehicle_type, firmware_type, cruise_speed_m_s, home_position)
  .as_dict() -> dict                  # 条数 + 命令名序列 + 机身/固件类型 + home
check_fixed_wing_landing(items, *, preceding=None,
                         land_angle_deg=FW_DEFAULT_LAND_ANGLE_DEG) -> tuple[str, ...]
PlanError(ValueError)                 # 读不了 / 结构不认识 / 内容不合法（消息带文件路径与原因）
PLAN_FIRMWARE_PX4 = 12                # QGC mission.firmwareType
PLAN_VEHICLE_FIXED_WING = 1           # QGC mission.vehicleType
FW_DEFAULT_LAND_ANGLE_DEG = 8.0       # 本项目离线预检默认值，不代表 PX4 通用默认值
```

- **复杂项在本地展开**：QGC 把"固定翼降落航线"存成一个 `ComplexItem`。本模块照 QGC
  `LandingComplexItem::appendMissionItems`（`qgroundcontrol-master/src/MissionManager/LandingComplexItem.cc`）
  展开成 `DO_LAND_START` →（可选 `DO_CHANGE_SPEED`、停止拍照/录像）→ 进场项 → `NAV_LAND`；
  `useLoiterToAlt=True` 时进场项是 `NAV_LOITER_TO_ALT`（`param2` = 盘旋半径，顺时针为正），
  否则是 `NAV_WAYPOINT`。PX4 的 `DO_LAND_START` 是 `specifiesCoordinate: false`，所以**不带坐标**、
  `frame=MAV_FRAME_MISSION`、参数全 0。只支持 `fwLandingPattern`——VTOL 降落、测绘/结构航线
  **显式报错**，不猜着展开。
- **降落预检照 PX4 的判据**（`MissionFeasibility/FeasibilityChecker.cpp`）：紧前一项必须**严格高于**
  落点；下滑**斜率**（tan，垂直差/水平距离）≤ `tan(FW_LND_ANG + 0.1°)`（默认 8° ⇒ 上限约 0.142，
  即约 8.1°）；进场项只能是 `NAV_WAYPOINT` 或 `NAV_LOITER_TO_ALT`（后者按
  `sqrt(圆心距² − 半径²)` 修正水平距离，与 PX4 一致）；`LOITER_TO_ALT` 进场时落点必须在盘旋圈**外**。
  距离用与 PX4 `get_distance_to_next_waypoint` 同款的**球面 haversine**（半径 6371000，
  `_EARTH_RADIUS_M`）——刻意不换椭球/Geod，保证预检与飞控是同一把尺子。
  `preceding` 用来说明"`items` 之前还有一项"（飞掠段插在降落段前面时就是飞掠段的 exit）。
- 更换机型或固件参数后，先回读飞控的 `MIS_TKO_LAND_REQ`、`FW_LND_ANG`、`FW_LND_USETER`，并按实际机型的
  `FW_LND_ANG` 调用 `check_fixed_wing_landing`。离线函数默认角度为 8°；已核对的 SIH 配置为 5°，不能把默认值
  当作该机型参数。只有隔离 SITL 且任务确实没有降落航线时，才在该 SITL 配置中设 `MIS_TKO_LAND_REQ=0`；
  不要据此修改真机配置或关闭其他 failsafe。
- 不合格的航线在**规划阶段**即携带原因抛出 `PlanningError`，避免上传后被飞控整条拒绝导致飞机持续盘旋。

#### 3.8.4 `planner` —— 纯函数航线规划

```python
llaref_of(origin: NedOrigin) -> LLARef
waypoint_to_ned(waypoint, origin) -> (n, e, d)
overfly_positions(target_ned, *, heading_deg, leg_length_m) -> (entry_ned, exit_ned)
overfly_waypoints(target_ned, *, heading_deg, leg_length_m, altitude_m, origin) -> (entry, exit)
build_recon_mission(config) -> tuple[MissionItem, ...]
build_drop_mission(config, *, origin, target_ned=None) -> DropMissionPlan
```

- 飞掠段以目标为中心、沿配置航向前后各半段长生成 `[entry, exit]`，**方向与判据的"越过目标"一致**（符号不能反）。
- **每条腿的来源二选一**（`Config.validated()` 保证同时给两个来源会报错）：
  - 侦查段：`RoutesConfig.recon_plan`（QGC `.plan`，**原样使用**）或 `RoutesConfig.recon_route`
    （配置航点，`takeoff_first=True` 时首项做成 `MissionItem.takeoff`）；
  - 降落段：`RoutesConfig.land_plan`（QGC `.plan`，**飞掠段插在它前面**）或 `RoutesConfig.landing_route`
    （配置航点，`land_last=True` 时末项做成 `MissionItem.land`）。
- plan 模式下**不自动补**起飞/降落项：plan 里没有起飞项就只告警（飞控不会自动起飞，需要操作手先起飞）；
  补出来的项会留下"表面上能飞"的隐患。
- 降落段一定先过 `check_fixed_wing_landing`（`preceding` = 飞掠段 exit）：不合格抛 `PlanningError`。
- `build_drop_mission` 的目标来源：`target_ned` 给出时 `source='target'`；否则用 `RoutesConfig.backup_point`
  （`source='backup'`）；两者都没有 → `PlanningError`（**不猜**）。任务项 = 飞掠 2 项 + 降落段。
- `DropMissionPlan` 字段：`items`、`target_ned`、`source`、`heading_deg`、`entry`、`exit`、`tail_source`
  （`'route'` 或 `'plan:<文件>'`），另有 `overfly_count`/`landing_count` 与 `as_dict()`。
- 高度口径：`Waypoint.alt_m` 与 `MissionItem.alt_m`（`frame` 为相对高度时）都是**相对起飞点**的高度；
  飞掠高度直接取 `OverflyConfig.altitude_m`，不做高程换算。备用点换算成 NED 时海拔按"原点海拔 +
  相对高度"给（`GROUND_DOWN_M=0.0` 只用于 `waypoint_to_ned` 的 down 分量）。

#### 3.8.5 `targets` —— 检测 → 目标点 → 统计

```python
TargetTracker(config, camera, undistort=None, side_check_tolerance=0.25,
              reject_on_side_mismatch=False, on_event=None)
  .add(detection) -> TargetPoint | None      # 解算失败/缺字段返回 None
  .extend(detections) -> int                 # 成功条数
  .result() -> TargetingResult               # 内部就是 analyze(points, config.targeting)
  .reset()
  .ground_z(snapshot) -> float

PerceptionTargetSource(worker, tracker)
  .pump() -> int        # 抽干 worker 结果队列并送入 tracker
  .result() -> TargetingResult
  .busy() -> bool       # worker 或 tracker 还有活
```

行为约定：

- **缺姿态或位置的点不猜**：分别计入 `attitude_missing` / `no_fix` 后跳过（计数可从 tracker 的统计读到）。
- `TargetTracker.add` 要求 `Detection.extra["image_size"]` 是由两个正整数组成的元组或列表，依次表示画面宽、高。相机模型声明了 `image_size` 时还要核对两者相等。检测尺寸缺失、格式错误或与标定不符时，跳过该条定位，计入 `image_size_mismatch` 并记录同名事件。`reset()` 清零。相机模型未声明尺寸时，有效检测仍按模型内参解算。
- **边长交叉验证默认只当诊断**：超门限记 `side_check` 事件与计数，**不剔点**（默认 `reject_on_side_mismatch=False`；误判一个真实观测比多一个野点的代价大）。`DEFAULT_SIDE_TOLERANCE=0.25` 与 `cross_check_by_side` 的默认一致。
- `undistort=None` 时按 `Detection.extra["undistorted"]` 自动判断要不要去畸变（见 3.5.4）。
- `ground_z(snapshot)` 只依赖配置里的地面点参数；给不出时返回 0（原点高度面），由调用方决定记不记警告。

#### 3.8.6 `runner` —— 主循环

```python
MissionRunner(config, controller, broker, *, target_result=None, target_busy=None,
              health_check=None, finish_recon=None, release_judge=None, on_event=None, on_drop=None, preflight=None,
              clock=time.time, sleep=time.sleep)
  .run(*, max_ticks=None) -> MissionState     # 按 tick_hz 推进，直到终态/stop/拍数上限
  .update(now=None) -> MissionState           # 单拍
  .stop(reason='stopped')                     # 请求退出；未结束按 ABORT 处理
  .abort(reason)                              # 外部故障也可直接调
```

完整任务与 SITL 侦查将 `finish_recon` 接到 `PerceptionWorker.finish_input()`：侦查结束时
固定未读帧快照，图传与全程录制仍使用原缓冲。快照共享图像存储，不重新编码；原缓冲
后续驱逐不会丢失这些尾帧，最后一帧送检后释放快照引用。积压排空期间可能额外保留
截止前未读图像所占的内存。`targeting.reason` 区分 `result`、`no_target` 与 `timeout`。

`preflight` 是 :class:`~airdrop.preflight.PreflightLike`（默认 `None` = 记一条 `preflight_skipped`
后放过，**正式入口必须注入**）。`update()` 对 `PREFLIGHT`/`WAIT_AIRBORNE` 这两个**瞬时状态**
允许在同一拍里连跳（条件当场满足时），但每一跳都照常记进历史与事件。

只读视图：`state`、`machine`、`history`（转移元组）、`stats`、`origin`、`plan`、`targeting_result`、`monitor`、`drops`、`stopped`。`MissionStats` 字段：`ticks`、`uploads`、`releases`、`aborts`、`errors`；`MissionMonitor` 字段：`armed`、`false_seen`、`true_seen`。

各状态的每拍行为：

| 状态 | 进入时 | 每拍判断 | 离开 |
| --- | --- | --- | --- |
| `INIT` | - | 要求遥测里有位置 → 查 NED 原点（**不上传任何任务**） | 遥测有效 + 原点就绪 → `PREFLIGHT`（`telemetry_ready`）；`init_max_s` 超时 → `ABORT`（`init_no_telemetry`/`init_no_origin`） |
| `PREFLIGHT` | - | 跑一次预检 `self._preflight.run()`：载入 detector/ocr/camera → 视频自检 | 全部通过 → `WAIT_AIRBORNE`（`preflight_ok`）；任一项失败 → `ABORT`（`preflight_failed:<check>`）；超 `preflight.max_s` → `preflight_timeout`；**没注入预检**（离线测试）→ 记 `preflight_skipped` 后放过 |
| `WAIT_AIRBORNE` | - | 什么都不下发；`in_air` 为主，取不到时用 `relative_altitude_m >= airborne_alt_m` 兜底 | 判定在空中 → 记 `airborne` 事件（带 `source`）→ `RECON`；`airborne_timeout_s`（默认 1800s）超时 → `ABORT`（`airborne_timeout`） |
| `RECON` | `recon_upload="auto"` 时上传并启动侦查航线；`"operator"`（默认，正式任务）**不上传**，记一条 `recon_waiting_operator` 后等操作手在 QGC 启动 | **先确认任务真在跑**（`_confirm_started`，见下）→ 链路看门狗 + 查询任务是否飞完 | 飞完 → `HOLD_PROCESS`（`recon_finished`）；`recon_max_s` 超时 → `ABORT`（`recon_timeout`） |
| `HOLD_PROCESS` | 调 `finish_recon` 固定识别截止帧，记 `recon_input_closed`，再下 `hold` | 等截止前帧、在途检测、OCR 与结果队列排空：有结果即可结束，无结果还须经过 `hold_process_min_s`；超过 `hold_process_max_s` 则记超时 | 结束等待 → 建投放航线（无目标就用备用点）→ 上传启动 → `OVERFLY`；`PlanningError` → `ABORT` |
| `OVERFLY` | 记兜底上限 `land_max_s`；`judge.reset()` | **先确认任务真在跑** → 再跑投放判据：`should_release` 就投放 | 投放成功 → `LAND`；任务飞完却没投出去 → `ABORT`（`overfly_finished_without_release`，这是**失败**不是完成）；超时 → `overfly_timeout` |
| `LAND` | - | 查询任务是否飞完 | 飞完 → `DONE`；超时 → `land_timeout` |
| `ABORT` | 计数 + 下安全动作（`abort_action`） | - | 终态 |

**启动确认（`_confirm_started`）**：`upload_mission` + `start_mission` 之后，状态机在**有限时间**
（`MissionConfig.mission_start_timeout_s`，默认 20s）内要求 `in_mission_mode()` 为真；确认成功记一条
`mission_confirmed` 事件，超时则 `ABORT("mission_not_started")`。**"命令回成功"不等于"飞控进了任务模式"**
——飞控可能拒绝模式切换却仍然回 ACK。模式流不可用或查询异常时仍保持未确认，等待模式进入 MISSION 或截止后显式失败；未知不等于成功。

失败语义（审查重点）：

1. **命令失败**（上传/启动/hold/rtl/投放）→ 直接进 `ABORT`，原因写事件日志（`_fail` → `abort("<where>_failed")`）。
2. **查询失败**（`mission_finished`、`in_mission_mode`、`request_origin`）→ 只报**一次**日志与事件，然后照常继续，由状态超时兜底（20 Hz 每拍都报会掩盖真正原因）。
3. **启动未确认**（模式在 `mission_start_timeout_s` 内没进 `MISSION`）→ `ABORT`（`mission_not_started`）；模式流不可用时保持等待，截止后同样失败。
4. **链路异常**（遥测无效，或陈旧超过 `telemetry_stale_s`）→ `ABORT`（`telemetry_lost`）。
5. **投放记录失败不影响状态**：投放已经发生，记录写不进去只记日志与 `error` 事件（见 `_record_drop`）。
6. **自检失败**（模型/标定载入抛异常、视频自检窗口内帧数不够或分辨率与标定不一致）→ `ABORT`（`preflight_failed:<check>`）；预检整体超 `preflight.max_s` → `preflight_timeout`。**检查被关掉不算失败**，但会记一条 `preflight` 事件（`ok=null`）；**没注入预检对象**只记 `preflight_skipped` 并告警（正式入口必须注入）。
7. **等起飞超时**（`WAIT_AIRBORNE` 超过 `airborne_timeout_s`）→ `ABORT`（`airborne_timeout`）。

其他要点：

- `release_judge=None` 时不自动投放：记 `drop_skipped`（`reason='no_judge'`）直接转 `LAND`——只飞航线。
- 投放成功时把**判据看到的那份快照**一起写进 `DropRecord`（不是重新取一份），免得记录与决策之间插进一拍遥测导致残差归因错位；记录经 `on_drop` 回调交给 recorder 写入磁盘（`on_drop=recorder.drops.append`）。
- `MissionMonitor` 要求"**先见到一次真实 `False` 再认 `True`**"，未知/异常不武装完成判据：任务进度是飞控侧的**状态**而不是"本次启动之后的事件"——新任务刚上传、还没启动时，它可能仍是上一条任务留下的"已飞完"（`current == total`）。
- 状态是**在某一拍结束时**进入的：测试里"进入新状态后要发生的事"需要再调一次 `update()`。
- 事件类型（runner 产生）：`origin`、`targeting`、`drop_plan`、`mission_confirmed`、`drop`、`drop_record`、`drop_skipped`、`abort_action`、`error`、`preflight_skipped`、`airborne`、`recon_waiting_operator`，加上状态机自己的 `state`（逐项检查的 `preflight` 事件由 `Preflight` 自己发，见 §5.2）。
- 状态推进仍可单拍驱动；上传/回读/启动由独立任务传输器顺序执行，主循环轮询并持续监视链路。`clock`、`sleep` 与传输提交器可注入，测试控制完成时机。会话退出前通过 `close()` 等待传输、恢复动作及底层在途调用收尾。

```python
"""航线规划（纯函数）：侦查任务项 + 飞掠/降落合并任务。"""

from airdrop import (
    Config,
    GroundConfig,
    LLARef,
    MissionConfig,
    OverflyConfig,
    PreflightConfig,
    RoutesConfig,
    Waypoint,
    build_drop_mission,
    build_recon_mission,
    command_name,
)

config = Config(
    routes=RoutesConfig(
        recon_route=(
            Waypoint(lat=47.0, lon=8.0, alt_m=60.0),
            Waypoint(lat=47.001, lon=8.0, alt_m=60.0),
        ),
        backup_point=Waypoint(lat=47.05, lon=8.05, alt_m=0.0),
        landing_route=(Waypoint(lat=46.999, lon=8.01, alt_m=0.0),),
    ),
    overfly=OverflyConfig(heading_deg=90.0, altitude_m=20.0, leg_length_m=200.0),
    ground=GroundConfig(ground_point_alt=500.0),
    # 离线示例：侦查航线由示例自己上传（auto）；正式任务用默认的 operator（操作手在 QGC 启动）
    mission=MissionConfig(recon_upload="auto"),
    # 自检四项全关（示例里没有相机/模型）：**关掉 ≠ 通过**，只是离线跑通
    preflight=PreflightConfig(
        load_detector=False, load_ocr=False, load_camera=False, check_video=False
    ),
).validated()

items = build_recon_mission(config)
print("  侦查任务项 %d 个，首项命令 %s" % (len(items), command_name(items[0].command)))
origin = LLARef(lon_deg=8.0, lat_deg=47.0, alt_m=500.0)
plan = build_drop_mission(config, origin=origin, target_ned=(300.0, 0.0, 0.0))
print(
    "  投放任务：来源 %s，任务项 %d 个，目标 NED %s"
    % (plan.source, len(plan.items), plan.target_ned)
)
print("  飞掠 entry/exit: %.6f / %.6f" % (plan.entry.lat, plan.exit.lat))
```

示例输出：`  侦查任务项 2 个，首项命令 NAV_TAKEOFF`；`  投放任务：来源 target，任务项 3 个，目标 NED (300.0, 0.0, 0.0)`；`  飞掠 entry/exit: 47.002698 / 47.002698`（航向 90° 时 entry/exit 差在**经度**上，纬度与目标相同）。

```python
"""主循环：假控制器 + 假时钟（分钟级任务在毫秒级跑完）。"""

import time
from types import SimpleNamespace
from airdrop import MissionRunner, NedOrigin, TelemetryBroker


class _FakeClock:
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        return self.now


class _FakeController:  # 按 MissionController 协议实现
    def __init__(self):
        self.calls, self.finished = [], False

    def upload_mission(self, items, /):
        self.calls.append("upload_mission")
        return len(items)

    def start_mission(self):
        self.calls.append("start_mission")
        self.finished = False

    def in_mission_mode(self):  # 启动确认读它（真控制器读快照 flight_mode）
        return True

    def hold(self):
        self.calls.append("hold")

    def rtl(self):
        self.calls.append("rtl")

    def gripper_release(self):
        self.calls.append("gripper_release")
        return True

    def request_origin(self):
        return NedOrigin(lat_deg=47.0, lon_deg=8.0, alt_m=500.0)

    def mission_finished(self):
        return self.finished


clock = _FakeClock()
controller = _FakeController()
broker = TelemetryBroker()
broker.update_local_position_velocity(
    SimpleNamespace(north_m=0.0, east_m=-200.0, down_m=-40.0),
    SimpleNamespace(north_m_s=0.0, east_m_s=18.0, down_m_s=0.0),
)
broker.update_in_air(True)  # 假飞控报告"已离地"（WAIT_AIRBORNE 那道门读它）
runner = MissionRunner(config, controller, broker, clock=clock, sleep=lambda _s: None)
for _ in range(4):  # 4 拍走完 INIT → RECON
    runner.update()
    clock.now += 0.05
controller.finished = True  # 假飞控报告侦查任务飞完
runner.update()
print(
    "  状态 %s，上传 %d 次，历史 %d 条" % (runner.state, runner.stats.uploads, len(runner.history))
)
print(
    "  最后一次转移: %s → %s (%s)"
    % (runner.history[-1].from_state, runner.history[-1].to_state, runner.history[-1].reason)
)
```

示例输出（`config` 沿用 3.8.4 示例）：

```text
  状态 HOLD_PROCESS，上传 1 次，历史 4 条
  最后一次转移: RECON → HOLD_PROCESS (recon_finished)
```

（历史 4 条 = `PREFLIGHT` → `WAIT_AIRBORNE` → `RECON` → `HOLD_PROCESS`：第 1 拍里
`INIT` 拿到遥测与原点后就一路连跳到 `RECON`——`PREFLIGHT`/`WAIT_AIRBORNE` 是**瞬时**状态，
条件当场满足就不占满一拍；这两跳同样会记进历史与事件。）

#### 3.8.7 控制器协议（主循环看到的接口）

`MissionRunner` 只依赖这几件事（`airdrop.telemetry.controller` 里的 `MissionController` 协议；详见 §3.1）：

| 调用 | 语义 |
| --- | --- |
| `upload_mission(items, /)` | 上传任务项（`MissionItem` 序列），返回条数；失败抛 `ControllerError` |
| `start_mission()` | 复位到第 0 项并启动已上传的任务 |
| `in_mission_mode()` | 飞控是否真的在任务模式（启动确认用）；模式流未就绪抛 `ControllerError` |
| `hold()` / `rtl()` | 悬停 / 返航 |
| `gripper_release()` | 投放；返回 `False` 表示"没发出去"（也按失败处理） |
| `request_origin()` | 查 NED 原点；返回 `NedOrigin` 或 `None`（尚未就绪，**不是**失败） |
| `mission_finished()` | 查任务是否飞完（`mission_current == mission_total`）；进度流未就绪抛 `ControllerError` |

`MissionItem` 字段：`command`、`lat`、`lon`、`alt_m`、`frame`、`param1`~`param4`、`autocontinue`、`do_jump_id`；
"不指定"用 `UNSET`（`float('nan')`）而不是 `None`——**0 是有意义的值**（接受半径 0 = 用飞控默认、盘旋 0 秒）。
构造器 `MissionItem.waypoint/takeoff/land/from_waypoint` 覆盖规划器要用的三种项；`to_raw_item(item, index)`
把它转成 MAVSDK 的 raw 项（`airdrop.telemetry.controller`）。`DryRunController` 只拦投放（记 `drop_dry_run`
事件并返回 `True`），航线/hold/rtl/查询全部委托，供 SITL 与"不装弹"演练走完整状态机；**真机装弹时绝不能用**。

### 3.9 `airdrop.config` 与顶层导出面

`Config` 是唯一的参数集合：全部冻结 dataclass，按功能拆分为各配置片段（`telemetry`、`video`、`align`、`perception`、`camera`、`ground`、`targeting`、`ballistics`、`drop`、`overfly`、`gripper`、`routes`、`mission`、`preflight`、`record`、`qgc_video`），逐字段说明见 §4。

```python
Config(...)  # 直接构造；分块各自有默认值
config.validated()  # 返回校验通过的同一个对象；不合法抛 ValueError
config.replace(**changes)  # 派生一个变体（改哪个传哪个，如 drop=DropConfig(radius_m=3.0)）
```

`validated()` 的校验清单（`airdrop/config.py` 的 `Config.validated`）：枚举字段取值（`mode`、`target_color`、`selection_rule`、`on_timeout`、`wind_source`、`abort_action`）、遥测链路字段（`system_address` 与 `forward_addresses` 非空、无首尾空白、含 `"://"` 且互不重复，`enable_timesync` 为布尔值，各遥测频率非负）、`ocr_workers >= 1`、`ocr_queue_size >= 1`、`opencv_threads >= 1`、`imgsz >= 32`、`min_side_px < max_side_px`、去重参数 `>= 0`、`eps_m > 0`、`radius_m > 0`、各任务时长/频率为正、`hold_process_min_s <= hold_process_max_s`、gripper 参数 `>= 0`，最后调用 `self.video.validated()` 与 `self.qgc_video.validated()`。**校验只在调用 `validated()` 时发生**：直接构造的 `Config()` 不校验，装配入口须显式调用。

顶层 `airdrop` 统一重新导出常用符号（见 `airdrop.__all__`）。分组清单如下：

- 分包与版本：`Config`、`__version__`
- 遥测：`TelemetryBroker`、`TelemetrySnapshot`、`MavsdkThread`、`DroneController`、`DryRunController`、`Command`、`CommandResult`、`ControllerError`、`MissionController`、`NedOrigin`、`to_raw_item`、`MISSION_TYPE_MISSION`
- 图传：`Hm30VideoSource`、`VideoFrame`、`VideoStats`、`open_hm30_video`、`FrameTelemetryAligner`、`AlignedSample`、`TelemetryPacer`、`SUPPORTED_QUERY_MODES`、`DEFAULT_TELEMETRY_LAG`、`HM30_CAMERA_IP`、`HM30_GROUND_IP`、`HM30_DEFAULT_RTSP`
- 缓冲：`AlignmentBuffer`、`AlignmentWriter`、`BufferedFrame`、`BufferStats`、`capacity_for`、`raw_frame_bytes`、`DEFAULT_BUFFER_CAPACITY`
- 记录与回放：`FlightRecorder`、`RecorderStats`、`DetectionWriter`、`DropWriter`、`EventLog`、`FlightLog`、`FlightLogError`、`FrameRecord`、`FrameIndexError`、`ReplayVideoSource`、`ReplayStats`、`load_broker_from_log`
- 感知：`Detector`、`DetectorConfig`、`DetectionBatch`、`Detection`、`PixelBox`、`PerceptionWorker`、`PerceptionStats`、`PerceptionConfigLike`、`OpenCvPostProcess`、`CropResult`、`OcrEngine`、`OcrEngineConfig`、`OcrWorkerPool`、`correct_ocr_number`
- 坐标：`CameraModel`、`LLARef`、`GroundIntersection`、`SideLengthCheck`、`default_camera_model`、`load_camera_model`、`undistort_pixel`、`pixel_to_ray_ned`、`pixel_to_ned`、`estimate_depth_by_side`、`cross_check_by_side`、`quaternion_to_matrix`、`wgs84_to_ned`、`ned_to_wgs84`、`ned_distance`
- 目标统计：`TargetPoint`、`Cluster`、`TargetingResult`、`analyze`、`cluster_points`、`select_cluster`
- 弹道与投放：`BallisticsModel`、`Impact`、`ReleaseJudge`、`ReleaseDecision`、`isa_air_density`、`wind_from_snapshot`、`heading_unit_vector`、`ZERO_WIND`、`SEA_LEVEL_DENSITY`、`MAX_FLIGHT_TIME_S`、`SUMMARY_HZ`、`UNSET`（同遥测）
- 投放记录与反演：`DropRecord`、`DropSample`、`ImpactMeasurement`、`DropResidual`、`FitConfig`、`FitResult`、`append_drop`、`load_drops`、`load_impacts`、`match_impacts`、`write_impact_template`、`release_conditions`、`resolve_wind`、`predict_record_impact`、`attitude_matrix`、`fit_ballistics`、`FIT_PARAMETERS`、`DROPS_NAME`、`IMPACTS_JSONL_NAME`、`IMPACTS_CSV_NAME`
- 任务：`MissionState`、`MissionStateMachine`、`MissionTransition`、`InvalidTransition`、`TRANSITIONS`、`TERMINAL_STATES`、`MissionRunner`、`MissionStats`、`MissionMonitor`、`TargetTracker`、`PerceptionTargetSource`、`DropMissionPlan`、`PlanningError`、`build_recon_mission`、`build_drop_mission`、`overfly_positions`、`overfly_waypoints`、`waypoint_to_ned`、`llaref_of`、`emit_event`、`DEFAULT_SIDE_TOLERANCE`、`GROUND_DOWN_M`
- 任务项与 QGC 航线：`MissionItem`、`UNSET`、`command_name`、`load_plan`、`QgcPlan`、`PlanError`、`check_fixed_wing_landing`、`FW_DEFAULT_LAND_ANGLE_DEG`、`PLAN_FIRMWARE_PX4`、`PLAN_VEHICLE_FIXED_WING`，以及 `MAV_CMD_*` / `MAV_FRAME_*` 常量（见 §4.17）
- 起飞前自检：`Preflight`、`PreflightCheck`、`PreflightError`、`PreflightLike`（见 §3.10）
- 参数类（全部在顶层可见）：`AlignConfig`、`BallisticsConfig`、`CameraConfig`、`DropConfig`、`GripperConfig`、`GroundConfig`、`MissionConfig`、`OverflyConfig`、`PerceptionConfig`、`PreflightConfig`、`RecordConfig`、`RoutesConfig`、`TargetingConfig`、`TelemetryConfig`、`VideoConfig`、`Waypoint`

约束：**顶层只导出稳定的公开接口**；子模块内部的私有函数（下划线开头）与新增实验代码不自动出现在这里，所以从顶层清单可以反推"这个项目对外承诺了什么"。判断某个名字是否在承诺范围内，直接看 `airdrop.__all__` 即可。

### 3.10 `airdrop.preflight` —— 起飞前自检（正式任务流程的第一步）

正式流程：`INIT`（遥测 + NED 原点）→ **`PREFLIGHT`**（载入模型 → 视频自检）→
`WAIT_AIRBORNE`（等飞机在空中）→ `RECON`（正式任务等操作手在 QGC 启动侦查航线）。

这些检查各自要碰外部资源（GPU/权重文件、PyAV 图传子进程、相机标定），而状态机必须
**离线可测**，所以每一步都做成**注入**：

```python
from airdrop import Preflight, PreflightCheck, PreflightConfig, PreflightError

preflight = Preflight(
    PreflightConfig(
        load_detector=True,
        load_ocr=True,
        load_camera=True,
        check_video=True,
        video_probe_s=5.0,
        video_min_frames=10,
        max_s=120.0,
    ),
    model_loaders={  # 键 = CHECK_NAMES = ("detector", "ocr", "camera")
        "detector": lambda: detector.load(),
        "ocr": lambda: worker.start(),
        "camera": lambda: config.camera.load_model(),  # CameraConfig.load_model()
    },
    video_source=source,  # 任何有 stats.frames（以及可选 latest()）的对象
    camera_model=camera,  # 必须有 image_size，核对画面分辨率与标定一致
    on_event=lambda kind, data: recorder.events.emit(kind, **data),
)
checks = preflight.run()  # (PreflightCheck,)；幂等；失败抛 PreflightError
```

| 名字 | 作用 |
| --- | --- |
| `Preflight` | 默认实现：逐项检查（`detector` → `ocr` → `camera` → `video`），**每项只做一次**（`run()` 幂等） |
| `PreflightCheck` | 一项结果：`name` / `ok` / `detail`；**`ok is None` 表示该项被配置关掉（`.skipped`），不算通过** |
| `PreflightError` | 失败异常，消息带**检查名**与原因；状态机据此 `ABORT("preflight_failed:<check>")` |
| `PreflightLike` | 状态机眼里的协议（`run()`）；实现方可以是 `Preflight`，也可以是测试用的假对象 |

行为细节：

- **开着却没注入回调 = 装配错误**：那一项直接判失败并抛 `PreflightError`（绝不静默当成通过）；
- 构造参数 `cancel_requested: Callable[[], bool] | None = None` 可选；真实任务用它检查 runner 是否已停止或进入终态。命中取消后不记录该项成功，也不缓存未完成结果；正在运行的模型加载器不能被强制中断，返回后会停止后续加载与视频探测。
- **关掉的项**记一条 `preflight` 事件（`detail='配置里关掉了（未检查）'`、`ok=null`）后跳过；
- 视频自检 = 在 `video_probe_s` 窗口内新增至少 `video_min_frames` 帧，历史累计帧不计入。
  最新帧接收时间须在本次窗口内，尺寸必须与有效 `camera_model.image_size` 一致；
  无标定尺寸、取帧失败、缺少时间戳或尺寸均失败，不把无法核对当成通过。
- **每一项都发一条 `preflight` 事件**，正式任务起飞前逐项核对即可知道哪几项没有把关。

⚠ 复盘口径：**"关掉"与"通过"必须分得开**——`ok=None` 是"没把关"，`ok=True` 才是"查过且合格"。

## 4. 参数总表

全部参数集中在 `airdrop/config.py`，都是 frozen dataclass（不可变），分 17 个类型（16 个分块 + `Waypoint`）。本节按类型逐个列字段；"默认值"一列就是 `Config()` 的取值。

### 4.0 `Config` —— 顶层组合

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `telemetry` | TelemetryConfig | 默认实例 | 见 4.1 |
| `video` | VideoConfig | 默认实例 | 见 4.2 |
| `align` | AlignConfig | 默认实例 | 见 4.3 |
| `perception` | PerceptionConfig | 默认实例 | 见 4.4 |
| `camera` | CameraConfig | 默认实例 | 见 4.5 |
| `ground` | GroundConfig | 默认实例 | 见 4.6 |
| `targeting` | TargetingConfig | 默认实例 | 见 4.7 |
| `ballistics` | BallisticsConfig | 默认实例 | 见 4.8 |
| `drop` | DropConfig | 默认实例 | 见 4.9 |
| `overfly` | OverflyConfig | 默认实例 | 见 4.10 |
| `gripper` | GripperConfig | 默认实例 | 见 4.11 |
| `routes` | RoutesConfig | 默认实例 | 见 4.12 |
| `mission` | MissionConfig | 默认实例 | 见 4.13 |
| `record` | RecordConfig | 默认实例 | 见 4.15 |
| `qgc_video` | QgcVideoConfig | 默认实例 | 见 4.16a |

方法：`validated()`（校验并返回自身，见 3.9）、`replace(**changes)`（派生变体）。

### 4.1 `TelemetryConfig` —— 遥测链路

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `system_address` | str | `'udpin://0.0.0.0:14540'` | MAVSDK 主连接地址（非空、无首尾空白且含 `"://"`） |
| `forward_addresses` | tuple[str, ...] | `()` | 可选 MAVLink 转发目标地址列表（每项非空、无首尾空白且含 `"://"`，互不重复且不与 `system_address` 重复）；非空时主连接与各转发端均启用 `ForwardingOption.ON`，预留与 QGC 共享底层串口/UDP 链路能力 |
| `enable_timesync` | bool | `True` | 连接就绪后是否调用 `system.enable_timesync()` 并订阅 `timesync_status` 采集链路 RTT 与时钟偏移诊断 |
| `connect_timeout` | float | `30.0` | 单次连接超时（秒） |
| `wait_for_health` | bool | `False` | 是否等健康检查通过再继续 |
| `health_timeout` | float | `30.0` | 健康检查超时 |
| `require_health_for_actions` | bool | `False` | 发指令前是否强制要求健康 |
| `origin_refresh_interval` | float | `5.0` | NED 原点刷新间隔 |
| `reconnect` | bool | `True` | 断连后是否自动重连 |
| `reconnect_delay` | float | `5.0` | 重连间隔基数 |
| `position_rate_hz` | float | `10.0` | 位置流请求频率 |
| `position_velocity_ned_rate_hz` | float | `10.0` | 位置+速度流请求频率 |
| `quaternion_rate_hz` | float | `30.0` | 四元数统一姿态流请求频率（实时与插值欧拉角均由归一化四元数派生，统一使用 `quaternion_timestamp_us`） |
| `source_time_alignment` | bool | `True` | 按位置与四元数各自的飞控源时标内插；用四元数接收时轴建立局部钟域映射。需 MAVSDK MavlinkDirect，不依赖相机曝光时间；改变此项后重新标定 `telemetry_lag` |
| `history_interval` | float | `0.1` | 历史入库节流（10 Hz；最新快照不节流） |
| `history_maxlen` | int | `1200` | 历史容量（≈2 分钟） |

### 4.2 `VideoConfig` —— 图传链路

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `url` | str | `'rtsp://192.168.144.25:8554/main.264'` | HM30 相机地址 |
| `transport` | str | `'udp'` | `udp` / `tcp`（`SUPPORTED_TRANSPORTS`） |
| `width` | int | `1280` | 期望宽度（也是缓冲/标定的基准） |
| `height` | int | `720` | 期望高度 |
| `read_timeout` | float | `3.0` | 读帧超时 |
| `telemetry_lag` | float | `0.15` | 链路固定延时：拍摄时刻 = 收到时刻 − 该值 |
| `reconnect_delay` | float | `1.0` | 首次重连等待 |
| `max_reconnect_delay` | float | `10.0` | 重连退避上限 |
| `ffmpeg_executable` | str / None | `None` | 保留字段；当前 PyAV 采集不使用外部 ffmpeg 路径 |
| `ffmpeg_decoder` | str / None | `None` | PyAV 采集不支持，非空时启动前报错 |
| `extra_input_args` | tuple | `()` | 允许为空或 `-protocol_whitelist <protocols>` |
| `extra_output_args` | tuple | `()` | PyAV 采集不支持，非空时启动前报错 |

方法 `validated()` 校验传输方式与参数组合。

### 4.3 `AlignConfig` —— 帧-遥测对齐

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `mode` | str | `'interpolate'` | 查询模式 `interpolate` / `nearest`（`SUPPORTED_QUERY_MODES`） |
| `max_wait` | float | `1.0` | 遥测追赶拍摄时刻的最长等待（秒） |
| `on_timeout` | str | `'drop'` | 超时动作（当前只有 `drop`，见 `ALIGN_TIMEOUT_ACTIONS`） |
| `max_extrapolation` | float / None | `None` | 外推硬保护：超过该秒数直接判失败 |

### 4.4 `PerceptionConfig` —— 检测与 OCR

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `mode` | str | `'ocr'` | `ocr` / `cls12`（`PERCEPTION_MODES`） |
| `model_path` | str | `'models/trt/best2_736x1280_fp16.engine'` | YOLO 检测权重默认路径（TensorRT 离线引擎；`--backend pytorch` 切回 `'models/best2.pt'`） |
| `device` | str | `'0'` | YOLO 设备，显式指定（TensorRT 要求单一 CUDA 设备编号） |
| `conf_threshold` | float | `0.25` | 检测置信度门限 |
| `imgsz` | int | `1280` | 推理尺寸（校验要求 ≥ 32） |
| `opencv_threads` | int | `4` | YOLO 导入后主进程 OpenCV 线程数（≥ 1）；不传入 OCR 子进程 |
| `models_dir` | str | `'models/ppocr'` | OCR 字典与纯文件名权重目录 |
| `det_model` | str | `'models/trt/PP-OCRv6_det_medium_fp16.engine'` | 文本检测权重（默认 TensorRT；`--backend pytorch` 切回 `'PP-OCRv6_det_medium.pth'`） |
| `rec_model` | str | `'models/trt/PP-OCRv6_rec_medium_fp16.engine'` | 文本识别权重（默认 TensorRT；`--backend pytorch` 切回 `'PP-OCRv6_rec_medium.pth'`） |
| `rec_keys` | str | `'ppocrv6_dict.txt'` | 字符集字典 |
| `ocr_use_cuda` | bool | `True` | OCR 是否用 GPU |
| `target_color` | str | `'blue'` | `blue` / `red`（`TARGET_COLORS`） |
| `target_side_length_m` | float | `1.0` | 目标物理边长（边长法估深用） |
| `min_side_px` | float | `10.0` | 最小像素边长（小于则丢弃检测） |
| `max_side_px` | float | `400.0` | 最大像素边长（校验要求大于最小值） |
| `ocr_conf_threshold` | float | `0.6` | OCR 置信度门限 |
| `ocr_workers` | int | `2` | OCR 进程数（≥ 1） |
| `ocr_queue_size` | int | `500` | OCR 积压**告警阈值**（≥ 1；请求图像积压到磁盘） |
| `ocr_dedupe_s` | float | `0.0` | 旧配置兼容字段，当前不启用去重 |
| `ocr_dedupe_px` | float | `0.0` | 旧配置兼容字段，当前不启用去重 |
| `lag_warn_frames` | int | `900` | 落后告警帧数（⚠ 同上） |

### 4.5 `CameraConfig` —— 相机与标定文件

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `calib_file` | str | `'camera_calib.json'` | 标定文件路径（`load_model()` 读它） |
| `undistort` | bool | `True` | ⚠ 当前无消费者，实际去畸变由检测器与坐标解算决定（见 3.5.4） |
| `fallback_width` | int | `1280` | 标定文件缺失时的兜底宽度 |
| `fallback_height` | int | `720` | 标定文件缺失时的兜底高度 |

方法 `load_model()`：按 `calib_file` 装配 `CameraModel`，文件缺失时用兜底尺寸生成占位模型。

### 4.6 `GroundConfig` —— 地面假设

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `flat` | bool | `True` | 平地假设（⚠ 当前无消费者，见 4.17） |
| `ground_point_lat` | float / None | `None` | 地面点纬度（⚠ 同上） |
| `ground_point_lon` | float / None | `None` | 地面点经度（⚠ 同上） |
| `ground_point_alt` | float / None | `None` | 地面点海拔，**唯一被使用的一个** |

方法 `ground_z(origin_alt_m)`：`ground_z = 原点海拔 − 地面点海拔`（NED 里向下为正，同高为 0）；任一参数缺失返回 `None`（**不猜**），调用方决定记不记警告。注意 `ground_point_lat`/`lon` 目前不参与计算，填了也只是备注。

### 4.7 `TargetingConfig` —— 聚类与选唯一结果

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `eps_m` | float | `0.75` | DBSCAN 邻域半径（米，需 > 0；边界是闭区间） |
| `min_samples` | int | `2` | 核心点最小样本数（含自身，权重按绝对值和计） |
| `selection_rule` | str | `'median'` | `median`（下中位）/ `max`（`SELECTION_RULES`） |
| `weight_by_confidence` | bool | `False` | 按置信度加权（**先归一到均值 1**，否则会整片剔点） |
| `require_label` | bool | `True` | 只让带编号的类参与选择 |

### 4.8 `BallisticsConfig` —— 弹道模型

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `mass_kg` | float | `0.365` | 质量：**称重占位值，必须实测填入；不进反演** |
| `drag_coefficient` | float | `0.6` | 阻力系数（靠投放试验反演） |
| `cross_area_m2` | float | `0.004` | 迎风面积（几何量） |
| `gravity` | float | `9.80665` | 重力加速度 |
| `rk_dt` | float | `0.005` | RK4 定步长（秒） |
| `air_density_isa` | bool | `False` | `False`=按**投放海拔**算一次常密度（真实海拔基准）；`True`=按"地面海拔+离地高度"逐级 ISA |
| `wind_source` | str | `'telemetry'` | `telemetry` / `zero`（`WIND_SOURCES`） |

### 4.9 `DropConfig` —— 投放判据

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `radius_m` | float | `2.0` | 正常投放在沿向过零时的横向容限 `abs(c)`（需 > 0） |
| `delay_s` | float | `0.0` | 从判据触发到弹离开的延迟（状态前推用） |
| `force_after_pass` | bool | `True` | 过零后沿向距离兜底开关；近靶兜底始终启用 |
| `fallback_after_m` | float | `5.0` | 沿向距离兜底阈值：本轮真实过零后，预测沿向误差严格大于该值时触发（需有限正数） |
| `post_cross_radius_m` | float | `5.0` | 本轮真实过零后启用的近靶兜底水平半径，边界包含在内（需有限正数） |
| `evaluation_hz` | float | `20.0` | 评估节拍口径（实际节拍来自 `MissionConfig.tick_hz`，默认也是 20 Hz） |

### 4.10 `OverflyConfig` —— 飞掠段

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `heading_deg` | float | `0.0` | 飞掠航向（0 = 正北，`% 360` 归一） |
| `altitude_m` | float | `20.0` | 飞掠相对高度 |
| `leg_length_m` | float | `200.0` | 段长：目标前后各半段（**需实验验证**） |

### 4.11 `GripperConfig` —— 投放机构

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enabled` | bool | `True` | 是否启用投放指令 |
| `instance` | int | `0` | MAVSDK gripper 实例号（PX4 侧也要配） |
| `release_settle_s` | float | `0.5` | 投放后的稳定等待 |

### 4.12 `RoutesConfig` —— 航线

**每条腿二选一**：配置航点，或操作手的 QGC `.plan`。同时给两个来源 `validated()` 会报错
（静默让其中一个优先，比报错危险得多）。

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `recon_route` | tuple | `()` | 侦查段航点；为空且没给 `recon_plan` → `PlanningError` |
| `backup_point` | Waypoint / None | `None` | 无目标时使用的备用投放点 |
| `landing_route` | tuple | `()` | 降落段航点，接在飞掠段之后；为空且没给 `land_plan` → `PlanningError` |
| `recon_plan` | str | `''` | 侦查段用的 QGC `.plan` 路径（**原样使用**，不自动补起飞项） |
| `land_plan` | str | `''` | 降落段用的 QGC `.plan` 路径（**飞掠段插在它前面**，含复杂项展开与降落预检） |
| `fw_land_angle_deg` | float | `8.0` | 飞控的 `FW_LND_ANG`：降落预检用它算允许的最大下滑角；改过飞控参数就要同步 |

### 4.13 `MissionConfig` —— 状态机与超时

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `tick_hz` | float | `20.0` | 主循环节拍 |
| `init_max_s` | float | `30.0` | 等遥测/原点的上限 |
| `recon_max_s` | float | `600.0` | 侦查段上限 |
| `hold_process_max_s` | float | `10.0` | 等待目标统计的上限 |
| `hold_process_min_s` | float | `2.0` | 最短等待时间（之后没活干就按无目标走） |
| `land_max_s` | float | `900.0` | 飞掠+降落整条任务的兜底上限 |
| `telemetry_stale_s` | float | `5.0` | 链路看门狗：遥测陈旧超过它就 ABORT |
| `mission_start_timeout_s` | float | `20.0` | 上传启动后确认"真进了 MISSION"的窗口；超时 → `ABORT('mission_not_started')` |
| `airborne_timeout_s` | float | `1800.0` | `WAIT_AIRBORNE` 等"飞机在空中"的上限（起飞由操作手决定，这里只是兜底）；超时 → `ABORT('airborne_timeout')` |
| `airborne_alt_m` | float | `5.0` | `in_air` 取不到时的兜底判据：`relative_altitude_m >= airborne_alt_m` 也算在空中 |
| `require_airborne` | bool | `True` | **地面演练/测试开关**：`False` 时 `WAIT_AIRBORNE` 的等待起飞检查**立即放行**（飞机停在地面也进侦查），并记 `airborne_skipped` 事件 + WARNING。**正式任务必须保持 `True`**——在停机坪上进侦查会让 PX4 在地面"追"第一个航点 |
| `recon_upload` | str | `'operator'` | 侦查航线谁上传：`'operator'`（默认，正式任务 = 操作手在 QGC 上传并启动）/ `'auto'`（本包上传并启动，**只用于自动测试**）（`RECON_UPLOAD_MODES`） |
| `abort_action` | str | `'hold'` | ABORT 时下的安全动作 `hold` / `rtl` / `none`（`ABORT_ACTIONS`） |
| `takeoff_first` | bool | `True` | 侦查任务首项带起飞动作（**只对 `recon_route` 生效**；plan 不自动补） |
| `land_last` | bool | `True` | 合并任务的最后一项做成降落（**只对 `landing_route` 生效**；plan 原样使用） |

校验要求 `hold_process_min_s <= hold_process_max_s`，其余时长与频率为正。

| `drop_stage` | bool | `True` | 侦查处理后是否执行飞掠投放阶段；False 盘旋结束，不规划备用点飞掠 |
| `auto_land` | bool | `True` | 是否在投放任务中追加降落尾段；False 飞完出口后盘旋结束 |

### 4.14 `PreflightConfig` —— 起飞前自检（正式任务流程的第一步）

正式流程：`INIT`（遥测 + NED 原点）→ `PREFLIGHT`（**载入模型 → 视频自检**）→
`WAIT_AIRBORNE`（等飞机在空中）→ `RECON`（侦查航线由操作手在 QGC 上传并启动）。
每一项都能单独关掉——测试/SITL 里常常没有相机、没有模型：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `load_detector` | bool | `True` | 载入 YOLO 权重（`model_loaders["detector"]`） |
| `load_ocr` | bool | `True` | 检查 OCR 初始化（`model_loaders["ocr"]`）；完整任务与 SITL 在接收视频前独立启动感知，关闭此检查不会关闭识别 |
| `load_camera` | bool | `True` | 载入相机标定（`model_loaders["camera"]`） |
| `check_video` | bool | `True` | 视频自检：窗口新增帧数、最新帧新鲜度与标定尺寸核对 |
| `video_probe_s` | float | `5.0` | 视频探测窗口（秒） |
| `video_min_frames` | int | `10` | 窗口内要求新增的最少帧数（至少 1） |
| `verify_cold_read` | bool | `False` | 视频自检时是否对已落盘 TS 帧执行一次性冷读逐像素抽检 |
| `cold_read_sample_frames` | int | `2` | 开启 `verify_cold_read` 时的抽检帧数（至少 1） |
| `max_s` | float | `120.0` | 整个预检的总上限；超时 → `ABORT('preflight_timeout')` |

⚠ **关掉 ≠ 通过**：被关掉的项记一条 `preflight` 事件（`ok=null`），正式任务起飞前请核对那一条。

### 4.15 `RecordConfig` —— 记录

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dir` | str | `'flights'` | 飞行目录根（**已进 .gitignore**，见 §1.3） |
| `video` | bool | `True` | 是否记录视频（⚠ 当前无消费者，见 4.18） |
| `telemetry_hz` | float | `10.0` | 遥测写入磁盘节流；`0` 订阅并记录每次已接纳的快照更新，使用有界队列，溢出或写入失败会使 `stop()` 报错 |
| `event_eval_hz` | float | `5.0` | ⚠ 当前无消费者（判据摘要频率实际取 `SUMMARY_HZ`） |

### 4.16 `Waypoint` —— 航点

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `lat` | float | 必填 | 纬度 |
| `lon` | float | 必填 | 经度 |
| `alt_m` | float | 必填 | **相对起飞点**的高度 |
| `acceptance_radius_m` | float | `0.0` | 到点判定半径（0 = 用飞控默认） |

`Waypoint` 没有默认值，必须显式写三个数；`acceptance_radius_m` 可省。

### 4.16a `QgcVideoConfig` —— QGC 视频发布

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enabled` | bool | `True` | 默认启用合成显示；无采集时自动关闭，不改变识别和记录 |
| `host` | str | `'127.0.0.1'` | QGC 接收主机 |
| `port` | int | `5602` | 视频目的端口；RTP 还使用下一端口 |
| `transport` | str | `'rtp'` | RTP/H.264 或 `'mpegts'` |
| `fps` | float | `30.0` | 显示合成与编码目标帧率 |
| `bitrate_kbps` | int | `2500` | H.264 目标码率 |
| `ffmpeg_executable` | str 或 None | `None` | 未指定时寻找已有 ffmpeg |
| `history_frames` | int | `8` | 显示历史帧容量，不改变业务缓冲 |
| `cloud_max` | int | `2000` | 显示观测云容量 |
| `eta_window_s` | float | `2.0` | 处理速度估计窗口 |
| `write_timeout_s` | float | `3.0` | 编码器管道写入时限 |
| `shutdown_timeout_s` | float | `5.0` | 编码进程与线程收尾时限 |
| `restart_delay_s` | float | `1.0` | 编码器失败重启退避 |
| `max_restarts` | int | `3` | 编码器重启上限 |

状态与数据隔离、QGC 接收配置、几何来源及测试边界见 [QGC 视频说明](qgc_video.md)。`airdrop.qgcvideo` 按需导出 `DisplayState`、`DisplaySnapshot`、`FrameComposer`、`QgcVideoPublisher`。实时弹道显示由独立 `LiveImpactPredictor` 只读计算；位置速度接收时间与普通遥测快照时间分开维护，不调用投放判据。空间反投影使用 `ned_to_pixel` 和 `ProjectedPoint`，不会推进任务或投放判据。

### 4.17 模块级常量与枚举

| 常量 | 位置 | 值 / 含义 |
| --- | --- | --- |
| `PERCEPTION_MODES` | `airdrop.config` | `{'ocr', 'cls12'}` |
| `TARGET_COLORS` | `airdrop.config` | `{'blue', 'red'}` |
| `SELECTION_RULES` | `airdrop.config` | `{'median', 'max'}` |
| `ALIGN_TIMEOUT_ACTIONS` | `airdrop.config` | `{'drop'}` |
| `WIND_SOURCES` | `airdrop.config` | `{'telemetry', 'zero'}` |
| `ABORT_ACTIONS` | `airdrop.config` | `{'hold', 'rtl', 'none'}` |
| `RECON_UPLOAD_MODES` | `airdrop.config` | `{'operator', 'auto'}`：侦查航线谁上传（`operator` = 操作手在 QGC 上传并启动） |
| `UNSET` | `airdrop.mission.items` | `float('nan')`，"不指定"；**0 是有意义的值** |
| `command_name(cmd)` | `airdrop.mission.items` | `16 → 'NAV_WAYPOINT'`；未知命令回十进制字符串 |
| `MAV_CMD_NAV_WAYPOINT` / `NAV_LOITER_UNLIM` / `NAV_LOITER_TIME` / `NAV_LAND` / `NAV_TAKEOFF` / `NAV_LOITER_TO_ALT` | `airdrop.mission.items` | `16` / `17` / `19` / `21` / `22` / `31` |
| `MAV_CMD_DO_CHANGE_SPEED` / `DO_LAND_START` / `DO_SET_CAM_TRIGG_DIST` | `airdrop.mission.items` | `178` / `189` / `206` |
| `MAV_CMD_IMAGE_STOP_CAPTURE` / `VIDEO_STOP_CAPTURE` | `airdrop.mission.items` | `2001` / `2501` |
| `MAV_FRAME_GLOBAL` / `MAV_FRAME_MISSION` / `MAV_FRAME_GLOBAL_RELATIVE_ALT` / `MAV_FRAME_GLOBAL_TERRAIN_ALT` | `airdrop.mission.items` | `0` / `2` / `3` / `10` |
| `DEFAULT_WAYPOINT_ACCEPTANCE_M` | `airdrop.mission.items` | `3.0`（生成航点的默认接受半径） |
| `DEFAULT_TAKEOFF_PITCH_DEG` | `airdrop.mission.items` | `15.0`（起飞项 `param1`） |
| `FW_DEFAULT_LAND_ANGLE_DEG` | `airdrop.mission.plan_file` | `8.0`（本项目离线预检默认值；机型参数以飞控回读的 `FW_LND_ANG` 为准） |
| `PLAN_FIRMWARE_PX4` / `PLAN_VEHICLE_FIXED_WING` | `airdrop.mission.plan_file` | `12` / `1`（QGC `.plan` 的 `firmwareType` / `vehicleType`） |
| `MISSION_TYPE_MISSION` | `airdrop.telemetry.controller` | `0`（MAVLink `mission_type`） |
| `SUPPORTED_QUERY_MODES` | `airdrop.telemetry.broker`、`airdrop.video.align` | `{'interpolate', 'nearest'}` |
| `SUPPORTED_TIMEOUT_ACTIONS` | `airdrop.video.align` | `{'drop'}` |
| `DEFAULT_TELEMETRY_LAG` | `airdrop.video.align`、`airdrop.video.source` | `0.15` |
| `HM30_CAMERA_IP` / `HM30_GROUND_IP` / `HM30_DEFAULT_RTSP` | `airdrop.video.source` | `192.168.144.25` / `192.168.144.12` / 默认 RTSP |
| `DEFAULT_BUFFER_CAPACITY` | `airdrop.video.buffer` | `5400`（= `capacity_for(30, 180)`） |
| `DEFAULT_JPEG_QUALITY` | `airdrop.video.buffer` | `80` |
| `SUPPORTED_STORAGE` | `airdrop.video.buffer` | `{'jpeg', 'raw'}` |
| `FRAMES_DIR` / `FRAMES_INDEX_NAME` / `TELEMETRY_NAME` / `EVENTS_NAME` / `DETECTIONS_NAME` | `airdrop.record.replay` | 素材文件名常量 |
| `MIN_DOWN_COS` | `airdrop.georef.project` | `0.05`（视线向下分量下限） |
| `OCR_CHAR_MAP` | `airdrop.perception.number` | OCR 字符纠错映射表 |
| `HOUSE_APEX_ANGLE_DEG` / `HOUSE_APEX_ANGLE_TOL_DEG` | `OpenCvPostProcess` 类属性 | `60.0` / `15.0` |
| `BLUE_S_MIN_LEVELS` / `RED_S_MIN_LEVELS` | `OpenCvPostProcess` 类属性 | 饱和度回退级别 |
| `ZERO_WIND` | `airdrop.ballistics.model` | `(0.0, 0.0, 0.0)` |
| `SEA_LEVEL_DENSITY` | `airdrop.ballistics.model` | `1.225` |
| `MAX_FLIGHT_TIME_S` | `airdrop.ballistics.model` | `120.0` |
| `SUMMARY_HZ` | `airdrop.ballistics.release` | `5.0`（判据摘要频率） |
| `DROPS_NAME` / `IMPACTS_JSONL_NAME` / `IMPACTS_CSV_NAME` | `airdrop.ballistics.drops` | `drops.jsonl` / `impacts.jsonl` / `impacts.csv` |
| `FIT_PARAMETERS` | `airdrop.ballistics.fit` | `('drag_coefficient', 'cross_area_m2', 'release_delay_s', 'wind_scale')` |
| `GROUND_DOWN_M` | `airdrop.mission.planner` | `0.0`（航点 down 分量按地面处理） |
| `DEFAULT_SIDE_TOLERANCE` | `airdrop.mission.targets` | `0.25` |
| `TRANSITIONS` / `TERMINAL_STATES` | `airdrop.mission.states` | 合法转移表 / 终态集合 |

### 4.18 改参数的规矩与"声明了但没接上"的字段

规矩：

1. **不要在业务代码里硬编码数值**——一律从 `Config` 取；需要变体时用 `Config.replace(**changes)` 或 `dataclasses.replace` 派生，别就地改默认值（frozen，改不了）。
2. 分块派生最常用：`config.replace(video=replace(config.video, telemetry_lag=0.2))`、`config.replace(mode...)`。
3. **装配后调 `validated()`**：直接构造不会校验。
4. 与硬件相关的量（`mass_kg`、`drag_coefficient`、`leg_length_m`、`telemetry_lag`）都是**待实测**的占位值，改动前先看 §9 与对应专题笔记。

以下字段在当前版本**已声明但没有消费者**（grep 全仓库确认，写在这里免得审查时误以为它们在生效）：

| 字段 | 现状 |
| --- | --- |
| `lag_warn_frames` | 落后告警改用别的口径计数（`PerceptionStats.lag_frames` 仍会统计） |
| `undistort`（相机分块） | 去畸变由检测器内参与坐标解算决定，该开关不生效 |
| `flat` / `ground_point_lat` / `ground_point_lon` | 地面高程只用 `ground_point_alt`；平地假设是隐含的 |
| `video`（记录分块） | 记录器是否存帧由装配时是否传缓冲决定，该开关不生效 |
| `event_eval_hz` | 判据摘要频率实际取 `SUMMARY_HZ`（5 Hz） |

## 5. 输入与输出

### 5.1 飞行目录（`flights/<YYYYMMDD-HHMMSS>/`）

一次飞行 = 一个目录，由 `record.recorder.FlightRecorder` 在 `start()` 时创建（重名自动追加 `-1`/`-2`）；
目录名时间戳来自 `time.strftime("%Y%m%d-%H%M%S")`，`ls` 排序即时间排序。

| 文件 | 谁写 | 内容 / 关键字段 | 谁读 | 能手改吗 |
| --- | --- | --- | --- | --- |
| `flight.log` | root logger 上的 `FileHandler`（`start()` 挂、`stop()` 摘，期间 root level 临时降到 INFO，业务模块无感） | 所有模块的 `logging` 输出 | 人 | ✅ 纯文本 |
| `telemetry.jsonl` | recorder 的 telemetry writer 线程；默认按 10Hz 节流，`telemetry_hz=0` 时通过有界队列记录每次已接纳更新，并在 `recorder_stopped` 写计数 | 每行一份 `TelemetrySnapshot.as_dict()`（位置/速度/欧拉角/四元数/源时标/接收时刻/原点/风/TIMESYNC 诊断/**任务进度、飞行模式与是否在空中**等） | `record.replay.load_broker_from_log`、人、标定工具 | 默认记录可删可裁；标定全量记录需保留完整行数与收尾事件，不能编辑或裁剪 |
| `detections.jsonl` | `PerceptionWorker` → `recorder.detections.append(Detection)` | `Detection.as_dict()`：`frame_index`、`capture_timestamp`、`pixel`、`box`、`confidence`、`code`、`side_px`、`raw_text`、`ocr_confidence`、`mode`、`extra`（含 `undistorted`/`ocr_stage`/`ocr_worker`）+ 精简遥测字段 | 人、脚本 | ✅ 追加字段不影响解析 |
| `events.jsonl` | 各模块经 `recorder.events.emit(kind, **data)`（线程安全、写完即 flush） | `{timestamp, kind, ...}`，`kind` 目录见 §5.2 | 人、复盘脚本 | ⚠ 建议只读（这是任务时间线） |
| `drops.jsonl` | `MissionRunner(on_drop=…)` → `recorder.drops.append(DropRecord)` | 投放瞬间**原始状态**：位置/速度/姿态（欧拉角+四元数）/风/离地高度/NED 原点/目标点/判据前推位置与预测落点（**数值不四舍五入**） | `tools/fit_ballistics.py`、人 | ⚠ 只读；实测落点应写入 `impacts.jsonl`，勿修改本文件 |
| `video/segment-*.ts`、`segment-*.rap.jsonl`、`segment-*.complete` | PyAV 采集子进程复制压缩流，按连接周期生成分段和随机访问索引 | MPEG-TS 与分段索引、正常封口标记 | `record.replay.ReplayVideoSource`、标定工具 | ⚠ 删除或修改分段会使对应帧无法回读 |
| `frames_index.jsonl` | recorder 帧索引线程 | 业务帧序号、分段和 PTS、随机访问点、尺寸、时间、对齐遥测及标记；`capture = received − lag` | `record.replay.FlightLog`、`vendor/airdrop-calibration/airdrop_calibration/calibrate.py` | ⚠ 只读；损坏尾行会报告并恢复可用前缀 |
| `config_snapshot.json` | `start()` 时立刻写 | `asdict(Config)` 全量（含视频地址、标定文件路径） | 人、审查 | ⚠ 只读（"当时怎么配的"证据） |
| `impacts.jsonl` / `impacts.csv` | **人**（现场量完落点后填） | `index` + 经纬度（`lat_deg`/`lon_deg`/`alt_m`）**或** NED（`north_m`/`east_m`/`down_m`） | `tools/fit_ballistics.py` | ✅ 本来就要手填（模板见 `write_impact_template`） |

### 5.2 `events.jsonl` 的 `kind` 目录

| `kind` | 谁发 | 关键字段 / 含义 |
| --- | --- | --- |
| `state` | `MissionStateMachine` | `from_state`、`to_state`、`reason`、`timestamp`——每次**成功**转移一条 |
| `origin` | `MissionRunner` | `lat_deg`/`lon_deg`/`alt_m`：NED 原点就绪 |
| `targeting` | `MissionRunner` | `reason`（`result`/`timeout`/`no_target`）、`elapsed_s`、`targeting`（`TargetingResult.as_dict()`） |
| `drop_plan` | `MissionRunner` | `DropMissionPlan.as_dict()`：任务项、目标 NED、来源（`target`/`backup`）、飞掠 entry/exit |
| `drop_check` | `ReleaseJudge` | 判据摘要，**按 5Hz 节流**（`SUMMARY_HZ`）：`should_release`、`reason`、二维 `horizontal_error_m`、`along_track_error_m`、`cross_track_error_m`、`prediction_crossed_target`、`impact_ned`、`release_position`… |
| `release` | `ReleaseJudge` | 触发瞬间的完整预测（含 `flight_time_s`、`impact_speed_m_s`） |
| `drop` | `MissionRunner` | 判据给的决策 + `target_ned` + `target_source`（**在发投放指令之前**记） |
| `drop_record` | `MissionRunner` | `DropRecord.as_dict()` 全量（与 `drops.jsonl` 同一份数据，进时间线） |
| `drop_skipped` | `MissionRunner` | `reason="no_judge"`：本架次没接判据，只飞航线 |
| `abort_action` | `MissionRunner` | `action`：`hold`/`rtl`/`none` |
| `error` | 各模块 | `module`、`where`、`message`：命令失败、链路陈旧、记录失败… |
| `mission_upload` | `DroneController` | `count` + `items`（每个任务项的 `as_dict()`：`command`/`command_name`/位置/`frame`/参数） |
| `mission_start` / `hold` / `rtl` / `gripper_release` / `gripper_skipped` | `DroneController` | 每条实际下发的指令（`mission_start` 表示"已复位到第 0 项并启动"；`gripper_release` 带 `instance`；`gripper_skipped` 表示 gripper 被禁用） |
| `mission_confirmed` | `MissionRunner` | `mode='MISSION'`：启动后确认飞控**真的**进了任务模式（`mission_start_timeout_s` 内） |
| `preflight` | `Preflight`（**每项一条**） | `{"check": "detector"/"ocr"/"camera"/"video", "ok": true/false/null, "detail": ...}`；**`ok=null` = 该项被配置关掉（没把关）** |
| `preflight_skipped` | `MissionRunner` | 没注入预检对象时记一条并告警（回放/离线测试档） |
| `airborne` | `MissionRunner` | `source`（`in_air` 或 `altitude`）：按哪个判据说"飞机在空中了" |
| `recon_waiting_operator` | `MissionRunner` | `note`：`recon_upload='operator'`，本包**不上传**侦查航线，等操作手在 QGC 上传并启动 |
| `drop_dry_run` | `DryRunController` | `count`：演练模式下第几次"投放只记日志" |
| `side_check` | `TargetTracker` | 边长法交叉验证超门限的诊断（**默认不剔点**） |
| `image_size_mismatch` | `TargetTracker` | 检测尺寸缺失、格式错误或与标定不符时跳过定位。事件含帧号、拍摄时刻、实际及预期尺寸。 |
| `timesync` | `MavsdkThread` | 链路时间同步状态变迁或周期上报：`synced`、`offset_ns`、`rtt_ns`（启用 `enable_timesync` 且接入 `on_event` 时落盘） |
| `mavsdk_callback_overflow` | `MavsdkThread` | 经 `mavsdk.log_subscribe` 捕获到 C++ 回调队列溢出时限频上报：`count`、`message` |
| `recorder_started` / `recorder_stopped` | `FlightRecorder` | 目录、频率、缓冲容量 / 各类计数 |

### 5.3 `camera_calib.json`（`vendor/airdrop-calibration/airdrop_calibration/calibrate.py` 产出）

| 键 | 来源 | 是否权威 |
| --- | --- | --- |
| `camera_matrix`（3×3）、`dist_coeffs` | 步骤一：棋盘格多视图 `calibrateCamera` | ✅（质量看 `meta.intrinsics.rms_px`） |
| `image_size` | 同上 | ✅ 标定分辨率——换分辨率要用 `CameraModel.scaled()` 换算 |
| `R_bc` | 步骤三：手眼标定 `A X = X B` | ✅ 旋转以标定为准 |
| `t_bc` | **尺量常量**（`vendor/airdrop-calibration/airdrop_calibration/settings.py` 的 `MEASURED_T_BC`） | ✅ 平移以尺量为准；在可用位置子集上由 `cv2.calibrateHandEye` 求得的平移估计只在 `meta.translation_diagnostic` 中供人工对比，不判断位置质量 |
| `telemetry_lag` | 步骤二：画面角速度 × 飞控角速度互相关（用**收到帧的时刻** `received_timestamp` 测） | ✅ 标定后回填 `VideoConfig.telemetry_lag`；它是**绝对对齐量** = 视频链路延时 − 遥测链路延时，与录制时配置的 lag 无关 |
| `meta.intrinsics` | `rms_px`、`views`、`per_view_errors`、`pattern_size`、`square_size_m` | 诊断 |
| `meta.time_offset` | `lag_s`（= 绝对对齐量，同 `telemetry_lag`）、`peak_correlation`、`samples`、`search_s`、`step_s`、`curve`；另加时间轴与互核：`time_base`（恒 `received`）、`lag_baseline_s`（录制时配置的 lag）、`lag_residual_on_capture_axis_s`、`cross_check_ok`、`cross_check_tolerance_s`、`note` | 诊断（相关系数低 → 激励不足，重采；`cross_check_ok=False` → 素材索引里的 lag 与录制配置不一致，只告警，结果仍以 received 轴为准） |
| `meta.extrinsics` | `mode`、`backend`、`method`、`pairs`、`residual_rotation_deg`、`axis_spread_deg`、`t_bc_source`、`methods`、`note` | 旋转诊断 |
| `meta.frame_analysis` | 索引帧数、分析帧数、接收时间范围、内参视图数、位姿数及显式调试上限 | 默认全程覆盖；逐帧解码，仅缓存角点和位姿等紧凑数据 |
| `meta.translation_diagnostic` | 平移估计状态、跳过原因、尺量值、估计值、逐轴差、距离差与残差 | 人工对比；`--no-estimate-translation` 可关闭 |
| `meta.source_dir` | 用了哪个飞行目录 | 追溯 |

文件缺失/损坏时 `load_camera_model()` **不报错**，退回默认外参（`DEFAULT_R_BC` = 绕 z +90°）并 warning
——正式任务必须先标定，否则坐标会系统性偏。

### 5.4 投放试验的输入与输出（`tools/fit_ballistics.py`）

**输入**：`drops.jsonl`（实飞自动写）+ 实测落点（二选一写法）：

```jsonc
// impacts.jsonl —— 经纬度（现场 GPS，推荐）
{"index": 1, "lat_deg": 47.3978, "lon_deg": 8.5456, "alt_m": 500.0, "note": "手持 GPS"}
// 或 NED（相对**该架次**的 NED 原点）
{"index": 1, "north_m": 123.4, "east_m": -56.7}
```

也支持 `impacts.csv`（表头同名）。没有文件时工具**生成待填模板**；行填了一半会**显式报错**。

**输出** `ballistics_fit.json`：

| 键 | 内容 |
| --- | --- |
| `flights` | 每架次账目：`flight`、`drops`、`measured`、`missing`（哪些序号没量）、`impacts`（用了哪个测量文件） |
| `samples` | 每条样本：`label`（`架次#序号`）、`index`、`impact_ned`、`impact_source`（`gps`/`ned`/`record`）、`record`（`DropRecord.as_dict()` 全量） |
| `fit` | `FitResult.as_dict()`：`ok`/`reliable`/`reason`、`parameters`、`sigma`、`correlation`、`condition_number`、`drag_k_per_m`、`drag_area_m2`、`rms_error_m`、`bias_north/east_m`、`per_drop`（每条沿/横分解）、`leave_one_out_*`、`warnings` |

**退出码**：`0` 可信（`ok` 且 `reliable`）／`2` 收敛但不可信或不可辨识／`3` 还没有实测落点（已生成模板）／`1` 配置错误。

### 5.5 `models/` 目录

| 文件 | 用途 | 进 git |
| --- | --- | --- |
| `models/best2.pt` | YOLO 源权重与 PyTorch 备用权重（由使用者自备） | ❌（`*.pt` 忽略） |
| `models/ppocr/PP-OCRv6_det_medium.pth`、`PP-OCRv6_rec_medium.pth` | OCR 源权重与 RapidOCR TORCH 备用权重（det/rec） | ❌（`*.pth`） |
| `models/trt/*.engine`、`*.engine.manifest.json` | 默认 TensorRT FP16 离线引擎及伴随清单（本机由 `build-trt --target all` 构建） | ❌（`models/trt/` 及 `*.engine` 忽略） |
| `models/ppocr/ch_ptocr_mobile_v2.0_cls_mobile.pth` | 方向分类 TORCH 权重（须保持 RapidOCR 的 `ptocr` 拼写，不可改名） | ❌ |
| `models/ppocr/*.txt` | 字符集字典——**入库**：固定识别字符集以保证结果可复现 | ✅ |

取权重：`python -m airdrop.run fetch-models --source-dir <本地素材目录>`。

### 5.6 测试分层与临时目录

测试默认使用 `fast` tier，只收未标记用例，不启动 ffmpeg、WSL、GPU 或飞控。依赖 pytest `tmp_path`、`tmp_path_factory`、`tmpdir`、`tmpdir_factory`、`workdir` 或 `core_checkout` fixture 的测试在收集时自动标记为 `integration`，由 `offline` 层运行；该规则按 fixture 依赖分类，不依据测试文件名。纯配置、数学和受控线程测试仍可留在 `fast`。`offline` 也包含显式标记的跨模块、跨仓或真实子进程测试；`platform` 再加入 `stream`、`network` 与 `wsl`；`all` 还包括 `realdata` 和 `sitl`。fixture 自动标记在 pytest 原生 `-m` 过滤前完成，`-m` 只会进一步筛选当前 tier，不会扩大 tier。覆盖率默认关闭，需要时显式传 `--cov=airdrop --cov-branch`。

测试临时文件统一通过 pytest `tmp_path` 创建，测试结束后由 pytest 清理，不在仓库根目录创建固定工作目录。

MAVSDK 4.x 采用进程内原生 C 绑定，不拉起外部服务进程，也不占用固定本地控制端口；离线 `raw://` 协议测试可零端口运行且互不争抢端口。需要多个客户端共享同一物理串口或 UDP 链路时，应通过 `TelemetryConfig.forward_addresses` 启用 `ForwardingOption.ON` 转发，避免两个进程直接绑定同一本地 UDP 监听端口（如 14540）。

---

## 6. 使用流程

### 6.1 安装与取权重

```bash
uv sync --extra trt                                              # 依赖与 TensorRT 构建/运行支持
./.venv/Scripts/python.exe -m airdrop.run fetch-models --source-dir <本地权重目录>  # 复制源权重进 models/
./.venv/Scripts/python.exe -m airdrop.run build-trt --target all # 在本机离线构建并校验默认 TensorRT 引擎
./.venv/Scripts/python.exe -m pytest --test-tier fast            # 快速回归
```

### 6.2 入口清单：`python -m airdrop.run <子命令>`

主仓命令行解析集中在 `airdrop/run.py`，任务参数和生命周期集中在 `airdrop/runtime/`；不再由多个示例分别装配。默认值取自对应入口模块。总帮助与参数帮助不加载 detector/OCR、视频后端或 MAVSDK；可选工具只在调用时加载。

| 命令 | 职责 |
| --- | --- |
| `python -m airdrop.run mission` | 唯一在线任务入口，`--mode real` 或 `--mode sitl`，同一套阶段参数和状态机 |
| `python -m airdrop.run replay` | 离线回放、识别、定位及可选规划，不上传飞机任务 |
| `python -m airdrop.run qgc-video-test` | 合成 QGC 测试画面并编码发送，不连接飞控或加载模型 |
| `python -m airdrop.run calibrate` | 转发独立标定工具，读取标准飞行目录并输出 `camera_calib.json` |
| `python -m airdrop.run fit-ballistics` | 读取 `drops.jsonl` 与实测落点，输出 `ballistics_fit.json` |
| `python -m airdrop.run fetch-models` | 获取识别模型 |
| `python -m airdrop.run build-trt` | 离线构建并校验 YOLO / PP-OCR TensorRT 引擎（`.engine`）及伴随清单 |
| `python -m airdrop.run make-world` | 转发仿真世界生成工具 |
| `python -m airdrop.run make-vehicle` | 转发机型/相机生成工具 |
| `python -m airdrop.run make-backdrops` | 转发程序化底图工具 |
| `python -m airdrop.run fetch-aerial` | 转发联网航拍底图工具 |
| `python -m airdrop.run preview-world` | 转发世界预览工具 |
| `python -m airdrop.run dump-api` | 自省生成主包接口参考 |
| `python -m airdrop.run check-docs` | 检查手册与主包 API、配置、记录文件和 CLI 的一致性 |

`mission` / `replay` 默认启用合成显示；用 `--no-qgc-video` 关闭，目的主机/端口/封装分别用 `--qgc-host`、`--qgc-port`、`--qgc-transport` 配置。默认使用 GPU 的 `h264_nvenc`，需本机 NVIDIA 编码器支持。画面和编码故障隔离见 [QGC 视频](qgc_video.md)。

`mission` / `replay` 均支持通过 `--backend trt|pytorch` 一键切换默认推理后端，并通过 `--model`、`--ocr-models-dir`、`--ocr-det-model`、`--ocr-rec-model` 与 `--ocr-workers` 进一步覆盖单个路径或工作进程数（显式路径参数优先于 `--backend` 预设；未传入时不覆盖，`replay` 在严格恢复 `config_snapshot.json` 之后再应用显式覆盖）。默认后端使用 `models/trt/*.engine`，引擎或伴随清单缺失、摘要/环境不匹配时直接报错退出，不做静默回退；需回退 PyTorch 时显式传 `--backend pytorch`。

完整选项见各命令 `--help`。运行参数语义、相互约束和生命周期见 [统一运行说明](runtime.md)。工具仓初始化与升级见 [独立工具](tool_repositories.md)。

### 6.3 任务环境与阶段

真实环境与 SITL 的差异只在连接、场景/相机参数和仿真操作手适配；图传、感知、记录器、投放判据与 `MissionRunner` 复用统一装配。

| 参数 | 行为 |
| --- | --- |
| `--mode real|sitl` | 选择真实运行或仿真环境 |
| `--mission-control` / `--no-mission-control` | 是否控制任务；关闭后只运行所选采集/识别/记录组件，不上传、不解锁、不下发 hold/RTL/投弹 |
| `--capture` / `--no-capture` | 是否接收视频；识别开启时必须接收 |
| `--record` / `--no-record` | 是否保存标准飞行目录，与视频采集和识别独立 |
| `--calibration-capture` | 标定采集 profile；要求 real、被动采集、关闭识别并启用记录，四元数姿态流至少 100Hz（不再请求独立欧拉角流），位置请求沿用配置值，telemetry JSONL 记录每次已接纳更新；建议地面手持飞机绕多轴拍固定标靶 |
| `--recognize` / `--no-recognize` | 是否运行检测、OCR 与坐标/目标统计；关闭时不加载对应模型或相机标定 |
| `--drop-stage` / `--no-drop-stage` | 是否在侦查后规划飞掠投放；关闭时处理结束后盘旋完成，不走备用点飞掠 |
| `--real-release` / `--no-real-release` | 是否执行真实挂架动作；默认关闭，仍可执行模拟投放判据与记录，SITL 拒绝实投 |
| `--auto-recon` / `--no-auto-recon` | 是否由程序上传侦查；关闭后只观察操作手任务 |
| `--auto-land` / `--no-auto-land` | 投放阶段后是否自动降落；关闭时规划不含降落项，投放后飞至出口并盘旋完成 |
| `--max-seconds` | 被动采集或运行的时长上限；具体支持范围见入口帮助 |

没有识别结果但启用投放阶段时保留备用点策略；需要只侦查/只采集时应显式关闭投放阶段或任务控制。真实运行不会自动 arm。`DONE` 表示本次程序阶段已完成，需结合事件的完成方式区分盘旋退出与降落任务完成；任务进度不是“飞机已落地”的独立证据。

侦查截止后固定未读帧快照，等待截止前检测/OCR 排空；视频和记录仍可覆盖后续飞行。关闭识别不影响已选中的采集/记录。SITL 参数调整只发生在仿真任务控制路径，原值写前登记，收尾尽力恢复；纯被动模式不改飞控参数。

### 6.4 改配置的三种方式

```python
# ① 改默认值（影响所有入口）：airdrop/config.py 对应字段
# ② 改文件内常量（只影响那一个入口）：示例/工具顶部的"配置（改这里）"区
# ③ 程序化派生（写脚本/测试时推荐）：
from dataclasses import replace
from airdrop import Config

base = Config()
config = Config(
    video=replace(base.video, telemetry_lag=0.18),
    drop=replace(base.drop, radius_m=1.5),
).validated()  # ⚠ 直接构造不会校验，必须调 validated()
```

### 6.5 测试怎么跑

真实素材视频由环境变量 `AIRDROP_REALDATA_VIDEO` 指定。编号与方向用例按 SHA-256 核对素材，再对四个标注帧中的 56 号靶板逐帧验证。视频摘要和像素区域见 `tests/test_perception_realdata.py`。已记录架次的反向诊断由 `AIRDROP_REALDATA_FLIGHT` 指定包含 `telemetry.jsonl` 和 `detections.jsonl` 的目录。缺少输入时对应测试会跳过，完整验收须提供输入并核对执行结果。

SITL 精度用例可通过 `AIRDROP_SITL_MANIFEST` 选择本次仿真生成并按接收链路标定的 manifest；`AIRDROP_SITL_SOURCE_TIME_ALIGNMENT` 默认为 `1`；显式设为 `0` 仅复现旧接收时刻对齐缺陷。manifest 的 `camera.telemetry_lag_s` 与 `vehicle.camera.telemetry_lag_s` 必须一致；CPU/GPU 编码或接收路径改变后重新标定，不能套用另一链路的默认延时。运行前固定标定输入，再用独立航次核对在线目标和留一误差；不能把本航次离线调参的结果代替在线验收。项目和测试仍在 Windows，WSL 只运行仿真及其环境配置。

```bash
./.venv/Scripts/python.exe -m pytest --test-tier fast
./.venv/Scripts/python.exe -m pytest --test-tier offline
./.venv/Scripts/python.exe -m pytest --test-tier platform
./.venv/Scripts/python.exe -m pytest --test-tier all -m realdata
./.venv/Scripts/python.exe -m pytest --test-tier all -m sitl
./.venv/Scripts/python.exe -m pytest --test-tier all --cov=airdrop --cov-branch --cov-report=term-missing:skip-covered
./.venv/Scripts/python.exe -m pytest --test-tier fast -k mission -v
```

⚠ 命令行的 `-m` 是**覆盖** `addopts` 里的默认表达式，不是追加：写 `-m "not stream"` 会把 `realdata` 与 `sitl`
一起放进来（`sitl` 那条要 SITL 真在跑，否则只是白等一轮探活）。

| 测试文件 | 覆盖什么 | 需要硬件/GPU |
| --- | --- | --- |
| `tests/test_config.py` | `Config` 默认值与 `validated()` 取值域（含 `TelemetryConfig` 链路/转发/时间同步字段，非法值必须在启动前抛错） | 否 |
| `tests/test_telemetry.py` | broker 订阅推送、内插/外推、历史节流、`quaternion_to_euler_deg` 单四元数归一化与欧拉角派生（含奇异点与 SLERP 一致性）、`FlightMode(IntEnum)` 与 `TIMESYNC` 诊断不插值、3 条遥测速率下发、`forward_addresses` 转发装配、`log_subscribe` 溢出计数与原生会话释放 | 否 |
| `tests/test_mavsdk_raw_protocol.py` | 基于真实进程内 MAVSDK 原生库与 `raw://` 内存通道的协议集成测试（标 `integration`，在 `offline` 层运行，零端口）：建连/断连重连/快速释放、`MissionRaw` 上传回读与 `start_mission()`、`is_mission_finished()` 边界对照、`MavlinkDirect` 源时标与四元数流自动派生欧拉角、`ForwardingOption.ON` 三方转发与 `log_subscribe` 溢出计数 | 否 |
| `tests/test_alignment.py` | 对齐器 lag 语义、等待上限、外推标记、超时策略 | 否 |
| `tests/test_buffer.py` | 环形缓冲容量/驱逐、复用缓冲区必须拷贝、`AlignmentWriter` 逐帧入库 | 否 |
| `tests/test_runtime_factory.py` | 真实组件装配阶段开关与任务视频 writer 起飞门控 | 否 |
| `tests/test_video.py` | 视频源接口、输入失败与 `stats.dropped` 语义 | 按用例启动视频子进程 |
| `tests/test_recorder.py` | 飞行目录七个文件齐全、帧零重编码、事件/检测/投放写入、幂等启停 | 否（**沙箱里挂 `tmp_path`**） |
| `tests/test_replay.py` | 回放对齐结果与"直接从日志查询"的参考 broker 完全一致 | 否 |
| `tests/test_perception.py` | pipeline 逻辑（假 detector / 假 OCR 池）、去重、编号不被覆盖 | 否 |
| `tests/test_camera_pipeline.py` | 原图与 remap 视线一致性、检测尺寸校验、显式缩放模型与 JSON 尺寸列表 | 否 |
| `tests/test_capture_entry.py` | 标定采集入口正常/中断/视频未就绪/零帧的返回码、摘要、文件与资源清理 | 否 |
| `tests/test_perception_realdata.py` | 真 YOLO + 真 OCR 的外部素材回归（素材不随仓库提供） | ✅ GPU + 素材绝对路径 |
| `tests/test_georef.py` | 相机模型加载/回退、像素→NED、边长法交叉验证（**沙箱里挂 `tmp_path`**） | 否 |
| `vendor/airdrop-calibration/tests/test_calibrate.py` | 标定三步合成链路（含整个 `calibrate()` 的输出契约） | 否 |
| `tests/test_calibration_contract.py` | 标定自有 DTO、飞行 JSONL、坏帧配对、独立导入与相机文件兼容 | 否 |
| `vendor/airdrop-sim/tests/test_simulation_contract.py` | 配置与 SDF/相机文件/manifest 的一致性、默认机型和路径独立性 | 否 |
| `tests/test_sim_integration.py` | manifest → 主仓场景/报告/几何链路、CLI 及非法场景提前拒绝 | 否 |
| `tests/test_targeting.py` | DBSCAN 语义（eps 闭区间、样本权重是绝对权重）、众数、median/max | 否 |
| `tests/test_ballistics.py` | 无阻力/有阻力对照解析解、终端速度、风平移、判据触发/越过目标后的强制投放/锁存 | 否 |
| `tests/test_mission.py` | 状态机、航线规划、主循环（假控制器 + 假时钟，分钟级任务毫秒级跑完）；起飞前自检（真 `Preflight` 的四项检查/装配错误/视频帧数/分辨率核对）与等起飞 | 否 |
| `tests/test_plan.py` | QGC `.plan` 解析与复杂项展开、固定翼降落预检逐条判据、plan↔配置航点二选一 | 否 |
| `tests/test_e2e.py` | 回放驱动全链路：帧 → 感知 → 坐标 → 统计 → 航线（另有 `realdata` 变体） | 否（变体需 GPU） |
| `tests/test_fit.py` | 投放记录读写、反演真值回收、退化/不可辨识必拒、工具现场流程 | 否 |
| `tests/test_examples.py` | 统一运行参数与共享装配的导入、轻量帮助及阶段组合回归 | 否 |
| `tests/test_runtime_factory.py` | real/SITL 入口的真实组件装配、状态机、自检、投放开关与阶段组合 | 否 |
| `tests/test_runtime_session.py` | 组件工厂、被动采集、阶段组合与失败时独立收尾 | 否 |
| `tests/test_runtime_sitl.py` | SITL 真实协调入口的离线 I/O 替身、阶段参数、报告与参数恢复 | 否 |
| `tests/test_qgcvideo_geometry.py` | 原始/去畸变几何往返、姿态/杆臂、无效及出界点 | 否 |
| `tests/test_qgcvideo_observers.py` | 同帧处理观察、零目标、只读快照与异常隔离 | 否 |
| `tests/test_qgcvideo_state.py` | 历史帧、乱序 OCR、编号板、有界观测与阶段切换 | 否 |
| `tests/test_qgcvideo_render.py` | 合成布局、同帧框、标记与输入数组保持 | 否 |
| `tests/test_qgcvideo_publisher.py` | 编码器写阻塞、退出、短写、重启与有界队列 | 否 |
| `tests/test_qgcvideo_stream.py` | 独立 UDP 端口的真实 RTP/MPEG-TS 编解码及晚加入（`stream`） | 本地 ffmpeg/UDP |
| `tests/test_qgcvideo_config.py` | 显示配置合法性与端口约束 | 否 |
| `tests/test_runtime_qgcvideo.py` | 统一入口与回放装配、显示隔离和完整收尾 | 否 |
| `tests/test_mission_transfer.py` | 上传/激活的取消竞态、一次恢复及关闭等待 | 否 |
| `tests/test_sitl_recon.py` | **SITL 侦查精度（可选，标 `sitl`；仅 `--test-tier all -m sitl` 才跑）**：驱动 `airdrop/runtime/sitl.py` 跑完整标准流程，断言状态机 `DONE`、三个编号全识别、任务选中 56、误差与留一验证都 < 2 m；探活用**裸 UDP 听 14540 心跳**（不建 MAVSDK 会话），没在跑就 skip | 否（要 WSL 里已起 PX4 SITL） |
| `tests/test_cli.py` | 集中式入口：子命令注册表（parser + handler）、`--help`/`check-docs` **不加载重库**（干净子进程实测）、参数不合法退出码 2、选项覆盖真的进了 `build_config()` | 否 |
| `tests/test_handbook.py` | 手册 §3 的五个代表性装配示例及文档一致性回归 | 否 |
| `vendor/airdrop-sim/tests/test_world.py` | CUADC 赛区世界：**生成结果 == 入库文件**、目标区在起飞线两端（±200, 0）、天井区内随机摆放且间距 > 20m、五边形环壁（厚 5mm、高 400mm）、**规则里只是示意的东西不许出现**（4m/6m 打击圈、天井箭头）、同区天井同色、贴地标线不共面重叠（防 z-fighting）、两轮靶标摆位（第二轮中位数落在第 3 座）、演练航线对准中位数天井、目标区底色（常见路面色 + 少量纹理）、周边航拍底图（不压跑道/目标区、互不重叠）、底图生成器（可复现/离线校验）、俯视预览图（尺寸/可复现/参数校验）、资产逐级存在、数字板必须是**白底黑字** | 否 |
| `vendor/airdrop-sim/tests/test_sim_scripts.py` | WSL/ext4 临时假构建：资产软链、幂等、启动参数/插件配置、卸载保留日志、拒绝覆盖实体或在 PX4 树内创建运行目录，比较假 PX4 树前后不变 | 否 |

### 6.6 一次真实任务的推荐顺序

1. **标定**：`mission --mode real --no-mission-control --no-recognize --record --calibration-capture` 录素材 → `vendor/airdrop-calibration/airdrop_calibration/calibrate.py` 出 `camera_calib.json`
   → 把 `telemetry_lag` 回填 `VideoConfig`（标定用**收到帧的时刻**测量，输出就是可直接回填的
   绝对对齐量；一步同时解决相机外参与时间差）。
2. **配置**：`RECON_ROUTE`/`BACKUP_POINT` + 降落段——**要么**用操作手在 QGC 里画好的
   `routes/land.plan`（推荐，降落剖面由 QGC 保证），**要么**写 `LANDING_ROUTE` 航点
   （WGS84，高度是**相对起飞点**，且必须满足 §7 第 32 条的降落几何）；再配 `OVERFLY_HEADING_DEG`；
   用 `Config().validated()` 过一遍。
3. **拆桨/演练**：`--no-real-release` 跑 `mission --mode real`，或先在 SITL 跑 `mission --mode sitl`。
4. **投放试验**：飞几次投放 → 量落点填 `impacts.jsonl` → `tools/fit_ballistics.py` →
   只把 `reliable=True` 的那组参数回填 `BallisticsConfig`。
5. **真实释放**：使用`python -m airdrop.run mission --mode real --real-release`并启用挂架配置，确认 PX4 侧 gripper 输出与 `abort_action` 符合空域要求；
   起飞当天的现场次序照 §6.3 的"现场执行顺序"走（链路先就绪 → 连接/原点 → 自检通过 →
   操作手 QGC 上传并启动侦查航线 → 程序自动进 `RECON`）。

## 7. 代码审查速查

### 7.1 不变量与硬规则（违反即 bug，逐条可查）

| # | 规则 | 代码位置 | 违反的后果 |
| --- | --- | --- | --- |
| 1 | 会话结束必须按序确定性清理：清就绪标记 → **锁外**退订全部 C++ 订阅句柄 → 停止 `MissionSync` → 等待 `OperationGate` 排空在途调用 → `mavsdk.destroy()` → `broker.reset()`，最后释放日志桥接 | `telemetry/mavsdk_thread.py` 的 `stop()` / `_run_session()` | 锁内调用 C++ `unsubscribe_*` 会与正在执行的回调互锁；未排空或未 `destroy()` 会残留原生会话并占住底层 UDP/串口连接；先 reset 后 destroy 可能被在途异步回调写回旧会话数据，污染重连窗口内的对齐结果 |
| 2 | 历史按时间查询用 `bisect(key=attrgetter("timestamp"))` 直接探 deque | `telemetry/broker.py` | 避免每次查询重建整张时间戳列表（保持 `O(log n)` 查找） |
| 3 | 留存（`add_sink` 逐帧）与实时（`read()`/`latest()`）是两条路 | `video/source.py`、`video/buffer.py` | 用 `read()` 送入推理＝把丢帧引回来 |
| 4 | 跨帧持有画面必须 copy | `video/source.py` 的 `VideoFrame.copy()`、`video/buffer.py` | 跨帧持有图像时要按接口约定复制，避免复用缓存导致图像变化 |
| 5 | 取遥测用 `frame.capture_timestamp`（= 收到时间 − `telemetry_lag`） | `video/source.py`、`video/align.py` | 目标坐标顺航迹偏一个链路延时（10 m/s → 1.5 m） |
| 6 | 快照是"最新可用值合并"，字段间无严格时间同步 | `telemetry/models.py`、`broker.py` | 误以为同一瞬间 → 解算误差归因错 |
| 7 | 去畸变只做一次（检测器 remap 过，georef 就不能再纠正） | `perception/detector.py` → `Detection.extra["undistorted"]` → `mission/targets.py` | 双重纠正，坐标系统性偏 |
| 8 | `Detection.code` 只由 `_emit(set_code=True)` 覆盖 | `perception/pipeline.py` | `cls12` 的类别编号被 OCR 路径清成 None |
| 9 | 缺失的姿态/位置**不猜**（计入 `attitude_missing`/`no_fix` 后跳过） | `mission/targets.py` | 用半个姿态解算出貌似合理的错坐标 |
| 10 | `ReleaseDecision.delay_s` 必须跟着决策走 | `ballistics/release.py`、`mission/runner.py` | 投放记录写错前推量，反演把延迟误差算到 Cd 头上 |
| 11 | 一次投放即锁存（`_released`） | `ballistics/release.py` | 重复投弹 |
| 12 | 判据失败**不编落点**（`ok=False` + `reason`） | `ballistics/model.py` | 用无意义预测触发投放 |
| 13 | 风取不到返回 `None`（≠ 零风），降级只记一次日志 | `ballistics/model.py`、`release.py` | 20Hz 每拍刷日志，或把"没有风估计"当"确实无风" |
| 14 | 质量是**称出来的输入**，不进反演；识别量是 `κ = Cd·A/m` | `ballistics/fit.py`、`docs/ballistics_fit.md` | 拟合出一组"看起来合理"的 Cd/质量分解 |
| 15 | `Cd` 与迎风面积只能固定一个（只以乘积可辨识） | `ballistics/fit.py` 的 `_DEGENERATE_PAIR` | 无穷多解 |
| 16 | 条件数超限 / 欠定 / 常数偏差 → 拒绝或单列，不硬给结论 | `ballistics/fit.py`、`tools/fit_ballistics.py` | 用户照抄不可信的参数 |
| 17 | 投放记录写盘失败**不改变任务状态**（弹已经出去了） | `mission/runner.py` 的 `_record_drop` | 因为磁盘满把任务判失败 |
| 18 | 命令失败 → `ABORT`；查询失败 → 只记一次日志继续（由超时兜底） | `mission/runner.py` 的 `_command`/`_query`/`_fail` | 20 Hz 反复记录同一条日志；或该失败时不失败 |
| 19 | 任务进度是**飞控侧状态**，"已飞完"的陈旧读数不算数（先见 False 再认 True） | `mission/runner.py` 的 `MissionMonitor` | 刚起飞就以为飞完了 |
| 20 | 降落项是**一项** `NAV_LAND`（`MissionItem.land`），且紧前一项必须高于落点 | `mission/planner.py`、`mission/items.py` | 拆成两项或被 PX4 判"进场点不在落点之上" ⇒ 整条任务被拒 |
| 21 | 未指定 = `NaN`（`UNSET`），**0 是有意义的值** | `mission/items.py` | 用 0 冒充"不指定"，飞控生成多余行为（接受半径 0 = 用 `NAV_ACC_RAD`） |
| 22 | 航点高度是**相对起飞点**；备用点换算 NED 时海拔 = 原点海拔 + 相对高度 | `mission/planner.py` | 几百米高度差 → 厘米级水平偏差 |
| 23 | 链路看门狗 `telemetry_stale_s`（默认 5s）与对齐的 1s 分开 | `mission/runner.py` 的 `_link_ok` | 单帧同步不上把整条任务判失败 |
| 24 | `ABORT` 只下**一条**安全动作 | `mission/runner.py` 的 `_do_abort_action` | 与飞控 failsafe 冲突 |
| 25 | 状态在**某一拍结束时**进入 | `mission/runner.py`、`mission/states.py` | 测试断言写成"进了状态就已经调用过" |
| 26 | `DroneController` 不在导入期读 `config` | `telemetry/controller.py`（装配走 `from_config`） | `config → video.source → telemetry` 成环 |
| 27 | 事件写入失败绝不影响控制流 | `mission/states.py` 的 `emit_event` | recorder 关闭后抛 RuntimeError 使状态机崩溃 |
| 28 | 检测权重须匹配所选模式（单类权重仅用于 `ocr` 模式，`cls12` 须配备 12 类权重） | `config.py`、`docs/perception_ocr.md` | 权重与模式不匹配导致零检出或编号恒为 1 |
| 29 | 转正形态门限采用等边三角形顶角 `60°±15°` | `perception/cropproc.py` 的 `HOUSE_APEX_ANGLE_DEG/TOL` | 随意放宽或修改门限会导致编号底板误判为五边形并错转正 |
| 30 | 方向判别器仅作诊断提示，不作为正式识别裁判 | `perception/cropproc.py`、`docs/perception_ocr.md` | 小目标或低清文本行可能触发误判，不能直接替代几何转正 |
| 31 | 任务项上传与启动一律走 **`mission_raw`**（不再实例化 `Mission` 插件），不用 `vehicle_action` 翻译 | `mission/items.py`、`telemetry/controller.py` 的 `to_raw_item`/`_upload`/`_start` | `vehicle_action=LAND` 被拆成"同坐标航点 + `NAV_LAND`"⇒ PX4 固定翼拒**整条任务**，而 `start_mission()` 仍回成功 |
| 32 | 降落段必须过 `check_fixed_wing_landing`：紧前一项**严格高于**落点，且下滑角 ≤ `tan(FW_LND_ANG+0.1°)` | `mission/plan_file.py`、`mission/planner.py` | 上传后被飞控整条拒掉（`No valid mission available, loitering`），飞机原地盘旋 |
| 33 | 上传启动后**必须确认**飞控真进了 `MISSION`（`mission_start_timeout_s`） | `mission/runner.py` 的 `_confirm_started`、`telemetry/controller.py` 的 `in_mission_mode` | 仅凭命令返回成功误判为已启动，导致持续空等至状态超时 |
| 34 | 完成判定沿用 `MissionSync` 的代数隔离与非终态先见门控，读快照 `mission_current >= mission_total` | `telemetry/controller.py` 的 `mission_finished`、`telemetry/_mission_sync.py` 的 `MissionSync` | 改用 `MissionRaw.is_mission_finished()` 在操作手经 QGC 上传航线（未下载前）恒报 `total=0`/`False`，且无法隔离上一条任务的陈旧终态 |
| 35 | 启动前**先 `mission_raw.set_current_mission_item(0)`** 再调用 `mission_raw.start_mission()` | `telemetry/controller.py` 的 `start_mission` | 同 CRC 的任务再启动时飞控不清"已飞完"锁存 ⇒ 停在 `HOLD` |
| 36 | 每条腿的航线来源**二选一**（waypoint 配置 / QGC `.plan`），同时给两个直接报错 | `config.py` 的 `validated`、`mission/planner.py` | 飞的可能不是你以为的那条航线 |
| 37 | `.plan` 复杂项按 QGC 的展开逻辑在本地展开；不支持的复杂项**显式报错** | `mission/plan_file.py` | 猜着展开 ⇒ 上传一条 QGC 里根本没画过的航线 |
| 38 | 遥测回调直接运行在 MAVSDK C++ 回调线程上，只允许执行微秒级内存更新（`TelemetryBroker` / 有界内存队列），严禁磁盘 I/O 或阻塞操作，且须接入 `mavsdk.log_subscribe` 监测回调溢出 | `telemetry/mavsdk_thread.py`、`telemetry/_sdk_logging.py` | 阻塞回调会填满 C++ 回调队列触发 `User callback queue overflown`，静默丢弃高频姿态或位置更新 |
| 39 | 正式流程 `INIT → PREFLIGHT → WAIT_AIRBORNE → RECON`：先自检（载入模型 + 视频自检），再等"在空中"，最后才进侦查；等待起飞的检查有**临时放行开关** `MissionConfig.require_airborne`（默认 `True`），置 `False`（**只给地面演练/离线测试**）时该检查立即放行，且**必须留痕**——记 `airborne_skipped` 事件（带 `reason`）+ WARNING 日志，绝不静默通过 | `mission/runner.py` 的 `_tick_preflight`/`_tick_airborne`、`config.py` 的 `MissionConfig.require_airborne`、`airdrop/preflight.py` | 在停机坪上就进侦查：PX4 会在地面"追"第一个航点，或因任务不可行直接盘旋；演练则相反——飞不飞都空等到 `airborne_timeout_s`（1800s）才失败 |
| 40 | 侦查航线**默认由操作手在 QGC 上传并启动**（`MissionConfig.recon_upload='operator'`）；`'auto'` 只用于自动测试 | `config.py` 的 `RECON_UPLOAD_MODES`、`runner._begin_recon` | 自动上传会覆盖操作手刚画好的航线 |
| 41 | 自检**关掉 ≠ 通过**：关掉的项记 `preflight` 事件（`ok=null`）；**开着却没注入回调 = 装配错误**，直接判失败 | `airdrop/preflight.py` 的 `PreflightCheck.skipped` / `PreflightError` | 把"漏了装配"当成"检查通过"，正式任务带着没自检的系统起飞 |
| 42 | OCR 请求经磁盘 `ocr_spool/` 持久化、进程间队列有界回压，检测结果队列无界不丢弃；积压仅告警（`ocr_queue_size` 与结果队列 2000 条阈值） | `perception/ocr_worker.py` 的 `submit`/`_warn_if_backlogged`、`perception/pipeline.py` 的 `_emit`/`_collect_remaining` | 丢弃送检请求或识别结果会漏掉仅短时清晰的目标编号 |
| 43 | 弹道密度以**真实海拔**为基准：`ground_altitude_m` 来自 GPS 原点/地面点（反演取记录 `origin.alt_m − ground_z`）；关闭 ISA 也在投放海拔算一次常密度 | `ballistics/model.py` 的 `predict_impact`、`mission/runner.py` 的 `_ground_altitude`、`ballistics/drops.py` 的 `predict_record_impact` | 把地面当海平面：1500 m 站点高估密度 ~16% ⇒ 高估阻力、预测落点偏近；反演参数迁移到别的海拔也会错 |

### 7.2 失败语义一览（"到底怎么算失败"）

| 调用 | 成功 | 失败表现 |
| --- | --- | --- |
| `DroneController.upload_mission/start_mission/hold/rtl` | 返回 `None` / 条数 | **抛** `ControllerError`（未连接、被拒、超时）；上传后**回读不一致**也抛 |
| `DroneController.gripper_release()` | `True`（指令已发出） | `False` = "读到了、但确实没投"（未启用/被拒）；异常仍抛 `ControllerError` |
| `DroneController.mission_finished()` / `in_mission_mode()` | `True`/`False` | 抛 `ControllerError`（进度/模式流还没数据；调用方按"查询失败只记一次"处理） |
| `DroneController.request_origin()` | `NedOrigin` | `None` = 原点**尚未就绪**（不是错误） |
| `load_plan(path)` | `QgcPlan` | 抛 `PlanError`（读不了 / 不是 QGC plan / `SimpleItem` 之外的复杂项 / 参数不全） |
| `build_drop_mission(...)` | `DropMissionPlan` | 抛 `PlanningError`（缺 NED 原点 / 降落段为空 / 降落几何不合格 / 目标与备用点都没有） |
| `MissionRunner` 的启动确认 | 记 `mission_confirmed` | `ABORT('mission_not_started')`（模式迟迟不进 `MISSION`）；模式流不可用时保持未确认，截止后失败 |
| `BallisticsModel.predict_impact()` | `Impact(ok=True, ned=…)` | `ok=False` + `reason`（`below_ground`/`timeout`），`ned=None` |
| `ReleaseJudge.update()` | `ReleaseDecision`（`should_release` 真/假） | 状态不足时 `reason="unknown_position"`；预测不出时 `no_prediction:*` |
| `fit_ballistics()` | `FitResult(ok=True, …)` | `ok=False` + `reason`（无样本/退化/欠定/不可辨识/初值越界） |
| `targeting.analyze()` | `TargetingResult`（`ok=False` 表示没选出唯一结果） | 不抛异常（空输入 → 空结果） |
| `pixel_to_ned()` | `GroundIntersection(ok=True)` | `ok=False` + `reason`（视线朝上/与地面夹角过小），`ned=None` |
| `FrameTelemetryAligner.align()` | `AlignedSample`（带 `extrapolated`/`offset` 标记） | `None` = 该帧丢弃（超 `max_wait` / 超 `max_extrapolation`），计入 `AlignStats` |
| `MavsdkThread.connect()` | `DroneSession`（已连接会话） | 抛异常（超时/连不上）；`connected` 属性可用于轮询 |
| `load_camera_model()` | `CameraModel`（`is_calibrated()` 区分来源） | **不抛**：退回默认模型 + warning |
| `Hm30VideoSource.start()` / `read()` | `self` / `VideoFrame` | 地址错 → `stats.last_error` + error 级日志；`read()` 超时返回 `None` |

### 7.3 协议与注入点（离线可测性的来源）

| 协议 / 注入参数 | 定义处 | 测试替身 |
| --- | --- | --- |
| `MissionController`（Protocol） | `telemetry/controller.py` | `tests/test_mission.py::FakeController`、`TimedController` |
| `ReleaseJudgeLike`（Protocol） | `mission/runner.py` | `FakeJudge`（按脚本给决策） |
| `target_result` / `target_busy`（回调） | `MissionRunner.__init__` | lambda 返回构造好的 `TargetingResult` |
| `DetectionReader`-类协议 `PerceptionConfigLike` | `perception/pipeline.py` | `PerceptionWorker(detector=…, pool=…)` 直接注入假对象 |
| `clock` / `sleep` | `MissionRunner`、`DroneController` | `FakeClock`（分钟级任务毫秒级跑完） |
| `on_event`（`(kind, data)`） | 几乎所有模块 | 收集到 list 里断言 |
| `on_drop`（`(DropRecord)`） | `MissionRunner` | 收集到 list 里断言 |
| `broker` / `buffer`（构造注入） | `FlightRecorder.start()`、`ReplayVideoSource` | 真 broker/缓冲 + 手写素材 |

### 7.4 常见扩展点：改哪几处

| 想做的事 | 要动的地方 |
| --- | --- |
| 换检测模型 | `PerceptionConfig.model_path/device/imgsz/conf_threshold`（权重放 `models/`，跑 `tools/fetch_models.py`） |
| 新增一种目标形态（非五边形） | `perception/cropproc.py` 的掩码与形态判据 + `docs/perception_ocr.md` 的实测流程（**先量分布再定门限**） |
| 加一个任务状态 | `mission/states.py` 的 `MissionState` + `TRANSITIONS` + `runner.py` 的 `update()` 分派与 `_tick_*` + `tests/test_mission.py` 的状态机用例 |
| 换投放机构（非 MAVSDK gripper） | 实现 `MissionController.gripper_release()`（或包一层，参考 `DryRunController`） |
| 换弹道模型（加升力/风场） | `ballistics/model.py` 的 `_acceleration`/`predict_impact`（保持 `Impact` 契约），反演侧 `ballistics/fit.py` 自动跟着走 |
| 新增一个可拟合参数 | `ballistics/fit.py` 的 `FIT_PARAMETERS` + `bounds_for`/`initial_for`/`with_parameters` + `tools/fit_ballistics.py` 的开关与报告（**先想清楚它跟已有参数是否退化**） |
| 换坐标解算（比如带高程图） | `georef/project.py`（`pixel_to_ned` 的 `ground_z` 来源）与 `GroundConfig` |
| 新增一个离线工具 | 放 `tools/`，写成**纯库模块**：常量 = 默认值、`build_config(**覆盖)`、`main(**kwargs)` 返回退出码（**不要自己 import argparse**），再到 `airdrop/run.py` 的 `SUBCOMMANDS` 注册一个子命令（`--help` 不许加载重库，重依赖放函数体内）；`tests/test_cli.py` 会校验注册表与帮助信息 |
| 新增运行能力 | 优先扩展 `airdrop/runtime/` 的阶段参数或组件工厂，保留真实入口生命周期测试，不新增并行任务脚本 |

### 7.5 审查清单（照抄即可用）

- [ ] 新增/修改的公开 API 是否进了 `__all__` 与顶层 `airdrop/__init__.py`？跑 `tools/check_docs.py` 看文档是否跟着更新。
- [ ] 有没有在业务代码里硬编码数值（应进 `config.py`）？
- [ ] 新增参数有没有进 `Config.validated()` 的取值域检查？
- [ ] 失败路径是否**显式**（抛错 / `ok=False` / `None` 三选一，并在 docstring 写明）？
- [ ] 是否碰了 §7.1 中的行为约束？若有变化，更新对应源码说明、测试与相关专题文档。
- [ ] 碰了任务项 / 航线来源 / 启动与完成判定（§7 第 31–35 条）时，除了离线用例，**跑一次 SITL 演练**（`mission --mode sitl`）——这四条都是"离线测不出来、真飞控才暴露"的。
- [ ] 回归用例加了吗（`tests/` 是回归落点）？跑过 `pytest --test-tier fast` 或对应 tier 吗？
- [ ] 相关文档是否同步：`README.md`（怎么用）、本手册（目录/参数/产物）及任务涉及的专题文档？

---

## 8. 常见问题与排障

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| pytest 报 `PermissionError` | 可能受临时目录、进程或 socket 权限影响 | 按现场错误逐项确认权限原因，使用可写临时目录或正常权限环境复验；未复验的失败不能忽略 |
| 图传一帧都没有，`stats.last_error` 有采集错误 | 地址、网络或输入参数不对（HM30 网段 `192.168.144.0/24`） | 检查地址与错误，确认流有可解码关键帧；程序不探测地址 |
| 断了流仍在读旧画面 / `read()` 阻塞不返回 | 链路超时或消费者没有等待新帧 | 检查 `read_timeout`、进程状态及重连；详见 `docs/video_hm30_ffmpeg.md` |
| 新会话连不上飞控或本地 UDP 监听端口绑定失败 | 上一次会话未调用 `stop()` 释放连接，或另一程序（如 QGC）已占住同一本地 UDP 端口（如 14540） | 确保退出路径调用 `MavsdkThread.stop()`（内部调用 `mavsdk.destroy()` 同步释放端口）；需要与 QGC 共享链路时配置 `TelemetryConfig.forward_addresses`（启用 `ForwardingOption.ON`）而非重复绑定同一端口 |
| TORCH OCR 报 CUDA 不可用，退回 CPU | CUDA 驱动或 PyTorch CUDA 运行库未就绪 | 核对 `torch.cuda.is_available()` 与 `OcrEngine._report_cls_device()` 日志 |
| OCR 读出倒置编号（如 `56` 读成 `95`） | 几何转正差 180°（形态门限被绕过） | 保持 `60°±15°` 顶角形态判据与 `house_ok` 优先策略；调整门限前须基于目标样本重新验证（见 `docs/perception_ocr.md`） |
| 单帧编号错（如 `01`） | OCR 单帧误读 | 由 `targeting` 的**类内众数**兜底；多帧观测足够时自动纠正 |
| `drops.jsonl` 是空的 | 本次没有实际投放（判据没触发/未接判据 `no_judge`/投放被拒） | 看 `events.jsonl` 的 `drop_skipped`/`error`/`abort_action` |
| 反演报"参数不可辨识（条件数 …）" | 同高同速投放 → Cd 与释放延迟分不开 | 拉开各次投放的速度/高度；或先只拟合 Cd；有风反而更容易分离（`docs/ballistics_fit.md`） |
| 反演报"参数退化" | 同时勾了 Cd 与迎风面积（只以乘积可辨识） | 固定一个 |
| 反演 `reliable=False` | 自由度不足 / 顶到边界 / 常数偏差大 | 看 `warnings`；若提示常数偏差，先核对目标点与测量点坐标，**别调参** |
| 任务进 `ABORT` 后飞机没有动作 | `abort_action="none"`，或链路断了指令发不出去 | 看 `events.jsonl` 的 `abort_action`；链路断时交给飞控 failsafe |
| 刚起飞就以为任务飞完 | 任务进度是飞控侧状态，新任务刚上传时仍可能是上一条的"已飞完" | 已由 `MissionMonitor`（先见 False 再认 True）挡住；若自写循环要照做 |
| 任务"上传成功"飞机却原地盘旋 | 降落剖面被 PX4 可行性检查拒了整条任务（`mission_result.valid=0` ⇒ `No valid mission available, loitering`），而 `start_mission()` 仍回成功 | 看 ulog 的 `mission_feasibility_checker` 消息；本地先跑 `check_fixed_wing_landing`；降落段优先用 QGC `.plan`（§7 第 31/32 条） |
| 状态机停在 `RECON`，进度显示已到末项 | 绕过 `MissionSync` 直接读取 `MissionRaw.is_mission_finished()`（操作手上传且未下载前恒为 `False`），或未观察到非终态进度被门控拦截 | 保持经 `DroneController.mission_finished()` 读取 `MissionSync` 维护的快照 `mission_current`/`mission_total`，并核对 `flight.log` 中的任务回读与进度日志（§7 第 34 条） |
| 启动后飞机停在 `HOLD` 不进任务 | 新任务与上一条**内容相同**（同一 CRC）时，飞控不清"已飞完"锁存 | `start_mission()` 已先调用 `mission_raw.set_current_mission_item(0)` 再调用 `mission_raw.start_mission()`；用 `in_mission_mode()` 确认（§7 第 33/35 条） |
| QGC 里"任务没在进行" | QGC 的活动任务视图按**它自己上传/下载**的任务同步，raw 上传的它不认 | 以 `events.jsonl` 的 `state`/`mission_confirmed` 与遥测 `mission_current` 为准；需要 QGC 显示就先在 QGC 里 download 一次 |
| `events.jsonl` 出现 `mavsdk_callback_overflow` 或 `callback_overflow_count > 0` | 订阅回调阻塞或高频流叠加填满 MAVSDK C++ 回调队列，可能丢弃遥测样本 | 检查订阅回调是否存在阻塞/I/O 操作，核对遥测速率配置与系统负载；标定采集出现溢出时须降载重采（§7 第 38 条） |
| `timesync_synced` 持续为 `false`/`null`，或 `timesync_rtt_ns` 异常偏高/抖动剧烈 | 未启用 `TelemetryConfig.enable_timesync`、飞控未响应 `TIMESYNC`，或数传链路丢包/拥塞 | 核对 `enable_timesync=True` 与底层链路吞吐；排查是否与外部地面站并发引发拥塞；RTT 异常片段不得用于时间延迟标定 |
| 目标坐标整体偏一段距离 | 没标定（默认外参）、或 `telemetry_lag` 是旧值 | 跑标定并把 `telemetry_lag` 回填；核对 `camera_calib.json` 的 `R_bc`/`t_bc` |
| `models/trt/*.engine` 或 `.engine.manifest.json` 缺失 / 摘要或运行环境不匹配 | 未在本机离线构建引擎，或切换了 GPU/TensorRT 版本 | 运行 `./.venv/Scripts/python.exe -m airdrop.run build-trt --target all` 构建本机引擎，或显式传 `--backend pytorch` 使用 PyTorch 备用后端（系统不做静默回退） |
| `models/best2.pt` 找不到 | 没取权重 | `python -m airdrop.run fetch-models`（`--source-dir` 可覆盖文件内常量） |
| `统一真实运行入口` 起不来 | 缺 `camera_calib.json`/航线为空/RTSP 地址不对 | 看 `flight.log`；`Config().validated()` 会提前挡掉取值域错误 |
| 状态机停在 `INIT` | 没等到遥测位置或 NED 原点（`INIT` 本身不上传任何任务） | 看 `flight.log`；`init_max_s` 超时会 `ABORT(init_no_telemetry` / `init_no_origin)` |
| 状态机停在 `PREFLIGHT` | 模型载入无响应/抛异常，或视频自检没等到足够的帧 | 看 `preflight` 事件与 `flight.log`：任一项失败 → `ABORT(preflight_failed:<check>)`；超 `preflight.max_s` → `preflight_timeout`；没有相机就把 `PreflightConfig.check_video` 关掉 |
| 状态机停在 `WAIT_AIRBORNE` | 飞控没报 `in_air`，相对高度也没超过 `airborne_alt_m` | 这是**正常**的等起飞；`airborne_timeout_s`（默认 1800s）超时会 `ABORT(airborne_timeout)`；核对 `in_air` 可选流是否就绪 |
| `preflight` 事件里某项 `ok=null` | 该项在 `PreflightConfig` 里被关掉了——**"没把关"不等于"通过"** | 正式任务前打开它并注入对应 `model_loaders`；若是 `preflight_skipped`，说明整个自检对象都没注入（离线/演练档） |
| 侦查段一直不开始（`RECON` 里空等） | `recon_upload='operator'` 时本包**不上传**，要操作手在 QGC 上传并启动 | 让操作手在 QGC 里上传并 start；或自动测试档设 `recon_upload='auto'` |
| `Config(...)` 构造后参数没生效 | 忘了 `.validated()` / 派生时漏了某一层 | 用 `dataclasses.replace` 逐层派生，最后 `.validated()` |

---

## 9. 已知边界与维护约定

### 9.1 已知边界与未验证项

| 项 | 现状 |
| --- | --- |
| 弹道参数 | 质量 0.365 kg 是**称重占位值**（要实测填入）；`drag_coefficient=0.6`、`cross_area_m2=0.004` 是 350ml 水瓶估计；**反演工具就绪但尚无真实投放数据验证** |
| 飞掠段长/高度/航向 | `leg_length_m=200`、`altitude_m=20` 待实验验证 |
| 相机标定 | 只在合成链路上验证过；真实素材复测与 `telemetry_lag` 实测值待一次真实采集 |
| SITL 演练 | 旧演练使用合成目标，未覆盖真实感知或实机投放精度；历史单次结果不代表当前完整链路已验收 |
| `.plan` 航线 | 解析回归使用 `tests/test_plan.py` 中生成的合成任务；实际航线由操作手在 QGC 提供，不随仓库分发。复杂项仅支持 `fwLandingPattern` |
| 生成航点的接受半径 | `DEFAULT_WAYPOINT_ACCEPTANCE_M = 3.0` 对固定翼偏紧——SITL 里出现过飞机绕着末航点转、迟迟不"到点"（进度停在 `current=2/total=3`）；QGC `.plan` 的航点自带 `param2`，不受这条影响。真机前建议按机型确认 `NAV_ACC_RAD` 与此值 |
| `cls12` 模式 | 无 12 类权重（`best2.pt` 单类）→ 编号恒为 1，代码路径可跑但无实际意义 |
| 方向分类交叉验证（**诊断用，默认关**，不参与识别） | 旧样本出现过误报，不能据此保证其他素材上的判定可靠性 |
| PX4 侧配置 | gripper 输出、起飞项航点动作、任务结束后是否 RTL 都不在本包范围内 |
| 仿真世界 | 已提供世界、下视相机与主仓感知接入，布局可由seed复现；仿真与历史验收不能保证当前版本真机精度，现场相机、网络和挂架仍需验证 |
| 工程设施 | 无 CI（pytest/ruff/pyright 在本地运行）；覆盖率以当前测试报告为准；沙箱权限问题须与代码失败分别核实 |
| 声明但尚未接入的参数 | 见 §4.18 的表（`lag_warn_frames`/相机 `undistort`/`flat`+经纬度/记录 `video`/`event_eval_hz`） |

### 9.2 数据与结果的可复现性

- **权重不进 git**：拿权重后配 `config_snapshot.json` 才知道当时用的是什么；`models/ppocr/*.txt` 字典入库，
  正是为了让 rec 的字符集固定。
- **启用记录时，飞行目录保留数据**：`config_snapshot.json`、`telemetry.jsonl`、`video/` 和 `frames_index.jsonl`，
  配合 `ReplayVideoSource` 可离线重跑同一条链路；改动算法后**先跑 `python -m airdrop.run replay` 对比**
  再考虑实飞。
- **投放试验的结论是可追溯的**：`ballistics_fit.json` 里同时留着原始 `record` 与 `impact_ned`、
  以及用了哪次实测（`impact_source`）。

### 9.3 本文档的维护

本文档的**签名与默认值来自机器自省**，不靠手抄：

```bash
# 生成/刷新接口清单（写入 docs/api_reference.md，供人工比对）
./.venv/Scripts/python.exe -m tools.dump_api

# 核验本文档与代码是否一致（参数齐全 / `airdrop.*` 引用可解析 / 产物文件名齐全 / 无编造参数名）
./.venv/Scripts/python.exe -m tools.check_docs
```

改动代码后：① 跑 `tools.check_docs`；② 参数变了同步 §4；③ 新增产物/字段同步 §5；
④ 行为约束变了同步 §7 与相关源码说明；⑤ 边界变了同步 §9.1 与 `README.md` 的"已知边界与风险"。



## 独立工具与检查范围

工具代码和资产仅保存在两个 Git 子模块，详见 [初始化与升级](tool_repositories.md)。主仓 `check-docs` 只核对主包 API、配置、记录文件和主 CLI（含兼容转发）；工具 API、算法、资产与 CLI 的契约由各子仓测试负责。跨仓文件契约保留在 `tests/test_calibration_contract.py`、`tests/test_sim_integration.py`，缺少工具时显式跳过。

`tests/test_tool_repositories.py` 验证缺失子模块时的主仓导入/帮助及兼容转发；子模块 gitlink 与 `.gitmodules` 不参与发布工具的平面文件同步。

## 10. 性能诊断与文档检查

`python -m airdrop.run benchmark-perception --images-dir input/frames --out output/detector.json` 在同一图像样本上分别计时读取、解码、去畸变、predict和完整检测；`--calib`提供匹配标定，`--threads`设置主进程OpenCV线程数。它只测单检测器，不代表完整任务吞吐。

`python -m airdrop.run qgc-video-benchmark --out output/rtp.json` 用本地动态端口比较正常和慢合成时的RTP到达时间、媒体时间与序列缺口，不加载模型或飞控。两个工具拒绝覆盖已有输出，方法和限制见[性能诊断](performance.md)。实现位于`tools/benchmark_perception.py`、`tools/qgc_video_benchmark.py`，共享统计位于`tools/performance.py`；`tests/test_diagnostics.py`覆盖统计、参数、输出保护与异常清理。

`check-docs`同时核验手册字段/API/入口及产物名称，并按三仓Git索引检查Markdown内部链接、私有路径与过期命名。生成文件的结构用文字或代码块描述，不链接未入库的本地输出。文档和注释的职责约定见[AGENTS.md](../AGENTS.md)。
