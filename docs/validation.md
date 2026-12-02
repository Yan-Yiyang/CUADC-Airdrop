# 待完成的工程验证

以下项目描述仍需完成的验证条件，不代表当前版本已经通过实机或飞行验收。基本性能和视频诊断方法见[性能度量](performance.md)，运行生命周期见[运行说明](runtime.md)。

定位精度、聚类比较、姿态与时间轴的可复用诊断方法见[定位诊断](simulation_world.md#定位误差与时间对齐诊断)。已退役的本地原始验证数据不再作为可直接重跑的输入；后续验收重新采集，不以方法文档替代场景验证。

## 入口与依赖

- 补足真实入口的生命周期与外部资源替身接缝，验证业务调用链和失败收尾；仅验证替身不能证明业务覆盖。
- 已迁移至 MAVSDK 4.x 进程内原生同步/回调架构并移除 `asyncio`、`mavsdk_server` 子进程及 gRPC 链路；离线 `raw://` 协议回归不替代真实飞控验收，仍须在 SITL 与实机环境验证长时连接稳定性、断连重连、错误分类、超时门控收尾、`mavsdk.destroy()` 端口释放，以及高负载下 `events.jsonl` 无 `mavsdk_callback_overflow` 告警。
- 已将手眼求解与平移对比诊断切换至 `cv2.calibrateHandEye`（默认 `CALIB_HAND_EYE_PARK`，要求 `opencv-python>=5.1.0.95`）并通过合成几何与含噪回归；仍须在真实地面标定采集素材上复验内外参、延迟与各可分离方法的残差一致性。

## 视频与回放

- 已确认 bug：按合并快照接收/组装时刻拼接异步遥测会错配位置与姿态。正式默认使用字段源时标；关闭 `source_time_alignment` 仅用于缺陷复现。标定与在线须使用同一个四元数接收参照，方法见[标定时间轴](calibration_opencv.md#延迟参照与已确认缺陷)。
- 移除 `mavsdk_server` 与 gRPC 排队路径后，遥测接收链路时延已发生变化，旧架构下测得的 `telemetry_lag` 不可直接沿用；须在目标机载链路下重新采集并标定 `telemetry_lag`，同时在正式任务速率及视频、显示与识别完整负载下独立复验接收频率、抖动与 `timesync_rtt_ns` / `timesync_offset_ns` 链路质量。

- 持续验证墙钟/VFR 发布在慢合成与邮箱覆盖条件下的 RTP 媒体时间、重复时间戳、帧数、容器时长及编码器重启；长时钟跳变、跨编码器和外部网络仍需独立覆盖。
- 验证 EOF 排空末帧与超时强制退出两种收尾；保留真实 BrokenPipe 和编码器重启竞态证据，不能通过吞掉异常宣称发布全程无故障。
- 在同一完整负载下联合记录发送包时间、接收日志、同次编码流与窗口录屏，区分合成时序、网络接收、解码、显示和录屏开销。
- 将完整任务回放适配为可配置输入，不依赖固定架次、固定帧数或旧提交。固定航迹回放不验证新航线的闭环响应。

## 仿真与设备

- 对当前版本进行完整 SITL 飞行与 QGC 联合复验，包含默认 OCR 并发、停止收尾、视频接收，以及 `mission_raw.start_mission()` 配合 `set_current_mission_item(0)` 切入 `MISSION` 的实飞验证（含同 CRC 任务重复启动与无 `Mission` 插件路径）。
- 在 SITL 与实机上联合验证 `TelemetryConfig.enable_timesync=True` 与 QGC 并发运行时的 `TIMESYNC` 行为：确认 `timesync_synced=True`、`timesync_rtt_ns` 与 `timesync_offset_ns` 正常落盘至 `telemetry.jsonl` 与 `events.jsonl`，且不与 QGC 产生时间同步冲突或链路拥塞。
- 开启 `TelemetryConfig.forward_addresses`（`ForwardingOption.ON`）进行共享链路地面与实机复验：验证 `airdrop` 向 QGC 转发 MAVLink 报文的双向连通性，以及操作手经 QGC 上传/替换航线时触发 `MissionSync` 只读重同步、代数隔离与非终态先见门控的完整表现。
- 按机型回读参数，确认 MAV 实例与物理 UART 的对应关系、波特率、流模式和实际吞吐。
- 在视频开启、弱信号及任务传输负载下测实际遥测频率和时延，并核对 `callback_overflow_count` 与 `mavsdk_callback_overflow` 事件，不能仅凭速率设置 ACK 判断成功。
- 先完成操作手任务同步、断连重连和视频接收的地面检查，再进行独立飞行、现场端到端时延、任务启动/完成判据与物理挂架验收。

每项验收记录软件和依赖版本、输入及配置、操作步骤、观测结果、失败恢复和覆盖边界。可复用方法进入文档；原始素材、设备参数备份和个人目录留在本地。
