# PX4 固定翼缺陷监测

每天扫描 `PX4/PX4-Autopilot` 的固定翼相关缺陷，核验修复是否进入目标发布分支，并把未覆盖的条目以邮件推送给下游邮件触发任务做风险研判。邮件主题以 `[PX4-FW-Watch]` 开头，是下游触发规则的匹配依据。

## 组成

| 路径 | 职责 |
| --- | --- |
| [`.github/workflows/px4-fw-watch.yml`](../.github/workflows/px4-fw-watch.yml) | 定时与手动触发入口，负责缓存状态文件、注入密钥 |
| [`scripts/px4_fw_watch.py`](../scripts/px4_fw_watch.py) | 采集、筛选、回移植核验、去重与投递，仅依赖标准库 |

## 启用

1. 在仓库 `Settings → Secrets and variables → Actions` 添加 `GMAIL_USER`（发件 Gmail 地址）与 `GMAIL_APP_PASSWORD`（Google 账号的 16 位应用专用密码）；如需指定其他收件邮箱，再添加 `GMAIL_TO`。
2. 将工作流合入默认分支；定时任务只在默认分支生效。
3. 在 `Actions → PX4 Fixed-Wing Bug Watch → Run workflow` 手动试跑：先勾选 `dry_run` 预览筛选结果与分支差集，确认口径后取消勾选并填 `lookback_days: 30` 发出一封真实邮件。

## 筛选口径

- 标签 `vehicle:fixed-wing` 直接命中；
- 标题或正文出现固定翼语义特征（`fixed-wing`、`TECS`、`aileron`、`fw_att_control` 等），或提及固定翼飞控链路的核心路径；
- 排除 `kind:feature`（未同时带 `kind:bug` / `kind:improvement`）、`scope:docs`、`scope:infrastructure`、`dependencies` 与 `status:duplicate` / `status:invalid` / `status:wontfix`。

`critical_paths` 覆盖两类路径：固定翼专属的 `fw_att_control`、`fw_rate_control`、`fw_lateral_longitudinal_control`、`fw_autotune_attitude_control`、`fw_mode_manager`、`lib/tecs`、`lib/npfg`、`lib/fw_performance_model`、`navigator`、`commander`；以及跨模块高危的 `modules/mavlink`、`modules/dataman`、`modules/ekf2`、`drivers/cdcacm_autostart`——这些模块的缺陷通常不带固定翼标签，但会直接导致掉线、崩溃或导航失准。路径通道对 issue 正文与 PR 改动文件同时生效。

## 回移植核验

PX4 的回移植以新提交落地（cherry-pick 得到新 SHA），原合并提交不会出现在发布分支历史中，因此判据不是 SHA 包含性，而是发布分支最近 300 个提交的提交信息：

- 提交信息中引用到原始编号，如 `fix(fw_mode_manager): ... (#29348) (#29361)` 或 `[BACKPORT 1.17] ... (#27830)`；
- 提交信息中的 `cherry picked from commit <sha>` 记录；
- `compare` 接口的直接包含性判断作为兜底。

PR 以合并提交为修复依据；issue 依次取时间线中已合并的关联 PR 与关闭提交。修复无法溯源时条目列为"未核验"，此时所有目标分支都计入未修复分支。

## 去重与状态

状态文件 `.px4_fw_watch_state.json` 由工作流通过 Actions cache 在轮次间传递，本地运行会被 `.gitignore` 忽略。去重签名覆盖条目类型、标题、状态、标签与分支覆盖情况：仅当条目新增或上述字段变化时才再次发送；没有新增条目时本轮不发送邮件。

首次部署可用 `--skip-send` 建立基线：打印报告并把当前结果标记为已处理，不发送邮件。

## 本地试跑

```powershell
./.venv/Scripts/python.exe scripts/px4_fw_watch.py --dry-run --lookback-days 7
```

本地匿名访问 GitHub API 的限额较低，可设置 `GITHUB_TOKEN` 环境变量提高限额；`--dry-run` 不校验 SMTP 变量、不写状态文件。工作流通过 `workflow_dispatch` 的 `lookback_days`、`target_branches`、`dry_run` 三个输入覆盖默认行为。

## 失败边界

- GitHub 接口重试三次仍失败时以退出码 2 结束，且不写状态文件，避免条目被静默丢弃；
- SMTP 投递失败同样以退出码 2 结束，状态文件保持上一轮内容，下一轮重放该批条目；
- 单轮扫描上限 1000 条（Search API 单查询上限，按更新时间倒序），触顶时日志会提示窗口内更早更新的条目被截断；单轮处理条目的上限为 `--max-items`（默认 25），超出部分留到下一轮。
- 状态缓存在工作流失败、或 `dry_run` 试跑时不保存，避免用新 `run_id` 存一份内容未变的缓存。
