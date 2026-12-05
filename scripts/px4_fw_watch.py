"""PX4 固定翼缺陷监测：采集候选条目、筛选固定翼相关性、核验回移植状态并邮件推送。

本脚本由 GitHub Actions 调用（见 `.github/workflows/px4-fw-watch.yml`），仅使用标准库，
以便在无项目依赖的裸 runner 上运行。

数据流：
    1. 用 Search API 拉取 PX4/PX4-Autopilot 在回溯窗口内更新过的 issue / PR；
    2. 按标签、正文关键词与核心代码路径筛选固定翼相关条目；
    3. 解析每条目的修复提交，并按发布分支近期提交信息核验回移植是否落地；
    4. 以状态文件（`.px4_fw_watch_state.json`）去重，仅推送新增或状态发生变化的条目；
    5. 通过 Gmail SMTP 投递纯文本邮件，主题以 `[PX4-FW-Watch]` 开头。

回移植核验：
    PX4 的回移植以新提交落地（cherry-pick 得到新 SHA），合并提交本身不会出现在发布
    分支历史里，因此判据是发布分支近期提交信息中对原始编号的引用（`(#30123)`、
    `[BACKPORT 1.17] ...`）与 `cherry picked from commit <sha>` 记录；compare 接口的
    直接包含性仅作兜底。扫描深度为每分支最近 300 个提交。

环境变量（`--dry-run` 时不校验 SMTP 相关变量）：
    GITHUB_TOKEN  GitHub API 令牌；缺省时以匿名身份访问，速率限制更低。
    SMTP_USER     发件 Gmail 地址。
    SMTP_PASS     Gmail 应用专用密码。
    MAIL_TO       收件地址，缺省等于 `SMTP_USER`。

失败边界：
    - GitHub 接口重试后仍失败时以退出码 2 结束，且不写状态文件，避免条目被静默丢弃；
    - SMTP 投递失败同样以退出码 2 结束，状态文件保持上一轮内容，下一轮重放本条；
    - 修复提交无法确定时条目标记为"未核验"，此时所有目标分支均列入未修复分支。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import smtplib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any

API_ROOT = "https://api.github.com"
DEFAULT_REPO = "PX4/PX4-Autopilot"
DEFAULT_BRANCHES = "release/1.17,release/1.18"
DEFAULT_STATE_FILE = ".px4_fw_watch_state.json"
SUBJECT_PREFIX = "[PX4-FW-Watch]"
PROJECT_URL = "https://github.com/Yan-Yiyang/CUADC-Airdrop"
USER_AGENT = "px4-fw-watch/1.0"

# 默认回溯窗口（无状态文件时）与上限，防止首次运行或长时间停机后一次性拉取过多条目
DEFAULT_LOOKBACK_DAYS = 7
MAX_LOOKBACK_DAYS = 60
# Search API 限制单次查询最多返回 1000 条，因此采集量以此为上限
MAX_SCAN = 1000
SCAN_PAGE_SIZE = 100
MAX_ITEMS = 25
HTTP_TIMEOUT = 30
RETRY_DELAYS = (2, 5, 10)

# 发布分支提交扫描深度，以及回移植证据的解析规则
BRANCH_SCAN_PAGES = 3
REF_PATTERN = re.compile(r"#(\d+)")
PICKED_PATTERN = re.compile(r"cherry[- ]picked from commit ([0-9a-f]{7,40})", re.IGNORECASE)

# 固定翼专有标签；命中即视为相关
FIXED_WING_LABELS = frozenset({"vehicle:fixed-wing"})
# 与固定翼无关的标签；命中则整条忽略
EXCLUDED_LABELS = frozenset(
    {
        "dependencies",
        "javascript",
        "scope:docs",
        "scope:infrastructure",
        "status:duplicate",
        "status:invalid",
        "status:wontfix",
    }
)

# 正文/标题中的固定翼语义特征；标题命中一次即相关，正文需命中两种不同特征
FIXED_WING_PATTERN = re.compile(
    r"fixed[- ]?wing|fixedwing|flying[- ]wing|delta[- ]wing|aileron|elevator|rudder"
    r"|flaperon|\btecs\b|\bnpfg\b|fw_(?:att|rate|lateral_longitudinal|autotune|mode_manager|performance_model)",
    re.IGNORECASE,
)

# 固定翼飞控链路的核心代码路径；PR 改动文件或 issue 正文提及即记录
CRITICAL_PATHS: tuple[str, ...] = (
    "src/modules/fw_att_control/",
    "src/modules/fw_rate_control/",
    "src/modules/fw_lateral_longitudinal_control/",
    "src/modules/fw_autotune_attitude_control/",
    "src/modules/fw_mode_manager/",
    "src/lib/tecs/",
    "src/lib/npfg/",
    "src/lib/fw_performance_model/",
    "src/modules/navigator/",
    "src/modules/commander/",
    # 跨模块高危路径：不常打固定翼标签，但缺陷会直接导致飞控掉线、崩溃或导航失准
    "src/modules/mavlink/",
    "src/modules/dataman/",
    "src/modules/ekf2/",
    "src/drivers/cdcacm_autostart/",
)


class ApiError(RuntimeError):
    """GitHub 接口在重试后仍不可用。"""


def log(message: str) -> None:
    """输出带时间戳的进度日志。"""
    stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
    print(f"[{stamp}] {message}", flush=True)


def gh_request(
    path: str,
    token: str | None,
    params: dict[str, str | int] | None = None,
    *,
    timeout: int = HTTP_TIMEOUT,
) -> Any:
    """请求 GitHub REST 接口并返回解析后的 JSON。

    对 403/429/5xx 与网络超时做有限重试；404 返回 None 交由调用方决定降级方式。
    """
    url = f"{API_ROOT}{path}"
    if params:
        query = urllib.parse.urlencode(params)
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}{query}"

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": USER_AGENT,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_error = ""
    for attempt, delay in enumerate((*RETRY_DELAYS, None)):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")[:300]
            if error.code == 404:
                return None
            if error.code not in {403, 429, 500, 502, 503, 504}:
                raise ApiError(f"GET {path} -> HTTP {error.code}: {body}") from error
            last_error = f"HTTP {error.code}: {body}"
        except (TimeoutError, urllib.error.URLError) as error:
            last_error = f"网络错误: {error}"
        if delay is None:
            break
        log(f"接口重试（第 {attempt + 1} 次）: {path} :: {last_error}")
        time.sleep(delay)
    raise ApiError(f"GET {path} 失败: {last_error}")


def search_updated(repo: str, token: str | None, since: datetime) -> list[dict[str, Any]]:
    """拉取回溯窗口内更新过的 issue 与 PR（Search API 同时返回两者）。

    按更新时间倒序取前 `MAX_SCAN` 条；触顶时记录日志，提示窗口内更早更新的条目被截断。
    """
    query = f"repo:{repo} updated:>={since.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    pages = MAX_SCAN // SCAN_PAGE_SIZE
    items: list[dict[str, Any]] = []
    truncated = False
    for page in range(1, pages + 1):
        payload = gh_request(
            "/search/issues",
            token,
            {
                "q": query,
                "sort": "updated",
                "order": "desc",
                "per_page": SCAN_PAGE_SIZE,
                "page": page,
            },
        )
        batch = payload.get("items", []) if isinstance(payload, dict) else []
        items.extend(batch)
        if len(batch) < SCAN_PAGE_SIZE:
            break
        truncated = page == pages
    if truncated:
        log(f"采集量达到 {MAX_SCAN} 条上限，窗口内更早更新的条目已被截断")
    return items


def item_text(item: dict[str, Any]) -> str:
    """拼接条目标题与正文，供关键词匹配。"""
    return f"{item.get('title', '')}\n{item.get('body') or ''}"


def critical_paths_in(text: str) -> list[str]:
    """返回文本中提及的核心代码路径。"""
    return [path for path in CRITICAL_PATHS if path in text]


def labels_of(item: dict[str, Any]) -> set[str]:
    """返回条目标签名集合。"""
    return {label["name"] for label in item.get("labels", [])}


def is_relevant(item: dict[str, Any]) -> bool:
    """判断条目是否与固定翼相关。

    判定顺序：排除标签优先，纯功能类标签次之（监测目标是缺陷而不是新特性），
    其次固定翼标签，最后按标题/正文关键词与核心路径兜底。
    """
    labels = labels_of(item)
    if labels & EXCLUDED_LABELS:
        return False
    if labels & {"kind:feature"} and not labels & {"kind:bug", "kind:improvement"}:
        return False
    if labels & FIXED_WING_LABELS:
        return True
    title_hits = {
        match.group(0).lower() for match in FIXED_WING_PATTERN.finditer(item.get("title", ""))
    }
    if title_hits:
        return True
    body_hits = {match.group(0).lower() for match in FIXED_WING_PATTERN.finditer(item_text(item))}
    if len(body_hits) >= 2:
        return True
    return bool(critical_paths_in(item_text(item)))


def summarize(item: dict[str, Any], limit: int = 300) -> str:
    """抽取正文首段作为摘要，压缩空白并截断。"""
    body = (item.get("body") or "").strip()
    if not body:
        return "（无正文）"
    body = re.sub(r"```.*?```", " ", body, flags=re.DOTALL)
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", body)
    body = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"[#>*`|]+", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    if not body:
        return "（无正文）"
    return body[:limit] + ("…" if len(body) > limit else "")


def pull_files(repo: str, number: int, token: str | None) -> list[str]:
    """返回 PR 改动的文件路径。"""
    payload = gh_request(f"/repos/{repo}/pulls/{number}/files", token, {"per_page": 100})
    if not isinstance(payload, list):
        return []
    return [entry.get("filename", "") for entry in payload]


def issue_timeline(repo: str, number: int, token: str | None) -> list[dict[str, Any]]:
    """返回 issue 时间线事件（翻页上限 3 页，足以覆盖近期关闭事件）。"""
    events: list[dict[str, Any]] = []
    for page in range(1, 4):
        payload = gh_request(
            f"/repos/{repo}/issues/{number}/timeline", token, {"per_page": 100, "page": page}
        )
        if not isinstance(payload, list) or not payload:
            break
        events.extend(payload)
        if len(payload) < 100:
            break
    return events


def resolve_fix(
    repo: str, item: dict[str, Any], token: str | None
) -> tuple[str | None, int | None, list[str], str]:
    """解析条目的修复提交。

    返回 (提交 SHA, 原始 PR 编号, 改动文件, 判定依据)。PR 取合并提交；issue 依次尝试
    已合并的关联 PR 与关闭提交；都取不到时提交为 None，表示修复尚未落地或无法溯源。
    """
    number = int(item["number"])
    if "pull_request" in item:
        pull = gh_request(f"/repos/{repo}/pulls/{number}", token)
        if not isinstance(pull, dict):
            return None, number, [], "PR 详情不可用"
        files = pull_files(repo, number, token)
        merge_sha = pull.get("merge_commit_sha")
        if pull.get("merged_at") and merge_sha:
            return str(merge_sha), number, files, "已合并"
        return None, number, files, "PR 未合并"

    cross_ref_limit = 2
    for event in reversed(issue_timeline(repo, number, token)):
        if event.get("event") == "closed" and event.get("commit_id"):
            return str(event["commit_id"]), None, [], "关闭提交"
        source = (event.get("source") or {}).get("issue") or {}
        if (
            event.get("event") == "cross-referenced"
            and source.get("pull_request")
            and cross_ref_limit
        ):
            cross_ref_limit -= 1
            linked = int(source["number"])
            pull = gh_request(f"/repos/{repo}/pulls/{linked}", token)
            if isinstance(pull, dict) and pull.get("merged_at") and pull.get("merge_commit_sha"):
                files = pull_files(repo, linked, token)
                return str(pull["merge_commit_sha"]), linked, files, f"关联 PR #{linked}"
    return None, None, [], "未找到已合并修复"


def load_branch_marks(repo: str, branch: str, token: str | None) -> tuple[set[int], set[str]]:
    """扫描发布分支近期提交，收集回移植证据。

    PX4 的回移植以新提交落地（cherry-pick 得到新 SHA），提交信息保留原始编号，
    形如 `... (#30123) (#30125)`、`[BACKPORT 1.17] ... (#27830)` 或
    `(cherry picked from commit <sha>)`。因此按编号与原始 SHA 建立索引，而不是用
    合并提交的 SHA 做包含性判断。

    返回 (提交信息引用到的编号集合, cherry-pick 记录的原始 SHA 集合)。扫描深度为
    最近 `BRANCH_SCAN_PAGES * 100` 个提交，发布分支提交稀疏，足以覆盖近期回移植。
    """
    numbers: set[int] = set()
    picked: set[str] = set()
    for page in range(1, BRANCH_SCAN_PAGES + 1):
        batch = gh_request(
            f"/repos/{repo}/commits", token, {"sha": branch, "per_page": 100, "page": page}
        )
        if not isinstance(batch, list) or not batch:
            break
        for commit in batch:
            payload = commit.get("commit") or {}
            message = str(payload.get("message") or "")
            numbers.update(int(match) for match in REF_PATTERN.findall(message))
            picked.update(match.lower() for match in PICKED_PATTERN.findall(message))
        if len(batch) < 100:
            break
    return numbers, picked


def sha_in_branch(
    repo: str, branch: str, sha: str, token: str | None, cache: dict[tuple[str, str], bool]
) -> bool:
    """用 compare 接口判断分支历史是否直接包含指定提交（兜底证据）。

    compare 的 `{base}...{head}` 语义下，head 已在 base 历史中时状态为 `identical`
    或 `behind`；`ahead` / `diverged` 表示尚未包含。
    """
    key = (branch, sha)
    if key in cache:
        return cache[key]
    encoded_branch = urllib.parse.quote(branch, safe="")
    payload = gh_request(f"/repos/{repo}/compare/{encoded_branch}...{sha}", token, {"per_page": 1})
    status = payload.get("status") if isinstance(payload, dict) else None
    contained = status in {"identical", "behind"}
    cache[key] = contained
    return contained


def branch_has_fix(
    repo: str,
    branch: str,
    sha: str | None,
    pr_number: int | None,
    marks: tuple[set[int], set[str]],
    token: str | None,
    cache: dict[tuple[str, str], bool],
) -> bool:
    """判断目标分支是否已包含修复。"""
    numbers, picked = marks
    if pr_number is not None and pr_number in numbers:
        return True
    if sha and any(sha.startswith(short) or short.startswith(sha) for short in picked):
        return True
    return bool(sha) and sha_in_branch(repo, branch, str(sha), token, cache)


def build_entry(
    repo: str,
    item: dict[str, Any],
    branches: list[str],
    marks: dict[str, tuple[set[int], set[str]]],
    token: str | None,
    cache: dict[tuple[str, str], bool],
) -> dict[str, Any]:
    """把候选条目整理成报告条目：核验回移植状态并计算去重签名。"""
    number = int(item["number"])
    sha, pr_number, files, rationale = resolve_fix(repo, item, token)
    if sha:
        included = [
            branch
            for branch in branches
            if branch_has_fix(repo, branch, sha, pr_number, marks[branch], token, cache)
        ]
        missing = [branch for branch in branches if branch not in included]
        unverified = False
    else:
        included = []
        missing = list(branches)
        unverified = True

    entry: dict[str, Any] = {
        "number": number,
        "kind": "pr" if "pull_request" in item else "issue",
        "title": item.get("title", "").strip(),
        "url": item.get("html_url", ""),
        "state": item.get("state", ""),
        "labels": sorted(labels_of(item)),
        "summary": summarize(item),
        "critical_paths": critical_paths_in(item_text(item)) or _paths_from_files(files),
        "missing_branches": missing,
        "included_branches": included,
        "unverified": unverified,
        "rationale": rationale if unverified else "",
    }
    signature = "|".join(
        [
            str(entry["kind"]),
            str(entry["title"]),
            str(entry["state"]),
            ",".join(entry["labels"]),
            ",".join(entry["missing_branches"]),
            ",".join(entry["included_branches"]),
        ]
    )
    entry["dedup_sig"] = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
    return entry


def _paths_from_files(files: list[str]) -> list[str]:
    """按前缀匹配 PR 改动文件涉及的核心路径。"""
    return [path for path in CRITICAL_PATHS if any(name.startswith(path) for name in files)]


def load_state(path: Path) -> dict[str, Any]:
    """读取状态文件；缺失或损坏时返回空状态。"""
    if not path.exists():
        return {"version": 1, "last_run_utc": None, "seen": {}}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        log(f"状态文件不可用，按首次运行处理: {error}")
        return {"version": 1, "last_run_utc": None, "seen": {}}
    if not isinstance(state, dict) or not isinstance(state.get("seen"), dict):
        return {"version": 1, "last_run_utc": None, "seen": {}}
    return state


def save_state(path: Path, state: dict[str, Any]) -> None:
    """原子写入状态文件，避免中断产生半截 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def record_entries(
    state: dict[str, Any], seen: dict[str, str], fresh: list[dict[str, Any]], now: datetime
) -> None:
    """把本轮已处理条目的去重签名写回状态，并裁剪历史长度。"""
    for entry in fresh:
        seen[str(entry["number"])] = str(entry["dedup_sig"])
    state["seen"] = dict(list(seen.items())[-1000:])
    state["last_run_utc"] = now.isoformat()
    state["version"] = 1


def compose_email(
    entries: list[dict[str, Any]], branches: list[str], scanned: int, now: datetime
) -> tuple[str, str]:
    """生成邮件主题与纯文本正文。

    正文保留 `[PX4-FW-Watch]` 之外的稳定结构，便于下游邮件触发任务做风险研判。
    """
    uncovered = sorted({branch for entry in entries for branch in entry["missing_branches"]})
    subject = f"{SUBJECT_PREFIX} {now:%Y-%m-%d} · 固定翼 {len(entries)} 项待研判"
    lines = [
        f"监测时间：{now.strftime('%Y-%m-%dT%H:%MZ')}",
        f"目标分支：{', '.join(branches)}",
        f"新增/变更：{len(entries)} 项（重扫候选 {scanned} 条）",
        f"未覆盖分支：{', '.join(uncovered) if uncovered else '无'}",
        "",
        f"关联项目：{PROJECT_URL}",
        "",
    ]
    for index, entry in enumerate(entries, 1):
        lines.append(f"{index}. #{entry['number']} [{entry['kind']}] {entry['title']}")
        lines.append(f"   链接: {entry['url']}")
        if entry["unverified"]:
            lines.append(
                f"   未修复分支: {', '.join(entry['missing_branches'])}（未核验：{entry['rationale']}）"
            )
        else:
            lines.append(f"   未修复分支: {', '.join(entry['missing_branches']) or '无'}")
        if entry["included_branches"]:
            lines.append(f"   已包含分支: {', '.join(entry['included_branches'])}")
        if entry["labels"]:
            lines.append(f"   标签: {', '.join(entry['labels'])}")
        if entry["critical_paths"]:
            lines.append(f"   命中核心路径: {', '.join(entry['critical_paths'])}")
        lines.append(f"   摘要: {entry['summary']}")
        lines.append("")
    body = "\n".join(lines).rstrip() + "\n"
    return subject, body


def send_gmail(subject: str, body: str, user: str, password: str, mail_to: str) -> None:
    """通过 Gmail SSL SMTP 投递纯文本邮件。"""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = user
    message["To"] = mail_to
    message.set_content(body, charset="utf-8")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as smtp:
        smtp.login(user, password)
        smtp.send_message(message)


def parse_branches(raw: str) -> list[str]:
    """解析逗号分隔的目标分支列表。"""
    branches = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if not branches:
        raise ValueError("目标分支列表为空")
    return branches


def resolve_since(state: dict[str, Any], lookback_days: int | None, now: datetime) -> datetime:
    """确定回溯起点：显式天数优先，其次状态文件记录，最后使用默认窗口。"""
    if lookback_days is not None:
        days = max(1, min(lookback_days, MAX_LOOKBACK_DAYS))
        return now - timedelta(days=days)
    last_run = state.get("last_run_utc")
    if last_run:
        try:
            parsed = datetime.fromisoformat(str(last_run))
        except ValueError:
            parsed = None
        if parsed is not None:
            parsed = parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
            days = min(max(1, (now - parsed).days + 1), MAX_LOOKBACK_DAYS)
            return now - timedelta(days=days)
    return now - timedelta(days=DEFAULT_LOOKBACK_DAYS)


def collect(
    repo: str, branches: list[str], since: datetime, token: str | None, max_items: int
) -> tuple[list[dict[str, Any]], int]:
    """采集并筛选候选条目，返回 (报告条目, 重扫候选总数)。"""
    scanned_items = search_updated(repo, token, since)
    candidates = [item for item in scanned_items if is_relevant(item)]
    candidates.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
    candidates = candidates[: max(1, max_items)]
    marks = {branch: load_branch_marks(repo, branch, token) for branch in branches}
    cache: dict[tuple[str, str], bool] = {}
    entries = [build_entry(repo, item, branches, marks, token, cache) for item in candidates]
    return entries, len(scanned_items)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="PX4 固定翼缺陷监测与邮件推送")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="被监测仓库，形如 owner/name")
    parser.add_argument("--branches", default=DEFAULT_BRANCHES, help="目标发布分支，逗号分隔")
    parser.add_argument(
        "--lookback-days", type=int, default=None, help="回溯天数，缺省按状态文件增量"
    )
    parser.add_argument("--state-file", default=DEFAULT_STATE_FILE, help="状态文件路径")
    parser.add_argument("--max-items", type=int, default=MAX_ITEMS, help="单轮最多处理的条目数")
    parser.add_argument(
        "--dry-run", action="store_true", help="仅打印邮件内容，不投递也不写状态文件"
    )
    parser.add_argument(
        "--skip-send",
        action="store_true",
        help="打印邮件内容并把这些条目标记为已处理，不投递（用于首次部署建立基线）",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        branches = parse_branches(args.branches)
    except ValueError as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1

    token = os.getenv("GITHUB_TOKEN", "").strip() or None
    state_path = Path(args.state_file)
    state = load_state(state_path)
    now = datetime.now(UTC)
    since = resolve_since(state, args.lookback_days, now)
    log(f"回溯窗口起点 {since.strftime('%Y-%m-%dT%H:%MZ')}，目标分支 {', '.join(branches)}")

    try:
        entries, scanned = collect(args.repo, branches, since, token, max(1, args.max_items))
    except ApiError as error:
        print(f"[error] {error}", file=sys.stderr)
        return 2

    seen: dict[str, str] = {
        str(number): str(signature) for number, signature in state.get("seen", {}).items()
    }
    fresh = [entry for entry in entries if seen.get(str(entry["number"])) != entry["dedup_sig"]]
    log(f"候选 {scanned} 条，相关 {len(entries)} 条，新增/变更 {len(fresh)} 条")

    if not fresh:
        state["last_run_utc"] = now.isoformat()
        if not args.dry_run:
            save_state(state_path, state)
        print("[info] 无新增或变更条目，本轮不发送邮件。")
        return 0

    subject, body = compose_email(fresh, branches, scanned, now)
    if args.dry_run or args.skip_send:
        print("=== PREVIEW EMAIL ===")
        print(f"Subject: {subject}\n")
        print(body)
        if args.skip_send:
            record_entries(state, seen, fresh, now)
            save_state(state_path, state)
            log(f"已按 --skip-send 建立基线：{len(fresh)} 条标记为已处理，未发送邮件")
        return 0

    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    mail_to = os.getenv("MAIL_TO", "").strip() or smtp_user
    if not smtp_user or not smtp_pass or not mail_to:
        print(
            "[error] 缺少 SMTP_USER / SMTP_PASS / MAIL_TO 环境变量。",
            file=sys.stderr,
        )
        return 1

    try:
        send_gmail(subject, body, smtp_user, smtp_pass, mail_to)
    except (smtplib.SMTPException, OSError) as error:
        print(f"[error] 邮件投递失败: {error}", file=sys.stderr)
        return 2
    log(f"邮件已发送至 {mail_to}: {subject}")

    record_entries(state, seen, fresh, now)
    save_state(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
