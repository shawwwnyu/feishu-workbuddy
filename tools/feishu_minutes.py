#!/usr/bin/env python3
"""Feishu Minutes reader/search tool backed by `lark-cli minutes` (user identity)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_api import FeishuAPIError

DEFAULT_MINUTES_BASE_URL = os.environ.get(
    "FEISHU_MINUTES_BASE_URL", "https://your-tenant.feishu.cn/minutes"
).rstrip("/")
DEFAULT_MAX_TRANSCRIPT_CHARS = int(
    os.environ.get("FEISHU_MINUTES_MAX_TRANSCRIPT_CHARS", "14000")
)

_MINUTES_URL_RE = re.compile(r"/minutes/([A-Za-z0-9_-]+)")
_TOKEN_CLEAN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_DESC_OWNER_RE = re.compile(r"所有者[:：]\s*([^\s]+)")
_DESC_START_RE = re.compile(r"开始时间[:：]\s*([0-9./:\-\s]+?)(?=\s+时长[:：]|$)")
_DESC_DURATION_RE = re.compile(r"时长[:：]\s*(.+)$")

logger = logging.getLogger("feishu-workbuddy.minutes")


def normalize_minute_token(token_or_url: str) -> str:
    """Extract minute_token from a Feishu Minutes URL or bare token string."""
    raw = (token_or_url or "").strip()
    if not raw:
        raise ValueError("缺少有效的飞书妙记链接或 minute_token。")
    match = _MINUTES_URL_RE.search(raw)
    if match:
        return match.group(1)
    # Strip query string / fragment / trailing slash if a bare token was pasted
    cleaned = raw.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    if not cleaned or not _TOKEN_CLEAN_RE.match(cleaned):
        raise ValueError(f"无法解析有效的飞书妙记 minute_token：{token_or_url}")
    return cleaned


def minute_url(minute_token: str) -> str:
    return f"{DEFAULT_MINUTES_BASE_URL}/{minute_token}"


def _resolve_lark_cli() -> str | None:
    override = os.environ.get("FEISHU_MINUTES_LARK_CLI", "").strip()
    if override:
        path = Path(override).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    found = shutil.which("lark-cli")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "lark-cli"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


def _parse_json_blob(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        if start >= 0:
            try:
                parsed = json.loads(text[start:])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _build_cli_error(
    parsed: dict[str, Any],
    *,
    stderr: str,
    stdout: str,
    returncode: int,
    identity: str,
    domain: str = "minutes",
    action_label: str = "飞书妙记",
) -> FeishuAPIError:
    err = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
    subtype = str(err.get("subtype") or "").strip()
    message = str(err.get("message") or "").strip()
    code = err.get("code")
    missing_scopes = err.get("missing_scopes") or []

    if subtype == "missing_scope" or missing_scopes:
        scopes_str = ", ".join(str(s) for s in missing_scopes) or message
        return FeishuAPIError(
            f"当前用户身份（--as {identity}）缺少{action_label}权限：{scopes_str}。"
            f"请在本机通过 `lark-cli auth login --domain {domain}` 完成一次用户授权后重试。",
            code=code if isinstance(code, int) else None,
            raw=parsed or None,
        )

    if subtype in ("not_configured", "unauthenticated", "token_expired"):
        return FeishuAPIError(
            f"lark-cli 用户身份尚未配置或登录已失效（{subtype}）：{message or '请重新完成 lark-cli auth login'}。",
            code=code if isinstance(code, int) else None,
            raw=parsed or None,
        )

    detail = message or (stderr or stdout or "").strip()[:400] or f"exit={returncode}"
    return FeishuAPIError(
        f"调用 lark-cli 操作{action_label}失败（identity={identity}）：{detail}",
        code=code if isinstance(code, int) else None,
        raw=parsed or None,
    )


def _run_lark_cli(
    args: list[str],
    *,
    identity: str,
    cwd: Path | None = None,
    input_text: str | None = None,
    timeout: int = 90,
    domain: str = "minutes",
    action_label: str = "飞书妙记",
) -> dict[str, Any]:
    cli_bin = _resolve_lark_cli()
    if not cli_bin:
        raise FeishuAPIError(
            f"未找到 `lark-cli` 可执行文件，无法以用户身份操作{action_label}（请确认 `/root/.local/bin/lark-cli` 已安装）。"
        )
    env = os.environ.copy()
    env.setdefault("LARK_CLI_NO_PROXY_WARN", "1")
    env.setdefault("LARKSUITE_CLI_NO_UPDATE_NOTIFIER", "1")
    env.setdefault("LARKSUITE_CLI_NO_SKILLS_NOTIFIER", "1")

    cmd = [cli_bin, *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise FeishuAPIError(f"调用 lark-cli 操作{action_label}超时（>{timeout}s）。") from exc
    except OSError as exc:
        raise FeishuAPIError(f"启动 lark-cli 失败：{exc}") from exc

    parsed_out = _parse_json_blob(proc.stdout)
    parsed_err = _parse_json_blob(proc.stderr)
    parsed = parsed_out if parsed_out else parsed_err

    if proc.returncode != 0 or not parsed.get("ok"):
        raise _build_cli_error(
            parsed,
            stderr=proc.stderr or "",
            stdout=proc.stdout or "",
            returncode=proc.returncode,
            identity=identity,
            domain=domain,
            action_label=action_label,
        )

    data = parsed.get("data")
    return data if isinstance(data, dict) else {}


def _load_transcript_text(
    tmpdir: Path,
    artifacts: dict[str, Any],
    *,
    max_chars: int,
) -> tuple[str, int, bool]:
    candidates: list[Path] = []
    raw_file = str(artifacts.get("transcript_file") or "").strip()
    if raw_file:
        p = Path(raw_file)
        candidates.append(p if p.is_absolute() else (tmpdir / p))
    for found in sorted(tmpdir.rglob("transcript*")):
        if found.is_file() and found not in candidates:
            candidates.append(found)
    for found in sorted(tmpdir.rglob("*.txt")):
        if found.is_file() and found not in candidates:
            candidates.append(found)

    text = ""
    for path in candidates:
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    break
            except OSError:
                continue

    total_chars = len(text)
    if max_chars > 0 and total_chars > max_chars:
        return (
            text[:max_chars] + f"\n...(逐字稿共 {total_chars} 字，已截取前 {max_chars} 字)",
            total_chars,
            True,
        )
    return text, total_chars, False


def _pick_minute_entry(data: dict[str, Any], token: str) -> dict[str, Any]:
    minutes = data.get("minutes")
    if isinstance(minutes, list) and minutes:
        for item in minutes:
            if isinstance(item, dict) and str(item.get("minute_token") or "") == token:
                return item
        if isinstance(minutes[0], dict):
            return minutes[0]
    if isinstance(data.get("minute"), dict):
        return data["minute"]
    return data


def read_minute(
    minute_token_or_url: str,
    *,
    include_summary: bool = True,
    include_todo: bool = True,
    include_chapter: bool = True,
    include_keyword: bool = False,
    include_transcript: bool = True,
    max_transcript_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
    identity: str | None = None,
) -> dict[str, Any]:
    """Read Feishu Minutes details, AI artifacts, and transcript via `lark-cli minutes +detail`."""
    token = normalize_minute_token(minute_token_or_url)
    resolved_identity = (
        identity or os.environ.get("FEISHU_MINUTES_LARK_CLI_AS", "user")
    ).strip() or "user"
    clamped_chars = max(1000, min(int(max_transcript_chars or DEFAULT_MAX_TRANSCRIPT_CHARS), 24000))

    args = [
        "minutes",
        "+detail",
        "--as",
        resolved_identity,
        "--minute-tokens",
        token,
        "--format",
        "json",
    ]
    if include_summary:
        args.append("--summary")
    if include_todo:
        args.append("--todo")
    if include_chapter:
        args.append("--chapter")
    if include_keyword:
        args.append("--keyword")
    if include_transcript:
        # lark-cli requires --output-dir to be a relative path under cwd.
        args.extend(["--transcript", "--output-dir", "out", "--overwrite"])

    with tempfile.TemporaryDirectory(prefix="wb_minutes_") as tmp:
        tmpdir = Path(tmp)
        data = _run_lark_cli(args, identity=resolved_identity, cwd=tmpdir, timeout=90)
        entry = _pick_minute_entry(data, token)
        artifacts = entry.get("artifacts") if isinstance(entry.get("artifacts"), dict) else {}

        transcript_text = ""
        transcript_total_chars = 0
        transcript_truncated = False
        if include_transcript:
            transcript_text, transcript_total_chars, transcript_truncated = _load_transcript_text(
                tmpdir,
                artifacts,
                max_chars=clamped_chars,
            )

    resolved_token = str(entry.get("minute_token") or token)
    result: dict[str, Any] = {
        "minute_token": resolved_token,
        "url": str(entry.get("url") or minute_url(resolved_token)),
        "title": str(entry.get("title") or ""),
        "note_id": str(entry.get("note_id") or ""),
        "identity": resolved_identity,
    }
    if include_summary:
        result["summary"] = artifacts.get("summary") or ""
    if include_todo:
        result["todos"] = artifacts.get("todos") or []
    if include_chapter:
        result["chapters"] = artifacts.get("chapters") or []
    if include_keyword:
        result["keywords"] = artifacts.get("keywords") or []
    if include_transcript:
        result["transcript"] = transcript_text
        result["transcript_total_chars"] = transcript_total_chars
        result["transcript_truncated"] = transcript_truncated
    return result


def search_minutes(
    query: str = "",
    *,
    owner_ids: str = "",
    participant_ids: str = "",
    start: str = "",
    end: str = "",
    page_size: int = 15,
    identity: str | None = None,
) -> dict[str, Any]:
    """Search Feishu Minutes via `lark-cli minutes +search`."""
    resolved_identity = (
        identity or os.environ.get("FEISHU_MINUTES_LARK_CLI_AS", "user")
    ).strip() or "user"
    clamped_size = max(1, min(int(page_size or 15), 30))

    args = [
        "minutes",
        "+search",
        "--as",
        resolved_identity,
        "--format",
        "json",
        "--page-size",
        str(clamped_size),
    ]
    if query.strip():
        args.extend(["--query", query.strip()])
    if owner_ids.strip():
        args.extend(["--owner-ids", owner_ids.strip()])
    if participant_ids.strip():
        args.extend(["--participant-ids", participant_ids.strip()])
    if start.strip():
        args.extend(["--start", start.strip()])
    if end.strip():
        args.extend(["--end", end.strip()])

    data = _run_lark_cli(args, identity=resolved_identity, timeout=60)
    raw_items = data.get("minutes") or data.get("items") or []
    minutes_list: list[dict[str, Any]] = []
    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            tok = str(item.get("minute_token") or item.get("token") or "")
            meta = item.get("meta_data") if isinstance(item.get("meta_data"), dict) else {}
            display_info = _HTML_TAG_RE.sub("", str(item.get("display_info") or "")).strip()
            display_lines = [ln.strip() for ln in display_info.splitlines() if ln.strip()]
            description = _HTML_TAG_RE.sub("", str(meta.get("description") or "")).strip()

            title = str(item.get("title") or item.get("topic") or "").strip()
            if not title and display_lines:
                title = display_lines[0]

            create_time = str(item.get("create_time") or item.get("start_time") or "").strip()
            duration = str(item.get("duration") or "").strip()
            owner = str(item.get("owner_id") or "").strip()
            meta_text = description or (display_lines[-1] if display_lines else "")
            if not create_time:
                m_start = _DESC_START_RE.search(meta_text)
                if m_start:
                    create_time = m_start.group(1).strip()
            if not duration:
                m_dur = _DESC_DURATION_RE.search(meta_text)
                if m_dur:
                    duration = m_dur.group(1).strip()
            if not owner:
                m_owner = _DESC_OWNER_RE.search(meta_text)
                if m_owner:
                    owner = m_owner.group(1).strip()

            minutes_list.append(
                {
                    "minute_token": tok,
                    "title": title,
                    "url": str(
                        item.get("url")
                        or meta.get("app_link")
                        or (minute_url(tok) if tok else "")
                    ),
                    "create_time": create_time,
                    "duration": duration,
                    "owner": owner,
                    "description": description or display_info,
                }
            )
    return {
        "identity": resolved_identity,
        "count": len(minutes_list),
        "has_more": bool(data.get("has_more")),
        "minutes": minutes_list,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu Minutes helper CLI (via lark-cli)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_read = sub.add_parser("read", help="Read a Feishu minute's summary/todos/chapters/transcript")
    p_read.add_argument("--minute-token", required=True, help="Feishu Minutes URL or minute_token")
    p_read.add_argument("--no-summary", action="store_true")
    p_read.add_argument("--no-todo", action="store_true")
    p_read.add_argument("--no-chapter", action="store_true")
    p_read.add_argument("--keyword", action="store_true")
    p_read.add_argument("--no-transcript", action="store_true")
    p_read.add_argument("--max-transcript-chars", type=int, default=DEFAULT_MAX_TRANSCRIPT_CHARS)
    p_read.add_argument("--as", dest="identity", default=None)

    p_search = sub.add_parser("search", help="Search Feishu Minutes")
    p_search.add_argument("--query", default="")
    p_search.add_argument("--owner-ids", default="")
    p_search.add_argument("--participant-ids", default="")
    p_search.add_argument("--start", default="")
    p_search.add_argument("--end", default="")
    p_search.add_argument("--page-size", type=int, default=15)
    p_search.add_argument("--as", dest="identity", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "read":
            result = read_minute(
                args.minute_token,
                include_summary=not args.no_summary,
                include_todo=not args.no_todo,
                include_chapter=not args.no_chapter,
                include_keyword=args.keyword,
                include_transcript=not args.no_transcript,
                max_transcript_chars=args.max_transcript_chars,
                identity=args.identity,
            )
        elif args.command == "search":
            result = search_minutes(
                args.query,
                owner_ids=args.owner_ids,
                participant_ids=args.participant_ids,
                start=args.start,
                end=args.end,
                page_size=args.page_size,
                identity=args.identity,
            )
        else:
            raise ValueError(f"Unsupported command: {args.command}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
