#!/usr/bin/env python3
"""Feishu Calendar & Task helpers backed by the local authenticated `lark-cli`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_LARK_CLI_CANDIDATES = (
    "/root/.local/bin/lark-cli",
    "/usr/local/bin/lark-cli",
)


def _find_lark_cli() -> str:
    env_bin = os.getenv("LARK_CLI_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    for cand in DEFAULT_LARK_CLI_CANDIDATES:
        if Path(cand).exists():
            return cand
    found = shutil.which("lark-cli")
    if found:
        return found
    raise FileNotFoundError("未找到 `lark-cli` 可执行文件，请先安装并登录 lark-cli。")


def _run_lark_cli(args: list[str], *, timeout: int = 30) -> dict[str, Any]:
    binary = _find_lark_cli()
    env = dict(os.environ)
    env["LARK_CLI_NO_PROXY_WARN"] = "1"
    cmd = [binary, *args, "--as", "user", "--format", "json"]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    parsed: dict[str, Any] | None = None
    if stdout:
        # lark-cli may emit warning lines before JSON; locate first '{'
        brace = stdout.find("{")
        if brace >= 0:
            try:
                obj = json.loads(stdout[brace:])
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None
    if parsed is not None:
        if parsed.get("ok") is True:
            return parsed
        err = parsed.get("error") or {}
        if isinstance(err, dict) and err.get("subtype") == "missing_scope":
            scopes = [str(s) for s in (err.get("missing_scopes") or []) if s]
            scope_str = " ".join(scopes)
            return {
                "ok": False,
                "missing_scopes": scopes,
                "error": (
                    f"当前飞书用户授权缺少权限：`{', '.join(scopes)}`。"
                    f"请在终端执行一次 `lark-cli auth login --scope \"{scope_str}\"` 完成扫码授权后即可使用。"
                ),
            }
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return {"ok": False, "error": str(msg or stderr or f"lark-cli exited with code {proc.returncode}")}
    return {
        "ok": False,
        "error": (stderr or stdout or f"lark-cli exited with code {proc.returncode}")[:500],
    }


def calendar_agenda(
    *,
    start: str = "",
    end: str = "",
    calendar_id: str = "primary",
) -> dict[str, Any]:
    """View calendar agenda (defaults to today)."""
    args = ["calendar", "+agenda"]
    if calendar_id and calendar_id != "primary":
        args.extend(["--calendar-id", calendar_id.strip()])
    if start and start.strip():
        args.extend(["--start", start.strip()])
    if end and end.strip():
        args.extend(["--end", end.strip()])
    res = _run_lark_cli(args)
    if not res.get("ok"):
        return res
    data = res.get("data") or {}
    raw_events = data.get("events") or data.get("items") or (data if isinstance(data, list) else [])
    events: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        events.append(
            {
                "event_id": str(ev.get("event_id") or ev.get("id") or ""),
                "summary": str(ev.get("summary") or "(无标题)"),
                "start_time": ev.get("start_time") or ev.get("start") or "",
                "end_time": ev.get("end_time") or ev.get("end") or "",
                "location": (ev.get("location") or {}).get("name")
                if isinstance(ev.get("location"), dict)
                else str(ev.get("location") or ""),
                "status": str(ev.get("status") or ""),
                "vchat_url": (ev.get("vchat") or {}).get("meeting_url", "")
                if isinstance(ev.get("vchat"), dict)
                else "",
            }
        )
    return {"ok": True, "count": len(events), "events": events}


def calendar_create_event(
    *,
    summary: str,
    start: str,
    end: str,
    description: str = "",
    attendee_ids: str = "",
    calendar_id: str = "primary",
) -> dict[str, Any]:
    """Create a calendar event and optionally invite attendees."""
    clean_summary = (summary or "").strip()
    clean_start = (start or "").strip()
    clean_end = (end or "").strip()
    if not clean_summary or not clean_start or not clean_end:
        return {"ok": False, "error": "创建日程必须提供标题 `summary`、开始时间 `start` 和结束时间 `end`（ISO 8601 格式）。"}
    args = [
        "calendar",
        "+create",
        "--summary",
        clean_summary,
        "--start",
        clean_start,
        "--end",
        clean_end,
    ]
    if calendar_id and calendar_id != "primary":
        args.extend(["--calendar-id", calendar_id.strip()])
    if description and description.strip():
        args.extend(["--description", description.strip()])
    if attendee_ids and attendee_ids.strip():
        args.extend(["--attendee-ids", attendee_ids.strip()])
    res = _run_lark_cli(args)
    if not res.get("ok"):
        return res
    return {"ok": True, "event": res.get("data") or {}}


def task_list_my_tasks(
    *,
    include_completed: bool = False,
    limit: int = 30,
) -> dict[str, Any]:
    """List Feishu tasks assigned to the current user."""
    clamped = max(1, min(int(limit or 30), 100))
    args = ["task", "+get-my-tasks", "--page-limit", str(max(clamped, 50))]
    res = _run_lark_cli(args)
    if not res.get("ok"):
        return res
    data = res.get("data") or {}
    raw_items = data.get("items") or []
    tasks: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        done = bool(item.get("completed"))
        if done and not include_completed:
            continue
        tasks.append(
            {
                "guid": str(item.get("guid") or ""),
                "summary": str(item.get("summary") or "").strip(),
                "completed": done,
                "due_at": str(item.get("due_at") or ""),
                "created_at": str(item.get("created_at") or ""),
                "completed_at": str(item.get("completed_at") or ""),
                "url": str(item.get("url") or ""),
            }
        )
        if len(tasks) >= clamped:
            break
    return {
        "ok": True,
        "include_completed": bool(include_completed),
        "count": len(tasks),
        "tasks": tasks,
    }


def task_create(
    *,
    summary: str,
    description: str = "",
    due: str = "",
    assignee: str = "",
) -> dict[str, Any]:
    """Create a Feishu task."""
    clean_summary = (summary or "").strip()
    if not clean_summary:
        return {"ok": False, "error": "创建待办必须提供标题 `summary`。"}
    args = ["task", "+create", "--summary", clean_summary]
    if description and description.strip():
        args.extend(["--description", description.strip()])
    if due and due.strip():
        args.extend(["--due", due.strip()])
    if assignee and assignee.strip():
        args.extend(["--assignee", assignee.strip()])
    res = _run_lark_cli(args)
    if not res.get("ok"):
        return res
    return {"ok": True, "task": res.get("data") or {}}


def task_complete(*, task_guid: str) -> dict[str, Any]:
    """Mark a Feishu task as completed by GUID or applink URL."""
    clean_id = (task_guid or "").strip()
    if not clean_id:
        return {"ok": False, "error": "请提供要完成的待办 `task_guid`。"}
    res = _run_lark_cli(["task", "+complete", "--task-id", clean_id])
    if not res.get("ok"):
        return res
    return {"ok": True, "task": res.get("data") or {}}
