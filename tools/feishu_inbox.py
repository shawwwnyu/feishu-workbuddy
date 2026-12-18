#!/usr/bin/env python3
"""CLI tool for Feishu inbox / recent messages retrieval."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_api import api_request, resolve_auth_mode


def _parse_message_body(msg_type: str, raw_content: str) -> str:
    if not raw_content:
        return ""
    try:
        payload = json.loads(raw_content)
    except (TypeError, json.JSONDecodeError):
        return raw_content.strip()

    if msg_type == "text":
        return str(payload.get("text", "")).strip()

    if msg_type == "post":
        lines: list[str] = []
        title = payload.get("title")
        if title:
            lines.append(str(title))
        for para in payload.get("content") or []:
            parts = [
                elem.get("text", "")
                for elem in para
                if isinstance(elem, dict) and elem.get("text")
            ]
            if parts:
                lines.append("".join(parts))
        return "\n".join(lines).strip()

    if msg_type == "interactive":
        title = payload.get("title") or ""
        return f"[卡片] {title}".strip()

    return f"[{msg_type}] {raw_content[:200]}"


def list_chats(limit: int = 30, *, auth: str = "auto") -> list[dict[str, Any]]:
    resolved_auth = resolve_auth_mode(auth)
    chats: list[dict[str, Any]] = []
    page_token: str | None = None
    while len(chats) < limit:
        params: dict[str, Any] = {"page_size": min(50, limit - len(chats))}
        if page_token:
            params["page_token"] = page_token
        data = api_request("GET", "/im/v1/chats", params=params, auth=resolved_auth)
        for item in data.get("items") or []:
            chats.append(
                {
                    "chat_id": item.get("chat_id"),
                    "name": item.get("name") or "(未命名会话)",
                    "description": item.get("description") or "",
                    "chat_mode": item.get("chat_mode"),
                }
            )
        if not data.get("has_more"):
            break
        page_token = data.get("page_token")
        if not page_token:
            break
    return chats[:limit]


def fetch_chat_messages(
    chat_id: str,
    *,
    hours: float = 24.0,
    limit: int = 30,
    keyword: str | None = None,
    auth: str = "auto",
    max_pages: int = 3,
    include_bot: bool = False,
) -> list[dict[str, Any]]:
    resolved_auth = resolve_auth_mode(auth)
    start_ts = int(time.time() - hours * 3600)
    messages: list[dict[str, Any]] = []
    page_token: str | None = None
    kw = (keyword or "").strip().lower()
    pages = 0

    while len(messages) < limit and pages < max_pages:
        pages += 1
        params: dict[str, Any] = {
            "container_id_type": "chat",
            "container_id": chat_id,
            "start_time": str(start_ts),
            "sort_type": "ByCreateTimeDesc",
            "page_size": min(50, max(limit - len(messages), 20)),
        }
        if page_token:
            params["page_token"] = page_token
        data = api_request("GET", "/im/v1/messages", params=params, auth=resolved_auth)
        for item in data.get("items") or []:
            sender = item.get("sender") or {}
            if not include_bot and sender.get("sender_type") == "app":
                continue
            body = item.get("body") or {}
            msg_type = item.get("msg_type", "text")
            text = _parse_message_body(msg_type, body.get("content", ""))
            if kw and kw not in text.lower():
                continue
            create_ms = int(item.get("create_time") or 0)
            iso_time = (
                dt.datetime.fromtimestamp(create_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
                if create_ms
                else ""
            )
            messages.append(
                {
                    "message_id": item.get("message_id"),
                    "create_time": iso_time,
                    "sender_id": sender.get("id"),
                    "msg_type": msg_type,
                    "text": text,
                }
            )
        if not data.get("has_more"):
            break
        page_token = data.get("page_token")
        if not page_token:
            break

    return messages[:limit]


def collect_recent_messages(
    *,
    chat_id: str | None = None,
    hours: float = 24.0,
    limit: int = 30,
    keyword: str | None = None,
    auth: str = "auto",
) -> dict[str, Any]:
    resolved_auth = resolve_auth_mode(auth)
    if chat_id:
        msgs = fetch_chat_messages(
            chat_id, hours=hours, limit=limit, keyword=keyword, auth=resolved_auth
        )
        return {
            "auth_mode": resolved_auth,
            "hours": hours,
            "chats": [{"chat_id": chat_id, "name": chat_id, "messages": msgs}],
            "total_messages": len(msgs),
        }

    chats = list_chats(limit=30, auth=resolved_auth)
    grouped: list[dict[str, Any]] = []
    errors: list[str] = []
    total = 0
    for chat in chats:
        cid = chat.get("chat_id")
        if not cid:
            continue
        try:
            msgs = fetch_chat_messages(
                cid, hours=hours, limit=limit, keyword=keyword, auth=resolved_auth
            )
        except Exception as exc:
            if len(errors) < 3:
                errors.append(f"{chat['name']}: {exc}")
            continue
        if msgs:
            grouped.append(
                {
                    "chat_id": cid,
                    "name": chat["name"],
                    "messages": msgs,
                }
            )
            total += len(msgs)
    result: dict[str, Any] = {
        "auth_mode": resolved_auth,
        "hours": hours,
        "chats_scanned": len(chats),
        "chats": grouped,
        "total_messages": total,
    }
    if errors:
        result["errors"] = errors
    return result


def search_user_messages(
    query: str,
    *,
    hours: float | None = 72.0,
    limit: int = 20,
) -> dict[str, Any]:
    """Search across all user chats (including DMs and groups) via user_access_token."""
    body: dict[str, Any] = {"query": query}
    if hours is not None and hours > 0:
        body["start_time"] = str(int(time.time() - hours * 3600))
        body["end_time"] = str(int(time.time()))

    data = api_request(
        "POST",
        "/search/v2/message",
        params={"page_size": min(50, limit)},
        json_body=body,
        auth="user",
    )
    message_ids = list(data.get("items") or [])[:limit]
    messages: list[dict[str, Any]] = []
    for mid in message_ids:
        try:
            detail = api_request("GET", f"/im/v1/messages/{mid}", auth="user")
            items = detail.get("items") or []
            if not items:
                continue
            item = items[0]
            sender = item.get("sender") or {}
            body_obj = item.get("body") or {}
            msg_type = item.get("msg_type", "text")
            create_ms = int(item.get("create_time") or 0)
            iso_time = (
                dt.datetime.fromtimestamp(create_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
                if create_ms
                else ""
            )
            messages.append(
                {
                    "message_id": item.get("message_id", mid),
                    "chat_id": item.get("chat_id"),
                    "create_time": iso_time,
                    "sender_id": sender.get("id"),
                    "msg_type": msg_type,
                    "text": _parse_message_body(msg_type, body_obj.get("content", "")),
                }
            )
        except Exception:
            messages.append({"message_id": mid})
    return {
        "auth_mode": "user",
        "query": query,
        "hours": hours,
        "total_messages": len(messages),
        "messages": messages,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu recent messages CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chats = sub.add_parser("chats", help="List Feishu chats")
    p_chats.add_argument("--limit", type=int, default=30)
    p_chats.add_argument("--auth", choices=("auto", "user", "tenant"), default="auto")

    p_msgs = sub.add_parser("messages", help="Fetch recent messages from one or all chats")
    p_msgs.add_argument("--chat-id", default=None)
    p_msgs.add_argument("--hours", type=float, default=24.0)
    p_msgs.add_argument("--limit", type=int, default=30)
    p_msgs.add_argument("--keyword", default=None)
    p_msgs.add_argument("--auth", choices=("auto", "user", "tenant"), default="auto")

    p_search = sub.add_parser(
        "search", help="Search messages across all user chats (requires user OAuth)"
    )
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--hours", type=float, default=72.0)
    p_search.add_argument("--limit", type=int, default=20)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "chats":
            resolved = resolve_auth_mode(args.auth)
            result: Any = {
                "auth_mode": resolved,
                "chats": list_chats(limit=args.limit, auth=resolved),
            }
        elif args.command == "messages":
            result = collect_recent_messages(
                chat_id=args.chat_id,
                hours=args.hours,
                limit=args.limit,
                keyword=args.keyword,
                auth=args.auth,
            )
        elif args.command == "search":
            result = search_user_messages(
                args.query,
                hours=args.hours,
                limit=args.limit,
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
