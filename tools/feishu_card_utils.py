"""Shared Feishu Card 2.0 text-extraction and compact notification preview helpers."""

from __future__ import annotations

import re

CARD_FALLBACK_STUBS = frozenset(
    {
        "请升级至最新版本客户端，以查看内容",
        "Please upgrade to the latest version of Feishu to view the content",
    }
)


def extract_card_plain_text(card_content: dict) -> str:
    """Extract readable title + markdown/table text from a Feishu Card 1.0/2.0 payload."""
    if not isinstance(card_content, dict):
        return ""
    parts: list[str] = []
    header = card_content.get("header")
    if isinstance(header, dict):
        title_obj = header.get("title")
        if isinstance(title_obj, dict):
            t = str(title_obj.get("content") or "").strip()
            if t:
                parts.append(f"【{t}】")
    elif isinstance(card_content.get("title"), str):
        t = card_content["title"].strip()
        if t:
            parts.append(f"【{t}】")

    body = card_content.get("body")
    elements = body.get("elements") if isinstance(body, dict) else card_content.get("elements")

    def _walk(node) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        tag = str(node.get("tag") or "")
        if tag in ("markdown", "lark_md", "plain_text"):
            txt = str(node.get("content") or "").strip()
            if txt and txt not in CARD_FALLBACK_STUBS:
                parts.append(txt)
            return
        if tag == "text":
            txt = str(node.get("text") or "").strip()
            if txt and txt not in CARD_FALLBACK_STUBS:
                parts.append(txt)
            return
        if tag == "table":
            cols = [
                str(c.get("display_name") or c.get("name") or "").strip()
                for c in (node.get("columns") or [])
                if isinstance(c, dict)
            ]
            col_keys = [
                str(c.get("name") or "").strip()
                for c in (node.get("columns") or [])
                if isinstance(c, dict)
            ]
            if cols:
                parts.append(" | ".join(cols))
            for row in (node.get("rows") or [])[:30]:
                if isinstance(row, dict):
                    vals = [str(row.get(k, "")).strip() for k in col_keys]
                    parts.append(" | ".join(vals))
            return
        if isinstance(node.get("text"), dict):
            _walk(node["text"])
        if isinstance(node.get("elements"), list):
            _walk(node["elements"])
        if isinstance(node.get("columns"), list) and tag != "table":
            _walk(node["columns"])

    _walk(elements)
    return "\n".join(p for p in parts if p).strip()


def compact_notify_snippet(content: str, *, max_chars: int = 90) -> str:
    """Flatten a markdown notification body into a single concise preview line."""
    pieces: list[str] = []
    for raw_ln in (content or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if re.fullmatch(r"[\|\s:\-]+", ln):
            continue
        ln = re.sub(r"^\|\s*|\s*\|$", "", ln)
        ln = re.sub(r"\s*\|\s*", " / ", ln)
        ln = re.sub(r"[`*]+", "", ln).strip()
        if ln:
            pieces.append(ln)
    joined = "；".join(pieces)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "…"
    return joined


def format_notify_preview_md(
    notifications: list[dict] | None,
    *,
    max_items: int = 3,
    max_body_chars: int = 90,
) -> str:
    """Render a compact 1-line-per-user pre-send preview of the DM cards."""
    valid = [
        n
        for n in (notifications or [])
        if isinstance(n, dict) and str(n.get("username") or "").strip()
    ]
    if not valid:
        return ""
    lines: list[str] = ["**私聊预览**："]
    for item in valid[:max_items]:
        uname = str(item.get("username") or "").strip()
        title = str(item.get("title") or "集群操作通知").strip()
        title = re.sub(r"^WorkBuddy\s*[·・-]\s*", "", title)
        snippet = compact_notify_snippet(
            str(item.get("content") or ""), max_chars=max_body_chars
        )
        if snippet:
            lines.append(f"- `{uname}`｜{title}：{snippet}")
        else:
            lines.append(f"- `{uname}`｜{title}")
    if len(valid) > max_items:
        lines.append(f"- …另有 {len(valid) - max_items} 位同事")
    return "\n".join(lines)
