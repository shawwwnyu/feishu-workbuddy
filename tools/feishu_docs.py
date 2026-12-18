#!/usr/bin/env python3
"""Feishu Cloud Doc reader (`/docx/`, `/docs/`, `/wiki/`) backed by `lark-cli docs +fetch` (user identity)."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_minutes import _run_lark_cli

DEFAULT_MAX_DOC_CHARS = int(os.environ.get("FEISHU_DOC_MAX_CHARS", "16000"))

_DOC_URL_RE = re.compile(
    r"https?://[^\s)\]>\"']+/(?:docx|docs|wiki)/([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_TITLE_TAG_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_MINUTES_LINK_RE = re.compile(
    r"https?://[^\s\"'<>]+/minutes/([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def normalize_doc_target(doc_or_url: str) -> tuple[str, str]:
    """Normalize a Feishu doc URL or token and return `(clean_target, doc_token)`."""
    raw = (doc_or_url or "").strip()
    if not raw:
        raise ValueError("缺少有效的飞书文档链接或 document_id。")

    match = _DOC_URL_RE.search(raw)
    if match:
        clean_url = match.group(0).split("?", 1)[0].split("#", 1)[0].rstrip("/")
        return clean_url, match.group(1)

    cleaned = raw.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    if not cleaned or not _TOKEN_RE.match(cleaned):
        raise ValueError(f"无法解析有效的飞书文档链接或 token：{doc_or_url}")
    return cleaned, cleaned


def _extract_title(content: str) -> str:
    m = _TITLE_TAG_RE.search(content or "")
    if not m:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()


def _tenant_base_url() -> str:
    return os.environ.get("FEISHU_TENANT_BASE_URL", "https://your-tenant.feishu.cn").rstrip("/")


def _extract_linked_minutes(content: str) -> list[str]:
    seen: list[str] = []
    base = _tenant_base_url()
    for match in _MINUTES_LINK_RE.finditer(content or ""):
        token = match.group(1)
        url = f"{base}/minutes/{token}"
        if url not in seen:
            seen.append(url)
    return seen


def read_doc(
    doc_or_url: str,
    *,
    max_chars: int = DEFAULT_MAX_DOC_CHARS,
    identity: str | None = None,
) -> dict[str, Any]:
    """Read a Feishu cloud document (`/docx/`, `/docs/`, or `/wiki/`) via `lark-cli docs +fetch`."""
    target, fallback_token = normalize_doc_target(doc_or_url)
    resolved_identity = (
        identity or os.environ.get("FEISHU_DOCS_LARK_CLI_AS", "user")
    ).strip() or "user"
    clamped_chars = max(1000, min(int(max_chars or DEFAULT_MAX_DOC_CHARS), 24000))

    args = [
        "docs",
        "+fetch",
        "--doc",
        target,
        "--as",
        resolved_identity,
        "--format",
        "json",
    ]
    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        timeout=90,
        domain="docs",
        action_label="飞书云文档",
    )
    doc = data.get("document") if isinstance(data.get("document"), dict) else data
    raw_content = str(doc.get("content") or doc.get("markdown") or "").strip()
    title = str(doc.get("title") or "").strip() or _extract_title(raw_content)
    doc_id = str(doc.get("document_id") or fallback_token)
    linked_minutes = _extract_linked_minutes(raw_content)

    total_chars = len(raw_content)
    truncated = False
    content = raw_content
    if clamped_chars > 0 and total_chars > clamped_chars:
        content = (
            raw_content[:clamped_chars]
            + f"\n...(文档共 {total_chars} 字，已截取前 {clamped_chars} 字)"
        )
        truncated = True

    return {
        "document_id": doc_id,
        "title": title,
        "url": target if target.startswith("http") else f"{_tenant_base_url()}/docx/{doc_id}",
        "revision_id": doc.get("revision_id"),
        "identity": resolved_identity,
        "content": content,
        "total_chars": total_chars,
        "truncated": truncated,
        "linked_minutes": linked_minutes,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu Cloud Doc reader CLI (via lark-cli)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_read = sub.add_parser("read", help="Fetch a Feishu cloud document (/docx/, /docs/, /wiki/)")
    p_read.add_argument("--doc", required=True, help="Feishu document URL or token")
    p_read.add_argument("--max-chars", type=int, default=DEFAULT_MAX_DOC_CHARS)
    p_read.add_argument("--as", dest="identity", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "read":
            result = read_doc(
                args.doc,
                max_chars=args.max_chars,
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
