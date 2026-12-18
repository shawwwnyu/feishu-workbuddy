#!/usr/bin/env python3
"""CLI tool for Feishu Wiki knowledge base operations (create/read/update/append/move/delete/list)."""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_api import FeishuAPIError, api_request

DEFAULT_WIKI_BASE_URL = os.environ.get(
    "FEISHU_WIKI_BASE_URL", "https://feishu.cn/wiki"
).rstrip("/")
DEFAULT_SPACE_ID = os.environ.get("FEISHU_WIKI_SPACE_ID", "")
DEFAULT_ROOT_TOKEN = os.environ.get("FEISHU_WIKI_ROOT_TOKEN", "")

_WIKI_URL_RE = re.compile(r"/wiki/([A-Za-z0-9]+)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^\d+\.\s+(.*)$")
_BULLET_RE = re.compile(r"^[-*•]\s+(.*)$")
_DOCX_XML_PREFIX_RE = re.compile(
    r"^\s*<(?:title|h[1-9]|p|callout|table|ul|ol|checkbox|blockquote|grid|hr|pre|whiteboard)\b",
    re.IGNORECASE,
)

logger = logging.getLogger("feishu-workbuddy.wiki")

# Feishu Docx block_type constants
_BLOCK_TEXT = 2
_BLOCK_HEADING_BASE = 2  # heading1=3 .. heading6=8
_BLOCK_BULLET = 12
_BLOCK_ORDERED = 13
_BLOCK_CODE = 14


def normalize_node_token(token_or_url: str | None) -> str:
    raw = (token_or_url or DEFAULT_ROOT_TOKEN).strip()
    match = _WIKI_URL_RE.search(raw)
    return match.group(1) if match else raw


def wiki_url(node_token: str) -> str:
    return f"{DEFAULT_WIKI_BASE_URL}/{node_token}"


_ctx_allowed_root: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "feishu_wiki_allowed_root", default=None
)
_ctx_space_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "feishu_wiki_space_id", default=None
)


@contextlib.contextmanager
def wiki_scope_context(
    *, allowed_root: str | None = None, space_id: str | None = None
) -> Iterator[None]:
    """Thread/request-safe override for wiki root subtree and space_id."""
    tok_root = _ctx_allowed_root.set(allowed_root)
    tok_space = _ctx_space_id.set(space_id)
    try:
        yield
    finally:
        _ctx_allowed_root.reset(tok_root)
        _ctx_space_id.reset(tok_space)


def allowed_root_token() -> str:
    ctx_val = _ctx_allowed_root.get()
    raw = (
        ctx_val
        if ctx_val is not None
        else os.environ.get("FEISHU_WIKI_ALLOWED_ROOT_TOKEN", "")
    ).strip()
    return normalize_node_token(raw) if raw else ""


def effective_space_id(space_id: str | None = None) -> str:
    if space_id:
        return space_id
    ctx_space = (_ctx_space_id.get() or "").strip()
    if ctx_space:
        return ctx_space
    return os.environ.get("FEISHU_WIKI_SPACE_ID", DEFAULT_SPACE_ID)


def enforce_wiki_scope(node_token: str, *, allowed_root: str | None = None) -> None:
    """Verify node_token is equal to or a descendant of the allowed wiki root."""
    root = normalize_node_token(allowed_root) if allowed_root else allowed_root_token()
    if not root:
        return
    target = normalize_node_token(node_token)
    if target == root:
        return
    current = target
    visited: set[str] = set()
    for _ in range(16):
        if current in visited:
            break
        visited.add(current)
        node = get_node(current)
        parent = str(node.get("parent_node_token") or "").strip()
        if not parent:
            break
        if parent == root:
            return
        current = parent
    raise FeishuAPIError(
        f"权限拒绝：知识库节点 `{target}` 不在当前群允许的根目录 `{root}` 范围内。"
    )


def get_node(node_token: str) -> dict[str, Any]:
    token = normalize_node_token(node_token)
    data = api_request("GET", "/wiki/v2/spaces/get_node", params={"token": token})
    node = data.get("node") or {}
    if not node:
        raise FeishuAPIError(f"未找到知识库节点：{token}")
    node["url"] = wiki_url(node.get("node_token", token))
    return node


def list_children(
    space_id: str,
    parent_node_token: str | None = None,
    *,
    recursive: bool = False,
    max_depth: int = 3,
    _depth: int = 0,
) -> list[dict[str, Any]]:
    if _depth == 0:
        scoped_root = allowed_root_token()
        if scoped_root:
            if not parent_node_token:
                parent_node_token = scoped_root
            else:
                enforce_wiki_scope(parent_node_token, allowed_root=scoped_root)
    items: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {"page_size": 50}
        if parent_node_token:
            params["parent_node_token"] = parent_node_token
        if page_token:
            params["page_token"] = page_token
        data = api_request("GET", f"/wiki/v2/spaces/{space_id}/nodes", params=params)
        for item in data.get("items") or []:
            entry = {
                "node_token": item.get("node_token"),
                "obj_token": item.get("obj_token"),
                "obj_type": item.get("obj_type"),
                "title": item.get("title"),
                "parent_node_token": item.get("parent_node_token"),
                "has_child": bool(item.get("has_child")),
                "url": wiki_url(item.get("node_token", "")),
            }
            if recursive and entry["has_child"] and _depth + 1 < max_depth:
                entry["children"] = list_children(
                    space_id,
                    entry["node_token"],
                    recursive=True,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                )
            items.append(entry)
        if not data.get("has_more"):
            break
        page_token = data.get("page_token")
        if not page_token:
            break
    return items


_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`)")


def _inline_text_elements(text: str) -> list[dict[str, Any]]:
    """Parse inline **bold** and `code` spans into Feishu Docx text_run elements."""
    if not text:
        return [{"text_run": {"content": ""}}]
    elements: list[dict[str, Any]] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            elements.append({"text_run": {"content": text[pos : match.start()]}})
        token = match.group(0)
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            elements.append(
                {
                    "text_run": {
                        "content": token[2:-2],
                        "text_element_style": {"bold": True},
                    }
                }
            )
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            elements.append(
                {
                    "text_run": {
                        "content": token[1:-1],
                        "text_element_style": {"inline_code": True},
                    }
                }
            )
        else:
            elements.append({"text_run": {"content": token}})
        pos = match.end()
    if pos < len(text):
        elements.append({"text_run": {"content": text[pos:]}})
    return elements or [{"text_run": {"content": text}}]


def markdown_to_blocks(content: str) -> list[dict[str, Any]]:
    """Convert Markdown text into Feishu Docx block payloads."""
    blocks: list[dict[str, Any]] = []
    lines = content.replace("\r\n", "\n").split("\n")
    in_code = False
    code_lines: list[str] = []

    def _text_elements(text: str, *, parse_inline: bool = True) -> list[dict[str, Any]]:
        if not parse_inline:
            return [{"text_run": {"content": text}}]
        return _inline_text_elements(text)

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                blocks.append(
                    {
                        "block_type": _BLOCK_CODE,
                        "code": {
                            "elements": _text_elements(
                                "\n".join(code_lines), parse_inline=False
                            ),
                            "style": {"language": 1},
                        },
                    }
                )
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = min(len(heading_match.group(1)), 6)
            text = heading_match.group(2).strip()
            blocks.append(
                {
                    "block_type": _BLOCK_HEADING_BASE + level,
                    f"heading{level}": {"elements": _text_elements(text)},
                }
            )
            continue

        bullet_match = _BULLET_RE.match(stripped)
        if bullet_match:
            blocks.append(
                {
                    "block_type": _BLOCK_BULLET,
                    "bullet": {"elements": _text_elements(bullet_match.group(1).strip())},
                }
            )
            continue

        ordered_match = _ORDERED_RE.match(stripped)
        if ordered_match:
            blocks.append(
                {
                    "block_type": _BLOCK_ORDERED,
                    "ordered": {
                        "elements": _text_elements(ordered_match.group(1).strip())
                    },
                }
            )
            continue

        blocks.append(
            {
                "block_type": _BLOCK_TEXT,
                "text": {"elements": _text_elements(line)},
            }
        )

    if in_code and code_lines:
        blocks.append(
            {
                "block_type": _BLOCK_CODE,
                "code": {
                    "elements": _text_elements("\n".join(code_lines), parse_inline=False),
                    "style": {"language": 1},
                },
            }
        )
    return blocks


def detect_doc_format(content: str) -> str:
    """Detect whether content is Feishu DocxXML (`xml`) or Markdown (`markdown`)."""
    return "xml" if _DOCX_XML_PREFIX_RE.match(content or "") else "markdown"


def _resolve_lark_cli() -> str | None:
    mode = os.environ.get("FEISHU_WIKI_RENDERER", "auto").strip().lower()
    if mode in ("api", "off", "false", "0"):
        return None
    found = shutil.which("lark-cli")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "lark-cli"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


def _write_via_lark_cli(
    obj_token: str,
    content: str,
    *,
    mode: str = "overwrite",
) -> dict[str, Any] | None:
    """Write rich DocxXML or Markdown content via `lark-cli docs +update`.

    Returns metadata dict on success, or None when unavailable/failed so caller can fall back.
    """
    cli_bin = _resolve_lark_cli()
    if not cli_bin or not obj_token or not content.strip():
        return None
    doc_format = detect_doc_format(content)
    identity = os.environ.get("FEISHU_WIKI_LARK_CLI_AS", "user").strip() or "user"
    cmd = [
        cli_bin,
        "docs",
        "+update",
        "--doc",
        obj_token,
        "--command",
        mode,
        "--doc-format",
        doc_format,
        "--content",
        "-",
        "--as",
        identity,
    ]
    env = os.environ.copy()
    env.setdefault("LARK_CLI_NO_PROXY_WARN", "1")
    try:
        proc = subprocess.run(
            cmd,
            input=content,
            text=True,
            capture_output=True,
            timeout=60,
            env=env,
        )
    except Exception as exc:
        logger.warning("lark-cli docs +update failed to launch (%s); falling back to API blocks", exc)
        return None

    if proc.returncode != 0:
        logger.warning(
            "lark-cli docs +update exited %s (%s); falling back to API blocks",
            proc.returncode,
            (proc.stderr or proc.stdout or "").strip()[:300],
        )
        return None

    raw_out = (proc.stdout or "").strip()
    try:
        parsed = json.loads(raw_out) if raw_out else {}
    except json.JSONDecodeError:
        # Handle occasional non-JSON warning prefixes before the JSON object.
        start = raw_out.find("{")
        parsed = json.loads(raw_out[start:]) if start >= 0 else {}
    if not isinstance(parsed, dict) or not parsed.get("ok"):
        logger.warning(
            "lark-cli docs +update returned non-ok response (%s); falling back to API blocks",
            raw_out[:300],
        )
        return None
    return {
        "renderer": f"lark-cli:{doc_format}",
        "doc_format": doc_format,
        "revision_id": (parsed.get("data") or {}).get("revision_id"),
    }


def _append_blocks(obj_token: str, blocks: list[dict[str, Any]]) -> int:
    """Append blocks to a Docx document in batches of 50 (Feishu API limit)."""
    inserted = 0
    for idx in range(0, len(blocks), 50):
        batch = blocks[idx : idx + 50]
        api_request(
            "POST",
            f"/docx/v1/documents/{obj_token}/blocks/{obj_token}/children",
            json_body={"children": batch, "index": -1},
        )
        inserted += len(batch)
    return inserted


def _clear_document_blocks(obj_token: str) -> int:
    """Remove all top-level child blocks from a Docx document."""
    root = api_request("GET", f"/docx/v1/documents/{obj_token}/blocks/{obj_token}")
    block = root.get("block") or {}
    children = block.get("children") or []
    count = len(children)
    if count > 0:
        api_request(
            "DELETE",
            f"/docx/v1/documents/{obj_token}/blocks/{obj_token}/children/batch_delete",
            json_body={"start_index": 0, "end_index": count},
        )
    return count


def read_page(node_token: str) -> dict[str, Any]:
    enforce_wiki_scope(node_token)
    node = get_node(node_token)
    obj_token = node.get("obj_token")
    obj_type = node.get("obj_type")
    if obj_type != "docx":
        note = f"该节点类型为 {obj_type}，当前仅支持读取 docx 正文。"
        if obj_type == "sheet":
            note = (
                "该知识库节点是一个飞书电子表格（sheet），请改用 "
                "`sheet_info` / `sheet_read` / `sheet_create` / `sheet_write` 工具读写。"
            )
        return {
            "node_token": node.get("node_token"),
            "obj_token": obj_token,
            "obj_type": obj_type,
            "title": node.get("title"),
            "url": node.get("url"),
            "content": "",
            "note": note,
        }
    raw = api_request("GET", f"/docx/v1/documents/{obj_token}/raw_content")
    return {
        "node_token": node.get("node_token"),
        "obj_token": obj_token,
        "obj_type": obj_type,
        "title": node.get("title"),
        "url": node.get("url"),
        "content": raw.get("content", ""),
    }


def create_page(
    title: str,
    *,
    content: str = "",
    parent_node_token: str | None = None,
    space_id: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "obj_type": "docx",
        "node_type": "origin",
        "title": title,
    }
    scoped_root = allowed_root_token()
    if scoped_root:
        if not parent_node_token:
            parent_node_token = scoped_root
        else:
            enforce_wiki_scope(parent_node_token, allowed_root=scoped_root)
    resolved_parent = ""
    if parent_node_token:
        parent = get_node(parent_node_token)
        resolved_space_id = space_id or parent["space_id"]
        resolved_parent = parent["node_token"]
        body["parent_node_token"] = resolved_parent
    else:
        resolved_space_id = space_id or DEFAULT_SPACE_ID or get_node(DEFAULT_ROOT_TOKEN)["space_id"]

    created = api_request(
        "POST",
        f"/wiki/v2/spaces/{resolved_space_id}/nodes",
        json_body=body,
    )
    node = created.get("node") or {}
    new_node_token = node.get("node_token", "")
    obj_token = node.get("obj_token", "")

    blocks_inserted = 0
    renderer = "api:blocks"
    if content.strip() and obj_token:
        cli_res = _write_via_lark_cli(obj_token, content, mode="overwrite")
        if cli_res is not None:
            renderer = cli_res["renderer"]
            blocks_inserted = -1
        else:
            blocks = markdown_to_blocks(content)
            blocks_inserted = _append_blocks(obj_token, blocks)

    return {
        "action": "created",
        "space_id": resolved_space_id,
        "parent_node_token": resolved_parent or node.get("parent_node_token", ""),
        "node_token": new_node_token,
        "obj_token": obj_token,
        "title": title,
        "renderer": renderer,
        "blocks_inserted": blocks_inserted,
        "url": wiki_url(new_node_token),
    }


def append_page(node_token: str, content: str) -> dict[str, Any]:
    enforce_wiki_scope(node_token)
    node = get_node(node_token)
    if node.get("obj_type") != "docx":
        raise FeishuAPIError(f"节点类型 {node.get('obj_type')} 不支持追加正文。")
    cli_res = _write_via_lark_cli(node["obj_token"], content, mode="append")
    if cli_res is not None:
        return {
            "action": "appended",
            "node_token": node["node_token"],
            "obj_token": node["obj_token"],
            "title": node.get("title"),
            "renderer": cli_res["renderer"],
            "blocks_inserted": -1,
            "url": node["url"],
        }
    blocks = markdown_to_blocks(content)
    inserted = _append_blocks(node["obj_token"], blocks)
    return {
        "action": "appended",
        "node_token": node["node_token"],
        "obj_token": node["obj_token"],
        "title": node.get("title"),
        "renderer": "api:blocks",
        "blocks_inserted": inserted,
        "url": node["url"],
    }


def update_page(
    node_token: str,
    *,
    title: str | None = None,
    content: str | None = None,
) -> dict[str, Any]:
    enforce_wiki_scope(node_token)
    node = get_node(node_token)
    space_id = node["space_id"]
    resolved_token = node["node_token"]
    obj_token = node["obj_token"]

    result: dict[str, Any] = {
        "action": "updated",
        "node_token": resolved_token,
        "obj_token": obj_token,
        "title": title or node.get("title"),
        "url": node["url"],
    }

    if title:
        api_request(
            "POST",
            f"/wiki/v2/spaces/{space_id}/nodes/{resolved_token}/update_title",
            json_body={"title": title},
        )
        result["title_updated"] = True

    if content is not None:
        if node.get("obj_type") != "docx":
            raise FeishuAPIError(f"节点类型 {node.get('obj_type')} 不支持修改正文。")
        cli_res = _write_via_lark_cli(obj_token, content, mode="overwrite")
        if cli_res is not None:
            result["renderer"] = cli_res["renderer"]
            result["blocks_inserted"] = -1
        else:
            removed = _clear_document_blocks(obj_token)
            blocks = markdown_to_blocks(content)
            inserted = _append_blocks(obj_token, blocks)
            result["renderer"] = "api:blocks"
            result["blocks_removed"] = removed
            result["blocks_inserted"] = inserted

    return result


def move_page(
    node_token: str,
    target_parent_token: str,
    *,
    target_space_id: str | None = None,
) -> dict[str, Any]:
    enforce_wiki_scope(node_token)
    enforce_wiki_scope(target_parent_token)
    node = get_node(node_token)
    target_parent = get_node(target_parent_token)
    space_id = node["space_id"]
    body: dict[str, Any] = {
        "target_parent_token": target_parent["node_token"],
        "target_space_id": target_space_id or target_parent["space_id"],
    }
    moved = api_request(
        "POST",
        f"/wiki/v2/spaces/{space_id}/nodes/{node['node_token']}/move",
        json_body=body,
    )
    moved_node = moved.get("node") or node
    return {
        "action": "moved",
        "node_token": moved_node.get("node_token", node["node_token"]),
        "target_parent_token": target_parent["node_token"],
        "title": moved_node.get("title", node.get("title")),
        "url": wiki_url(moved_node.get("node_token", node["node_token"])),
    }


def delete_page(node_token: str) -> dict[str, Any]:
    enforce_wiki_scope(node_token)
    node = get_node(node_token)
    obj_token = node["obj_token"]
    obj_type = node.get("obj_type", "docx")
    # Feishu Wiki v2 removes a wiki node when its underlying Drive file is deleted.
    data = api_request(
        "DELETE",
        f"/drive/v1/files/{obj_token}",
        params={"type": obj_type},
    )
    return {
        "action": "deleted",
        "node_token": node["node_token"],
        "obj_token": obj_token,
        "obj_type": obj_type,
        "title": node.get("title"),
        "task_id": data.get("task_id"),
    }


def _read_content_arg(content: str | None, content_file: str | None) -> str | None:
    if content_file:
        return Path(content_file).read_text(encoding="utf-8")
    return content


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu Wiki knowledge base CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Get wiki node metadata")
    p_info.add_argument("--node-token", default=DEFAULT_ROOT_TOKEN)

    p_list = sub.add_parser("list", help="List pages in the wiki space or under a node")
    p_list.add_argument("--node-token", default=None)
    p_list.add_argument("--space-id", default=DEFAULT_SPACE_ID)
    p_list.add_argument("--recursive", action="store_true")
    p_list.add_argument("--max-depth", type=int, default=3)

    p_read = sub.add_parser("read", help="Read a wiki page's content")
    p_read.add_argument("--node-token", required=True)

    p_create = sub.add_parser("create", help="Create a new wiki page")
    p_create.add_argument("--title", required=True)
    p_create.add_argument("--content", default="")
    p_create.add_argument("--content-file", default=None)
    p_create.add_argument("--parent-node-token", default=None)
    p_create.add_argument("--space-id", default=DEFAULT_SPACE_ID)

    p_append = sub.add_parser("append", help="Append content to an existing wiki page")
    p_append.add_argument("--node-token", required=True)
    p_append.add_argument("--content", default=None)
    p_append.add_argument("--content-file", default=None)

    p_update = sub.add_parser("update", help="Update a wiki page title and/or replace content")
    p_update.add_argument("--node-token", required=True)
    p_update.add_argument("--title", default=None)
    p_update.add_argument("--content", default=None)
    p_update.add_argument("--content-file", default=None)

    p_move = sub.add_parser("move", help="Move a wiki page under another parent node")
    p_move.add_argument("--node-token", required=True)
    p_move.add_argument("--target-parent-token", required=True)
    p_move.add_argument("--target-space-id", default=None)

    p_delete = sub.add_parser("delete", help="Delete a wiki page")
    p_delete.add_argument("--node-token", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            result: Any = get_node(args.node_token)
        elif args.command == "list":
            if args.node_token:
                node = get_node(args.node_token)
                result = {
                    "root": {
                        "node_token": node["node_token"],
                        "title": node.get("title"),
                        "space_id": node["space_id"],
                        "url": node["url"],
                    },
                    "items": list_children(
                        node["space_id"],
                        node["node_token"],
                        recursive=args.recursive,
                        max_depth=args.max_depth,
                    ),
                }
            else:
                space_id = args.space_id or get_node(DEFAULT_ROOT_TOKEN)["space_id"]
                result = {
                    "space_id": space_id,
                    "items": list_children(
                        space_id,
                        None,
                        recursive=args.recursive,
                        max_depth=args.max_depth,
                    ),
                }
        elif args.command == "read":
            result = read_page(args.node_token)
        elif args.command == "create":
            text = _read_content_arg(args.content, args.content_file) or ""
            result = create_page(
                args.title,
                content=text,
                parent_node_token=args.parent_node_token,
                space_id=args.space_id,
            )
        elif args.command == "append":
            text = _read_content_arg(args.content, args.content_file)
            if not text:
                raise ValueError("append 需要提供 --content 或 --content-file")
            result = append_page(args.node_token, text)
        elif args.command == "update":
            text = _read_content_arg(args.content, args.content_file)
            if not args.title and text is None:
                raise ValueError("update 至少需要提供 --title、--content 或 --content-file 之一")
            result = update_page(args.node_token, title=args.title, content=text)
        elif args.command == "move":
            result = move_page(
                args.node_token,
                args.target_parent_token,
                target_space_id=args.target_space_id,
            )
        elif args.command == "delete":
            result = delete_page(args.node_token)
        else:
            raise ValueError(f"Unsupported command: {args.command}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
