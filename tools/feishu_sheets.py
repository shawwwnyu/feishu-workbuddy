#!/usr/bin/env python3
"""Feishu Spreadsheet read/write/create-sheet tool backed by `lark-cli sheets` (user identity)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_minutes import _run_lark_cli

DEFAULT_MAX_SHEET_CHARS = int(os.environ.get("FEISHU_SHEETS_MAX_CHARS", "14000"))

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_A1_CELL_RE = re.compile(r"^[A-Za-z]{1,3}[1-9][0-9]*$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_sheet_locator(url_or_token: str) -> tuple[list[str], str, str]:
    """Parse a spreadsheet URL or token into `(cli_locator_args, hint_sheet_id, normalized_ref)`.

    Supports:
    - Wiki-mounted spreadsheet URL: `https://.../wiki/<node>?sheet=<sheet_id>`
    - Standalone spreadsheet URL: `https://.../sheets/<token>?sheet=<sheet_id>`
    - Bare spreadsheet token: `shtcn...`
    """
    raw = (url_or_token or "").strip()
    if not raw:
        raise ValueError("缺少有效的飞书电子表格链接或 spreadsheet_token。")

    url_match = _URL_RE.search(raw)
    if url_match:
        full_url = url_match.group(0).split("#", 1)[0].strip()
        parsed = urllib.parse.urlparse(full_url)
        qs = urllib.parse.parse_qs(parsed.query)
        hint_sheet_id = (qs.get("sheet") or [""])[0].strip()
        return ["--url", full_url], hint_sheet_id, full_url

    cleaned = raw.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    if not cleaned or not _TOKEN_RE.match(cleaned):
        raise ValueError(f"无法解析有效的飞书电子表格链接或 token：{url_or_token}")
    return ["--spreadsheet-token", cleaned], "", cleaned


def _resolve_identity(identity: str | None = None) -> str:
    return (identity or os.environ.get("FEISHU_SHEETS_LARK_CLI_AS", "user")).strip() or "user"


def _sheet_selector_args(
    *,
    sheet_id: str = "",
    sheet_name: str = "",
    hint_sheet_id: str = "",
) -> list[str]:
    sid = (sheet_id or "").strip()
    sname = (sheet_name or "").strip()
    if sid and sname:
        # Prefer explicit sheet_id to satisfy lark-cli XOR rule.
        return ["--sheet-id", sid]
    if sid:
        return ["--sheet-id", sid]
    if sname:
        return ["--sheet-name", sname]
    if hint_sheet_id:
        return ["--sheet-id", hint_sheet_id]
    raise ValueError("请指定目标子表的 `sheet_id` 或 `sheet_name`（可先调用 `sheet_info` 查看子表列表）。")


def _col_index_to_letters(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (1->A, 27->AA)."""
    out: list[str] = []
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def _col_letters_to_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n


def compute_end_cell(start_cell: str, row_count: int, col_count: int) -> str:
    """Compute bottom-right A1 cell for a rectangular write starting at `start_cell`."""
    cell = (start_cell or "A1").strip().upper()
    if not _A1_CELL_RE.match(cell):
        raise ValueError(f"无效的起始单元格坐标：{start_cell}（示例：A1、B3）")
    m = re.match(r"^([A-Z]+)([0-9]+)$", cell)
    assert m is not None
    start_col = _col_letters_to_index(m.group(1))
    start_row = int(m.group(2))
    end_col = _col_index_to_letters(start_col + max(col_count, 1) - 1)
    end_row = start_row + max(row_count, 1) - 1
    return f"{end_col}{end_row}"


def normalize_rows_to_cells(rows: list[list[Any]]) -> tuple[list[list[dict[str, Any]]], int, int]:
    """Convert a 2D list of scalars/formulas into rectangular `lark-cli +cells-set` payload."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("`rows` 必须是非空二维数组（每项代表一行）。")
    cleaned_rows: list[list[Any]] = []
    max_cols = 0
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("`rows` 的每一行都必须是列表。")
        cleaned_rows.append(row)
        if len(row) > max_cols:
            max_cols = len(row)
    if max_cols == 0:
        raise ValueError("`rows` 至少需要包含一列数据。")

    cells: list[list[dict[str, Any]]] = []
    for row in cleaned_rows:
        cell_row: list[dict[str, Any]] = []
        for idx in range(max_cols):
            val = row[idx] if idx < len(row) else ""
            if val is None:
                cell_row.append({"value": ""})
            elif isinstance(val, str) and val.startswith("=") and len(val) > 1:
                cell_row.append({"formula": val})
            elif isinstance(val, (bool, int, float, str)):
                cell_row.append({"value": val})
            else:
                cell_row.append({"value": str(val)})
        cells.append(cell_row)
    return cells, len(cells), max_cols


def workbook_info(url_or_token: str, *, identity: str | None = None) -> dict[str, Any]:
    """Inspect a Feishu spreadsheet's sub-sheets and metadata."""
    locator_args, hint_sheet_id, ref = parse_sheet_locator(url_or_token)
    resolved_identity = _resolve_identity(identity)
    args = [
        "sheets",
        "+workbook-info",
        *locator_args,
        "--as",
        resolved_identity,
        "--format",
        "json",
    ]
    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        timeout=60,
        domain="sheets",
        action_label="飞书电子表格",
    )
    raw_sheets = data.get("sheets") or []
    sheets: list[dict[str, Any]] = []
    if isinstance(raw_sheets, list):
        for sh in raw_sheets:
            if not isinstance(sh, dict):
                continue
            grid = sh.get("grid_properties") if isinstance(sh.get("grid_properties"), dict) else {}
            sheets.append(
                {
                    "sheet_id": sh.get("sheet_id") or "",
                    "sheet_name": sh.get("sheet_name") or sh.get("title") or "",
                    "index": sh.get("index"),
                    "resource_type": sh.get("resource_type") or "sheet",
                    "hidden": bool(sh.get("is_hidden") if "is_hidden" in sh else sh.get("hidden")),
                    "row_count": sh.get("row_count") or grid.get("row_count"),
                    "column_count": sh.get("column_count") or grid.get("column_count"),
                }
            )
    return {
        "ref": ref,
        "spreadsheet_token": data.get("token") or data.get("spreadsheet_token") or "",
        "title": data.get("title") or "",
        "hint_sheet_id": hint_sheet_id,
        "identity": resolved_identity,
        "sheet_count": len(sheets),
        "sheets": sheets,
    }


def read_sheet(
    url_or_token: str,
    *,
    sheet_id: str = "",
    sheet_name: str = "",
    range_a1: str = "",
    max_chars: int = DEFAULT_MAX_SHEET_CHARS,
    identity: str | None = None,
) -> dict[str, Any]:
    """Read cells from a sub-sheet as CSV via `lark-cli sheets +csv-get`."""
    locator_args, hint_sheet_id, ref = parse_sheet_locator(url_or_token)
    selector_args = _sheet_selector_args(
        sheet_id=sheet_id,
        sheet_name=sheet_name,
        hint_sheet_id=hint_sheet_id,
    )
    resolved_identity = _resolve_identity(identity)
    clamped_chars = max(1000, min(int(max_chars or DEFAULT_MAX_SHEET_CHARS), 24000))

    args = [
        "sheets",
        "+csv-get",
        *locator_args,
        *selector_args,
        "--as",
        resolved_identity,
        "--format",
        "json",
        "--max-chars",
        str(clamped_chars),
    ]
    if (range_a1 or "").strip():
        args.extend(["--range", range_a1.strip()])

    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        timeout=60,
        domain="sheets",
        action_label="飞书电子表格",
    )
    return {
        "ref": ref,
        "spreadsheet_token": data.get("token") or data.get("spreadsheet_token") or "",
        "title": data.get("title") or "",
        "sheet_id": data.get("sheet_id") or sheet_id or hint_sheet_id,
        "sheet_name": data.get("sheet_name") or sheet_name,
        "actual_range": data.get("actual_range") or data.get("range") or range_a1,
        "row_count": data.get("row_count"),
        "col_count": data.get("col_count"),
        "identity": resolved_identity,
        "truncated": bool(data.get("truncated") or data.get("has_more")),
        "csv": str(data.get("annotated_csv") or data.get("csv") or data.get("content") or ""),
    }


def create_sheet(
    url_or_token: str,
    title: str,
    *,
    row_count: int = 200,
    col_count: int = 20,
    index: int = -1,
    identity: str | None = None,
) -> dict[str, Any]:
    """Create a new sub-sheet tab inside an existing spreadsheet."""
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("新建子表必须提供非空的 `title`。")
    locator_args, _, ref = parse_sheet_locator(url_or_token)
    resolved_identity = _resolve_identity(identity)
    clamped_rows = max(10, min(int(row_count or 200), 50000))
    clamped_cols = max(5, min(int(col_count or 20), 200))

    args = [
        "sheets",
        "+sheet-create",
        *locator_args,
        "--title",
        clean_title,
        "--row-count",
        str(clamped_rows),
        "--col-count",
        str(clamped_cols),
        "--as",
        resolved_identity,
        "--format",
        "json",
    ]
    if int(index) >= 0:
        args.extend(["--index", str(int(index))])

    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        timeout=60,
        domain="sheets",
        action_label="飞书电子表格",
    )
    sheet_obj = data.get("sheet") if isinstance(data.get("sheet"), dict) else data
    return {
        "action": "sheet_created",
        "ref": ref,
        "sheet_id": sheet_obj.get("sheet_id") or data.get("sheet_id") or "",
        "title": sheet_obj.get("title") or clean_title,
        "identity": resolved_identity,
    }


def write_sheet_rows(
    url_or_token: str,
    rows: list[list[Any]],
    *,
    sheet_id: str = "",
    sheet_name: str = "",
    start_cell: str = "A1",
    allow_overwrite: bool = True,
    identity: str | None = None,
) -> dict[str, Any]:
    """Write a 2D list of values/formulas starting at `start_cell` via `lark-cli sheets +cells-set`."""
    locator_args, hint_sheet_id, ref = parse_sheet_locator(url_or_token)
    selector_args = _sheet_selector_args(
        sheet_id=sheet_id,
        sheet_name=sheet_name,
        hint_sheet_id=hint_sheet_id,
    )
    cells, num_rows, num_cols = normalize_rows_to_cells(rows)
    anchor = (start_cell or "A1").strip().upper()
    end_cell = compute_end_cell(anchor, num_rows, num_cols)
    target_range = f"{anchor}:{end_cell}"
    resolved_identity = _resolve_identity(identity)

    args = [
        "sheets",
        "+cells-set",
        *locator_args,
        *selector_args,
        "--range",
        anchor,
        "--cells",
        "-",
        f"--allow-overwrite={'true' if allow_overwrite else 'false'}",
        "--as",
        resolved_identity,
        "--format",
        "json",
    ]
    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        input_text=json.dumps(cells, ensure_ascii=False),
        timeout=90,
        domain="sheets",
        action_label="飞书电子表格",
    )
    return {
        "action": "written",
        "ref": ref,
        "sheet_id": data.get("sheet_id") or sheet_id or hint_sheet_id,
        "sheet_name": data.get("sheet_name") or sheet_name,
        "range": target_range,
        "rows_written": num_rows,
        "cols_written": num_cols,
        "identity": resolved_identity,
    }


def apply_styles(
    url_or_token: str,
    styles_spec: dict[str, Any],
    *,
    identity: str | None = None,
) -> dict[str, Any]:
    """Apply visual styles / column widths / freeze via `lark-cli sheets +styles-put`."""
    locator_args, _, ref = parse_sheet_locator(url_or_token)
    resolved_identity = _resolve_identity(identity)
    args = [
        "sheets",
        "+styles-put",
        *locator_args,
        "--styles",
        "-",
        "--as",
        resolved_identity,
        "--format",
        "json",
    ]
    data = _run_lark_cli(
        args,
        identity=resolved_identity,
        input_text=json.dumps(styles_spec, ensure_ascii=False),
        timeout=60,
        domain="sheets",
        action_label="飞书电子表格",
    )
    return {
        "action": "styled",
        "ref": ref,
        "identity": resolved_identity,
        "data": data,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu Spreadsheet helper CLI (via lark-cli)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="List sub-sheets and metadata")
    p_info.add_argument("--url", required=True, help="Spreadsheet URL or token")
    p_info.add_argument("--as", dest="identity", default=None)

    p_read = sub.add_parser("read", help="Read sub-sheet cells as CSV")
    p_read.add_argument("--url", required=True)
    p_read.add_argument("--sheet-id", default="")
    p_read.add_argument("--sheet-name", default="")
    p_read.add_argument("--range", dest="range_a1", default="")
    p_read.add_argument("--max-chars", type=int, default=DEFAULT_MAX_SHEET_CHARS)
    p_read.add_argument("--as", dest="identity", default=None)

    p_create = sub.add_parser("create-sheet", help="Create a new sub-sheet tab")
    p_create.add_argument("--url", required=True)
    p_create.add_argument("--title", required=True)
    p_create.add_argument("--row-count", type=int, default=200)
    p_create.add_argument("--col-count", type=int, default=20)
    p_create.add_argument("--index", type=int, default=-1)
    p_create.add_argument("--as", dest="identity", default=None)

    p_write = sub.add_parser("write", help="Write 2D JSON rows into a sub-sheet")
    p_write.add_argument("--url", required=True)
    p_write.add_argument("--sheet-id", default="")
    p_write.add_argument("--sheet-name", default="")
    p_write.add_argument("--start-cell", default="A1")
    p_write.add_argument("--rows-json", required=True, help="JSON 2D array or @file path")
    p_write.add_argument("--no-overwrite", action="store_true")
    p_write.add_argument("--as", dest="identity", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            result = workbook_info(args.url, identity=args.identity)
        elif args.command == "read":
            result = read_sheet(
                args.url,
                sheet_id=args.sheet_id,
                sheet_name=args.sheet_name,
                range_a1=args.range_a1,
                max_chars=args.max_chars,
                identity=args.identity,
            )
        elif args.command == "create-sheet":
            result = create_sheet(
                args.url,
                args.title,
                row_count=args.row_count,
                col_count=args.col_count,
                index=args.index,
                identity=args.identity,
            )
        elif args.command == "write":
            raw_rows = args.rows_json
            if raw_rows.startswith("@"):
                rows = json.loads(Path(raw_rows[1:]).read_text(encoding="utf-8"))
            else:
                rows = json.loads(raw_rows)
            result = write_sheet_rows(
                args.url,
                rows,
                sheet_id=args.sheet_id,
                sheet_name=args.sheet_name,
                start_cell=args.start_cell,
                allow_overwrite=not args.no_overwrite,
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
