"""Download and parse Feishu message image & file attachments for WorkBuddy."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

MAX_ATTACHMENT_BYTES = int(os.environ.get("FEISHU_MAX_ATTACHMENT_BYTES", str(20 * 1024 * 1024)))
MAX_IMAGE_INLINE_BYTES = int(os.environ.get("FEISHU_MAX_IMAGE_INLINE_BYTES", str(8 * 1024 * 1024)))
MAX_EXTRACTED_FILE_CHARS = int(os.environ.get("FEISHU_MAX_FILE_CHARS", "24000"))
PENDING_ATTACHMENT_TTL_SECONDS = max(60, int(os.environ.get("FEISHU_ATTACHMENT_TTL_SECONDS", "1800")))
MAX_PENDING_ATTACHMENTS = max(1, min(10, int(os.environ.get("FEISHU_MAX_PENDING_ATTACHMENTS", "5"))))

_IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".csv",
        ".tsv",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".log",
        ".diff",
        ".patch",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".rb",
        ".php",
        ".tex",
        ".bib",
        ".r",
        ".ipynb",
        ".dockerfile",
        ".gitignore",
    }
)


@dataclass(frozen=True)
class AttachmentRef:
    kind: str  # "image" or "file"
    key: str
    filename: str = ""


def extract_message_attachments(message_type: str, raw_content: str) -> list[AttachmentRef]:
    """Extract image/file resource references from Feishu `image`, `file`, or `post` payloads."""
    if not raw_content:
        return []
    try:
        payload = json.loads(raw_content)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []

    msg_type = (message_type or "").strip().lower()
    if msg_type == "image":
        key = str(payload.get("image_key") or "").strip()
        return [AttachmentRef(kind="image", key=key, filename=f"{key}.png")] if key else []

    if msg_type == "file":
        key = str(payload.get("file_key") or "").strip()
        name = str(payload.get("file_name") or "").strip() or key
        return [AttachmentRef(kind="file", key=key, filename=name)] if key else []

    if msg_type == "post":
        body = payload
        if "content" not in body and "title" not in body:
            for locale in ("zh_cn", "en_us", "ja_jp"):
                if isinstance(body.get(locale), dict):
                    body = body[locale]
                    break
            else:
                for val in body.values():
                    if isinstance(val, dict) and ("content" in val or "title" in val):
                        body = val
                        break
        refs: list[AttachmentRef] = []
        seen: set[tuple[str, str]] = set()
        for row in body.get("content") or []:
            if not isinstance(row, list):
                continue
            for item in row:
                if not isinstance(item, dict):
                    continue
                tag = str(item.get("tag") or "").lower()
                if tag == "img":
                    ikey = str(item.get("image_key") or "").strip()
                    if ikey and ("image", ikey) not in seen:
                        seen.add(("image", ikey))
                        refs.append(AttachmentRef(kind="image", key=ikey, filename=f"{ikey}.png"))
                elif tag in ("media", "file"):
                    fkey = str(item.get("file_key") or "").strip()
                    fname = str(item.get("file_name") or "").strip() or fkey
                    if fkey and ("file", fkey) not in seen:
                        seen.add(("file", fkey))
                        refs.append(AttachmentRef(kind="file", key=fkey, filename=fname))
        return refs

    return []


def detect_image_mime(raw: bytes, filename: str = "", content_type: str = "") -> str | None:
    """Detect image MIME type from magic bytes, Content-Type header, or filename."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith(b"BM"):
        return "image/bmp"

    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct.startswith("image/"):
        return ct
    ext = Path(filename or "").suffix.lower()
    return _IMAGE_EXTENSIONS.get(ext)


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def download_message_resource(
    message_id: str,
    ref: AttachmentRef,
    *,
    token: str,
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    timeout: int = 30,
) -> tuple[bytes, str]:
    """Download a Feishu message image/file resource and return ``(raw_bytes, content_type)``."""
    url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/resources/{ref.key}"
    resp = requests.get(
        url,
        params={"type": ref.kind},
        headers={"Authorization": f"Bearer {token}"},
        stream=True,
        timeout=timeout,
    )
    content_type = str(resp.headers.get("Content-Type") or "")
    if not resp.ok:
        detail = ""
        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                detail = f"code={err_json.get('code')} msg={err_json.get('msg')}"
        except ValueError:
            detail = (resp.text or "")[:300].strip()
        raise RuntimeError(
            f"下载飞书附件失败（HTTP {resp.status_code}）：{detail or resp.reason}。"
            "如提示权限不足，请检查飞书应用是否已开启消息资源读取权限（im:resource / im:message.p2p_msg:readonly）。"
        )

    # Feishu sometimes returns HTTP 200 with application/json error body
    if content_type.lower().startswith("application/json") and ref.kind == "image":
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("code") not in (None, 0):
                raise RuntimeError(
                    f"下载飞书图片失败：code={err_json.get('code')} msg={err_json.get('msg')}"
                )
        except ValueError:
            pass

    cl = resp.headers.get("Content-Length")
    if cl and str(cl).isdigit() and int(cl) > max_bytes:
        raise RuntimeError(
            f"附件 `{ref.filename or ref.key}` 大小（{format_size(int(cl))}）超过单文件上限（{format_size(max_bytes)}）。"
        )

    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(
                f"附件 `{ref.filename or ref.key}` 大小超过单文件上限（{format_size(max_bytes)}），已中止下载。"
            )
        chunks.append(chunk)
    return b"".join(chunks), content_type


def _extract_docx_text(raw: bytes) -> tuple[str, str]:
    """Extract paragraphs and tables from a `.docx` file using stdlib zipfile + XML."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find(f"{w_ns}body")
    if body is None:
        return "", "Word (.docx)"

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{w_ns}p":
            texts = [t.text for t in child.iter(f"{w_ns}t") if t.text]
            line = "".join(texts).strip()
            if line:
                blocks.append(line)
        elif child.tag == f"{w_ns}tbl":
            rows_md: list[str] = []
            for tr in child.findall(f"{w_ns}tr"):
                cells: list[str] = []
                for tc in tr.findall(f"{w_ns}tc"):
                    cell_text = " ".join(
                        "".join(t.text for t in p.iter(f"{w_ns}t") if t.text).strip()
                        for p in tc.findall(f"{w_ns}p")
                    ).strip()
                    cells.append(cell_text.replace("|", "/").replace("\n", " "))
                if cells:
                    rows_md.append("| " + " | ".join(cells) + " |")
            if rows_md:
                if len(rows_md) >= 1:
                    col_n = rows_md[0].count("|") - 1
                    rows_md.insert(1, "| " + " | ".join("---" for _ in range(max(1, col_n))) + " |")
                blocks.append("\n".join(rows_md))
    return "\n\n".join(blocks), "Word (.docx)"


def _col_letters_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _extract_xlsx_text(raw: bytes, *, max_rows_per_sheet: int = 200) -> tuple[str, str]:
    """Extract sheets and cell tables from an `.xlsx` file using stdlib zipfile + XML."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    m = f"{{{ns_main}}}"

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{m}si"):
                shared_strings.append("".join(t.text or "" for t in si.iter(f"{m}t")))

        # Map sheet titles to worksheet XML paths
        sheet_entries: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
            rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target: dict[str, str] = {}
            for rel in rel_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                if rid and target:
                    rid_to_target[rid] = target
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for sheet in wb_root.iter(f"{m}sheet"):
                title = sheet.attrib.get("name", "Sheet")
                rid = sheet.attrib.get(f"{{{ns_rel}}}id", "")
                target = rid_to_target.get(rid, "")
                if target in names:
                    sheet_entries.append((title, target))

        if not sheet_entries:
            sheet_files = sorted(n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
            sheet_entries = [(Path(p).stem, p) for p in sheet_files]

        sections: list[str] = []
        for title, spath in sheet_entries[:10]:
            sroot = ET.fromstring(zf.read(spath))
            rows: list[list[str]] = []
            max_cols = 0
            for row_el in sroot.iter(f"{m}row"):
                if len(rows) >= max_rows_per_sheet:
                    break
                row_vals: dict[int, str] = {}
                for c_el in row_el.findall(f"{m}c"):
                    col_idx = _col_letters_to_idx(c_el.attrib.get("r", "")) if c_el.attrib.get("r") else len(row_vals)
                    ctype = c_el.attrib.get("t", "")
                    val = ""
                    if ctype == "s":
                        v_el = c_el.find(f"{m}v")
                        if v_el is not None and v_el.text and v_el.text.isdigit():
                            si_idx = int(v_el.text)
                            if 0 <= si_idx < len(shared_strings):
                                val = shared_strings[si_idx]
                    elif ctype == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.iter(f"{m}t"))
                    else:
                        v_el = c_el.find(f"{m}v")
                        if v_el is not None and v_el.text is not None:
                            val = v_el.text
                    clean_val = val.strip().replace("|", "/").replace("\n", " ")
                    if clean_val:
                        row_vals[col_idx] = clean_val
                if row_vals:
                    width = max(row_vals.keys()) + 1
                    max_cols = max(max_cols, min(width, 30))
                    rows.append([row_vals.get(i, "") for i in range(min(width, 30))])
            if not rows:
                continue
            lines = [f"### 工作表：{title}"]
            header = rows[0] + [""] * max(0, max_cols - len(rows[0]))
            lines.append("| " + " | ".join(header[:max_cols]) + " |")
            lines.append("| " + " | ".join("---" for _ in range(max_cols)) + " |")
            for r in rows[1:]:
                padded = r + [""] * max(0, max_cols - len(r))
                lines.append("| " + " | ".join(padded[:max_cols]) + " |")
            sections.append("\n".join(lines))

    return "\n\n".join(sections), f"Excel (.xlsx · {len(sheet_entries)} 个工作表)"


def _extract_pptx_text(raw: bytes) -> tuple[str, str]:
    """Extract slide text from a `.pptx` file using stdlib zipfile + XML."""
    a_ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        slide_files = sorted(
            (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda p: int(re.search(r"(\d+)", Path(p).stem).group(1)),
        )
        slides_out: list[str] = []
        for idx, spath in enumerate(slide_files, start=1):
            root = ET.fromstring(zf.read(spath))
            paras: list[str] = []
            for p_el in root.iter(f"{a_ns}p"):
                line = "".join(t.text or "" for t in p_el.iter(f"{a_ns}t")).strip()
                if line:
                    paras.append(line)
            if paras:
                slides_out.append(f"### Slide {idx}\n" + "\n".join(paras))
    return "\n\n".join(slides_out), f"PPT (.pptx · {len(slide_files)} 页)"


def _extract_pdf_text(raw: bytes) -> tuple[str, str]:
    """Extract text page by page from a `.pdf` file using `pypdf`."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError("当前环境未安装 pypdf，无法解析 PDF 文件。") from exc

    reader = PdfReader(io.BytesIO(raw))
    total_pages = len(reader.pages)
    pages_out: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_out.append(f"--- 第 {idx} 页 ---\n{txt}")
    return "\n\n".join(pages_out), f"PDF ({total_pages} 页)"


def _decode_text_bytes(raw: bytes) -> str | None:
    if b"\x00" in raw[:4096]:
        return None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


def parse_attachment_bytes(
    ref: AttachmentRef,
    raw: bytes,
    *,
    content_type: str = "",
    max_chars: int = MAX_EXTRACTED_FILE_CHARS,
) -> dict[str, Any]:
    """Parse downloaded Feishu image/file bytes into a structured payload for LLM input."""
    size_bytes = len(raw)
    filename = ref.filename or ref.key
    ext = Path(filename).suffix.lower()

    # 1) Image handling (both msg_type=image and image files sent as msg_type=file)
    img_mime = detect_image_mime(raw, filename=filename, content_type=content_type)
    if ref.kind == "image" or (img_mime is not None and ext in _IMAGE_EXTENSIONS):
        mime = img_mime or "image/png"
        if size_bytes > MAX_IMAGE_INLINE_BYTES:
            return {
                "kind": "unsupported",
                "filename": filename,
                "size_bytes": size_bytes,
                "format_label": f"图片 ({mime})",
                "error": f"图片大小 {format_size(size_bytes)} 超过多模态内联上限（{format_size(MAX_IMAGE_INLINE_BYTES)}），请压缩后重试。",
            }
        b64 = base64.b64encode(raw).decode("ascii")
        return {
            "kind": "image",
            "filename": filename,
            "mime_type": mime,
            "size_bytes": size_bytes,
            "format_label": f"图片 ({mime.split('/')[-1].upper()})",
            "data_url": f"data:{mime};base64,{b64}",
        }

    # 2) Structured Office & PDF formats
    extracted = ""
    fmt_label = ext.lstrip(".").upper() or "文件"
    try:
        if ext == ".pdf":
            extracted, fmt_label = _extract_pdf_text(raw)
            if not extracted.strip():
                return {
                    "kind": "unsupported",
                    "filename": filename,
                    "size_bytes": size_bytes,
                    "format_label": fmt_label,
                    "error": f"该 {fmt_label} 未检测到可选中文本（可能是纯扫描件/图片 PDF），建议截图直接发图给我识图。",
                }
        elif ext == ".docx":
            extracted, fmt_label = _extract_docx_text(raw)
        elif ext == ".xlsx":
            extracted, fmt_label = _extract_xlsx_text(raw)
        elif ext == ".pptx":
            extracted, fmt_label = _extract_pptx_text(raw)
        else:
            decoded = _decode_text_bytes(raw)
            if decoded is not None and (ext in _TEXT_EXTENSIONS or ext == "" or decoded.isprintable() or "\n" in decoded):
                extracted = decoded
                fmt_label = f"文本 ({ext})" if ext else "纯文本"
            else:
                return {
                    "kind": "unsupported",
                    "filename": filename,
                    "size_bytes": size_bytes,
                    "format_label": fmt_label,
                    "error": (
                        f"暂不支持直接解析 `{filename}`（{fmt_label}）。"
                        "目前支持：图片（PNG/JPG/WEBP/GIF）、文本/代码/日志/CSV/JSON/Markdown、PDF、Word（.docx）、Excel（.xlsx）、PPT（.pptx）。"
                    ),
                }
    except Exception as exc:  # noqa: BLE001
        return {
            "kind": "unsupported",
            "filename": filename,
            "size_bytes": size_bytes,
            "format_label": fmt_label,
            "error": f"解析 `{filename}` 失败：{exc}",
        }

    total_chars = len(extracted)
    truncated = total_chars > max_chars
    if truncated:
        extracted = extracted[:max_chars] + f"\n\n...（原文件共 {total_chars} 字符，已截取前 {max_chars} 字符）"

    return {
        "kind": "file",
        "filename": filename,
        "size_bytes": size_bytes,
        "format_label": fmt_label,
        "total_chars": total_chars,
        "truncated": truncated,
        "extracted_text": extracted,
    }


def fetch_and_parse_attachments(
    message_id: str,
    refs: list[AttachmentRef],
    *,
    token: str,
) -> list[dict[str, Any]]:
    """Download and parse all attachment refs from a Feishu message."""
    parsed: list[dict[str, Any]] = []
    for ref in refs[:MAX_PENDING_ATTACHMENTS]:
        raw, content_type = download_message_resource(message_id, ref, token=token)
        parsed.append(parse_attachment_bytes(ref, raw, content_type=content_type))
    return parsed


class PendingAttachmentBuffer:
    """In-memory per-(chat_id, sender_open_id) buffer for standalone image/file messages."""

    def __init__(
        self,
        *,
        ttl_seconds: int = PENDING_ATTACHMENT_TTL_SECONDS,
        max_items: int = MAX_PENDING_ATTACHMENTS,
        max_sessions: int = 200,
    ) -> None:
        self.ttl_seconds = max(30, int(ttl_seconds))
        self.max_items = max(1, int(max_items))
        self.max_sessions = max(10, int(max_sessions))
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str], list[tuple[float, dict[str, Any]]]] = {}

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        expired_keys: list[tuple[str, str]] = []
        for key, entries in self._store.items():
            kept = [(ts, item) for ts, item in entries if ts >= cutoff]
            if kept:
                self._store[key] = kept[-self.max_items :]
            else:
                expired_keys.append(key)
        for key in expired_keys:
            self._store.pop(key, None)
        if len(self._store) > self.max_sessions:
            # Evict least-recently-updated sessions to bound memory growth
            ordered = sorted(
                self._store.items(),
                key=lambda kv: kv[1][-1][0] if kv[1] else 0.0,
            )
            for key, _ in ordered[: len(self._store) - self.max_sessions]:
                self._store.pop(key, None)

    def active_session_count(self) -> int:
        with self._lock:
            self._prune_locked(time.monotonic())
            return len(self._store)

    def add(self, chat_id: str, sender_open_id: str, items: list[dict[str, Any]]) -> int:
        if not chat_id or not sender_open_id or not items:
            return 0
        now = time.monotonic()
        key = (chat_id, sender_open_id)
        with self._lock:
            self._prune_locked(now)
            bucket = self._store.setdefault(key, [])
            for item in items:
                bucket.append((now, item))
            self._store[key] = bucket[-self.max_items :]
            return len(self._store[key])

    def pop(self, chat_id: str, sender_open_id: str) -> list[dict[str, Any]]:
        if not chat_id or not sender_open_id:
            return []
        now = time.monotonic()
        key = (chat_id, sender_open_id)
        with self._lock:
            self._prune_locked(now)
            entries = self._store.pop(key, [])
            return [item for _, item in entries]

    def clear(self, chat_id: str, sender_open_id: str) -> int:
        if not chat_id or not sender_open_id:
            return 0
        with self._lock:
            entries = self._store.pop((chat_id, sender_open_id), [])
            return len(entries)


def format_attachment_receipt(items: list[dict[str, Any]], *, total_pending: int) -> str:
    """Format a concise Feishu confirmation card when user uploads standalone image/file(s)."""
    lines: list[str] = []
    usable = 0
    for item in items:
        fname = item.get("filename") or "附件"
        size_str = format_size(int(item.get("size_bytes") or 0))
        fmt = item.get("format_label") or ""
        if item.get("kind") == "image":
            usable += 1
            lines.append(f"- 已收到图片 `{fname}`（{fmt} · {size_str}）")
        elif item.get("kind") == "file":
            usable += 1
            chars = int(item.get("total_chars") or 0)
            trunc_note = "，内容较长已截取前部" if item.get("truncated") else ""
            lines.append(f"- 已解析文件 `{fname}`（{fmt} · {size_str} · {chars} 字{trunc_note}）")
        else:
            lines.append(f"- ⚠️ `{fname}`：{item.get('error') or '无法解析'}")

    if usable > 0:
        extra = f"（当前会话共暂存 {total_pending} 个附件）" if total_pending > 1 else ""
        lines.append("")
        lines.append(
            f"请直接发送你的问题或指令{extra}，例如：`帮我总结重点`、`提取图里的文字/表格`、`帮我排查这个报错`，我会自动带上附件内容处理。"
        )
    return "\n".join(lines)
