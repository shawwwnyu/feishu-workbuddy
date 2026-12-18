"""Unit tests for Feishu image & local file attachment download, parsing, buffering, and multimodal LLM input."""

from __future__ import annotations

import base64
import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from tools import feishu_attachments as fa  # noqa: E402


_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _make_docx_bytes(paragraph: str, table_rows: list[list[str]]) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    tr_xml = ""
    for row in table_rows:
        tcs = "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row)
        tr_xml += f"<w:tr>{tcs}</w:tr>"
    doc_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>'
        f"<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>"
        f"<w:tbl>{tr_xml}</w:tbl>"
        f"</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ss_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="{ns}"><si><t>姓名</t></si><si><t>卡数</t></si><si><t>张三</t></si></sst>'
    )
    wb_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{ns}" xmlns:r="{ns_r}"><sheets>'
        f'<sheet name="GPU统计" sheetId="1" r:id="rId1"/>'
        f"</sheets></workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    sheet_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{ns}"><sheetData>'
        f'<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        f'<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>8</v></c></row>'
        f"</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    slide_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="{a_ns}">'
        f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>季度汇报标题</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
        f"</p:sld>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
    return buf.getvalue()


class TestFeishuAttachments(unittest.TestCase):
    def test_extract_refs_from_image_file_and_post(self) -> None:
        img_refs = fa.extract_message_attachments("image", json.dumps({"image_key": "img_123"}))
        self.assertEqual(img_refs, [fa.AttachmentRef(kind="image", key="img_123", filename="img_123.png")])

        file_refs = fa.extract_message_attachments(
            "file", json.dumps({"file_key": "file_456", "file_name": "notes.pdf"})
        )
        self.assertEqual(file_refs, [fa.AttachmentRef(kind="file", key="file_456", filename="notes.pdf")])

        post_payload = {
            "zh_cn": {
                "title": "报错截图",
                "content": [
                    [{"tag": "text", "text": "帮我看下"}, {"tag": "img", "image_key": "img_post_1"}],
                    [{"tag": "img", "image_key": "img_post_2"}],
                ],
            }
        }
        post_refs = fa.extract_message_attachments("post", json.dumps(post_payload))
        self.assertEqual([r.key for r in post_refs], ["img_post_1", "img_post_2"])

    def test_parse_image_text_office_and_unsupported_formats(self) -> None:
        # Image (PNG)
        img_parsed = fa.parse_attachment_bytes(fa.AttachmentRef("image", "img_1", "shot.png"), _TINY_PNG)
        self.assertEqual(img_parsed["kind"], "image")
        self.assertEqual(img_parsed["mime_type"], "image/png")
        self.assertTrue(img_parsed["data_url"].startswith("data:image/png;base64,"))

        # Plain text / code
        txt_parsed = fa.parse_attachment_bytes(
            fa.AttachmentRef("file", "f1", "train.py"),
            "print('hello')\n".encode("utf-8"),
        )
        self.assertEqual(txt_parsed["kind"], "file")
        self.assertIn("print('hello')", txt_parsed["extracted_text"])

        # Word (.docx)
        docx_bytes = _make_docx_bytes("项目背景说明", [["指标", "数值"], ["GPU", "408"]])
        docx_parsed = fa.parse_attachment_bytes(fa.AttachmentRef("file", "f2", "spec.docx"), docx_bytes)
        self.assertEqual(docx_parsed["kind"], "file")
        self.assertIn("项目背景说明", docx_parsed["extracted_text"])
        self.assertIn("| GPU | 408 |", docx_parsed["extracted_text"])

        # Excel (.xlsx)
        xlsx_parsed = fa.parse_attachment_bytes(fa.AttachmentRef("file", "f3", "gpu.xlsx"), _make_xlsx_bytes())
        self.assertEqual(xlsx_parsed["kind"], "file")
        self.assertIn("GPU统计", xlsx_parsed["extracted_text"])
        self.assertIn("| 张三 | 8 |", xlsx_parsed["extracted_text"])

        # PPT (.pptx)
        pptx_parsed = fa.parse_attachment_bytes(fa.AttachmentRef("file", "f4", "deck.pptx"), _make_pptx_bytes())
        self.assertEqual(pptx_parsed["kind"], "file")
        self.assertIn("季度汇报标题", pptx_parsed["extracted_text"])

        # Unsupported binary
        bin_parsed = fa.parse_attachment_bytes(
            fa.AttachmentRef("file", "f5", "archive.bin"),
            b"\x00\x01\x02\x03\xff\xfe",
        )
        self.assertEqual(bin_parsed["kind"], "unsupported")
        self.assertIn("暂不支持", bin_parsed["error"])

    def test_pending_buffer_isolation_and_receipt(self) -> None:
        buf = fa.PendingAttachmentBuffer(ttl_seconds=600, max_items=3)
        item = {"kind": "image", "filename": "a.png", "size_bytes": 2048, "format_label": "图片 (PNG)"}
        count = buf.add("oc_1", "ou_alice", [item])
        self.assertEqual(count, 1)
        # Different user cannot pop alice's attachment
        self.assertEqual(buf.pop("oc_1", "ou_bob"), [])
        # Alice pops once and buffer is cleared
        self.assertEqual(len(buf.pop("oc_1", "ou_alice")), 1)
        self.assertEqual(buf.pop("oc_1", "ou_alice"), [])

        receipt = fa.format_attachment_receipt([item], total_pending=1)
        self.assertIn("已收到图片", receipt)
        self.assertIn("a.png", receipt)


if __name__ == "__main__":
    unittest.main()
