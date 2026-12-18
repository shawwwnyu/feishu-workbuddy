"""Unit tests for WorkBuddy multi-agent registry, router, and Feishu tools."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agents import load_agents, route_message  # noqa: E402
import long_connection as lc  # noqa: E402
from tools import feishu_api, feishu_auth, feishu_docs, feishu_inbox, feishu_minutes, feishu_sheets, feishu_wiki  # noqa: E402


class TestWorkBuddyAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = load_agents(BASE_DIR / "agents")

    def test_registry_loads_expected_agents(self) -> None:
        ids = {a.id for a in self.registry.all()}
        self.assertEqual(ids, {"inbox", "docs", "general", "cluster", "sandbox"})
        self.assertEqual(self.registry.default_agent.id, "general")

    def test_help_command(self) -> None:
        res = route_message("/agents", self.registry, llm_classifier=None)
        self.assertIsNone(res.agent)
        self.assertIsNotNone(res.builtin_reply)
        self.assertIn("/inbox", res.builtin_reply)
        self.assertIn("/doc", res.builtin_reply)

    def test_explicit_slash_commands(self) -> None:
        r1 = route_message("/inbox 看看今天未读", self.registry, llm_classifier=None)
        self.assertEqual(r1.agent.id, "inbox")
        self.assertEqual(r1.prompt, "看看今天未读")

        r2 = route_message("/doc 在知识库新建一个周报页面", self.registry, llm_classifier=None)
        self.assertEqual(r2.agent.id, "docs")
        self.assertEqual(r2.prompt, "在知识库新建一个周报页面")

        r3 = route_message("/wiki 删除过期页面", self.registry, llm_classifier=None)
        self.assertEqual(r3.agent.id, "docs")
        self.assertEqual(r3.prompt, "删除过期页面")

    def test_keyword_auto_routing(self) -> None:
        r1 = route_message("我近期有什么未读的消息，需要关注什么？", self.registry, llm_classifier=None)
        self.assertEqual(r1.agent.id, "inbox")

        r2 = route_message("帮我把这段会议纪要沉淀到飞书知识库，创建一个新页面", self.registry, llm_classifier=None)
        self.assertEqual(r2.agent.id, "docs")

        r3 = route_message("把知识库里的旧文档修改一下并整理目录", self.registry, llm_classifier=None)
        self.assertEqual(r3.agent.id, "docs")

        r4 = route_message(
            "https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken01 根据这个写一下会议记录",
            self.registry,
            llm_classifier=None,
        )
        self.assertEqual(r4.agent.id, "docs")

        r5 = route_message("/minutes 搜索昨天的周会妙记", self.registry, llm_classifier=None)
        self.assertEqual(r5.agent.id, "docs")
        self.assertEqual(r5.prompt, "搜索昨天的周会妙记")

        r6 = route_message(
            "根据这个写一下会议纪要[智能纪要：会议](https://your-tenant.feishu.cn/docx/DocxExampleToken1234567890?dcuId=123)",
            self.registry,
            llm_classifier=None,
        )
        self.assertEqual(r6.agent.id, "docs")

        r7 = route_message(
            "https://your-tenant.feishu.cn/wiki/WikiExampleSheetToken12345?sheet=AbUO0M 在这里建表汇总一下",
            self.registry,
            llm_classifier=None,
        )
        self.assertEqual(r7.agent.id, "docs")

    def test_llm_fallback_and_default(self) -> None:
        r1 = route_message(
            "帮我把这段内容归档起来",
            self.registry,
            llm_classifier=lambda text, reg: "docs",
        )
        self.assertEqual(r1.agent.id, "docs")
        self.assertEqual(r1.reason, "llm:docs")

        r2 = route_message(
            "今天天气怎么样",
            self.registry,
            llm_classifier=lambda text, reg: None,
        )
        self.assertEqual(r2.agent.id, "general")
        self.assertEqual(r2.reason, "default:general")

    def test_build_codex_command_uses_agent_sandbox_and_prompt(self) -> None:
        docs_agent = self.registry.get("docs")
        cmd = lc.build_codex_command("创建页面", preset_name="deepseek", output_file="/tmp/out.txt", agent=docs_agent)
        self.assertIn("--sandbox", cmd)
        self.assertEqual(cmd[cmd.index("--sandbox") + 1], "danger-full-access")
        self.assertEqual(cmd[cmd.index("--output-last-message") + 1], "/tmp/out.txt")
        self.assertIn("文档沉淀助手", cmd[-1])
        self.assertIn("创建页面", cmd[-1])

        general_agent = self.registry.get("general")
        cmd_gen = lc.build_codex_command("你好", preset_name="gpt", agent=general_agent)
        self.assertEqual(cmd_gen[cmd_gen.index("--sandbox") + 1], "read-only")
        self.assertNotIn("--profile", cmd_gen)


class TestFeishuTools(unittest.TestCase):
    def test_normalize_wiki_url_and_markdown_blocks(self) -> None:
        self.assertEqual(
            feishu_wiki.normalize_node_token("https://example.feishu.cn/wiki/WikTokenExample123456"),
            "WikTokenExample123456",
        )
        blocks = feishu_wiki.markdown_to_blocks("# 标题\n- 数据提交 DDL：**12/15**（`v1`）\n1. 步骤1\n```python\nprint('**keep**')\n```\n普通段落")
        types = [b["block_type"] for b in blocks]
        self.assertEqual(types, [3, 12, 13, 14, 2])
        bullet_runs = blocks[1]["bullet"]["elements"]
        self.assertEqual(
            bullet_runs,
            [
                {"text_run": {"content": "数据提交 DDL："}},
                {"text_run": {"content": "12/15", "text_element_style": {"bold": True}}},
                {"text_run": {"content": "（"}},
                {"text_run": {"content": "v1", "text_element_style": {"inline_code": True}}},
                {"text_run": {"content": "）"}},
            ],
        )
        # Code block must keep raw asterisks untouched
        self.assertEqual(blocks[3]["code"]["elements"][0]["text_run"]["content"], "print('**keep**')")

    @mock.patch.dict("os.environ", {"FEISHU_WIKI_RENDERER": "api"})
    @mock.patch.object(feishu_wiki, "api_request")
    def test_wiki_create_update_move_delete(self, mock_api: mock.Mock) -> None:
        mock_api.side_effect = [
            # create_page -> get_node(parent)
            {"node": {"space_id": "sp1", "node_token": "root1", "obj_token": "doc0", "obj_type": "docx"}},
            # create_page -> POST nodes
            {"node": {"node_token": "n_new", "obj_token": "doc_new", "title": "测试页"}},
            # create_page -> POST blocks
            {},
            # update_page -> get_node
            {"node": {"space_id": "sp1", "node_token": "n_new", "obj_token": "doc_new", "obj_type": "docx", "title": "测试页"}},
            # update_page -> update_title
            {},
            # update_page -> get root block children
            {"block": {"children": ["b1", "b2"]}},
            # update_page -> batch_delete
            {},
            # update_page -> append new blocks
            {},
            # delete_page -> get_node
            {"node": {"space_id": "sp1", "node_token": "n_new", "obj_token": "doc_new", "obj_type": "docx", "title": "新标题"}},
            # delete_page -> DELETE drive file
            {"task_id": "t1"},
        ]

        created = feishu_wiki.create_page("测试页", content="# Hello\n- item", parent_node_token="root1")
        self.assertEqual(created["node_token"], "n_new")
        self.assertEqual(created["blocks_inserted"], 2)
        self.assertTrue(created["url"].endswith("/n_new"))

        updated = feishu_wiki.update_page("n_new", title="新标题", content="更新后的正文")
        self.assertTrue(updated["title_updated"])
        self.assertEqual(updated["blocks_removed"], 2)
        self.assertEqual(updated["blocks_inserted"], 1)

        deleted = feishu_wiki.delete_page("n_new")
        self.assertEqual(deleted["action"], "deleted")
        self.assertEqual(deleted["task_id"], "t1")

    @mock.patch.object(feishu_wiki, "_resolve_lark_cli", return_value="/root/.local/bin/lark-cli")
    @mock.patch.object(feishu_wiki.subprocess, "run")
    @mock.patch.object(feishu_wiki, "api_request")
    def test_wiki_prefers_lark_cli_for_xml_and_markdown(
        self,
        mock_api: mock.Mock,
        mock_run: mock.Mock,
        _mock_cli: mock.Mock,
    ) -> None:
        self.assertEqual(feishu_wiki.detect_doc_format("<callout><p>hi</p></callout>"), "xml")
        self.assertEqual(feishu_wiki.detect_doc_format("## 标题\n- 要点"), "markdown")

        mock_api.side_effect = [
            {"node": {"space_id": "sp1", "node_token": "parent1", "obj_token": "doc0", "obj_type": "docx"}},
            {"node": {"node_token": "n_rich", "obj_token": "doc_rich", "title": "会议纪要"}},
        ]
        mock_run.return_value = mock.Mock(
            returncode=0,
            stdout=json.dumps({"ok": True, "data": {"revision_id": 3}}),
            stderr="",
        )
        created = feishu_wiki.create_page(
            "会议纪要",
            content='<callout emoji="📌"><p>结论</p></callout>',
            parent_node_token="parent1",
        )
        self.assertEqual(created["renderer"], "lark-cli:xml")
        called_cmd = mock_run.call_args.args[0]
        self.assertIn("--doc-format", called_cmd)
        self.assertEqual(called_cmd[called_cmd.index("--doc-format") + 1], "xml")
        self.assertEqual(called_cmd[called_cmd.index("--doc") + 1], "doc_rich")

    def test_inbox_parse_message_body(self) -> None:
        self.assertEqual(
            feishu_inbox._parse_message_body("text", json.dumps({"text": "明天评审"})),
            "明天评审",
        )
        post = json.dumps({"title": "周报", "content": [[{"tag": "text", "text": "完成进度"}]]})
        self.assertEqual(feishu_inbox._parse_message_body("post", post), "周报\n完成进度")

    def test_oauth_url_and_code_extraction(self) -> None:
        url, state = feishu_auth.build_authorize_url(
            redirect_uri="http://127.0.0.1:18080/callback",
            scopes="im:chat:readonly im:message:readonly",
            state="st123",
        )
        self.assertIn("offline_access", url)
        self.assertIn("state=st123", url)
        self.assertEqual(
            feishu_auth.extract_code_from_input(
                "http://127.0.0.1:18080/callback?code=abc_code_123&state=st123"
            ),
            "abc_code_123",
        )
        self.assertEqual(feishu_auth.extract_code_from_input("raw_code_999"), "raw_code_999")

    def test_user_token_auto_refresh_and_auth_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            token_file = Path(tmpdir) / "user_token.json"
            self.assertEqual(feishu_api.resolve_auth_mode("auto", token_file=token_file), "tenant")

            feishu_api.save_user_token_data(
                {
                    "access_token": "expired_tok",
                    "refresh_token": "ref_tok_1",
                    "expires_at": int(time.time()) - 10,
                },
                token_file=token_file,
            )
            self.assertEqual(feishu_api.resolve_auth_mode("auto", token_file=token_file), "user")

            fake_resp = mock.Mock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "code": 0,
                "access_token": "fresh_tok",
                "refresh_token": "ref_tok_2",
                "expires_in": 7200,
                "refresh_token_expires_in": 2592000,
                "scope": "offline_access im:chat:readonly",
            }
            with mock.patch.object(feishu_api.requests, "post", return_value=fake_resp):
                tok = feishu_api.get_user_token(token_file=token_file)
                self.assertEqual(tok, "fresh_tok")
                saved = feishu_api.load_user_token_data(token_file)
                self.assertEqual(saved["refresh_token"], "ref_tok_2")

    @mock.patch.object(feishu_inbox, "api_request")
    def test_inbox_search_user_messages(self, mock_api: mock.Mock) -> None:
        mock_api.side_effect = [
            {"items": ["om_1"]},
            {
                "items": [
                    {
                        "message_id": "om_1",
                        "chat_id": "oc_1",
                        "create_time": "1795508886000",
                        "msg_type": "text",
                        "sender": {"id": "ou_u1"},
                        "body": {"content": json.dumps({"text": "请确认本周上线时间"})},
                    }
                ]
            },
        ]
        res = feishu_inbox.search_user_messages("上线", hours=24, limit=10)
        self.assertEqual(res["auth_mode"], "user")
        self.assertEqual(res["total_messages"], 1)
        self.assertEqual(res["messages"][0]["text"], "请确认本周上线时间")

    def test_extract_message_text_supports_text_and_post(self) -> None:
        self.assertEqual(
            lc._extract_message_text("text", json.dumps({"text": "  整理会议纪要  "})),
            "整理会议纪要",
        )
        flat_post = json.dumps(
            {
                "title": "1130 会议记录",
                "content": [
                    [{"tag": "text", "text": "帮我整理写入文档", "style": []}],
                    [
                        {"tag": "text", "text": "参考 ", "style": ["bold"]},
                        {"tag": "a", "text": "飞书文档", "href": "https://your-tenant.feishu.cn/wiki/abc"},
                    ],
                ],
            }
        )
        self.assertEqual(
            lc._extract_message_text("post", flat_post),
            "1130 会议记录\n帮我整理写入文档\n参考 飞书文档 (https://your-tenant.feishu.cn/wiki/abc)",
        )
        locale_post = json.dumps(
            {
                "zh_cn": {
                    "title": "",
                    "content": [
                        [{"tag": "at", "user_name": "WorkBuddy"}, {"tag": "text", "text": " 整理纪要"}]
                    ],
                }
            }
        )
        self.assertEqual(lc._extract_message_text("post", locale_post), "@WorkBuddy 整理纪要")

    def test_minutes_normalize_token(self) -> None:
        self.assertEqual(
            feishu_minutes.normalize_minute_token(
                "https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken01?from=from_copylink"
            ),
            "obcnExampleMinutesToken01",
        )
        self.assertEqual(
            feishu_minutes.normalize_minute_token("obcnj3t32r8r6k668e97564u"),
            "obcnj3t32r8r6k668e97564u",
        )
        with self.assertRaises(ValueError):
            feishu_minutes.normalize_minute_token("   ")

    @mock.patch.object(feishu_minutes, "_resolve_lark_cli", return_value="/root/.local/bin/lark-cli")
    @mock.patch.object(feishu_minutes.subprocess, "run")
    def test_minutes_read_and_transcript_loading(
        self, mock_run: mock.Mock, _mock_cli: mock.Mock
    ) -> None:
        def _fake_run(cmd, cwd=None, **_kwargs):
            self.assertIn("--as", cmd)
            self.assertEqual(cmd[cmd.index("--as") + 1], "user")
            # Must pass a relative --output-dir under cwd per lark-cli safety rule
            out_dir = cmd[cmd.index("--output-dir") + 1]
            self.assertFalse(Path(out_dir).is_absolute())
            transcript_path = Path(cwd) / out_dir / "artifact-test" / "transcript.txt"
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text("张三：本周完成 SWE 4K 数据提交。\n李四：周四启动单训。", encoding="utf-8")
            proc = mock.Mock()
            proc.returncode = 0
            proc.stderr = ""
            proc.stdout = json.dumps(
                {
                    "ok": True,
                    "identity": "user",
                    "data": {
                        "minutes": [
                            {
                                "minute_token": "obcnExampleMinutesToken01",
                                "title": "1201 项目例会",
                                "note_id": "note_123",
                                "artifacts": {
                                    "summary": "讨论了 SWE 数据提交与周四单训安排。",
                                    "todos": [{"content": "周四启动单训"}],
                                    "chapters": [{"title": "数据进展"}],
                                    "transcript_file": str(
                                        transcript_path.relative_to(Path(cwd))
                                    ),
                                },
                            }
                        ]
                    },
                },
                ensure_ascii=False,
            )
            return proc

        mock_run.side_effect = _fake_run
        res = feishu_minutes.read_minute(
            "https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken01"
        )
        self.assertEqual(res["minute_token"], "obcnExampleMinutesToken01")
        self.assertEqual(res["title"], "1201 项目例会")
        self.assertIn("SWE 数据提交", res["summary"])
        self.assertIn("张三：本周完成 SWE 4K 数据提交", res["transcript"])
        self.assertFalse(res["transcript_truncated"])

    @mock.patch.object(feishu_minutes, "_resolve_lark_cli", return_value="/root/.local/bin/lark-cli")
    @mock.patch.object(feishu_minutes.subprocess, "run")
    def test_minutes_missing_scope_error_and_search(
        self, mock_run: mock.Mock, _mock_cli: mock.Mock
    ) -> None:
        err_proc = mock.Mock()
        err_proc.returncode = 1
        err_proc.stdout = ""
        err_proc.stderr = json.dumps(
            {
                "ok": False,
                "identity": "user",
                "error": {
                    "type": "authorization",
                    "subtype": "missing_scope",
                    "message": "missing required scope(s): minutes:minutes.basic:read",
                    "missing_scopes": ["minutes:minutes.basic:read"],
                },
            }
        )
        mock_run.return_value = err_proc
        with self.assertRaises(feishu_api.FeishuAPIError) as ctx:
            feishu_minutes.read_minute("obcnExampleMinutesToken01")
        self.assertIn("minutes:minutes.basic:read", str(ctx.exception))

        ok_proc = mock.Mock()
        ok_proc.returncode = 0
        ok_proc.stderr = ""
        ok_proc.stdout = json.dumps(
            {
                "ok": True,
                "identity": "user",
                "data": {
                    "has_more": False,
                    "items": [
                        {
                            "token": "obcn123",
                            "display_info": "12-01 | <h>算法</h>周会\n<b>关键词:</b> 训练\n所有者: 张三 开始时间: 2026.12.01 10:00:00 时长: 30 分",
                            "meta_data": {
                                "app_link": "https://your-tenant.feishu.cn/minutes/obcn123",
                                "description": "所有者: 张三 开始时间: 2026.12.01 10:00:00 时长: 30 分",
                            },
                        }
                    ],
                },
            },
            ensure_ascii=False,
        )
        mock_run.return_value = ok_proc
        search_res = feishu_minutes.search_minutes("算法周会", start="2026-12-01")
        self.assertEqual(search_res["count"], 1)
        self.assertEqual(search_res["minutes"][0]["minute_token"], "obcn123")
        self.assertEqual(search_res["minutes"][0]["title"], "12-01 | 算法周会")
        self.assertEqual(search_res["minutes"][0]["owner"], "张三")
        self.assertEqual(search_res["minutes"][0]["create_time"], "2026.12.01 10:00:00")
        self.assertEqual(search_res["minutes"][0]["duration"], "30 分")
        self.assertTrue(search_res["minutes"][0]["url"].endswith("/obcn123"))

    @mock.patch.object(feishu_docs, "_run_lark_cli")
    def test_feishu_docs_normalize_and_read(self, mock_cli: mock.Mock) -> None:
        clean_url, tok = feishu_docs.normalize_doc_target(
            "https://your-tenant.feishu.cn/docx/DocxExampleToken1234567890?dcuId=700520"
        )
        self.assertEqual(clean_url, "https://your-tenant.feishu.cn/docx/DocxExampleToken1234567890")
        self.assertEqual(tok, "DocxExampleToken1234567890")

        mock_cli.return_value = {
            "document": {
                "document_id": "DocxExampleToken1234567890",
                "revision_id": 5,
                "content": (
                    "<title>智能纪要：AI Agent 迭代会</title>"
                    "<p>讨论了 24 并发扩容与 Run ID。</p>"
                    "<a href=\"https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken02?from=ai_minutes\">妙记</a>"
                ),
            }
        }
        res = feishu_docs.read_doc(
            "https://your-tenant.feishu.cn/docx/DocxExampleToken1234567890?dcuId=700520"
        )
        self.assertEqual(res["document_id"], "DocxExampleToken1234567890")
        self.assertEqual(res["title"], "智能纪要：AI Agent 迭代会")
        self.assertIn("24 并发扩容", res["content"])
        self.assertEqual(
            res["linked_minutes"],
            ["https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken02"],
        )
        called_args = mock_cli.call_args.args[0]
        self.assertEqual(called_args[:4], ["docs", "+fetch", "--doc", clean_url])
        self.assertIn("user", called_args)

    @mock.patch.object(feishu_sheets, "_run_lark_cli")
    def test_feishu_sheets_locator_info_read_create_write(self, mock_cli: mock.Mock) -> None:
        url = "https://your-tenant.feishu.cn/wiki/WikiExampleSheetToken12345?sheet=AbUO0M"
        locator, hint_id, ref = feishu_sheets.parse_sheet_locator(url)
        self.assertEqual(locator, ["--url", url])
        self.assertEqual(hint_id, "AbUO0M")
        self.assertEqual(ref, url)

        cells, r_cnt, c_cnt = feishu_sheets.normalize_rows_to_cells(
            [["分区", "CPU", "内存"], ["gpu", 2000], ["合计", "=SUM(B2:B2)", None]]
        )
        self.assertEqual((r_cnt, c_cnt), (3, 3))
        self.assertEqual(cells[1][2], {"value": ""})
        self.assertEqual(cells[2][1], {"formula": "=SUM(B2:B2)"})
        self.assertEqual(cells[2][2], {"value": ""})
        self.assertEqual(feishu_sheets.compute_end_cell("B2", 3, 3), "D4")

        mock_cli.side_effect = [
            {
                "token": "sht_1",
                "title": "沙盒资源清算",
                "sheets": [
                    {
                        "sheet_id": "AbUO0M",
                        "sheet_name": "Sheet3",
                        "is_hidden": False,
                        "row_count": 100,
                        "column_count": 20,
                    }
                ],
            },
            {
                "token": "sht_1",
                "actual_range": "A1:C2",
                "annotated_csv": "[row=1] 分区,CPU,内存",
                "has_more": False,
            },
            {"sheet": {"sheet_id": "NEW123", "title": "分区汇总"}},
            {"sheet_id": "NEW123"},
        ]

        info = feishu_sheets.workbook_info(url)
        self.assertEqual(info["sheet_count"], 1)
        self.assertEqual(info["spreadsheet_token"], "sht_1")
        self.assertEqual(info["sheets"][0]["sheet_name"], "Sheet3")
        self.assertEqual(info["hint_sheet_id"], "AbUO0M")

        rd = feishu_sheets.read_sheet(url)
        self.assertIn("分区,CPU,内存", rd["csv"])
        # Auto-picks hint_sheet_id from URL when sheet_id/sheet_name omitted
        self.assertIn("--sheet-id", mock_cli.call_args_list[1].args[0])
        self.assertIn("AbUO0M", mock_cli.call_args_list[1].args[0])

        created = feishu_sheets.create_sheet(url, "分区汇总")
        self.assertEqual(created["sheet_id"], "NEW123")

        written = feishu_sheets.write_sheet_rows(
            url,
            [["分区", "CPU"], ["gpu", 2000], ["合计", "=SUM(B2:B2)"]],
            sheet_id="NEW123",
            start_cell="A1",
            allow_overwrite=False,
        )
        self.assertEqual(written["range"], "A1:B3")
        self.assertEqual(written["rows_written"], 3)
        write_call = mock_cli.call_args_list[3]
        self.assertIn("--allow-overwrite=false", write_call.args[0])
        self.assertIn("=SUM(B2:B2)", write_call.kwargs["input_text"])

    def test_card_converts_markdown_tables_to_native_feishu_tables(self) -> None:
        md = (
            "总览：近 6h 共 2 个低利用用户。\n\n"
            "| 发起人 | 总卡数 | 均用 |\n"
            "| --- | --- | --- |\n"
            "| **dave** | `256` | 11.7% |\n"
            "| jinjiajie | 90 | 28.0% |\n\n"
            "```text\n| not | a | table |\n|---|---|---|\n| 1 | 2 | 3 |\n```\n"
        )
        payload = lc.card("WorkBuddy · 集群任务", md, "purple")
        self.assertEqual(payload["schema"], "2.0")
        self.assertEqual(payload["config"]["width_mode"], "fill")
        elements = payload["body"]["elements"]
        tags = [el["tag"] for el in elements]
        self.assertEqual(tags, ["markdown", "table", "markdown"])
        tbl = elements[1]
        self.assertEqual(tbl["row_height"], "low")
        self.assertEqual(tbl["page_size"], 2)
        self.assertEqual([c["display_name"] for c in tbl["columns"]], ["发起人", "总卡数", "均用"])
        self.assertEqual(tbl["rows"][0]["col_0"], "dave")
        self.assertEqual(tbl["rows"][0]["col_1"], "256")
        # Code fence block stays markdown, not turned into a table
        self.assertIn("| not | a | table |", elements[2]["content"])


if __name__ == "__main__":
    unittest.main()
