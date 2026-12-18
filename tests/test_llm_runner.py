"""Unit tests for direct LLM API runner, Function Calling, and ContextVar isolation."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agents import load_agents  # noqa: E402
import llm_runner  # noqa: E402
import long_connection as lc  # noqa: E402
from tools import feishu_api, feishu_inbox, feishu_minutes, feishu_wiki  # noqa: E402


class _FakeResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body, ensure_ascii=False)

    def json(self) -> dict:
        return self._body


class TestLLMRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = load_agents(BASE_DIR / "agents")

    def test_agents_default_to_api_runner(self) -> None:
        self.assertEqual(self.registry.get("general").runner, "api")
        self.assertEqual(self.registry.get("general").toolset, "none")
        self.assertEqual(self.registry.get("inbox").runner, "api")
        self.assertEqual(self.registry.get("inbox").toolset, "inbox")
        self.assertEqual(self.registry.get("docs").runner, "api")
        self.assertEqual(self.registry.get("docs").toolset, "docs")

    @mock.patch.object(llm_runner.requests, "post")
    def test_general_direct_api_and_think_cleaning(self, mock_post: mock.Mock) -> None:
        mock_post.return_value = _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "<think>内部思考</think>你好，这是直接回复。"
                        }
                    }
                ]
            },
        )
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "你好",
                agent=self.registry.get("general"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
            )
        self.assertEqual(out, "你好，这是直接回复。")
        sent_payload = mock_post.call_args.kwargs["json"]
        self.assertNotIn("tools", sent_payload)
        self.assertEqual(sent_payload["reasoning_effort"], "low")

    def test_gpu_shortcuts_only_after_successful_gpu_query(self):
        tool = {"id": "call_1", "type": "function",
                "function": {"name": "cluster_list_gpu_tasks", "arguments": "{}"}}
        for ok in (True, False):
            actions = []
            messages = [{"content": "", "tool_calls": [tool]}, {"content": "查询结束"}]
            responses = [{"choices": [{"message": msg}]} for msg in messages]
            with self.subTest(ok=ok), mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), \
                    mock.patch.object(llm_runner, "_post_chat_completions", side_effect=responses), \
                    mock.patch.object(llm_runner.cluster_jobs, "list_gpu_tasks", return_value={"ok": ok}):
                llm_runner.run_api_agent("查询 GPU 任务", agent=self.registry.get("cluster"),
                                         preset_name="sage", model_presets=lc.MODEL_PRESETS,
                                         card_actions_out=actions)
                self.assertEqual(actions, [{"type": "gpu_overview"}] if ok else [])

    def test_stop_before_next_tool(self):
        tool = {"id": "call_1", "type": "function",
                "function": {"name": "inbox_recent_messages", "arguments": "{}"}}
        response = {"choices": [{"message": {"content": "", "tool_calls": [tool]}}]}
        stopped = mock.Mock(side_effect=[False, True])
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), \
                mock.patch.object(llm_runner, "_post_chat_completions", return_value=response), \
                mock.patch.object(feishu_inbox, "collect_recent_messages") as collect:
            with self.assertRaises(llm_runner.TaskStopped):
                llm_runner.run_api_agent("整理消息", agent=self.registry.get("inbox"),
                                         preset_name="sage", model_presets=lc.MODEL_PRESETS,
                                         stop_requested=stopped)
            collect.assert_not_called()

    @mock.patch.object(feishu_inbox, "collect_recent_messages")
    @mock.patch.object(llm_runner.requests, "post")
    def test_inbox_function_calling_loop(
        self, mock_post: mock.Mock, mock_collect: mock.Mock
    ) -> None:
        mock_collect.return_value = {
            "auth_mode": "user",
            "hours": 24,
            "total_messages": 1,
            "chats": [
                {
                    "chat_id": "oc_1",
                    "name": "项目群",
                    "messages": [{"text": "今天下午 3 点评审"}],
                }
            ],
        }
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "inbox_recent_messages",
                                            "arguments": json.dumps({"hours": 24}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "**紧急/需回复**\n- 项目群：今天下午 3 点评审"
                            }
                        }
                    ]
                },
            ),
        ]

        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "整理最近 24 小时消息",
                agent=self.registry.get("inbox"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_owner",
                is_owner=True,
            )
        self.assertIn("今天下午 3 点评审", out)
        mock_collect.assert_called_once()
        self.assertEqual(mock_post.call_count, 2)

    @mock.patch.object(feishu_wiki, "api_request")
    @mock.patch.object(llm_runner.requests, "post")
    def test_docs_tool_respects_contextvar_wiki_scope(
        self, mock_post: mock.Mock, mock_wiki_api: mock.Mock
    ) -> None:
        # Target node belongs to root_B, while chat is locked to root_A
        nodes = {
            "other_B": {
                "node_token": "other_B",
                "parent_node_token": "root_B",
                "space_id": "sp1",
                "obj_token": "d3",
                "obj_type": "docx",
            },
            "root_B": {
                "node_token": "root_B",
                "parent_node_token": "",
                "space_id": "sp1",
                "obj_token": "d4",
                "obj_type": "docx",
            },
        }
        mock_wiki_api.side_effect = lambda method, path, **kw: {
            "node": nodes[kw["params"]["token"]]
        }
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_read",
                                        "type": "function",
                                        "function": {
                                            "name": "wiki_read",
                                            "arguments": json.dumps({"node_token": "other_B"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {"choices": [{"message": {"content": "无法读取，该节点不在当前群允许范围内。"}}]},
            ),
        ]

        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "读一下 other_B",
                agent=self.registry.get("docs"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                wiki_root_token="root_A",
            )
        self.assertIn("不在当前群允许范围内", out)
        # Verify tool error message fed back to model contained permission denial
        second_call_messages = mock_post.call_args_list[1].kwargs["json"]["messages"]
        tool_msg = [m for m in second_call_messages if m.get("role") == "tool"][0]
        self.assertIn("权限拒绝", tool_msg["content"])
        # ContextVar must be reset after call
        self.assertEqual(feishu_wiki.allowed_root_token(), "")

    def test_contextvar_user_token_isolation(self) -> None:
        with feishu_api.user_token_context(open_id="ou_non_owner", allow_legacy=False):
            path = feishu_api._user_token_path()
            self.assertEqual(path.name, "ou_non_owner.json")
        # Reset outside context
        self.assertNotEqual(feishu_api._user_token_path().name, "ou_non_owner.json")

    @mock.patch.object(llm_runner.time, "sleep")
    @mock.patch.object(llm_runner.requests, "post")
    def test_retry_on_429(self, mock_post: mock.Mock, mock_sleep: mock.Mock) -> None:
        mock_post.side_effect = [
            _FakeResponse(429, {"error": "rate_limit"}),
            _FakeResponse(200, {"choices": [{"message": {"content": "重试成功"}}]}),
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "测试",
                agent=self.registry.get("general"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
            )
        self.assertEqual(out, "重试成功")
        mock_sleep.assert_called_once()

    @mock.patch.object(feishu_minutes, "read_minute")
    @mock.patch.object(llm_runner.requests, "post")
    def test_docs_minutes_tools_owner_only(
        self, mock_post: mock.Mock, mock_read_minute: mock.Mock
    ) -> None:
        mock_read_minute.return_value = {
            "minute_token": "obcnExampleMinutesToken01",
            "title": "1201 同步会",
            "summary": "同步了合版进度",
            "transcript": "张三：1215 合版。",
        }
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_m1",
                                        "type": "function",
                                        "function": {
                                            "name": "minutes_read",
                                            "arguments": json.dumps(
                                                {
                                                    "minute_token": "https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken01"
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {"choices": [{"message": {"content": "会议纪要：1215 合版。"}}]},
            ),
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "https://your-tenant.feishu.cn/minutes/obcnExampleMinutesToken01 写会议记录",
                agent=self.registry.get("docs"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_owner",
                is_owner=True,
            )
        self.assertIn("1215 合版", out)
        mock_read_minute.assert_called_once()
        owner_tools = {t["function"]["name"] for t in mock_post.call_args_list[0].kwargs["json"]["tools"]}
        self.assertIn("doc_read", owner_tools)
        self.assertIn("minutes_read", owner_tools)
        self.assertIn("minutes_search", owner_tools)
        self.assertIn("sheet_info", owner_tools)
        self.assertIn("sheet_read", owner_tools)
        self.assertIn("sheet_create", owner_tools)
        self.assertIn("sheet_write", owner_tools)

        # wiki_read on /docx/ or ?sheet= URLs must guide the model to the right tool
        docx_err = llm_runner._wiki_read("https://your-tenant.feishu.cn/docx/DocxExampleToken1234567890")
        self.assertIn("doc_read", docx_err["error"])
        sheet_err = llm_runner._wiki_read("https://your-tenant.feishu.cn/wiki/WikiExampleSheetToken12345?sheet=AbUO0M")
        self.assertIn("sheet_info", sheet_err["error"])

        # Non-owner must NOT receive owner's personal lark-cli doc/minutes/sheets tools
        mock_post.reset_mock()
        mock_post.side_effect = None
        mock_post.return_value = _FakeResponse(
            200, {"choices": [{"message": {"content": "普通管理员仅能操作知识库。"}}]}
        )
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            llm_runner.run_api_agent(
                "查看目录",
                agent=self.registry.get("docs"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_other_admin",
                is_owner=False,
            )
        non_owner_tools = {t["function"]["name"] for t in mock_post.call_args.kwargs["json"]["tools"]}
        self.assertNotIn("doc_read", non_owner_tools)
        self.assertNotIn("minutes_read", non_owner_tools)
        self.assertNotIn("minutes_search", non_owner_tools)
        self.assertNotIn("sheet_info", non_owner_tools)
        self.assertNotIn("sheet_write", non_owner_tools)

    def test_cluster_operator_tools_owner_gate_and_mention_expansion(self) -> None:
        non_owner_handlers = llm_runner._build_cluster_handlers(is_owner=False)
        for tool_name in (
            "cluster_get_operator_permissions",
            "cluster_grant_operator",
            "cluster_revoke_operator",
            "cluster_get_storage_permissions",
            "cluster_grant_storage_permission",
        ):
            self.assertIn("权限不足", non_owner_handlers[tool_name]()["error"])

    def test_sticky_multi_turn_routing_and_context_forwarding(self) -> None:
        from agents.router import route_message

        cluster_history = [
            {
                "agent_id": "cluster",
                "user_message": "给张三开 deepresearch 存储权限",
                "assistant_reply": "匹配到 gpfs2-agent-deepresearch，请确认英文账号与只读/读写。",
            }
        ]
        # Short follow-ups must stick to `cluster` without falling back to `general`
        for followup in ("好的", "第一个", "bob", "bob@example.com", "确认"):
            res = route_message(
                followup,
                self.registry,
                recent_history=cluster_history,
                llm_classifier=lambda *_, **__: "general",
            )
            self.assertEqual(res.agent.id if res.agent else "", "cluster", followup)
            self.assertEqual(res.reason, "sticky:cluster", followup)

        # Explicit new-topic keyword must override sticky agent
        res_switch = route_message(
            "帮我把今天的会议纪要整理到知识库",
            self.registry,
            recent_history=cluster_history,
            llm_classifier=lambda *_, **__: None,
        )
        self.assertEqual(res_switch.agent.id if res_switch.agent else "", "docs")

        # Longer ambiguous follow-up forwards recent_history to llm_classifier
        captured: dict = {}

        def _fake_clf(text, registry, recent_history=None):
            captured["recent_history"] = recent_history
            return "cluster"

        res_ctx = route_message(
            "帮我把上面那个候选里的第二个账号也加上吧，谢谢",
            self.registry,
            recent_history=cluster_history,
            llm_classifier=_fake_clf,
        )
        self.assertEqual(res_ctx.agent.id if res_ctx.agent else "", "cluster")
        self.assertEqual(captured.get("recent_history"), cluster_history)

    @mock.patch("tools.cluster_jobs.get_storage_permissions")
    @mock.patch.object(llm_runner.requests, "post")
    def test_progress_callback_and_storage_card_action_collection(
        self, mock_post: mock.Mock, mock_get_storage: mock.Mock
    ) -> None:
        mock_get_storage.return_value = {
            "ok": True,
            "storage_match": {"status": "matched"},
            "matched_storage": {
                "bucket": "gpfs2-agent-deepresearch",
                "backend": "GPFS/gpfs2",
            },
            "resolved_users": [{"username": "bob", "display_name": "Bob"}],
        }
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_s1",
                                        "type": "function",
                                        "function": {
                                            "name": "cluster_get_storage_permissions",
                                            "arguments": json.dumps(
                                                {
                                                    "storage_query": "deepresearch",
                                                    "user_query": "bob",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "已匹配到 `gpfs2-agent-deepresearch`，请确认只读还是读写？"
                            }
                        }
                    ]
                },
            ),
        ]
        progress_steps: list[str] = []
        actions_out: list[dict] = []
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "给 bob 开 deepresearch 存储的权限",
                agent=self.registry.get("cluster"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_owner",
                is_owner=True,
                progress_callback=progress_steps.append,
                card_actions_out=actions_out,
            )
        self.assertIn("gpfs2-agent-deepresearch", out)
        self.assertEqual(progress_steps, ["正在匹配存储并查询权限"])
        self.assertEqual(len(actions_out), 1)
        self.assertEqual(actions_out[0]["type"], "storage_grant")
        self.assertEqual(actions_out[0]["storage"], "gpfs2-agent-deepresearch")
        self.assertEqual(actions_out[0]["users"], ["bob"])

        # Verify card button attachment & result formatting helpers
        c = lc.card("WorkBuddy · 集群任务", out, "purple")
        lc.attach_storage_grant_buttons(
            c,
            proposal_id="0123456789abcdef",
            storage="gpfs2-agent-deepresearch",
            users=["bob"],
        )
        rows = c["body"]["elements"][-2:]
        self.assertEqual([len(row["columns"]) for row in rows], [2, 1])
        btn_vals = [
            col["elements"][0]["behaviors"][0]["value"] for row in rows for col in row["columns"]
        ]
        self.assertEqual(btn_vals[0]["mode"], "READONLY")
        self.assertEqual(btn_vals[1]["mode"], "READWRITE")
        self.assertEqual(btn_vals[2]["action"], "wb_storage_cancel")

        title, body, template = lc._format_storage_grant_result(
            {
                "ok": True,
                "storage": {
                    "bucket": "gpfs2-agent-deepresearch",
                    "backend": "GPFS/gpfs2",
                },
                "mode": "READWRITE",
                "mode_label": "读写",
                "results": [
                    {
                        "username": "bob",
                        "display_name": "Bob",
                        "previous_mode": "NONE",
                        "mode": "READWRITE",
                        "mode_label": "读写",
                        "status": "granted",
                    }
                ],
            }
        )
        self.assertEqual(template, "green")
        self.assertIn("gpfs2-agent-deepresearch", body)
        self.assertIn("新增开通", body)

        owner_handlers = llm_runner._build_cluster_handlers(is_owner=True)
        with mock.patch.object(
            llm_runner.cluster_jobs,
            "grant_operator_permissions",
            return_value={"ok": True, "results": [{"username": "bob"}]},
        ) as mock_grant:
            res = owner_handlers["cluster_grant_operator"](
                username="bob",
                quota_groups=["default"],
                include_project_operator=True,
                dry_run=True,
            )
        self.assertTrue(res["ok"])
        mock_grant.assert_called_once_with(
            username="bob",
            include_project_operator=True,
            quota_groups=["default"],
            dry_run=True,
        )

        # Group @bot + @colleague mention expansion
        expanded_group = lc._prepare_agent_text(
            "@_user_1 给 @_user_2 添加操作员权限",
            {"@_user_1": "WorkBuddy", "@_user_2": "Bob"},
            chat_type="group",
        )
        self.assertEqual(expanded_group, "给 @Bob 添加操作员权限")

        expanded_adjacent = lc._prepare_agent_text(
            "@_user_1 @_user_2 给她开通操作员权限",
            {"@_user_1": "WorkBuddy", "@_user_2": "Bob"},
            chat_type="group",
        )
        self.assertEqual(expanded_adjacent, "@Bob 给她开通操作员权限")

        expanded_p2p = lc._prepare_agent_text(
            "@_user_1 给他开通操作员权限",
            {"@_user_1": "Bob"},
            chat_type="p2p",
        )
        self.assertEqual(expanded_p2p, "@Bob 给他开通操作员权限")

    def test_gpu_task_management_tools_owner_gate(self) -> None:
        non_owner = llm_runner._build_cluster_handlers(is_owner=False)
        for name in ("cluster_kill_gpu_tasks", "cluster_pin_gpu_tasks"):
            self.assertIn("权限不足", non_owner[name]()["error"])

        owner = llm_runner._build_cluster_handlers(is_owner=True)
        with mock.patch.object(
            llm_runner.cluster_jobs,
            "list_gpu_tasks",
            return_value={"ok": True, "running_count": 1, "tasks": []},
        ) as mock_list:
            res = owner["cluster_list_gpu_tasks"](username="alice", state="running")
        self.assertTrue(res["ok"])
        mock_list.assert_called_once_with(
            username="alice",
            state="running",
            quota_group="llmagent_gpu",
            task_type="all",
            node_name="",
            include_zero_gpu=False,
            include_nodes=False,
            pinned_only=False,
            limit=100,
        )
        with mock.patch.object(
            llm_runner.cluster_jobs,
            "list_gpu_tasks",
            return_value={"ok": True, "pinned_only": True, "pinned_count": 2, "tasks": []},
        ) as mock_pinned:
            res_pinned = owner["cluster_list_gpu_tasks"](username="all", state="all", pinned_only=True)
        self.assertTrue(res_pinned["ok"])
        mock_pinned.assert_called_once_with(
            username="all",
            state="all",
            quota_group="llmagent_gpu",
            task_type="all",
            node_name="",
            include_zero_gpu=False,
            include_nodes=False,
            pinned_only=True,
            limit=100,
        )

    @mock.patch.object(llm_runner.requests, "post")
    def test_multimodal_image_and_file_attachments_in_api_agent(self, mock_post: mock.Mock) -> None:
        mock_post.return_value = _FakeResponse(
            200,
            {"choices": [{"message": {"content": "图片是红色，文件内容已总结。"}}]},
        )
        attachments = [
            {
                "kind": "file",
                "filename": "notes.md",
                "format_label": "文本 (.md)",
                "extracted_text": "# 重点\n- 完成 A/B 实验",
            },
            {
                "kind": "image",
                "filename": "err.png",
                "format_label": "图片 (PNG)",
                "data_url": "data:image/png;base64,iVBORw0KGgo=",
            },
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "帮我总结一下",
                agent=self.registry.get("general"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                attachments=attachments,
            )
        self.assertIn("文件内容已总结", out)
        sent_messages = mock_post.call_args.kwargs["json"]["messages"]
        user_content = sent_messages[-1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "text")
        self.assertIn("完成 A/B 实验", user_content[0]["text"])
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertEqual(user_content[1]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo=")

    @mock.patch.object(llm_runner.requests, "post")
    def test_cluster_agent_refuses_stale_history_reuse_and_forces_live_tool_call(
        self, mock_post: mock.Mock
    ) -> None:
        mock_post.side_effect = [
            _FakeResponse(200, {"choices": [{"message": {"content": "当前该机器上没有任何运行中的任务。"}}]}),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_live_1",
                                        "type": "function",
                                        "function": {
                                            "name": "cluster_list_gpu_tasks",
                                            "arguments": json.dumps(
                                                {
                                                    "username": "all",
                                                    "state": "running",
                                                    "node_name": "gpu-node-01.cluster.example.com",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(200, {"choices": [{"message": {"content": "查到 3 个 0 卡 CPU 任务，请确认是否关闭。"}}]}),
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), mock.patch.object(
            llm_runner.cluster_jobs,
            "list_gpu_tasks",
            return_value={"ok": True, "running_count": 3, "tasks": [{"name": "acp-1", "gpus": 0, "cpus": 1}]},
        ) as mock_list:
            out = llm_runner.run_api_agent(
                "把这台机器上的所有任务都关闭 gpu-node-01.cluster.example.com",
                agent=self.registry.get("cluster"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                is_owner=True,
                conversation_history=[
                    {
                        "user_message": "把这台机器上的所有任务都关闭 gpu-node-01.cluster.example.com",
                        "assistant_reply": "当前该机器上没有任何运行中的任务。",
                    }
                ],
            )
        self.assertIn("3 个 0 卡 CPU 任务", out)
        mock_list.assert_called_once()
        # Second LLM call should enforce tool_choice="required"
        self.assertEqual(mock_post.call_args_list[1].kwargs["json"]["tool_choice"], "required")

    @mock.patch.object(llm_runner.requests, "post")
    def test_kill_button_attached_for_username_list_without_node_name(
        self, mock_post: mock.Mock
    ) -> None:
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_list_user_1",
                                        "type": "function",
                                        "function": {
                                            "name": "cluster_list_gpu_tasks",
                                            "arguments": json.dumps(
                                                {"username": "jitao", "state": "running"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {"choices": [{"message": {"content": "jitao 当前有 2 个运行中 GPU 任务，请回复确认 Kill。"}}]},
            ),
        ]
        actions_out: list[dict] = []
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), mock.patch.object(
            llm_runner.cluster_jobs,
            "list_gpu_tasks",
            return_value={
                "ok": True,
                "quota_group": "llmagent_gpu",
                "state_filter": "running",
                "username_filter": "jitao",
                "total_gpus": 16,
                "tasks": [
                    {"name": "job-jitao-1", "gpus": 8},
                    {"name": "job-jitao-2", "gpus": 8},
                ],
            },
        ):
            out = llm_runner.run_api_agent(
                "jitao的GPU任务停止",
                agent=self.registry.get("cluster"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                is_owner=True,
                card_actions_out=actions_out,
            )
        self.assertIn("确认 Kill", out)
        self.assertEqual(len(actions_out), 1)
        self.assertEqual(actions_out[0]["type"], "gpu_kill")
        self.assertEqual(actions_out[0]["task_names"], ["job-jitao-1", "job-jitao-2"])
        self.assertEqual(actions_out[0]["total_gpus"], 16)

    @mock.patch.object(llm_runner.requests, "post")
    def test_kill_button_cleared_after_real_kill(self, mock_post: mock.Mock) -> None:
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_list_then_kill_1",
                                        "type": "function",
                                        "function": {
                                            "name": "cluster_list_gpu_tasks",
                                            "arguments": json.dumps({"username": "jitao", "state": "running"}),
                                        },
                                    },
                                    {
                                        "id": "call_list_then_kill_2",
                                        "type": "function",
                                        "function": {
                                            "name": "cluster_kill_gpu_tasks",
                                            "arguments": json.dumps(
                                                {
                                                    "username": "jitao",
                                                    "state": "running",
                                                    "task_names": ["job-jitao-1"],
                                                    "dry_run": False,
                                                }
                                            ),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(200, {"choices": [{"message": {"content": "已停止 job-jitao-1。"}}]}),
        ]
        actions_out: list[dict] = []
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), mock.patch.object(
            llm_runner.cluster_jobs,
            "list_gpu_tasks",
            return_value={"ok": True, "total_gpus": 8, "tasks": [{"name": "job-jitao-1", "gpus": 8}]},
        ), mock.patch.object(
            llm_runner.cluster_jobs,
            "kill_gpu_tasks",
            return_value={"ok": True, "dry_run": False, "results": [{"name": "job-jitao-1", "status": "stopped"}]},
        ):
            llm_runner.run_api_agent(
                "确认Kill",
                agent=self.registry.get("cluster"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                is_owner=True,
                card_actions_out=actions_out,
            )
        self.assertEqual(actions_out, [])

    def test_docs_write_claim_detector_ignores_negations(self) -> None:
        self.assertTrue(llm_runner._looks_like_docs_write_claim("# ✅ 已完成：会议纪要已写入目标目录"))
        self.assertTrue(llm_runner._looks_like_docs_write_claim("## ✅ 已完成：会议纪要成功写入知识库"))
        self.assertTrue(llm_runner._looks_like_docs_write_claim("已沉淀到知识库「会议纪要」目录"))
        self.assertFalse(llm_runner._looks_like_docs_write_claim("❌ 未完成：写入知识库，子目录未能创建成功"))
        self.assertFalse(llm_runner._looks_like_docs_write_claim("权限不足，尚未写入，也没有创建任何页面"))

    @mock.patch.object(llm_runner.requests, "post")
    def test_docs_hallucinated_write_nudges_tool_call_and_succeeds(self, mock_post: mock.Mock) -> None:
        mock_post.side_effect = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "# ✅ 已完成：会议纪要已写入目标目录\nhttps://your-tenant.feishu.cn/wiki/fake"
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_wiki_create_1",
                                        "type": "function",
                                        "function": {
                                            "name": "wiki_create",
                                            "arguments": json.dumps(
                                                {
                                                    "title": "RUA项目模型评测进度同步会（2026-12-17）",
                                                    "content": "## 核心结论\n- 测试内容",
                                                    "parent_node_token": "WikiExampleFolderToken1234",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "已写入目标目录：https://your-tenant.feishu.cn/wiki/RealNodeToken123"
                            }
                        }
                    ]
                },
            ),
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}), mock.patch.object(
            llm_runner,
            "_wiki_create",
            return_value={
                "ok": True,
                "node_token": "RealNodeToken123",
                "url": "https://your-tenant.feishu.cn/wiki/RealNodeToken123",
            },
        ) as mock_create:
            out = llm_runner.run_api_agent(
                "重新在https://your-tenant.feishu.cn/wiki/WikiExampleFolderToken1234 这个目录下添加",
                agent=self.registry.get("docs"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                is_owner=True,
            )
        self.assertEqual(mock_create.call_count, 1)
        self.assertIn("RealNodeToken123", out)
        second_payload = mock_post.call_args_list[1].kwargs["json"]
        self.assertEqual(second_payload["tool_choice"], "required")

    @mock.patch.object(llm_runner.requests, "post")
    def test_docs_hallucinated_write_blocked_after_nudge(self, mock_post: mock.Mock) -> None:
        mock_post.side_effect = [
            _FakeResponse(200, {"choices": [{"message": {"content": "✅ 已完成：会议纪要成功写入知识库"}}]}),
            _FakeResponse(200, {"choices": [{"message": {"content": "✅ 已完成：会议纪要成功写入知识库"}}]}),
        ]
        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out = llm_runner.run_api_agent(
                "开通了目录权限，再尝试一下",
                agent=self.registry.get("docs"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                is_owner=True,
            )
        self.assertIn("未实际执行写入操作", out)
        self.assertNotIn("成功写入知识库", out)


if __name__ == "__main__":
    unittest.main()
