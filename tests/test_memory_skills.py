"""Unit tests for short-term conversation memory, long-term RBAC memories, and skills."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agents import load_agents  # noqa: E402
import llm_runner  # noqa: E402
import long_connection as lc  # noqa: E402
from memory import MemoryStore  # noqa: E402
from permissions import AccessPolicy, PermissionConfig, PermissionStore  # noqa: E402
from skills_loader import load_skills  # noqa: E402


class _FakeResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body, ensure_ascii=False)

    def json(self) -> dict:
        return self._body


class TestMemoryAndSkills(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "workbuddy.db"
        self.perm_store = PermissionStore(self.db_path)
        self.perm_store.init()
        self.mem_store = MemoryStore(self.db_path)
        self.mem_store.init()
        self.registry = load_agents(BASE_DIR / "agents")
        self.skills = load_skills(BASE_DIR / "skills")
        self.config = PermissionConfig(
            owner_open_ids=("ou_owner",),
            allowed_chat_ids=(),
            allow_p2p_general=False,
            db_path=self.db_path,
            confirmation_ttl_seconds=300,
            default_chat_agents=("general", "docs"),
        )
        self.policy = AccessPolicy(self.config, self.perm_store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_short_term_history_isolated_per_user_and_chat(self) -> None:
        self.mem_store.record_turn(
            chat_id="oc_1",
            sender_open_id="ou_a",
            agent_id="inbox",
            user_message="今天有什么待办",
            assistant_reply="有 3 条待办",
        )
        self.mem_store.record_turn(
            chat_id="oc_1",
            sender_open_id="ou_b",
            agent_id="general",
            user_message="你好",
            assistant_reply="你好呀",
        )

        turns_a = self.mem_store.recent_turns(chat_id="oc_1", sender_open_id="ou_a", limit=6)
        turns_b = self.mem_store.recent_turns(chat_id="oc_1", sender_open_id="ou_b", limit=6)
        self.assertEqual(len(turns_a), 1)
        self.assertEqual(turns_a[0]["user_message"], "今天有什么待办")
        self.assertEqual(len(turns_b), 1)
        self.assertEqual(turns_b[0]["user_message"], "你好")

        removed = self.mem_store.clear_turns(chat_id="oc_1", sender_open_id="ou_a")
        self.assertEqual(removed, 1)
        self.assertEqual(
            self.mem_store.recent_turns(chat_id="oc_1", sender_open_id="ou_a", limit=6),
            [],
        )
        # User B untouched
        self.assertEqual(
            len(self.mem_store.recent_turns(chat_id="oc_1", sender_open_id="ou_b", limit=6)),
            1,
        )

    def test_long_term_memory_isolation_and_dedup(self) -> None:
        m1 = self.mem_store.save_memory(
            scope="user",
            scope_id="ou_owner",
            content="消息整理时忽略重保群、交流群",
            created_by="ou_owner",
            category="inbox_filter",
        )
        self.assertFalse(m1["deduplicated"])

        m2 = self.mem_store.save_memory(
            scope="user",
            scope_id="ou_owner",
            content="消息整理时忽略重保群、交流群",
            created_by="ou_owner",
            category="inbox_filter",
        )
        self.assertTrue(m2["deduplicated"])
        self.assertEqual(m1["id"], m2["id"])

        # Another user cannot see or delete owner's personal memory
        self.assertEqual(
            self.mem_store.list_memories(sender_open_id="ou_other", scope="user"),
            [],
        )
        ok, msg = self.mem_store.delete_memory(
            m1["id"], sender_open_id="ou_other", chat_id="oc_1", is_chat_admin=True
        )
        self.assertFalse(ok)
        self.assertIn("权限不足", msg)

        # Prompt injection includes owner's memory
        prompt_block = self.mem_store.format_memories_for_prompt(
            sender_open_id="ou_owner", chat_id="oc_1", chat_type="p2p"
        )
        self.assertIn("忽略重保群、交流群", prompt_block)

    def test_memory_and_skills_management_commands(self) -> None:
        self.perm_store.ensure_chat("oc_1", "ou_owner")
        # Member can add personal memory
        res = lc.handle_management_command(
            "/memory add 回复尽量不超过 5 条要点",
            sender_open_id="ou_member",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
            memory_store=self.mem_store,
            skill_registry=self.skills,
        )
        self.assertEqual(res[2], "blue")
        self.assertIn("个人长期记忆", res[1])

        # Member cannot add chat memory
        res_deny = lc.handle_management_command(
            "/memory add --chat 本群周报放研发目录",
            sender_open_id="ou_member",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
            memory_store=self.mem_store,
            skill_registry=self.skills,
        )
        self.assertEqual(res_deny[2], "red")

        # Owner can add chat memory
        res_chat = lc.handle_management_command(
            "/memory add --chat 本群周报放研发目录",
            sender_open_id="ou_owner",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
            memory_store=self.mem_store,
            skill_registry=self.skills,
        )
        self.assertEqual(res_chat[2], "blue")
        self.assertIn("群共享记忆", res_chat[1])

        # /skills lists starter skills
        res_skills = lc.handle_management_command(
            "/skills",
            sender_open_id="ou_owner",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
            memory_store=self.mem_store,
            skill_registry=self.skills,
        )
        self.assertIn("daily-inbox-briefing", res_skills[1])
        self.assertIn("meeting-to-wiki", res_skills[1])

    def test_skill_matching_by_agent_and_trigger(self) -> None:
        matched = self.skills.match("今天有什么要处理的事项？", agent_id="inbox")
        self.assertEqual([s.id for s in matched], ["daily-inbox-briefing"])

        # Same text under wrong agent does not match inbox-only skill
        self.assertEqual(self.skills.match("今天有什么要处理的事项？", agent_id="docs"), [])

        # Explicit skill lookup
        explicit = self.skills.match("任意文本", explicit_skill_id="meeting-to-wiki")
        self.assertEqual([s.id for s in explicit], ["meeting-to-wiki"])

        # Directory-based skills load and respect agent scopes
        for expected_id in (
            "lark-doc-writing",
            "lark-message-format",
            "clarify-question",
            "progress-status",
            "comparison-report",
            "engineering-doc",
        ):
            self.assertIsNotNone(self.skills.get(expected_id), f"missing skill: {expected_id}")

        self.assertEqual(
            [s.id for s in self.skills.match("帮我写飞书文档并迭代结构", agent_id="docs")],
            ["lark-doc-writing"],
        )
        self.assertEqual(
            self.skills.match("帮我写飞书文档并迭代结构", agent_id="general"),
            [],
        )
        self.assertEqual(
            [s.id for s in self.skills.match("汇报一下当前进度", agent_id="general")],
            ["progress-status"],
        )
        self.assertEqual(
            [s.id for s in self.skills.match("帮我做个技术选型对比报告", agent_id="general")],
            ["comparison-report"],
        )
        self.assertEqual(
            [s.id for s in self.skills.match("写一份故障复盘 RCA", agent_id="docs")],
            ["engineering-doc"],
        )
        self.assertEqual(
            [s.id for s in self.skills.match("帮我起草公告发给群里", agent_id="general")],
            ["lark-message-format"],
        )
        self.assertEqual(
            [s.id for s in self.skills.match("帮我澄清一下需求边界", agent_id="general")],
            ["clarify-question"],
        )

    @mock.patch.object(llm_runner.requests, "post")
    def test_general_agent_calls_memory_save_and_inbox_receives_it(
        self, mock_post: mock.Mock
    ) -> None:
        # Turn 1: User tells general "后续重保群、交流群不用整理给我" -> model calls memory_save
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
                                        "id": "call_mem_1",
                                        "type": "function",
                                        "function": {
                                            "name": "memory_save",
                                            "arguments": json.dumps(
                                                {
                                                    "content": "消息整理时忽略重保群和各类交流群",
                                                    "category": "inbox_filter",
                                                    "scope": "user",
                                                },
                                                ensure_ascii=False,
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
                {"choices": [{"message": {"content": "好的，已记住该偏好。"}}]},
            ),
            # Turn 2: Next call to inbox receives injected memory + history + matched skill
            _FakeResponse(
                200,
                {"choices": [{"message": {"content": "已按你的偏好过滤交流群。"}}]},
            ),
        ]

        with mock.patch.dict(os.environ, {"INTERN_AI_API_KEY": "test-key"}):
            out1 = llm_runner.run_api_agent(
                "后续重保群、交流群不用整理给我",
                agent=self.registry.get("general"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_owner",
                chat_id="oc_p2p",
                chat_type="p2p",
                is_owner=True,
                memory_store=self.mem_store,
            )
            self.assertIn("已记住", out1)

            # Verify memory is persisted in SQLite
            saved = self.mem_store.list_memories(sender_open_id="ou_owner", scope="user")
            self.assertEqual(len(saved), 1)
            self.assertIn("忽略重保群和各类交流群", saved[0]["content"])

            # Turn 2: call inbox with history + matched skill
            self.mem_store.record_turn(
                chat_id="oc_p2p",
                sender_open_id="ou_owner",
                agent_id="general",
                user_message="后续重保群、交流群不用整理给我",
                assistant_reply=out1,
            )
            history = self.mem_store.recent_turns(chat_id="oc_p2p", sender_open_id="ou_owner")
            matched = self.skills.match("今天有什么要处理的事项？", agent_id="inbox")

            llm_runner.run_api_agent(
                "今天有什么要处理的事项？",
                agent=self.registry.get("inbox"),
                preset_name="sage",
                model_presets=lc.MODEL_PRESETS,
                sender_open_id="ou_owner",
                chat_id="oc_p2p",
                chat_type="p2p",
                is_owner=True,
                memory_store=self.mem_store,
                conversation_history=history,
                matched_skills=matched,
            )

        third_payload = mock_post.call_args_list[2].kwargs["json"]
        sys_prompt = third_payload["messages"][0]["content"]
        self.assertIn("忽略重保群和各类交流群", sys_prompt)
        self.assertIn("每日待办与消息简报", sys_prompt)
        # History turn should appear before latest user message
        self.assertEqual(third_payload["messages"][1]["role"], "user")
        self.assertIn("后续重保群", third_payload["messages"][1]["content"])
        self.assertEqual(third_payload["messages"][-1]["content"], "今天有什么要处理的事项？")


if __name__ == "__main__":
    unittest.main()
