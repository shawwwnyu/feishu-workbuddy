"""Unit tests for Scenario B RBAC, per-chat isolation, wiki guard, and confirmations."""

from __future__ import annotations

import os
import json
import sys
import tempfile
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agents import load_agents  # noqa: E402
import long_connection as lc  # noqa: E402
from permissions import AccessPolicy, PermissionConfig, PermissionStore  # noqa: E402
from tools import feishu_api, feishu_wiki  # noqa: E402
from tools.cluster_jobs import ClusterTaskWatcher


class TestPermissionsScenarioB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "workbuddy.db"
        self.store = PermissionStore(self.db_path)
        self.store.init()
        self.registry = load_agents(BASE_DIR / "agents")
        self.config = PermissionConfig(
            owner_open_ids=("ou_owner",),
            allowed_chat_ids=(),
            allow_p2p_general=False,
            db_path=self.db_path,
            confirmation_ttl_seconds=300,
            default_chat_agents=("general", "docs"),
        )
        self.policy = AccessPolicy(self.config, self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_table_preserves_escaped_and_malformed_rows(self):
        sample = "|任务|状态|\n|---|---|\n|A|正常|\n|B|错误 A\\|B|\n|C|正常|"
        table = lc.card("查询", sample)["body"]["elements"][0]
        self.assertEqual([row["col_1"] for row in table["rows"]], ["正常", "错误 A|B", "正常"])
        malformed = sample.replace(r"A\|B", "A|B")
        self.assertEqual(lc.card("查询", malformed)["body"]["elements"][0]["content"], malformed)

    def test_private_resend_pages_and_no_group_fallback(self):
        self.store.claim_message("m", None, owner=("g", "ou_owner"))
        self.store.start_message("m")
        self.store.task_progress("m", "general", "done", "第一部分第二部分")
        self.store.complete_message("m")
        tid = self.store.task("m")["task_id"]
        with mock.patch.multiple(lc, ACCESS_POLICY=self.policy, PERMISSION_STORE=self.store, MAX_CARD_TEXT=4), \
                mock.patch.object(lc, "reply") as group, \
                mock.patch.object(lc, "send_open_id_card_raw", side_effect=TimeoutError()) as dm:
            lc.process_message("cmd", f"/resend {tid}", chat_id="g", sender_open_id="ou_owner")
            self.assertEqual(dm.call_args.args[0], "ou_owner")
            self.assertIn("第一部分", str(dm.call_args))
            self.assertNotIn("第一部分", str(group.call_args))
            self.assertIn("私聊未送达", str(group.call_args))
            page = lc._personal_panel(["/resend", tid], "g", "ou_owner", "group", 1)
            self.assertIn("第二部分", str(page))
            self.assertFalse(page["config"]["enable_forward"])

    def test_expired_approval_removes_actions_without_losing_body(self):
        proposal = self.store.create_confirmation(chat_id="g", message_id="m", sender_open_id="ou_owner",
                                                  agent_id="docs", prompt="覆盖文档", reason="覆盖",
                                                  ttl_seconds=60)
        with self.store.connect() as db:
            db.execute("UPDATE pending_confirmations SET expires_at='2020-01-01T00:00:00+00:00'")
        with mock.patch.object(lc, "PERMISSION_STORE", self.store), \
                mock.patch.object(lc, "_approval_cards", {"approval": lc.build_confirmation_card(proposal)}), \
                mock.patch.object(lc, "patch_card_raw") as patch:
            lc._refresh_approvals()
            updated = patch.call_args.args[1]
            self.assertIn("覆盖文档", str(updated))
            self.assertIn("已过期", str(updated))
            self.assertNotIn("wb_confirm", str(updated))

    def test_welcome_and_gpu_refresh(self):
        with mock.patch.object(lc, "ACCESS_POLICY", self.policy):
            self.assertNotIn("wb_gpu", str(lc._welcome("c", "member", "group")))
            self.assertIn("wb_gpu", str(lc._welcome("c", "ou_owner", "group")))
        data = dict(ok=True, quota_group="gpu", queued_count=1, queued_gpus=8, total_tasks=1,
                    tasks=[dict(name="demo", state="queued", gpus=8)])
        with mock.patch("tools.cluster_jobs.list_gpu_tasks", return_value=data) as read:
            panel = lc._gpu_panel(True, "group")
            self.assertEqual(read.call_args.kwargs["state"], "queued")
            self.assertIn("demo", str(panel))
            self.assertIn("刷新数据", str(panel))

    def test_notification_batch_does_not_mix_chats(self):
        notify = mock.Mock()
        watcher = ClusterTaskWatcher(get_task_fn=mock.Mock(return_value={"task": {"phase": "Succeeded"}}))
        for name, chat in (("first", "a"), ("second", "a"), ("third", "b")):
            watcher.watch(task_type="rjob", name=name, chat_id=chat, quota_group="q",
                          notify_fn=notify, start_thread=False)
        watcher.poll_once()
        self.assertEqual(notify.call_count, 2)
        bodies = {c.args[0]: c.args[2] for c in notify.call_args_list}
        self.assertIn("second", bodies["a"])
        self.assertNotIn("third", bodies["a"])
        self.assertIn("third", bodies["b"])

    def command(self, text, chat="c"):
        return lc.handle_management_command(text, chat_id=chat, sender_open_id="ou_owner",
                                            chat_type="p2p", policy=self.policy)

    def test_queue_capacity_and_stop(self):
        with mock.patch.object(lc, "PERMISSION_STORE", self.store), \
                mock.patch.object(lc, "_session_queues", {}), \
                mock.patch.object(lc, "executor"), mock.patch.object(lc, "fast_executor") as fast:
            for n in range(33):
                lc._enqueue_message(None, str(n), "test", fast=False, chat_id="c", sender_open_id="ou_owner")
            busy = [call for call in fast.submit.call_args_list if call.args[0] is lc.reply_card]
            self.assertEqual(len(busy), 1)
            self.assertEqual(busy[0].args[1], "32")
            self.assertTrue(any(call.args[:2] == (lc._ack_pending, "31") for call in fast.submit.call_args_list))
            self.assertIn("排队 32", self.command("/queue")[1])
            self.assertIsNone(self.store.task("32"))
            tid = self.store.task("31")["task_id"]
            self.assertIn(tid, self.command("/tasks")[1])
            self.assertIn("排队中", self.command("/task-status " + tid)[1])
            self.assertIn("已取消", self.command("/stop " + tid)[1])
            self.assertFalse(self.store.start_message("31"))
            self.assertIn("排队 31", self.command("/queue")[1])

    def test_recovery_keeps_order_and_skips_missing_dependencies(self):
        for mid, chat in (("a", "c"), ("b", "c"), ("x", "lost"), ("y", "lost"), ("z", "file")):
            payload = json.dumps([mid, {"chat_id": chat, "sender_open_id": "ou_owner"}])
            self.store.claim_message(mid, None, owner=(chat, "ou_owner"), payload=payload)
        self.store.start_message("x")
        self.store.set_attachment_session("file", "ou_owner", True)
        with mock.patch.object(lc, "PERMISSION_STORE", self.store), \
                mock.patch.object(lc, "process_message") as handle, \
                ThreadPoolExecutor(max_workers=2) as pool, mock.patch.object(lc, "executor", pool):
            lc._restore_tasks()
        self.assertEqual([c.args[0] for c in handle.call_args_list], ["a", "b"])
        self.assertIn("待核对", self.command("/tasks", "lost")[1])
        self.assertIn("已暂停", self.command("/tasks", "lost")[1])
        self.assertIn("已暂停", self.command("/tasks", "file")[1])
        self.assertEqual(self.store.recover_queue(), [])

    def test_resend_feedback_expiry_and_clear(self):
        self.store.claim_message("m", None, owner=("c", "ou_owner"))
        self.store.start_message("m")
        self.store.task_progress("m", "general", "done", "原回复")
        self.store.message_state("m", "delivery_failed")
        tid = self.store.task("m")["task_id"]
        with mock.patch.object(lc, "run_agent") as run:
            self.assertEqual(self.command("/resend " + tid)[1], "原回复")
            self.assertNotIn("原回复", self.command("/resend " + tid, "other")[1])
            run.assert_not_called()
        self.command(f"/feedback {tid} 有帮助")
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT feedback FROM bot_tasks").fetchone()[0], "有帮助")
            db.execute("UPDATE bot_tasks SET result_at=datetime('now','-24 hours')")
        self.assertIn("超过", self.command("/resend " + tid)[1])
        self.store.expire_results()
        with self.store.connect() as db:
            self.assertIsNone(db.execute("SELECT result FROM bot_tasks").fetchone()[0])
        self.store.task_progress("m", "general", "done", "原回复")
        with mock.patch.object(lc, "MEMORY_STORE", mock.Mock(clear_turns=mock.Mock(return_value=0))):
            self.command("/clear")
        self.assertNotIn("原回复", self.command("/resend " + tid)[1])

    def test_watch_commands_only_change_current_chat(self):
        watcher = ClusterTaskWatcher()
        for chat in ("c", "other"):
            watcher.watch(task_type="rjob", name=chat, chat_id=chat, quota_group="q",
                          notify_fn=mock.Mock(), start_thread=False)
        with mock.patch("tools.cluster_jobs.DEFAULT_WATCHER", watcher):
            self.assertNotIn("other", self.command("/watchlist")[1])
            self.assertIn("已取消", self.command("/unwatch rjob c")[0])
            self.assertEqual([r["name"] for r in watcher.list_watches()], ["other"])

    def test_duplicate_delivery_and_interrupted_restart(self):
        with mock.patch.object(lc, "PERMISSION_STORE", self.store), \
                mock.patch.object(lc, "executor") as pool:
            pool.submit.side_effect = RuntimeError("shutting down")
            with self.assertRaises(RuntimeError):
                lc._enqueue_message("e", "m", "hello", fast=False, chat_id="c", sender_open_id="u")
        self.assertTrue(self.store.claim_message("m", "e"))
        self.store.message_state("m", "running")
        self.assertTrue(self.store.claim_message("q", "queued"))
        restored = PermissionStore(self.db_path)
        restored.init()
        self.assertEqual(restored.recover_interrupted(), (1, 1))
        self.assertFalse(restored.claim_message("m", "other"))
        self.assertFalse(restored.claim_message("other", "e"))
        with restored.connect() as db:
            self.assertEqual(dict(db.execute("SELECT message_id,state FROM message_receipts")),
                             {"m": "unknown", "q": "interrupted"})

    def test_attachment_order_and_result_retry(self):
        entered, release = threading.Event(), threading.Event()

        def download(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test stalled")
            return [{"kind": "file", "filename": "demo.txt", "text": "demo"}]

        def enqueue(mid, text, **kwargs):
            lc._enqueue_message("event-" + mid, mid, text, fast=False, chat_id="chat",
                                sender_open_id="ou_owner", chat_type="p2p", **kwargs)

        with mock.patch.multiple(lc, PERMISSION_STORE=self.store, ACCESS_POLICY=self.policy,
                                 MEMORY_STORE=mock.Mock(recent_turns=mock.Mock(return_value=[])),
                                 PENDING_ATTACHMENTS=lc.PendingAttachmentBuffer(),
                                 add_ack_reaction=mock.Mock(), tenant_token=mock.Mock(return_value="test"),
                                 fetch_and_parse_attachments=download, format_attachment_receipt=mock.Mock(return_value="ok")), \
                mock.patch.object(lc, "reply_card") as fallback, \
                mock.patch.object(lc, "reply", side_effect=[TimeoutError(), "ok", TimeoutError(), TimeoutError()]) as reply, \
                mock.patch.object(lc, "run_agent", return_value="done") as run, \
                ThreadPoolExecutor(max_workers=3) as pool, mock.patch.object(lc, "executor", pool):
            enqueue("file", "", attachment_refs=[mock.Mock()])
            self.assertTrue(entered.wait(3))
            enqueue("first", "/general 请总结这个文件")
            enqueue("first", "/general 请总结这个文件")
            enqueue("second", "/general 今天天气怎样")
            release.set()
        self.assertEqual([len(c.kwargs["attachments"] or []) for c in run.call_args_list], [1, 0])
        self.assertEqual(reply.call_count, 4)
        elements = reply.call_args_list[0].args[1]["body"]["elements"]
        self.assertEqual(elements, [{"tag": "markdown", "content": "done"}])
        self.assertEqual(reply.call_args_list[0].kwargs["reply_uuid"], reply.call_args_list[1].kwargs["reply_uuid"])
        self.assertIn("结果回传异常", fallback.call_args.args[1])
        with self.store.connect() as db:
            states = dict(db.execute("SELECT message_id,state FROM message_receipts"))
        self.assertEqual(states, {"file": "completed", "first": "completed", "second": "delivery_failed"})

    def test_watch_restart_fanout_and_cancel(self):
        notify = mock.Mock()
        fetch = mock.Mock(return_value={"task": {"phase": "Succeeded"}})
        watcher = ClusterTaskWatcher(get_task_fn=fetch)
        watcher.restore(self.store, notify, start_thread=False)
        for chat in ("a", "b", "c"):
            watcher.watch(task_type="rjob", name="demo", chat_id=chat, quota_group="default",
                          notify_fn=notify, start_thread=False)
        self.assertTrue(watcher.unwatch("rjob", "demo", chat_id="c"))
        restored = ClusterTaskWatcher(get_task_fn=fetch)
        restored.restore(self.store, notify, start_thread=False)
        self.assertEqual(restored.poll_once(), 0)
        fetch.assert_called_once()
        self.assertCountEqual([call.args[0] for call in notify.call_args_list], ["a", "b"])
        fresh = ClusterTaskWatcher(get_task_fn=fetch)
        fresh.restore(self.store, notify, start_thread=False)
        self.assertEqual(fresh.list_watches(), [])

    def test_confirmation_interrupted_after_claim(self):
        pid = self.store.create_confirmation(chat_id="chat", message_id="mid", sender_open_id="ou_owner",
                                             agent_id="docs", prompt="test", reason="test",
                                             ttl_seconds=300)["proposal_id"]
        self.store.resolve_confirmation(pid, chat_id="chat", actor="ou_owner", confirm=True)
        self.store.recover_interrupted()
        with mock.patch.object(lc, "run_agent") as run:
            _, body, _ = lc.execute_confirmed_proposal(pid, actor_open_id="ou_owner", chat_id="chat",
                                                       policy=self.policy)
            run.assert_not_called()
        self.assertIn("待核对", body)

    def test_agent_yaml_access_and_isolation_metadata(self) -> None:
        docs_agent = self.registry.get("docs")
        self.assertEqual(self.registry.get("inbox").access, "owner")
        self.assertEqual(docs_agent.access, "member")
        self.assertIn("删除", docs_agent.confirm_keywords)
        self.assertIsNone(
            lc.match_confirm_keyword(
                docs_agent,
                "TBS 没有学习到dpsk的方法，仅覆盖思维链长度变长，整理写到知识库",
            )
        )
        self.assertEqual(
            lc.match_confirm_keyword(docs_agent, "帮我覆盖页面里的旧内容"),
            "覆盖页面",
        )
        self.assertEqual(self.registry.get("general").access, "member")
        self.assertTrue(self.registry.get("general").isolated_workdir)

    def test_fail_closed_when_no_owner_configured(self) -> None:
        empty_cfg = PermissionConfig(
            owner_open_ids=(),
            allowed_chat_ids=(),
            allow_p2p_general=False,
            db_path=self.db_path,
            confirmation_ttl_seconds=300,
            default_chat_agents=("general", "docs"),
        )
        policy = AccessPolicy(empty_cfg, self.store)
        ok, reason = policy.can_use_agent(
            sender_open_id="ou_anyone",
            chat_id="oc_1",
            chat_type="group",
            agent_id="general",
            agent_access="member",
        )
        self.assertFalse(ok)
        self.assertIn("FEISHU_OWNER_OPEN_IDS", reason)

        # /whoami still works so user can discover open_id
        res = lc.handle_management_command(
            "/whoami",
            sender_open_id="ou_anyone",
            chat_id="oc_1",
            chat_type="group",
            policy=policy,
            registry=self.registry,
        )
        self.assertIsNotNone(res)
        self.assertIn("ou_anyone", res[1])

    def test_role_hierarchy_and_cross_chat_isolation(self) -> None:
        # Owner initializes chat A and adds ou_admin_a
        self.store.ensure_chat("oc_a", "ou_owner")
        self.store.add_chat_admins("oc_a", ["ou_admin_a"], "ou_owner")
        self.store.ensure_chat("oc_b", "ou_owner")

        # Owner can use all agents everywhere
        for agent_id, access in [("inbox", "owner"), ("docs", "admin"), ("general", "member")]:
            ok, _ = self.policy.can_use_agent(
                sender_open_id="ou_owner",
                chat_id="oc_a",
                chat_type="group",
                agent_id=agent_id,
                agent_access=access,
            )
            self.assertTrue(ok, f"owner should access {agent_id}")

        # Admin in chat A: docs/general allowed, inbox denied
        self.assertTrue(
            self.policy.can_use_agent(
                sender_open_id="ou_admin_a",
                chat_id="oc_a",
                chat_type="group",
                agent_id="docs",
                agent_access="admin",
            )[0]
        )
        ok_inbox, msg_inbox = self.policy.can_use_agent(
            sender_open_id="ou_admin_a",
            chat_id="oc_a",
            chat_type="group",
            agent_id="inbox",
            agent_access="owner",
        )
        self.assertFalse(ok_inbox)
        self.assertIn("超级管理员", msg_inbox)

        # Admin in chat A is ONLY a regular member in chat B (no cross-chat privilege!)
        self.assertEqual(self.policy.role_for("ou_admin_a", "oc_b", "group"), "member")
        self.assertFalse(
            self.policy.can_use_agent(
                sender_open_id="ou_admin_a",
                chat_id="oc_b",
                chat_type="group",
                agent_id="docs",
                agent_access="admin",
            )[0]
        )

        # Regular member in chat A: general allowed, docs denied
        self.assertTrue(
            self.policy.can_use_agent(
                sender_open_id="ou_member",
                chat_id="oc_a",
                chat_type="group",
                agent_id="general",
                agent_access="member",
            )[0]
        )
        self.assertFalse(
            self.policy.can_use_agent(
                sender_open_id="ou_member",
                chat_id="oc_a",
                chat_type="group",
                agent_id="docs",
                agent_access="admin",
            )[0]
        )

        # Uninitialized chat C: regular member denied
        self.assertFalse(
            self.policy.can_use_agent(
                sender_open_id="ou_member",
                chat_id="oc_uninit",
                chat_type="group",
                agent_id="general",
                agent_access="member",
            )[0]
        )

        # P2P: non-owner denied by default
        self.assertFalse(
            self.policy.can_use_agent(
                sender_open_id="ou_member",
                chat_id="oc_p2p",
                chat_type="p2p",
                agent_id="general",
                agent_access="member",
            )[0]
        )

    def test_management_commands_admin_and_config(self) -> None:
        # Non-owner cannot /config init
        res = lc.handle_management_command(
            "/config init",
            sender_open_id="ou_member",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertEqual(res[2], "red")

        # Owner initializes chat
        res = lc.handle_management_command(
            "/config init",
            sender_open_id="ou_owner",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertEqual(res[2], "blue")

        # Owner adds admin via mention placeholder
        res = lc.handle_management_command(
            "@_user_1 /admin add @_user_2",
            sender_open_id="ou_owner",
            chat_id="oc_1",
            chat_type="group",
            mentions={"@_user_1": "ou_bot", "@_user_2": "ou_admin1"},
            policy=self.policy,
            registry=self.registry,
        )
        self.assertIn("新增 1 名", res[1])
        self.assertTrue(self.policy.is_chat_admin("oc_1", "ou_admin1"))

        # Owner cannot delete env super admin via chat command
        res = lc.handle_management_command(
            "/admin delete ou_owner",
            sender_open_id="ou_owner",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertEqual(res[2], "red")
        self.assertIn("环境变量", res[1])

        # Chat admin binds wiki root URL
        res = lc.handle_management_command(
            "/config wiki https://your-tenant.feishu.cn/wiki/NodeRoot12345",
            sender_open_id="ou_admin1",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertIn("NodeRoot12345", res[1])
        self.assertEqual(
            self.policy.effective_wiki_scope("oc_1", "group"),
            ("NodeRoot12345", None),
        )

        # Chat admin restricts enabled agents to general only
        res = lc.handle_management_command(
            "/config agents general",
            sender_open_id="ou_admin1",
            chat_id="oc_1",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertIn("general", res[1])
        ok_docs, msg_docs = self.policy.can_use_agent(
            sender_open_id="ou_admin1",
            chat_id="oc_1",
            chat_type="group",
            agent_id="docs",
            agent_access="admin",
        )
        self.assertFalse(ok_docs)
        self.assertIn("未启用助手", msg_docs)

    def test_isolated_workdir_and_env_sanitization(self) -> None:
        general = self.registry.get("general")
        cmd = lc.build_codex_command("你好", preset_name="gpt", agent=general)
        workdir = cmd[cmd.index("-C") + 1]
        self.assertEqual(Path(workdir), lc.ISOLATED_WORKDIR)
        self.assertNotEqual(Path(workdir).resolve(), BASE_DIR.resolve())

        with mock.patch.dict(
            os.environ,
            {
                "FEISHU_APP_SECRET": "top-secret",
                "INTERN_AI_API_KEY": "llm-secret",
                "FEISHU_USER_TOKEN_FILE": "/tmp/owner.json",
                "FEISHU_OWNER_OPEN_IDS": "ou_owner",
            },
        ):
            env_member = lc.build_codex_env(
                general,
                sender_open_id="ou_member",
                is_owner=False,
                wiki_root_token=None,
            )
            self.assertNotIn("FEISHU_APP_SECRET", env_member)
            self.assertNotIn("FEISHU_USER_TOKEN_FILE", env_member)
            self.assertNotIn("FEISHU_OWNER_OPEN_IDS", env_member)
            self.assertEqual(env_member["INTERN_AI_API_KEY"], "llm-secret")
            self.assertEqual(env_member["FEISHU_ALLOW_LEGACY_USER_TOKEN"], "0")
            self.assertEqual(env_member["FEISHU_CURRENT_USER_OPEN_ID"], "ou_member")

            # Non-owner must not fall back to owner's legacy token file
            with mock.patch.dict(
                os.environ,
                {
                    "FEISHU_CURRENT_USER_OPEN_ID": "ou_member",
                    "FEISHU_ALLOW_LEGACY_USER_TOKEN": "0",
                    "FEISHU_USER_TOKENS_DIR": str(Path(self._tmp.name) / "tokens"),
                },
                clear=False,
            ):
                resolved = feishu_api._user_token_path()
                self.assertEqual(resolved.name, "ou_member.json")
                self.assertFalse(resolved.exists())

    @mock.patch.object(feishu_wiki, "api_request")
    def test_wiki_subtree_scope_enforcement(self, mock_api: mock.Mock) -> None:
        # Hierarchy: root_A -> child_A -> leaf_A; root_B -> other_B
        nodes = {
            "root_A": {"node_token": "root_A", "parent_node_token": "", "space_id": "sp1", "obj_token": "d0", "obj_type": "docx"},
            "child_A": {"node_token": "child_A", "parent_node_token": "root_A", "space_id": "sp1", "obj_token": "d1", "obj_type": "docx"},
            "leaf_A": {"node_token": "leaf_A", "parent_node_token": "child_A", "space_id": "sp1", "obj_token": "d2", "obj_type": "docx"},
            "other_B": {"node_token": "other_B", "parent_node_token": "root_B", "space_id": "sp1", "obj_token": "d3", "obj_type": "docx"},
            "root_B": {"node_token": "root_B", "parent_node_token": "", "space_id": "sp1", "obj_token": "d4", "obj_type": "docx"},
        }

        def fake_api(method: str, path: str, **kwargs):
            if path == "/wiki/v2/spaces/get_node":
                tok = kwargs["params"]["token"]
                return {"node": nodes[tok]}
            return {"content": "ok"}

        mock_api.side_effect = fake_api
        with mock.patch.dict(os.environ, {"FEISHU_WIKI_ALLOWED_ROOT_TOKEN": "root_A"}):
            # Inside subtree: allowed
            feishu_wiki.enforce_wiki_scope("root_A")
            feishu_wiki.enforce_wiki_scope("leaf_A")
            # Outside subtree: blocked
            with self.assertRaises(feishu_wiki.FeishuAPIError) as ctx:
                feishu_wiki.read_page("other_B")
            self.assertIn("权限拒绝", str(ctx.exception))

    def test_destructive_confirmation_flow(self) -> None:
        self.store.ensure_chat("oc_1", "ou_owner")
        self.store.add_chat_admins("oc_1", ["ou_admin1"], "ou_owner")
        proposal = self.store.create_confirmation(
            chat_id="oc_1",
            message_id="om_1",
            sender_open_id="ou_admin1",
            agent_id="docs",
            prompt="删除过期页面",
            reason="删除",
            ttl_seconds=300,
        )
        pid = proposal["proposal_id"]

        # Member cannot confirm
        title, body, tmpl = lc.execute_confirmed_proposal(
            pid,
            actor_open_id="ou_member",
            chat_id="oc_1",
            confirm=True,
            policy=self.policy,
            registry=self.registry,
        )
        self.assertEqual(tmpl, "red")
        self.assertIn("权限", title)

        # Cross-chat confirmation fails
        _, body_cross, _ = lc.execute_confirmed_proposal(
            pid,
            actor_open_id="ou_owner",
            chat_id="oc_other",
            confirm=True,
            policy=self.policy,
            registry=self.registry,
        )
        self.assertIn("不属于当前会话", body_cross)

        # Chat admin confirms -> executes run_agent once
        with mock.patch.object(lc, "run_agent", return_value="已删除页面") as mock_run:
            title, body, _ = lc.execute_confirmed_proposal(
                pid,
                actor_open_id="ou_admin1",
                chat_id="oc_1",
                confirm=True,
                policy=self.policy,
                registry=self.registry,
            )
            self.assertIn("已确认执行", title)
            self.assertEqual(body, "已删除页面")
            mock_run.assert_called_once()

        # Re-confirming same proposal is rejected
        _, body_dup, _ = lc.execute_confirmed_proposal(
            pid,
            actor_open_id="ou_admin1",
            chat_id="oc_1",
            confirm=True,
            policy=self.policy,
            registry=self.registry,
        )
        self.assertIn("已处理", body_dup)

    def test_tombstone_and_reactivate(self) -> None:
        self.store.ensure_chat("oc_t", "ou_owner")
        self.store.add_chat_admins("oc_t", ["ou_admin1"], "ou_owner")
        self.store.tombstone_chat("oc_t", "feishu_code:230002")

        self.assertTrue(self.store.is_chat_tombstoned("oc_t"))
        self.assertIsNone(self.store.get_chat_config("oc_t"))
        self.assertEqual(self.store.chat_admins("oc_t"), [])

        # Even owner cannot run normal agents until /config init reactivates
        ok, msg = self.policy.can_use_agent(
            sender_open_id="ou_owner",
            chat_id="oc_t",
            chat_type="group",
            agent_id="general",
            agent_access="member",
        )
        self.assertFalse(ok)
        self.assertIn("/config init", msg)

        # Owner reactivates via /config init
        res = lc.handle_management_command(
            "/config init",
            sender_open_id="ou_owner",
            chat_id="oc_t",
            chat_type="group",
            policy=self.policy,
            registry=self.registry,
        )
        self.assertEqual(res[2], "blue")
        self.assertFalse(self.store.is_chat_tombstoned("oc_t"))
        self.assertIsNotNone(self.store.get_chat_config("oc_t"))

    def test_confirmation_card_uses_card_2_0_column_set_and_behaviors(self) -> None:
        proposal = self.store.create_confirmation(
            chat_id="oc_1",
            message_id="om_1",
            sender_open_id="ou_owner",
            agent_id="docs",
            prompt="覆盖旧文档",
            reason="覆盖",
            ttl_seconds=300,
        )
        card = lc.build_confirmation_card(proposal)
        self.assertEqual(card["schema"], "2.0")
        elements = card["body"]["elements"]
        tags = [el["tag"] for el in elements]
        self.assertNotIn("action", tags)
        self.assertIn("column_set", tags)
        col_set = next(el for el in elements if el["tag"] == "column_set")
        buttons = [col["elements"][0] for col in col_set["columns"]]
        self.assertEqual(len(buttons), 2)
        for btn, expected_action in zip(buttons, ("wb_confirm", "wb_cancel")):
            self.assertEqual(btn["tag"], "button")
            self.assertNotIn("value", btn)
            self.assertEqual(
                btn["behaviors"],
                [
                    {
                        "type": "callback",
                        "value": {
                            "action": expected_action,
                            "proposal_id": proposal["proposal_id"],
                        },
                    }
                ],
            )

    def test_check_api_response_surfaces_feishu_error_body_on_http_400(self) -> None:
        fake_resp = mock.Mock()
        fake_resp.ok = False
        fake_resp.status_code = 400
        fake_resp.reason = "Bad Request"
        fake_resp.text = '{"code":200621,"msg":"unknown tag: action"}'
        fake_resp.json.return_value = {"code": 200621, "msg": "unknown tag: action"}
        with self.assertRaises(RuntimeError) as ctx:
            lc._check_api_response(fake_resp, "发送 interactive 回复")
        self.assertIn("HTTP 400", str(ctx.exception))
        self.assertIn("200621", str(ctx.exception))
        self.assertIn("unknown tag: action", str(ctx.exception))

    def test_fast_event_dispatcher_routes_message_and_card_without_full_sdk(self) -> None:
        received_messages: list = []
        received_cards: list = []

        def fake_on_msg(data) -> None:
            received_messages.append(data)

        def fake_on_card(data):
            received_cards.append(data)
            from lark_oapi.event.callback.model.p2_card_action_trigger import (
                P2CardActionTriggerResponse,
            )

            return P2CardActionTriggerResponse(
                {"toast": {"type": "success", "content": "ok"}}
            )

        client = lc.build_lightweight_ws_client(
            "cli_test",
            "secret_test",
            on_message_fn=fake_on_msg,
            on_card_action_fn=fake_on_card,
        )
        handler = client._event_handler

        msg_payload = (
            '{"schema":"2.0","header":{"event_id":"ev_1","event_type":"im.message.receive_v1"},'
            '"event":{"sender":{"sender_type":"user","sender_id":{"open_id":"ou_1"}},'
            '"message":{"message_id":"om_1","chat_id":"oc_1","chat_type":"p2p",'
            '"message_type":"text","content":"{\\"text\\":\\"hi\\"}"}}}'
        ).encode("utf-8")
        self.assertIsNone(handler.do_without_validation(msg_payload))
        self.assertEqual(len(received_messages), 1)
        self.assertEqual(received_messages[0].event.message.message_id, "om_1")
        self.assertEqual(received_messages[0].event.sender.sender_id.open_id, "ou_1")

        card_payload = (
            '{"schema":"2.0","header":{"event_id":"ev_2","event_type":"card.action.trigger"},'
            '"event":{"operator":{"open_id":"ou_owner"},'
            '"context":{"open_chat_id":"oc_1","open_message_id":"om_1"},'
            '"action":{"tag":"button","value":{"action":"wb_confirm","proposal_id":"0123456789abcdef"}}}}'
        ).encode("utf-8")
        resp = handler.do_without_validation(card_payload)
        self.assertIsNotNone(resp)
        self.assertEqual(len(received_cards), 1)
        self.assertEqual(
            received_cards[0].event.action.value["action"], "wb_confirm"
        )

        # Read receipts and unregistered events should return None without raising
        noop_payload = (
            '{"schema":"2.0","header":{"event_id":"ev_3","event_type":"im.message.message_read_v1"},"event":{}}'
        ).encode("utf-8")
        self.assertIsNone(handler.do_without_validation(noop_payload))
        unknown_payload = (
            '{"schema":"2.0","header":{"event_id":"ev_4","event_type":"unknown.custom.v1"},"event":{}}'
        ).encode("utf-8")
        self.assertIsNone(handler.do_without_validation(unknown_payload))

    def test_sync_local_venv_creates_and_reuses_stamped_cache(self) -> None:
        from tools import sync_local_venv

        fake_shared = Path(self._tmp.name) / "shared_venv"
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        src_site = fake_shared / "lib" / py_ver / "site-packages"
        (src_site / "dummy_pkg").mkdir(parents=True)
        (src_site / "dummy_pkg" / "__init__.py").write_text("VAL = 42\n", encoding="utf-8")
        (src_site / "lark_oapi" / "core").mkdir(parents=True)
        (src_site / "lark_oapi" / "core" / "__init__.py").write_text("", encoding="utf-8")
        (src_site / "lark_oapi" / "api" / "corehr").mkdir(parents=True)
        (src_site / "lark_oapi" / "api" / "corehr" / "huge.py").write_text("X=1\n", encoding="utf-8")
        (src_site / "lark_oapi" / "api" / "im" / "v1" / "model").mkdir(parents=True)
        (src_site / "lark_oapi" / "api" / "im" / "v1" / "model" / "p2_im_message_receive_v1.py").write_text(
            "OK = True\n", encoding="utf-8"
        )
        req = Path(self._tmp.name) / "requirements.txt"
        req.write_text("lark-oapi==1.4.0\n", encoding="utf-8")

        target = Path(self._tmp.name) / "local_venv"
        py_bin = sync_local_venv.ensure_local_venv(
            shared_venv=fake_shared, target_venv=target, req_file=req
        )
        self.assertTrue(py_bin.is_file())
        dst_site = target / "lib" / py_ver / "site-packages"
        self.assertTrue((dst_site / "dummy_pkg" / "__init__.py").is_file())
        self.assertFalse((dst_site / "lark_oapi" / "api" / "corehr").exists())
        self.assertTrue(
            (dst_site / "lark_oapi" / "api" / "im" / "v1" / "model" / "p2_im_message_receive_v1.py").is_file()
        )
        # Warm call returns same path immediately
        self.assertEqual(
            sync_local_venv.ensure_local_venv(
                shared_venv=fake_shared, target_venv=target, req_file=req
            ),
            py_bin,
        )


if __name__ == "__main__":
    unittest.main()
