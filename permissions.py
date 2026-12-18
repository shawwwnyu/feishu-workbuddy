"""Scenario B RBAC, per-chat isolation, and confirmation persistence for WorkBuddy."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent

VALID_ACCESS_LEVELS = ("member", "admin", "owner")
_ROLE_RANK = {"none": 0, "member": 1, "admin": 2, "owner": 3}

UNAVAILABLE_CHAT_ERROR_CODES = {230002, 232009}

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS chat_configs (
    chat_id TEXT PRIMARY KEY,
    enabled_agents_json TEXT NOT NULL DEFAULT '["general","docs"]',
    wiki_root_token TEXT NOT NULL DEFAULT '',
    wiki_space_id TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_admins (
    chat_id TEXT NOT NULL REFERENCES chat_configs(chat_id) ON DELETE CASCADE,
    open_id TEXT NOT NULL,
    added_by TEXT NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, open_id)
);

CREATE TABLE IF NOT EXISTS chat_tombstones (
    chat_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    detected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_confirmations (
    proposal_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    sender_open_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    resolved_by TEXT NOT NULL DEFAULT '',
    resolved_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_pending_confirmations_chat
    ON pending_confirmations(chat_id, status);

CREATE TABLE IF NOT EXISTS message_receipts (
    message_id TEXT PRIMARY KEY,
    event_id TEXT UNIQUE,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS receipt_state ON message_receipts(state);
CREATE TABLE IF NOT EXISTS bot_tasks (
    message_id TEXT PRIMARY KEY REFERENCES message_receipts(message_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL UNIQUE,
    chat_id TEXT NOT NULL, sender TEXT NOT NULL,
    payload TEXT, agent TEXT NOT NULL DEFAULT '', progress TEXT NOT NULL DEFAULT '',
    result TEXT, result_at TEXT, feedback TEXT, stop INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS task_owner ON bot_tasks(chat_id,sender);
CREATE INDEX IF NOT EXISTS task_result_age ON bot_tasks(result_at) WHERE result IS NOT NULL;
CREATE TABLE IF NOT EXISTS attachment_sessions (
    chat_id TEXT, sender TEXT, PRIMARY KEY(chat_id,sender)
);
CREATE TABLE IF NOT EXISTS confirmation_runs (
    proposal_id TEXT PRIMARY KEY REFERENCES pending_confirmations(proposal_id) ON DELETE CASCADE,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS cluster_subscriptions (
    task_type TEXT, name TEXT, chat_id TEXT, quota_group TEXT,
    started INTEGER, submitted_at REAL, timeout_seconds REAL,
    PRIMARY KEY(task_type, name, chat_id)
);
"""


def _csv_env(*names: str) -> tuple[str, ...]:
    items: list[str] = []
    for name in names:
        raw = os.environ.get(name, "")
        for part in raw.replace("，", ",").split(","):
            val = part.strip()
            if val and val not in items:
                items.append(val)
    return tuple(items)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


@dataclass(frozen=True)
class PermissionConfig:
    owner_open_ids: tuple[str, ...]
    allowed_chat_ids: tuple[str, ...]
    allow_p2p_general: bool
    db_path: Path
    confirmation_ttl_seconds: int
    default_chat_agents: tuple[str, ...]


def load_permission_config() -> PermissionConfig:
    default_agents = _csv_env("WORKBUDDY_DEFAULT_CHAT_AGENTS") or ("general", "docs", "cluster", "sandbox")
    return PermissionConfig(
        owner_open_ids=_csv_env("FEISHU_OWNER_OPEN_IDS", "FEISHU_ADMIN_OPEN_IDS"),
        allowed_chat_ids=_csv_env("FEISHU_ALLOWED_CHAT_IDS"),
        allow_p2p_general=os.environ.get("FEISHU_ALLOW_P2P_GENERAL", "false").lower()
        in ("1", "true", "yes"),
        db_path=Path(
            os.environ.get("WORKBUDDY_DB", str(BASE_DIR / "data" / "workbuddy.db"))
        ).expanduser(),
        confirmation_ttl_seconds=max(
            30, int(os.environ.get("WORKBUDDY_CONFIRM_TTL_SECONDS", "300"))
        ),
        default_chat_agents=default_agents,
    )


_SQLITE_LOCKS_GUARD = threading.Lock()
_SQLITE_PATH_LOCKS: dict[str, threading.RLock] = {}


def get_sqlite_lock(db_path: str | Path) -> threading.RLock:
    """Return a single process-wide RLock shared by all stores opening the same SQLite file."""
    key = str(Path(db_path).expanduser().resolve())
    with _SQLITE_LOCKS_GUARD:
        lock = _SQLITE_PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SQLITE_PATH_LOCKS[key] = lock
        return lock


class PermissionStore:
    """SQLite-backed store for per-chat configs, admins, tombstones, and confirmations."""

    def __init__(self, db_path: str | Path, *, lock: threading.RLock | None = None) -> None:
        self.db_path = Path(db_path)
        self._lock = lock if lock is not None else get_sqlite_lock(self.db_path)
        self._nolock = False

    def _open_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self._nolock:
            uri = f"file:{urllib.parse.quote(str(self.db_path.resolve()), safe='/')}?nolock=1"
            conn = sqlite3.connect(uri, uri=True, timeout=15)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._open_connection()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init(self) -> None:
        with self._lock:
            try:
                with self.connect() as db:
                    db.executescript(SCHEMA)
            except sqlite3.OperationalError:
                # Shared/network filesystems may not support POSIX fcntl locks;
                # fall back to nolock URI guarded by self._lock (standard DELETE journal).
                self._nolock = True
                with self.connect() as db:
                    db.executescript(SCHEMA)

    @staticmethod
    def _row_to_chat_config(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        try:
            agents = json.loads(row["enabled_agents_json"])
            if not isinstance(agents, list):
                agents = ["general", "docs"]
        except (TypeError, json.JSONDecodeError):
            agents = ["general", "docs"]
        return {
            "chat_id": str(row["chat_id"]),
            "enabled_agents": [str(a) for a in agents],
            "wiki_root_token": str(row["wiki_root_token"] or ""),
            "wiki_space_id": str(row["wiki_space_id"] or ""),
            "created_by": str(row["created_by"]),
            "created_at": str(row["created_at"]),
            "updated_by": str(row["updated_by"]),
            "updated_at": str(row["updated_at"]),
        }

    def is_chat_tombstoned(self, chat_id: str) -> bool:
        if not chat_id:
            return False
        with self.connect() as db:
            row = db.execute(
                "SELECT 1 FROM chat_tombstones WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            return row is not None

    def tombstone_chat(self, chat_id: str, reason: str) -> None:
        if not chat_id:
            return
        now = _now_iso()
        with self.connect() as db:
            db.execute("DELETE FROM chat_configs WHERE chat_id = ?", (chat_id,))
            db.execute(
                """UPDATE pending_confirmations
                   SET status = 'expired', resolved_by = 'system:tombstone', resolved_at = ?
                   WHERE chat_id = ? AND status = 'pending'""",
                (now, chat_id),
            )
            db.execute(
                """INSERT INTO chat_tombstones(chat_id, reason, detected_at)
                   VALUES(?, ?, ?)
                   ON CONFLICT(chat_id) DO UPDATE SET reason = excluded.reason, detected_at = excluded.detected_at""",
                (chat_id, reason, now),
            )

    def reactivate_chat(
        self,
        chat_id: str,
        actor: str,
        *,
        enabled_agents: tuple[str, ...] = ("general", "docs"),
    ) -> dict[str, Any]:
        with self.connect() as db:
            db.execute("DELETE FROM chat_tombstones WHERE chat_id = ?", (chat_id,))
        return self.ensure_chat(chat_id, actor, enabled_agents=enabled_agents)

    def get_chat_config(self, chat_id: str) -> dict[str, Any] | None:
        if not chat_id:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM chat_configs WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            return self._row_to_chat_config(row)

    def ensure_chat(
        self,
        chat_id: str,
        actor: str,
        *,
        enabled_agents: tuple[str, ...] = ("general", "docs"),
    ) -> dict[str, Any]:
        now = _now_iso()
        agents_json = json.dumps(list(enabled_agents), ensure_ascii=False)
        with self.connect() as db:
            db.execute(
                """INSERT OR IGNORE INTO chat_configs(
                       chat_id, enabled_agents_json, wiki_root_token, wiki_space_id,
                       created_by, created_at, updated_by, updated_at
                   ) VALUES(?, ?, '', '', ?, ?, ?, ?)""",
                (chat_id, agents_json, actor, now, actor, now),
            )
            row = db.execute(
                "SELECT * FROM chat_configs WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            result = self._row_to_chat_config(row)
            assert result is not None
            return result

    def set_chat_agents(
        self, chat_id: str, agents: list[str], actor: str
    ) -> dict[str, Any]:
        now = _now_iso()
        unique_agents: list[str] = []
        for agent_id in agents:
            cleaned = agent_id.strip().lower()
            if cleaned and cleaned not in unique_agents:
                unique_agents.append(cleaned)
        with self.connect() as db:
            db.execute(
                """UPDATE chat_configs
                   SET enabled_agents_json = ?, updated_by = ?, updated_at = ?
                   WHERE chat_id = ?""",
                (json.dumps(unique_agents, ensure_ascii=False), actor, now, chat_id),
            )
            row = db.execute(
                "SELECT * FROM chat_configs WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            result = self._row_to_chat_config(row)
            assert result is not None
            return result

    def set_chat_wiki(
        self,
        chat_id: str,
        wiki_root_token: str,
        actor: str,
        *,
        wiki_space_id: str = "",
    ) -> dict[str, Any]:
        now = _now_iso()
        with self.connect() as db:
            db.execute(
                """UPDATE chat_configs
                   SET wiki_root_token = ?, wiki_space_id = ?, updated_by = ?, updated_at = ?
                   WHERE chat_id = ?""",
                (wiki_root_token.strip(), wiki_space_id.strip(), actor, now, chat_id),
            )
            row = db.execute(
                "SELECT * FROM chat_configs WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            result = self._row_to_chat_config(row)
            assert result is not None
            return result

    def is_chat_admin(self, chat_id: str, open_id: str) -> bool:
        if not chat_id or not open_id:
            return False
        with self.connect() as db:
            row = db.execute(
                "SELECT 1 FROM chat_admins WHERE chat_id = ? AND open_id = ?",
                (chat_id, open_id),
            ).fetchone()
            return row is not None

    def chat_admins(self, chat_id: str) -> list[str]:
        if not chat_id:
            return []
        with self.connect() as db:
            rows = db.execute(
                "SELECT open_id FROM chat_admins WHERE chat_id = ? ORDER BY open_id",
                (chat_id,),
            ).fetchall()
            return [str(r["open_id"]) for r in rows]

    def add_chat_admins(self, chat_id: str, open_ids: list[str], actor: str) -> int:
        if not chat_id or not open_ids:
            return 0
        now = _now_iso()
        with self.connect() as db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO chat_admins(chat_id, open_id, added_by, added_at) VALUES(?, ?, ?, ?)",
                [(chat_id, oid, actor, now) for oid in open_ids if oid],
            )
            return db.total_changes - before

    def delete_chat_admins(self, chat_id: str, open_ids: list[str]) -> int:
        if not chat_id or not open_ids:
            return 0
        placeholders = ",".join("?" for _ in open_ids)
        with self.connect() as db:
            cur = db.execute(
                f"DELETE FROM chat_admins WHERE chat_id = ? AND open_id IN ({placeholders})",
                (chat_id, *open_ids),
            )
            return int(cur.rowcount)

    def create_confirmation(
        self,
        *,
        chat_id: str,
        message_id: str,
        sender_open_id: str,
        agent_id: str,
        prompt: str,
        reason: str,
        ttl_seconds: int = 300,
    ) -> dict[str, Any]:
        proposal_id = secrets.token_hex(8)
        now = _now_utc()
        expires = now + timedelta(seconds=ttl_seconds)
        with self.connect() as db:
            db.execute(
                """INSERT INTO pending_confirmations(
                       proposal_id, chat_id, message_id, sender_open_id,
                       agent_id, prompt, reason, status, created_at, expires_at
                   ) VALUES(?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)""",
                (
                    proposal_id,
                    chat_id,
                    message_id,
                    sender_open_id,
                    agent_id,
                    prompt,
                    reason,
                    now.isoformat(),
                    expires.isoformat(),
                ),
            )
            row = db.execute(
                "SELECT * FROM pending_confirmations WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            assert row is not None
            return dict(row)

    def claim_message(self, message_id: str, event_id: str | None, *,
                      owner: tuple[str, str] | None = None, payload: str | None = None,
                      capacity: int = 0) -> bool:
        with self.connect() as db:
            accepted = db.execute(
                "INSERT INTO message_receipts(message_id,event_id,state) VALUES(?,?,'queued') "
                "ON CONFLICT DO NOTHING", (message_id, event_id or None)
            ).rowcount == 1
            if accepted and owner:
                if capacity and db.execute(
                    "SELECT count(*) FROM message_receipts JOIN bot_tasks USING(message_id) "
                    "WHERE state IN ('queued','running')"
                ).fetchone()[0] >= capacity:
                    raise QueueFull
                db.execute("INSERT INTO bot_tasks(message_id,task_id,chat_id,sender,payload) VALUES(?,?,?,?,?)",
                           (message_id, "WB-" + secrets.token_hex(6), *owner, payload))
            return accepted

    def start_message(self, message_id: str) -> bool:
        with self.connect() as db:
            changed = db.execute("UPDATE message_receipts SET state='running',updated_at=CURRENT_TIMESTAMP "
                                 "WHERE message_id=? AND state='queued'", (message_id,)).rowcount
            if changed:
                db.execute("UPDATE bot_tasks SET payload=NULL WHERE message_id=?", (message_id,))
            return bool(changed)

    def task(self, message_id: str) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT task_id,stop FROM bot_tasks WHERE message_id=?", (message_id,)).fetchone()

    def task_progress(self, message_id: str, agent: str, progress: str, result: str | None = None) -> None:
        with self.connect() as db:
            db.execute("UPDATE bot_tasks SET agent=?,progress=?,result=?,result_at=CURRENT_TIMESTAMP WHERE message_id=?",
                       (agent, progress, result, message_id))

    def expire_results(self) -> None:
        with self.connect() as db:
            db.execute("UPDATE bot_tasks SET result=NULL WHERE result IS NOT NULL "
                       "AND result_at<=datetime('now','-24 hours')")

    def stop_task(self, task_id: str, chat: str, sender: str) -> str:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT message_id,state,agent FROM bot_tasks JOIN message_receipts USING(message_id) "
                             "WHERE task_id=? AND chat_id=? AND sender=?", (task_id, chat, sender)).fetchone()
            if not row:
                return "未找到当前会话中属于你的任务。"
            if row["state"] == "queued":
                db.execute("UPDATE message_receipts SET state='cancelled',updated_at=CURRENT_TIMESTAMP "
                           "WHERE message_id=?", (row["message_id"],))
                db.execute("UPDATE bot_tasks SET payload=NULL WHERE message_id=?", (row["message_id"],))
                return "已取消排队，不会执行。"
            if row["state"] == "running" and row["agent"]:
                db.execute("UPDATE bot_tasks SET stop=1 WHERE message_id=?", (row["message_id"],))
                return "已请求停止后续步骤。正在执行的调用可能完成，不会撤销已发生的操作。"
            return "任务已结束或当前阶段无法停止。"

    def set_attachment_session(self, chat: str, sender: str, pending: bool) -> None:
        with self.connect() as db:
            if pending:
                db.execute("INSERT OR IGNORE INTO attachment_sessions VALUES(?,?)", (chat, sender))
            else:
                db.execute("DELETE FROM attachment_sessions WHERE chat_id=? AND sender=?", (chat, sender))

    def recover_queue(self) -> list[sqlite3.Row]:
        """Keep the original receipt while restoring only intact, not-yet-started work."""
        ready = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            blocked = {tuple(row) for row in db.execute("SELECT chat_id,sender FROM attachment_sessions")}
            rows = db.execute(
                "SELECT t.message_id,chat_id,sender,payload,state FROM bot_tasks t "
                "JOIN message_receipts USING(message_id) WHERE state IN ('queued','running') ORDER BY t.rowid"
            ).fetchall()
            for row in rows:
                key = (row["chat_id"], row["sender"])
                if row["state"] == "running" or not row["payload"]:
                    blocked.add(key)
                if row["state"] == "queued":
                    if key in blocked:
                        db.execute("UPDATE message_receipts SET state='paused' WHERE message_id=?", (row["message_id"],))
                        db.execute("UPDATE bot_tasks SET payload=NULL WHERE message_id=?", (row["message_id"],))
                    else:
                        ready.append(row)
            db.execute("DELETE FROM attachment_sessions")
        return ready

    def release_message(self, message_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM message_receipts WHERE message_id=? AND state='queued'", (message_id,))

    def message_state(self, message_id: str, state: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE message_receipts SET state=?,updated_at=CURRENT_TIMESTAMP WHERE message_id=?",
                       (state, message_id))

    def complete_message(self, message_id: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE message_receipts SET state='completed',updated_at=CURRENT_TIMESTAMP "
                       "WHERE message_id=? AND state='running'", (message_id,))

    def recover_interrupted(self) -> tuple[int, int]:
        """Single bridge startup only. Never repeat an uncertain external mutation."""
        with self.connect() as db:
            queued = db.execute("UPDATE message_receipts SET state='interrupted' WHERE state='queued' "
                                "AND message_id NOT IN (SELECT message_id FROM bot_tasks WHERE payload IS NOT NULL)").rowcount
            running = db.execute("UPDATE message_receipts SET state='unknown' WHERE state='running'").rowcount
            running += db.execute("UPDATE confirmation_runs SET state='unknown' WHERE state='running'").rowcount
            return queued, running

    def finish_confirmation(self, proposal_id: str, state: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE confirmation_runs SET state=?,updated_at=CURRENT_TIMESTAMP "
                       "WHERE proposal_id=? AND state='running'", (state, proposal_id))

    def execution_state(self, proposal_id: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT state FROM confirmation_runs WHERE proposal_id=?", (proposal_id,)).fetchone()
            return row["state"] if row else None

    def get_confirmation(self, proposal_id: str) -> dict[str, Any] | None:
        if not proposal_id:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM pending_confirmations WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def resolve_confirmation(
        self,
        proposal_id: str,
        *,
        chat_id: str,
        actor: str,
        confirm: bool,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically validate and transition a pending confirmation."""
        now = _now_utc()
        now_iso = now.isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM pending_confirmations WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if row is None or str(row["chat_id"]) != chat_id:
                return None, "该确认请求不存在或不属于当前会话。"
            status = str(row["status"])
            if status != "pending":
                run = db.execute("SELECT state FROM confirmation_runs WHERE proposal_id=?", (proposal_id,)).fetchone()
                label = {"running": "执行中", "succeeded": "执行成功", "failed": "执行失败",
                         "unknown": "结果待核对", "returned": "助手已返回，请核对实际结果"}
                detail = f"，执行状态：{label[run['state']]}" if run else ""
                return dict(row), f"该操作已处理（当前状态：{status}{detail}），不会重复执行。"
            expires_at = datetime.fromisoformat(str(row["expires_at"]))
            if now > expires_at:
                db.execute(
                    """UPDATE pending_confirmations
                       SET status = 'expired', resolved_by = ?, resolved_at = ?
                       WHERE proposal_id = ?""",
                    (actor, now_iso, proposal_id),
                )
                return dict(row), "该确认请求已过期，请重新发起。"
            new_status = "confirmed" if confirm else "cancelled"
            db.execute(
                """UPDATE pending_confirmations
                   SET status = ?, resolved_by = ?, resolved_at = ?
                   WHERE proposal_id = ?""",
                (new_status, actor, now_iso, proposal_id),
            )
            if confirm:
                db.execute("INSERT INTO confirmation_runs(proposal_id,state) VALUES(?,'running')", (proposal_id,))
            updated = db.execute(
                "SELECT * FROM pending_confirmations WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            assert updated is not None
            return dict(updated), None


class QueueFull(Exception):
    """The ordinary work queue reached its admission limit."""


class AccessPolicy:
    """Evaluates RBAC roles and per-chat scope rules."""

    def __init__(self, config: PermissionConfig, store: PermissionStore) -> None:
        self.config = config
        self.store = store

    def has_configured_owners(self) -> bool:
        return bool(self.config.owner_open_ids)

    def is_owner(self, open_id: str) -> bool:
        return bool(open_id and open_id in set(self.config.owner_open_ids))

    def is_chat_admin(self, chat_id: str, open_id: str) -> bool:
        if self.is_owner(open_id):
            return True
        if not chat_id or not open_id or self.store.is_chat_tombstoned(chat_id):
            return False
        return self.store.is_chat_admin(chat_id, open_id)

    def role_for(self, sender_open_id: str, chat_id: str, chat_type: str = "group") -> str:
        if self.is_owner(sender_open_id):
            return "owner"
        if chat_type == "p2p":
            return "member" if self.config.allow_p2p_general else "none"
        if not chat_id or self.store.is_chat_tombstoned(chat_id):
            return "none"
        if self.store.is_chat_admin(chat_id, sender_open_id):
            return "admin"
        if (
            self.store.get_chat_config(chat_id) is not None
            or chat_id in set(self.config.allowed_chat_ids)
        ):
            return "member"
        return "none"

    def can_use_agent(
        self,
        *,
        sender_open_id: str,
        chat_id: str,
        chat_type: str,
        agent_id: str,
        agent_access: str,
    ) -> tuple[bool, str | None]:
        if not self.has_configured_owners():
            return (
                False,
                "服务尚未配置超级管理员（`FEISHU_OWNER_OPEN_IDS`）。"
                "请先发送 `/whoami` 获取你的 `open_id`，写入 `.env` 后重启服务。",
            )

        if chat_type != "p2p" and chat_id and self.store.is_chat_tombstoned(chat_id):
            return (
                False,
                "当前群聊已停用（机器人曾离群或群已解散），需超级管理员执行 `/config init` 重新启用。",
            )

        role = self.role_for(sender_open_id, chat_id, chat_type)
        if role == "none":
            if chat_type == "p2p":
                return (
                    False,
                    "当前私聊未授权。仅超级管理员可在私聊中使用完整助手功能；"
                    "可发送 `/whoami` 查看你的 `open_id`。",
                )
            return (
                False,
                "当前群聊尚未初始化。请由超级管理员在群内执行 `/config init` 后使用。",
            )

        required_access = agent_access if agent_access in _ROLE_RANK else "member"
        if _ROLE_RANK[role] < _ROLE_RANK[required_access]:
            if required_access == "owner":
                return (
                    False,
                    f"助手 `{agent_id}` 涉及个人私有凭证，仅限超级管理员本人使用。",
                )
            return (
                False,
                f"助手 `{agent_id}` 仅限当前群管理员或超级管理员使用（你当前角色：`{role}`）。",
            )

        if chat_type != "p2p" and chat_id:
            cfg = self.store.get_chat_config(chat_id)
            if cfg is not None and agent_id not in cfg["enabled_agents"]:
                if not self.is_owner(sender_open_id):
                    enabled_text = ", ".join(cfg["enabled_agents"]) or "（无）"
                    return (
                        False,
                        f"当前群未启用助手 `{agent_id}`（已启用：{enabled_text}）。"
                        "请联系群管理员通过 `/config agents` 调整。",
                    )

        return True, None

    def effective_wiki_scope(
        self, chat_id: str, chat_type: str
    ) -> tuple[str | None, str | None]:
        if chat_type == "p2p" or not chat_id:
            return None, None
        cfg = self.store.get_chat_config(chat_id)
        if not cfg:
            return None, None
        root_token = cfg.get("wiki_root_token") or None
        space_id = cfg.get("wiki_space_id") or None
        return root_token, space_id
