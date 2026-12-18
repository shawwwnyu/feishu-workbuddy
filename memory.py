"""Short-term conversation history and long-term user/chat memory storage."""

from __future__ import annotations

import os
import sqlite3
import threading
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent

VALID_SCOPES = ("user", "chat")
VALID_CATEGORIES = ("preference", "inbox_filter", "docs_rule", "profile", "general")

MEMORY_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    sender_open_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    user_message TEXT NOT NULL,
    assistant_reply TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conv_turns_lookup
    ON conversation_turns(chat_id, sender_open_id, id DESC);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'preference',
    content TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_scope
    ON memories(scope, scope_id, id DESC);
"""


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


def default_history_turns() -> int:
    return max(0, min(20, int(os.environ.get("MEMORY_HISTORY_TURNS", "6"))))


def default_history_ttl_seconds() -> int:
    return max(60, int(os.environ.get("MEMORY_HISTORY_TTL_SECONDS", "7200")))


class MemoryStore:
    """SQLite-backed short-term conversation context and long-term memory store."""

    def __init__(self, db_path: str | Path, *, lock: threading.RLock | None = None) -> None:
        from permissions import get_sqlite_lock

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
                    db.executescript(MEMORY_SCHEMA)
            except sqlite3.OperationalError:
                self._nolock = True
                with self.connect() as db:
                    db.executescript(MEMORY_SCHEMA)

    # ---- Short-term conversation history ----

    def record_turn(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        agent_id: str,
        user_message: str,
        assistant_reply: str,
        max_keep: int = 30,
        created_at: str | None = None,
    ) -> None:
        if not chat_id or not sender_open_id:
            return
        user_text = (user_message or "").strip()[:3000]
        reply_text = (assistant_reply or "").strip()[:4000]
        if not user_text or not reply_text:
            return
        now = (created_at or "").strip() or _now_iso()
        with self.connect() as db:
            db.execute(
                """INSERT INTO conversation_turns(
                       chat_id, sender_open_id, agent_id, user_message, assistant_reply, created_at
                   ) VALUES(?, ?, ?, ?, ?, ?)""",
                (chat_id, sender_open_id, agent_id, user_text, reply_text, now),
            )
            if max_keep > 0:
                db.execute(
                    """DELETE FROM conversation_turns
                       WHERE chat_id = ? AND sender_open_id = ?
                         AND id NOT IN (
                             SELECT id FROM conversation_turns
                             WHERE chat_id = ? AND sender_open_id = ?
                             ORDER BY created_at DESC, id DESC LIMIT ?
                         )""",
                    (chat_id, sender_open_id, chat_id, sender_open_id, max_keep),
                )

    def recent_turns(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        limit: int | None = None,
        ttl_seconds: int | None = None,
    ) -> list[dict[str, Any]]:
        if not chat_id or not sender_open_id:
            return []
        max_turns = default_history_turns() if limit is None else max(0, int(limit))
        if max_turns == 0:
            return []
        ttl = (
            default_history_ttl_seconds()
            if ttl_seconds is None
            else max(0, int(ttl_seconds))
        )
        cutoff = (_now_utc() - timedelta(seconds=ttl)).isoformat() if ttl > 0 else ""
        with self.connect() as db:
            if cutoff:
                rows = db.execute(
                    """SELECT id, agent_id, user_message, assistant_reply, created_at
                       FROM conversation_turns
                       WHERE chat_id = ? AND sender_open_id = ? AND created_at >= ?
                       ORDER BY created_at DESC, id DESC LIMIT ?""",
                    (chat_id, sender_open_id, cutoff, max_turns),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT id, agent_id, user_message, assistant_reply, created_at
                       FROM conversation_turns
                       WHERE chat_id = ? AND sender_open_id = ?
                       ORDER BY created_at DESC, id DESC LIMIT ?""",
                    (chat_id, sender_open_id, max_turns),
                ).fetchall()
        # Return in chronological order (oldest -> newest)
        return [dict(r) for r in reversed(rows)]

    def clear_turns(self, *, chat_id: str, sender_open_id: str) -> int:
        if not chat_id or not sender_open_id:
            return 0
        with self.connect() as db:
            cur = db.execute(
                "DELETE FROM conversation_turns WHERE chat_id = ? AND sender_open_id = ?",
                (chat_id, sender_open_id),
            )
            return int(cur.rowcount)

    # ---- Long-term memories ----

    def save_memory(
        self,
        *,
        scope: str,
        scope_id: str,
        content: str,
        created_by: str,
        category: str = "preference",
    ) -> dict[str, Any]:
        normalized_scope = scope.strip().lower()
        if normalized_scope not in VALID_SCOPES:
            raise ValueError(f"无效 scope: {scope}（仅支持 user / chat）")
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("记忆内容不能为空。")
        if len(cleaned_content) > 500:
            cleaned_content = cleaned_content[:500]
        normalized_cat = category.strip().lower()
        if normalized_cat not in VALID_CATEGORIES:
            normalized_cat = "preference"
        now = _now_iso()
        with self.connect() as db:
            existing = db.execute(
                """SELECT * FROM memories
                   WHERE scope = ? AND scope_id = ? AND lower(content) = lower(?)
                   LIMIT 1""",
                (normalized_scope, scope_id, cleaned_content),
            ).fetchone()
            if existing is not None:
                db.execute(
                    """UPDATE memories SET category = ?, updated_at = ?
                       WHERE id = ?""",
                    (normalized_cat, now, int(existing["id"])),
                )
                row = db.execute(
                    "SELECT * FROM memories WHERE id = ?", (int(existing["id"]),)
                ).fetchone()
                assert row is not None
                result = dict(row)
                result["deduplicated"] = True
                return result

            cur = db.execute(
                """INSERT INTO memories(
                       scope, scope_id, category, content, created_by, created_at, updated_at
                   ) VALUES(?, ?, ?, ?, ?, ?, ?)""",
                (
                    normalized_scope,
                    scope_id,
                    normalized_cat,
                    cleaned_content,
                    created_by,
                    now,
                    now,
                ),
            )
            row = db.execute(
                "SELECT * FROM memories WHERE id = ?", (int(cur.lastrowid),)
            ).fetchone()
            assert row is not None
            result = dict(row)
            result["deduplicated"] = False
            return result

    def list_memories(
        self,
        *,
        sender_open_id: str = "",
        chat_id: str = "",
        chat_type: str = "group",
        scope: str = "all",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        wanted = scope.strip().lower()
        with self.connect() as db:
            if wanted in ("all", "user") and sender_open_id:
                rows = db.execute(
                    """SELECT * FROM memories
                       WHERE scope = 'user' AND scope_id = ?
                       ORDER BY id DESC LIMIT ?""",
                    (sender_open_id, limit),
                ).fetchall()
                results.extend(dict(r) for r in rows)
            if wanted in ("all", "chat") and chat_type != "p2p" and chat_id:
                rows = db.execute(
                    """SELECT * FROM memories
                       WHERE scope = 'chat' AND scope_id = ?
                       ORDER BY id DESC LIMIT ?""",
                    (chat_id, limit),
                ).fetchall()
                results.extend(dict(r) for r in rows)
        return results

    def get_memory(self, memory_id: int) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM memories WHERE id = ?", (int(memory_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def delete_memory(
        self,
        memory_id: int,
        *,
        sender_open_id: str,
        chat_id: str,
        is_chat_admin: bool,
    ) -> tuple[bool, str]:
        row = self.get_memory(memory_id)
        if row is None:
            return False, f"未找到编号为 `#{memory_id}` 的记忆。"
        if row["scope"] == "user":
            if str(row["scope_id"]) != sender_open_id:
                return False, "权限不足：只能删除自己的个人记忆。"
        elif row["scope"] == "chat":
            if str(row["scope_id"]) != chat_id or not is_chat_admin:
                return False, "权限不足：只有当前群管理员或超级管理员可以删除群记忆。"
        with self.connect() as db:
            db.execute("DELETE FROM memories WHERE id = ?", (int(memory_id),))
        return True, f"已删除记忆 `#{memory_id}`：{row['content']}"

    def format_memories_for_prompt(
        self,
        *,
        sender_open_id: str = "",
        chat_id: str = "",
        chat_type: str = "group",
    ) -> str:
        user_mems = self.list_memories(
            sender_open_id=sender_open_id, scope="user", limit=30
        )
        chat_mems = self.list_memories(
            chat_id=chat_id, chat_type=chat_type, scope="chat", limit=20
        )
        if not user_mems and not chat_mems:
            return ""
        sections: list[str] = []
        if user_mems:
            lines = ["[用户长期记忆与偏好（必须严格遵守）]"]
            for m in reversed(user_mems):
                lines.append(f"- (#{m['id']}, {m['category']}) {m['content']}")
            sections.append("\n".join(lines))
        if chat_mems:
            lines = ["[当前群共享规范与记忆]"]
            for m in reversed(chat_mems):
                lines.append(f"- (#{m['id']}, {m['category']}) {m['content']}")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
