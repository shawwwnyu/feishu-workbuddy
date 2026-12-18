import argparse
import concurrent.futures
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from agents import AgentSpec, load_agents, route_message
from llm_runner import TaskStopped, run_api_agent
from memory import MemoryStore
from permissions import (
    UNAVAILABLE_CHAT_ERROR_CODES,
    AccessPolicy,
    PermissionStore,
    QueueFull,
    load_permission_config,
)
from skills_loader import SkillSpec, load_skills
from tools.feishu_attachments import (
    AttachmentRef,
    PendingAttachmentBuffer,
    extract_message_attachments,
    fetch_and_parse_attachments,
    format_attachment_receipt,
)
from tools.feishu_card_utils import (
    CARD_FALLBACK_STUBS as _CARD_FALLBACK_STUBS,
    compact_notify_snippet as _compact_notify_snippet,
    extract_card_plain_text as _extract_card_plain_text,
    format_notify_preview_md as _format_notify_preview_md,
)
from tools.feishu_wiki import normalize_node_token

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
BRIDGE_LOG_FILE = Path(os.environ.get("BRIDGE_LOG_FILE", str(BASE_DIR / "bridge.log"))).expanduser()
BRIDGE_LOG_RETENTION_DAYS = max(1, int(os.environ.get("BRIDGE_LOG_RETENTION_DAYS", "3")))
BRIDGE_LOG_MAX_BYTES = max(1, int(os.environ.get("BRIDGE_LOG_MAX_MB", "20"))) * 1024 * 1024
BRIDGE_LOG_BACKUP_COUNT = max(1, int(os.environ.get("BRIDGE_LOG_BACKUP_COUNT", "5")))

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format=LOG_FORMAT,
)


def configure_logging(
    *,
    log_file: Path | None = None,
    retention_days: int | None = None,
) -> Path:
    """Configure daily rotating bridge.log with automatic retention cleanup (default 3 days)."""
    target = Path(log_file) if log_file is not None else BRIDGE_LOG_FILE
    keep_days = max(1, int(retention_days if retention_days is not None else BRIDGE_LOG_RETENTION_DAYS))
    target.parent.mkdir(parents=True, exist_ok=True)

    # Clean up any old rotated log files exceeding retention_days on startup.
    cutoff = time.time() - keep_days * 86400
    for old_file in target.parent.glob(f"{target.name}.*"):
        try:
            if old_file.is_file() and old_file.stat().st_mtime < cutoff:
                old_file.unlink()
        except OSError:
            continue

    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = RotatingFileHandler(
        filename=str(target),
        maxBytes=BRIDGE_LOG_MAX_BYTES,
        backupCount=BRIDGE_LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    handlers: list[logging.Handler] = [file_handler]
    force_stderr = os.environ.get("BRIDGE_LOG_STDERR", "").strip().lower() in ("1", "true", "yes")
    if force_stderr or (hasattr(sys.stderr, "isatty") and sys.stderr.isatty()):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        handlers.append(stream_handler)

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass
    root.setLevel(level)
    for handler in handlers:
        root.addHandler(handler)
    return target

APP_ID = os.environ["FEISHU_APP_ID"]
APP_SECRET = os.environ["FEISHU_APP_SECRET"]
PROJECT_DIR = os.environ.get("CODEX_PROJECT_DIR", str(BASE_DIR))
ISOLATED_WORKDIR = Path(
    os.environ.get("CODEX_ISOLATED_WORKDIR", str(BASE_DIR / "data" / "isolated_workdir"))
).expanduser()
AGENTS_DIR = Path(os.environ.get("WORKBUDDY_AGENTS_DIR", str(BASE_DIR / "agents")))
SKILLS_DIR = Path(os.environ.get("WORKBUDDY_SKILLS_DIR", str(BASE_DIR / "skills")))
AGENT_REGISTRY = load_agents(AGENTS_DIR)
SKILL_REGISTRY = load_skills(SKILLS_DIR)
PERMISSION_CONFIG = load_permission_config()
PERMISSION_STORE = PermissionStore(PERMISSION_CONFIG.db_path)
PERMISSION_STORE.init()
MEMORY_STORE = MemoryStore(PERMISSION_CONFIG.db_path)
MEMORY_STORE.init()
ACCESS_POLICY = AccessPolicy(PERMISSION_CONFIG, PERMISSION_STORE)
PENDING_ATTACHMENTS = PendingAttachmentBuffer()
CODEX_TIMEOUT = int(os.environ.get("CODEX_TIMEOUT_SECONDS", "600"))
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "8"))
CARD_WORKERS = int(os.environ.get("CARD_WORKERS", "4"))
ACK_EMOJI = os.environ.get("THINKING_EMOJI", "THINKING")
MAX_CARD_TEXT = int(os.environ.get("MAX_CARD_TEXT", "8000"))

# Ordered model choices: deepseek, sage, gpt, glm.
MODEL_PRESETS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "profile": os.environ.get("DEEPSEEK_PROFILE", "deepseek"),
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4.1-flash-1017-3rd"),
    },
    "sage": {
        "profile": os.environ.get("SAGE_PROFILE", "sage"),
        "model": os.environ.get("SAGE_MODEL", "Sage-S2.1-Flash"),
    },
    "gpt": {
        "profile": os.environ.get("GPT_PROFILE") or None,
        "model": os.environ.get("GPT_MODEL", "gpt-6-astra"),
    },
    "glm": {
        "profile": os.environ.get("GLM_PROFILE", "glm"),
        "model": os.environ.get("GLM_MODEL", "glm-5.3-flash-3rd-saier"),
    },
}
DEFAULT_MODEL_PRESET = os.environ.get("CODEX_DEFAULT_PRESET", "deepseek")
ACTIVE_MODEL_PRESET = DEFAULT_MODEL_PRESET

executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS)
fast_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
card_executor = concurrent.futures.ThreadPoolExecutor(max_workers=CARD_WORKERS)
TASK_CAPACITY = 32
TASK_COMMANDS = {"/tasks", "/task-status", "/queue", "/stop", "/resend", "/feedback", "/watchlist", "/unwatch"}
_FAST_COMMAND_VERBS = TASK_COMMANDS | frozenset(
    {"/help", "/start", "/status", "/whoami", "/clear", "/agents", "/skills", "/model", "/config", "/admin", "/memory"}
)
logger = logging.getLogger("feishu-workbuddy")


# One FIFO per conversation and sender; fast commands bypass it.
_session_queues: dict[tuple[str, str], deque] = {}
_queue_lock = threading.Lock()
_approval_cards: OrderedDict[str, dict] = OrderedDict()
_private_cards: OrderedDict[str, str] = OrderedDict()
_approval_refresh_lock = threading.Lock()
_SENT_MESSAGE_CACHE: OrderedDict[str, str] = OrderedDict()
_SENT_MESSAGE_CACHE_MAX = 1000
_sent_cache_lock = threading.Lock()


def _cache_sent_message_text(
    message_id: str, content: dict | str, msg_type: str = "interactive"
) -> None:
    mid = str(message_id or "").strip()
    if not mid:
        return
    extracted = ""
    if msg_type == "interactive" and isinstance(content, dict):
        extracted = _extract_card_plain_text(content)
    elif isinstance(content, dict) and isinstance(content.get("text"), str):
        extracted = content["text"].strip()
    elif isinstance(content, str):
        extracted = content.strip()
    if not extracted:
        return
    with _sent_cache_lock:
        if isinstance(content, dict) and any(_proposal_id(el) for el in content.get("body", {}).get("elements", [])):
            _approval_cards[mid] = content
            if len(_approval_cards) > _SENT_MESSAGE_CACHE_MAX:
                _approval_cards.popitem(last=False)
        else:
            _approval_cards.pop(mid, None)
        _SENT_MESSAGE_CACHE[mid] = extracted[:6000]
        _SENT_MESSAGE_CACHE.move_to_end(mid)
        while len(_SENT_MESSAGE_CACHE) > _SENT_MESSAGE_CACHE_MAX:
            _SENT_MESSAGE_CACHE.popitem(last=False)


def fetch_quoted_message(parent_id: str, *, max_chars: int = 2500) -> dict[str, str] | None:
    """Fetch a quoted/replied-to Feishu message for cross-user group context.

    Checks the local bot-sent card cache first (since Feishu's ``GET im/v1/messages/{id}``
    returns a stub placeholder for Card 2.0 payloads), then falls back to the Feishu IM API.
    Always fails open (returns ``None``) on errors so normal replies are never blocked.
    """
    pid = str(parent_id or "").strip()
    if not pid:
        return None

    with _sent_cache_lock:
        cached = _SENT_MESSAGE_CACHE.get(pid)
    if cached:
        trimmed = cached if len(cached) <= max_chars else cached[:max_chars] + "…(已截断)"
        return {"sender_label": "机器人", "msg_type": "interactive", "text": trimmed}

    try:
        response = requests.get(
            f"https://open.feishu.cn/open-apis/im/v1/messages/{pid}",
            headers={"Authorization": f"Bearer {tenant_token()}"},
            timeout=10,
        )
        data = response.json()
        if not response.ok or data.get("code") != 0:
            logger.debug(
                "fetch_quoted_message non-ok parent_id=%s status=%s code=%s",
                pid,
                response.status_code,
                data.get("code"),
            )
            return None
        items = (data.get("data") or {}).get("items") or []
        if not items or not isinstance(items[0], dict):
            return None
        item = items[0]
        if item.get("deleted"):
            return None
        msg_type = str(item.get("msg_type") or "")
        raw_content = str((item.get("body") or {}).get("content") or "")
        sender = item.get("sender") or {}
        sender_type = str(sender.get("sender_type") or "")
        sender_label = "机器人" if sender_type == "app" else "群成员"

        extracted = ""
        if msg_type in ("text", "post"):
            extracted = _extract_message_text(msg_type, raw_content)
        elif msg_type == "interactive":
            try:
                parsed_card = json.loads(raw_content) if raw_content else {}
            except ValueError:
                parsed_card = {}
            extracted = _extract_card_plain_text(parsed_card)
        elif msg_type == "image":
            extracted = "[图片]"
        elif msg_type == "file":
            try:
                fobj = json.loads(raw_content) if raw_content else {}
            except ValueError:
                fobj = {}
            fname = str(fobj.get("file_name") or "").strip()
            extracted = f"[文件: {fname}]" if fname else "[文件]"
        elif msg_type:
            extracted = f"[{msg_type}消息]"

        extracted = _strip_leading_mentions(extracted).strip()
        if not extracted:
            return None
        if len(extracted) > max_chars:
            extracted = extracted[:max_chars] + "…(已截断)"
        return {"sender_label": sender_label, "msg_type": msg_type, "text": extracted}
    except Exception:
        logger.debug("fetch_quoted_message failed parent_id=%s", pid, exc_info=True)
        return None


def tenant_token(force_refresh: bool = False) -> str:
    """Delegate to unified feishu_api tenant token cache."""
    from tools import feishu_api

    return feishu_api.get_tenant_token(force_refresh=force_refresh)


def _check_api_response(
    response: requests.Response, operation: str, *, chat_id: str = ""
) -> dict:
    data: dict | None = None
    try:
        parsed = response.json()
        if isinstance(parsed, dict):
            data = parsed
    except ValueError:
        data = None

    if data is not None:
        code = data.get("code")
        if code != 0:
            if chat_id and code in UNAVAILABLE_CHAT_ERROR_CODES:
                PERMISSION_STORE.tombstone_chat(chat_id, f"feishu_code:{code}")
                logger.warning(
                    "Chat %s marked tombstoned due to Feishu error code=%s", chat_id, code
                )
            detail = str(data.get("msg", "") or "")
            err_obj = data.get("error")
            if err_obj:
                detail = f"{detail} error={err_obj}".strip()
            raise RuntimeError(
                f"{operation} 失败（HTTP {response.status_code}）：code={code} msg={detail}"
            )

    if not response.ok:
        body_preview = (response.text or "")[:500].strip()
        raise RuntimeError(
            f"{operation} 失败（HTTP {response.status_code}）：{body_preview or response.reason}"
        )

    if data is None:
        raise RuntimeError(f"{operation} 返回了无效 JSON：{response.text[:500]}")

    return data


def reply(
    message_id: str, content: dict, msg_type: str, *, chat_id: str = "", reply_uuid: str = ""
) -> str:
    response = requests.post(
        f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reply",
        headers={"Authorization": f"Bearer {tenant_token()}"},
        json={
            "content": json.dumps(content, ensure_ascii=False),
            "msg_type": msg_type,
            **({"uuid": reply_uuid} if reply_uuid else {}),
        },
        timeout=20,
    )
    data = _check_api_response(response, f"发送 {msg_type} 回复", chat_id=chat_id)
    sent_mid = str(((data or {}).get("data") or {}).get("message_id") or "")
    _cache_sent_message_text(sent_mid, content, msg_type)
    return sent_mid


def patch_card_raw(
    message_id: str, card_content: dict, *, chat_id: str = ""
) -> bool:
    """In-place update an existing interactive card message."""
    if not message_id:
        return False
    try:
        response = requests.patch(
            f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}",
            headers={"Authorization": f"Bearer {tenant_token()}"},
            json={"content": json.dumps(card_content, ensure_ascii=False)},
            timeout=20,
        )
        _check_api_response(response, "更新卡片消息", chat_id=chat_id)
        _cache_sent_message_text(message_id, card_content, "interactive")
        return True
    except Exception:
        logger.warning("patch_card_raw failed for message_id=%s", message_id, exc_info=True)
        return False


def patch_card(
    message_id: str,
    title: str,
    text: str,
    template: str = "blue",
    *,
    chat_id: str = "",
) -> bool:
    return patch_card_raw(
        message_id, card(title, text, template), chat_id=chat_id
    )


def send_chat_text(chat_id: str, text: str) -> str:
    """Send a plain-text message to a chat with full Feishu error-code verification."""
    response = requests.post(
        "https://open.feishu.cn/open-apis/im/v1/messages",
        params={"receive_id_type": "chat_id"},
        headers={"Authorization": f"Bearer {tenant_token()}"},
        json={
            "receive_id": chat_id,
            "msg_type": "text",
            "content": json.dumps({"text": text}, ensure_ascii=False),
        },
        timeout=20,
    )
    data = _check_api_response(response, "发送纯文本消息", chat_id=chat_id)
    sent_mid = str(((data or {}).get("data") or {}).get("message_id") or "")
    _cache_sent_message_text(sent_mid, text, "text")
    return sent_mid


def send_open_id_card_raw(open_id: str, card_content: dict) -> str:
    """Send an interactive Card 2.0 directly to a user by open_id."""
    response = requests.post(
        "https://open.feishu.cn/open-apis/im/v1/messages",
        params={"receive_id_type": "open_id"},
        headers={"Authorization": f"Bearer {tenant_token()}"},
        json={
            "receive_id": open_id,
            "msg_type": "interactive",
            "content": json.dumps(card_content, ensure_ascii=False),
        },
        timeout=20,
    )
    data = _check_api_response(response, "发送私聊卡片")
    sent_mid = str(((data or {}).get("data") or {}).get("message_id") or "")
    if not sent_mid:
        raise RuntimeError("私聊回执缺少消息编号")
    with _sent_cache_lock:
        _private_cards[sent_mid] = open_id
        if len(_private_cards) > _SENT_MESSAGE_CACHE_MAX:
            _private_cards.popitem(last=False)
    _cache_sent_message_text(sent_mid, card_content, "interactive")
    return sent_mid


def send_open_id_card(
    open_id: str,
    title: str,
    text: str,
    template: str = "blue",
) -> str:
    """Build a standard Card 2.0 (with native paginated tables) and send via open_id."""
    return send_open_id_card_raw(open_id, card(title, text, template))


def send_user_notification(
    open_id: str,
    title: str,
    text: str,
    template: str = "blue",
) -> str:
    """Send a cluster notification DM to a colleague.

    Defaults to ``bot`` mode (Feishu Card 2.0 direct message from the bot; requires
    recipient to be within the app's availability scope). Set
    ``WORKBUDDY_USER_NOTIFY_MODE=user`` to send via authenticated user-mode ``lark-cli``.
    """
    mode = os.environ.get("WORKBUDDY_USER_NOTIFY_MODE", "bot").strip().lower()
    if mode == "user":
        from tools import feishu_api

        return feishu_api.send_open_id_as_user_via_lark_cli(open_id, title, text, template)
    return send_open_id_card(open_id, title, text, template)


def _lookup_feishu_user_profile(open_id: str) -> dict[str, str]:
    """Best-effort lookup of requester/approver name and enterprise email."""
    if not open_id:
        return {"name": "", "email": ""}
    try:
        from tools import feishu_api

        name, email = feishu_api.lookup_email_by_open_id(open_id)
        if name or email:
            return {"name": name, "email": email}
    except Exception:  # noqa: BLE001
        pass
    return {"name": "", "email": ""}


_SELF_SERVICE_INTENT_RE = re.compile(r"(申请|开通|加一下|求开|帮忙开|帮我开|给我开|需要开通|帮我置顶|求置顶|申请置顶|帮我关|申请关|申请停|申请\s*kill|帮我\s*kill|帮我停)", re.IGNORECASE)
_KNOWN_QG_RE = re.compile(
    r"\b(llmagent_gpu_pool|llmagent_gpu|llmagent_cpu_task|llmagent_cpu|rl_gpu|tool_gpu)\b",
    re.IGNORECASE,
)
_EXPLICIT_USER_RE = re.compile(
    r"(?:用户名|账号|账户|cluster_username|username|我是)\s*[:：=]?\s*([a-zA-Z][a-zA-Z0-9._-]{1,40})"
)
_TASK_TOKEN_RE = re.compile(
    r"(https?://\S+|[a-zA-Z0-9]+-[a-zA-Z0-9_-]{2,})"
)


def _extract_request_task_names(cleaned: str, explicit_user: str) -> list[str]:
    from tools import cluster_jobs

    candidates: list[str] = []
    for m in _TASK_TOKEN_RE.finditer(cleaned):
        tok = m.group(1).strip().rstrip(".,，。;；)）]】")
        if not tok:
            continue
        if explicit_user and tok.casefold() == explicit_user.casefold():
            continue
        if _KNOWN_QG_RE.fullmatch(tok):
            continue
        candidates.append(tok)
    return cluster_jobs._parse_task_name_list(candidates)


def parse_self_service_request(text: str) -> dict | None:
    """Parse a colleague's group-chat self-service request for admin approval.

    Supports ``operator``, ``storage``, ``pin`` (置顶), and ``kill`` (关闭任务).
    """
    cleaned = _strip_leading_mentions(text or "").strip()
    if not cleaned or not _SELF_SERVICE_INTENT_RE.search(cleaned):
        return None

    low = cleaned.lower()
    user_match = _EXPLICIT_USER_RE.search(cleaned)
    explicit_user = user_match.group(1).strip() if user_match else ""

    # 1. Storage permission request
    if any(k in low for k in ("存储", "gpfs", "只读", "读写")):
        mode = ""
        if any(k in low for k in ("读写", "readwrite", "rw")):
            mode = "READWRITE"
        elif any(k in low for k in ("只读", "readonly", "ro")):
            mode = "READONLY"

        gpfs_m = re.search(r"\b(gpfs[0-9a-zA-Z_-]+)\b", cleaned, re.IGNORECASE)
        storage_query = ""
        if gpfs_m:
            storage_query = gpfs_m.group(1).strip()
        else:
            m_before = re.search(
                r"(?:申请|开通|加一下|求开|帮忙开|帮我开|给我开|需要开通)\s*([a-zA-Z0-9_-]{2,64})\s*(?:的)?\s*(?:存储|只读|读写)",
                cleaned,
            )
            if m_before:
                storage_query = m_before.group(1).strip()
        if not storage_query:
            return None
        return {
            "kind": "storage",
            "storage_query": storage_query,
            "mode": mode,
            "cluster_username": explicit_user,
            "raw_text": cleaned[:300],
        }

    # 2. Pin (置顶) request
    if any(k in low for k in ("置顶", "top", "pin")):
        qgs = [m.group(1).lower() for m in _KNOWN_QG_RE.finditer(cleaned)]
        task_names = _extract_request_task_names(cleaned, explicit_user)
        return {
            "kind": "pin",
            "quota_group": qgs[0] if qgs else "llmagent_gpu",
            "task_names": task_names,
            "all_matching": not bool(task_names),
            "cluster_username": explicit_user,
            "raw_text": cleaned[:300],
        }

    # 3. Kill (关闭/停止任务) request
    if any(k in low for k in ("关闭", "停止", "停掉", "kill", "关掉")):
        qgs = [m.group(1).lower() for m in _KNOWN_QG_RE.finditer(cleaned)]
        task_names = _extract_request_task_names(cleaned, explicit_user)
        req_state = "queued" if "排队" in low else ("running" if any(k in low for k in ("running", "运行")) else "all")
        return {
            "kind": "kill",
            "quota_group": qgs[0] if qgs else "llmagent_gpu",
            "state": req_state,
            "task_names": task_names,
            "all_matching": not bool(task_names),
            "cluster_username": explicit_user,
            "raw_text": cleaned[:300],
        }

    # 4. Cluster operator permission request
    qgs = [m.group(1).lower() for m in _KNOWN_QG_RE.finditer(cleaned)]
    if qgs or any(k in low for k in ("操作员", "配额组", "集群权限", "operator")):
        unique_qgs = list(dict.fromkeys(qgs)) if qgs else ["default"]
        return {
            "kind": "operator",
            "quota_groups": unique_qgs,
            "cluster_username": explicit_user,
            "raw_text": cleaned[:300],
        }

    return None


def build_self_service_approval_card(
    *,
    proposal_id: str,
    req: dict,
    requester_name: str,
    requester_open_id: str,
    cluster_username: str,
) -> dict:
    kind = str(req.get("kind") or "")
    who = f"{requester_name} (`{cluster_username}`)" if requester_name else f"`{cluster_username}`"
    if kind == "operator":
        qgs = req.get("quota_groups") or ["default"]
        qg_desc = (
            "默认套餐（项目操作员 + llmagent_cpu / llmagent_cpu_task / llmagent_gpu）"
            if qgs == ["default"]
            else f"项目操作员 + 配额组 `{', '.join(qgs)}`"
        )
        body = (
            f"**申请人**　{who}\n"
            f"- 申请范围：{qg_desc}\n"
            f"- 原始消息：{req.get('raw_text') or ''}\n"
            f"- 审批编号：`{proposal_id}`（24 小时内有效；审批时将自动核验你的 H 集群管理员权限）"
        )
        c = card("WorkBuddy · 权限审批请求（操作员）", body, "orange")
        c["body"]["elements"].extend(
            [
                {"tag": "hr"},
                _card_button_row(
                    [
                        ("同意开通", "primary_filled", {"action": "wb_approval_approve", "proposal_id": proposal_id}),
                        ("拒绝", "danger", {"action": "wb_approval_reject", "proposal_id": proposal_id}),
                    ]
                ),
            ]
        )
        return c

    if kind in ("pin", "kill"):
        qg = str(req.get("quota_group") or "llmagent_gpu")
        tnames = list(req.get("task_names") or [])
        target_txt = ", ".join(f"`{t}`" for t in tnames[:8]) if tnames else f"`{cluster_username}` 名下全部匹配任务"
        if kind == "pin":
            title = "WorkBuddy · 集群审批请求（任务置顶）"
            action_cn = "置顶排队 GPU 任务"
            approve_lbl = "同意置顶"
        else:
            title = "WorkBuddy · 集群审批请求（关闭任务）"
            action_cn = f"停止 GPU 任务（状态：{req.get('state') or 'all'}）"
            approve_lbl = "确认停止"
        body = (
            f"**申请人**　{who}\n- 操作：{action_cn}\n"
            f"- 配额组：`{qg}`\n"
            f"- 目标任务：{target_txt}\n"
            f"- 原始消息：{req.get('raw_text') or ''}\n"
            f"- 审批编号：`{proposal_id}`（24 小时内有效；审批时将自动核验你对 `{qg}` 的管理员权限）"
        )
        c = card(title, body, "orange")
        c["body"]["elements"].extend(
            [
                {"tag": "hr"},
                _card_button_row(
                    [
                        (approve_lbl, "primary_filled" if kind == "pin" else "danger", {"action": "wb_approval_approve", "proposal_id": proposal_id}),
                        ("拒绝", "default", {"action": "wb_approval_reject", "proposal_id": proposal_id}),
                    ]
                ),
            ]
        )
        return c

    storage_q = str(req.get("storage_query") or "")
    mode = str(req.get("mode") or "").upper()
    mode_desc = "读写 (READWRITE)" if mode == "READWRITE" else ("只读 (READONLY)" if mode == "READONLY" else "未指定（请在下方选择只读或读写）")
    body = (
        f"**申请人**　{who}\n"
        f"- 申请存储：`{storage_q}`\n"
        f"- 申请权限：{mode_desc}\n"
        f"- 原始消息：{req.get('raw_text') or ''}\n"
        f"- 审批编号：`{proposal_id}`（24 小时内有效；审批时将自动核验你的存储管理员权限）"
    )
    c = card("WorkBuddy · 权限审批请求（文件存储）", body, "orange")
    if mode in ("READONLY", "READWRITE"):
        lbl = "同意开通只读 (RO)" if mode == "READONLY" else "同意开通读写 (RW)"
        btn_specs = [
            (lbl, "primary_filled", {"action": "wb_approval_approve", "proposal_id": proposal_id, "mode": mode}),
            ("拒绝", "danger", {"action": "wb_approval_reject", "proposal_id": proposal_id}),
        ]
    else:
        btn_specs = [
            ("同意只读 (RO)", "primary", {"action": "wb_approval_approve", "proposal_id": proposal_id, "mode": "READONLY"}),
            ("同意读写 (RW)", "primary_filled", {"action": "wb_approval_approve", "proposal_id": proposal_id, "mode": "READWRITE"}),
            ("拒绝", "danger", {"action": "wb_approval_reject", "proposal_id": proposal_id}),
        ]
    c["body"]["elements"].append({"tag": "hr"})
    _add_buttons(c, btn_specs)
    return c


def send_chat_card_raw(chat_id: str, card_content: dict) -> None:
    response = requests.post(
        "https://open.feishu.cn/open-apis/im/v1/messages",
        params={"receive_id_type": "chat_id"},
        headers={"Authorization": f"Bearer {tenant_token()}"},
        json={
            "receive_id": chat_id,
            "msg_type": "interactive",
            "content": json.dumps(card_content, ensure_ascii=False),
        },
        timeout=20,
    )
    data = _check_api_response(response, "发送群卡片消息", chat_id=chat_id)
    _cache_sent_message_text(str((data.get("data") or {}).get("message_id") or ""), card_content)


def send_chat_card(
    chat_id: str, title: str, text: str, template: str = "blue"
) -> None:
    send_chat_card_raw(chat_id, card(title, text, template))


def _card_text(text: str) -> str:
    text = text.strip() or "暂时没有可展示的内容。"
    if len(text) <= MAX_CARD_TEXT:
        return text
    return text[:MAX_CARD_TEXT] + "\n\n…（仅显示开头，内容未完）"


def _clean_table_cell(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def _parse_markdown_table(lines: list[str], start: int) -> tuple[list[dict], int] | None:
    """Convert a Markdown table block into Feishu Card 2.0 native paginated table (like h-gpu-monitor)."""
    if start + 1 >= len(lines) or not lines[start].lstrip().startswith("|"):
        return None
    sep_line = lines[start + 1].strip()
    if "|" not in sep_line or "-" not in sep_line:
        return None
    separator = sep_line.replace("|", "").replace("-", "").replace(":", "").strip()
    if separator:
        return None
    def split_cells(line: str) -> list[str]:
        inner = line.strip()[1:]
        if inner.endswith("|") and not inner.endswith(r"\|"):
            inner = inner[:-1]
        return [_clean_table_cell(c.replace(r"\|", "|")) for c in re.split(r"(?<!\\)\|", inner)]

    headers = split_cells(lines[start])
    if not headers or not any(headers):
        return None
    rows: list[list[str]] = []
    index = start + 2
    while index < len(lines) and lines[index].lstrip().startswith("|"):
        cells = split_cells(lines[index])
        if len(cells) != len(headers):
            return None
        rows.append(cells)
        index += 1
    if not rows:
        return None
    columns = [
        {
            "name": f"col_{col_idx}",
            "display_name": header,
            "data_type": "text",
            "width": "auto",
        }
        for col_idx, header in enumerate(headers)
    ]
    table_rows = [
        {f"col_{col_idx}": val for col_idx, val in enumerate(cells)}
        for cells in rows
    ]
    return [
        {
            "tag": "table",
            "page_size": min(8, len(table_rows)),
            "row_height": "low",
            "header_style": {
                "text_align": "left",
                "text_size": "normal",
                "background_style": "grey",
                "text_color": "default",
                "bold": True,
                "lines": 1,
            },
            "columns": columns,
            "rows": table_rows,
        }
    ], index


def card(title: str, text: str, template: str = "blue") -> dict:
    body_text = _card_text(text)
    lines = body_text.splitlines()
    elements: list[dict] = []
    md_buf: list[str] = []
    in_fence = False

    def flush_md() -> None:
        content = "\n".join(md_buf).strip()
        md_buf.clear()
        if content:
            elements.append({"tag": "markdown", "content": content})

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            md_buf.append(line)
            idx += 1
            continue
        if not in_fence:
            parsed = _parse_markdown_table(lines, idx)
            if parsed is not None:
                flush_md()
                table_els, idx = parsed
                elements.extend(table_els)
                continue
        md_buf.append(line)
        idx += 1
    flush_md()
    if not elements:
        elements.append({"tag": "markdown", "content": body_text})

    return {
        "schema": "2.0",
        "config": {
            "wide_screen_mode": True,
            "width_mode": "fill",
            "update_multi": True,
            "enable_forward": True,
        },
        "header": {
            "template": template,
            "title": {"tag": "plain_text", "content": title},
        },
        "body": {
            "direction": "vertical",
            "padding": "12px",
            "vertical_spacing": "8px",
            "elements": elements,
        },
    }


def reply_card(
    message_id: str,
    title: str,
    text: str,
    template: str = "blue",
    *,
    chat_id: str = "",
) -> str:
    return reply(message_id, card(title, text, template), "interactive", chat_id=chat_id)


def _card_button_column(label: str, btn_type: str, value: dict) -> dict:
    return {
        "tag": "column",
        "width": "weighted",
        "weight": 1,
        "elements": [
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": label},
                "type": btn_type,
                "behaviors": [{"type": "callback", "value": value}],
            }
        ],
    }


def _card_button_row(specs: list[tuple[str, str, dict]]) -> dict:
    return {
        "tag": "column_set",
        "flex_mode": "none",
        "columns": [_card_button_column(label, btype, val) for label, btype, val in specs],
    }


def _add_buttons(payload: dict, specs: list[tuple[str, str, dict]]) -> None:
    for i in range(0, len(specs), 2):
        payload["body"]["elements"].append(_card_button_row(specs[i:i + 2]))


def _proposal_id(element: dict) -> str:
    if element.get("tag") == "column_set":
        for col in element["columns"]:
            for button in col["elements"]:
                for behavior in button.get("behaviors", []):
                    pid = behavior.get("value", {}).get("proposal_id")
                    if pid:
                        return pid
    return ""


def _refresh_approvals(proposal_id: str = "") -> None:
    with _approval_refresh_lock:
        with _sent_cache_lock:
            pending = list(_approval_cards.items())
        if not pending:
            return
        updates = {}
        now = datetime.now(timezone.utc)
        with PERMISSION_STORE.connect() as db:
            for mid, original in pending:
                elements = []
                shown = set()
                for element in original["body"]["elements"]:
                    pid = _proposal_id(element)
                    if not pid or (proposal_id and proposal_id != pid):
                        elements.append(element)
                        continue
                    if pid in shown:
                        continue
                    row = db.execute(
                        "SELECT status,expires_at,state FROM pending_confirmations "
                        "LEFT JOIN confirmation_runs USING(proposal_id) WHERE proposal_id=?", (pid,)
                    ).fetchone()
                    label = None
                    if row and row["status"] == "confirmed":
                        label = {"succeeded": "已执行成功", "failed": "未全部成功，请核对",
                                 "returned": "助手已返回，请核对结果", "unknown": "执行结果待核对"}.get(row["state"])
                    elif row and row["status"] == "cancelled":
                        label = "已取消或拒绝，未执行"
                    elif row and datetime.fromisoformat(row["expires_at"]) <= now:
                        label = "已过期，请重新发起"
                    if label:
                        elements.append({"tag": "markdown", "content": f"**审批状态：{label}**"})
                        shown.add(pid)
                    else:
                        elements.append(element)
                if shown:
                    updates[mid] = {**original, "body": {**original["body"], "elements": elements}}
        for mid, updated in updates.items():
            if not patch_card_raw(mid, updated):
                logger.warning("Approval card refresh deferred for %s", mid)


def attach_storage_grant_buttons(
    base_card: dict,
    *,
    proposal_id: str,
    storage: str,
    users: list[str],
) -> dict:
    """Attach one-click READONLY / READWRITE / Cancel buttons to a reply card."""
    user_preview = ", ".join(users[:3]) + (" 等" if len(users) > 3 else "")
    elements = base_card.setdefault("body", {}).setdefault("elements", [])
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "markdown",
                "content": f"**快捷操作**（5 分钟内有效）：为 `{user_preview}` 开通存储 `{storage}` 权限，可直接点击下方按钮或文字回复。",
            },
        ]
    )
    _add_buttons(base_card, [
        ("开通只读 (RO)", "primary", {"action": "wb_storage_grant", "proposal_id": proposal_id, "mode": "READONLY"}),
        ("开通读写 (RW)", "primary", {"action": "wb_storage_grant", "proposal_id": proposal_id, "mode": "READWRITE"}),
        ("取消", "default", {"action": "wb_storage_cancel", "proposal_id": proposal_id}),
    ])
    return base_card


def _format_storage_grant_result(res: dict) -> tuple[str, str, str]:
    if not res.get("ok"):
        return "WorkBuddy · 存储权限开通失败", str(res.get("error") or "存储权限开通失败。"), "red"
    st = res.get("storage") or {}
    bucket, backend = str(st.get("bucket") or ""), str(st.get("backend") or "")
    mode_label = str(res.get("mode_label") or res.get("mode") or "")
    status_map = {
        "granted": "新增开通",
        "updated": "权限变更",
        "already_granted": "原本已有",
        "already_admin_protected": "已是管理员（已保护）",
        "already_owner_protected": "已是所有者（已保护）",
    }
    lines = [
        f"已完成存储 **`{bucket}`**（{backend}）权限处理（目标：**{mode_label}**）：",
        "",
        "| 集群账号 | 姓名 | 原权限 | 当前权限 | 状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in res.get("results") or []:
        st_raw = str(item.get("status") or "")
        lines.append(
            f"| {item.get('username') or ''} | {item.get('display_name') or '-'} "
            f"| {item.get('previous_mode') or 'NONE'} | {item.get('mode_label') or item.get('mode') or ''} "
            f"| {status_map.get(st_raw, st_raw)} |"
        )
    return "WorkBuddy · 存储权限已生效", "\n".join(lines), "green"


def attach_kill_confirm_buttons(
    base_card: dict,
    *,
    proposal_id: str,
    count: int,
    gpus: int,
    task_names: list[str] | None = None,
) -> dict:
    """Attach one-click Confirm Kill / Cancel buttons to a reply card.

    Always displays the exact bound ``task_names`` right above the button so the
    user can verify 100% of what clicking Confirm Kill will actually stop.
    """
    elements = base_card.setdefault("body", {}).setdefault("elements", [])
    label = f"确认 Kill ({count} 任务 / {gpus} 卡)" if gpus > 0 else f"确认 Kill ({count} 任务)"
    clean_names = [str(n).strip() for n in (task_names or []) if str(n).strip()]
    scope_line = ""
    if clean_names:
        shown = ", ".join(f"`{n}`" for n in clean_names[:12])
        if len(clean_names) > 12:
            shown += f" 等共 {len(clean_names)} 个"
        scope_line = f"\n- **按钮实际将停止的任务（{len(clean_names)} 个）**：{shown}"
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "markdown",
                "content": (
                    f"**高危快捷操作**（5 分钟内有效）：停止后任务不会自动备份或重建，可直接点击下方按钮或文字回复。"
                    f"{scope_line}"
                ),
            },
            _card_button_row(
                [
                    (label, "danger", {"action": "wb_kill_confirm", "proposal_id": proposal_id}),
                    ("确认 Kill 并通知用户", "primary", {"action": "wb_kill_confirm_notify", "proposal_id": proposal_id}),
                    ("取消", "default", {"action": "wb_kill_cancel", "proposal_id": proposal_id}),
                ]
            ),
        ]
    )
    return base_card


def attach_user_notify_buttons(
    base_card: dict,
    *,
    proposal_id: str,
    recipients: list[str],
    action_label: str = "通知用户",
    notifications: list[dict] | None = None,
) -> dict:
    """Attach one-click Notify User / Skip buttons (with compact 1-line preview) to a cluster action card."""
    clean_recips: list[str] = []
    seen: set[str] = set()
    for r in recipients or []:
        u = str(r or "").strip()
        if u and u.casefold() not in seen:
            seen.add(u.casefold())
            clean_recips.append(u)
    if not clean_recips:
        return base_card

    if len(clean_recips) <= 2:
        who_btn = ", ".join(clean_recips)
    else:
        who_btn = f"{clean_recips[0]} 等 {len(clean_recips)} 人"
    who_desc = "、".join(f"`{u}`" for u in clean_recips[:6])
    if len(clean_recips) > 6:
        who_desc += f" 等 {len(clean_recips)} 人"

    prompt_md = f"**是否私聊通知相关用户**（{who_desc}）"
    preview_md = _format_notify_preview_md(notifications)
    if preview_md:
        prompt_md = f"{prompt_md}\n{preview_md}"

    elements = base_card.setdefault("body", {}).setdefault("elements", [])
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "markdown",
                "content": prompt_md,
            },
            _card_button_row(
                [
                    (
                        f"{action_label} ({who_btn})",
                        "primary",
                        {"action": "wb_notify_confirm", "proposal_id": proposal_id},
                    ),
                    ("不通知", "default", {"action": "wb_notify_cancel", "proposal_id": proposal_id}),
                ]
            ),
        ]
    )
    return base_card


ENABLE_USER_NOTIFY_BUTTONS = (
    os.environ.get("WORKBUDDY_ENABLE_USER_NOTIFY_BUTTONS", "1").strip().lower()
    in ("1", "true", "yes", "on")
)


def _maybe_attach_user_notify_proposal(
    base_card: dict,
    *,
    notify_act: dict | None,
    chat_id: str,
    message_id: str,
    sender_open_id: str,
    agent_id: str = "cluster",
    chat_type: str = "p2p",
    allow_group: bool = False,
) -> None:
    if not ENABLE_USER_NOTIFY_BUTTONS:
        return
    # In group chats, results are usually visible to members; allow opt-in (e.g. gpu_kill) for DM notify buttons.
    if not allow_group and (chat_type or "p2p").strip().lower() != "p2p":
        return
    if not notify_act or not notify_act.get("notifications"):
        return
    recipients = [
        str(n.get("username") or "").strip()
        for n in (notify_act.get("notifications") or [])
        if isinstance(n, dict) and str(n.get("username") or "").strip()
    ]
    if not recipients:
        return
    proposal = PERMISSION_STORE.create_confirmation(
        chat_id=chat_id,
        message_id=message_id,
        sender_open_id=sender_open_id,
        agent_id=agent_id,
        prompt=json.dumps(notify_act, ensure_ascii=False),
        reason="user_notify",
        ttl_seconds=max(int(PERMISSION_CONFIG.confirmation_ttl_seconds), 1800),
    )
    attach_user_notify_buttons(
        base_card,
        proposal_id=proposal["proposal_id"],
        recipients=recipients,
        action_label=str(notify_act.get("action_label") or "通知用户"),
        notifications=list(notify_act.get("notifications") or []),
    )


def send_pin_running_card(
    chat_id: str,
    sender_open_id: str,
    quota_group: str,
    running_tasks: list[dict],
) -> None:
    """Notify admin when pinned GPU tasks enter Running, with a one-click Notify User button."""
    items = [t for t in (running_tasks or []) if isinstance(t, dict) and t.get("name")]
    if not items or not chat_id:
        return

    total_gpus = sum(int(t.get("gpus") or 0) for t in items)
    lines = [
        f"以下置顶任务已进入 **Running** 状态（配额组 `{quota_group}`，共 **{len(items)}** 个 / **{total_gpus}** 卡），后续不再重复提醒：",
        "",
        "| 任务名 | 发起人 | 卡数 | 状态 |",
        "| --- | --- | --- | --- |",
    ]
    grouped: dict[str, list[dict]] = {}
    for item in items:
        tname = str(item.get("name") or "")
        uname = str(item.get("username") or "-").strip()
        gpus = int(item.get("gpus") or 0)
        phase = str(item.get("phase") or "Running")
        lines.append(f"| {tname} | {uname} | {gpus} | {phase} |")
        if uname and uname not in ("-", "unknown", "all"):
            grouped.setdefault(uname, []).append(item)

    result_card = card("WorkBuddy · 置顶任务已进入 Running", "\n".join(lines), "green")
    if grouped:
        notifications: list[dict] = []
        for uname, u_items in grouped.items():
            u_gpus = sum(int(x.get("gpus") or 0) for x in u_items)
            n_lines = [
                f"您名下的置顶 GPU 任务已开始运行（配额组 `{quota_group}`，共 **{len(u_items)}** 个 / **{u_gpus}** 卡）：",
                "",
                "| 任务名 | 卡数 | 状态 |",
                "| --- | --- | --- |",
            ]
            for x in u_items:
                n_lines.append(f"| {x.get('name') or '-'} | {x.get('gpus', 0)} | Running |")
            notifications.append(
                {
                    "username": uname,
                    "title": "WorkBuddy · 置顶 GPU 任务已开始运行",
                    "content": "\n".join(n_lines),
                    "template": "green",
                }
            )
        notify_act = {
            "type": "user_notify",
            "action_label": "通知用户",
            "notifications": notifications,
        }
        act_chat_type = "group" if PERMISSION_STORE.get_chat_config(chat_id) else "p2p"
        _maybe_attach_user_notify_proposal(
            result_card,
            notify_act=notify_act,
            chat_id=chat_id,
            message_id=f"pin-run-{int(time.time())}",
            sender_open_id=sender_open_id,
            agent_id="cluster",
            chat_type=act_chat_type,
            allow_group=True,
        )
    send_chat_card_raw(chat_id, result_card)


def send_pin_kill_suggestion_card(
    chat_id: str,
    sender_open_id: str,
    suggestion: dict,
) -> None:
    """Send an actionable low-GPU-util release suggestion card after pinning tasks."""
    pinned = suggestion.get("pinned_tasks") or []
    needed_gpus = int(suggestion.get("needed_gpus") or 0)
    qg = str(suggestion.get("quota_group") or "llmagent_gpu")
    wl = suggestion.get("whitelist") or {}
    wl_users = wl.get("usernames") or []
    wl_pats = wl.get("task_patterns") or []
    skipped_wl = int(suggestion.get("skipped_whitelist_count") or 0)
    skipped_wl_gpus = int(suggestion.get("skipped_whitelist_gpus") or 0)
    rec = suggestion.get("recommended_tasks") or []
    rec_gpus = int(suggestion.get("recommended_gpus") or 0)

    pinned_desc = "、".join(f"`{t['name']}`({t.get('gpus', 0)}卡)" for t in pinned[:4])
    if len(pinned) > 4:
        pinned_desc += f" 等 {len(pinned)} 个任务"

    wl_parts: list[str] = []
    wl_qgroups = wl.get("quota_groups") or []
    if wl_qgroups:
        qg_items = [
            f"{'/'.join(g.get('users') or [])}≤{g.get('max_gpus', 0)}卡"
            for g in wl_qgroups[:6]
            if isinstance(g, dict) and g.get("users")
        ]
        wl_parts.append("额度组：" + ", ".join(qg_items) + (" 等" if len(wl_qgroups) > 6 else ""))
    if wl_users:
        wl_parts.append("用户：" + ", ".join(wl_users[:8]) + (" 等" if len(wl_users) > 8 else ""))
    if wl_pats:
        wl_parts.append("任务关键词：" + ", ".join(wl_pats[:6]) + (" 等" if len(wl_pats) > 6 else ""))
    wl_summary = "；".join(wl_parts) if wl_parts else "未配置"

    whole_node_warning = str(suggestion.get("whole_node_warning") or "").strip()
    if not rec:
        warn_line = f"- ⚠️ {whole_node_warning}\n" if whole_node_warning else ""
        body = (
            f"已为置顶任务 {pinned_desc}（共需 **{needed_gpus}** 卡）扫描配额组 `{qg}`。\n\n"
            f"{warn_line}"
            f"- 当前白名单外暂无可释放整机的任务"
            f"（白名单已跳过 **{skipped_wl}** 个任务 / **{skipped_wl_gpus}** 卡；当前白名单：{wl_summary}）。\n"
            f"- 已开启 **10 分钟监听（每 5 分钟检查一次）**：任务进入 Running 会立即通知你并附「通知用户」按钮（Running 后不再提醒）；若 10 分钟后仍未运行会自动诊断原因提醒。"
        )
        send_chat_card(chat_id, "WorkBuddy · 置顶加速分析", body, "blue")
        return

    lines = [
        f"置顶任务 {pinned_desc} 共需 **{needed_gpus}** 卡。已按 **「优先整机释放 + 优先闲时任务 → 其次白名单超额」** 筛选出以下建议释放任务（共可释放 **{rec_gpus}** 卡）：",
        "",
        "| 发起人 | 任务名 | 节点 | 卡数 | GPU 均用 | 功耗 | 类别 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in rec:
        pwr = f"{item['avg_power_watts']:.0f}W" if item.get("avg_power_watts") is not None else "-"
        util_str = f"{float(item['avg_gpu_util_pct']):.1f}%" if item.get("avg_gpu_util_pct") is not None else "-"
        note_col = str(item.get("over_quota_note") or "闲时任务（优先释放）")
        raw_node = str(item.get("node_name") or "").strip()
        short_nodes = ",".join(n.split(".")[0] for n in raw_node.split(",") if n.strip()) or "-"
        lines.append(
            f"| {item.get('username') or '-'} | {item.get('name') or '-'} "
            f"| {short_nodes} | {item.get('gpus', 0)} "
            f"| {util_str} | {pwr} | {note_col} |"
        )
    if whole_node_warning:
        lines.append("")
        lines.append(f"⚠️ {whole_node_warning}")
    lines.append("")
    lines.append(
        f"白名单保护：已跳过 **{skipped_wl}** 个任务 / **{skipped_wl_gpus}** 卡（当前白名单：{wl_summary}）。"
    )
    lines.append(
        "如同意关闭以上任务以加快置顶任务调度，可直接点击下方按钮一键停止，或文字回复指定要停的任务；若 10 分钟后置顶任务仍未 Running，我会再发提醒。"
    )

    c = card("WorkBuddy · 置顶加速：建议释放低利用任务", "\n".join(lines), "orange")
    kill_act = {
        "type": "gpu_kill",
        "quota_group": qg,
        "state": "running",
        "username": "all",
        "task_names": [str(item["name"]) for item in rec if item.get("name")],
        "matched_count": len(rec),
        "total_gpus": rec_gpus,
    }
    proposal = PERMISSION_STORE.create_confirmation(
        chat_id=chat_id,
        message_id=f"pin_suggest_{int(time.time())}",
        sender_open_id=sender_open_id,
        agent_id="cluster",
        prompt=json.dumps(kill_act, ensure_ascii=False),
        reason="gpu_kill",
        ttl_seconds=max(int(PERMISSION_CONFIG.confirmation_ttl_seconds), 600),
    )
    attach_kill_confirm_buttons(
        c,
        proposal_id=proposal["proposal_id"],
        count=len(rec),
        gpus=rec_gpus,
    )
    send_chat_card_raw(chat_id, c)


def _format_gpu_kill_result(res: dict) -> tuple[str, str, str]:
    if not res.get("ok") and not res.get("results"):
        return "WorkBuddy · 任务停止失败", str(res.get("error") or "停止任务失败。"), "red"
    status_map = {
        "stopped": "已停止",
        "stop_requested": "已提交停止",
        "already_stopped": "原本已停止",
        "failed": "失败",
    }
    stopped_n = int(res.get("stopped_count") or 0)
    failed_n = int(res.get("failed_count") or 0)
    lines = [
        f"已完成批量停止（配额组 `{res.get('quota_group') or 'llmagent_gpu'}`）：成功 **{stopped_n}** 个，失败 **{failed_n}** 个。",
        "",
        "| 任务名 | 发起人 | 类型 | 卡数 | 状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in res.get("results") or []:
        st_raw = str(item.get("status") or "")
        st_txt = status_map.get(st_raw, st_raw)
        if st_raw == "failed" and item.get("error"):
            st_txt = f"失败: {str(item['error'])[:80]}"
        lines.append(
            f"| {item.get('name') or ''} | {item.get('username') or '-'} "
            f"| {item.get('source') or '-'} | {item.get('gpus', 0)} | {st_txt} |"
        )
    tpl = "green" if failed_n == 0 else ("orange" if stopped_n > 0 else "red")
    title = "WorkBuddy · 任务已停止" if failed_n == 0 else "WorkBuddy · 任务部分停止失败"
    return title, "\n".join(lines), tpl


def build_confirmation_card(proposal: dict) -> dict:
    proposal_id = proposal["proposal_id"]
    prompt_preview = str(proposal["prompt"])
    expiry = datetime.fromisoformat(proposal["expires_at"]).astimezone().strftime("%m-%d %H:%M %Z")
    body_md = (
        f"**请核对文档变更：{proposal['reason']}**\n"
        f"发起人：<at id={proposal['sender_open_id']}></at> · 有效至 {expiry}\n\n"
        f"{prompt_preview}\n\n仅管理员可操作 · `/confirm {proposal_id}` 或 `/cancel {proposal_id}`"
    )
    c = card("WorkBuddy · 高危操作确认", body_md, "orange")
    c["config"]["enable_forward"] = False
    if len(body_md) > MAX_CARD_TEXT:
        return card("请缩短请求后重新提交", "无法完整展示变更范围，本卡不提供确认按钮。", "orange")
    c["body"]["elements"].append(
        _card_button_row(
            [
                ("确认执行", "danger_filled", {"action": "wb_confirm", "proposal_id": proposal_id}),
                ("取消", "default", {"action": "wb_cancel", "proposal_id": proposal_id}),
            ]
        )
    )
    return c


def add_ack_reaction(message_id: str) -> None:
    response = requests.post(
        f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reactions",
        headers={"Authorization": f"Bearer {tenant_token()}"},
        json={"reaction_type": {"emoji_type": ACK_EMOJI}},
        timeout=20,
    )
    _check_api_response(response, "添加收件表情")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feishu long-connection bridge for Codex CLI"
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="model_preset",
        choices=tuple(MODEL_PRESETS.keys()),
        default=DEFAULT_MODEL_PRESET,
        help=(
            "Model choice: "
            "deepseek (default), sage, gpt, glm (glm-5.3-flash-3rd-saier)."
        ),
    )
    return parser.parse_args(argv)


_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)>",
    re.IGNORECASE | re.DOTALL,
)
_THINK_CLOSE_RE = re.compile(r"</(?:think|thinking)>", re.IGNORECASE)


def _clean_final_output(text: str) -> str:
    """Remove model chain-of-thought blocks and keep only the final reply."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Some reasoning models omit the opening <think> tag and only emit </think>.
    closing_matches = list(_THINK_CLOSE_RE.finditer(cleaned))
    if closing_matches:
        cleaned = cleaned[closing_matches[-1].end() :]
    return cleaned.strip()


_LEADING_MENTION_RE = re.compile(r"^(?:@_user_\d+\s+)+")
_OPEN_ID_RE = re.compile(r"\bou_[a-zA-Z0-9]+\b")
_SENSITIVE_ISOLATED_ENV_KEYS = (
    "FEISHU_APP_SECRET",
    "FEISHU_USER_TOKEN_FILE",
    "FEISHU_OWNER_OPEN_IDS",
    "FEISHU_ADMIN_OPEN_IDS",
)


def _strip_leading_mentions(text: str) -> str:
    return _LEADING_MENTION_RE.sub("", text.strip()).strip()


def _prepare_agent_text(
    text: str,
    mention_names: dict[str, str] | None = None,
    *,
    chat_type: str = "group",
) -> str:
    """Strip leading bot @mention in group chats and replace remaining `@_user_N` with `@<姓名>`."""
    raw = text.strip()
    if not mention_names:
        return _strip_leading_mentions(raw)
    first_stripped = (
        re.sub(r"^@_user_\d+\s+", "", raw, count=1).strip()
        if chat_type != "p2p"
        else raw
    )
    for key, name in sorted(mention_names.items(), key=lambda kv: len(kv[0]), reverse=True):
        clean_name = (name or "").strip()
        if key and clean_name and key in first_stripped:
            first_stripped = first_stripped.replace(key, f"@{clean_name}")
    return _strip_leading_mentions(first_stripped)


def _extract_target_open_ids(
    raw_text: str, prefix: str, mentions: dict[str, str] | None
) -> list[str]:
    idx = raw_text.lower().find(prefix.lower())
    suffix = raw_text[idx + len(prefix) :] if idx >= 0 else raw_text
    found: list[str] = []
    for key, open_id in (mentions or {}).items():
        if not open_id:
            continue
        forms = {key, "@" + key.lstrip("@")}
        if any(form in suffix for form in forms) and open_id not in found:
            found.append(open_id)
    for oid in _OPEN_ID_RE.findall(suffix):
        if oid not in found:
            found.append(oid)
    return found


def build_agent_prompt(
    user_prompt: str,
    agent: AgentSpec | None = None,
    *,
    wiki_root_token: str | None = None,
) -> str:
    if agent is None or not agent.system_prompt:
        return user_prompt
    scope_note = ""
    if wiki_root_token and agent.id == "docs":
        scope_note = (
            f"\n\n[当前群知识库隔离范围]\n"
            f"当前群已绑定知识库根目录节点 `{wiki_root_token}`，"
            f"所有 list/read/create/append/update/move/delete 操作必须限定在该节点及其子节点下。"
        )
    return (
        f"[Agent 角色与工作规范]\n{agent.system_prompt}{scope_note}\n\n"
        f"[用户请求]\n{user_prompt}"
    )


def build_codex_command(
    prompt: str,
    preset_name: str | None = None,
    output_file: str | None = None,
    agent: AgentSpec | None = None,
    *,
    workdir_override: str | None = None,
    wiki_root_token: str | None = None,
) -> list[str]:
    selected = preset_name or (agent.model_preset if agent else None) or ACTIVE_MODEL_PRESET
    if selected not in MODEL_PRESETS:
        raise ValueError(
            f"未知模型选项：{selected}，可选值：{', '.join(MODEL_PRESETS.keys())}"
        )
    preset = MODEL_PRESETS[selected]
    sandbox = agent.sandbox if agent else "read-only"
    if workdir_override:
        workdir = workdir_override
    elif agent and agent.workdir:
        workdir = agent.workdir
    elif agent and agent.isolated_workdir:
        ISOLATED_WORKDIR.mkdir(parents=True, exist_ok=True)
        workdir = str(ISOLATED_WORKDIR)
    else:
        workdir = PROJECT_DIR
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--sandbox",
        sandbox,
        "--skip-git-repo-check",
        "-c",
        'model_reasoning_summary="none"',
        "-C",
        workdir,
    ]
    if output_file:
        command.extend(["--output-last-message", output_file])
    profile = preset.get("profile")
    if profile:
        command.extend(["--profile", profile])
    model = preset.get("model")
    if model:
        command.extend(["--model", model])
    command.append(
        build_agent_prompt(prompt, agent, wiki_root_token=wiki_root_token)
    )
    return command


def build_codex_env(
    agent: AgentSpec | None,
    *,
    sender_open_id: str = "",
    is_owner: bool = False,
    wiki_root_token: str | None = None,
    wiki_space_id: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if agent and agent.isolated_workdir:
        for key in _SENSITIVE_ISOLATED_ENV_KEYS:
            env.pop(key, None)
    if sender_open_id:
        env["FEISHU_CURRENT_USER_OPEN_ID"] = sender_open_id
    else:
        env.pop("FEISHU_CURRENT_USER_OPEN_ID", None)
    if is_owner:
        env["FEISHU_ALLOW_LEGACY_USER_TOKEN"] = "1"
    else:
        env["FEISHU_ALLOW_LEGACY_USER_TOKEN"] = "0"
        env.pop("FEISHU_USER_TOKEN_FILE", None)
    if wiki_root_token:
        env["FEISHU_WIKI_ROOT_TOKEN"] = wiki_root_token
        env["FEISHU_WIKI_ALLOWED_ROOT_TOKEN"] = wiki_root_token
    else:
        env.pop("FEISHU_WIKI_ALLOWED_ROOT_TOKEN", None)
    if wiki_space_id:
        env["FEISHU_WIKI_SPACE_ID"] = wiki_space_id
    return env


def match_confirm_keyword(agent: AgentSpec | None, prompt: str) -> str | None:
    if agent is None or not agent.confirm_keywords:
        return None
    lowered = prompt.lower()
    for kw in agent.confirm_keywords:
        if kw in lowered:
            return kw
    return None


def run_codex(
    prompt: str,
    preset_name: str | None = None,
    agent: AgentSpec | None = None,
    *,
    env: dict[str, str] | None = None,
    wiki_root_token: str | None = None,
) -> str:
    fd, output_path = tempfile.mkstemp(prefix="codex-last-msg-", suffix=".txt")
    os.close(fd)
    try:
        command = build_codex_command(
            prompt,
            preset_name=preset_name,
            output_file=output_path,
            agent=agent,
            wiki_root_token=wiki_root_token,
        )
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=CODEX_TIMEOUT,
            env=env,
        )
        if result.returncode != 0:
            err = (result.stderr or result.stdout).strip()
            raise RuntimeError(err or f"codex exited with {result.returncode}")

        last_message = Path(output_path).read_text(encoding="utf-8", errors="replace")
        raw_output = last_message.strip() or (result.stdout or "").strip()
        output = _clean_final_output(raw_output)
        logger.info(
            "Codex completed successfully (agent=%s, output_chars=%d)",
            agent.id if agent else "none",
            len(output),
        )
        return output or "Codex 没有返回文本结果。"
    finally:
        try:
            os.unlink(output_path)
        except OSError:
            pass


def _is_retryable_model_fallback_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return any(
        tok in msg
        for tok in ("http 429", "rate_limit", "http 502", "http 503", "http 504", "overloaded", "too many requests")
    )


def _pick_fallback_preset(selected: str) -> str | None:
    preferred = os.environ.get("API_FALLBACK_PRESET", "deepseek").strip().lower()
    candidates = [preferred, "deepseek", "sage"]
    for cand in candidates:
        if cand and cand != selected and cand in MODEL_PRESETS:
            return cand
    return None


def run_agent(
    prompt: str,
    *,
    agent: AgentSpec,
    sender_open_id: str = "",
    chat_id: str = "",
    chat_type: str = "group",
    is_owner: bool = False,
    is_chat_admin: bool = False,
    wiki_root_token: str | None = None,
    wiki_space_id: str | None = None,
    preset_name: str | None = None,
    memory_store: MemoryStore | None = None,
    conversation_history: list[dict] | None = None,
    matched_skills: list[SkillSpec] | None = None,
    attachments: list[dict] | None = None,
    progress_callback=None,
    stop_requested=None,
    card_actions_out: list[dict] | None = None,
) -> str:
    """Dispatch agent execution to direct LLM API (with backup-model fallback on 429/5xx) or Codex CLI."""
    selected = preset_name or agent.model_preset or ACTIVE_MODEL_PRESET
    if agent.runner == "api":
        def _invoke_api(preset: str) -> str:
            return run_api_agent(
                prompt,
                agent=agent,
                preset_name=preset,
                model_presets=MODEL_PRESETS,
                sender_open_id=sender_open_id,
                chat_id=chat_id,
                chat_type=chat_type,
                is_owner=is_owner,
                is_chat_admin=is_chat_admin,
                wiki_root_token=wiki_root_token,
                wiki_space_id=wiki_space_id,
                memory_store=memory_store,
                conversation_history=conversation_history,
                matched_skills=matched_skills,
                attachments=attachments,
                notify_callback=send_chat_card,
                send_user_card_callback=send_user_notification,
                pin_suggestion_callback=send_pin_kill_suggestion_card,
                pin_running_callback=send_pin_running_card,
                progress_callback=progress_callback,
                stop_requested=stop_requested,
                card_actions_out=card_actions_out,
                timeout=CODEX_TIMEOUT,
            )

        try:
            return _invoke_api(selected)
        except TaskStopped:
            raise
        except Exception as api_exc:  # noqa: BLE001
            fallback_preset = _pick_fallback_preset(selected)
            if not (_is_retryable_model_fallback_error(api_exc) and fallback_preset):
                raise
            if stop_requested and stop_requested():
                raise TaskStopped from api_exc
            logger.warning(
                "Primary model preset=%s failed (agent=%s, err=%s); switching to fallback preset=%s",
                selected,
                agent.id,
                str(api_exc).splitlines()[0][:180],
                fallback_preset,
            )
            if progress_callback is not None:
                try:
                    progress_callback(f"主模型 {selected} 限流，已自动切换备用模型 {fallback_preset} 重试")
                except Exception:
                    logger.debug("progress_callback failed before model fallback", exc_info=True)
            if card_actions_out is not None:
                card_actions_out.clear()
            return _invoke_api(fallback_preset)
    env = build_codex_env(
        agent,
        sender_open_id=sender_open_id,
        is_owner=is_owner,
        wiki_root_token=wiki_root_token,
        wiki_space_id=wiki_space_id,
    )
    return run_codex(
        prompt,
        preset_name=selected,
        agent=agent,
        env=env,
        wiki_root_token=wiki_root_token,
    )


PROCESS_STARTED_AT = time.time()


def _format_uptime(seconds: float) -> str:
    secs = max(0, int(seconds))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or parts:
        parts.append(f"{hours}h")
    if mins or parts:
        parts.append(f"{mins}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _can_show(agent_id: str, chat: str, sender: str, chat_type: str) -> bool:
    spec = AGENT_REGISTRY.get(agent_id)
    return bool(spec and ACCESS_POLICY.can_use_agent(
        sender_open_id=sender, chat_id=chat, chat_type=chat_type,
        agent_id=agent_id, agent_access=spec.access,
    )[0])


def _welcome(chat: str, sender: str, chat_type: str) -> dict:
    available = [a for a in AGENT_REGISTRY.all() if _can_show(a.id, chat, sender, chat_type)]
    if not available:
        return card("欢迎使用 WorkBuddy", "发送 `/whoami` 查看身份，再联系管理员开通当前会话。")
    names = "、".join(a.name for a in available)
    payload = card("你好，我是 WorkBuddy", f"直接告诉我想做什么，或点击下方快捷入口。\n\n"
                   f"**可用助手**　{names}\n`/agents` 查看指令 · `/tasks` 查看个人任务")
    buttons = [("我的任务", "primary", {"action": "wb_tasks", "scope": chat_type}),
               ("队列状态", "default", {"action": "wb_queue", "scope": chat_type})]
    if any(a.id == "cluster" for a in available):
        buttons.extend([("GPU 概览", "primary", {"action": "wb_gpu", "scope": chat_type}),
                        ("排队任务", "default", {"action": "wb_waiting", "scope": chat_type})])
    _add_buttons(payload, buttons)
    payload["config"]["enable_forward"] = False
    return payload


def _gpu_panel(waiting: bool, scope: str) -> dict:
    from tools import cluster_jobs

    action = "wb_waiting" if waiting else "wb_gpu"
    try:
        data = cluster_jobs.list_gpu_tasks(state="queued" if waiting else "all", limit=24)
        if not data.get("ok"):
            raise RuntimeError("GPU query did not return a result")
        lines = [f"**{data['quota_group']}** · {datetime.now():%H:%M:%S}"]
        if not waiting:
            lines.append(f"运行中 **{data['running_count']}** 个任务 · 使用 **{data['running_gpus']}** 张 GPU")
        lines.append(f"排队 **{data['queued_count']}** 个任务 · 申请 **{data['queued_gpus']}** 张 GPU")
        if data["tasks"]:
            lines.extend(["", f"展示 {len(data['tasks'])} / {data['total_tasks']} 条", "|任务|状态|GPU|", "|---|---|---|"])
            for item in data["tasks"]:
                state = "运行中" if item["state"] == "running" else "排队"
                lines.append(f"|{item['name']}|{state}|{item['gpus']}|")
        payload = card("GPU 排队任务" if waiting else "GPU 资源概览", "\n".join(lines), "purple")
    except (RuntimeError, ValueError, KeyError, OSError, subprocess.SubprocessError):
        logger.exception("GPU overview unavailable")
        payload = card("暂时无法获取 GPU 数据", "本次仅查询，未修改任务。请稍后刷新。", "orange")
    _add_buttons(payload, [
        ("刷新数据", "primary", {"action": action, "scope": scope, "refresh": True}),
        ("资源概览" if waiting else "排队任务", "default",
         {"action": "wb_gpu" if waiting else "wb_waiting", "scope": scope, "refresh": True}),
    ])
    payload["config"]["enable_forward"] = False
    return payload


def _task_command(parts: list[str], chat: str, sender: str, chat_type: str,
                  policy: AccessPolicy) -> tuple[str, str, str]:
    from tools import cluster_jobs

    store = policy.store
    verb = parts[0].lower()
    if not sender or not chat or policy.role_for(sender, chat, chat_type) == "none":
        return "权限不足", "请在已授权的会话中使用。", "red"
    if chat_type != "p2p" and store.is_chat_tombstoned(chat):
        return "权限不足", "会话已停用。", "red"
    if verb in ("/watchlist", "/unwatch"):
        spec = AGENT_REGISTRY.get("cluster")
        if not spec or not policy.can_use_agent(sender_open_id=sender, chat_id=chat, chat_type=chat_type,
                                               agent_id="cluster", agent_access=spec.access)[0]:
            return "权限不足", "当前会话未开放集群助手。", "red"
        watcher = cluster_jobs.DEFAULT_WATCHER
        if verb == "/watchlist":
            rows = watcher.list_watches(chat_id=chat)
            lines = [f"`{r['task_type']} {r['name']}` · {r['last_phase']}" for r in rows]
            return "本会话监听", "\n".join(lines) or "当前没有监听。", "blue"
        if not policy.is_chat_admin(chat, sender):
            return "权限不足", "取消会话共享监听需要管理员权限。", "red"
        if len(parts) != 3 or parts[1] not in ("rjob", "rlaunch"):
            return "取消监听", "用法：`/unwatch rjob 任务名` 或 `/unwatch rlaunch 任务名`", "orange"
        if watcher.unwatch(parts[1], parts[2], chat_id=chat):
            return "已取消本会话监听", "集群任务本身不受影响。", "green"
        return "取消监听", "本会话未监听该任务。", "orange"

    task_id = parts[1] if len(parts) > 1 else ""
    if verb == "/stop" and len(parts) == 2:
        return "停止请求", store.stop_task(task_id, chat, sender), "blue"
    if verb not in ("/tasks", "/queue") and (not task_id or verb == "/stop"):
        return "需要任务编号", f"请用 `/tasks` 查编号，再发送 `{verb} 编号`。", "orange"
    with store.connect() as db:
        if verb == "/queue":
            counts = dict(db.execute(
                "SELECT state,count(*) FROM message_receipts JOIN bot_tasks USING(message_id) "
                "WHERE state IN ('queued','running') GROUP BY state"))
            return ("机器人队列", f"运行中 {counts.get('running', 0)} · 排队 {counts.get('queued', 0)}"
                    f" · 总上限 {TASK_CAPACITY}\n`/tasks` 查看我的任务。", "blue")
        select = ("SELECT task_id,state,agent,progress,stop,"
                  " CASE WHEN result_at>datetime('now','-24 hours') THEN result END AS body,"
                  " strftime('%s',CASE WHEN state IN ('queued','running') THEN CURRENT_TIMESTAMP "
                  " ELSE updated_at END)-strftime('%s',created_at) AS elapsed "
                  "FROM bot_tasks t JOIN message_receipts USING(message_id) WHERE chat_id=? AND sender=? ")
        if verb == "/tasks":
            tasks = db.execute(select + "ORDER BY t.rowid DESC LIMIT 10", (chat, sender)).fetchall()
        else:
            tasks = db.execute(select + "AND task_id=?", (chat, sender, task_id)).fetchall()
        if not tasks:
            return "我的任务", "当前会话没有匹配的个人任务。", "orange"
        row = tasks[0]
        if verb == "/feedback":
            feedback = " ".join(parts[2:])
            if not 1 <= len(feedback) <= 1000:
                return "反馈", "用法：`/feedback 编号 反馈内容`（1–1000 字）", "orange"
            db.execute("UPDATE bot_tasks SET feedback=? WHERE task_id=?", (feedback, task_id))
            return "已记录反馈", f"任务 `{task_id}`，再次提交会更新本次反馈。", "green"
    if verb == "/resend":
        spec = AGENT_REGISTRY.get(row["agent"])
        if not row["body"] or row["state"] not in ("completed", "delivery_failed", "unknown"):
            return "无法补发", "没有可补发的结果，或已超过 24 小时。", "orange"
        if not spec or not policy.can_use_agent(sender_open_id=sender, chat_id=chat, chat_type=chat_type,
                                               agent_id=spec.id, agent_access=spec.access)[0]:
            return "权限不足", "当前无法使用原助手。", "red"
        return f"结果补发 · {task_id}", row["body"], "blue"
    labels = {"queued": "排队中", "running": "运行中", "completed": "已处理", "cancelled": "已停止",
              "unknown": "结果待核对", "delivery_failed": "回传异常", "failed": "失败",
              "paused": "缺少前置步骤，已暂停，请核对后重新发起"}
    lines = []
    for item in tasks:
        state = "请求停止中" if item["stop"] and item["state"] == "running" else labels.get(item["state"], item["state"])
        line = f"`{item['task_id']}` · {item['agent'] or '消息'} · {state} · {item['elapsed']} 秒"
        if item["state"] in ("running", "unknown", "failed", "delivery_failed") and item["progress"]:
            line += f" · {item['progress']}"
        lines.append(line)
    return "我的任务", "\n".join(lines), "blue"


def _personal_panel(parts: list[str], chat: str, sender: str, scope: str, page: int = 0) -> dict:
    title, body, color = _task_command(parts, chat, sender, scope, ACCESS_POLICY)
    task_id = parts[1] if len(parts) > 1 else ""
    verb = parts[0]
    context = {"origin": chat, "scope": scope}
    buttons = []
    if verb == "/tasks" and color == "blue" and body.startswith("`WB-"):
        lines = body.splitlines()
        page = min(page, (len(lines) - 1) // 3)
        payload = card(title, f"最近 {len(lines)} 条 · 第 {page + 1} 页")
        for line in lines[page * 3:page * 3 + 3]:
            tid = line.split("`")[1]
            payload["body"]["elements"].extend([{"tag": "hr"}, {"tag": "markdown", "content": line}])
            _add_buttons(payload, [("查看详情", "default", {"action": "wb_task_status", "task_id": tid, **context})])
        if page:
            buttons.append(("上一页", "default", {"action": "wb_tasks", "page": page-1, **context}))
        if (page+1)*3 < len(lines):
            buttons.append(("下一页", "default", {"action": "wb_tasks", "page": page+1, **context}))
        buttons.append(("刷新列表", "primary", {"action": "wb_tasks", "page": page, **context}))
    else:
        if verb == "/resend" and color == "blue":
            pages = [body[i:i+MAX_CARD_TEXT] for i in range(0, len(body), MAX_CARD_TEXT)]
            page = min(page, len(pages)-1)
            body = pages[page]
            title += f" · {page+1}/{len(pages)}"
            for label, target in (("上一页", page-1), ("下一页", page+1)):
                if 0 <= target < len(pages):
                    buttons.append((label, "primary", {"action": "wb_read", "task_id": task_id,
                                                        "page": target, **context}))
        payload = card(title, body, color)
        if verb == "/task-status" and color == "blue":
            with PERMISSION_STORE.connect() as db:
                row = db.execute("SELECT state,agent,stop,result IS NOT NULL AND result_at>datetime('now','-24 hours') AS ready "
                                 "FROM bot_tasks JOIN message_receipts USING(message_id) "
                                 "WHERE task_id=? AND chat_id=? AND sender=?", (task_id, chat, sender)).fetchone()
            if row and row["state"] in ("running", "queued"):
                buttons.append(("刷新进度", "primary", {"action": "wb_task_status", "task_id": task_id, **context}))
                if not row["stop"] and (row["agent"] or row["state"] == "queued"):
                    buttons.append(("请求停止", "danger", {"action": "wb_task_stop", "task_id": task_id, **context}))
            elif row and row["ready"]:
                buttons.append(("查看结果", "primary", {"action": "wb_read", "task_id": task_id, **context}))
        if verb in ("/resend", "/task-status"):
            buttons.append(("我的任务", "default", {"action": "wb_tasks", **context}))
    _add_buttons(payload, buttons)
    payload["config"]["enable_forward"] = False
    return payload


def _send_personal(sender: str, payload: dict, message_id: str = "", chat_id: str = "") -> None:
    try:
        send_open_id_card_raw(sender, payload)
    except (requests.RequestException, RuntimeError, TimeoutError):
        logger.exception("Unable to deliver private task card")
        text = "私聊未送达。请先打开机器人私聊，再回到原会话重试。"
    else:
        text = "请在机器人私聊里查看。"
    if message_id:
        reply(message_id, {"text": text}, "text", chat_id=chat_id)


def handle_management_command(
    raw_text: str,
    *,
    sender_open_id: str,
    chat_id: str,
    chat_type: str,
    mentions: dict[str, str] | None = None,
    policy: AccessPolicy | None = None,
    registry=None,
    memory_store: MemoryStore | None = None,
    skill_registry=None,
) -> tuple[str, str, str] | None:
    """Handle built-in permission, memory, skill, and chat config commands.

    Returns ``(title, body, template)`` if handled, or ``None`` to fall through.
    """
    active_policy = policy or ACCESS_POLICY
    active_registry = registry or AGENT_REGISTRY
    active_memory = memory_store or MEMORY_STORE
    active_skills = skill_registry or SKILL_REGISTRY
    cleaned = _strip_leading_mentions(raw_text)
    parts = cleaned.split()
    if not parts:
        return None
    verb = parts[0].lower()

    if verb in TASK_COMMANDS:
        return _task_command(parts, chat_id, sender_open_id, chat_type, active_policy)

    if verb == "/whoami":
        role = active_policy.role_for(sender_open_id, chat_id, chat_type)
        lines = [
            f"- 你的 `open_id`：`{sender_open_id or 'unknown'}`",
            f"- 当前会话 `chat_id`：`{chat_id or 'unknown'}`（类型：`{chat_type}`）",
            f"- 当前有效角色：`{role}`",
        ]
        if not active_policy.has_configured_owners():
            lines.append(
                "\n提示：服务尚未配置 `FEISHU_OWNER_OPEN_IDS`，可将上述 `open_id` 写入 `.env` 后重启。"
            )
        return ("WorkBuddy · 身份信息", "\n".join(lines), "blue")

    if verb == "/status":
        role = active_policy.role_for(sender_open_id, chat_id, chat_type)
        if role == "none":
            return (
                "权限不足",
                "当前会话尚未授权，无法查看服务状态。可发送 `/whoami` 查看身份。",
                "red",
            )
        uptime_str = _format_uptime(time.time() - PROCESS_STARTED_AT)
        preset_cfg = MODEL_PRESETS.get(DEFAULT_MODEL_PRESET, {})
        model_label = preset_cfg.get("api_model") or preset_cfg.get("model") or DEFAULT_MODEL_PRESET
        agents_str = ", ".join(sorted(a.id for a in active_registry.all()))
        watched_count = 0
        watcher_alive = "空闲"
        pinned_count = 0
        pinned_alive = "空闲"
        try:
            from tools import cluster_jobs

            with cluster_jobs.DEFAULT_WATCHER._lock:  # noqa: SLF001
                watched_count = len(cluster_jobs.DEFAULT_WATCHER._tasks)  # noqa: SLF001
                w_th = getattr(cluster_jobs.DEFAULT_WATCHER, "_thread", None)
                watcher_alive = "存活" if (w_th is not None and w_th.is_alive()) else "空闲"
            with cluster_jobs.DEFAULT_PINNED_WATCHER._lock:  # noqa: SLF001
                pinned_count = len(cluster_jobs.DEFAULT_PINNED_WATCHER._tasks)  # noqa: SLF001
                p_th = getattr(cluster_jobs.DEFAULT_PINNED_WATCHER, "_thread", None)
                pinned_alive = "存活" if (p_th is not None and p_th.is_alive()) else "空闲"
        except Exception:  # noqa: BLE001
            watched_count = 0
        wd_pid_file = Path(PROJECT_DIR) / "data" / "watchdog.pid"
        wd_status = "未启用"
        if wd_pid_file.exists():
            try:
                wd_pid = int(wd_pid_file.read_text(encoding="utf-8").strip())
                os.kill(wd_pid, 0)
                wd_status = f"运行中 (PID {wd_pid})"
            except Exception:  # noqa: BLE001
                wd_status = "PID 文件已过期"
        pending_att_sessions = PENDING_ATTACHMENTS.active_session_count()
        lines = [
            "| 指标 | 当前状态 |",
            "| --- | --- |",
            f"| 进程 PID | {os.getpid()} |",
            f"| 运行时长 | {uptime_str} |",
            f"| 默认模型 | {DEFAULT_MODEL_PRESET} ({model_label}) |",
            f"| 已加载助手 | {agents_str} |",
            f"| 后台监听线程 | 任务监听 {watched_count}（{watcher_alive}） / 置顶加速 {pinned_count}（{pinned_alive}） |",
            f"| 待消费附件会话 | {pending_att_sessions} |",
            f"| 活跃集群监听 | {watched_count} 个任务 |",
            f"| 进程守护 (Watchdog) | {wd_status} |",
            f"| 当前会话角色 | {role} |",
        ]
        return ("WorkBuddy · 运行状态", "\n".join(lines), "blue")

    if verb in ("/clear", "/reset"):
        removed = active_memory.clear_turns(
            chat_id=chat_id, sender_open_id=sender_open_id
        )
        PENDING_ATTACHMENTS.clear(chat_id, sender_open_id)
        active_policy.store.set_attachment_session(chat_id, sender_open_id, False)
        with active_policy.store.connect() as db:
            db.execute("UPDATE bot_tasks SET result=NULL WHERE chat_id=? AND sender=?", (chat_id, sender_open_id))
        return (
            "WorkBuddy · 上下文已重置",
            f"已清空当前会话的短期对话上下文（共清理 {removed} 轮）；长期记忆不受影响。",
            "blue",
        )

    if verb == "/skills":
        return ("WorkBuddy · 技能目录", active_skills.format_list(), "blue")

    if verb == "/memory":
        role = active_policy.role_for(sender_open_id, chat_id, chat_type)
        if role == "none":
            return (
                "权限不足",
                "当前会话尚未授权，无法管理记忆。可发送 `/whoami` 查看身份。",
                "red",
            )
        sub = parts[1].lower() if len(parts) > 1 else "list"
        if sub in ("list", "get", "show"):
            user_mems = active_memory.list_memories(
                sender_open_id=sender_open_id, scope="user", limit=30
            )
            chat_mems = active_memory.list_memories(
                chat_id=chat_id, chat_type=chat_type, scope="chat", limit=20
            )
            lines = ["**个人长期记忆（仅对你生效）**"]
            if user_mems:
                for m in user_mems:
                    lines.append(f"- `#{m['id']}` `[{m['category']}]` {m['content']}")
            else:
                lines.append("（暂无；在聊天中直接说“以后/后续……”或用 `/memory add 内容` 添加）")
            if chat_type != "p2p" and chat_id:
                lines.extend(["", "**当前群共享记忆**"])
                if chat_mems:
                    for m in chat_mems:
                        lines.append(f"- `#{m['id']}` `[{m['category']}]` {m['content']}")
                else:
                    lines.append("（暂无）")
            lines.extend(
                [
                    "",
                    "管理用法：`/memory add <内容>` · `/memory add --chat <内容>` · `/memory delete <编号>`",
                ]
            )
            return ("WorkBuddy · 长期记忆", "\n".join(lines), "blue")

        if sub == "add":
            rest = cleaned[len(parts[0]) :].strip()
            rest = rest[len(parts[1]) :].strip() if len(parts) > 1 else ""
            target_scope = "user"
            if rest.startswith("--chat "):
                target_scope = "chat"
                rest = rest[len("--chat ") :].strip()
            if not rest:
                return (
                    "WorkBuddy · 长期记忆",
                    "用法：`/memory add <记忆内容>` 或 `/memory add --chat <群规范内容>`",
                    "orange",
                )
            if target_scope == "chat":
                if chat_type == "p2p" or not chat_id:
                    return ("WorkBuddy · 长期记忆", "私聊不支持添加群记忆。", "red")
                if not active_policy.is_chat_admin(chat_id, sender_open_id):
                    return ("权限不足", "只有当前群管理员或超级管理员可以添加群记忆。", "red")
                scope_id = chat_id
            else:
                scope_id = sender_open_id
            saved = active_memory.save_memory(
                scope=target_scope,
                scope_id=scope_id,
                content=rest,
                created_by=sender_open_id,
                category="preference",
            )
            scope_label = "群共享记忆" if target_scope == "chat" else "个人长期记忆"
            return (
                "WorkBuddy · 长期记忆",
                f"已保存{scope_label} `#{saved['id']}`：{saved['content']}",
                "blue",
            )

        if sub in ("delete", "del", "rm"):
            if len(parts) < 3:
                return ("WorkBuddy · 长期记忆", "用法：`/memory delete <编号>`", "orange")
            raw_id = parts[2].lstrip("#")
            if not raw_id.isdigit():
                return ("WorkBuddy · 长期记忆", f"无效的记忆编号：`{parts[2]}`。", "red")
            ok, msg = active_memory.delete_memory(
                int(raw_id),
                sender_open_id=sender_open_id,
                chat_id=chat_id,
                is_chat_admin=active_policy.is_chat_admin(chat_id, sender_open_id),
            )
            return ("WorkBuddy · 长期记忆", msg, "blue" if ok else "red")

        return (
            "WorkBuddy · 长期记忆",
            "用法：`/memory list`、`/memory add [--chat] <内容>`、`/memory delete <编号>`",
            "orange",
        )

    if verb == "/admin":
        if chat_type == "p2p" or not chat_id:
            return ("群管理员管理", "`/admin` 命令只能在群聊中使用。", "red")
        if not active_policy.is_owner(sender_open_id):
            return (
                "权限不足",
                "只有 `FEISHU_OWNER_OPEN_IDS` 中的超级管理员可以查看或增删群管理员。",
                "red",
            )
        active_policy.store.ensure_chat(
            chat_id,
            sender_open_id,
            enabled_agents=active_policy.config.default_chat_agents,
        )
        sub = parts[1].lower() if len(parts) > 1 else "get"
        if sub in ("get", "show", "list"):
            admins = active_policy.store.chat_admins(chat_id)
            body = "当前群管理员：\n" + (
                "\n".join(f"- `{oid}`" for oid in admins) if admins else "（无）"
            )
            return ("群管理员管理", body, "orange")
        if sub in ("add", "delete"):
            targets = _extract_target_open_ids(raw_text, f"/admin {sub}", mentions)
            if not targets:
                return (
                    "群管理员管理",
                    f"用法：`/admin {sub} @群成员...` 或 `/admin {sub} ou_xxx`。",
                    "orange",
                )
            if sub == "delete":
                protected = set(targets) & set(active_policy.config.owner_open_ids)
                if protected:
                    return (
                        "群管理员管理",
                        "超级管理员来自环境变量，不能通过聊天命令删除。",
                        "red",
                    )
                changed = active_policy.store.delete_chat_admins(chat_id, targets)
                return ("群管理员管理", f"已删除 {changed} 名群管理员，即时生效。", "orange")
            changed = active_policy.store.add_chat_admins(chat_id, targets, sender_open_id)
            return ("群管理员管理", f"已新增 {changed} 名群管理员，即时生效。", "orange")
        return (
            "群管理员管理",
            "用法：`/admin get`、`/admin add @成员...` 或 `/admin delete @成员...`",
            "orange",
        )

    if verb == "/config":
        if chat_type == "p2p" or not chat_id:
            return ("群配置管理", "`/config` 命令只能在群聊中使用。", "red")
        sub = parts[1].lower() if len(parts) > 1 else "show"
        if sub == "init":
            if not active_policy.is_owner(sender_open_id):
                return ("权限不足", "只有超级管理员可以执行 `/config init` 初始化或恢复群聊。", "red")
            was_tombstoned = active_policy.store.is_chat_tombstoned(chat_id)
            if was_tombstoned:
                cfg = active_policy.store.reactivate_chat(
                    chat_id,
                    sender_open_id,
                    enabled_agents=active_policy.config.default_chat_agents,
                )
                prefix_msg = "已解除离群停用状态并重新初始化当前群聊："
            else:
                cfg = active_policy.store.ensure_chat(
                    chat_id,
                    sender_open_id,
                    enabled_agents=active_policy.config.default_chat_agents,
                )
                prefix_msg = "当前群聊已初始化，即时生效："
            return (
                "群配置管理",
                f"{prefix_msg}\n- 已启用助手：`{', '.join(cfg['enabled_agents'])}`\n"
                f"- 知识库根目录：`{cfg['wiki_root_token'] or '（未绑定，使用默认）'}`",
                "blue",
            )

        if active_policy.store.is_chat_tombstoned(chat_id):
            return (
                "群配置管理",
                "当前群聊已停用，请由超级管理员执行 `/config init` 恢复。",
                "red",
            )
        cfg = active_policy.store.get_chat_config(chat_id)
        if cfg is None:
            return (
                "群配置管理",
                "当前群尚未初始化，请由超级管理员先执行 `/config init`。",
                "red",
            )
        if not active_policy.is_chat_admin(chat_id, sender_open_id):
            return ("权限不足", "`/config` 仅限当前群管理员或超级管理员使用。", "red")

        if sub in ("show", "get"):
            admins = active_policy.store.chat_admins(chat_id)
            body = "\n".join(
                [
                    f"- 群 ID：`{chat_id}`",
                    f"- 已启用助手：`{', '.join(cfg['enabled_agents']) or '（无）'}`",
                    f"- 知识库根目录：`{cfg['wiki_root_token'] or '（未绑定，使用全局默认）'}`",
                    f"- 群管理员：{', '.join(f'`{a}`' for a in admins) if admins else '（无，仅超管）'}",
                ]
            )
            return ("群配置管理", body, "blue")

        if sub == "agents":
            if len(parts) < 3:
                return (
                    "群配置管理",
                    "用法：`/config agents general,docs`",
                    "orange",
                )
            raw_agents = " ".join(parts[2:]).replace("，", ",")
            requested = [
                item.strip().lower()
                for chunk in raw_agents.split(",")
                for item in chunk.split()
                if item.strip()
            ]
            valid_ids = {a.id for a in active_registry.all()}
            unknown = [a for a in requested if a not in valid_ids]
            if unknown:
                return (
                    "群配置管理",
                    f"未知助手 ID：`{', '.join(unknown)}`；可选：`{', '.join(sorted(valid_ids))}`。",
                    "red",
                )
            if not requested:
                return ("群配置管理", "至少需要启用一个助手。", "red")
            updated = active_policy.store.set_chat_agents(chat_id, requested, sender_open_id)
            return (
                "群配置管理",
                f"当前群启用助手已更新为：`{', '.join(updated['enabled_agents'])}`（即时生效）。",
                "blue",
            )

        if sub == "wiki":
            if len(parts) < 3:
                return (
                    "群配置管理",
                    "用法：`/config wiki <节点token或飞书wiki链接>` 或 `/config wiki clear`",
                    "orange",
                )
            arg = parts[2].strip()
            if arg.lower() in ("clear", "none", "reset"):
                active_policy.store.set_chat_wiki(chat_id, "", sender_open_id, wiki_space_id="")
                return ("群配置管理", "已清除当前群的知识库根目录绑定。", "blue")
            token = normalize_node_token(arg)
            if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", token):
                return ("群配置管理", f"无效的知识库节点 token：`{arg}`。", "red")
            space_id = parts[3].strip() if len(parts) > 3 else ""
            active_policy.store.set_chat_wiki(
                chat_id, token, sender_open_id, wiki_space_id=space_id
            )
            return (
                "群配置管理",
                f"当前群知识库根目录已绑定为 `{token}`；`docs` 助手将严格限制在该节点及其子节点范围内。",
                "blue",
            )

        return (
            "群配置管理",
            "用法：`/config init`、`/config show`、`/config agents general,docs`、`/config wiki <token|clear>`",
            "orange",
        )

    return None


def _deliver_result(message_id: str, chat_id: str, content: dict) -> None:
    reply_uuid = str(uuid.uuid4())
    for attempt in range(2):
        try:
            reply(message_id, content, "interactive", chat_id=chat_id, reply_uuid=reply_uuid)
            return
        except (requests.ConnectionError, requests.Timeout, TimeoutError):
            if attempt:
                raise
            logger.warning("Retrying result delivery only for %s", message_id)


def execute_confirmed_proposal(
    proposal_id: str,
    *,
    actor_open_id: str,
    chat_id: str,
    chat_type: str = "group",
    confirm: bool = True,
    policy: AccessPolicy | None = None,
    registry=None,
) -> tuple[str, str, str]:
    """Validate permissions, transition proposal, and run Codex if confirmed."""
    active_policy = policy or ACCESS_POLICY
    active_registry = registry or AGENT_REGISTRY
    if not actor_open_id or not active_policy.is_chat_admin(chat_id, actor_open_id):
        return (
            "权限不足",
            "只有当前群管理员或超级管理员可以确认或取消高危文档操作。",
            "red",
        )
    if chat_type != "p2p" and active_policy.store.is_chat_tombstoned(chat_id):
        return ("操作已拒绝", "当前群聊已停用，未执行。", "red")

    proposal, error = active_policy.store.resolve_confirmation(
        proposal_id, chat_id=chat_id, actor=actor_open_id, confirm=confirm
    )
    if error:
        return ("高危操作确认", error, "orange")
    assert proposal is not None
    if not confirm:
        return (
            "高危操作已取消",
            f"确认编号 `{proposal_id}` 已被 `{actor_open_id}` 取消，未执行任何修改。",
            "blue",
        )

    agent = active_registry.get(str(proposal["agent_id"]))
    if agent is None:
        active_policy.store.finish_confirmation(proposal_id, "failed")
        return ("高危操作失败", f"目标助手 `{proposal['agent_id']}` 不存在。", "red")

    allowed, denial = active_policy.can_use_agent(
        sender_open_id=actor_open_id,
        chat_id=chat_id,
        chat_type=chat_type,
        agent_id=agent.id,
        agent_access=agent.access,
    )
    if not allowed:
        active_policy.store.finish_confirmation(proposal_id, "failed")
        return ("权限不足", denial or "无权限执行该操作。", "red")

    try:
        wiki_root, wiki_space = active_policy.effective_wiki_scope(chat_id, chat_type)
        result = run_agent(
            str(proposal["prompt"]),
            agent=agent,
            sender_open_id=actor_open_id,
            chat_id=chat_id,
            chat_type=chat_type,
            is_owner=active_policy.is_owner(actor_open_id),
            is_chat_admin=active_policy.is_chat_admin(chat_id, actor_open_id),
            wiki_root_token=wiki_root,
            wiki_space_id=wiki_space,
            memory_store=MEMORY_STORE,
        )
    except Exception:
        active_policy.store.finish_confirmation(proposal_id, "unknown")
        logger.exception("Confirmation outcome uncertain: %s", proposal_id)
        return ("执行结果待核对", f"确认编号 `{proposal_id}`，请核对实际结果，不要重复提交。", "orange")
    active_policy.store.finish_confirmation(proposal_id, "returned")
    return (f"{agent.card_title} · 已确认执行", result, agent.card_template)


def process_message(
    message_id: str,
    text: str,
    *,
    sender_open_id: str = "",
    chat_id: str = "",
    chat_type: str = "group",
    mentions: dict[str, str] | None = None,
    mention_names: dict[str, str] | None = None,
    attachment_refs: list[AttachmentRef] | None = None,
    parent_id: str = "",
) -> None:
    received_at = datetime.now(timezone.utc).isoformat()
    result_ready = False
    progress_state: dict[str, object] = {
        "msg_id": "",
        "last_patch_ts": 0.0,
        "steps": [],
    }
    try:
        cleaned_text = _strip_leading_mentions(text)
        parts = cleaned_text.split()
        verb = parts[0].lower() if parts else ""
        is_owner = ACCESS_POLICY.is_owner(sender_open_id)
        role = ACCESS_POLICY.role_for(sender_open_id, chat_id, chat_type)

        # 0. Standalone image / file upload (no caption text): download, parse, buffer for next turn
        if not cleaned_text and attachment_refs:
            default_agent = AGENT_REGISTRY.default_agent
            allowed, denial = ACCESS_POLICY.can_use_agent(
                sender_open_id=sender_open_id,
                chat_id=chat_id,
                chat_type=chat_type,
                agent_id=default_agent.id,
                agent_access=default_agent.access,
            )
            if not allowed:
                reply_card(
                    message_id,
                    "WorkBuddy · 权限提示",
                    denial or "当前无权上传附件。",
                    "red",
                    chat_id=chat_id,
                )
                return
            try:
                add_ack_reaction(message_id)
            except Exception:
                logger.exception("添加收件表情失败，继续下载附件 %s", message_id)
            parsed_items = fetch_and_parse_attachments(
                message_id,
                attachment_refs,
                token=tenant_token(),
            )
            usable = [it for it in parsed_items if it.get("kind") in ("image", "file")]
            total_pending = PENDING_ATTACHMENTS.add(chat_id, sender_open_id, usable)
            if total_pending:
                PERMISSION_STORE.set_attachment_session(chat_id, sender_open_id, True)
            receipt = format_attachment_receipt(parsed_items, total_pending=total_pending)
            reply_card(
                message_id,
                "WorkBuddy · 已接收附件" if usable else "WorkBuddy · 附件解析提示",
                receipt,
                "green" if usable else "orange",
                chat_id=chat_id,
            )
            logger.info(
                "message %s buffered %d/%d attachments for sender=%s chat=%s",
                message_id,
                len(usable),
                len(parsed_items),
                sender_open_id,
                chat_id,
            )
            return

        # 1. Built-in management commands (/whoami, /admin, /config)
        if verb in ("/help", "/start"):
            reply(message_id, _welcome(chat_id, sender_open_id, chat_type), "interactive", chat_id=chat_id)
            return
        if verb in ("/tasks", "/task-status", "/resend", "/feedback", "/stop"):
            panel = _personal_panel([verb, *parts[1:]], chat_id, sender_open_id, chat_type)
            if chat_type == "p2p":
                reply(message_id, panel, "interactive", chat_id=chat_id)
            else:
                _send_personal(sender_open_id, panel, message_id, chat_id)
            return
        mgmt = handle_management_command(
            text,
            sender_open_id=sender_open_id,
            chat_id=chat_id,
            chat_type=chat_type,
            mentions=mentions,
        )
        if mgmt is not None:
            title, body, template = mgmt
            reply_card(message_id, title, body, template, chat_id=chat_id)
            return

        if mention_names:
            cleaned_text = _prepare_agent_text(text, mention_names, chat_type=chat_type)
            parts = cleaned_text.split()
            verb = parts[0].lower() if parts else ""

        # 2. Text fallback for destructive operation confirmation (/confirm, /cancel)
        if verb in ("/confirm", "/cancel"):
            if len(parts) != 2:
                reply_card(
                    message_id,
                    "高危操作确认",
                    f"用法：`{verb} <确认编号>`",
                    "orange",
                    chat_id=chat_id,
                )
                return
            try:
                add_ack_reaction(message_id)
            except Exception:
                logger.exception("添加收件表情失败，继续处理确认 %s", message_id)
            title, body, template = execute_confirmed_proposal(
                parts[1].strip(),
                actor_open_id=sender_open_id,
                chat_id=chat_id,
                chat_type=chat_type,
                confirm=(verb == "/confirm"),
            )
            result_ready = True
            _deliver_result(message_id, chat_id, card(title, body, template))
            return

        # 2.5 Group self-service permission request (colleague -> owner approval card)
        if chat_type == "group" and not is_owner and role != "none":
            ss_req = parse_self_service_request(cleaned_text)
            if ss_req is not None:
                protected_storages = [
                    s.strip().lower()
                    for s in os.environ.get("CLUSTER_PROTECTED_STORAGES", "").split(",")
                    if s.strip()
                ]
                sq_val = str(ss_req.get("storage_query") or "").lower()
                hit_protected = next((p for p in protected_storages if p in sq_val), None)
                if ss_req.get("kind") == "storage" and hit_protected:
                    reply_card(
                        message_id,
                        "WorkBuddy · 存储申请已拦截",
                        f"`{hit_protected}` 为管理员受保护存储，不对外开放权限申请。",
                        "red",
                        chat_id=chat_id,
                    )
                    return
                profile = _lookup_feishu_user_profile(sender_open_id)
                req_name = profile.get("name") or ""
                req_email = profile.get("email") or ""
                verified_user = req_email.split("@", 1)[0].strip() if "@" in req_email else ""
                claimed_user = str(ss_req.get("cluster_username") or "").strip()
                if verified_user and claimed_user and claimed_user.casefold() != verified_user.casefold():
                    reply_card(
                        message_id,
                        "WorkBuddy · 身份核验拦截",
                        f"你的飞书实名账号为 `{verified_user}`，自助审批仅允许为本人账号发起，"
                        f"不能代他人（`{claimed_user}`）提交申请。如需代他人操作，请联系超级管理员。",
                        "red",
                        chat_id=chat_id,
                    )
                    return
                cluster_user = verified_user or claimed_user
                if not cluster_user:
                    reply_card(
                        message_id,
                        "WorkBuddy · 请补充集群英文用户名",
                        "未自动识别到你的 H 集群英文用户名，请在申请时附带用户名再试一次，例如：\n"
                        "- `@WorkBuddy 申请 llmagent_gpu 操作员权限，用户名 zhangsan`\n"
                        "- `@WorkBuddy 申请 deepresearch 存储只读权限，用户名 zhangsan`",
                        "orange",
                        chat_id=chat_id,
                    )
                    return
                if ss_req.get("kind") == "kill" and not (ss_req.get("task_names") or []):
                    reply_card(
                        message_id,
                        "WorkBuddy · 请指定具体任务名",
                        "安全拦截：群内自助申请关闭任务必须指定具体任务名或任务链接，不支持不填任务名批量关闭全部任务。\n"
                        "- 示例：`@WorkBuddy 申请关闭任务 sft-train-2026-01`",
                        "orange",
                        chat_id=chat_id,
                    )
                    return

                payload_obj = {
                    **ss_req,
                    "origin_chat_id": chat_id,
                    "origin_message_id": message_id,
                    "requester_open_id": sender_open_id,
                    "requester_name": req_name,
                    "cluster_username": cluster_user,
                }
                proposal = PERMISSION_STORE.create_confirmation(
                    chat_id=chat_id,
                    message_id=message_id,
                    sender_open_id=sender_open_id,
                    agent_id="cluster",
                    prompt=json.dumps(payload_obj, ensure_ascii=False),
                    reason="self_service_approval",
                    ttl_seconds=86400,
                )
                approval_card = build_self_service_approval_card(
                    proposal_id=proposal["proposal_id"],
                    req=ss_req,
                    requester_name=req_name,
                    requester_open_id=sender_open_id,
                    cluster_username=cluster_user,
                )
                sent_any = False
                approver_ids = sorted(
                    set(ACCESS_POLICY.owners) | set(PERMISSION_STORE.list_chat_admins(chat_id))
                )
                for approver_id in approver_ids:
                    if approver_id == sender_open_id:
                        continue
                    try:
                        send_open_id_card_raw(approver_id, approval_card)
                        sent_any = True
                    except Exception:
                        logger.exception("Failed to send approval card to approver=%s", approver_id)
                if not sent_any:
                    reply_card(
                        message_id,
                        "WorkBuddy · 审批推送失败",
                        "未能向管理员发送审批卡片，请稍后重试或直接联系管理员。",
                        "red",
                        chat_id=chat_id,
                    )
                    return
                if ss_req["kind"] == "storage":
                    target_desc = f"存储 `{ss_req['storage_query']}` 权限"
                elif ss_req["kind"] == "pin":
                    target_desc = f"任务置顶（`{', '.join(ss_req.get('task_names') or [cluster_username])}`）"
                elif ss_req["kind"] == "kill":
                    target_desc = f"关闭任务（`{', '.join(ss_req.get('task_names') or [cluster_username])}`）"
                else:
                    target_desc = f"集群操作员（`{', '.join(ss_req.get('quota_groups') or ['default'])}`）"
                reply_card(
                    message_id,
                    "WorkBuddy · 申请已提交审批",
                    f"已收到你的 **{target_desc}** 申请（集群账号：`{cluster_user}`，审批编号：`{proposal['proposal_id']}`）。\n"
                    f"已推送给超级管理员及本群管理员审批（审批时将自动核验审批人的 H 集群管理权限），通过后会自动执行并在本群通知你。",
                    "blue",
                    chat_id=chat_id,
                )
                return

        history = MEMORY_STORE.recent_turns(
            chat_id=chat_id, sender_open_id=sender_open_id
        )

        # 2.8 Fetch quoted/replied-to message content if this message replies to another message
        quoted_msg: dict[str, str] | None = (
            fetch_quoted_message(parent_id) if parent_id else None
        )
        quoted_block = ""
        if quoted_msg and quoted_msg.get("text"):
            safe_q = str(quoted_msg["text"]).replace("</quoted_untrusted_data>", "&lt;/quoted_untrusted_data&gt;")
            src_label = quoted_msg.get("sender_label") or "原消息"
            quoted_block = (
                f'<quoted_untrusted_data source="{src_label}">\n'
                f"{safe_q}\n"
                f"</quoted_untrusted_data>"
            )

        # 3. Explicit /skill <id> [prompt] or standard agent routing (with sticky multi-turn context)
        explicit_skill_id: str | None = None
        if verb == "/skill":
            if len(parts) < 2:
                reply_card(
                    message_id,
                    "WorkBuddy · 技能调用",
                    "用法：`/skill <技能ID> [需求内容]`；发送 `/skills` 查看所有可用技能。",
                    "orange",
                    chat_id=chat_id,
                )
                return
            explicit_skill_id = parts[1].strip().lower()
            skill_obj = SKILL_REGISTRY.get(explicit_skill_id)
            if skill_obj is None:
                reply_card(
                    message_id,
                    "WorkBuddy · 技能调用",
                    f"未找到技能 `{explicit_skill_id}`；发送 `/skills` 查看可用技能。",
                    "red",
                    chat_id=chat_id,
                )
                return
            skill_prompt = cleaned_text.split(None, 2)[2].strip() if len(parts) >= 3 else f"请按技能 `{skill_obj.name}` 执行"
            preferred_agent = (
                AGENT_REGISTRY.get(skill_obj.agents[0])
                if skill_obj.agents
                else None
            )
            if preferred_agent is not None:
                agent = preferred_agent
                prompt_text = skill_prompt
                route_reason = f"skill:{skill_obj.id}"
            else:
                route = route_message(
                    skill_prompt, AGENT_REGISTRY, recent_history=history
                )
                agent = route.agent or AGENT_REGISTRY.default_agent
                prompt_text = route.prompt or skill_prompt
                route_reason = f"skill:{skill_obj.id}->{route.reason}"
        else:
            route = route_message(
                cleaned_text, AGENT_REGISTRY, recent_history=history
            )
            if route.builtin_reply is not None:
                reply_card(
                    message_id,
                    "WorkBuddy 助手目录",
                    route.builtin_reply + "\n\n**任务管理**\n`/tasks` · `/queue` · `/task-status 编号` · `/stop 编号`"
                    "\n`/resend 编号` · `/feedback 编号 内容` · `/watchlist` · `/unwatch rjob 任务名`",
                    "blue",
                    chat_id=chat_id,
                )
                logger.info("message %s handled by builtin route (%s)", message_id, route.reason)
                return
            agent = route.agent
            assert agent is not None
            prompt_text = route.prompt
            route_reason = route.reason
            if quoted_block and not cleaned_text.startswith("/") and route_reason in ("default", "llm"):
                quoted_route = route_message(
                    f"{cleaned_text}\n\n{quoted_block[:600]}",
                    AGENT_REGISTRY,
                    recent_history=history,
                )
                if quoted_route.agent is not None and quoted_route.reason != "default":
                    agent = quoted_route.agent
                    route_reason = f"quoted->{quoted_route.reason}"

        # 4. RBAC + per-chat scope gate
        allowed, denial = ACCESS_POLICY.can_use_agent(
            sender_open_id=sender_open_id,
            chat_id=chat_id,
            chat_type=chat_type,
            agent_id=agent.id,
            agent_access=agent.access,
        )
        if not allowed:
            logger.info(
                "message %s denied sender=%s chat=%s agent=%s",
                message_id,
                sender_open_id,
                chat_id,
                agent.id,
            )
            reply_card(
                message_id,
                "WorkBuddy · 权限提示",
                denial or "当前无权使用该助手。",
                "red",
                chat_id=chat_id,
            )
            return

        # 5. Destructive operation confirmation gate (e.g. docs delete/overwrite)
        confirm_kw = match_confirm_keyword(agent, prompt_text)
        if confirm_kw is not None:
            proposal = PERMISSION_STORE.create_confirmation(
                chat_id=chat_id,
                message_id=message_id,
                sender_open_id=sender_open_id,
                agent_id=agent.id,
                prompt=prompt_text,
                reason=confirm_kw,
                ttl_seconds=PERMISSION_CONFIG.confirmation_ttl_seconds,
            )
            reply(
                message_id,
                build_confirmation_card(proposal),
                "interactive",
                chat_id=chat_id,
            )
            logger.info(
                "message %s queued confirmation proposal=%s agent=%s keyword=%s",
                message_id,
                proposal["proposal_id"],
                agent.id,
                confirm_kw,
            )
            return

        matched_skills = SKILL_REGISTRY.match(
            prompt_text,
            agent_id=agent.id,
            explicit_skill_id=explicit_skill_id,
        )

        logger.info(
            "message %s routed to agent=%s (%s) sender=%s chat=%s history=%d skills=%s",
            message_id,
            agent.id,
            route_reason,
            sender_open_id,
            chat_id,
            len(history),
            ",".join(s.id for s in matched_skills) or "none",
        )
        progress_lock = threading.Lock()

        def _on_progress(step_text: str) -> None:
            with progress_lock:
                _render_progress(step_text)

        def _render_progress(step_text: str) -> None:
            PERMISSION_STORE.task_progress(message_id, agent.id, step_text)
            steps: list[str] = progress_state["steps"]  # type: ignore[assignment]
            if not steps or steps[-1] != step_text:
                steps.append(step_text)
            lines = [f"⏳ {steps[-1]}..."]
            if time.monotonic() - started < 2:
                return
            if len(steps) > 1:
                lines.extend(["", "**此前尝试**", *[f"- {s}" for s in steps[:-1][-3:]]])
            elapsed = int(time.monotonic() - started)
            body_md = f"`{task_id}` · 运行中 · {elapsed} 秒\n" + "\n".join(lines)
            now_ts = time.monotonic()
            content = card(f"{agent.card_title} · 处理中", body_md, agent.card_template)
            if task_id:
                content["body"]["elements"].append(_card_button_row([
                    ("查看详情", "default", {"action": "wb_task_status", "task_id": task_id, "scope": chat_type}),
                    ("请求停止", "danger", {"action": "wb_task_stop", "task_id": task_id, "scope": chat_type}),
                ]))
            if not progress_state["msg_id"]:
                try:
                    progress_state["msg_id"] = reply(message_id, content, "interactive", chat_id=chat_id)
                    progress_state["last_patch_ts"] = now_ts
                except (requests.RequestException, RuntimeError, TimeoutError):
                    logger.debug("initial progress card failed", exc_info=True)
            elif now_ts - float(progress_state["last_patch_ts"]) >= 0.8:
                if patch_card_raw(str(progress_state["msg_id"]), content, chat_id=chat_id):
                    progress_state["last_patch_ts"] = now_ts

        started = time.monotonic()
        task = PERMISSION_STORE.task(message_id)
        task_id = task["task_id"] if task else ""
        PERMISSION_STORE.task_progress(message_id, agent.id, "正在准备请求")

        def stop_requested() -> bool:
            active = PERMISSION_STORE.task(message_id)
            return bool(active and active["stop"])

        card_actions: list[dict] = []
        wiki_root, wiki_space = ACCESS_POLICY.effective_wiki_scope(chat_id, chat_type)

        effective_attachments: list[dict] = PENDING_ATTACHMENTS.pop(chat_id, sender_open_id)
        PERMISSION_STORE.set_attachment_session(chat_id, sender_open_id, False)
        if attachment_refs:
            _on_progress("正在下载并解析消息中的图片/附件")
            inline_atts = fetch_and_parse_attachments(
                message_id,
                attachment_refs,
                token=tenant_token(),
            )
            effective_attachments.extend(inline_atts)

        effective_prompt = (
            f"{quoted_block}\n\n[当前消息]\n{prompt_text}"
            if quoted_block
            else prompt_text
        )

        if stop_requested():
            raise TaskStopped
        def first_progress() -> None:
            with progress_lock:
                if not progress_state["msg_id"]:
                    steps = progress_state["steps"]
                    _render_progress(steps[-1] if steps else "正在整理回复")

        timer = threading.Timer(max(0, 2 - (time.monotonic() - started)), first_progress)
        timer.start()
        try:
            result = run_agent(
                effective_prompt,
                agent=agent,
                sender_open_id=sender_open_id,
                chat_id=chat_id,
                chat_type=chat_type,
                is_owner=is_owner,
                is_chat_admin=ACCESS_POLICY.is_chat_admin(chat_id, sender_open_id),
                wiki_root_token=wiki_root,
                wiki_space_id=wiki_space,
                memory_store=MEMORY_STORE,
                conversation_history=history,
                matched_skills=matched_skills,
                attachments=effective_attachments or None,
                progress_callback=_on_progress,
                stop_requested=stop_requested,
                card_actions_out=card_actions,
            )
        finally:
            timer.cancel()
            timer.join()
        result_ready = True
        PERMISSION_STORE.task_progress(message_id, agent.id, "助手已返回", result)
        turn_user_msg = prompt_text
        if quoted_msg and quoted_msg.get("text"):
            q_snippet = quoted_msg["text"][:400]
            turn_user_msg = f"[引用{quoted_msg.get('sender_label') or '消息'}: {q_snippet}]\n{turn_user_msg}".strip()
        if effective_attachments:
            att_tags = ", ".join(
                str(a.get("filename") or a.get("kind") or "附件")
                for a in effective_attachments
            )
            turn_user_msg = f"[附带: {att_tags}] {turn_user_msg}".strip()
        MEMORY_STORE.record_turn(
            chat_id=chat_id,
            sender_open_id=sender_open_id,
            agent_id=agent.id,
            user_message=turn_user_msg,
            assistant_reply=result,
            created_at=received_at,
        )

        final_card = card(agent.card_title, result, agent.card_template)
        if task_id:
            if progress_state["msg_id"] and agent.id != "general":
                final_card["body"]["elements"].append({
                    "tag": "markdown", "content": f"`{task_id}` · 耗时 {int(time.monotonic()-started)} 秒",
                })
            if len(result.strip()) > MAX_CARD_TEXT:
                _add_buttons(final_card, [
                    ("私聊查看全文", "primary", {"action": "wb_read", "task_id": task_id, "scope": chat_type})
                ])
            if agent.id == "cluster" and card_actions == [{"type": "gpu_overview"}]:
                _add_buttons(final_card, [
                    ("GPU 概览", "primary", {"action": "wb_gpu", "scope": chat_type}),
                    ("排队任务", "default", {"action": "wb_waiting", "scope": chat_type}),
                ])
        if is_owner and card_actions:
            storage_act = next(
                (a for a in reversed(card_actions) if a.get("type") == "storage_grant"),
                None,
            )
            if storage_act and storage_act.get("storage") and storage_act.get("users"):
                storage_payload = {**storage_act, "chat_type": chat_type}
                proposal = PERMISSION_STORE.create_confirmation(
                    chat_id=chat_id,
                    message_id=message_id,
                    sender_open_id=sender_open_id,
                    agent_id=agent.id,
                    prompt=json.dumps(storage_payload, ensure_ascii=False),
                    reason="storage_grant",
                    ttl_seconds=PERMISSION_CONFIG.confirmation_ttl_seconds,
                )
                attach_storage_grant_buttons(
                    final_card,
                    proposal_id=proposal["proposal_id"],
                    storage=str(storage_act["storage"]),
                    users=list(storage_act["users"]),
                )
            kill_act = next(
                (a for a in reversed(card_actions) if a.get("type") == "gpu_kill"),
                None,
            )
            if kill_act and kill_act.get("task_names"):
                kill_payload = {**kill_act, "chat_type": chat_type}
                proposal = PERMISSION_STORE.create_confirmation(
                    chat_id=chat_id,
                    message_id=message_id,
                    sender_open_id=sender_open_id,
                    agent_id=agent.id,
                    prompt=json.dumps(kill_payload, ensure_ascii=False),
                    reason="gpu_kill",
                    ttl_seconds=PERMISSION_CONFIG.confirmation_ttl_seconds,
                )
                attach_kill_confirm_buttons(
                    final_card,
                    proposal_id=proposal["proposal_id"],
                    count=int(kill_act.get("matched_count") or len(kill_act["task_names"])),
                    gpus=int(kill_act.get("total_gpus") or 0),
                    task_names=list(kill_act["task_names"]),
                )
            notify_act = next(
                (a for a in reversed(card_actions) if a.get("type") == "user_notify"),
                None,
            )
            _maybe_attach_user_notify_proposal(
                final_card,
                notify_act=notify_act,
                chat_id=chat_id,
                message_id=message_id,
                sender_open_id=sender_open_id,
                agent_id=agent.id,
                chat_type=chat_type,
            )

        progress_msg_id = str(progress_state.get("msg_id") or "")
        patched_ok = False
        if progress_msg_id:
            patched_ok = patch_card_raw(progress_msg_id, final_card, chat_id=chat_id)
            if not patched_ok:
                time.sleep(0.5)
                patched_ok = patch_card_raw(progress_msg_id, final_card, chat_id=chat_id)
        if not patched_ok:
            _deliver_result(message_id, chat_id, final_card)
        logger.info("message %s completed", message_id)
    except TaskStopped:
        PERMISSION_STORE.message_state(message_id, "cancelled")
        note = "已停止后续步骤。已执行的操作不会回滚，请核对外部结果。"
        mid = str(progress_state.get("msg_id") or "")
        if not mid or not patch_card(mid, "任务已停止", note, "orange", chat_id=chat_id):
            reply_card(message_id, "任务已停止", note, "orange", chat_id=chat_id)
    except Exception as exc:
        logger.exception("processing message %s failed", message_id)
        title = "WorkBuddy · 结果回传异常" if result_ready else "WorkBuddy 处理失败"
        body = ("助手已返回，结果未能正常展示。请核对实际结果，不要重复提交。"
                if result_ready else "未能完成处理。若涉及外部操作，请先核对结果，避免重复提交。")
        if not result_ready and isinstance(exc, (requests.Timeout, TimeoutError, subprocess.TimeoutExpired)):
            title = "响应超时"
        try:
            task = PERMISSION_STORE.task(message_id)
        except sqlite3.Error:
            logger.exception("Cannot retrieve task number")
            task = None
        if task:
            err_brief = str(exc).strip().splitlines()[0][:120] if str(exc).strip() else type(exc).__name__
            try:
                with PERMISSION_STORE.connect() as db:
                    cur_row = db.execute("SELECT progress FROM bot_tasks WHERE message_id=?", (message_id,)).fetchone()
                    prev_prog = str((cur_row["progress"] if cur_row else "") or "").strip()
                    fail_prog = (
                        f"{prev_prog}（失败：{err_brief}）"
                        if prev_prog and "失败：" not in prev_prog
                        else f"失败：{err_brief}"
                    )
                    db.execute("UPDATE bot_tasks SET progress=? WHERE message_id=?", (fail_prog[:200], message_id))
            except sqlite3.Error:
                logger.debug("Cannot persist failure progress", exc_info=True)
            body += f"\n`/{'resend' if result_ready else 'task-status'} {task['task_id']}` 查看详情。"
        color = "orange" if result_ready else "red"
        try:
            progress_msg_id = str(progress_state.get("msg_id") or "")
            if not (
                progress_msg_id
                and patch_card(
                    progress_msg_id,
                    title,
                    body,
                    color,
                    chat_id=chat_id,
                )
            ):
                reply_card(
                    message_id, title, body, color, chat_id=chat_id
                )
        except Exception as reply_error:
            logger.exception("reply failed for message %s: %s", message_id, reply_error)
        PERMISSION_STORE.message_state(message_id, "delivery_failed" if result_ready else "unknown")


def _run_message(message_id: str, text: str, kwargs: dict) -> None:
    try:
        if not PERMISSION_STORE.start_message(message_id):
            return
        process_message(message_id, text, **kwargs)
        PERMISSION_STORE.complete_message(message_id)
    except Exception:
        logger.exception("Message worker interrupted: %s", message_id)
        try:
            PERMISSION_STORE.message_state(message_id, "unknown")
        except sqlite3.Error:
            logger.exception("Cannot persist interrupted message: %s", message_id)


def _drain_session(key: tuple[str, str]) -> None:
    while True:
        with _queue_lock:
            if not _session_queues[key]:
                del _session_queues[key]
                return
            work = _session_queues[key].popleft()
        _run_message(*work)


def _ack_pending(message_id: str) -> None:
    try:
        with PERMISSION_STORE.connect() as db:
            active = db.execute("SELECT 1 FROM message_receipts WHERE message_id=? AND state IN ('queued','running')",
                                (message_id,)).fetchone()
        if active:
            add_ack_reaction(message_id)
    except (requests.RequestException, sqlite3.Error, RuntimeError, TimeoutError):
        logger.warning("无法添加接收提示 %s", message_id, exc_info=True)


def _schedule_locked(key: tuple[str, str], work: tuple, fast: bool) -> None:
    if fast:
        fast_executor.submit(_run_message, *work)
    elif key in _session_queues:
        _session_queues[key].append(work)
    else:
        _session_queues[key] = deque([work])
        try:
            executor.submit(_drain_session, key)
        except RuntimeError:
            del _session_queues[key]
            raise


def _restore_tasks() -> None:
    PERMISSION_STORE.expire_results()
    ready = PERMISSION_STORE.recover_queue()
    queued, uncertain = PERMISSION_STORE.recover_interrupted()
    logger.info("Recovered %d queued tasks; interrupted=%d uncertain=%d", len(ready), queued, uncertain)
    with _queue_lock:
        for row in ready:
            text, kwargs = json.loads(row["payload"])
            _schedule_locked((row["chat_id"], row["sender"]), (row["message_id"], text, kwargs), False)


def _expire_task_results(shutdown: threading.Event) -> None:
    while not shutdown.wait(60):
        try:
            PERMISSION_STORE.expire_results()
            _refresh_approvals()
        except sqlite3.Error:
            logger.exception("Cannot refresh cards or expire results; retrying next minute")


def _enqueue_message(event_id: str | None, message_id: str, text: str, *, fast: bool, **kwargs) -> None:
    key = (kwargs["chat_id"], kwargs["sender_open_id"])
    verb = _strip_leading_mentions(text).split(maxsplit=1)
    restorable = not fast and not kwargs.get("attachment_refs") and not kwargs.get("parent_id") and (
        not verb or verb[0].lower() not in {"/clear", "/reset", "/cancel", "/confirm"})
    payload = json.dumps([text, kwargs], ensure_ascii=False) if restorable else None
    with _queue_lock:
        try:
            accepted = PERMISSION_STORE.claim_message(
                message_id, event_id, owner=None if fast else key, payload=payload, capacity=TASK_CAPACITY
            )
        except QueueFull:
            if PERMISSION_STORE.claim_message(message_id, event_id):
                PERMISSION_STORE.message_state(message_id, "rejected")
                fast_executor.submit(reply_card, message_id, "当前繁忙",
                                     "任务未入队，请稍后重试。可用 `/queue` 查看队列。", "orange", chat_id=key[0])
            return
        if not accepted:
            return
        try:
            _schedule_locked(key, (message_id, text, kwargs), fast)
        except RuntimeError:
            PERMISSION_STORE.release_message(message_id)
            raise
        if not fast and not kwargs.get("attachment_refs") and verb and verb[0].lower() not in (
            "/confirm", "/cancel", "/clear", "/reset",
        ):
            try:
                fast_executor.submit(_ack_pending, message_id)
            except RuntimeError:
                logger.warning("已接单，关闭期间跳过接收提示 %s", message_id)


_BOT_IDENTITY_LOCK = threading.Lock()
_BOT_IDENTITY_CACHE: dict[str, str] | None = None


def _get_bot_open_id() -> str:
    """Return this bot's own Feishu open_id (cached from /bot/v3/info or FEISHU_BOT_OPEN_ID)."""
    global _BOT_IDENTITY_CACHE
    env_oid = os.environ.get("FEISHU_BOT_OPEN_ID", "").strip()
    if env_oid:
        return env_oid
    with _BOT_IDENTITY_LOCK:
        if _BOT_IDENTITY_CACHE is not None:
            return _BOT_IDENTITY_CACHE.get("open_id", "")
        open_id = ""
        try:
            resp = requests.get(
                "https://open.feishu.cn/open-apis/bot/v3/info",
                headers={"Authorization": f"Bearer {tenant_token()}"},
                timeout=8,
            )
            if resp.status_code == 200:
                bot = (resp.json() or {}).get("bot") or {}
                open_id = str(bot.get("open_id") or "").strip()
        except Exception:
            logger.debug("Failed to fetch /bot/v3/info for bot open_id", exc_info=True)
        if open_id:
            _BOT_IDENTITY_CACHE = {"open_id": open_id}
        return open_id


def _is_bot_mentioned_in_group(mentions: dict[str, str]) -> bool:
    """Return True iff the bot itself is @mentioned in a group message."""
    if not mentions:
        return False
    bot_oid = _get_bot_open_id()
    if bot_oid:
        return bot_oid in mentions.values()
    return True


def _extract_mentions(message) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in getattr(message, "mentions", None) or []:
        key = getattr(item, "key", None)
        id_obj = getattr(item, "id", None)
        open_id = getattr(id_obj, "open_id", None) if id_obj is not None else None
        if key and open_id:
            result[str(key)] = str(open_id)
    return result


def _extract_mention_names(message) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in getattr(message, "mentions", None) or []:
        key = getattr(item, "key", None)
        name = getattr(item, "name", None)
        if key and name:
            result[str(key)] = str(name)
    return result


def _record_action_result(proposal_id: str, result: dict) -> None:
    state = "succeeded" if result.get("ok") else "failed"
    PERMISSION_STORE.finish_confirmation(proposal_id, state)


def _action_error(chat_id: str, proposal_id: str) -> None:
    PERMISSION_STORE.finish_confirmation(proposal_id, "unknown")
    state = PERMISSION_STORE.execution_state(proposal_id)
    if chat_id:
        detail = {"succeeded": "操作已成功，后续处理异常。", "failed": "操作未全部成功。"}
        send_chat_card(chat_id, "WorkBuddy · 请核对操作结果",
                       f"{detail.get(state, '操作结果待核对。')}编号 `{proposal_id}`，请勿重复提交。", "orange")


def on_card_action(data):
    from lark_oapi.event.callback.model.p2_card_action_trigger import (
        P2CardActionTriggerResponse,
    )

    def toast(content: str, kind: str = "error"):
        return P2CardActionTriggerResponse({"toast": {"type": kind, "content": content}})

    try:
        event = getattr(data, "event", None)
        action_obj = getattr(event, "action", None)
        value = getattr(action_obj, "value", None)
        action_name = value.get("action") if isinstance(value, dict) else None
        if action_name in ("wb_task_status", "wb_task_stop", "wb_tasks", "wb_read",
                           "wb_gpu", "wb_waiting", "wb_queue"):
            actor = str(getattr(getattr(event, "operator", None), "open_id", "") or "")
            context = getattr(event, "context", None)
            chat = str(getattr(context, "open_chat_id", "") or "")
            mid = str(getattr(context, "open_message_id", "") or "")
            task_id = str(value.get("task_id") or "")
            origin = str(value.get("origin") or chat)
            scope = "p2p" if value.get("scope") == "p2p" else "group"
            if not actor or not chat or not origin:
                return toast("任务上下文缺失。")
            if action_name in ("wb_gpu", "wb_waiting"):
                if not _can_show("cluster", chat, actor, scope):
                    return toast("当前会话没有集群查询权限。")

                def refresh_gpu() -> None:
                    panel = _gpu_panel(action_name == "wb_waiting", scope)
                    if not value.get("refresh") or not patch_card_raw(mid, panel, chat_id=chat):
                        send_chat_card_raw(chat, panel)

                executor.submit(refresh_gpu)
                return toast("正在查询 GPU 数据…", kind="info")
            if action_name == "wb_queue":
                _, message, _ = _task_command(["/queue"], chat, actor, scope, ACCESS_POLICY)
                return toast(message, kind="info")
            if action_name == "wb_task_stop":
                _, message, _ = _task_command(["/stop", task_id], origin, actor, scope, ACCESS_POLICY)
                return toast(message, kind="info")
            command = {"wb_tasks": ["/tasks"], "wb_task_status": ["/task-status", task_id],
                       "wb_read": ["/resend", task_id]}[action_name]
            page = value.get("page", 0)
            if not isinstance(page, int) or page < 0:
                return toast("无效页码。")
            panel = _personal_panel(command, origin, actor, scope, page)
            if panel["header"]["template"] in ("red", "orange"):
                return toast(panel["body"]["elements"][0]["content"])

            def show_private() -> None:
                with _sent_cache_lock:
                    known_private = _private_cards.get(mid) == actor
                if known_private and patch_card_raw(mid, panel):
                    return
                _send_personal(actor, panel)

            card_executor.submit(show_private)
            return toast("正在更新私聊卡片…", kind="info")
        if action_name not in (
            "wb_confirm",
            "wb_cancel",
            "wb_storage_grant",
            "wb_storage_cancel",
            "wb_kill_confirm",
            "wb_kill_confirm_notify",
            "wb_kill_cancel",
            "wb_notify_confirm",
            "wb_notify_cancel",
            "wb_approval_approve",
            "wb_approval_reject",
        ):
            return toast("未知操作，未执行。")
        proposal_id = str(value.get("proposal_id") or "")
        if not re.fullmatch(r"[0-9a-f]{16}", proposal_id):
            return toast("确认编号格式无效。")
        operator = getattr(event, "operator", None)
        operator_open_id = str(getattr(operator, "open_id", "") or "")
        ctx = getattr(event, "context", None)
        chat_id = str(getattr(ctx, "open_chat_id", "") or "")
        row = PERMISSION_STORE.get_confirmation(proposal_id)

        def run_and_refresh(worker):
            try:
                worker()
            finally:
                _refresh_approvals(proposal_id)

        if action_name in ("wb_approval_approve", "wb_approval_reject"):
            if not row or str(row.get("reason") or "") != "self_service_approval":
                return toast("该审批单不存在或类型不匹配。")
            origin_chat_id = str(row["chat_id"])
            actor_is_owner = bool(operator_open_id and ACCESS_POLICY.is_owner(operator_open_id))
            actor_is_admin = bool(
                operator_open_id and ACCESS_POLICY.is_chat_admin(origin_chat_id, operator_open_id)
            )
            if not actor_is_owner and not actor_is_admin:
                return toast("仅超级管理员或本群管理员可审批集群申请。")
            confirm = action_name == "wb_approval_approve"
            req_payload = json.loads(str(row.get("prompt") or "{}"))
            kind = str(req_payload.get("kind") or "")
            mode = str(value.get("mode") or req_payload.get("mode") or "").upper()
            if confirm and kind == "storage" and mode not in ("READONLY", "READWRITE"):
                return toast("请选择只读或读写权限后再同意。")

            def _run_approval_card() -> None:
                claimed = False
                req_open_id = str(req_payload.get("requester_open_id") or "")
                req_name = str(req_payload.get("requester_name") or req_open_id)
                cluster_user = str(req_payload.get("cluster_username") or "")
                at_tag = f'<at id="{req_open_id}"></at>' if req_open_id else req_name
                approver_role_note = "超级管理员"
                approver_label = operator_open_id
                try:
                    from tools import cluster_jobs

                    # For non-owner group admins, verify real H-cluster manager/ADMIN permission BEFORE resolving!
                    if not actor_is_owner:
                        a_profile = _lookup_feishu_user_profile(operator_open_id)
                        a_email = str(a_profile.get("email") or "").strip()
                        a_name = str(a_profile.get("name") or "").strip()
                        approver_label = f"{a_name} ({a_email or operator_open_id})" if a_name else (a_email or operator_open_id)
                        verify = cluster_jobs.verify_cluster_user_can_approve(
                            a_email or a_name,
                            kind,
                            quota_groups=list(req_payload.get("quota_groups") or []) or None,
                            storage_query=str(req_payload.get("storage_query") or ""),
                            quota_group=str(req_payload.get("quota_group") or "llmagent_gpu"),
                        )
                        if not verify.get("allowed"):
                            deny_msg = str(verify.get("reason") or "权限不足：未验证到你对该集群资源的管理员权限。")
                            if chat_id:
                                send_chat_card(
                                    chat_id,
                                    "WorkBuddy · 审批权限核验未通过",
                                    f"{deny_msg}\n\n（审批单 `{proposal_id}` 未被消费，仍可由拥有该资源管理权的管理员或超管处理。）",
                                    "red",
                                )
                            return
                        approver_role_note = str(verify.get("role_matched") or "集群资源管理员")
                        if verify.get("approver_username"):
                            approver_label = f"{a_name or verify['approver_username']} (`{verify['approver_username']}`)"

                    resolved, err = PERMISSION_STORE.resolve_confirmation(
                        proposal_id,
                        chat_id=origin_chat_id,
                        actor=operator_open_id,
                        confirm=confirm,
                    )
                    if err:
                        if chat_id:
                            send_chat_card(chat_id, "WorkBuddy · 审批单已处理或过期", str(err), "grey")
                        return

                    claimed = confirm

                    def _cc_owners(cc_title: str, cc_body: str, cc_tpl: str) -> None:
                        if actor_is_owner:
                            return
                        for oid in sorted(ACCESS_POLICY.owners):
                            try:
                                send_open_id_card_raw(oid, card(cc_title, cc_body, cc_tpl))
                            except Exception:
                                logger.warning("Failed to CC owner=%s for approval=%s", oid, proposal_id)

                    if not confirm:
                        if chat_id:
                            send_chat_card(
                                chat_id,
                                "WorkBuddy · 已拒绝申请",
                                f"已拒绝 `{req_name}`（`{cluster_user}`）的申请（编号 `{proposal_id}`，核验身份：{approver_role_note}）。",
                                "grey",
                            )
                        send_chat_card(
                            origin_chat_id,
                            "WorkBuddy · 申请未通过",
                            f"{at_tag} 你提交的集群申请（编号 `{proposal_id}`）未通过管理员审批。",
                            "grey",
                        )
                        _cc_owners(
                            "WorkBuddy · 管理员审批留痕（已拒绝）",
                            f"管理员 {approver_label}（{approver_role_note}）拒绝了 `{req_name}`（`{cluster_user}`）的 `{kind}` 申请（编号 `{proposal_id}`）。",
                            "grey",
                        )
                        return

                    if kind == "operator":
                        qgs = list(req_payload.get("quota_groups") or ["default"])
                        res = cluster_jobs.grant_operator_permissions(
                            username=cluster_user,
                            quota_groups=qgs,
                            include_project_operator=True,
                        )
                        _record_action_result(proposal_id, res)
                        if res.get("ok"):
                            qg_done = ", ".join(
                                str(item.get("quota_group") or "")
                                for item in (res.get("quota_groups") or [])
                                if item.get("quota_group")
                            ) or ", ".join(qgs)
                            admin_body = (
                                f"已审批通过并自动为 `{req_name}`（`{cluster_user}`）开通 **ailab-llmagent 操作员权限**：\n"
                                f"- 配额组：`{qg_done}`\n- 审批身份：{approver_role_note}"
                            )
                            group_body = (
                                f"{at_tag} 你的 **ailab-llmagent 操作员权限** 申请已通过并自动开通（账号 `{cluster_user}`，配额组 `{qg_done}`）。"
                            )
                            if chat_id:
                                send_chat_card(chat_id, "WorkBuddy · 审批通过并已开通", admin_body, "green")
                            send_chat_card(origin_chat_id, "WorkBuddy · 权限已开通", group_body, "green")
                            _cc_owners("WorkBuddy · 管理员审批留痕（操作员开通）", f"审批人：{approver_label}（{approver_role_note}）\n{admin_body}", "blue")
                        else:
                            err_msg = str(res.get("error") or "开通操作员权限失败。")
                            if chat_id:
                                send_chat_card(chat_id, "WorkBuddy · 自动开通失败", err_msg, "red")
                    elif kind == "storage":
                        storage_q = str(req_payload.get("storage_query") or "")
                        res = cluster_jobs.grant_storage_permission(
                            storage=storage_q,
                            username=cluster_user,
                            mode=mode,
                        )
                        _record_action_result(proposal_id, res)
                        title, body, tpl = _format_storage_grant_result(res)
                        if chat_id:
                            send_chat_card(chat_id, title, body, tpl)
                        if res.get("ok"):
                            st_bucket = str((res.get("storage") or {}).get("bucket") or storage_q)
                            mode_label = str(res.get("mode_label") or mode)
                            send_chat_card(
                                origin_chat_id,
                                "WorkBuddy · 存储权限已开通",
                                f"{at_tag} 你的存储 **`{st_bucket}`**（**{mode_label}**）权限申请已通过并自动开通（账号 `{cluster_user}`）。",
                                "green",
                            )
                            _cc_owners("WorkBuddy · 管理员审批留痕（存储授权）", f"审批人：{approver_label}（{approver_role_note}）\n{body}", "blue")
                    elif kind == "pin":
                        qg = str(req_payload.get("quota_group") or "llmagent_gpu")
                        tnames = list(req_payload.get("task_names") or [])
                        res = cluster_jobs.pin_gpu_tasks(
                            username=cluster_user,
                            task_names=tnames or None,
                            all_matching=not bool(tnames),
                            quota_group=qg,
                            dry_run=False,
                        )
                        _record_action_result(proposal_id, res)
                        if res.get("ok"):
                            pinned_names = [str(r.get("name") or "") for r in (res.get("results") or []) if r.get("name")]
                            summary = f"已审批通过并置顶 `{req_name}`（`{cluster_user}`）的任务（配额组 `{qg}`）：`{', '.join(pinned_names) or '无匹配排队任务'}`"
                            if chat_id:
                                send_chat_card(chat_id, "WorkBuddy · 审批通过并已置顶", summary, "green")
                            send_chat_card(origin_chat_id, "WorkBuddy · 任务已置顶", f"{at_tag} {summary}", "green")
                            _cc_owners("WorkBuddy · 管理员审批留痕（任务置顶）", f"审批人：{approver_label}（{approver_role_note}）\n{summary}", "blue")
                        else:
                            if chat_id:
                                send_chat_card(chat_id, "WorkBuddy · 置顶执行失败", str(res.get("error") or res), "red")
                    elif kind == "kill":
                        qg = str(req_payload.get("quota_group") or "llmagent_gpu")
                        tnames = [str(t).strip() for t in (req_payload.get("task_names") or []) if str(t).strip()]
                        if not tnames:
                            PERMISSION_STORE.finish_confirmation(proposal_id, "failed")
                            if chat_id:
                                send_chat_card(
                                    chat_id,
                                    "WorkBuddy · 安全拦截",
                                    "该关闭任务审批单缺少明确的任务名，已拒绝执行批量关闭。",
                                    "red",
                                )
                            return
                        st = str(req_payload.get("state") or "all")
                        res = cluster_jobs.kill_gpu_tasks(
                            username=cluster_user,
                            state=st,
                            task_names=tnames,
                            all_matching=False,
                            quota_group=qg,
                            dry_run=False,
                        )
                        _record_action_result(proposal_id, res)
                        title, body, tpl = _format_gpu_kill_result(res)
                        if chat_id:
                            send_chat_card(chat_id, title, body, tpl)
                        if res.get("ok"):
                            send_chat_card(origin_chat_id, "WorkBuddy · 任务已停止", f"{at_tag} 你申请关闭的任务已审批通过并停止：\n\n{body}", "green")
                            _cc_owners("WorkBuddy · 管理员审批留痕（关闭任务）", f"审批人：{approver_label}（{approver_role_note}）\n{body}", "blue")
                    else:
                        raise ValueError("未知申请类型")
                except Exception as exc:
                    logger.exception("Failed to execute self_service_approval=%s", proposal_id)
                    if claimed:
                        _action_error(chat_id, proposal_id)
                    elif chat_id:
                        send_chat_card(chat_id, "WorkBuddy · 审批执行失败", str(exc), "red")

            card_executor.submit(run_and_refresh, _run_approval_card)
            return toast("正在核验你的集群管理权限并处理审批..." if confirm else "正在核验权限并拒绝申请...", kind="info")

        if not chat_id or not row or str(row["chat_id"]) != chat_id:
            return toast("确认请求不存在或不属于当前会话。")

        if action_name in ("wb_storage_grant", "wb_storage_cancel"):
            if not operator_open_id or not ACCESS_POLICY.is_owner(operator_open_id):
                return toast("仅超级管理员可操作存储权限。")
            if str(row.get("reason") or "") != "storage_grant":
                return toast("该确认记录不是存储权限操作。")
            confirm = action_name == "wb_storage_grant"
            mode = str(value.get("mode") or "").upper()
            if confirm and mode not in ("READONLY", "READWRITE"):
                return toast("无效的存储权限模式。")
            resolved, err = PERMISSION_STORE.resolve_confirmation(
                proposal_id,
                chat_id=chat_id,
                actor=operator_open_id,
                confirm=confirm,
            )
            if err:
                return toast(err)

            def _run_storage_grant_card() -> None:
                try:
                    if not confirm:
                        send_chat_card(
                            chat_id,
                            "WorkBuddy · 已取消存储授权",
                            "已取消本次存储权限开通操作，未做任何变更。",
                            "grey",
                        )
                        return
                    from tools import cluster_jobs

                    payload = json.loads(str((resolved or {}).get("prompt") or "{}"))
                    storage_name = str(payload.get("storage") or "")
                    users_list = [str(u) for u in (payload.get("users") or []) if u]
                    res = cluster_jobs.grant_storage_permission(
                        storage=storage_name,
                        username=",".join(users_list),
                        mode=mode,
                    )
                    _record_action_result(proposal_id, res)
                    title, body, template = _format_storage_grant_result(res)
                    result_card = card(title, body, template)
                    notify_act = cluster_jobs.build_user_notify_payload(
                        "cluster_grant_storage_permission", res
                    )
                    act_chat_type = str(
                        payload.get("chat_type")
                        or ("group" if PERMISSION_STORE.get_chat_config(chat_id) else "p2p")
                    )
                    _maybe_attach_user_notify_proposal(
                        result_card,
                        notify_act=notify_act,
                        chat_id=chat_id,
                        message_id=str((resolved or {}).get("message_id") or proposal_id),
                        sender_open_id=operator_open_id,
                        agent_id="cluster",
                        chat_type=act_chat_type,
                    )
                    send_chat_card_raw(chat_id, result_card)
                    MEMORY_STORE.record_turn(
                        chat_id=chat_id,
                        sender_open_id=operator_open_id,
                        agent_id="cluster",
                        user_message=f"确认开通存储 {storage_name} {mode} 权限给 {', '.join(users_list)}",
                        assistant_reply=body,
                    )
                except Exception:
                    logger.exception(
                        "Failed to execute storage grant proposal=%s", proposal_id
                    )
                    _action_error(chat_id, proposal_id)

            card_executor.submit(run_and_refresh, _run_storage_grant_card)
            mode_cn = "只读" if mode == "READONLY" else "读写"
            return toast(
                f"正在开通{mode_cn}权限..." if confirm else "已取消本次授权。",
                kind="success",
            )

        if action_name in ("wb_kill_confirm", "wb_kill_confirm_notify", "wb_kill_cancel"):
            if not operator_open_id or not ACCESS_POLICY.is_owner(operator_open_id):
                return toast("仅超级管理员可停止集群任务。")
            if str(row.get("reason") or "") != "gpu_kill":
                return toast("该确认记录不是集群任务停止操作。")
            confirm = action_name in ("wb_kill_confirm", "wb_kill_confirm_notify")
            auto_notify = action_name == "wb_kill_confirm_notify"
            resolved, err = PERMISSION_STORE.resolve_confirmation(
                proposal_id,
                chat_id=chat_id,
                actor=operator_open_id,
                confirm=confirm,
            )
            if err:
                return toast(err)

            def _run_kill_card() -> None:
                try:
                    if not confirm:
                        send_chat_card(
                            chat_id,
                            "WorkBuddy · 已取消停止任务",
                            "已取消本次任务停止操作，未做任何变更。",
                            "grey",
                        )
                        return
                    from tools import cluster_jobs

                    payload = json.loads(str((resolved or {}).get("prompt") or "{}"))
                    task_names = [str(t) for t in (payload.get("task_names") or []) if t]
                    qg = str(payload.get("quota_group") or "llmagent_gpu")
                    st = str(payload.get("state") or "all")
                    res = cluster_jobs.kill_gpu_tasks(
                        username="all",
                        state=st,
                        task_names=task_names,
                        quota_group=qg,
                        dry_run=False,
                    )
                    _record_action_result(proposal_id, res)
                    title, body, template = _format_gpu_kill_result(res)
                    notify_act = cluster_jobs.build_user_notify_payload(
                        "cluster_kill_gpu_tasks", res
                    )
                    if auto_notify and notify_act and notify_act.get("notifications"):
                        sent_users: list[str] = []
                        failed_users: list[str] = []
                        for item in notify_act.get("notifications") or []:
                            uname = str(item.get("username") or "").strip()
                            if not uname:
                                continue
                            try:
                                n_res = cluster_jobs.notify_cluster_users(
                                    recipients=[uname],
                                    title=str(item.get("title") or "WorkBuddy · GPU 任务已停止通知").strip(),
                                    content=str(item.get("content") or "").strip(),
                                    template=str(item.get("template") or "red").strip(),
                                    dry_run=False,
                                    send_user_card_callback=send_user_notification,
                                )
                                if n_res.get("sent_count", 0) > 0:
                                    sent_users.append(uname)
                                else:
                                    fail_items = n_res.get("failed") or []
                                    reason = ""
                                    if fail_items and isinstance(fail_items[0], dict):
                                        reason = str(fail_items[0].get("reason") or "").strip()
                                    if reason:
                                        failed_users.append(f"`{uname}`（{reason[:120]}）")
                                    else:
                                        failed_users.append(f"`{uname}`")
                            except Exception as exc:
                                logger.warning("Auto-notify after kill failed for user=%s", uname, exc_info=True)
                                failed_users.append(f"`{uname}`（{str(exc)[:120]}）")
                        notify_summary_parts: list[str] = []
                        if sent_users:
                            notify_summary_parts.append("已私聊通知：" + "、".join(f"`{u}`" for u in sent_users))
                        if failed_users:
                            notify_summary_parts.append("未送达：" + "；".join(failed_users))
                        if notify_summary_parts:
                            body = f"{body}\n\n**用户通知**：" + "；".join(notify_summary_parts)
                        result_card = card(title, body, template)
                    else:
                        result_card = card(title, body, template)
                        act_chat_type = str(
                            payload.get("chat_type")
                            or ("group" if PERMISSION_STORE.get_chat_config(chat_id) else "p2p")
                        )
                        _maybe_attach_user_notify_proposal(
                            result_card,
                            notify_act=notify_act,
                            chat_id=chat_id,
                            message_id=str((resolved or {}).get("message_id") or proposal_id),
                            sender_open_id=operator_open_id,
                            agent_id="cluster",
                            chat_type=act_chat_type,
                            allow_group=True,
                        )
                    send_chat_card_raw(chat_id, result_card)
                    MEMORY_STORE.record_turn(
                        chat_id=chat_id,
                        sender_open_id=operator_open_id,
                        agent_id="cluster",
                        user_message=f"确认 Kill 任务：{', '.join(task_names[:10])}",
                        assistant_reply=body,
                    )
                except Exception:
                    logger.exception("Failed to execute gpu_kill proposal=%s", proposal_id)
                    _action_error(chat_id, proposal_id)

            card_executor.submit(run_and_refresh, _run_kill_card)
            return toast(
                "正在停止选中任务..." if confirm else "已取消本次停止操作。",
                kind="success",
            )

        if action_name in ("wb_notify_confirm", "wb_notify_cancel"):
            if not operator_open_id or not ACCESS_POLICY.is_owner(operator_open_id):
                return toast("仅超级管理员可向同事发送操作通知。")
            if str(row.get("reason") or "") != "user_notify":
                return toast("该确认记录不是用户通知操作。")
            confirm = action_name == "wb_notify_confirm"
            resolved, err = PERMISSION_STORE.resolve_confirmation(
                proposal_id,
                chat_id=chat_id,
                actor=operator_open_id,
                confirm=confirm,
            )
            if err:
                return toast(err)

            if not confirm:
                return toast("已跳过通知。", kind="success")

            def _run_notify_card() -> None:
                try:
                    from tools import cluster_jobs

                    payload = json.loads(str((resolved or {}).get("prompt") or "{}"))
                    items = payload.get("notifications") or []
                    sent_all: list[dict] = []
                    failed_all: list[dict] = []
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        uname = str(item.get("username") or "").strip()
                        if not uname:
                            continue
                        item_title = str(item.get("title") or "WorkBuddy · 集群操作通知").strip()
                        item_content = str(item.get("content") or "").strip()
                        res = cluster_jobs.notify_cluster_users(
                            recipients=[uname],
                            title=item_title,
                            content=item_content,
                            template=str(item.get("template") or "blue"),
                            send_user_card_callback=send_user_notification,
                        )
                        for s_row in res.get("sent") or []:
                            sent_all.append(
                                {
                                    **s_row,
                                    "sent_title": item_title,
                                    "sent_content": item_content,
                                }
                            )
                        failed_all.extend(res.get("failed") or [])
                        for amb in res.get("ambiguous") or []:
                            failed_all.append(
                                {
                                    "recipient": amb.get("recipient") or uname,
                                    "reason": "存在重名候选账号，未自动发送。",
                                }
                            )

                    PERMISSION_STORE.finish_confirmation(
                        proposal_id, "succeeded" if sent_all and not failed_all else "failed"
                    )
                    summary_parts: list[str] = []
                    if sent_all:
                        who_items: list[str] = []
                        for s in sent_all:
                            u = str(s.get("username") or s.get("recipient") or "").strip()
                            disp = str(s.get("display_name") or "").strip()
                            mid = str(s.get("message_id") or "").strip()
                            short_mid = mid[-8:] if len(mid) > 8 else mid
                            tag = f"{u}({disp})" if disp else u
                            if short_mid:
                                tag += f"[..{short_mid}]"
                            who_items.append(tag)
                        first_title = re.sub(
                            r"^WorkBuddy\s*[·・-]\s*",
                            "",
                            str(sent_all[0].get("sent_title") or "集群操作通知").strip(),
                        )
                        summary_parts.append(
                            f"✅ 已私聊通知 {', '.join(who_items)}｜{first_title}"
                        )
                    if failed_all:
                        fail_items = [
                            f"{f.get('username') or f.get('recipient') or '-'}({f.get('reason') or '失败'})"
                            for f in failed_all
                        ]
                        summary_parts.append(f"⚠️ 通知失败：{', '.join(fail_items)}")
                    summary_text = "；".join(summary_parts) or "未找到可通知的有效目标用户。"

                    origin_mid = str((resolved or {}).get("message_id") or "").strip()
                    if origin_mid:
                        reply(origin_mid, {"text": summary_text}, "text", chat_id=chat_id)
                    else:
                        send_chat_text(chat_id, summary_text)
                except Exception:
                    logger.exception("Failed to execute user_notify proposal=%s", proposal_id)
                    _action_error(chat_id, proposal_id)

            card_executor.submit(run_and_refresh, _run_notify_card)
            return toast("正在私聊通知相关用户...", kind="success")

        if not operator_open_id or not ACCESS_POLICY.is_chat_admin(
            chat_id, operator_open_id
        ):
            return toast("只有当前群管理员或超级管理员可以确认或取消。")
        if PERMISSION_STORE.is_chat_tombstoned(chat_id):
            return toast("当前群聊已停用，未执行。")

        confirm = action_name == "wb_confirm"

        def _run_card_resolution() -> None:
            try:
                title, body, template = execute_confirmed_proposal(
                    proposal_id,
                    actor_open_id=operator_open_id,
                    chat_id=chat_id,
                    chat_type="group",
                    confirm=confirm,
                )
                send_chat_card(chat_id, title, body, template)
            except Exception:
                logger.exception(
                    "Failed to resolve card confirmation proposal=%s", proposal_id
                )

        card_executor.submit(run_and_refresh, _run_card_resolution)
        return toast(
            "已收到确认，正在执行..." if confirm else "已提交取消请求。",
            kind="success",
        )
    except Exception:
        logger.exception("on_card_action failed")
        return toast("处理卡片操作失败，请改用 /confirm 或 /cancel 命令。")


def _extract_message_text(message_type: str, raw_content: str) -> str:
    """Extract plain text from Feishu `text` and rich-text `post` message payloads."""
    if not raw_content:
        return ""
    try:
        payload = json.loads(raw_content)
    except (TypeError, json.JSONDecodeError):
        return (raw_content or "").strip()

    if not isinstance(payload, dict):
        return str(payload).strip()

    if message_type == "text":
        return str(payload.get("text", "")).strip()

    if message_type == "post":
        # Feishu `post` payloads can be flat ({title, content}) or locale-wrapped ({zh_cn: {title, content}}).
        body = payload
        if "content" not in body and "title" not in body:
            for locale in ("zh_cn", "en_us", "ja_jp"):
                if isinstance(body.get(locale), dict):
                    body = body[locale]
                    break
            else:
                for value in body.values():
                    if isinstance(value, dict) and ("content" in value or "title" in value):
                        body = value
                        break

        lines: list[str] = []
        title = str(body.get("title") or "").strip()
        if title:
            lines.append(title)
        for para in body.get("content") or []:
            if not isinstance(para, list):
                continue
            parts: list[str] = []
            for elem in para:
                if not isinstance(elem, dict):
                    continue
                tag = str(elem.get("tag") or "")
                if tag == "a":
                    label = str(elem.get("text") or "").strip()
                    href = str(elem.get("href") or "").strip()
                    if label and href and href not in label:
                        parts.append(f"{label} ({href})")
                    else:
                        parts.append(label or href)
                elif tag == "at":
                    user_name = str(elem.get("user_name") or elem.get("user_id") or "").strip()
                    if user_name:
                        parts.append(f"@{user_name}")
                elif elem.get("text") is not None:
                    parts.append(str(elem.get("text")))
            line = "".join(parts).strip()
            if line:
                lines.append(line)
        return "\n".join(lines).strip()

    return ""


def on_message(data) -> None:
    event = getattr(data, "event", None)
    message = getattr(event, "message", None)
    if message is None:
        return
    msg_type = str(getattr(message, "message_type", "") or "")
    if msg_type not in ("text", "post", "image", "file"):
        logger.info(
            "Ignoring unsupported message_type=%s message_id=%s",
            msg_type,
            getattr(message, "message_id", ""),
        )
        return
    # Replies sent by this bot are delivered as events too. Ignore app
    # senders, otherwise every reply would trigger another Codex run.
    sender = getattr(event, "sender", None)
    if getattr(sender, "sender_type", None) == "app":
        return
    raw_content = getattr(message, "content", "") or ""
    text = _extract_message_text(msg_type, raw_content)
    attachment_refs = extract_message_attachments(msg_type, raw_content)
    if (not text and not attachment_refs) or not message.message_id:
        return

    sender_id_obj = getattr(sender, "sender_id", None)
    sender_open_id = str(getattr(sender_id_obj, "open_id", "") or "")
    chat_id = str(getattr(message, "chat_id", "") or "")
    chat_type = str(getattr(message, "chat_type", "") or "group")
    mentions = _extract_mentions(message)
    mention_names = _extract_mention_names(message)
    parent_id = str(getattr(message, "parent_id", "") or "").strip()

    # In group chats, ONLY respond when the bot itself is explicitly @mentioned.
    if chat_type != "p2p" and not _is_bot_mentioned_in_group(mentions):
        logger.debug(
            "Ignoring group message without bot @mention message_id=%s chat_id=%s",
            message.message_id,
            chat_id,
        )
        return

    # Ignore late events from tombstoned chats unless owner explicitly runs /config init
    if chat_type != "p2p" and chat_id and PERMISSION_STORE.is_chat_tombstoned(chat_id):
        cleaned_preview = _strip_leading_mentions(text).lower()
        if not (
            ACCESS_POLICY.is_owner(sender_open_id)
            and cleaned_preview.startswith("/config init")
        ):
            logger.info("Ignoring message in tombstoned chat_id=%s", chat_id)
            return

    cleaned_first_verb = (_strip_leading_mentions(text).split(None, 1)[0].lower() if text.strip() else "")
    _enqueue_message(
        getattr(getattr(data, "header", None), "event_id", None),
        message.message_id,
        text,
        fast=cleaned_first_verb in _FAST_COMMAND_VERBS and cleaned_first_verb != "/clear" and not attachment_refs,
        sender_open_id=sender_open_id,
        chat_id=chat_id,
        chat_type=chat_type,
        mentions=mentions,
        mention_names=mention_names,
        attachment_refs=attachment_refs,
        parent_id=parent_id,
    )


class _FastEventDispatcher:
    """Minimal Feishu v2 WebSocket event & callback dispatcher without importing all 60+ API suites."""

    _NOOP_EVENTS = frozenset(
        {
            "p2.im.message.message_read_v1",
            "p2.im.message.reaction_created_v1",
            "p2.im.message.reaction_deleted_v1",
            "p2.im.message.recalled_v1",
        }
    )

    def __init__(
        self,
        *,
        on_message_fn,
        on_card_action_fn,
        json_helper,
        context_cls,
        msg_cls,
        card_cls,
    ) -> None:
        self._on_message = on_message_fn
        self._on_card_action = on_card_action_fn
        self._json = json_helper
        self._context_cls = context_cls
        self._msg_cls = msg_cls
        self._card_cls = card_cls

    def do_without_validation(self, payload: bytes):
        pl = payload.decode("utf-8")
        context = self._json.unmarshal(pl, self._context_cls)
        if getattr(context, "schema", None):
            schema = "p2"
            event_type = (
                getattr(getattr(context, "header", None), "event_type", "") or ""
            )
        elif getattr(context, "uuid", None):
            schema = "p1"
            raw_ev = getattr(context, "event", None)
            event_type = raw_ev.get("type", "") if isinstance(raw_ev, dict) else ""
        else:
            schema = ""
            event_type = ""

        event_key = f"{schema}.{event_type}"
        if event_key == "p2.im.message.receive_v1":
            data = self._json.unmarshal(pl, self._msg_cls)
            self._on_message(data)
            return None
        if event_key == "p2.card.action.trigger":
            data = self._json.unmarshal(pl, self._card_cls)
            return self._on_card_action(data)
        if event_key in self._NOOP_EVENTS:
            return None
        logger.debug("Ignoring unregistered Feishu event: %s", event_key)
        return None


def _load_minimal_lark_ws_runtime():
    """Import only lark_oapi's WebSocket client and IM/Card callback models.

    Top-level `import lark_oapi` eagerly imports 60+ product suites (~10,000 files),
    causing 3-7 minute cold starts on network filesystems. Pre-registering thin
    package shells skips those unused `from .api import *` / `from .model import *` trees.
    """
    import importlib.util
    import types

    if "lark_oapi" not in sys.modules:
        spec = importlib.util.find_spec("lark_oapi")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("未安装 lark-oapi，请先在虚拟环境中安装 requirements.txt")
        lark_dir = Path(list(spec.submodule_search_locations)[0])
        for mod_name, rel in (
            ("lark_oapi", ""),
            ("lark_oapi.api", "api"),
            ("lark_oapi.api.im", "api/im"),
            ("lark_oapi.api.im.v1", "api/im/v1"),
            ("lark_oapi.api.im.v1.model", "api/im/v1/model"),
        ):
            pkg = types.ModuleType(mod_name)
            pkg.__path__ = [str(lark_dir / rel if rel else lark_dir)]
            pkg.__package__ = mod_name
            sys.modules[mod_name] = pkg
        if "lark_oapi.event.dispatcher_handler" not in sys.modules:
            ed = types.ModuleType("lark_oapi.event.dispatcher_handler")
            ed.EventDispatcherHandler = object  # type: ignore[attr-defined]
            sys.modules["lark_oapi.event.dispatcher_handler"] = ed

    from lark_oapi.api.im.v1.model.p2_im_message_receive_v1 import P2ImMessageReceiveV1
    from lark_oapi.core.enum import LogLevel
    from lark_oapi.core.json import JSON
    from lark_oapi.event.callback.model.p2_card_action_trigger import P2CardActionTrigger
    from lark_oapi.event.context import EventContext
    from lark_oapi.ws.client import Client

    return Client, LogLevel, JSON, EventContext, P2ImMessageReceiveV1, P2CardActionTrigger


def build_lightweight_ws_client(
    app_id: str,
    app_secret: str,
    *,
    on_message_fn=on_message,
    on_card_action_fn=on_card_action,
):
    Client, LogLevel, JSON, EventContext, P2ImMessageReceiveV1, P2CardActionTrigger = (
        _load_minimal_lark_ws_runtime()
    )
    event_handler = _FastEventDispatcher(
        on_message_fn=on_message_fn,
        on_card_action_fn=on_card_action_fn,
        json_helper=JSON,
        context_cls=EventContext,
        msg_cls=P2ImMessageReceiveV1,
        card_cls=P2CardActionTrigger,
    )
    return Client(
        app_id=app_id,
        app_secret=app_secret,
        event_handler=event_handler,
        log_level=LogLevel.INFO,
    )


def main(argv: list[str] | None = None) -> None:
    global ACTIVE_MODEL_PRESET
    args = parse_args(argv)
    configure_logging()
    ACTIVE_MODEL_PRESET = args.model_preset
    preset = MODEL_PRESETS[ACTIVE_MODEL_PRESET]
    needs_codex = any(a.runner == "codex" for a in AGENT_REGISTRY.all())
    if needs_codex and not shutil.which("codex"):
        raise RuntimeError("找不到 codex 命令，请先安装并完成 codex login")
    if not ACCESS_POLICY.has_configured_owners():
        logger.warning(
            "FEISHU_OWNER_OPEN_IDS is empty; all non-/whoami commands will be denied until configured."
        )
    logger.info(
        "starting Feishu WorkBuddy for project %s (preset=%s, profile=%s, model=%s, agents=%s, owners=%d)",
        PROJECT_DIR,
        ACTIVE_MODEL_PRESET,
        preset.get("profile") or "default",
        preset.get("model") or "default",
        ",".join(a.id for a in AGENT_REGISTRY.all()),
        len(PERMISSION_CONFIG.owner_open_ids),
    )
    client = build_lightweight_ws_client(APP_ID, APP_SECRET)
    from tools import cluster_jobs

    cluster_jobs.DEFAULT_WATCHER.restore(PERMISSION_STORE, send_chat_card)

    def stop_bridge(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop_bridge)
    shutdown = threading.Event()
    cleaner = threading.Thread(target=_expire_task_results, args=(shutdown,), daemon=True)
    cleaner.start()
    try:
        _restore_tasks()
        client.start()
    finally:
        shutdown.set()
        cleaner.join(timeout=1)
        logger.info("Stopping intake and draining workers")
        for pool in (fast_executor, executor, card_executor):
            pool.shutdown(wait=True)
        cluster_jobs.DEFAULT_WATCHER.stop()


if __name__ == "__main__":
    main()
