"""Shared Feishu Open API client for WorkBuddy tools (tenant + user OAuth)."""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import requests
from requests.adapters import HTTPAdapter
from dotenv import load_dotenv

_ORIG_REQUESTS_REQUEST = requests.request
_FEISHU_HTTP_SESSION = requests.Session()
_FEISHU_HTTP_SESSION.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
_FEISHU_HTTP_SESSION.mount("http://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
_TOKEN_EXPIRED_CODES = frozenset({99991663, 99991664, 99991668})

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

FEISHU_API_BASE = "https://open.feishu.cn/open-apis"
FEISHU_AUTHORIZE_URL = "https://accounts.feishu.cn/open-apis/authen/v1/authorize"
DEFAULT_USER_TOKEN_FILE = Path(
    os.environ.get("FEISHU_USER_TOKEN_FILE", str(BASE_DIR / ".feishu_user_token.json"))
)
DEFAULT_OAUTH_REDIRECT_URI = os.environ.get(
    "FEISHU_OAUTH_REDIRECT_URI", "http://127.0.0.1:18080/callback"
)
DEFAULT_OAUTH_SCOPES = os.environ.get(
    "FEISHU_OAUTH_SCOPES",
    "offline_access im:chat:readonly im:message:readonly im:message.group_msg:get_as_user im:message.p2p_msg:get_as_user search:message",
)

_token_cache: tuple[str, float] | None = None
_token_lock = threading.Lock()
_user_token_lock = threading.Lock()

_ctx_user_open_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "feishu_user_open_id", default=None
)
_ctx_allow_legacy_token: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "feishu_allow_legacy_token", default=None
)


@contextlib.contextmanager
def user_token_context(
    *, open_id: str | None = None, allow_legacy: bool | None = None
) -> Iterator[None]:
    """Thread/request-safe override for user OAuth token resolution."""
    tok_id = _ctx_user_open_id.set(open_id)
    tok_legacy = _ctx_allow_legacy_token.set(allow_legacy)
    try:
        yield
    finally:
        _ctx_user_open_id.reset(tok_id)
        _ctx_allow_legacy_token.reset(tok_legacy)


class FeishuAPIError(RuntimeError):
    """Raised when a Feishu Open API call returns a non-zero code or HTTP error."""

    def __init__(self, message: str, code: int | None = None, raw: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.raw = raw


def _get_app_credentials() -> tuple[str, str]:
    app_id = os.environ.get("FEISHU_APP_ID")
    app_secret = os.environ.get("FEISHU_APP_SECRET")
    if not app_id or not app_secret:
        raise FeishuAPIError("缺少 FEISHU_APP_ID 或 FEISHU_APP_SECRET 环境变量。")
    return app_id, app_secret


def get_tenant_token(force_refresh: bool = False) -> str:
    global _token_cache
    now = time.time()
    with _token_lock:
        if not force_refresh and _token_cache and _token_cache[1] > now:
            return _token_cache[0]

        app_id, app_secret = _get_app_credentials()
        response = requests.post(
            f"{FEISHU_API_BASE}/auth/v3/tenant_access_token/internal",
            json={"app_id": app_id, "app_secret": app_secret},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("code") != 0:
            raise FeishuAPIError(
                f"获取 tenant_access_token 失败：code={data.get('code')} msg={data.get('msg')}",
                code=data.get("code"),
                raw=data,
            )
        token = data["tenant_access_token"]
        expires_in = int(data.get("expire", 7200))
        _token_cache = (token, now + max(expires_in - 60, 60))
        return token


def _user_token_path(token_file: str | Path | None = None) -> Path:
    if token_file is not None:
        return Path(token_file)
    ctx_open_id = _ctx_user_open_id.get()
    current_open_id = (
        ctx_open_id
        if ctx_open_id is not None
        else os.environ.get("FEISHU_CURRENT_USER_OPEN_ID", "")
    ).strip()
    if current_open_id:
        safe_id = "".join(c for c in current_open_id if c.isalnum() or c in ("_", "-"))
        if safe_id:
            tokens_dir = Path(
                os.environ.get("FEISHU_USER_TOKENS_DIR", str(BASE_DIR / "data" / "user_tokens"))
            )
            per_user_path = tokens_dir / f"{safe_id}.json"
            ctx_legacy = _ctx_allow_legacy_token.get()
            if ctx_legacy is not None:
                allow_legacy = ctx_legacy
            else:
                allow_legacy = os.environ.get("FEISHU_ALLOW_LEGACY_USER_TOKEN", "1").lower() not in (
                    "0",
                    "false",
                    "no",
                )
            if per_user_path.is_file() or not allow_legacy:
                return per_user_path
    return Path(os.environ.get("FEISHU_USER_TOKEN_FILE", str(DEFAULT_USER_TOKEN_FILE)))


def load_user_token_data(token_file: str | Path | None = None) -> dict[str, Any] | None:
    path = _user_token_path(token_file)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_user_token_data(
    token_data: dict[str, Any], token_file: str | Path | None = None
) -> Path:
    path = _user_token_path(token_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(token_data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def has_user_token(token_file: str | Path | None = None) -> bool:
    data = load_user_token_data(token_file)
    return bool(data and (data.get("access_token") or data.get("refresh_token")))


def exchange_oauth_code(
    code: str,
    *,
    redirect_uri: str | None = None,
    token_file: str | Path | None = None,
) -> dict[str, Any]:
    app_id, app_secret = _get_app_credentials()
    payload: dict[str, Any] = {
        "grant_type": "authorization_code",
        "client_id": app_id,
        "client_secret": app_secret,
        "code": code.strip(),
        "redirect_uri": redirect_uri or os.environ.get("FEISHU_OAUTH_REDIRECT_URI", DEFAULT_OAUTH_REDIRECT_URI),
    }
    response = requests.post(
        f"{FEISHU_API_BASE}/authen/v2/oauth/token",
        headers={"Content-Type": "application/json; charset=utf-8"},
        json=payload,
        timeout=20,
    )
    data = response.json()
    if response.status_code >= 400 or data.get("code", 0) != 0 or not data.get("access_token"):
        msg = data.get("error_description") or data.get("msg") or data.get("error") or str(data)
        raise FeishuAPIError(
            f"换取 user_access_token 失败：{msg}",
            code=data.get("code"),
            raw=data,
        )
    now = time.time()
    expires_in = int(data.get("expires_in", 7200))
    refresh_expires_in = int(data.get("refresh_token_expires_in", 0))
    record = {
        "access_token": data["access_token"],
        "refresh_token": data.get("refresh_token", ""),
        "token_type": data.get("token_type", "Bearer"),
        "scope": data.get("scope", ""),
        "obtained_at": int(now),
        "expires_at": int(now + max(expires_in - 60, 60)),
        "refresh_expires_at": int(now + refresh_expires_in) if refresh_expires_in else 0,
    }
    save_user_token_data(record, token_file=token_file)
    return record


def refresh_user_token(token_file: str | Path | None = None) -> dict[str, Any]:
    existing = load_user_token_data(token_file)
    if not existing or not existing.get("refresh_token"):
        raise FeishuAPIError(
            "未找到 refresh_token，请重新运行 `.venv/bin/python tools/feishu_auth.py login` 完成用户授权。"
        )
    app_id, app_secret = _get_app_credentials()
    response = requests.post(
        f"{FEISHU_API_BASE}/authen/v2/oauth/token",
        headers={"Content-Type": "application/json; charset=utf-8"},
        json={
            "grant_type": "refresh_token",
            "client_id": app_id,
            "client_secret": app_secret,
            "refresh_token": existing["refresh_token"],
        },
        timeout=20,
    )
    data = response.json()
    if response.status_code >= 400 or data.get("code", 0) != 0 or not data.get("access_token"):
        msg = data.get("error_description") or data.get("msg") or data.get("error") or str(data)
        raise FeishuAPIError(
            f"刷新 user_access_token 失败（请重新授权）：{msg}",
            code=data.get("code"),
            raw=data,
        )
    now = time.time()
    expires_in = int(data.get("expires_in", 7200))
    refresh_expires_in = int(data.get("refresh_token_expires_in", 0))
    record = {
        "access_token": data["access_token"],
        "refresh_token": data.get("refresh_token") or existing.get("refresh_token", ""),
        "token_type": data.get("token_type", "Bearer"),
        "scope": data.get("scope") or existing.get("scope", ""),
        "obtained_at": int(now),
        "expires_at": int(now + max(expires_in - 60, 60)),
        "refresh_expires_at": (
            int(now + refresh_expires_in)
            if refresh_expires_in
            else existing.get("refresh_expires_at", 0)
        ),
    }
    save_user_token_data(record, token_file=token_file)
    return record


def get_user_token(
    *, force_refresh: bool = False, token_file: str | Path | None = None
) -> str:
    now = time.time()
    with _user_token_lock:
        data = load_user_token_data(token_file)
        if not data:
            raise FeishuAPIError(
                "尚未完成飞书用户 OAuth 授权，请运行 `.venv/bin/python tools/feishu_auth.py login`。"
            )
        if not force_refresh and data.get("access_token") and now < float(data.get("expires_at", 0)):
            return str(data["access_token"])
        refreshed = refresh_user_token(token_file=token_file)
        return str(refreshed["access_token"])


def resolve_auth_mode(auth: str = "tenant", token_file: str | Path | None = None) -> str:
    mode = (auth or "tenant").strip().lower()
    if mode == "auto":
        return "user" if has_user_token(token_file=token_file) else "tenant"
    if mode not in ("tenant", "user"):
        raise ValueError(f"不支持的 auth 模式：{auth}（可选：tenant / user / auto）")
    return mode


def api_request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: int = 25,
    auth: str = "tenant",
) -> dict[str, Any]:
    url = f"{FEISHU_API_BASE}/{path.lstrip('/')}"
    resolved_auth = resolve_auth_mode(auth)
    req_fn = (
        requests.request
        if requests.request is not _ORIG_REQUESTS_REQUEST
        else _FEISHU_HTTP_SESSION.request
    )
    for attempt in range(2):
        force = attempt > 0
        token = (
            get_user_token(force_refresh=force)
            if resolved_auth == "user"
            else get_tenant_token(force_refresh=force)
        )
        response = req_fn(
            method.upper(),
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            },
            params=params,
            json=json_body,
            timeout=timeout,
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise FeishuAPIError(
                f"飞书接口 {method.upper()} {path} 返回非 JSON（HTTP {response.status_code}）：{response.text[:400]}"
            ) from exc

        code = data.get("code")
        if code in _TOKEN_EXPIRED_CODES and attempt == 0:
            continue
        if response.status_code >= 400 or code != 0:
            msg = data.get("msg", "")
            if code == 99991672:
                raise FeishuAPIError(
                    f"飞书应用缺少权限（code=99991672, auth={resolved_auth}）：{msg}",
                    code=code,
                    raw=data,
                )
            raise FeishuAPIError(
                f"飞书接口 {method.upper()} {path} 失败（auth={resolved_auth}）：code={code} msg={msg}",
                code=code,
                raw=data,
            )
        return data.get("data") or {}
    return {}


def lookup_email_by_open_id(open_id: str) -> tuple[str, str]:
    """Resolve a Feishu ``open_id`` to ``(display_name, enterprise_email)`` via user-mode ``lark-cli``.

    Falls back to Contact v3 tenant API if ``lark-cli`` returns empty.
    """
    from tools import feishu_calendar_task

    oid = (open_id or "").strip()
    if not oid:
        return "", ""
    try:
        res = feishu_calendar_task._run_lark_cli(
            ["contact", "+search-user", "--user-ids", oid, "--page-size", "5"]
        )
        if res.get("ok"):
            for u in (res.get("data") or {}).get("users") or []:
                if isinstance(u, dict) and str(u.get("open_id") or "").strip() == oid:
                    name = str(u.get("localized_name") or u.get("name") or "").strip()
                    email = str(u.get("enterprise_email") or u.get("email") or "").strip()
                    if email or name:
                        return name, email
    except Exception:  # noqa: BLE001
        pass

    try:
        data = api_request(
            "GET",
            f"contact/v3/users/{oid}",
            params={"user_id_type": "open_id"},
            auth="tenant",
        )
        user = (data.get("user") or {}) if isinstance(data, dict) else {}
        return (
            str(user.get("name") or "").strip(),
            str(user.get("enterprise_email") or user.get("email") or "").strip(),
        )
    except Exception:  # noqa: BLE001
        return "", ""


def lookup_open_ids_via_lark_cli(emails: list[str]) -> dict[str, str]:
    """Resolve enterprise emails to Feishu ``open_id`` using authenticated user-mode ``lark-cli``."""
    from tools import feishu_calendar_task

    cleaned = [str(e or "").strip() for e in (emails or []) if str(e or "").strip()]
    if not cleaned:
        return {}
    result: dict[str, str] = {}
    batch_size = 10
    for idx in range(0, len(cleaned), batch_size):
        chunk = cleaned[idx : idx + batch_size]
        res = feishu_calendar_task._run_lark_cli(
            ["contact", "+search-user", "--queries", ",".join(chunk), "--page-size", "20"]
        )
        if not res.get("ok"):
            continue
        users = (res.get("data") or {}).get("users") or []
        for u in users:
            if not isinstance(u, dict):
                continue
            oid = str(u.get("open_id") or "").strip()
            if not oid:
                continue
            for field in ("enterprise_email", "email"):
                em = str(u.get(field) or "").strip()
                if em:
                    result[em.casefold()] = oid

    # Fallback: handle cluster emails whose Feishu enterprise email has a suffix
    # (e.g. cluster "alice@example.com" vs Feishu "alice.dispatch@example.com").
    # Only accept when prefix search yields a single unique activated user in the same domain.
    missing = [e for e in cleaned if e.casefold() not in result and "@" in e]
    for em_raw in missing:
        local, domain = em_raw.split("@", 1)
        local_low = local.strip().casefold()
        domain_low = domain.strip().casefold()
        if len(local_low) < 3 or not domain_low:
            continue
        res = feishu_calendar_task._run_lark_cli(
            ["contact", "+search-user", "--query", local.strip(), "--page-size", "10"]
        )
        if not res.get("ok"):
            continue
        users = (res.get("data") or {}).get("users") or []
        matched_oids: set[str] = set()
        for u in users:
            if not isinstance(u, dict):
                continue
            if u.get("is_activated") is False:
                continue
            oid = str(u.get("open_id") or "").strip()
            if not oid:
                continue
            for field in ("enterprise_email", "email"):
                cand = str(u.get(field) or "").strip().casefold()
                if "@" not in cand:
                    continue
                c_local, c_domain = cand.split("@", 1)
                if c_domain != domain_low:
                    continue
                if c_local == local_low or c_local.startswith((f"{local_low}.", f"{local_low}_", f"{local_low}-")):
                    matched_oids.add(oid)
                    break
        if len(matched_oids) == 1:
            result[em_raw.casefold()] = next(iter(matched_oids))
    return result


def send_open_id_as_user_via_lark_cli(
    open_id: str,
    title: str,
    content: str,
    template: str = "blue",
) -> str:
    """Send a direct message to ``open_id`` as the authenticated Feishu user via ``lark-cli``.

    Bypasses bot availability-scope restrictions (230013) because messages are sent
    using the admin's own user identity.
    """
    from tools import feishu_calendar_task

    oid = (open_id or "").strip()
    if not oid:
        raise ValueError("open_id 不能为空。")
    clean_title = (title or "").strip()
    clean_body = (content or "").strip()
    md = f"**{clean_title}**\n\n{clean_body}" if clean_title else clean_body
    res = feishu_calendar_task._run_lark_cli(
        ["im", "+messages-send", "--user-id", oid, "--markdown", md]
    )
    if not res.get("ok"):
        raise RuntimeError(str(res.get("error") or "通过 lark-cli 用户身份发送私聊消息失败。"))
    data = res.get("data") or {}
    return str(data.get("message_id") or data.get("msg_id") or "")


def lookup_open_ids_by_emails(emails: list[str]) -> dict[str, str]:
    """Batch-resolve enterprise emails to Feishu ``open_id``.

    Uses user-mode ``lark-cli contact +search-user`` first (no bot availability-scope
    restriction), and falls back to Contact v3 ``batch_get_id`` for any remaining emails.
    """
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in emails or []:
        e = str(raw or "").strip()
        if not e:
            continue
        key = e.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(e)

    if not cleaned:
        return {}

    result: dict[str, str] = {}
    try:
        result.update(lookup_open_ids_via_lark_cli(cleaned))
    except Exception:  # noqa: BLE001
        pass

    remaining = [e for e in cleaned if e.casefold() not in result]
    if not remaining:
        return result

    batch_size = 50
    for idx in range(0, len(remaining), batch_size):
        chunk = remaining[idx : idx + batch_size]
        try:
            data = api_request(
                "POST",
                "contact/v3/users/batch_get_id",
                params={"user_id_type": "open_id"},
                json_body={"emails": chunk},
                auth="tenant",
            )
            for item in data.get("user_list") or []:
                if not isinstance(item, dict):
                    continue
                em = str(item.get("email") or "").strip()
                uid = str(item.get("user_id") or "").strip()
                if em and uid:
                    result[em.casefold()] = uid
        except Exception:  # noqa: BLE001
            break
    return result


def send_open_id_card(
    open_id: str,
    title: str,
    content: str,
    template: str = "blue",
    *,
    card_builder: Any = None,
) -> str:
    """Send an interactive Card 2.0 direct message to a Feishu user by open_id.

    Returns the sent ``message_id``.
    """
    uid = str(open_id or "").strip()
    if not uid:
        raise ValueError("缺少目标用户的 open_id。")

    if callable(card_builder):
        card_payload = card_builder(title, content, template)
    else:
        card_payload = {
            "schema": "2.0",
            "config": {
                "wide_screen_mode": True,
                "width_mode": "fill",
                "update_multi": True,
                "enable_forward": True,
            },
            "header": {
                "template": template or "blue",
                "title": {"tag": "plain_text", "content": title or "WorkBuddy 通知"},
            },
            "body": {
                "elements": [
                    {"tag": "markdown", "content": str(content or "").strip() or "(无内容)"}
                ]
            },
        }

    data = api_request(
        "POST",
        "im/v1/messages",
        params={"receive_id_type": "open_id"},
        json_body={
            "receive_id": uid,
            "msg_type": "interactive",
            "content": json.dumps(card_payload, ensure_ascii=False),
        },
        auth="tenant",
    )
    return str(data.get("message_id") or "")
