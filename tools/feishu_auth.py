#!/usr/bin/env python3
"""Feishu User OAuth CLI: authorize once, auto-refresh user_access_token."""

from __future__ import annotations

import argparse
import datetime as dt
import http.server
import json
import os
import secrets
import sys
import urllib.parse
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.feishu_api import (
    DEFAULT_OAUTH_REDIRECT_URI,
    DEFAULT_OAUTH_SCOPES,
    FEISHU_AUTHORIZE_URL,
    _user_token_path,
    api_request,
    exchange_oauth_code,
    load_user_token_data,
    refresh_user_token,
)


def build_authorize_url(
    *,
    redirect_uri: str | None = None,
    scopes: str | None = None,
    state: str | None = None,
) -> tuple[str, str]:
    app_id = os.environ.get("FEISHU_APP_ID")
    if not app_id:
        raise RuntimeError("缺少 FEISHU_APP_ID 环境变量。")
    resolved_redirect = redirect_uri or os.environ.get(
        "FEISHU_OAUTH_REDIRECT_URI", DEFAULT_OAUTH_REDIRECT_URI
    )
    resolved_scopes = scopes or os.environ.get("FEISHU_OAUTH_SCOPES", DEFAULT_OAUTH_SCOPES)
    # Always include offline_access so Feishu returns a refresh_token.
    scope_tokens = resolved_scopes.split()
    if "offline_access" not in scope_tokens:
        scope_tokens.insert(0, "offline_access")
    resolved_state = state or secrets.token_urlsafe(16)
    query = urllib.parse.urlencode(
        {
            "client_id": app_id,
            "redirect_uri": resolved_redirect,
            "response_type": "code",
            "scope": " ".join(scope_tokens),
            "state": resolved_state,
        }
    )
    return f"{FEISHU_AUTHORIZE_URL}?{query}", resolved_state


def extract_code_from_input(code_or_url: str) -> str:
    raw = code_or_url.strip()
    if raw.startswith(("http://", "https://")) or "code=" in raw:
        parsed = urllib.parse.urlparse(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        codes = qs.get("code")
        if codes and codes[0]:
            return codes[0].strip()
        raise ValueError("未能从回调链接中解析出 `code` 参数。")
    return raw


def run_local_login(
    *,
    redirect_uri: str | None = None,
    scopes: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    resolved_redirect = redirect_uri or os.environ.get(
        "FEISHU_OAUTH_REDIRECT_URI", DEFAULT_OAUTH_REDIRECT_URI
    )
    url, expected_state = build_authorize_url(
        redirect_uri=resolved_redirect, scopes=scopes
    )
    parsed = urllib.parse.urlparse(resolved_redirect)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    expected_path = parsed.path or "/callback"

    captured: dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            req = urllib.parse.urlparse(self.path)
            if req.path != expected_path:
                self.send_response(404)
                self.end_headers()
                return
            qs = urllib.parse.parse_qs(req.query)
            code = (qs.get("code") or [""])[0]
            state = (qs.get("state") or [""])[0]
            err = (qs.get("error") or [""])[0]
            if err:
                captured["error"] = err
                body = f"<h3>Authorization failed: {err}</h3>".encode("utf-8")
                self.send_response(400)
            elif not code:
                captured["error"] = "missing_code"
                body = b"<h3>Missing authorization code.</h3>"
                self.send_response(400)
            elif state and state != expected_state:
                captured["error"] = "state_mismatch"
                body = b"<h3>State mismatch.</h3>"
                self.send_response(400)
            else:
                captured["code"] = code
                body = (
                    "<h3>WorkBuddy 飞书授权成功！</h3>"
                    "<p>你可以关闭此页面并返回飞书使用消息整理助手。</p>"
                ).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    print("请在浏览器打开以下链接完成飞书用户授权：\n", flush=True)
    print(url, flush=True)
    print(
        f"\n正在监听 {host}:{port}{expected_path}（超时 {timeout}s）...\n"
        "如果浏览器未自动连回本机，也可直接复制跳转后的完整地址运行：\n"
        f"  .venv/bin/python tools/feishu_auth.py exchange --url '<跳转后的完整URL>'\n",
        flush=True,
    )

    server = http.server.HTTPServer((host, port), _CallbackHandler)
    server.timeout = timeout
    try:
        server.handle_request()
    finally:
        server.server_close()

    if captured.get("error"):
        raise RuntimeError(f"授权回调失败：{captured['error']}")
    if not captured.get("code"):
        raise TimeoutError("等待飞书授权回调超时；可改用 `exchange --url` 手动完成。")

    return exchange_oauth_code(captured["code"], redirect_uri=resolved_redirect)


def get_status() -> dict[str, Any]:
    path = _user_token_path()
    data = load_user_token_data(path)
    if not data:
        return {"authorized": False, "token_file": str(path)}

    def _fmt(ts: int | float | None) -> str:
        if not ts:
            return ""
        return dt.datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")

    info: dict[str, Any] = {
        "authorized": True,
        "token_file": str(path),
        "scope": data.get("scope", ""),
        "has_refresh_token": bool(data.get("refresh_token")),
        "expires_at": _fmt(data.get("expires_at")),
        "refresh_expires_at": _fmt(data.get("refresh_expires_at")),
    }
    try:
        user = api_request("GET", "/authen/v1/user_info", auth="user")
        info["user"] = {
            "name": user.get("name"),
            "open_id": user.get("open_id"),
            "email": user.get("email"),
        }
    except Exception as exc:
        info["user_check_error"] = str(exc)
    return info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu User OAuth helper CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_url = sub.add_parser("url", help="Print the Feishu OAuth authorization URL")
    p_url.add_argument("--redirect-uri", default=None)
    p_url.add_argument("--scopes", default=None)

    p_login = sub.add_parser(
        "login", help="Start local callback listener and complete OAuth authorization"
    )
    p_login.add_argument("--redirect-uri", default=None)
    p_login.add_argument("--scopes", default=None)
    p_login.add_argument("--timeout", type=int, default=180)

    p_exchange = sub.add_parser(
        "exchange", help="Exchange an authorization code or full callback URL for tokens"
    )
    p_exchange.add_argument("--url", dest="code_or_url", required=True)
    p_exchange.add_argument("--redirect-uri", default=None)

    sub.add_parser("status", help="Show current user OAuth status")
    sub.add_parser("refresh", help="Refresh the saved user_access_token")
    sub.add_parser("logout", help="Delete the saved user OAuth token file")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "url":
            url, state = build_authorize_url(
                redirect_uri=args.redirect_uri, scopes=args.scopes
            )
            print(json.dumps({"authorize_url": url, "state": state}, ensure_ascii=False, indent=2))
        elif args.command == "login":
            record = run_local_login(
                redirect_uri=args.redirect_uri,
                scopes=args.scopes,
                timeout=args.timeout,
            )
            print(
                json.dumps(
                    {
                        "status": "authorized",
                        "scope": record.get("scope", ""),
                        "has_refresh_token": bool(record.get("refresh_token")),
                        "token_file": str(_user_token_path()),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "exchange":
            code = extract_code_from_input(args.code_or_url)
            record = exchange_oauth_code(code, redirect_uri=args.redirect_uri)
            print(
                json.dumps(
                    {
                        "status": "authorized",
                        "scope": record.get("scope", ""),
                        "has_refresh_token": bool(record.get("refresh_token")),
                        "token_file": str(_user_token_path()),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "status":
            print(json.dumps(get_status(), ensure_ascii=False, indent=2))
        elif args.command == "refresh":
            record = refresh_user_token()
            print(
                json.dumps(
                    {
                        "status": "refreshed",
                        "scope": record.get("scope", ""),
                        "expires_at": record.get("expires_at"),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "logout":
            path = _user_token_path()
            if path.exists():
                path.unlink()
            print(json.dumps({"status": "logged_out", "token_file": str(path)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
