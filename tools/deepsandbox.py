"""Read-only DeepSandbox (dbox) partition quota & resource monitoring client."""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "http://deepsandbox.example.internal"
DEFAULT_CREDENTIAL_FILE = BASE_DIR / "data" / "deepsandbox.yaml"
ALLOWED_METRIC_RANGES = frozenset({"30m", "1h", "3h", "6h", "12h", "24h", "1d", "2d", "48h", "7d", "168h"})


def _load_credentials(cred_file: str | Path | None = None) -> tuple[str, str, str]:
    """Load (base_url, access_key, secret_key) from env or local 0600 credential file."""
    env_url = os.environ.get("DEEPSANDBOX_BASE_URL", "").strip()
    env_ak = os.environ.get("DEEPSANDBOX_ACCESS_KEY", "").strip()
    env_sk = os.environ.get("DEEPSANDBOX_SECRET_KEY", "").strip()
    if env_ak and env_sk:
        return (env_url or DEFAULT_BASE_URL).rstrip("/"), env_ak, env_sk

    path = Path(cred_file) if cred_file else Path(os.environ.get("DEEPSANDBOX_CREDENTIAL_FILE", str(DEFAULT_CREDENTIAL_FILE)))
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            base_url = str(env_url or raw.get("base_url") or DEFAULT_BASE_URL).strip().rstrip("/")
            ak = str(env_ak or raw.get("access_key") or "").strip()
            sk = str(env_sk or raw.get("secret_key") or "").strip()
            if ak and sk:
                return base_url, ak, sk

    raise RuntimeError(
        "未配置 DeepSandbox 凭据：请在环境变量 DEEPSANDBOX_ACCESS_KEY / DEEPSANDBOX_SECRET_KEY "
        "或 data/deepsandbox.yaml 中配置。"
    )


def _build_aksk_headers(ak: str, sk: str, *, tenant_id: str = "ailab") -> dict[str, str]:
    """Build DeepSandbox IAM AK/SK HMAC headers (matches official /docs/63-user-projects-api/)."""
    body_sha = hashlib.sha256(
        json.dumps({"tenant_id": tenant_id}, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ts = str(int(time.time()))
    digest = hmac.new(
        hashlib.sha256(sk.encode("utf-8")).digest(),
        "\n".join(["POST", "/api/v1/auth/aksk/token", ts, body_sha]).encode("utf-8"),
        hashlib.sha256,
    ).digest()
    signature = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return {
        "Authorization": f"AKSK {ak}:{signature}",
        "X-IAM-Timestamp": ts,
        "X-IAM-Content-SHA256": body_sha,
    }


def list_projects(*, timeout: int = 15, cred_file: str | Path | None = None) -> dict[str, Any]:
    """Return current user's accessible DeepSandbox projects (partitions)."""
    base_url, ak, sk = _load_credentials(cred_file=cred_file)
    resp = requests.get(
        f"{base_url}/api/user/me",
        headers=_build_aksk_headers(ak, sk),
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"DeepSandbox /api/user/me 返回 HTTP {resp.status_code}: {resp.text[:200]}")
    payload = resp.json() if resp.text else {}
    data = payload.get("data") if isinstance(payload, dict) else {}
    raw_projects = (data.get("projects") or []) if isinstance(data, dict) else []
    projects = [
        {
            "id": str(p.get("id") or p.get("name") or "").strip(),
            "name": str(p.get("name") or p.get("id") or "").strip(),
            "display_name": str(p.get("displayName") or p.get("name") or p.get("id") or "").strip(),
            "role": str(p.get("role") or "").strip(),
        }
        for p in raw_projects
        if isinstance(p, dict) and (p.get("id") or p.get("name"))
    ]
    return {
        "ok": True,
        "base_url": base_url,
        "username": str((data or {}).get("username") or ""),
        "projects": projects,
    }


def _fetch_one_project_quota(
    base_url: str,
    ak: str,
    sk: str,
    project_id: str,
    *,
    top_users: int = 10,
    timeout: int = 15,
) -> dict[str, Any]:
    resp = requests.get(
        f"{base_url}/v1/resource-quotas",
        params={"project": project_id},
        headers={"OPEN-SANDBOX-API-KEY": f"{ak}:{sk}"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        resp = requests.get(
            f"{base_url}/api/resource-quotas",
            params={"project": project_id},
            headers=_build_aksk_headers(ak, sk),
            timeout=timeout,
        )
    if resp.status_code != 200:
        return {
            "project": project_id,
            "ok": False,
            "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
        }
    raw = resp.json() if resp.text else {}
    container = (raw.get("container") or {}) if isinstance(raw, dict) else {}
    quota = container.get("quota") or {}
    usage = container.get("usage") or {}
    pct = container.get("percent") or {}

    users_raw = [u for u in (raw.get("users") or []) if isinstance(u, dict)]
    users_out = [
        {
            "username": str(u.get("username") or "unknown"),
            "sandboxes": int(u.get("sandboxes") or 0),
            "cpu_request": round(float(u.get("cpuRequest") or 0.0), 1),
            "memory_gib": round(float(u.get("memoryRequest") or 0.0), 1),
            "cpu_percent": round(float(u.get("cpuPercent") or 0.0), 1),
            "memory_percent": round(float(u.get("memoryPercent") or 0.0), 1),
        }
        for u in users_raw[: max(1, min(int(top_users or 10), 50))]
    ]
    return {
        "project": str(raw.get("projectID") or project_id),
        "ok": True,
        "updated_at": str(container.get("updatedAt") or ""),
        "sandboxes_used": int(usage.get("sandboxes") or 0),
        "sandboxes_quota": int(quota.get("sandboxes") or 0),
        "sandboxes_percent": round(float(pct.get("sandboxes") or 0.0), 1),
        "cpu_used": round(float(usage.get("cpuRequest") or 0.0), 1),
        "cpu_quota": round(float(quota.get("cpuRequest") or 0.0), 1),
        "cpu_percent": round(float(pct.get("cpuRequest") or 0.0), 1),
        "memory_used_gib": round(float(usage.get("memoryRequest") or 0.0), 1),
        "memory_quota_gib": round(float(quota.get("memoryRequest") or 0.0), 1),
        "memory_percent": round(float(pct.get("memoryRequest") or 0.0), 1),
        "gpu_used": int(usage.get("gpu") or 0),
        "gpu_quota": int(quota.get("gpu") or 0),
        "gpu_percent": round(float(pct.get("gpu") or 0.0), 1),
        "total_users": len(users_raw),
        "users": users_out,
    }


def get_sandbox_quotas(
    project: str = "all",
    *,
    top_users: int = 10,
    timeout: int = 15,
    cred_file: str | Path | None = None,
) -> dict[str, Any]:
    """Query DeepSandbox partition resource quotas and per-user breakdown.

    ``project="all"`` returns all accessible partitions sorted by highest resource pressure.
    Passing a full or partial partition name (e.g. ``"security"``, ``"llmit"``, ``"rl1"``)
    filters to matching partition(s) and returns detailed per-user usage.
    """
    base_url, ak, sk = _load_credentials(cred_file=cred_file)
    proj_info = list_projects(timeout=timeout, cred_file=cred_file)
    all_projects = [p["id"] for p in proj_info["projects"] if p.get("id")]

    query = (project or "all").strip()
    if not query or query.lower() in ("all", "*", "全部", "所有"):
        target_ids = all_projects
    else:
        q_low = query.lower()
        exact = [pid for pid in all_projects if pid.lower() == q_low]
        if exact:
            target_ids = exact
        else:
            matched = [pid for pid in all_projects if q_low in pid.lower()]
            target_ids = matched if matched else [query]

    rows: list[dict[str, Any]] = []
    if len(target_ids) <= 1:
        for pid in target_ids:
            rows.append(_fetch_one_project_quota(base_url, ak, sk, pid, top_users=top_users, timeout=timeout))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(target_ids))) as pool:
            futs = [
                pool.submit(_fetch_one_project_quota, base_url, ak, sk, pid, top_users=top_users, timeout=timeout)
                for pid in target_ids
            ]
            for fut in futs:
                rows.append(fut.result())

    rows.sort(
        key=lambda r: (
            0 if r.get("ok") else 1,
            -max(float(r.get("memory_percent") or 0.0), float(r.get("cpu_percent") or 0.0)),
            -int(r.get("sandboxes_used") or 0),
            str(r.get("project") or ""),
        )
    )
    high_pressure = [
        r["project"]
        for r in rows
        if r.get("ok") and (float(r.get("memory_percent") or 0.0) >= 85.0 or float(r.get("cpu_percent") or 0.0) >= 85.0)
    ]
    return {
        "ok": True,
        "portal_url": f"{base_url}/portal/#resource-monitor",
        "username": proj_info.get("username") or "",
        "query": query or "all",
        "partition_count": len(rows),
        "high_pressure_partitions": high_pressure,
        "partitions": rows,
    }


_GIB = float(1024 ** 3)


def _normalize_range(range_window: str | None) -> str:
    val = str(range_window or "1h").strip().lower()
    return val if val in ALLOWED_METRIC_RANGES else "1h"


def _summarize_metric_points(points: list[dict[str, Any]], *, divisor: float = 1.0) -> dict[str, Any]:
    valid = [p for p in points if isinstance(p, dict)]
    if not valid:
        return {
            "request_avg": 0.0,
            "request_latest": 0.0,
            "limit_avg": 0.0,
            "usage_avg": 0.0,
            "usage_max": 0.0,
            "usage_latest": 0.0,
            "util_vs_request_percent": 0.0,
            "util_vs_limit_percent": 0.0,
        }
    reqs = [float(p.get("request") or 0.0) / divisor for p in valid]
    lims = [float(p.get("limit") or 0.0) / divisor for p in valid]
    usages = [float(p.get("usage") or 0.0) / divisor for p in valid]
    req_avg = sum(reqs) / len(reqs)
    lim_avg = sum(lims) / len(lims)
    usage_avg = sum(usages) / len(usages)
    usage_max = max(usages)
    util_req = (usage_avg / req_avg * 100.0) if req_avg > 0 else 0.0
    util_lim = (usage_avg / lim_avg * 100.0) if lim_avg > 0 else 0.0
    return {
        "request_avg": round(req_avg, 2),
        "request_latest": round(reqs[-1], 2),
        "limit_avg": round(lim_avg, 2),
        "usage_avg": round(usage_avg, 2),
        "usage_max": round(usage_max, 2),
        "usage_latest": round(usages[-1], 2),
        "util_vs_request_percent": round(util_req, 1),
        "util_vs_limit_percent": round(util_lim, 1),
    }


def _fetch_one_project_utilization(
    base_url: str,
    ak: str,
    sk: str,
    project_id: str,
    *,
    range_window: str = "1h",
    include_users: bool = True,
    top_users: int = 10,
    timeout: int = 15,
) -> dict[str, Any]:
    resp = requests.get(
        f"{base_url}/v1/resource-metrics",
        params={"project": project_id, "range": range_window},
        headers={"OPEN-SANDBOX-API-KEY": f"{ak}:{sk}"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        resp = requests.get(
            f"{base_url}/api/resource-metrics",
            params={"project": project_id, "range": range_window},
            headers=_build_aksk_headers(ak, sk),
            timeout=timeout,
        )
    if resp.status_code != 200:
        return {
            "project": project_id,
            "ok": False,
            "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
        }
    raw = resp.json() if resp.text else {}
    cpu_pts = ((raw.get("cpu") or {}).get("points") or []) if isinstance(raw, dict) else []
    mem_pts = ((raw.get("memory") or {}).get("points") or []) if isinstance(raw, dict) else []
    cpu_summary = _summarize_metric_points(cpu_pts, divisor=1.0)
    mem_summary = _summarize_metric_points(mem_pts, divisor=_GIB)

    users_out: list[dict[str, Any]] = []
    sandbox_count = 0
    users_total = 0
    if include_users:
        try:
            u_resp = requests.get(
                f"{base_url}/api/resource-metrics/user-level",
                params={"project": project_id, "range": range_window},
                headers=_build_aksk_headers(ak, sk),
                timeout=timeout,
            )
            if u_resp.status_code == 200 and u_resp.text:
                u_raw = u_resp.json() or {}
                sandbox_count = int(u_raw.get("sandboxCount") or 0)
                raw_users = [u for u in (u_raw.get("users") or []) if isinstance(u, dict)]
                users_total = int(u_raw.get("usersTotal") or len(raw_users))
                for u in raw_users:
                    uc = u.get("cpu") or {}
                    um = u.get("memory") or {}
                    c_req = float(uc.get("requestAvg") or 0.0)
                    c_use = float(uc.get("usageAvg") or 0.0)
                    c_max = float(uc.get("usageMax") or 0.0)
                    c_idle = float(uc.get("idleRatio") or 0.0)
                    m_req = float(um.get("requestAvg") or 0.0) / _GIB
                    m_use = float(um.get("usageAvg") or 0.0) / _GIB
                    m_max = float(um.get("usageMax") or 0.0) / _GIB
                    m_idle = float(um.get("idleRatio") or 0.0)
                    sbs = [s for s in (u.get("sandboxes") or []) if isinstance(s, dict)]
                    idle_sbs = sum(
                        1
                        for s in sbs
                        if float(s.get("cpuIdleRatio") or 0.0) >= 0.85
                        and float(s.get("memIdleRatio") or 0.0) >= 0.85
                    )
                    users_out.append(
                        {
                            "username": str(u.get("user") or u.get("username") or "unknown"),
                            "sandbox_count": int(u.get("sandboxCount") or len(sbs)),
                            "idle_sandbox_count": idle_sbs,
                            "cpu_request_avg": round(c_req, 1),
                            "cpu_usage_avg": round(c_use, 1),
                            "cpu_usage_max": round(c_max, 1),
                            "cpu_util_percent": round((c_use / c_req * 100.0) if c_req > 0 else 0.0, 1),
                            "cpu_idle_percent": round(c_idle * 100.0, 1),
                            "memory_request_gib": round(m_req, 1),
                            "memory_usage_gib": round(m_use, 1),
                            "memory_usage_max_gib": round(m_max, 1),
                            "memory_util_percent": round((m_use / m_req * 100.0) if m_req > 0 else 0.0, 1),
                            "memory_idle_percent": round(m_idle * 100.0, 1),
                        }
                    )
                users_out.sort(
                    key=lambda item: (
                        -float(item["cpu_request_avg"]),
                        -float(item["memory_request_gib"]),
                    )
                )
                users_out = users_out[: max(1, min(int(top_users or 10), 50))]
        except Exception:
            pass

    return {
        "project": str(raw.get("projectID") or project_id),
        "ok": True,
        "range": str(raw.get("range") or range_window),
        "step": str(raw.get("step") or ""),
        "sandbox_count": sandbox_count,
        "cpu": cpu_summary,
        "memory_gib": mem_summary,
        "total_users": users_total,
        "users": users_out,
    }


def get_sandbox_utilization(
    project: str = "all",
    *,
    range_window: str = "1h",
    sandbox_id: str = "",
    include_users: bool = True,
    top_users: int = 10,
    timeout: int = 15,
    cred_file: str | Path | None = None,
) -> dict[str, Any]:
    """Query real Prometheus CPU/memory utilization and user-level idle ratios from DeepSandbox.

    - Pass ``sandbox_id`` to inspect a single sandbox instance.
    - Otherwise pass ``project="all"`` or a partition name/keyword (e.g. ``"security"``, ``"llmit"``).
    """
    base_url, ak, sk = _load_credentials(cred_file=cred_file)
    norm_range = _normalize_range(range_window)
    sid = str(sandbox_id or "").strip()

    if sid:
        resp = requests.get(
            f"{base_url}/v1/sandboxes/{sid}/resource-metrics",
            params={"range": norm_range},
            headers={"OPEN-SANDBOX-API-KEY": f"{ak}:{sk}"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {
                "ok": False,
                "sandbox_id": sid,
                "range": norm_range,
                "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
            }
        raw = resp.json() if resp.text else {}
        cpu_pts = ((raw.get("cpu") or {}).get("points") or []) if isinstance(raw, dict) else []
        mem_pts = ((raw.get("memory") or {}).get("points") or []) if isinstance(raw, dict) else []
        return {
            "ok": True,
            "mode": "sandbox",
            "sandbox_id": str(raw.get("sandboxID") or sid),
            "project": str(raw.get("projectID") or ""),
            "cluster": str(raw.get("cluster") or ""),
            "range": str(raw.get("range") or norm_range),
            "step": str(raw.get("step") or ""),
            "cpu": _summarize_metric_points(cpu_pts, divisor=1.0),
            "memory_gib": _summarize_metric_points(mem_pts, divisor=_GIB),
        }

    proj_info = list_projects(timeout=timeout, cred_file=cred_file)
    all_projects = [p["id"] for p in proj_info["projects"] if p.get("id")]
    query = (project or "all").strip()
    if not query or query.lower() in ("all", "*", "全部", "所有"):
        target_ids = all_projects
    else:
        q_low = query.lower()
        exact = [pid for pid in all_projects if pid.lower() == q_low]
        if exact:
            target_ids = exact
        else:
            matched = [pid for pid in all_projects if q_low in pid.lower()]
            target_ids = matched if matched else [query]

    rows: list[dict[str, Any]] = []
    if len(target_ids) <= 1:
        for pid in target_ids:
            rows.append(
                _fetch_one_project_utilization(
                    base_url,
                    ak,
                    sk,
                    pid,
                    range_window=norm_range,
                    include_users=include_users,
                    top_users=top_users,
                    timeout=timeout,
                )
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(target_ids))) as pool:
            futs = [
                pool.submit(
                    _fetch_one_project_utilization,
                    base_url,
                    ak,
                    sk,
                    pid,
                    range_window=norm_range,
                    include_users=include_users,
                    top_users=top_users,
                    timeout=timeout,
                )
                for pid in target_ids
            ]
            for fut in futs:
                rows.append(fut.result())

    rows.sort(
        key=lambda r: (
            0 if r.get("ok") else 1,
            -float(((r.get("cpu") or {}).get("request_avg")) or 0.0),
            -float(((r.get("memory_gib") or {}).get("request_avg")) or 0.0),
            str(r.get("project") or ""),
        )
    )
    low_util = [
        r["project"]
        for r in rows
        if r.get("ok")
        and float(((r.get("cpu") or {}).get("request_avg")) or 0.0) >= 10.0
        and float(((r.get("cpu") or {}).get("util_vs_request_percent")) or 0.0) < 20.0
        and float(((r.get("memory_gib") or {}).get("util_vs_request_percent")) or 0.0) < 30.0
    ]
    return {
        "ok": True,
        "mode": "project",
        "portal_url": f"{base_url}/portal/#resource-monitor",
        "username": proj_info.get("username") or "",
        "query": query or "all",
        "range": norm_range,
        "partition_count": len(rows),
        "low_utilization_partitions": low_util,
        "partitions": rows,
    }
