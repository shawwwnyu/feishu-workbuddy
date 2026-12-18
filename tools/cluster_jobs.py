#!/usr/bin/env python3
"""Cluster job management tool (`rjob` / `rlaunch`) for Feishu WorkBuddy Bridge.

Modeled after `h-gpu-monitor/app/cluster.py` (using `brainpp.rjob.RJobClient` for
quota/task inspection and `rjob` stop, plus `brainctl`/`rlaunch` and `rjob` CLI
for submission and worker stop), scoped strictly to the configured targets:
  - `ailab-llmagent:llmagent_gpu`
  - `ailab-llmagent:llmagent_cpu_task`

When imported inside a virtualenv that does not have `brainpp` installed, SDK-backed
operations transparently delegate to `CLUSTER_BRAINPP_PYTHON` (default `/usr/bin/python3`)
running this same module as a JSON CLI, avoiding `.venv` dependency conflicts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from permissions import PermissionStore

logger = logging.getLogger("feishu-workbuddy.cluster")

PROM_BASE = "/kapi/prom.monitoring.kubebrain.io/api/v1"
DCGM_ROLLUP_METRIC = "sys:add_on:agent:node:dcgm"
WORKLOAD_LABELS = "exported_pod,creator,job_workload,kind,workload_type,node_group,psm"
AUTOOLCHAIN_USERS = frozenset({"autoolchain", "autotoolchain"})

DEFAULT_TENANT = os.environ.get("CLUSTER_TENANT", "ailab").strip() or "ailab"
DEFAULT_NAMESPACE = os.environ.get("CLUSTER_NAMESPACE", "ailab-llmagent").strip() or "ailab-llmagent"
DEFAULT_SITE = os.environ.get("KUBEBRAIN_SITE", "h").strip() or "h"
DEFAULT_BRAINPP_PYTHON = os.environ.get("CLUSTER_BRAINPP_PYTHON", "/usr/bin/python3").strip() or "/usr/bin/python3"
DEFAULT_RJOB_BIN = os.environ.get("CLUSTER_RJOB_BIN", "/usr/local/bin/rjob").strip() or "/usr/local/bin/rjob"
DEFAULT_RLAUNCH_BIN = os.environ.get("CLUSTER_RLAUNCH_BIN", "/kubebrain/rlaunch").strip() or "/kubebrain/rlaunch"
DEFAULT_BRAINCTL_BIN = os.environ.get("CLUSTER_BRAINCTL_BIN", "/kubebrain/brainctl").strip() or "/kubebrain/brainctl"

DEFAULT_OPERATOR_QUOTA_GROUPS: tuple[str, ...] = (
    "llmagent_cpu",
    "llmagent_cpu_task",
    "llmagent_gpu",
)
PROTECTED_OPERATOR_QUOTA_GROUPS: frozenset[str] = frozenset(
    {"systemquotagroup", "anonymousquotagroup"}
)
_OPERATOR_MUTATION_LOCK = threading.Lock()
_STORAGE_MUTATION_LOCK = threading.Lock()

STORAGE_GRANTABLE_MODES: tuple[str, ...] = ("READONLY", "READWRITE")
_STORAGE_MODE_ALIASES: dict[str, str] = {
    "ro": "READONLY",
    "r": "READONLY",
    "read": "READONLY",
    "readonly": "READONLY",
    "read_only": "READONLY",
    "read-only": "READONLY",
    "只读": "READONLY",
    "读": "READONLY",
    "rw": "READWRITE",
    "w": "READWRITE",
    "write": "READWRITE",
    "readwrite": "READWRITE",
    "read_write": "READWRITE",
    "read-write": "READWRITE",
    "读写": "READWRITE",
    "可写": "READWRITE",
}
_STORAGE_MODE_LABELS: dict[str, str] = {
    "READONLY": "只读",
    "READWRITE": "读写",
    "ADMIN": "管理员",
}
_EXTRA_PROTECTED_STORAGES: frozenset[str] = frozenset(
    s.strip().casefold()
    for s in os.environ.get("CLUSTER_PROTECTED_STORAGES", "").split(",")
    if s.strip()
)

ACTIVE_PHASES = {
    "running",
    "starting",
    "pending",
    "creating",
    "inqueue",
    "queued",
    "waiting",
    "created",
}

ALLOWED_TARGETS: dict[str, dict[str, Any]] = {
    "llmagent_gpu": {
        "namespace": DEFAULT_NAMESPACE,
        "quota_group": "llmagent_gpu",
        "label": f"{DEFAULT_NAMESPACE}:llmagent_gpu",
        "kind": "gpu",
        "private_machine": "group",
        "allow_rdma": True,
        "default_gpu": 1,
        "default_cpu_per_gpu": 16,
        "default_memory_mb_per_gpu": 200000,
        "default_image": os.environ.get("CLUSTER_DEFAULT_GPU_IMAGE", "registry.example.com/team/pytorch:latest"),
    },
    "llmagent_cpu_task": {
        "namespace": DEFAULT_NAMESPACE,
        "quota_group": "llmagent_cpu_task",
        "label": f"{DEFAULT_NAMESPACE}:llmagent_cpu_task",
        "kind": "cpu",
        "private_machine": None,
        "allow_rdma": False,
        "default_gpu": 0,
        "default_cpu": 8,
        "default_memory_mb": 16000,
        "default_image": os.environ.get("CLUSTER_DEFAULT_CPU_IMAGE", "registry.example.com/team/ml-base:latest"),
    },
}

_TARGET_ALIASES: dict[str, str] = {
    "llmagent_gpu": "llmagent_gpu",
    f"{DEFAULT_NAMESPACE}:llmagent_gpu": "llmagent_gpu",
    f"{DEFAULT_NAMESPACE}/llmagent_gpu": "llmagent_gpu",
    "gpu": "llmagent_gpu",
    "llmagent_cpu_task": "llmagent_cpu_task",
    f"{DEFAULT_NAMESPACE}:llmagent_cpu_task": "llmagent_cpu_task",
    f"{DEFAULT_NAMESPACE}/llmagent_cpu_task": "llmagent_cpu_task",
    "cpu": "llmagent_cpu_task",
    "cpu_task": "llmagent_cpu_task",
}

_QUANTITY_MULTIPLIERS: dict[str, Decimal] = {
    "": Decimal(1),
    "m": Decimal("0.001"),
    "k": Decimal(1000),
    "K": Decimal(1000),
    "M": Decimal(1000) ** 2,
    "G": Decimal(1000) ** 3,
    "T": Decimal(1000) ** 4,
    "Ki": Decimal(1024),
    "Mi": Decimal(1024) ** 2,
    "Gi": Decimal(1024) ** 3,
    "Ti": Decimal(1024) ** 4,
}

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,252}$")
_RJOB_SUBMIT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WORKER_NAME_RE = re.compile(r"\b(ws-[a-z0-9-]+-worker-[a-z0-9-]+|worker-[a-z0-9-]+)\b")


def current_brain_username() -> str:
    return (
        os.environ.get("CLUSTER_DEFAULT_USER")
        or os.environ.get("BRAIN_USERNAME")
        or os.environ.get("USER")
        or ""
    ).strip()


def default_gpfs_mount(username: str | None = None) -> str:
    user = (username or current_brain_username()).strip()
    if not user:
        return ""
    return f"gpfs://gpfs1/{user}:/mnt/shared-storage-user/{user}"


def normalize_quota_group(target: str) -> dict[str, Any]:
    raw = (target or "").strip().lower()
    key = _TARGET_ALIASES.get(raw)
    if not key:
        allowed = ", ".join(cfg["label"] for cfg in ALLOWED_TARGETS.values())
        raise ValueError(f"不支持的配额组 {target!r}，当前仅允许：{allowed}")
    return dict(ALLOWED_TARGETS[key])


def resolve_quota_groups(quota_group: str = "all") -> list[dict[str, Any]]:
    raw = (quota_group or "all").strip().lower()
    if raw in ("", "all", "*"):
        return [dict(cfg) for cfg in ALLOWED_TARGETS.values()]
    return [normalize_quota_group(raw)]


def parse_quantity_decimal(value: Any) -> Decimal:
    if value is None or value == "":
        return Decimal(0)
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))([A-Za-z]*)", str(value).strip())
    if not match:
        raise ValueError(f"无法解析资源数值：{value!r}")
    suffix = match.group(2)
    multiplier = _QUANTITY_MULTIPLIERS.get(suffix)
    if multiplier is None:
        raise ValueError(f"不支持的资源单位后缀：{suffix!r}")
    try:
        return Decimal(match.group(1)) * multiplier
    except InvalidOperation as exc:
        raise ValueError(f"无法解析资源数值：{value!r}") from exc


def parse_quantity_int(value: Any) -> int:
    return int(parse_quantity_decimal(value))


def bytes_to_gib(value: Any) -> float:
    raw = parse_quantity_decimal(value)
    return round(float(raw / Decimal(1024**3)), 1)


def parse_datetime_iso(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 100_000_000_000:
            ts /= 1000
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
    text = str(value).strip()
    if not text:
        return ""
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().isoformat(timespec="seconds")


def labels_resource_type(item: dict[str, Any]) -> str:
    meta = item.get("metadata") or {}
    labels = meta.get("labels") or {}
    return str(labels.get("kubebrain.brainpp.cn/resourcetype") or "")


def _resource_from_container_spec(spec: dict[str, Any], key: str, fallback_key: str = "") -> Decimal:
    total = Decimal(0)
    for container in spec.get("containers", []) or []:
        resources = container.get("resources") or {}
        limits = resources.get("limits") or {}
        requests = resources.get("requests") or {}
        raw = limits.get(key, requests.get(key))
        if raw is not None and raw != "":
            try:
                total += parse_quantity_decimal(raw)
            except ValueError:
                continue
    if total > 0:
        return total
    candidates = [
        spec.get("resources") or {},
        (spec.get("template") or {}).get("resources") or {},
    ]
    best = Decimal(0)
    for res in candidates:
        limits = res.get("limits") or {}
        requests = res.get("requests") or {}
        raw = (
            (res.get(fallback_key) if fallback_key else None)
            or limits.get(key)
            or requests.get(key)
        )
        if raw is not None and raw != "":
            try:
                best = max(best, parse_quantity_decimal(raw))
            except ValueError:
                continue
    return best


def _extract_rjob_resources(spec: dict[str, Any]) -> tuple[int, int, int, float]:
    """Return (total_replicas, total_gpus, total_cpus, total_memory_gib)."""
    task_specs = spec.get("taskSpecs") or {}
    if isinstance(task_specs, dict) and task_specs:
        total_replicas = 0
        total_gpus = Decimal(0)
        total_cpus = Decimal(0)
        total_mem = Decimal(0)
        for task in task_specs.values():
            if not isinstance(task, dict):
                continue
            reps = max(1, int(task.get("replicas") or 1))
            pod_spec = (task.get("template") or {}).get("spec") or {}
            total_replicas += reps
            total_gpus += reps * _resource_from_container_spec(pod_spec, "nvidia.com/gpu", "gpu")
            total_cpus += reps * _resource_from_container_spec(pod_spec, "cpu", "cpu")
            total_mem += reps * _resource_from_container_spec(pod_spec, "memory", "memory")
        return (
            total_replicas,
            int(total_gpus),
            int(total_cpus),
            round(float(total_mem / Decimal(1024**3)), 1),
        )
    # Fallback for replica-like or flat specs
    gpus = int(_resource_from_container_spec(spec, "nvidia.com/gpu", "gpu"))
    cpus = int(_resource_from_container_spec(spec, "cpu", "cpu"))
    mem_gib = round(float(_resource_from_container_spec(spec, "memory", "memory") / Decimal(1024**3)), 1)
    return 1, gpus, cpus, mem_gib


def _cluster_env() -> dict[str, str]:
    env = os.environ.copy()
    prefix = "/kubebrain:/usr/local/bin:/usr/bin:/bin"
    existing = env.get("PATH", "")
    env["PATH"] = f"{prefix}:{existing}" if existing else prefix
    return env


_SYSTEM_DIST_PATHS = (
    "/usr/local/lib/python3.10/dist-packages",
    "/usr/lib/python3/dist-packages",
)
_RJOB_CLIENT_LOCAL = threading.local()
_RJOB_CLIENT_TTL_SECONDS = 900.0
_TENANT_USERS_CACHE_LOCK = threading.Lock()
_TENANT_USERS_CACHE: dict[int, tuple[float, list[dict[str, str]]]] = {}
_TENANT_USERS_TTL_SECONDS = 300.0


def _ensure_system_brainpp_path() -> None:
    """Append system dist-packages to sys.path so .venv can import brainpp in-process."""
    for raw_dir in _SYSTEM_DIST_PATHS:
        if raw_dir not in sys.path and os.path.isdir(raw_dir):
            sys.path.append(raw_dir)


def _evict_thread_rjob_clients() -> None:
    """Clear thread-local cached RJobClient instances (e.g. after 401/connection reset)."""
    cache = getattr(_RJOB_CLIENT_LOCAL, "clients", None)
    if isinstance(cache, dict):
        cache.clear()


def _build_rjob_client(namespace: str = DEFAULT_NAMESPACE) -> Any:
    _ensure_system_brainpp_path()
    from brainpp.rjob import RJobClient  # type: ignore

    key_file_raw = os.environ.get("KUBEBRAIN_ACCESS_KEY_FILE", "").strip()
    secret_file_raw = os.environ.get("KUBEBRAIN_ACCESS_SECRET_FILE", "").strip()
    cache_key = (namespace, key_file_raw, secret_file_raw)
    now = time.monotonic()
    local_cache: dict[tuple[str, str, str], tuple[float, Any]] | None = getattr(
        _RJOB_CLIENT_LOCAL, "clients", None
    )
    if local_cache is None:
        local_cache = {}
        _RJOB_CLIENT_LOCAL.clients = local_cache
    cached = local_cache.get(cache_key)
    if cached is not None and (now - cached[0]) < _RJOB_CLIENT_TTL_SECONDS:
        return cached[1]

    credentials: dict[str, str] = {}
    if key_file_raw or secret_file_raw:
        if not key_file_raw or not secret_file_raw:
            raise RuntimeError("KUBEBRAIN_ACCESS_KEY_FILE 与 KUBEBRAIN_ACCESS_SECRET_FILE 必须同时配置。")
        access_key = Path(key_file_raw).read_text(encoding="utf-8").strip()
        secret_key = Path(secret_file_raw).read_text(encoding="utf-8").strip()
        if not access_key or not secret_key:
            raise RuntimeError("配置的 Kubebrain 凭据文件内容为空。")
        credentials = {"access_key": access_key, "secret_key": secret_key}
    client = RJobClient(namespace=namespace, **credentials)
    local_cache[cache_key] = (time.monotonic(), client)
    return client


def _has_brainpp_sdk() -> bool:
    _ensure_system_brainpp_path()
    try:
        import brainpp.rjob  # noqa: F401
        return True
    except ImportError:
        return False


def _delegate_to_system_python(subcmd: list[str], *, timeout: int = 60) -> dict[str, Any]:
    if not Path(DEFAULT_BRAINPP_PYTHON).exists():
        raise RuntimeError(
            f"当前 Python 环境缺少 `brainpp` SDK，且未找到系统 Python：{DEFAULT_BRAINPP_PYTHON}"
        )
    cmd = [DEFAULT_BRAINPP_PYTHON, str(Path(__file__).resolve()), *subcmd]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=_cluster_env(),
        timeout=timeout,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if stdout:
        try:
            payload = json.loads(stdout)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
    if proc.returncode != 0:
        raise RuntimeError(stderr or stdout or f"cluster_jobs helper exited with code {proc.returncode}")
    return {"output": stdout}


def _list_custom_objects(
    client: Any,
    group: str,
    version: str,
    namespace: str,
    plural: str,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        page = client.api.list_namespaced_custom_object(
            group=group,
            version=version,
            namespace=namespace,
            plural=plural,
            limit=500,
            _continue=token,
            **kwargs,
        )
        result.extend(page.get("items", []) or [])
        token = (page.get("metadata") or {}).get("continue")
        if not token:
            return result


def get_quota_info(
    quota_group: str = "all",
    *,
    client: Any = None,
) -> dict[str, Any]:
    """Query total/used/free GPU, CPU, and memory for allowed quota group(s)."""
    targets = resolve_quota_groups(quota_group)
    if client is None and not _has_brainpp_sdk():
        return _delegate_to_system_python(["quota", "--quota-group", quota_group])

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    groups_out: list[dict[str, Any]] = []
    for target in targets:
        ns = target["namespace"]
        qg = target["quota_group"]
        path = f"/kapis/quota.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{ns}/quotagroups"
        payload, _, _ = api_client.call_api(
            path,
            "GET",
            query_params=[("keywords", qg)],
            response_type="object",
            auth_settings=["BearerToken"],
            _return_http_data_only=False,
        )
        rows = ((payload.get("data") or {}).get("data") or []) if isinstance(payload, dict) else []
        matched = None
        for row in rows:
            grp = row.get("quotagroup") or {}
            if grp.get("name") == qg:
                matched = grp
                break
        if matched is None:
            groups_out.append(
                {
                    "target": target["label"],
                    "namespace": ns,
                    "quota_group": qg,
                    "kind": target["kind"],
                    "error": f"未查询到配额组 {qg}",
                }
            )
            continue

        total = matched.get("totalQuota") or {}
        used = matched.get("usedQuota") or {}
        members: list[str] = []
        for row in rows:
            grp = row.get("quotagroup") or {}
            if grp.get("name") == qg:
                members = sorted(
                    {
                        str(item.get("name"))
                        for item in (row.get("subjects") or [])
                        if isinstance(item, dict) and item.get("type") == "user" and item.get("name")
                    },
                    key=len,
                    reverse=True,
                )
                break
        total_gpus = parse_quantity_int(total.get("gpu", 0))
        used_gpus = parse_quantity_int(used.get("gpu", 0))
        total_cpus = parse_quantity_int(total.get("cpu", 0))
        used_cpus = parse_quantity_int(used.get("cpu", 0))
        total_mem_gib = bytes_to_gib(total.get("memory", 0))
        used_mem_gib = bytes_to_gib(used.get("memory", 0))

        groups_out.append(
            {
                "target": target["label"],
                "namespace": ns,
                "quota_group": qg,
                "kind": target["kind"],
                "total_gpus": total_gpus,
                "used_gpus": used_gpus,
                "free_gpus": max(0, total_gpus - used_gpus),
                "total_cpus": total_cpus,
                "used_cpus": used_cpus,
                "free_cpus": max(0, total_cpus - used_cpus),
                "total_memory_gib": total_mem_gib,
                "used_memory_gib": used_mem_gib,
                "free_memory_gib": round(max(0.0, total_mem_gib - used_mem_gib), 1),
                "members": members,
            }
        )

    result: dict[str, Any] = {
        "namespace": DEFAULT_NAMESPACE,
        "current_user": current_brain_username(),
        "quota_groups": groups_out,
    }

    # If a weekly whitelist is configured and llmagent_gpu was queried live, automatically
    # attach whitelisted-vs-idle GPU usage breakdown so GPU usage queries include both.
    has_gpu_qg = any(g.get("quota_group") == "llmagent_gpu" for g in groups_out)
    if client is None and has_gpu_qg:
        try:
            wl = load_kill_whitelist()
            if wl.get("quota_groups") or wl.get("usernames"):
                wl_chk = manage_kill_whitelist(
                    action="check",
                    quota_group="llmagent_gpu",
                    client=rjob_client,
                )
                if wl_chk.get("ok"):
                    result["whitelist_usage"] = {
                        "summary_line": wl_chk.get("summary_line", ""),
                        "note": wl_chk.get("note", ""),
                        "updated_at": wl_chk.get("updated_at", ""),
                        "total_quota_gpus": wl_chk.get("total_quota_gpus", 0),
                        "total_running_gpus": wl_chk.get("total_running_gpus", 0),
                        "whitelisted_used_gpus": wl_chk.get("whitelisted_used_gpus", 0),
                        "quota_status": wl_chk.get("quota_status") or [],
                        "unlimited_users_usage": wl_chk.get("unlimited_users_usage") or [],
                        "idle_tasks_gpus": wl_chk.get("idle_tasks_gpus", 0),
                        "idle_tasks_count": wl_chk.get("idle_tasks_count", 0),
                        "idle_tasks_users": wl_chk.get("idle_tasks_users") or [],
                        "starting_tasks": wl_chk.get("starting_tasks") or [],
                        "starting_gpus": wl_chk.get("starting_gpus", 0),
                    }
        except Exception:  # noqa: BLE001
            pass

    return result


def _summarize_rjob(raw: dict[str, Any], quota_group: str) -> dict[str, Any]:
    meta = raw.get("metadata") or {}
    labels = meta.get("labels") or {}
    annotations = meta.get("annotations") or {}
    spec = raw.get("spec") or {}
    status = raw.get("status") or {}

    name = str(meta.get("name") or "")
    creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown")
    phase = str(status.get("phase") or status.get("state") or "Unknown")
    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
        phase = "Stopped"
    replicas, gpus, cpus, mem_gib = _extract_rjob_resources(spec)
    priority = annotations.get("volcano.brainpp.cn/priority") or labels.get("volcano.brainpp.cn/priority")
    return {
        "source": "rjob",
        "name": name,
        "display_name": str(annotations.get("kubebrain.brainpp.cn/showname") or name),
        "namespace": str(meta.get("namespace") or DEFAULT_NAMESPACE),
        "quota_group": quota_group,
        "creator": creator,
        "phase": phase,
        "replicas": replicas,
        "gpus": gpus,
        "cpus": cpus,
        "memory_gib": mem_gib,
        "priority": int(priority) if str(priority or "").isdigit() else None,
        "node_name": "",
        "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
    }


def _summarize_rlaunch(raw: dict[str, Any], quota_group: str) -> dict[str, Any] | None:
    if labels_resource_type(raw) != "worker":
        return None
    meta = raw.get("metadata") or {}
    labels = meta.get("labels") or {}
    spec = raw.get("spec") or {}
    status = raw.get("status") or {}

    name = str(meta.get("name") or "")
    if not name:
        return None
    creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown")
    phase = str(status.get("phase") or status.get("state") or "Unknown")
    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
        phase = "Stopped"
    gpus = int(_resource_from_container_spec(spec, "nvidia.com/gpu", "gpu"))
    cpus = int(_resource_from_container_spec(spec, "cpu", "cpu"))
    mem_gib = round(float(_resource_from_container_spec(spec, "memory", "memory") / Decimal(1024**3)), 1)
    node_name = str(status.get("nodeName") or spec.get("nodeName") or "")
    return {
        "source": "rlaunch",
        "name": name,
        "display_name": str(labels.get("workspace.brainpp.cn/name") or name),
        "namespace": str(meta.get("namespace") or DEFAULT_NAMESPACE),
        "quota_group": quota_group,
        "creator": creator,
        "phase": phase,
        "replicas": 1,
        "gpus": gpus,
        "cpus": cpus,
        "memory_gib": mem_gib,
        "priority": None,
        "node_name": node_name,
        "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
    }


def list_tasks(
    quota_group: str = "all",
    task_type: str = "all",
    username: str = "mine",
    include_inactive: bool = False,
    limit: int = 50,
    *,
    client: Any = None,
) -> dict[str, Any]:
    """List rjob and/or rlaunch tasks across allowed quota group(s)."""
    targets = resolve_quota_groups(quota_group)
    normalized_type = (task_type or "all").strip().lower()
    if normalized_type not in ("all", "rjob", "rlaunch"):
        raise ValueError(f"不支持的 task_type={task_type!r}，仅支持 all / rjob / rlaunch。")

    if client is None and not _has_brainpp_sdk():
        args = [
            "list",
            "--quota-group",
            quota_group,
            "--task-type",
            normalized_type,
            "--username",
            username or "mine",
            "--limit",
            str(limit),
        ]
        if include_inactive:
            args.append("--include-inactive")
        return _delegate_to_system_python(args)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)

    user_filter_raw = (username or "mine").strip()
    if user_filter_raw.lower() in ("mine", "me", "self"):
        user_filter = current_brain_username().lower()
    elif user_filter_raw.lower() in ("all", "*"):
        user_filter = ""
    else:
        user_filter = user_filter_raw.lower()

    tasks: list[dict[str, Any]] = []
    for target in targets:
        ns = target["namespace"]
        qg = target["quota_group"]
        selector = f"quotagroup.brainpp.cn/quotagroup={qg}"
        if user_filter:
            selector = f"{selector},kubebrain.brainpp.cn/creator={user_filter}"

        if normalized_type in ("all", "rjob"):
            raw_rjobs = (
                _list_active_rjobs_fast(rjob_client, qg, state="all")
                if not include_inactive and not user_filter
                else _list_custom_objects(
                    rjob_client, "rjob.brainpp.cn", "v1alpha1", ns, "rjobs", label_selector=selector
                )
            )
            for raw in raw_rjobs:
                item = _summarize_rjob(raw, qg)
                if not include_inactive and item["phase"].casefold() not in ACTIVE_PHASES:
                    continue
                if user_filter and item["creator"].lower() != user_filter:
                    continue
                tasks.append(item)

        if normalized_type in ("all", "rlaunch"):
            for raw in _list_custom_objects(
                rjob_client, "workspace.brainpp.cn", "v1alpha1", ns, "processes", label_selector=selector
            ):
                item = _summarize_rlaunch(raw, qg)
                if item is None:
                    continue
                if not include_inactive and item["phase"].casefold() not in ACTIVE_PHASES:
                    continue
                if user_filter and item["creator"].lower() != user_filter:
                    continue
                tasks.append(item)

    tasks.sort(key=lambda t: t.get("created_at") or "", reverse=True)
    clamped = max(1, min(int(limit or 50), 200))
    return {
        "namespace": DEFAULT_NAMESPACE,
        "quota_groups": [t["label"] for t in targets],
        "task_type": normalized_type,
        "username_filter": user_filter or "all",
        "include_inactive": bool(include_inactive),
        "total": len(tasks),
        "tasks": tasks[:clamped],
    }


def get_task(
    task_type: str,
    name: str,
    *,
    include_logs: bool = False,
    tail_lines: int = 80,
    client: Any = None,
) -> dict[str, Any]:
    """Get detail (and optional logs for rjob) for a specific rjob or rlaunch worker."""
    kind = (task_type or "").strip().lower()
    if kind not in ("rjob", "rlaunch"):
        raise ValueError("task_type 仅支持 rjob 或 rlaunch。")
    clean_name = (name or "").strip()
    if not _NAME_RE.fullmatch(clean_name):
        raise ValueError(f"无效任务名：{name!r}")

    if client is None and not _has_brainpp_sdk():
        args = ["get", "--task-type", kind, "--name", clean_name, "--tail", str(tail_lines)]
        if include_logs:
            args.append("--logs")
        return _delegate_to_system_python(args)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    raw = rjob_client.api.get_namespaced_custom_object(
        group="rjob.brainpp.cn" if kind == "rjob" else "workspace.brainpp.cn",
        version="v1alpha1",
        namespace=DEFAULT_NAMESPACE,
        plural="rjobs" if kind == "rjob" else "processes",
        name=clean_name,
        _request_timeout=15,
    )
    meta = raw.get("metadata") or {}
    labels = meta.get("labels") or {}
    qg = str(labels.get("quotagroup.brainpp.cn/quotagroup") or "")
    if qg not in ALLOWED_TARGETS:
        raise ValueError(f"任务 {clean_name} 所属配额组 {qg!r} 不在允许范围内。")

    summary = _summarize_rjob(raw, qg) if kind == "rjob" else _summarize_rlaunch(raw, qg)
    if summary is None:
        raise ValueError(f"目标 {clean_name} 不是有效的 rlaunch worker。")

    if kind == "rjob" and not summary.get("node_name"):
        phase_low = str(summary.get("phase") or "").strip().casefold()
        if phase_low in ACTIVE_PHASES:
            nodes_map = _fetch_active_rjob_nodes(
                rjob_client, qg, rjob_names=[clean_name], namespace=DEFAULT_NAMESPACE
            )
            nodes = sorted(nodes_map.get(clean_name) or [])
            if nodes:
                summary["node_name"] = ",".join(nodes)
                summary["nodes"] = nodes

    status = raw.get("status") or {}
    conditions = [
        {
            "type": c.get("type"),
            "status": c.get("status"),
            "reason": c.get("reason"),
            "message": str(c.get("message") or "")[:300],
        }
        for c in (status.get("conditions") or [])
        if isinstance(c, dict)
    ]
    result: dict[str, Any] = {
        "task": summary,
        "conditions": conditions,
        "message": str(status.get("message") or "")[:500],
    }

    if include_logs and kind == "rjob":
        proc = subprocess.run(
            [DEFAULT_RJOB_BIN, "logs", clean_name, "--namespace", DEFAULT_NAMESPACE],
            capture_output=True,
            text=True,
            env=_cluster_env(),
            timeout=30,
            check=False,
        )
        lines = (proc.stdout or proc.stderr or "").splitlines()
        max_lines = max(10, min(int(tail_lines or 80), 300))
        result["logs_tail"] = "\n".join(lines[-max_lines:])
    elif include_logs and kind == "rlaunch":
        result["logs_tail"] = "rlaunch worker 日志请在控制台 Worker 详情页查看，或通过 SSH 登录容器查看。"

    return result


def get_tasks_batch(
    items: list[tuple[str, str]],
    *,
    client: Any = None,
) -> dict[str, dict[str, Any]]:
    """Fetch details for multiple (task_type, name) pairs reusing a single RJobClient / subprocess."""
    normalized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_type, raw_name in items:
        kind = (raw_type or "").strip().lower()
        clean_name = (raw_name or "").strip()
        if kind not in ("rjob", "rlaunch") or not clean_name:
            continue
        pair = (kind, clean_name)
        if pair not in seen:
            seen.add(pair)
            normalized.append(pair)
    if not normalized:
        return {}

    if client is None and not _has_brainpp_sdk():
        spec = ",".join(f"{k}:{n}" for k, n in normalized)
        payload = _delegate_to_system_python(["get-batch", "--items", spec])
        results = payload.get("results")
        return results if isinstance(results, dict) else {}

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    out: dict[str, dict[str, Any]] = {}
    for kind, clean_name in normalized:
        key = f"{kind}:{clean_name}"
        try:
            detail = get_task(kind, clean_name, include_logs=False, client=rjob_client)
            out[key] = {"ok": True, "detail": detail}
        except Exception as exc:  # noqa: BLE001
            out[key] = {"ok": False, "error": str(exc)}
    return out


def _resolve_real_username(creator: str, names: tuple[str, ...], members: list[str]) -> str:
    """Resolve real owner for autoolchain-submitted workloads (referencing h-gpu-monitor)."""
    clean_creator = (creator or "").strip()
    if clean_creator and clean_creator.lower() not in AUTOOLCHAIN_USERS:
        return clean_creator
    haystack = "-".join(n for n in names if n).lower()
    for member in members:
        ml = member.lower()
        if ml in AUTOOLCHAIN_USERS:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(ml)}(?![a-z0-9])", haystack):
            return member
    for pattern in (
        r"--(?P<user>[a-z][a-z0-9_.]{1,31})-\d+(?:-|$)",
        r"(?:^|-)(?P<user>[a-z][a-z0-9_.]{1,31})-yidian(?:-|$)",
    ):
        match = re.search(pattern, haystack)
        if match and match.group("user") not in AUTOOLCHAIN_USERS:
            return match.group("user")
    return clean_creator or "unknown"


def _prom_instant_query(api_client: Any, query: str) -> list[dict[str, Any]]:
    payload, _, _ = api_client.call_api(
        f"{PROM_BASE}/query",
        "GET",
        query_params=[("query", query)],
        response_type="object",
        auth_settings=["BearerToken"],
        _return_http_data_only=False,
    )
    return ((payload.get("data") or {}).get("result") or []) if isinstance(payload, dict) else []


def _classify_dcgm_source(labels: dict[str, Any]) -> str:
    kind = str(labels.get("kind") or "").strip().lower()
    wl_type = str(labels.get("workload_type") or "").strip().lower()
    if kind in {"rjob", "replica"} or wl_type == "rjob":
        return "rjob"
    if kind in {"rlaunch", "process"} or wl_type in {"rlaunch", "workspace"}:
        return "rlaunch"
    return kind or wl_type or "unknown"


def _task_family_key(task_name: str) -> str:
    """Collapse numeric/hash suffixes so batch jobs like `deploy-api-foo-20426-yidian-d2594` group cleanly."""
    collapsed = re.sub(r"-\d{3,}-[a-z0-9-]+$", "-*", task_name)
    collapsed = re.sub(r"-\d{8}-\d{6}-[a-f0-9]+$", "-*", collapsed)
    collapsed = re.sub(r"-r\d+-gpu-[a-f0-9-]+$", "-r*-gpu-*", collapsed)
    return collapsed


def get_low_gpu_util_tasks(
    quota_group: str = "llmagent_gpu",
    *,
    hours: float = 3.0,
    util_threshold: float = 20.0,
    min_run_hours: float | None = None,
    active_only: bool = True,
    min_gpus: int = 1,
    username: str = "",
    limit: int = 10,
    client: Any = None,
) -> dict[str, Any]:
    """Query low GPU-utilization workloads on a GPU quota group over the last N hours via Prometheus DCGM.

    By default (`min_run_hours=None`), requires each flagged task to have been continuously running
    for at least `hours` (default >= 3h) so newly started / warming-up jobs are not falsely flagged.
    """
    target = normalize_quota_group(quota_group)
    if target["kind"] != "gpu":
        raise ValueError(f"配额组 {target['label']} 不是 GPU 配额组，无法统计 GPU 利用率。")

    hours_val = max(0.25, min(float(hours or 3.0), 72.0))
    window_minutes = max(15, int(round(hours_val * 60)))
    threshold = max(0.0, min(float(util_threshold if util_threshold is not None else 20.0), 100.0))
    effective_min_run = (
        hours_val
        if min_run_hours is None and active_only
        else max(0.0, min(float(min_run_hours or 0.0), 72.0))
    )
    min_gpu_count = max(1, int(min_gpus or 1))
    clamped_limit = max(1, min(int(limit or 10), 100))
    user_filter = (username or "").strip().lower()
    if user_filter in ("all", "*"):
        user_filter = ""

    if client is None and not _has_brainpp_sdk():
        args = [
            "low-util",
            "--quota-group",
            target["quota_group"],
            "--hours",
            str(hours_val),
            "--threshold",
            str(threshold),
            "--min-run-hours",
            str(effective_min_run),
            "--min-gpus",
            str(min_gpu_count),
            "--limit",
            str(clamped_limit),
        ]
        if user_filter:
            args.extend(["--username", user_filter])
        if not active_only:
            args.append("--include-finished")
        return _delegate_to_system_python(args)

    rjob_client = client or _build_rjob_client(target["namespace"])
    api_client = rjob_client.api.api_client

    members: list[str] = []
    try:
        q_info = get_quota_info(target["quota_group"], client=rjob_client)
        groups = q_info.get("quota_groups") or []
        if groups and isinstance(groups[0].get("members"), list):
            members = list(groups[0]["members"])
    except Exception:
        members = []

    def _selector(metric: str) -> str:
        return (
            f'dcgm_metric_name="{metric}",'
            f'exported_namespace="{target["namespace"]}",'
            f'psm="{target["quota_group"]}",'
            'zs_job_type!="rjob-idle",job_workload!=""'
        )

    temp_sel = _selector("DCGM_FI_DEV_GPU_TEMP")
    util_sel = _selector("DCGM_FI_DEV_GPU_UTIL")
    power_sel = _selector("DCGM_FI_DEV_POWER_USAGE")

    active_rows = _prom_instant_query(
        api_client, f"count by ({WORKLOAD_LABELS}) ({DCGM_ROLLUP_METRIC}{{{temp_sel}}})"
    )
    util_rows = _prom_instant_query(
        api_client,
        f"avg by ({WORKLOAD_LABELS}) (avg_over_time({DCGM_ROLLUP_METRIC}{{{util_sel}}}[{window_minutes}m]))",
    )
    power_rows = _prom_instant_query(
        api_client,
        f"avg by ({WORKLOAD_LABELS}) (avg_over_time({DCGM_ROLLUP_METRIC}{{{power_sel}}}[{window_minutes}m]))",
    )

    # Verify which pods were already running `effective_min_run` hours ago (10m scrape tolerance).
    mature_pods: set[str] | None = None
    if effective_min_run > 0:
        min_run_minutes = max(1, int(round(effective_min_run * 60)))
        tol = min(10, max(1, min_run_minutes // 3))
        offset_m = max(1, min_run_minutes - tol)
        mature_rows = _prom_instant_query(
            api_client,
            f"count by (exported_pod) (max_over_time({DCGM_ROLLUP_METRIC}{{{temp_sel}}}[{tol}m] offset {offset_m}m))",
        )
        mature_pods = {
            str((r.get("metric") or {}).get("exported_pod") or "")
            for r in mature_rows
            if (r.get("metric") or {}).get("exported_pod")
        }

    active_gpu_by_pod: dict[str, tuple[int, dict[str, Any]]] = {}
    for row in active_rows:
        labels = row.get("metric") or {}
        pod = str(labels.get("exported_pod") or "")
        val = (row.get("value") or [None, None])[1]
        if not pod or val is None:
            continue
        try:
            cnt = int(round(float(val)))
        except (TypeError, ValueError):
            continue
        if cnt > 0:
            active_gpu_by_pod[pod] = (cnt, labels)

    if not active_only:
        hist_cnt_rows = _prom_instant_query(
            api_client,
            f"count by ({WORKLOAD_LABELS}) (avg_over_time({DCGM_ROLLUP_METRIC}{{{temp_sel}}}[{window_minutes}m]))",
        )
        for row in hist_cnt_rows:
            labels = row.get("metric") or {}
            pod = str(labels.get("exported_pod") or "")
            val = (row.get("value") or [None, None])[1]
            if not pod or pod in active_gpu_by_pod or val is None:
                continue
            try:
                cnt = int(round(float(val)))
            except (TypeError, ValueError):
                continue
            if cnt > 0:
                active_gpu_by_pod[pod] = (cnt, labels)

    power_by_pod: dict[str, float] = {}
    for row in power_rows:
        pod = str((row.get("metric") or {}).get("exported_pod") or "")
        val = (row.get("value") or [None, None])[1]
        if pod and val is not None:
            try:
                power_by_pod[pod] = float(val)
            except (TypeError, ValueError):
                continue

    util_by_pod: dict[str, tuple[float, dict[str, Any]]] = {}
    for row in util_rows:
        labels = row.get("metric") or {}
        pod = str(labels.get("exported_pod") or "")
        val = (row.get("value") or [None, None])[1]
        if not pod or val is None:
            continue
        try:
            util_by_pod[pod] = (float(val), labels)
        except (TypeError, ValueError):
            continue

    # Aggregate workers into task-level rows (weighted by GPU count).
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for pod, (gpu_cnt, active_labels) in active_gpu_by_pod.items():
        util_entry = util_by_pod.get(pod)
        if util_entry is None:
            continue
        util_val, util_labels = util_entry
        labels = active_labels or util_labels
        task_name = str(labels.get("job_workload") or pod)
        creator = str(labels.get("creator") or "unknown")
        source = _classify_dcgm_source(labels)
        username = _resolve_real_username(creator, (pod, task_name), members)
        key = (source, task_name, username)

        bucket = grouped.get(key)
        if bucket is None:
            bucket = {
                "source": source,
                "task_name": task_name,
                "username": username,
                "creator": creator,
                "gpus": 0,
                "worker_count": 0,
                "workers": [],
                "_mature": False,
                "_util_num": 0.0,
                "_power_num": 0.0,
                "_power_gpus": 0,
            }
            grouped[key] = bucket

        bucket["gpus"] += gpu_cnt
        bucket["worker_count"] += 1
        if mature_pods is None or pod in mature_pods:
            bucket["_mature"] = True
        if len(bucket["workers"]) < 5:
            bucket["workers"].append(pod)
        bucket["_util_num"] += util_val * gpu_cnt
        if pod in power_by_pod:
            bucket["_power_num"] += power_by_pod[pod] * gpu_cnt
            bucket["_power_gpus"] += gpu_cnt

    all_tasks: list[dict[str, Any]] = []
    for bucket in grouped.values():
        gpus = int(bucket["gpus"])
        if gpus < min_gpu_count:
            continue
        if user_filter and bucket["username"].lower() != user_filter:
            continue
        avg_util = round(bucket["_util_num"] / gpus, 1)
        avg_power = (
            round(bucket["_power_num"] / bucket["_power_gpus"], 1)
            if bucket["_power_gpus"] > 0
            else None
        )
        all_tasks.append(
            {
                "source": bucket["source"],
                "task_name": bucket["task_name"],
                "username": bucket["username"],
                "creator": bucket["creator"],
                "gpus": gpus,
                "worker_count": bucket["worker_count"],
                "ran_min_hours": bool(bucket["_mature"]),
                "avg_gpu_util_pct": avg_util,
                "avg_power_watts": avg_power,
                "sample_workers": bucket["workers"],
            }
        )

    eligible_tasks = [t for t in all_tasks if t["ran_min_hours"]]
    young_tasks = [t for t in all_tasks if not t["ran_min_hours"]]
    low_tasks = [t for t in eligible_tasks if t["avg_gpu_util_pct"] < threshold]
    low_tasks.sort(key=lambda t: (-t["gpus"], t["avg_gpu_util_pct"], t["task_name"]))

    # Per-user summary includes BOTH full-user totals (matching h-gpu-monitor) and mature low-util subset.
    by_user_map: dict[str, dict[str, Any]] = {}
    for t in all_tasks:
        u = t["username"]
        entry = by_user_map.setdefault(
            u,
            {
                "username": u,
                "total_tasks": 0,
                "total_gpus": 0,
                "_all_util_num": 0.0,
                "_all_power_num": 0.0,
                "_all_power_gpus": 0,
                "low_util_tasks": 0,
                "low_util_gpus": 0,
                "_low_util_num": 0.0,
            },
        )
        entry["total_tasks"] += 1
        entry["total_gpus"] += t["gpus"]
        entry["_all_util_num"] += t["avg_gpu_util_pct"] * t["gpus"]
        if t["avg_power_watts"] is not None:
            entry["_all_power_num"] += t["avg_power_watts"] * t["gpus"]
            entry["_all_power_gpus"] += t["gpus"]
        if t["ran_min_hours"] and t["avg_gpu_util_pct"] < threshold:
            entry["low_util_tasks"] += 1
            entry["low_util_gpus"] += t["gpus"]
            entry["_low_util_num"] += t["avg_gpu_util_pct"] * t["gpus"]

    by_user = [
        {
            "username": e["username"],
            "total_tasks": e["total_tasks"],
            "total_gpus": e["total_gpus"],
            "overall_avg_gpu_util_pct": round(e["_all_util_num"] / e["total_gpus"], 1) if e["total_gpus"] else 0.0,
            "overall_avg_power_watts": (
                round(e["_all_power_num"] / e["_all_power_gpus"], 1) if e["_all_power_gpus"] else None
            ),
            "low_util_tasks": e["low_util_tasks"],
            "low_util_gpus": e["low_util_gpus"],
            "low_util_avg_gpu_util_pct": (
                round(e["_low_util_num"] / e["low_util_gpus"], 1) if e["low_util_gpus"] else 0.0
            ),
        }
        for e in by_user_map.values()
        if e["low_util_tasks"] > 0
    ]
    by_user.sort(key=lambda x: (-x["low_util_gpus"], -x["total_gpus"], x["username"]))

    # Compact family-folded view for batch jobs (e.g. 25 `deploy-api-dave-dispatch-*` tasks -> 1 row).
    fam_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for t in low_tasks:
        fam_key = (t["username"], t["source"], _task_family_key(t["task_name"]))
        f = fam_map.setdefault(
            fam_key,
            {
                "username": t["username"],
                "source": t["source"],
                "pattern": fam_key[2],
                "task_count": 0,
                "gpus": 0,
                "_util_num": 0.0,
                "_power_num": 0.0,
                "_power_gpus": 0,
                "example_task": t["task_name"],
            },
        )
        f["task_count"] += 1
        f["gpus"] += t["gpus"]
        f["_util_num"] += t["avg_gpu_util_pct"] * t["gpus"]
        if t["avg_power_watts"] is not None:
            f["_power_num"] += t["avg_power_watts"] * t["gpus"]
            f["_power_gpus"] += t["gpus"]
    compact_groups = [
        {
            "username": f["username"],
            "source": f["source"],
            "name_or_pattern": f["example_task"] if f["task_count"] == 1 else f["pattern"],
            "task_count": f["task_count"],
            "gpus": f["gpus"],
            "avg_gpu_util_pct": round(f["_util_num"] / f["gpus"], 1) if f["gpus"] else 0.0,
            "avg_power_watts": round(f["_power_num"] / f["_power_gpus"], 1) if f["_power_gpus"] else None,
        }
        for f in fam_map.values()
    ]
    compact_groups.sort(key=lambda x: (-x["gpus"], x["avg_gpu_util_pct"], x["name_or_pattern"]))

    shown_tasks = low_tasks[:clamped_limit]
    return {
        "target": target["label"],
        "namespace": target["namespace"],
        "quota_group": target["quota_group"],
        "window_hours": hours_val,
        "min_run_hours": effective_min_run,
        "util_threshold_pct": threshold,
        "active_only": bool(active_only),
        "username_filter": user_filter or "all",
        "scanned_tasks": len(all_tasks),
        "scanned_gpus": sum(t["gpus"] for t in all_tasks),
        "eligible_tasks": len(eligible_tasks),
        "eligible_gpus": sum(t["gpus"] for t in eligible_tasks),
        "skipped_young_tasks": len(young_tasks),
        "skipped_young_gpus": sum(t["gpus"] for t in young_tasks),
        "low_util_task_count": len(low_tasks),
        "low_util_gpus": sum(t["gpus"] for t in low_tasks),
        "by_user": by_user,
        "compact_groups": compact_groups[:clamped_limit],
        "tasks": shown_tasks,
        "truncated_count": max(0, len(low_tasks) - len(shown_tasks)),
    }


def build_rjob_command(
    *,
    quota_group: str,
    command: str,
    image: str = "",
    name: str = "",
    gpu: int | None = None,
    cpu: int | None = None,
    memory_mb: int | None = None,
    replicas: int = 1,
    priority: int = 5,
    task_type: str = "normal",
    enable_sshd: bool = False,
    mounts: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    distributed: bool = False,
    rdma: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Build and validate a safe `rjob submit` command per H-cluster docs."""
    target = normalize_quota_group(quota_group)
    qg = target["quota_group"]
    ns = target["namespace"]

    mode = (task_type or "normal").strip().lower()
    if mode not in ("normal", "idle"):
        raise ValueError("task_type 仅支持 normal 或 idle。")

    cmd_text = (command or "").strip()
    if not cmd_text:
        raise ValueError("提交 rjob 必须提供要执行的启动命令（command）。")

    resolved_image = (image or "").strip() or str(target["default_image"])
    if not resolved_image:
        raise ValueError("提交 rjob 必须指定容器镜像（image）。")

    reps = int(replicas)
    if reps < 1 or reps > 64:
        raise ValueError("replicas (-P) 必须在 1 到 64 之间。")

    prio = int(priority)
    if prio < 1 or prio > 9:
        raise ValueError("priority 必须在 1 到 9 之间。")

    if target["kind"] == "cpu":
        resolved_gpu = 0 if gpu is None else int(gpu)
        if resolved_gpu != 0:
            raise ValueError("ailab-llmagent:llmagent_cpu_task 为纯 CPU 配额组，gpu 必须为 0。")
        if rdma:
            raise ValueError("CPU 配额组不支持 RDMA 参数（rdma 必须为 false）。")
        resolved_cpu = int(target["default_cpu"]) if cpu is None else int(cpu)
        resolved_mem = int(target["default_memory_mb"]) if memory_mb is None else int(memory_mb)
    else:
        resolved_gpu = int(target["default_gpu"]) if gpu is None else int(gpu)
        if resolved_gpu < 0 or resolved_gpu > 8:
            raise ValueError("单节点 gpu 数量必须在 0 到 8 之间（多机请配合 replicas）。")
        scale = max(1, resolved_gpu)
        resolved_cpu = (
            int(target["default_cpu_per_gpu"]) * scale if cpu is None else int(cpu)
        )
        resolved_mem = (
            int(target["default_memory_mb_per_gpu"]) * scale if memory_mb is None else int(memory_mb)
        )

    if resolved_cpu < 1 or resolved_cpu > 256:
        raise ValueError("cpu 核数必须在 1 到 256 之间。")
    if resolved_mem < 1024:
        raise ValueError("memory_mb 单位为 MiB，且不能小于 1024。")

    job_name = (name or "").strip().lower()
    if not job_name:
        ts = datetime.now().strftime("%m%d-%H%M%S")
        job_name = f"bot-{target['kind']}-{ts}"
    if not _RJOB_SUBMIT_NAME_RE.fullmatch(job_name):
        raise ValueError(f"无效 rjob 名称 {job_name!r}：仅允许小写字母、数字和连字符，且以字母/数字开头。")

    argv: list[str] = [
        DEFAULT_RJOB_BIN,
        "submit",
        f"--name={job_name}",
        f"--namespace={ns}",
        f"--cpu={resolved_cpu}",
        f"--memory={resolved_mem}",
        f"--gpu={resolved_gpu}",
        "-P",
        str(reps),
        f"--image={resolved_image}",
        "--image-pull-policy=IfNotPresent",
    ]

    if mode == "idle":
        argv.append("--task-type=idle")
    else:
        argv.append(f"--charged-group={qg}")
        argv.append(f"--priority={prio}")
        if target["private_machine"]:
            argv.append(f"--private-machine={target['private_machine']}")

    if enable_sshd:
        argv.append("--enable-sshd")

    resolved_mounts = mounts
    if resolved_mounts is None:
        default_m = default_gpfs_mount()
        resolved_mounts = [default_m] if default_m else []
    for mount in resolved_mounts:
        m = str(mount).strip()
        if m:
            argv.append(f"--mount={m}")

    env_map = dict(env_vars or {})
    if distributed or reps > 1:
        env_map.setdefault("DISTRIBUTED_JOB", "true")
    for k, v in env_map.items():
        key = str(k).strip()
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"无效环境变量名：{key!r}")
        argv.extend(["-e", f"{key}={v}"])

    if rdma and target["allow_rdma"]:
        argv.extend(["--custom-resources", "rdma/mlnx_shared=8"])

    argv.extend(["--", "bash", "-lc", cmd_text])

    meta = {
        "job_name": job_name,
        "target": target["label"],
        "namespace": ns,
        "quota_group": qg,
        "task_type": mode,
        "gpu": resolved_gpu,
        "cpu": resolved_cpu,
        "memory_mb": resolved_mem,
        "replicas": reps,
        "priority": prio if mode == "normal" else None,
        "image": resolved_image,
        "enable_sshd": bool(enable_sshd),
        "mounts": resolved_mounts,
        "command": cmd_text,
    }
    return argv, meta


def submit_rjob(
    *,
    quota_group: str,
    command: str,
    image: str = "",
    name: str = "",
    gpu: int | None = None,
    cpu: int | None = None,
    memory_mb: int | None = None,
    replicas: int = 1,
    priority: int = 5,
    task_type: str = "normal",
    enable_sshd: bool = False,
    mounts: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    distributed: bool = False,
    rdma: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit an rjob to `ailab-llmagent:llmagent_gpu` or `ailab-llmagent:llmagent_cpu_task`."""
    argv, meta = build_rjob_command(
        quota_group=quota_group,
        command=command,
        image=image,
        name=name,
        gpu=gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        replicas=replicas,
        priority=priority,
        task_type=task_type,
        enable_sshd=enable_sshd,
        mounts=mounts,
        env_vars=env_vars,
        distributed=distributed,
        rdma=rdma,
    )
    preview = shlex.join(argv)
    if dry_run:
        return {"ok": True, "dry_run": True, "command_preview": preview, **meta}

    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env=_cluster_env(),
        timeout=60,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    return {
        "ok": proc.returncode == 0,
        "dry_run": False,
        "returncode": proc.returncode,
        "command_preview": preview,
        "stdout": stdout[:4000],
        "stderr": stderr[:4000],
        **meta,
    }


def build_rlaunch_command(
    *,
    quota_group: str,
    command: str = "sleep 86400",
    image: str = "",
    gpu: int | None = None,
    cpu: int | None = None,
    memory_mb: int | None = None,
    replicas: int = 1,
    enable_sshd: bool = True,
    mounts: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    predict_only: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Build and validate a detached `rlaunch -d` command per H-cluster docs."""
    target = normalize_quota_group(quota_group)
    qg = target["quota_group"]
    ns = target["namespace"]

    reps = int(replicas)
    if reps != 1:
        raise ValueError("rlaunch 后台模式（-d）仅支持单副本（replicas=1）；多副本分布式任务请改用 rjob。")

    if target["kind"] == "cpu":
        resolved_gpu = 0 if gpu is None else int(gpu)
        if resolved_gpu != 0:
            raise ValueError("ailab-llmagent:llmagent_cpu_task 为纯 CPU 配额组，gpu 必须为 0。")
        resolved_cpu = int(target["default_cpu"]) if cpu is None else int(cpu)
        resolved_mem = int(target["default_memory_mb"]) if memory_mb is None else int(memory_mb)
    else:
        resolved_gpu = int(target["default_gpu"]) if gpu is None else int(gpu)
        if resolved_gpu < 0 or resolved_gpu > 8:
            raise ValueError("rlaunch 单节点 gpu 数量必须在 0 到 8 之间。")
        scale = max(1, resolved_gpu)
        resolved_cpu = (
            int(target["default_cpu_per_gpu"]) * scale if cpu is None else int(cpu)
        )
        resolved_mem = (
            int(target["default_memory_mb_per_gpu"]) * scale if memory_mb is None else int(memory_mb)
        )

    if resolved_cpu < 1 or resolved_cpu > 256:
        raise ValueError("cpu 核数必须在 1 到 256 之间。")
    if resolved_mem < 1024:
        raise ValueError("memory_mb 单位为 MiB，且不能小于 1024。")

    cmd_text = (command or "").strip() or "sleep 86400"
    resolved_image = (image or "").strip()

    argv: list[str] = [
        DEFAULT_RLAUNCH_BIN,
        f"--namespace={ns}",
        f"--charged-group={qg}",
        f"--cpu={resolved_cpu}",
        f"--memory={resolved_mem}",
        f"--gpu={resolved_gpu}",
    ]
    if target["private_machine"]:
        argv.append(f"--private-machine={target['private_machine']}")

    if predict_only:
        argv.append("--predict-only=true")
    else:
        if resolved_image:
            argv.append(f"--image={resolved_image}")
            argv.append("--image-pull-policy=IfNotPresent")
        if enable_sshd:
            argv.append("--enable-sshd")

        resolved_mounts = mounts
        if resolved_mounts is None:
            default_m = default_gpfs_mount()
            resolved_mounts = [default_m] if default_m else []
        for mount in resolved_mounts:
            m = str(mount).strip()
            if m:
                argv.append(f"--mount={m}")

        for k, v in (env_vars or {}).items():
            key = str(k).strip()
            if not _ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"无效环境变量名：{key!r}")
            argv.extend(["-e", f"{key}={v}"])

        argv.extend(["-d", "--", "bash", "-lc", cmd_text])

    meta = {
        "target": target["label"],
        "namespace": ns,
        "quota_group": qg,
        "gpu": resolved_gpu,
        "cpu": resolved_cpu,
        "memory_mb": resolved_mem,
        "image": resolved_image or "(继承当前开发机环境)",
        "enable_sshd": bool(enable_sshd),
        "predict_only": bool(predict_only),
        "command": cmd_text,
    }
    return argv, meta


def submit_rlaunch(
    *,
    quota_group: str,
    command: str = "sleep 86400",
    image: str = "",
    gpu: int | None = None,
    cpu: int | None = None,
    memory_mb: int | None = None,
    replicas: int = 1,
    enable_sshd: bool = True,
    mounts: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    predict_only: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Launch a detached rlaunch worker on `ailab-llmagent:llmagent_gpu` or `llmagent_cpu_task`."""
    argv, meta = build_rlaunch_command(
        quota_group=quota_group,
        command=command,
        image=image,
        gpu=gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        replicas=replicas,
        enable_sshd=enable_sshd,
        mounts=mounts,
        env_vars=env_vars,
        predict_only=predict_only,
    )
    preview = shlex.join(argv)
    if dry_run:
        return {"ok": True, "dry_run": True, "command_preview": preview, **meta}

    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env=_cluster_env(),
        timeout=90,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    combined = f"{stdout}\n{stderr}"
    match = _WORKER_NAME_RE.search(combined)
    return {
        "ok": proc.returncode == 0,
        "dry_run": False,
        "returncode": proc.returncode,
        "worker_name": match.group(1) if match else "",
        "command_preview": preview,
        "stdout": stdout[:4000],
        "stderr": stderr[:4000],
        **meta,
    }


def stop_task(
    task_type: str,
    name: str,
    *,
    allow_others: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Stop an rjob or rlaunch worker after verifying quota group and creator ownership."""
    kind = (task_type or "").strip().lower()
    if kind not in ("rjob", "rlaunch"):
        raise ValueError("task_type 仅支持 rjob 或 rlaunch。")
    clean_name = (name or "").strip()
    if not _NAME_RE.fullmatch(clean_name):
        raise ValueError(f"无效任务名：{name!r}")

    if client is None and not _has_brainpp_sdk():
        args = ["stop", "--task-type", kind, "--name", clean_name]
        if allow_others:
            args.append("--allow-others")
        return _delegate_to_system_python(args)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    detail = get_task(kind, clean_name, include_logs=False, client=rjob_client)
    task = detail["task"]

    me = current_brain_username()
    if not allow_others and me and task["creator"].lower() != me.lower():
        raise PermissionError(
            f"安全拦截：任务 `{clean_name}` 的创建者是 `{task['creator']}`，不是当前用户 `{me}`，已拒绝停止。"
        )

    if kind == "rjob":
        msg = str(rjob_client.stop(clean_name))
        return {"ok": True, "task_type": "rjob", "name": clean_name, "detail": msg}

    proc = subprocess.run(
        [DEFAULT_BRAINCTL_BIN, "stop", "-n", DEFAULT_NAMESPACE, f"process/{clean_name}"],
        capture_output=True,
        text=True,
        env=_cluster_env(),
        timeout=30,
        check=False,
    )
    msg = "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p and p.strip())
    if proc.returncode != 0:
        raise RuntimeError(msg or f"brainctl stop exited with code {proc.returncode}")
    return {"ok": True, "task_type": "rlaunch", "name": clean_name, "detail": msg or "stop requested"}


# ---------------------------------------------------------------------------
# Project & Quota-Group Operator Permission Management (`ailab-llmagent`)
# ---------------------------------------------------------------------------


def _project_role_group_id(
    role: str,
    *,
    tenant: str = DEFAULT_TENANT,
    namespace: str = DEFAULT_NAMESPACE,
) -> str:
    return f"{tenant}:{namespace}:project-{namespace}-{role}"


def _quotagroup_full_id(
    quota_group: str,
    *,
    tenant: str = DEFAULT_TENANT,
    namespace: str = DEFAULT_NAMESPACE,
) -> str:
    return f"{tenant}:{namespace}:{quota_group}"


def _normalize_operator_quota_group_token(
    raw_token: str,
    *,
    tenant: str = DEFAULT_TENANT,
    namespace: str = DEFAULT_NAMESPACE,
) -> str:
    token = (raw_token or "").strip()
    if not token:
        return ""
    lowered = token.lower()
    full_prefix = f"{tenant.lower()}:{namespace.lower()}:"
    ns_colon_prefix = f"{namespace.lower()}:"
    ns_slash_prefix = f"{namespace.lower()}/"
    if lowered.startswith(full_prefix):
        qg = token[len(full_prefix) :].strip()
    elif lowered.startswith(ns_colon_prefix):
        qg = token[len(ns_colon_prefix) :].strip()
    elif lowered.startswith(ns_slash_prefix):
        qg = token[len(ns_slash_prefix) :].strip()
    elif ":" in token or "/" in token:
        raise ValueError(f"仅允许操作 `{namespace}` 项目下的配额组，不支持跨项目目标：{raw_token!r}")
    else:
        qg = token
    if not qg:
        raise ValueError(f"无效的配额组名称：{raw_token!r}")
    if qg.lower() in PROTECTED_OPERATOR_QUOTA_GROUPS:
        raise ValueError(f"系统内置配额组 `{qg}` 不允许手动修改成员。")
    return qg


def parse_operator_quota_groups(
    quota_groups: list[str] | tuple[str, ...] | str | None,
    *,
    default_when_none: tuple[str, ...] = DEFAULT_OPERATOR_QUOTA_GROUPS,
) -> list[str]:
    """Normalize requested quota groups for operator grant/revoke.

    - ``None`` -> ``list(default_when_none)``
    - ``[]`` or ``"none"`` / ``"project_only"`` -> ``[]`` (project operator only)
    - ``"default"`` -> expands ``DEFAULT_OPERATOR_QUOTA_GROUPS``
    - ``"all"`` -> ``["__all__"]`` sentinel to expand against live project quota groups
    """
    if quota_groups is None:
        return list(default_when_none)

    raw_items: list[str] = []
    if isinstance(quota_groups, str):
        stripped = quota_groups.strip()
        if not stripped:
            return []
        for part in re.split(r"[,，\s]+", stripped):
            if part.strip():
                raw_items.append(part.strip())
    else:
        for item in quota_groups:
            text = str(item or "").strip()
            if not text:
                continue
            for part in re.split(r"[,，\s]+", text):
                if part.strip():
                    raw_items.append(part.strip())

    if not raw_items:
        return []

    out: list[str] = []
    for tok in raw_items:
        low = tok.lower()
        if low in ("none", "empty", "project_only", "project-only", "null"):
            continue
        if low == "default":
            for qg in DEFAULT_OPERATOR_QUOTA_GROUPS:
                if qg not in out:
                    out.append(qg)
            continue
        if low in ("all", "*"):
            return ["__all__"]
        normalized = _normalize_operator_quota_group_token(tok)
        if normalized and normalized not in out:
            out.append(normalized)
    return out


def _parse_user_tokens(raw_users: list[str] | tuple[str, ...] | str) -> list[str]:
    tokens: list[str] = []
    items = [raw_users] if isinstance(raw_users, str) else list(raw_users or [])
    for item in items:
        for part in re.split(r"[,，;；\s]+", str(item or "").strip()):
            cleaned = part.strip().lstrip("@").strip()
            if cleaned and cleaned not in tokens:
                tokens.append(cleaned)
    return tokens


def _format_kb_api_error(exc: Exception, operation: str) -> RuntimeError:
    status = getattr(exc, "status", None)
    raw_body = getattr(exc, "body", None)
    detail = ""
    if raw_body:
        text = raw_body.decode("utf-8", errors="replace") if isinstance(raw_body, bytes) else str(raw_body)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                detail = str(
                    parsed.get("error_description")
                    or parsed.get("message")
                    or parsed.get("error")
                    or text
                ).strip()
            else:
                detail = text.strip()
        except ValueError:
            detail = text.strip()
    if not detail:
        detail = str(exc).strip()
    prefix = f"{operation}失败（HTTP {status}）" if status else f"{operation}失败"
    return RuntimeError(f"{prefix}：{detail[:400]}")


def _kb_call_api(
    api_client: Any,
    path: str,
    method: str = "GET",
    *,
    scope: str | None = None,
    query_params: list[tuple[str, str]] | None = None,
    body: Any = None,
    timeout: int = 30,
) -> Any:
    headers: dict[str, str] = {
        "X-Kb-Site": DEFAULT_SITE,
    }
    if scope:
        headers["X-KB-Scope"] = scope
    if body is not None:
        headers["Content-Type"] = "application/json"
    try:
        payload, _, _ = api_client.call_api(
            path,
            method.upper(),
            header_params=headers,
            query_params=query_params or [],
            body=body,
            response_type="object",
            auth_settings=["BearerToken"],
            _return_http_data_only=False,
            _request_timeout=timeout,
        )
        return payload
    except Exception as exc:  # noqa: BLE001
        status = getattr(exc, "status", None)
        if status in (401, 403) or "Connection" in type(exc).__name__ or "Reset" in str(exc):
            _evict_thread_rjob_clients()
        raise _format_kb_api_error(exc, f"调用 Kubebrain 接口 {method.upper()} {path}") from exc


def _quota_scalar_num(value: Any) -> int | float:
    dec = parse_quantity_decimal(value)
    if dec == dec.to_integral_value():
        return int(dec)
    return float(dec)


def _bytes_to_gib_round_int(value: Any) -> int:
    raw = parse_quantity_decimal(value)
    return int((raw / Decimal(1024**3)).quantize(Decimal("1")))


def _fetch_caller_userinfo(api_client: Any) -> dict[str, Any]:
    payload = _kb_call_api(
        api_client,
        "/kapi/auth/userinfo",
        "GET",
        scope=f"/{DEFAULT_TENANT}",
    )
    return payload if isinstance(payload, dict) else {}


def _verify_caller_can_manage_operators(
    api_client: Any,
    *,
    need_project_level: bool,
    target_quota_groups: list[str],
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    eff_ns = (namespace or "").strip() or DEFAULT_NAMESPACE
    userinfo = _fetch_caller_userinfo(api_client)
    groups = set(str(g) for g in (userinfo.get("groups") or []) if g)
    tenant_mgr_role = f"{DEFAULT_TENANT}:tenant-{DEFAULT_TENANT}-manager"
    proj_mgr_role = (
        _project_role_group_id("manager")
        if eff_ns == DEFAULT_NAMESPACE
        else f"{DEFAULT_TENANT}:{eff_ns}:project-{eff_ns}-manager"
    )
    is_tenant_mgr = tenant_mgr_role in groups
    is_project_mgr = proj_mgr_role in groups

    if need_project_level and not (is_tenant_mgr or is_project_mgr):
        caller = userinfo.get("name") or current_brain_username() or "unknown"
        raise PermissionError(
            f"当前集群凭证（`{caller}`）不具备 `{eff_ns}` 项目管理员权限（`{proj_mgr_role}`），无法修改项目操作员角色。"
        )

    if not (is_tenant_mgr or is_project_mgr):
        missing_qg = [
            qg
            for qg in target_quota_groups
            if f"{DEFAULT_TENANT}:{eff_ns}:quotagroup-{qg}-manager" not in groups
        ]
        if missing_qg:
            caller = userinfo.get("name") or current_brain_username() or "unknown"
            raise PermissionError(
                f"当前集群凭证（`{caller}`）缺少配额组管理员权限：{', '.join(missing_qg)}。"
            )
    return {
        "username": str(userinfo.get("name") or current_brain_username() or ""),
        "user_id": str(userinfo.get("sub") or ""),
        "display_name": str(userinfo.get("preferred_username") or ""),
        "is_tenant_manager": is_tenant_mgr,
        "is_project_manager": is_project_mgr,
    }


def _fetch_tenant_users(api_client: Any, *, force_refresh: bool = False) -> list[dict[str, str]]:
    client_key = id(api_client)
    now = time.monotonic()
    if not force_refresh:
        with _TENANT_USERS_CACHE_LOCK:
            cached = _TENANT_USERS_CACHE.get(client_key)
            if cached is not None and (now - cached[0]) < _TENANT_USERS_TTL_SECONDS:
                return [dict(u) for u in cached[1]]

    payload = _kb_call_api(
        api_client,
        f"/kapis/tenant.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/tenants_subjects",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
        query_params=[("including_group_account", "false")],
    )
    raw_users = ((payload.get("data") or {}).get("users") or []) if isinstance(payload, dict) else []
    users: list[dict[str, str]] = []
    for item in raw_users:
        if not isinstance(item, dict):
            continue
        uid = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        if not uid or not name or name.startswith("group-"):
            continue
        users.append(
            {
                "id": uid,
                "name": name,
                "display_name": str(item.get("display_name") or "").strip(),
                "email": str(item.get("email") or "").strip(),
                "status": str(item.get("status") or "").strip(),
            }
        )
    with _TENANT_USERS_CACHE_LOCK:
        _TENANT_USERS_CACHE[client_key] = (time.monotonic(), users)
    return [dict(u) for u in users]


def _fetch_project_role_bindings(api_client: Any, role: str) -> list[dict[str, Any]]:
    group_id = _project_role_group_id(role)
    payload = _kb_call_api(
        api_client,
        "/kapi/auth/groupbindings",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
        query_params=[("group_id", group_id)],
    )
    rows = (payload.get("result") or []) if isinstance(payload, dict) else []
    return [r for r in rows if isinstance(r, dict)]


def _fetch_user_project_bindings(api_client: Any, user_id: str) -> list[dict[str, Any]]:
    payload = _kb_call_api(
        api_client,
        "/kapi/auth/userbindings",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
        query_params=[("user_id", user_id)],
    )
    rows = (payload.get("result") or []) if isinstance(payload, dict) else []
    return [r for r in rows if isinstance(r, dict)]


def _fetch_all_project_quotagroups(api_client: Any) -> list[dict[str, Any]]:
    payload = _kb_call_api(
        api_client,
        f"/kapis/quota.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{DEFAULT_NAMESPACE}/quotagroups",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
    )
    rows = ((payload.get("data") or {}).get("data") or []) if isinstance(payload, dict) else []
    return [r for r in rows if isinstance(r, dict)]


def _fetch_quotagroup_detail(api_client: Any, quota_group: str) -> dict[str, Any]:
    qg_id = _quotagroup_full_id(quota_group)
    payload = _kb_call_api(
        api_client,
        f"/kapis/quota.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{DEFAULT_NAMESPACE}/quotagroups/{qg_id}",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
    )
    data = (payload.get("data") or {}) if isinstance(payload, dict) else {}
    if not isinstance(data, dict) or not data.get("quotagroup"):
        raise RuntimeError(f"未获取到配额组 `{quota_group}` 的详情数据。")
    return data


def _resolve_user_for_operator_query(
    query: str,
    tenant_users: list[dict[str, str]],
) -> tuple[dict[str, str] | None, list[dict[str, str]]]:
    """Return ``(exact_user, fuzzy_candidates)``.

    ``exact_user`` is non-None ONLY when ``query`` matches a single user's
    exact ``name``, ``email``, or ``id`` (case-insensitive). Chinese names or
    partial substrings populate ``fuzzy_candidates`` without setting ``exact_user``,
    preventing accidental homonym grants on write operations.
    """
    q = (query or "").strip().lstrip("@").strip()
    if not q:
        return None, []
    q_low = q.casefold()

    exact_matches = [
        u
        for u in tenant_users
        if u["name"].casefold() == q_low
        or (u["email"] and u["email"].casefold() == q_low)
        or u["id"].casefold() == q_low
    ]
    if len(exact_matches) == 1:
        return exact_matches[0], exact_matches

    primary_cn: list[dict[str, str]] = []
    substring_hits: list[dict[str, str]] = []
    for u in tenant_users:
        disp = u["display_name"]
        cn_token = disp.split()[0].casefold() if disp else ""
        if disp and (disp.casefold() == q_low or cn_token == q_low):
            primary_cn.append(u)
        elif (
            q_low in u["name"].casefold()
            or (disp and q_low in disp.casefold())
            or (u["email"] and q_low in u["email"].casefold())
        ):
            substring_hits.append(u)

    candidates = exact_matches + [u for u in primary_cn if u not in exact_matches]
    for u in substring_hits:
        if u not in candidates:
            candidates.append(u)
    return None, candidates


def _resolve_user_tokens(
    tenant_users: list[dict[str, str]],
    tokens: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    resolved: list[dict[str, str]] = []
    unresolved: list[dict[str, Any]] = []
    for tok in tokens:
        exact, candidates = _resolve_user_for_operator_query(tok, tenant_users)
        if exact is not None:
            if exact not in resolved:
                resolved.append(exact)
        else:
            unresolved.append(
                {
                    "query": tok,
                    "candidates": [
                        {
                            "username": c["name"],
                            "display_name": c["display_name"],
                            "email": c["email"],
                            "user_id": c["id"],
                        }
                        for c in candidates[:10]
                    ],
                }
            )
    return resolved, unresolved


def _unresolved_users_reply(
    unresolved_items: list[dict[str, Any]],
    *,
    action_hint: str = "为防止重名误开权限，请向用户确认具体 `username` 后再调用授权。",
    not_found_hint: str = "，请确认对方已登录过 H 集群创建账号。",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    first_q = unresolved_items[0]["query"]
    has_cands = any(item["candidates"] for item in unresolved_items)
    payload: dict[str, Any] = {
        "ok": False,
        "requires_username_confirmation": has_cands,
        "error": (
            f"`{first_q}` 不是精确的集群英文用户名（或邮箱）；{action_hint}"
            if has_cands
            else f"在 `{DEFAULT_TENANT}` 租户中未找到用户 `{first_q}`{not_found_hint}"
        ),
        "unresolved": unresolved_items,
    }
    if extra:
        payload.update(extra)
    return payload


def _ensure_user_gpfs_bucket(api_client: Any, username: str) -> dict[str, Any]:
    """Ensure the user's GPFS user-bucket exists on `gpfs1` (mirrors Kubebrain Web UI)."""
    body = {
        "bucket_request": {
            "bucket": username,
            "owner": username,
            "authorizations": [],
            "description": "",
            "security_attribute": "S1",
            "security_level": 1,
            "disable_auth": True,
            "site": DEFAULT_SITE,
        },
        "fs": "GPFS",
        "fs_cluster": "gpfs1",
    }
    try:
        _kb_call_api(
            api_client,
            "/kapi/bucketadm.kubebrain.io/bucketadm/fs/user-bucket",
            "POST",
            scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
            body=body,
        )
        return {"ok": True, "status": "ensured"}
    except RuntimeError as exc:
        msg_low = str(exc).lower()
        if "exist" in msg_low or "409" in msg_low:
            return {"ok": True, "status": "already_exists"}
        raise


def get_operator_permissions(
    user_query: str = "",
    quota_group: str = "all",
    *,
    client: Any = None,
) -> dict[str, Any]:
    """Query `ailab-llmagent` project operators, quota-group operators, or specific user permissions."""
    if client is None and not _has_brainpp_sdk():
        cmd = ["operators"]
        if user_query:
            cmd.extend(["--user", user_query])
        if quota_group:
            cmd.extend(["--quota-group", quota_group])
        return _delegate_to_system_python(cmd)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    tenant_users = _fetch_tenant_users(api_client)
    users_by_id = {u["id"]: u for u in tenant_users}
    users_by_name = {u["name"].casefold(): u for u in tenant_users}

    mgr_bindings = _fetch_project_role_bindings(api_client, "manager")
    op_bindings = _fetch_project_role_bindings(api_client, "operator")

    mgr_ids = {
        str(b.get("subject_id") or b.get("user_id") or "")
        for b in mgr_bindings
        if not str(b.get("subject_id") or "").startswith("group-")
    }
    op_ids = {
        str(b.get("subject_id") or b.get("user_id") or "")
        for b in op_bindings
        if not str(b.get("subject_id") or "").startswith("group-")
    }

    raw_qgs = _fetch_all_project_quotagroups(api_client)
    qg_filter_raw = (quota_group or "all").strip()
    qg_filter = (
        ""
        if qg_filter_raw.lower() in ("", "all", "*")
        else _normalize_operator_quota_group_token(qg_filter_raw)
    )

    qg_summaries: list[dict[str, Any]] = []
    # Map lowercase username -> list of {quota_group, role}
    user_qg_roles: dict[str, list[dict[str, str]]] = {}

    for row in raw_qgs:
        grp = row.get("quotagroup") or {}
        qg_name = str(grp.get("name") or "").strip()
        if not qg_name or qg_name.lower() in PROTECTED_OPERATOR_QUOTA_GROUPS:
            continue

        # Summary list endpoint returns subjects with {"type": "user", "name": ...}.
        # When inspecting a single quota group or when detailed role breakdown is needed,
        # use the list subjects first and fetch detail if a single quota_group was requested.
        subjects = [
            s for s in (row.get("subjects") or [])
            if isinstance(s, dict) and not str(s.get("name") or s.get("subjectName") or "").startswith("group-")
        ]
        member_names = sorted(
            {
                str(s.get("name") or s.get("subjectName") or "").strip()
                for s in subjects
                if str(s.get("name") or s.get("subjectName") or "").strip()
            }
        )
        for mname in member_names:
            user_qg_roles.setdefault(mname.casefold(), []).append(
                {"quota_group": qg_name, "role": "member"}
            )

        if qg_filter and qg_name != qg_filter:
            continue

        total_q = grp.get("totalQuota") or {}
        used_q = grp.get("usedQuota") or {}
        entry: dict[str, Any] = {
            "quota_group": qg_name,
            "id": str(grp.get("id") or _quotagroup_full_id(qg_name)),
            "total_gpus": parse_quantity_int(total_q.get("gpu", 0)),
            "used_gpus": parse_quantity_int(used_q.get("gpu", 0)),
            "total_cpus": parse_quantity_int(total_q.get("cpu", 0)),
            "used_cpus": parse_quantity_int(used_q.get("cpu", 0)),
            "member_count": len(member_names),
        }
        if qg_filter:
            detail = _fetch_quotagroup_detail(api_client, qg_name)
            d_subjects = [
                s for s in (detail.get("subjects") or [])
                if isinstance(s, dict) and not str(s.get("subjectName") or "").startswith("group-")
            ]
            entry["managers"] = sorted(
                str(s.get("subjectName") or "")
                for s in d_subjects
                if s.get("role") == "manager" and s.get("subjectName")
            )
            entry["operators"] = sorted(
                str(s.get("subjectName") or "")
                for s in d_subjects
                if s.get("role") == "operator" and s.get("subjectName")
            )
        qg_summaries.append(entry)

    if qg_filter and not qg_summaries:
        available = sorted(
            str((r.get("quotagroup") or {}).get("name") or "")
            for r in raw_qgs
            if str((r.get("quotagroup") or {}).get("name") or "").lower() not in PROTECTED_OPERATOR_QUOTA_GROUPS
        )
        raise ValueError(f"未找到配额组 `{qg_filter}`；当前可用配额组：{', '.join(available)}")

    def _enrich_user(u: dict[str, str], *, exact_roles: bool = False) -> dict[str, Any]:
        uid = u["id"]
        uname = u["name"]
        qg_list = user_qg_roles.get(uname.casefold(), [])
        if exact_roles:
            bindings = _fetch_user_project_bindings(api_client, uid)
            qg_role_map: dict[str, str] = {}
            prefix = f"{DEFAULT_TENANT}:{DEFAULT_NAMESPACE}:quotagroup-"
            for b in bindings:
                gid = str(b.get("group_id") or "")
                if gid.startswith(prefix):
                    rest = gid[len(prefix) :]
                    if rest.endswith("-manager"):
                        qg_role_map[rest[: -len("-manager")]] = "manager"
                    elif rest.endswith("-operator"):
                        qg_role_map.setdefault(rest[: -len("-operator")], "operator")
            merged: list[dict[str, str]] = []
            seen_qgs: set[str] = set()
            for item in qg_list:
                qname = item["quota_group"]
                seen_qgs.add(qname)
                merged.append({"quota_group": qname, "role": qg_role_map.get(qname, "operator")})
            for qname, rname in sorted(qg_role_map.items()):
                if qname not in seen_qgs and qname.lower() not in PROTECTED_OPERATOR_QUOTA_GROUPS:
                    merged.append({"quota_group": qname, "role": rname})
            qg_list = merged
        return {
            "username": uname,
            "user_id": uid,
            "display_name": u["display_name"],
            "email": u["email"],
            "is_project_manager": uid in mgr_ids,
            "is_project_operator": uid in op_ids,
            "quota_groups": qg_list,
        }

    tokens = _parse_user_tokens(user_query) if user_query.strip() else []
    if tokens:
        queried_results: list[dict[str, Any]] = []
        for tok in tokens:
            exact, candidates = _resolve_user_for_operator_query(tok, tenant_users)
            if exact is not None:
                queried_results.append(
                    {
                        "query": tok,
                        "exact_match": True,
                        "matches": [_enrich_user(exact, exact_roles=True)],
                    }
                )
            else:
                top_candidates = candidates[:10]
                queried_results.append(
                    {
                        "query": tok,
                        "exact_match": False,
                        "matches": [
                            _enrich_user(c, exact_roles=(len(top_candidates) <= 3))
                            for c in top_candidates
                        ],
                    }
                )
        return {
            "ok": True,
            "project": DEFAULT_NAMESPACE,
            "default_operator_quota_groups": list(DEFAULT_OPERATOR_QUOTA_GROUPS),
            "available_quota_groups": [q["quota_group"] for q in qg_summaries],
            "user_results": queried_results,
        }

    managers_info = sorted(
        (
            {
                "username": users_by_id[uid]["name"] if uid in users_by_id else uid,
                "display_name": users_by_id[uid]["display_name"] if uid in users_by_id else "",
                "user_id": uid,
            }
            for uid in mgr_ids
            if uid
        ),
        key=lambda x: x["username"],
    )
    operators_names = sorted(
        users_by_id[uid]["name"] if uid in users_by_id else uid
        for uid in op_ids
        if uid
    )
    _ = users_by_name  # keep lookup ready if needed
    return {
        "ok": True,
        "project": DEFAULT_NAMESPACE,
        "default_operator_quota_groups": list(DEFAULT_OPERATOR_QUOTA_GROUPS),
        "project_managers": managers_info,
        "project_operator_count": len(operators_names),
        "project_operators": operators_names,
        "quota_groups": qg_summaries,
    }


def grant_operator_permissions(
    username: str,
    *,
    include_project_operator: bool = True,
    quota_groups: list[str] | tuple[str, ...] | str | None = None,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Grant `ailab-llmagent` project operator and/or quota-group operator permissions.

    By default (``quota_groups=None``), grants the confirmed default package:
    - Project Operator (`project-ailab-llmagent-operator`)
    - Quota-group Operator in `llmagent_cpu`, `llmagent_cpu_task`, and `llmagent_gpu`
    """
    target_qgs = parse_operator_quota_groups(
        quota_groups,
        default_when_none=DEFAULT_OPERATOR_QUOTA_GROUPS,
    )
    if not include_project_operator and not target_qgs:
        raise ValueError("未指定任何要开通的权限：请至少启用项目操作员（include_project_operator=True）或指定配额组。")

    user_tokens = _parse_user_tokens(username)
    if not user_tokens:
        raise ValueError("请提供要授权的集群用户名（或邮箱）。")
    if len(user_tokens) > 20:
        raise ValueError("单次最多批量授权 20 个用户。")

    if client is None and not _has_brainpp_sdk():
        qg_arg = ",".join(target_qgs) if target_qgs else "none"
        cmd = [
            "grant-operator",
            "--username",
            ",".join(user_tokens),
            "--quota-groups",
            qg_arg,
        ]
        if not include_project_operator:
            cmd.append("--no-project-operator")
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    raw_qgs = _fetch_all_project_quotagroups(api_client)
    available_qgs = [
        str((r.get("quotagroup") or {}).get("name") or "").strip()
        for r in raw_qgs
        if str((r.get("quotagroup") or {}).get("name") or "").strip()
        and str((r.get("quotagroup") or {}).get("name") or "").strip().lower()
        not in PROTECTED_OPERATOR_QUOTA_GROUPS
    ]
    available_set = set(available_qgs)

    if target_qgs == ["__all__"]:
        resolved_qgs = list(available_qgs)
    else:
        invalid_qgs = [q for q in target_qgs if q not in available_set]
        if invalid_qgs:
            raise ValueError(
                f"配额组不存在：{', '.join(invalid_qgs)}；`{DEFAULT_NAMESPACE}` 当前可用配额组：{', '.join(available_qgs)}"
            )
        resolved_qgs = list(target_qgs)

    caller_info = _verify_caller_can_manage_operators(
        api_client,
        need_project_level=bool(include_project_operator),
        target_quota_groups=resolved_qgs,
    )

    tenant_users = _fetch_tenant_users(api_client)
    resolved_users, unresolved_items = _resolve_user_tokens(tenant_users, user_tokens)
    if unresolved_items:
        return _unresolved_users_reply(
            unresolved_items,
            extra={
                "project": DEFAULT_NAMESPACE,
                "requested_project_operator": bool(include_project_operator),
                "requested_quota_groups": resolved_qgs,
            },
        )

    proj_mgr_gid = _project_role_group_id("manager")
    proj_op_gid = _project_role_group_id("operator")

    results: list[dict[str, Any]] = []
    with _OPERATOR_MUTATION_LOCK:
        for user in resolved_users:
            uid = user["id"]
            uname = user["name"]
            user_report: dict[str, Any] = {
                "username": uname,
                "display_name": user["display_name"],
                "email": user["email"],
                "user_id": uid,
                "dry_run": bool(dry_run),
                "gpfs_bucket": None,
                "project_operator": None,
                "quota_groups": [],
            }

            existing_bindings = _fetch_user_project_bindings(api_client, uid)
            bound_group_ids = {str(b.get("group_id") or "") for b in existing_bindings}

            if dry_run:
                if include_project_operator:
                    if proj_mgr_gid in bound_group_ids:
                        user_report["project_operator"] = "already_project_manager"
                    elif proj_op_gid in bound_group_ids:
                        user_report["project_operator"] = "already_granted"
                    else:
                        user_report["project_operator"] = "would_grant"
                else:
                    user_report["project_operator"] = "skipped"

                for qg in resolved_qgs:
                    detail = _fetch_quotagroup_detail(api_client, qg)
                    existing_role = next(
                        (
                            str(s.get("role") or "")
                            for s in (detail.get("subjects") or [])
                            if isinstance(s, dict)
                            and (s.get("subjectID") == uid or str(s.get("subjectName") or "").casefold() == uname.casefold())
                        ),
                        "",
                    )
                    if existing_role == "manager":
                        qg_status = "already_group_manager"
                    elif existing_role:
                        qg_status = "already_granted"
                    else:
                        qg_status = "would_grant"
                    user_report["quota_groups"].append({"quota_group": qg, "status": qg_status})
                results.append(user_report)
                continue

            # 1) Ensure GPFS user bucket exists before binding roles/quotagroups
            bucket_res = _ensure_user_gpfs_bucket(api_client, uname)
            user_report["gpfs_bucket"] = bucket_res["status"]

            # 2) Project Operator binding
            if include_project_operator:
                if proj_mgr_gid in bound_group_ids:
                    user_report["project_operator"] = "already_project_manager"
                elif proj_op_gid in bound_group_ids:
                    user_report["project_operator"] = "already_granted"
                else:
                    _kb_call_api(
                        api_client,
                        "/capis/auth.brainpp.cn/v1alpha1/groupbindings",
                        "POST",
                        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
                        body={
                            "subject": {"type": "user", "id": uid},
                            "group_id": proj_op_gid,
                            "scope": f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}/",
                        },
                    )
                    verify_bindings = _fetch_user_project_bindings(api_client, uid)
                    verify_gids = {str(b.get("group_id") or "") for b in verify_bindings}
                    if proj_op_gid not in verify_gids and proj_mgr_gid not in verify_gids:
                        raise RuntimeError(f"为用户 `{uname}` 绑定项目操作员后回读校验未生效。")
                    user_report["project_operator"] = "granted"
            else:
                user_report["project_operator"] = "skipped"

            # 3) Quota-group Operator bindings
            for qg in resolved_qgs:
                detail = _fetch_quotagroup_detail(api_client, qg)
                grp = detail.get("quotagroup") or {}
                subjects = [s for s in (detail.get("subjects") or []) if isinstance(s, dict)]
                existing_role = next(
                    (
                        str(s.get("role") or "")
                        for s in subjects
                        if s.get("subjectID") == uid
                        or str(s.get("subjectName") or "").casefold() == uname.casefold()
                    ),
                    "",
                )
                if existing_role == "manager":
                    user_report["quota_groups"].append(
                        {"quota_group": qg, "status": "already_group_manager"}
                    )
                    continue
                if existing_role:
                    user_report["quota_groups"].append(
                        {"quota_group": qg, "status": "already_granted"}
                    )
                    continue

                managers: list[dict[str, str]] = []
                seen_mgr: set[str] = set()
                for s in subjects:
                    sid = str(s.get("subjectID") or "").strip()
                    if s.get("role") == "manager" and sid and sid not in seen_mgr:
                        seen_mgr.add(sid)
                        managers.append({"id": sid, "type": str(s.get("subjectType") or "")})

                operators: list[dict[str, str]] = []
                seen_op: set[str] = set()
                for s in subjects:
                    sid = str(s.get("subjectID") or "").strip()
                    if s.get("role") in ("operator", "group-account") and sid and sid not in seen_op:
                        seen_op.add(sid)
                        operators.append({"id": sid, "type": str(s.get("subjectType") or "")})

                if uid not in seen_op:
                    operators.append({"id": uid, "type": "user"})
                    seen_op.add(uid)

                tq = grp.get("totalQuota") or {}
                qg_id = str(grp.get("id") or _quotagroup_full_id(qg))
                edit_body = {
                    "name": str(grp.get("name") or qg),
                    "projectName": str(grp.get("projectName") or DEFAULT_NAMESPACE),
                    "subjects": {
                        "manager": managers,
                        "operator": operators,
                    },
                    "site": str(grp.get("site") or DEFAULT_SITE),
                    "quota": {
                        "cpu": _quota_scalar_num(tq.get("cpu", "0")),
                        "gpu": _quota_scalar_num(tq.get("gpu", "0")),
                        "memory": _bytes_to_gib_round_int(tq.get("memory", 0)),
                        "ephemeral-storage": _bytes_to_gib_round_int(tq.get("ephemeral-storage", 0)),
                        "storage@hdd": _bytes_to_gib_round_int(tq.get("storage@hdd", 0)),
                        "storage@ssd": _bytes_to_gib_round_int(tq.get("storage@ssd", 0)),
                        "oss": _bytes_to_gib_round_int(tq.get("oss", 0)),
                    },
                    "option": "user",
                }
                _kb_call_api(
                    api_client,
                    f"/capis/hierarchy.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{DEFAULT_NAMESPACE}/quotagroups/{qg_id}",
                    "PUT",
                    scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
                    body=edit_body,
                )
                verify_detail = _fetch_quotagroup_detail(api_client, qg)
                verify_ids = {
                    str(s.get("subjectID") or "")
                    for s in (verify_detail.get("subjects") or [])
                    if isinstance(s, dict)
                }
                if uid not in verify_ids:
                    raise RuntimeError(f"将用户 `{uname}` 加入配额组 `{qg}` 后回读校验未生效。")
                user_report["quota_groups"].append({"quota_group": qg, "status": "granted"})

            results.append(user_report)

    return {
        "ok": True,
        "project": DEFAULT_NAMESPACE,
        "operator": caller_info["username"],
        "dry_run": bool(dry_run),
        "include_project_operator": bool(include_project_operator),
        "target_quota_groups": resolved_qgs,
        "results": results,
    }


def revoke_operator_permissions(
    username: str,
    *,
    revoke_project_operator: bool = False,
    quota_groups: list[str] | tuple[str, ...] | str | None = None,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Revoke `ailab-llmagent` quota-group operator and/or project operator permissions.

    Safety guards:
    - Requires exact username/email/id match (never guesses on Chinese names).
    - Never removes Project Managers, Quota-Group Managers, `group-*` accounts, or the caller themselves.
    - Uses atomic `removeQuotaGroupUser` (`PUT .../quotagroups/{id}/users`) for quota groups and
      `DELETE /capis/auth.brainpp.cn/v1alpha1/userbindings/{binding_id}` for project operator.
    """
    target_qgs = parse_operator_quota_groups(quota_groups, default_when_none=())
    if not revoke_project_operator and not target_qgs:
        raise ValueError(
            "请明确指定要移除的权限范围：传 `quota_groups`（如 `['rl_gpu']` 或 `'all'`）和/或 `revoke_project_operator=True`。"
        )

    user_tokens = _parse_user_tokens(username)
    if not user_tokens:
        raise ValueError("请提供要移除权限的集群用户名（或邮箱）。")
    if len(user_tokens) > 20:
        raise ValueError("单次最多批量处理 20 个用户。")

    if client is None and not _has_brainpp_sdk():
        qg_arg = ",".join(target_qgs) if target_qgs else "none"
        cmd = [
            "revoke-operator",
            "--username",
            ",".join(user_tokens),
            "--quota-groups",
            qg_arg,
        ]
        if revoke_project_operator:
            cmd.append("--revoke-project-operator")
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    raw_qgs = _fetch_all_project_quotagroups(api_client)
    available_qgs = [
        str((r.get("quotagroup") or {}).get("name") or "").strip()
        for r in raw_qgs
        if str((r.get("quotagroup") or {}).get("name") or "").strip()
        and str((r.get("quotagroup") or {}).get("name") or "").strip().lower()
        not in PROTECTED_OPERATOR_QUOTA_GROUPS
    ]
    available_set = set(available_qgs)

    if target_qgs == ["__all__"]:
        resolved_qgs = list(available_qgs)
    else:
        invalid_qgs = [q for q in target_qgs if q not in available_set]
        if invalid_qgs:
            raise ValueError(
                f"配额组不存在：{', '.join(invalid_qgs)}；`{DEFAULT_NAMESPACE}` 当前可用配额组：{', '.join(available_qgs)}"
            )
        resolved_qgs = list(target_qgs)

    caller_info = _verify_caller_can_manage_operators(
        api_client,
        need_project_level=bool(revoke_project_operator),
        target_quota_groups=resolved_qgs,
    )

    tenant_users = _fetch_tenant_users(api_client)
    resolved_users, unresolved_items = _resolve_user_tokens(tenant_users, user_tokens)
    if unresolved_items:
        return _unresolved_users_reply(
            unresolved_items,
            action_hint="为防止误删他人权限，请确认具体 `username` 后再执行。",
            not_found_hint="。",
            extra={"project": DEFAULT_NAMESPACE},
        )

    for user in resolved_users:
        if caller_info["user_id"] and user["id"] == caller_info["user_id"]:
            raise PermissionError(f"安全拦截：不允许通过飞书指令移除当前管理员自身（`{user['name']}`）的权限。")

    proj_mgr_gid = _project_role_group_id("manager")
    proj_op_gid = _project_role_group_id("operator")

    results: list[dict[str, Any]] = []
    with _OPERATOR_MUTATION_LOCK:
        for user in resolved_users:
            uid = user["id"]
            uname = user["name"]
            existing_bindings = _fetch_user_project_bindings(api_client, uid)
            bound_group_ids = {str(b.get("group_id") or "") for b in existing_bindings}
            if proj_mgr_gid in bound_group_ids:
                raise PermissionError(
                    f"安全拦截：`{uname}` 是 `{DEFAULT_NAMESPACE}` 的项目管理员，不允许通过操作员管理接口移除其权限。"
                )

            user_report: dict[str, Any] = {
                "username": uname,
                "display_name": user["display_name"],
                "email": user["email"],
                "user_id": uid,
                "dry_run": bool(dry_run),
                "project_operator": "skipped",
                "quota_groups": [],
            }

            # 1) Remove from specified quota groups first
            for qg in resolved_qgs:
                detail = _fetch_quotagroup_detail(api_client, qg)
                grp = detail.get("quotagroup") or {}
                qg_id = str(grp.get("id") or _quotagroup_full_id(qg))
                matched_sub = next(
                    (
                        s
                        for s in (detail.get("subjects") or [])
                        if isinstance(s, dict)
                        and (s.get("subjectID") == uid or str(s.get("subjectName") or "").casefold() == uname.casefold())
                    ),
                    None,
                )
                if matched_sub is None:
                    user_report["quota_groups"].append({"quota_group": qg, "status": "not_member"})
                    continue
                role = str(matched_sub.get("role") or "")
                if role == "manager":
                    user_report["quota_groups"].append(
                        {"quota_group": qg, "status": "protected_group_manager"}
                    )
                    continue
                if dry_run:
                    user_report["quota_groups"].append({"quota_group": qg, "status": "would_revoke"})
                    continue

                sub_type = str(matched_sub.get("subjectType") or "user")
                _kb_call_api(
                    api_client,
                    f"/capis/hierarchy.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{DEFAULT_NAMESPACE}/quotagroups/{qg_id}/users",
                    "PUT",
                    scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
                    body={
                        "fromQuotagroupID": qg_id,
                        "toQuotagroupID": "",
                        "subject": {"type": sub_type, "id": uid},
                    },
                )
                verify_detail = _fetch_quotagroup_detail(api_client, qg)
                still_there = any(
                    isinstance(s, dict) and s.get("subjectID") == uid
                    for s in (verify_detail.get("subjects") or [])
                )
                if still_there:
                    raise RuntimeError(f"从配额组 `{qg}` 移除用户 `{uname}` 后回读校验仍存在。")
                user_report["quota_groups"].append({"quota_group": qg, "status": "revoked"})

            # 2) Revoke Project Operator role binding if requested
            if revoke_project_operator:
                op_binding = next(
                    (
                        b
                        for b in existing_bindings
                        if str(b.get("group_id") or "") == proj_op_gid and b.get("id")
                    ),
                    None,
                )
                if op_binding is None:
                    user_report["project_operator"] = "not_bound"
                elif dry_run:
                    user_report["project_operator"] = "would_revoke"
                else:
                    from urllib.parse import quote as _url_quote

                    encoded_bid = _url_quote(str(op_binding["id"]), safe=":")
                    _kb_call_api(
                        api_client,
                        f"/capis/auth.brainpp.cn/v1alpha1/userbindings/{encoded_bid}",
                        "DELETE",
                        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
                    )
                    verify_bindings = _fetch_user_project_bindings(api_client, uid)
                    if any(str(b.get("group_id") or "") == proj_op_gid for b in verify_bindings):
                        raise RuntimeError(f"移除用户 `{uname}` 的项目操作员绑定后回读校验仍存在。")
                    user_report["project_operator"] = "revoked"

            results.append(user_report)

    return {
        "ok": True,
        "project": DEFAULT_NAMESPACE,
        "operator": caller_info["username"],
        "dry_run": bool(dry_run),
        "revoke_project_operator": bool(revoke_project_operator),
        "target_quota_groups": resolved_qgs,
        "results": results,
    }


# ---------------------------------------------------------------------------
# GPFS / File Storage Permission Management
# ---------------------------------------------------------------------------


def normalize_storage_mode(mode: str) -> str:
    """Normalize a user-provided storage permission mode to ``READONLY`` or ``READWRITE``."""
    raw = (mode or "").strip()
    if not raw:
        raise ValueError("请明确指定存储权限模式：只读（READONLY）或读写（READWRITE）。")
    cleaned = re.sub(r"\s+", "", raw).casefold()
    resolved = _STORAGE_MODE_ALIASES.get(cleaned)
    if resolved not in STORAGE_GRANTABLE_MODES:
        raise ValueError(
            f"不支持的存储权限模式 `{raw}`：仅支持开通只读（READONLY）或读写（READWRITE）权限，不支持通过助手授予管理员权限。"
        )
    return resolved


def _storage_mode_label(mode: str) -> str:
    return _STORAGE_MODE_LABELS.get((mode or "").upper(), mode or "无")


def _is_personal_protected_storage(bucket_name: str, caller_username: str) -> bool:
    low = (bucket_name or "").strip().casefold()
    if not low:
        return False
    if caller_username and low == caller_username.strip().casefold():
        return True
    return low in _EXTRA_PROTECTED_STORAGES


def _caller_storage_role(bucket_response: dict[str, Any], caller_username: str) -> str:
    caller_low = (caller_username or "").strip().casefold()
    if not caller_low or not isinstance(bucket_response, dict):
        return ""
    if str(bucket_response.get("owner") or "").strip().casefold() == caller_low:
        return "ADMIN"
    perm = str(bucket_response.get("permission") or "").strip().upper()
    if perm in ("ADMIN", "READWRITE", "READONLY"):
        return perm
    for auth in bucket_response.get("authorizations") or []:
        if (
            isinstance(auth, dict)
            and str(auth.get("type") or "").strip().upper() == "USER"
            and str(auth.get("name") or "").strip().casefold() == caller_low
        ):
            return str(auth.get("mode") or "").strip().upper()
    return ""


def _is_caller_storage_admin(bucket_response: dict[str, Any], caller_username: str) -> bool:
    return _caller_storage_role(bucket_response, caller_username) == "ADMIN"


def _storage_user_result(
    user: dict[str, str],
    previous_mode: str,
    mode: str,
    status: str,
) -> dict[str, Any]:
    return {
        "username": user["name"],
        "display_name": user["display_name"],
        "email": user["email"],
        "previous_mode": previous_mode,
        "mode": mode,
        "mode_label": "所有者" if mode == "OWNER" else _storage_mode_label(mode),
        "status": status,
    }


def _user_storage_mode(bucket_response: dict[str, Any], username: str) -> str:
    uname_low = (username or "").strip().casefold()
    if not uname_low or not isinstance(bucket_response, dict):
        return ""
    if str(bucket_response.get("owner") or "").strip().casefold() == uname_low:
        return "OWNER"
    for auth in bucket_response.get("authorizations") or []:
        if not isinstance(auth, dict):
            continue
        if (
            str(auth.get("type") or "").strip().upper() == "USER"
            and str(auth.get("name") or "").strip().casefold() == uname_low
        ):
            return str(auth.get("mode") or "").strip().upper()
    return ""


def _fetch_all_fs_buckets(api_client: Any, caller_username: str) -> list[dict[str, Any]]:
    """Fetch all GPFS/FS buckets visible to ``caller_username`` across pages."""
    all_items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    page = 1
    page_size = 100
    while page <= 20:
        payload = _kb_call_api(
            api_client,
            "/kapi/bucketadm.kubebrain.io/bucketadm/fs/buckets",
            "GET",
            scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
            query_params=[
                ("bucket_request.page", str(page)),
                ("bucket_request.page_size", str(page_size)),
                ("bucket_request.user", caller_username),
                ("bucket_request.from_portal", "true"),
                ("bucket_request.sort_by", "created:desc"),
            ],
        )
        rows = (payload.get("FSBuckets") or []) if isinstance(payload, dict) else []
        total = int(payload.get("total") or 0) if isinstance(payload, dict) else 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            br = row.get("bucket_response") or {}
            if not isinstance(br, dict):
                continue
            bname = str(br.get("bucket") or "").strip()
            fs = str(row.get("fs") or "GPFS").strip()
            fsc = str(row.get("fs_cluster") or "").strip()
            if not bname:
                continue
            key = (bname.casefold(), fs.casefold(), fsc.casefold())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            all_items.append(row)
        if not rows or len(all_items) >= total or len(rows) < page_size:
            break
        page += 1
    return all_items


def _fetch_fs_bucket_detail(
    api_client: Any,
    *,
    bucket: str,
    fs: str,
    fs_cluster: str,
    caller_username: str,
) -> dict[str, Any]:
    payload = _kb_call_api(
        api_client,
        "/kapi/bucketadm.kubebrain.io/bucketadm/fs/bucket",
        "GET",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
        query_params=[
            ("bucket_request.bucket", bucket),
            ("bucket_request.user", caller_username),
            ("bucket_request.from_portal", "true"),
            ("action", "s3:GetBucketPolicy"),
            ("fs", fs),
            ("fs_cluster", fs_cluster),
        ],
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("bucket_response"), dict):
        raise RuntimeError(f"未获取到存储 `{bucket}`（{fs}/{fs_cluster}）的详情数据。")
    return payload


def _check_bucket_authorizations(
    api_client: Any,
    authorizations: list[dict[str, str]],
) -> list[dict[str, Any]]:
    payload = _kb_call_api(
        api_client,
        "/kapi/bucketadm.kubebrain.io/bucketadm/authorizations/check",
        "POST",
        scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
        body={"authorizations": authorizations},
    )
    invalid = (payload.get("authorizations") or []) if isinstance(payload, dict) else []
    return [item for item in invalid if isinstance(item, dict)]


def _summarize_fs_bucket(row: dict[str, Any], caller_username: str) -> dict[str, Any]:
    br = row.get("bucket_response") or {}
    bname = str(br.get("bucket") or "").strip()
    fs = str(row.get("fs") or "GPFS").strip()
    fsc = str(row.get("fs_cluster") or "").strip()
    is_admin = _is_caller_storage_admin(br, caller_username)
    is_personal = _is_personal_protected_storage(bname, caller_username)
    return {
        "bucket": bname,
        "fs": fs,
        "fs_cluster": fsc,
        "backend": f"{fs}/{fsc}" if fsc else fs,
        "owner": str(br.get("owner") or "").strip(),
        "caller_role": _caller_storage_role(br, caller_username),
        "is_admin": is_admin,
        "is_personal_protected": is_personal,
        "manageable": bool(is_admin and not is_personal),
        "member_count": len(br.get("authorizations") or []),
        "disable_auth": bool(br.get("disable_auth")),
    }


def _clean_storage_query(query: str) -> str:
    q = (query or "").strip().strip("`\"' ")
    if not q:
        return ""
    if q.startswith("/mnt/"):
        parts = [p for p in q.split("/") if p]
        if len(parts) >= 3 and parts[0] == "mnt":
            q = parts[2]
        elif parts:
            q = parts[-1]
    q = re.sub(r"(?:的)?(?:共享)?(?:文件)?存储(?:权限)?$", "", q).strip()
    return q


def _strip_gpfs_prefix(bucket_name: str) -> str:
    return re.sub(r"^gpfs\d+-", "", (bucket_name or "").strip().casefold())


def _resolve_storage_bucket(
    query: str,
    buckets: list[dict[str, Any]],
    caller_username: str,
) -> dict[str, Any]:
    """Resolve a full or abbreviated storage name against visible FS buckets.

    Returns a dict with ``status`` in:
    - ``"matched"``: unique manageable storage found (``storage`` + ``raw_item``)
    - ``"ambiguous"``: multiple manageable storages matched (``candidates``)
    - ``"protected_personal"``: matched caller's personal protected storage
    - ``"not_admin"``: matched storage(s) where caller is not admin
    - ``"not_found"``: no storage matched
    """
    cleaned = _clean_storage_query(query)
    if not cleaned:
        return {"status": "not_found", "query": query, "candidates": []}

    q_low = cleaned.casefold()
    tokens = [t for t in re.split(r"[-_\s/]+", q_low) if t]

    all_entries = [(row, _summarize_fs_bucket(row, caller_username)) for row in buckets]
    manageable = [(row, info) for row, info in all_entries if info["manageable"]]

    # 1. Exact full-name match across ALL visible buckets first (so personal / non-admin
    #    exact names give an explicit protective message rather than fuzzy-matching another bucket).
    exact_all = [(row, info) for row, info in all_entries if info["bucket"].casefold() == q_low]
    if exact_all:
        if any(info["is_personal_protected"] for _, info in exact_all):
            row, info = exact_all[0]
            return {"status": "protected_personal", "query": cleaned, "storage": info}
        exact_mgr = [(row, info) for row, info in exact_all if info["manageable"]]
        if len(exact_mgr) == 1:
            row, info = exact_mgr[0]
            return {"status": "matched", "query": cleaned, "storage": info, "raw_item": row}
        if len(exact_mgr) > 1:
            return {
                "status": "ambiguous",
                "query": cleaned,
                "candidates": [info for _, info in exact_mgr],
            }
        return {
            "status": "not_admin",
            "query": cleaned,
            "candidates": [info for _, info in exact_all],
        }

    # 2. Exact match after stripping leading `gpfsN-` prefix among manageable storages
    #    (e.g. `agent-rl` uniquely matches `gpfs1-agent-rl` without colliding with `gpfs1-agent-rl-prod`).
    prefix_exact = [
        (row, info) for row, info in manageable if _strip_gpfs_prefix(info["bucket"]) == q_low
    ]
    if len(prefix_exact) == 1:
        row, info = prefix_exact[0]
        return {"status": "matched", "query": cleaned, "storage": info, "raw_item": row}
    if len(prefix_exact) > 1:
        return {
            "status": "ambiguous",
            "query": cleaned,
            "candidates": [info for _, info in prefix_exact],
        }

    # 3. Substring match or multi-token match among manageable storages
    def _matches(bucket_name: str) -> bool:
        b_low = bucket_name.casefold()
        if q_low in b_low:
            return True
        if len(tokens) >= 2 and all(tok in b_low for tok in tokens):
            return True
        return False

    fuzzy_mgr = [(row, info) for row, info in manageable if _matches(info["bucket"])]
    if len(fuzzy_mgr) == 1:
        row, info = fuzzy_mgr[0]
        return {"status": "matched", "query": cleaned, "storage": info, "raw_item": row}
    if len(fuzzy_mgr) > 1:
        return {
            "status": "ambiguous",
            "query": cleaned,
            "candidates": [info for _, info in fuzzy_mgr],
        }

    # 4. Nothing in manageable storages matched — check if it matched a protected personal
    #    storage or a non-admin storage so we can explain clearly.
    fuzzy_other = [
        (row, info) for row, info in all_entries if not info["manageable"] and _matches(info["bucket"])
    ]
    if fuzzy_other:
        personal_hits = [info for _, info in fuzzy_other if info["is_personal_protected"]]
        if personal_hits and len(personal_hits) == len(fuzzy_other):
            return {"status": "protected_personal", "query": cleaned, "storage": personal_hits[0]}
        return {
            "status": "not_admin",
            "query": cleaned,
            "candidates": [info for _, info in fuzzy_other],
        }

    return {"status": "not_found", "query": cleaned, "candidates": []}


def get_storage_permissions(
    storage_query: str = "",
    user_query: str = "",
    manageable_only: bool = True,
    *,
    client: Any = None,
) -> dict[str, Any]:
    """List manageable GPFS storages, match a storage by partial name, or inspect user storage permissions."""
    if client is None and not _has_brainpp_sdk():
        cmd = ["storage-permissions"]
        if storage_query:
            cmd.extend(["--storage", storage_query])
        if user_query:
            cmd.extend(["--user", user_query])
        if not manageable_only:
            cmd.append("--all-visible")
        return _delegate_to_system_python(cmd)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    userinfo = _fetch_caller_userinfo(api_client)
    caller = str(userinfo.get("name") or current_brain_username() or "").strip()
    if not caller:
        raise RuntimeError("无法识别当前集群登录账号，无法查询存储列表。")

    buckets = _fetch_all_fs_buckets(api_client, caller)
    summaries = [_summarize_fs_bucket(row, caller) for row in buckets]
    manageable_list = [s for s in summaries if s["manageable"]]
    protected_list = [s["bucket"] for s in summaries if s["is_personal_protected"]]

    result: dict[str, Any] = {
        "ok": True,
        "operator": caller,
        "protected_personal_storages": protected_list,
        "manageable_count": len(manageable_list),
        "total_visible_count": len(summaries),
    }

    resolved_users: list[dict[str, str]] = []
    if user_query and user_query.strip():
        tenant_users = _fetch_tenant_users(api_client)
        resolved_users, unresolved_users = _resolve_user_tokens(
            tenant_users, _parse_user_tokens(user_query)
        )
        result["resolved_users"] = [
            {"username": u["name"], "display_name": u["display_name"], "email": u["email"]}
            for u in resolved_users
        ]
        if unresolved_users:
            result["unresolved_users"] = unresolved_users

    if storage_query and storage_query.strip():
        match = _resolve_storage_bucket(storage_query, buckets, caller)
        result["storage_match"] = {k: v for k, v in match.items() if k != "raw_item"}
        if match["status"] == "matched":
            info = match["storage"]
            detail = _fetch_fs_bucket_detail(
                api_client,
                bucket=info["bucket"],
                fs=info["fs"],
                fs_cluster=info["fs_cluster"],
                caller_username=caller,
            )
            br = detail.get("bucket_response") or {}
            auths = [a for a in (br.get("authorizations") or []) if isinstance(a, dict)]
            user_perm_rows: list[dict[str, Any]] = []
            for u in resolved_users:
                cur_mode = _user_storage_mode(br, u["name"])
                user_perm_rows.append(
                    {
                        "username": u["name"],
                        "display_name": u["display_name"],
                        "email": u["email"],
                        "current_mode": cur_mode or "NONE",
                        "current_mode_label": "所有者" if cur_mode == "OWNER" else _storage_mode_label(cur_mode),
                    }
                )
            result["matched_storage"] = {
                **info,
                "member_count": len(auths),
                "user_permissions": user_perm_rows,
            }
        elif match["status"] == "not_found":
            result["manageable_storages"] = manageable_list
        return result

    # No storage_query: list storages (and optionally annotate resolved users' permissions on each)
    shown_rows = (
        [(row, _summarize_fs_bucket(row, caller)) for row in buckets if _summarize_fs_bucket(row, caller)["manageable"]]
        if manageable_only
        else [(row, _summarize_fs_bucket(row, caller)) for row in buckets]
    )

    storages_out: list[dict[str, Any]] = []
    for row, info in shown_rows:
        item = dict(info)
        if resolved_users:
            br = row.get("bucket_response") or {}
            item["user_permissions"] = [
                {
                    "username": u["name"],
                    "current_mode": _user_storage_mode(br, u["name"]) or "NONE",
                    "current_mode_label": (
                        "所有者"
                        if _user_storage_mode(br, u["name"]) == "OWNER"
                        else _storage_mode_label(_user_storage_mode(br, u["name"]))
                    ),
                }
                for u in resolved_users
            ]
        storages_out.append(item)

    result["storages"] = storages_out
    return result


def grant_storage_permission(
    storage: str,
    username: str,
    mode: str,
    *,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Grant ``READONLY`` or ``READWRITE`` permission on an admin-managed GPFS storage.

    Safety guarantees:
    - Caller must be an ``ADMIN`` (or ``owner``) of the target storage.
    - Caller's personal storage (e.g. ``admin_user``) is strictly protected and refused.
    - Only ``READONLY`` and ``READWRITE`` modes can be granted (never ``ADMIN``).
    - Abbreviated storage names are matched only when unambiguous; multiple hits return
      ``requires_storage_confirmation=True`` with candidate list.
    - Non-exact usernames (e.g. Chinese names) return ``requires_username_confirmation=True``.
    - Existing ``owner`` / ``ADMIN`` members are never downgraded.
    - Authorizations are validated via ``/bucketadm/authorizations/check`` before ``PUT``,
      and verified by read-back after ``PUT``.
    """
    target_mode = normalize_storage_mode(mode)
    user_tokens = _parse_user_tokens(username)
    if not user_tokens:
        raise ValueError("请提供要授权的集群用户名（或邮箱）。")
    if len(user_tokens) > 20:
        raise ValueError("单次最多批量授权 20 个用户。")
    if not (storage or "").strip():
        raise ValueError("请提供要授权的存储名称（支持简称或关键词）。")

    if client is None and not _has_brainpp_sdk():
        cmd = [
            "grant-storage",
            "--storage",
            storage.strip(),
            "--username",
            ",".join(user_tokens),
            "--mode",
            target_mode,
        ]
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    userinfo = _fetch_caller_userinfo(api_client)
    caller = str(userinfo.get("name") or current_brain_username() or "").strip()
    if not caller:
        raise RuntimeError("无法识别当前集群登录账号，无法执行存储授权。")

    buckets = _fetch_all_fs_buckets(api_client, caller)
    match = _resolve_storage_bucket(storage, buckets, caller)
    status = match["status"]

    if status == "protected_personal":
        info = match["storage"]
        return {
            "ok": False,
            "error": f"存储 `{info['bucket']}` 属于个人受保护存储，禁止通过助手对外开放权限。",
            "protected_storage": info["bucket"],
        }
    if status == "not_admin":
        names = ", ".join(c["bucket"] for c in match.get("candidates") or [])
        return {
            "ok": False,
            "error": f"当前账号（`{caller}`）不是存储 `{names}` 的管理员，无法为其添加权限。",
            "candidates": match.get("candidates") or [],
        }
    if status == "ambiguous":
        return {
            "ok": False,
            "requires_storage_confirmation": True,
            "query": match.get("query") or storage,
            "error": f"存储关键词 `{storage}` 匹配到多个可管理存储，请确认具体存储全称后再执行授权。",
            "candidates": match.get("candidates") or [],
        }
    if status != "matched":
        manageable = [
            _summarize_fs_bucket(row, caller)
            for row in buckets
            if _summarize_fs_bucket(row, caller)["manageable"]
        ]
        return {
            "ok": False,
            "error": f"未匹配到你拥有管理员权限的存储 `{storage}`，请从可管理存储列表中选择。",
            "manageable_storages": manageable,
        }

    storage_info = match["storage"]
    bucket_name = storage_info["bucket"]
    fs = storage_info["fs"]
    fs_cluster = storage_info["fs_cluster"]

    tenant_users = _fetch_tenant_users(api_client)
    resolved_users, unresolved_items = _resolve_user_tokens(tenant_users, user_tokens)
    if unresolved_items:
        return _unresolved_users_reply(
            unresolved_items,
            extra={
                "storage": storage_info,
                "requested_mode": target_mode,
                "requested_mode_label": _storage_mode_label(target_mode),
            },
        )

    with _STORAGE_MUTATION_LOCK:
        detail = _fetch_fs_bucket_detail(
            api_client,
            bucket=bucket_name,
            fs=fs,
            fs_cluster=fs_cluster,
            caller_username=caller,
        )
        br = detail.get("bucket_response") or {}
        if not _is_caller_storage_admin(br, caller):
            raise PermissionError(f"当前账号（`{caller}`）不具备存储 `{bucket_name}` 的管理员权限。")
        if _is_personal_protected_storage(bucket_name, caller):
            raise PermissionError(f"存储 `{bucket_name}` 属于个人受保护存储，禁止修改权限。")

        owner_name = str(br.get("owner") or "").strip()
        raw_auths = [a for a in (br.get("authorizations") or []) if isinstance(a, dict)]

        # Rebuild clean authorization list preserving all existing USER / GROUP / TENANT entries
        new_auths: list[dict[str, str]] = []
        user_index_map: dict[str, int] = {}
        for auth in raw_auths:
            atype = str(auth.get("type") or "").strip()
            aname = str(auth.get("name") or "").strip()
            amode = str(auth.get("mode") or "").strip()
            if not atype or not aname or not amode:
                continue
            entry = {"type": atype, "name": aname, "mode": amode}
            if atype.upper() == "USER":
                key = aname.casefold()
                if key in user_index_map:
                    continue
                user_index_map[key] = len(new_auths)
            new_auths.append(entry)

        results: list[dict[str, Any]] = []
        mutated = False
        new_or_changed_entries: list[dict[str, str]] = []

        for user in resolved_users:
            uname = user["name"]
            ukey = uname.casefold()
            if owner_name and ukey == owner_name.casefold():
                results.append(_storage_user_result(user, "OWNER", "OWNER", "already_owner_protected"))
                continue

            if ukey in user_index_map:
                idx = user_index_map[ukey]
                prev_mode = str(new_auths[idx].get("mode") or "").upper()
                if prev_mode == "ADMIN":
                    results.append(_storage_user_result(user, "ADMIN", "ADMIN", "already_admin_protected"))
                    continue
                if prev_mode == target_mode:
                    results.append(_storage_user_result(user, prev_mode, target_mode, "already_granted"))
                    continue
                new_auths[idx] = {"type": "USER", "name": uname, "mode": target_mode}
                new_or_changed_entries.append(new_auths[idx])
                mutated = True
                results.append(
                    _storage_user_result(user, prev_mode, target_mode, "would_update" if dry_run else "updated")
                )
            else:
                entry = {"type": "USER", "name": uname, "mode": target_mode}
                user_index_map[ukey] = len(new_auths)
                new_auths.append(entry)
                new_or_changed_entries.append(entry)
                mutated = True
                results.append(
                    _storage_user_result(user, "NONE", target_mode, "would_grant" if dry_run else "granted")
                )

        if mutated and not dry_run:
            # 1) Pre-check newly added/updated authorizations (mirrors Kubebrain Web UI)
            invalid_auths = _check_bucket_authorizations(api_client, new_or_changed_entries)
            if invalid_auths:
                bad_names = ", ".join(str(a.get("name") or "") for a in invalid_auths)
                raise RuntimeError(f"存储授权预检失败，以下账号无效或不可授权：{bad_names}")

            # 2) Build PUT payload preserving existing bucket_response metadata
            bucket_request = dict(br)
            raw_capacity = br.get("capacity")
            if isinstance(raw_capacity, str) and raw_capacity.isdigit():
                capacity_val: Any = int(raw_capacity)
            else:
                capacity_val = raw_capacity
            bucket_request.update(
                {
                    "bucket": bucket_name,
                    "authorizations": new_auths,
                    "description": br.get("description") or "",
                    "target_owner": owner_name,
                    "owner": owner_name,
                    "disable_auth": False,
                    "capacity": capacity_val,
                    "is_shared": bool(br.get("is_shared")),
                    "feishu_webhook": br.get("feishu_webhook") or "",
                }
            )
            _kb_call_api(
                api_client,
                "/kapi/bucketadm.kubebrain.io/bucketadm/fs/bucket",
                "PUT",
                scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
                body={
                    "bucket_request": bucket_request,
                    "fs": fs,
                    "fs_cluster": fs_cluster,
                },
            )

            # 3) Read-back verification
            verify_detail = _fetch_fs_bucket_detail(
                api_client,
                bucket=bucket_name,
                fs=fs,
                fs_cluster=fs_cluster,
                caller_username=caller,
            )
            verify_br = verify_detail.get("bucket_response") or {}
            for item in results:
                if item["status"] in ("granted", "updated"):
                    actual = _user_storage_mode(verify_br, item["username"])
                    if actual != target_mode:
                        raise RuntimeError(
                            f"存储 `{bucket_name}` 授权回读校验失败：用户 `{item['username']}` 期望 `{target_mode}`，实际 `{actual or 'NONE'}`。"
                        )

    return {
        "ok": True,
        "operator": caller,
        "dry_run": bool(dry_run),
        "storage": {
            "bucket": bucket_name,
            "fs": fs,
            "fs_cluster": fs_cluster,
            "backend": storage_info["backend"],
            "owner": storage_info["owner"],
        },
        "mode": target_mode,
        "mode_label": _storage_mode_label(target_mode),
        "results": results,
    }


# ---------------------------------------------------------------------------
# GPU Task Inspection, Bulk Kill & Queue Pinning (`ailab-llmagent`)
# ---------------------------------------------------------------------------

GPU_RUNNING_PHASES: frozenset[str] = frozenset({"running", "starting"})
GPU_QUEUED_PHASES: frozenset[str] = frozenset(
    {"inqueue", "pending", "queued", "waiting", "created", "creating"}
)
_GPU_TASK_MUTATION_LOCK = threading.Lock()
MAX_GPU_TASK_ACTION_TARGETS = 50


def _normalize_gpu_state_filter(state: str) -> str:
    raw = (state or "all").strip().lower()
    if raw in ("", "all", "*"):
        return "all"
    if raw in ("running", "run", "运行中", "运行"):
        return "running"
    if raw in ("queued", "waiting", "pending", "inqueue", "queue", "排队", "排队中", "等待"):
        return "queued"
    raise ValueError(f"不支持的任务状态过滤 {state!r}，仅支持 running（运行中）、queued（排队中）或 all。")


def _parse_gpu_namespace_and_quota_group(
    quota_group: str, namespace: str = ""
) -> tuple[str, str]:
    """Parse optional ``<namespace>:<quota_group>`` or ``<namespace>/<quota_group>``."""
    raw = (quota_group or "llmagent_gpu").strip()
    explicit_ns = (namespace or "").strip()
    parsed_ns = ""
    qg_part = raw
    for sep in (":", "/"):
        if sep in raw:
            left, right = raw.split(sep, 1)
            if left.strip() and right.strip():
                parsed_ns = left.strip()
                qg_part = right.strip()
                break
    # Normalize accidental whitespace inside quota group name, e.g. "mlcoding gpu" -> "mlcoding_gpu"
    qg_part = re.sub(r"\s+", "_", qg_part.strip())
    eff_ns = explicit_ns or parsed_ns or DEFAULT_NAMESPACE
    norm_qg = _normalize_gpu_quota_group(qg_part)
    return eff_ns, norm_qg


def _normalize_gpu_quota_group(quota_group: str) -> str:
    raw = (quota_group or "llmagent_gpu").strip()
    if not raw or raw.lower() in ("default", "gpu"):
        return "llmagent_gpu"
    qg = _normalize_operator_quota_group_token(raw)
    if qg == "llmagent_cpu_task" or qg == "llmagent_cpu":
        raise ValueError(f"配额组 `{qg}` 为纯 CPU 配额组，不支持 GPU 任务管理；请使用 GPU 配额组（默认 `llmagent_gpu`）。")
    return qg


def _parse_task_name_list(task_names: list[str] | tuple[str, ...] | str | None) -> list[str]:
    if not task_names:
        return []
    raw_items = [task_names] if isinstance(task_names, str) else list(task_names)
    out: list[str] = []
    for item in raw_items:
        for part in re.split(r"[,，;；\s]+", str(item or "").strip()):
            cleaned = part.strip()
            if not cleaned:
                continue
            # Auto-extract worker/rjob name from pasted Kubebrain console URLs
            if "://" in cleaned and "/" in cleaned:
                cleaned = cleaned.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0].strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def _classify_rjob_gpu_item(
    raw: dict[str, Any],
    quota_group: str,
    members: list[str],
    *,
    include_zero_gpu: bool = False,
) -> dict[str, Any] | None:
    meta = raw.get("metadata") or {}
    labels = meta.get("labels") or {}
    annotations = meta.get("annotations") or {}
    spec = raw.get("spec") or {}
    status = raw.get("status") or {}

    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
        return None
    name = str(meta.get("name") or "").strip()
    if not name:
        return None
    phase_raw = str(status.get("phase") or status.get("state") or "").strip()
    phase = phase_raw.casefold()
    if phase in GPU_RUNNING_PHASES:
        state_bucket = "running"
    elif phase in GPU_QUEUED_PHASES:
        state_bucket = "queued"
    else:
        return None

    replicas, gpus, cpus, mem_gib = _extract_rjob_resources(spec)
    if gpus <= 0 and not include_zero_gpu:
        return None

    creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown").strip()
    display_name = str(annotations.get("kubebrain.brainpp.cn/showname") or name).strip()
    real_user = _resolve_real_username(creator, (name, display_name), members)
    priority_raw = annotations.get("volcano.brainpp.cn/priority") or labels.get("volcano.brainpp.cn/priority")
    is_pinned = (
        str(annotations.get("volcano.brainpp.cn/top-status") or "").strip().lower() == "set"
        or str(labels.get("volcano.brainpp.cn/top-status") or "").strip().lower() == "set"
    )
    return {
        "source": "rjob",
        "name": name,
        "display_name": display_name,
        "uid": str(meta.get("uid") or ""),
        "resource_version": str(meta.get("resourceVersion") or ""),
        "namespace": str(meta.get("namespace") or DEFAULT_NAMESPACE),
        "quota_group": quota_group,
        "creator": creator,
        "username": real_user,
        "phase": phase_raw or "Unknown",
        "state": state_bucket,
        "gpus": gpus,
        "cpus": cpus,
        "memory_gib": mem_gib,
        "replicas": replicas,
        "priority": int(priority_raw) if str(priority_raw or "").isdigit() else None,
        "is_pinned": is_pinned,
        "top_time": str(annotations.get("volcano.brainpp.cn/top-time") or ""),
        "node_name": "",
        "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
    }


def _classify_rlaunch_gpu_item(
    raw: dict[str, Any],
    quota_group: str,
    members: list[str],
    *,
    include_zero_gpu: bool = False,
) -> dict[str, Any] | None:
    if labels_resource_type(raw) != "worker":
        return None
    meta = raw.get("metadata") or {}
    labels = meta.get("labels") or {}
    annotations = meta.get("annotations") or {}
    spec = raw.get("spec") or {}
    status = raw.get("status") or {}

    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
        return None
    name = str(meta.get("name") or "").strip()
    if not name:
        return None

    gpus = int(_resource_from_container_spec(spec, "nvidia.com/gpu", "gpu"))
    if gpus <= 0 and not include_zero_gpu:
        return None

    phase_raw = str(status.get("phase") or status.get("state") or "").strip()
    phase = phase_raw.casefold()
    conditions = [c for c in (status.get("conditions") or []) if isinstance(c, dict)]
    has_node = bool(spec.get("nodeName") or status.get("nodeName"))
    scheduled_true = any(c.get("type") == "PodScheduled" and c.get("status") == "True" for c in conditions)
    scheduled_false = any(c.get("type") == "PodScheduled" and c.get("status") == "False" for c in conditions)

    if phase in GPU_QUEUED_PHASES or (
        phase in {"starting", "creating"} and not has_node and not scheduled_true and scheduled_false
    ):
        state_bucket = "queued"
    elif phase in GPU_RUNNING_PHASES:
        state_bucket = "running"
    else:
        return None

    cpus = int(_resource_from_container_spec(spec, "cpu", "cpu"))
    mem_gib = round(float(_resource_from_container_spec(spec, "memory", "memory") / Decimal(1024**3)), 1)
    creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown").strip()
    display_name = str(
        labels.get("workspace.brainpp.cn/name")
        or annotations.get("kubebrain.brainpp.cn/showname")
        or name
    ).strip()
    real_user = _resolve_real_username(creator, (name, display_name), members)
    node_name = str(status.get("nodeName") or spec.get("nodeName") or "")
    return {
        "source": "rlaunch",
        "name": name,
        "display_name": display_name,
        "uid": str(meta.get("uid") or ""),
        "resource_version": str(meta.get("resourceVersion") or ""),
        "namespace": str(meta.get("namespace") or DEFAULT_NAMESPACE),
        "quota_group": quota_group,
        "creator": creator,
        "username": real_user,
        "phase": phase_raw or "Unknown",
        "state": state_bucket,
        "gpus": gpus,
        "cpus": cpus,
        "memory_gib": mem_gib,
        "replicas": 1,
        "priority": None,
        "is_pinned": False,
        "top_time": "",
        "node_name": node_name,
        "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
    }


def _fetch_qg_member_names(
    api_client: Any, quota_group: str, *, namespace: str = DEFAULT_NAMESPACE
) -> list[str]:
    eff_ns = (namespace or "").strip() or DEFAULT_NAMESPACE
    try:
        payload = _kb_call_api(
            api_client,
            f"/kapis/quota.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{eff_ns}/quotagroups",
            "GET",
            scope=f"/{DEFAULT_TENANT}/{eff_ns}",
            query_params=[("keywords", quota_group)],
        )
        rows = ((payload.get("data") or {}).get("data") or []) if isinstance(payload, dict) else []
        for row in rows:
            grp = row.get("quotagroup") or {}
            if grp.get("name") == quota_group:
                return sorted(
                    {
                        str(item.get("name") or "").strip()
                        for item in (row.get("subjects") or [])
                        if isinstance(item, dict) and item.get("name")
                    },
                    key=len,
                    reverse=True,
                )
    except Exception:  # noqa: BLE001
        pass
    return []


def _resolve_gpu_task_username_filter(
    api_client: Any,
    username: str,
    *,
    strict_for_write: bool = False,
) -> tuple[str | None, list[dict[str, str]]]:
    """Resolve optional username filter for GPU task list/kill/pin.

    Returns ``(resolved_username_or_none_for_all, ambiguous_candidates)``.
    When ``strict_for_write=True``, a Chinese name or partial substring is NEVER
    silently resolved — it returns ``(None, candidates)`` so the caller asks the
    user to confirm the exact English username.
    """
    raw = (username or "").strip().lstrip("@").strip()
    if not raw or raw.lower() in ("all", "*"):
        return None, []
    if raw.lower() in ("mine", "me", "self"):
        me = current_brain_username()
        if not me:
            raise ValueError("无法识别当前登录集群用户名，请显式传入具体用户名。")
        return me.lower(), []

    # Fast path for pure ASCII cluster usernames (no Chinese characters)
    has_non_ascii = any(ord(ch) > 127 for ch in raw)
    if not has_non_ascii and "@" not in raw:
        return raw.lower(), []

    try:
        tenant_users = _fetch_tenant_users(api_client)
    except Exception:  # noqa: BLE001
        if strict_for_write and has_non_ascii:
            raise ValueError(f"无法解析中文名 `{raw}` 对应的集群账号，请直接提供英文用户名。")
        return raw.lower(), []

    exact, candidates = _resolve_user_for_operator_query(raw, tenant_users)
    if exact is not None:
        return exact["name"].lower(), []
    if not strict_for_write and len(candidates) == 1:
        return candidates[0]["name"].lower(), []
    return None, [
        {
            "username": c["name"],
            "display_name": c["display_name"],
            "email": c["email"],
            "user_id": c["id"],
        }
        for c in candidates[:10]
    ]


def _fetch_active_rjob_nodes(
    rjob_client: Any,
    quota_group: str,
    rjob_names: list[str] | None = None,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, set[str]]:
    """Return ``rjob_name -> {nodeName, ...}`` for active replicas in *quota_group*.

    Kubebrain ``rjobs`` CRs do not store scheduled ``nodeName`` on the parent object;
    node placement lives on child ``replicas``.
    When ``rjob_names`` is provided on a live Kubebrain client, uses Kylin's indexed
    ``/replicas?labelSelector=rjob.brainpp.cn/rjob-name in (...)`` in small parallel
    batches (~0.5-1.5s for ~60-100 active rjobs vs ~11-48s for full-namespace scan).
    Falls back to K8s watch-cache listing when running against mocked clients or if
    Kylin is unavailable.
    """
    inactive_phases = STOPPED_PHASES | {"succeeded", "failed", "error", "completed"}
    raw_replicas: list[dict[str, Any]] | None = None

    cluster_entry = str(getattr(rjob_client, "cluster_entry", "") or "").rstrip("/")
    username = str(getattr(rjob_client, "username", "") or "")
    password = str(getattr(rjob_client, "password", "") or "")
    clean_names = [n for n in dict.fromkeys(rjob_names or []) if n]

    eff_ns = (namespace or "").strip() or DEFAULT_NAMESPACE
    if cluster_entry and username and password and clean_names:
        uri = (
            f"{cluster_entry}/kapis/rjob.brainpp.cn/v1alpha1"
            f"/tenants/{DEFAULT_TENANT}/projects/{eff_ns}/replicas"
        )
        verifyssl = bool(getattr(rjob_client, "verifyssl", True))
        chunk_size = 20
        chunks = [clean_names[i : i + chunk_size] for i in range(0, len(clean_names), chunk_size)]
        try:
            from concurrent.futures import ThreadPoolExecutor
            import requests  # type: ignore

            def _fetch_chunk(names_chunk: list[str]) -> list[dict[str, Any]]:
                sel = f"rjob.brainpp.cn/rjob-name in ({','.join(names_chunk)})"
                resp = requests.get(
                    uri,
                    params={"labelSelector": sel},
                    auth=(username, password),
                    timeout=15,
                    verify=verifyssl,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"kylin replicas status {resp.status_code}")
                data = resp.json()
                items = data.get("items") if isinstance(data, dict) else None
                if not isinstance(items, list):
                    raise RuntimeError("unexpected kylin replicas schema")
                return [it for it in items if isinstance(it, dict)]

            collected: list[dict[str, Any]] = []
            if len(chunks) == 1:
                collected.extend(_fetch_chunk(chunks[0]))
            else:
                with ThreadPoolExecutor(max_workers=min(6, len(chunks))) as pool:
                    for part in pool.map(_fetch_chunk, chunks):
                        collected.extend(part)
            raw_replicas = collected
        except Exception:  # noqa: BLE001
            raw_replicas = None

    if raw_replicas is None:
        selector = f"quotagroup.brainpp.cn/quotagroup={quota_group}"
        try:
            res = rjob_client.api.list_namespaced_custom_object(
                group="rjob.brainpp.cn",
                version="v1alpha1",
                namespace=eff_ns,
                plural="replicas",
                label_selector=selector,
                resource_version="0",
                _request_timeout=45,
            )
            raw_replicas = res.get("items") or []
        except Exception:  # noqa: BLE001
            raw_replicas = []

    nodes_by_rjob: dict[str, set[str]] = {}
    for rep in raw_replicas:
        status = rep.get("status") or {}
        phase = str(status.get("phase") or status.get("state") or "").strip().casefold()
        if phase in inactive_phases:
            continue
        meta = rep.get("metadata") or {}
        if meta.get("deletionTimestamp"):
            continue
        labels = meta.get("labels") or {}
        rjob_name = str(labels.get("rjob.brainpp.cn/rjob-name") or "").strip()
        spec = rep.get("spec") or {}
        r_node = str(status.get("nodeName") or spec.get("nodeName") or "").strip()
        if rjob_name and r_node:
            nodes_by_rjob.setdefault(rjob_name, set()).add(r_node)
    return nodes_by_rjob


def _list_active_rjobs_fast(
    rjob_client: Any,
    quota_group: str,
    *,
    state: str = "all",
    namespace: str = DEFAULT_NAMESPACE,
) -> list[dict[str, Any]]:
    """Fetch active rjobs via Kubebrain Kylin API (server-side phase filter, ~1-2s).

    Falls back to standard K8s CRD listing when running against mocked clients
    or if the Kylin endpoint is unavailable.
    """
    eff_ns = (namespace or "").strip() or DEFAULT_NAMESPACE
    cluster_entry = str(getattr(rjob_client, "cluster_entry", "") or "").rstrip("/")
    username = str(getattr(rjob_client, "username", "") or "")
    password = str(getattr(rjob_client, "password", "") or "")
    if cluster_entry and username and password:
        if state == "running":
            phases = ["Running", "Starting"]
        elif state == "queued":
            phases = ["Pending", "Inqueue"]
        else:
            phases = ["Running", "Starting", "Pending", "Inqueue"]

        uri = (
            f"{cluster_entry}/kapis/rjob.brainpp.cn/v1alpha1"
            f"/tenants/{DEFAULT_TENANT}/projects/{eff_ns}/rjobs"
        )
        try:
            import requests  # type: ignore

            collected: list[dict[str, Any]] = []
            page_size = 200
            for page in range(1, 16):
                params: dict[str, Any] = {
                    "page": page,
                    "pageSize": page_size,
                    "sortBy": "creationTimestamp:desc",
                    "self": "false",
                    "quotagroups": [quota_group],
                    "phases": phases,
                }
                resp = requests.get(
                    uri,
                    params=params,
                    auth=(username, password),
                    timeout=15,
                    verify=bool(getattr(rjob_client, "verifyssl", True)),
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"kylin status {resp.status_code}")
                payload = resp.json()
                data_obj = payload.get("data") if isinstance(payload, dict) else None
                rows = data_obj.get("data") if isinstance(data_obj, dict) else None
                if not isinstance(rows, list):
                    raise RuntimeError("unexpected kylin response schema")
                collected.extend(r for r in rows if isinstance(r, dict))
                total = int(data_obj.get("total") or 0)
                if len(rows) < page_size or (total > 0 and len(collected) >= total):
                    return collected
            return collected
        except Exception:  # noqa: BLE001
            pass

    selector = f"quotagroup.brainpp.cn/quotagroup={quota_group}"
    return _list_custom_objects(
        rjob_client, "rjob.brainpp.cn", "v1alpha1", eff_ns, "rjobs", label_selector=selector
    )


def _collect_gpu_tasks(
    rjob_client: Any,
    *,
    quota_group: str,
    namespace: str = DEFAULT_NAMESPACE,
    task_type: str = "all",
    state: str = "all",
    user_filter: str | None = None,
    node_name: str = "",
    include_zero_gpu: bool = False,
    include_nodes: bool = False,
) -> list[dict[str, Any]]:
    eff_ns = (namespace or "").strip() or DEFAULT_NAMESPACE
    api_client = rjob_client.api.api_client
    members = _fetch_qg_member_names(api_client, quota_group, namespace=eff_ns)
    selector = f"quotagroup.brainpp.cn/quotagroup={quota_group}"
    node_filter = (node_name or "").strip().lower()
    need_nodes = bool(node_filter or include_nodes)
    items: list[dict[str, Any]] = []

    if task_type in ("all", "rjob"):
        rjob_candidates: list[dict[str, Any]] = []
        for raw in _list_active_rjobs_fast(
            rjob_client, quota_group, state=state, namespace=eff_ns
        ):
            item = _classify_rjob_gpu_item(raw, quota_group, members, include_zero_gpu=include_zero_gpu)
            if item is None:
                continue
            if state != "all" and item["state"] != state:
                continue
            if user_filter and user_filter not in (item["username"].lower(), item["creator"].lower()):
                continue
            rjob_candidates.append(item)

        if need_nodes and rjob_candidates:
            running_names = [it["name"] for it in rjob_candidates if it["state"] == "running"]
            rjob_nodes_map = _fetch_active_rjob_nodes(
                rjob_client, quota_group, rjob_names=running_names, namespace=eff_ns
            )
            for item in rjob_candidates:
                nodes = rjob_nodes_map.get(item["name"])
                if nodes:
                    item["node_name"] = ",".join(sorted(nodes))
                if not node_filter or node_filter in (item.get("node_name") or "").lower():
                    items.append(item)
        elif not node_filter:
            items.extend(rjob_candidates)

    if task_type in ("all", "rlaunch"):
        for raw in _list_custom_objects(
            rjob_client, "workspace.brainpp.cn", "v1alpha1", eff_ns, "processes", label_selector=selector
        ):
            item = _classify_rlaunch_gpu_item(raw, quota_group, members, include_zero_gpu=include_zero_gpu)
            if item is None:
                continue
            if state != "all" and item["state"] != state:
                continue
            if user_filter and user_filter not in (item["username"].lower(), item["creator"].lower()):
                continue
            if node_filter and node_filter not in (item.get("node_name") or "").lower():
                continue
            items.append(item)

    items.sort(
        key=lambda t: (
            0 if t["state"] == "running" else 1,
            0 if int(t.get("gpus") or 0) > 0 else 1,
            0 if t["is_pinned"] else 1,
            -(int(t["priority"]) if t["priority"] is not None else -1),
            t.get("created_at") or "",
        )
    )
    return items


def list_gpu_tasks(
    username: str = "all",
    state: str = "all",
    quota_group: str = "llmagent_gpu",
    task_type: str = "all",
    node_name: str = "",
    include_zero_gpu: bool = False,
    include_nodes: bool = False,
    pinned_only: bool = False,
    limit: int = 100,
    *,
    client: Any = None,
) -> dict[str, Any]:
    """List running and/or queued GPU tasks (rjob + rlaunch) in a GPU quota group."""
    norm_state = _normalize_gpu_state_filter(state)
    eff_ns, norm_qg = _parse_gpu_namespace_and_quota_group(quota_group)
    norm_type = (task_type or "all").strip().lower()
    if norm_type not in ("all", "rjob", "rlaunch"):
        raise ValueError(f"不支持的 task_type={task_type!r}，仅支持 all / rjob / rlaunch。")
    clean_node = (node_name or "").strip()
    effective_zero_gpu = bool(include_zero_gpu or clean_node)
    effective_nodes = bool(include_nodes or clean_node)

    if client is None and not _has_brainpp_sdk():
        qg_arg = f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg
        cmd = [
            "gpu-tasks",
            "--username",
            username or "all",
            "--state",
            norm_state,
            "--quota-group",
            qg_arg,
            "--task-type",
            norm_type,
            "--limit",
            str(limit),
        ]
        if clean_node:
            cmd.extend(["--node-name", clean_node])
        if effective_zero_gpu:
            cmd.append("--include-zero-gpu")
        if effective_nodes:
            cmd.append("--include-nodes")
        if pinned_only:
            cmd.append("--pinned-only")
        return _delegate_to_system_python(cmd, timeout=120 if effective_nodes else 60)

    rjob_client = client or _build_rjob_client(eff_ns)
    user_filter, ambiguous = _resolve_gpu_task_username_filter(
        rjob_client.api.api_client,
        username,
        strict_for_write=False,
    )
    if ambiguous:
        return {
            "ok": False,
            "requires_username_confirmation": True,
            "query": username,
            "error": f"`{username}` 匹配到多个集群账号，请确认具体英文用户名后再查询。",
            "candidates": ambiguous,
        }

    items = _collect_gpu_tasks(
        rjob_client,
        quota_group=norm_qg,
        namespace=eff_ns,
        task_type=norm_type,
        state=norm_state,
        user_filter=user_filter,
        node_name=clean_node,
        include_zero_gpu=effective_zero_gpu,
        include_nodes=effective_nodes,
    )
    if pinned_only:
        items = [t for t in items if t.get("is_pinned")]

    running_items = [t for t in items if t["state"] == "running"]
    queued_items = [t for t in items if t["state"] == "queued"]

    user_buckets: dict[str, dict[str, Any]] = {}
    for t in items:
        uname = t["username"]
        bucket = user_buckets.setdefault(
            uname,
            {
                "username": uname,
                "running_tasks": 0,
                "running_gpus": 0,
                "queued_tasks": 0,
                "queued_gpus": 0,
                "pinned_queued_tasks": 0,
            },
        )
        if t["state"] == "running":
            bucket["running_tasks"] += 1
            bucket["running_gpus"] += int(t["gpus"])
        else:
            bucket["queued_tasks"] += 1
            bucket["queued_gpus"] += int(t["gpus"])
            if t["is_pinned"]:
                bucket["pinned_queued_tasks"] += 1

    by_user = sorted(
        user_buckets.values(),
        key=lambda row: (row["running_gpus"] + row["queued_gpus"], row["running_tasks"] + row["queued_tasks"]),
        reverse=True,
    )

    if limit is not None and int(limit) <= 0:
        returned_items = items
    else:
        clamped = max(1, min(int(limit or 100), 200))
        returned_items = items[:clamped]
    return {
        "ok": True,
        "namespace": eff_ns,
        "quota_group": norm_qg,
        "state_filter": norm_state,
        "task_type": norm_type,
        "username_filter": user_filter or "all",
        "pinned_only": bool(pinned_only),
        "pinned_count": sum(1 for t in items if t.get("is_pinned")),
        "running_count": len(running_items),
        "running_gpus": sum(int(t["gpus"]) for t in running_items),
        "queued_count": len(queued_items),
        "queued_gpus": sum(int(t["gpus"]) for t in queued_items),
        "total_tasks": len(items),
        "returned_tasks": len(returned_items),
        "truncated": len(items) > len(returned_items),
        "total_gpus": sum(int(t["gpus"]) for t in items),
        "by_user": by_user,
        "tasks": returned_items,
    }


def _select_gpu_targets(
    inventory: list[dict[str, Any]],
    *,
    task_names: list[str],
    all_matching: bool,
    name_prefix: str = "",
    missing_out: list[str] | None = None,
) -> list[dict[str, Any]]:
    import fnmatch

    clean_prefix = (name_prefix or "").strip().casefold()
    if task_names:
        selected: list[dict[str, Any]] = []
        seen_uids: set[tuple[str, str]] = set()
        for wanted in task_names:
            if any(ch in wanted for ch in ("*", "?")):
                w_low = wanted.casefold()
                matches = [
                    t
                    for t in inventory
                    if fnmatch.fnmatch(str(t["name"]).casefold(), w_low)
                    or fnmatch.fnmatch(str(t["display_name"]).casefold(), w_low)
                ]
                if not matches:
                    raise ValueError(f"未在当前过滤范围内找到匹配通配符 `{wanted}` 的活动任务。")
            else:
                matches = [
                    t
                    for t in inventory
                    if wanted in (t["name"], t["display_name"])
                ]
                if not matches:
                    # Fallback: prefix match on display_name/name ONLY when uniquely identifying a single task
                    w_low = wanted.casefold()
                    pref = [
                        t
                        for t in inventory
                        if str(t["name"]).casefold().startswith(w_low)
                        or str(t["display_name"]).casefold().startswith(w_low)
                    ]
                    if len(pref) == 1:
                        matches = pref
                    elif missing_out is not None:
                        missing_out.append(wanted)
                        continue
                    else:
                        raise ValueError(
                            f"未在当前过滤范围内找到活动 GPU 任务 `{wanted}`（请核对任务名、状态或所属用户；按前缀批量匹配请传 `name_prefix`）。"
                        )
                if len(matches) > 1:
                    exact_name = [t for t in matches if t["name"] == wanted]
                    if len(exact_name) == 1:
                        matches = exact_name
                    else:
                        cand = ", ".join(t["name"] for t in matches[:5])
                        raise ValueError(f"任务名 `{wanted}` 命中多个任务（{cand}），请使用精确任务 ID。")
            for m in matches:
                key = (m["source"], m["uid"] or m["name"])
                if key not in seen_uids:
                    seen_uids.add(key)
                    selected.append(m)
        return selected

    if clean_prefix:
        matched = [
            t
            for t in inventory
            if str(t["name"]).casefold().startswith(clean_prefix)
            or str(t["display_name"]).casefold().startswith(clean_prefix)
        ]
        if not matched:
            raise ValueError(f"未在当前过滤范围内找到以 `{name_prefix.strip()}` 开头的活动任务。")
        return matched

    if all_matching:
        return list(inventory)
    raise ValueError("请指定要操作的精确任务名 `task_names`、前缀 `name_prefix`，或显式传入 `all_matching=True`。")


def kill_gpu_tasks(
    *,
    username: str = "",
    state: str = "all",
    task_names: list[str] | tuple[str, ...] | str | None = None,
    name_prefix: str = "",
    node_names: list[str] | tuple[str, ...] | str | None = None,
    idle_only: bool = False,
    all_matching: bool = False,
    quota_group: str = "llmagent_gpu",
    task_type: str = "all",
    dry_run: bool = False,
    max_targets: int = MAX_GPU_TASK_ACTION_TARGETS,
    whitelist_file: str | Path | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Kill one or more running/queued GPU tasks (`rjob` / `rlaunch`) as project/queue manager.

    Supported patterns:
    - Specific task(s): ``task_names=["..."]`` (optional ``username`` / ``state`` guard)
    - Node-scoped GPU tasks: ``node_names=["1717", "1655"]`` (strictly GPU tasks on those nodes)
    - Idle (non-whitelisted) GPU tasks: ``idle_only=True`` (strictly excludes weekly whitelist)
    - Prefix-filtered task(s): ``username="alice", name_prefix="zuijiang"``
    - All running GPU tasks of a user: ``username="alice", state="running", all_matching=True``
    - All queued GPU tasks of a user: ``username="alice", state="queued", all_matching=True``
    - All queued GPU tasks in the queue: ``username="all", state="queued", all_matching=True``
    """
    norm_state = _normalize_gpu_state_filter(state)
    eff_ns, norm_qg = _parse_gpu_namespace_and_quota_group(quota_group)
    norm_type = (task_type or "all").strip().lower()
    if norm_type not in ("all", "rjob", "rlaunch"):
        raise ValueError(f"不支持的 task_type={task_type!r}，仅支持 all / rjob / rlaunch。")

    parsed_names = _parse_task_name_list(task_names)
    parsed_nodes = _parse_task_name_list(node_names)
    clean_prefix = (name_prefix or "").strip()
    if (parsed_nodes or idle_only) and norm_state == "all":
        norm_state = "running"
    effective_all_matching = bool(all_matching or parsed_nodes or idle_only)
    if not parsed_names and not clean_prefix and not effective_all_matching:
        raise ValueError("请提供要停止的任务名 `task_names`、节点 `node_names`、`idle_only=True`、前缀 `name_prefix`，或设置 `all_matching=True` 批量停止。")

    raw_user = (username or "").strip()
    is_all_users = not raw_user or raw_user.lower() in ("all", "*")
    if (
        all_matching
        and not parsed_names
        and not clean_prefix
        and not parsed_nodes
        and not idle_only
        and is_all_users
        and norm_state != "queued"
    ):
        raise ValueError(
            "安全拦截：批量 Kill 全队列任务仅允许针对排队中（queued）的 GPU 任务；"
            "如需 Kill 运行中（running）任务，必须指定具体用户名、节点 `node_names`、`idle_only=True`、精确任务名或前缀。"
        )

    if client is None and not _has_brainpp_sdk():
        qg_arg = f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg
        cmd = [
            "kill-gpu-tasks",
            "--state",
            norm_state,
            "--quota-group",
            qg_arg,
            "--task-type",
            norm_type,
            "--max-targets",
            str(max_targets),
        ]
        if raw_user:
            cmd.extend(["--username", raw_user])
        if parsed_names:
            cmd.extend(["--task-names", ",".join(parsed_names)])
        if parsed_nodes:
            cmd.extend(["--node-names", ",".join(parsed_nodes)])
        if idle_only:
            cmd.append("--idle-only")
        if clean_prefix:
            cmd.extend(["--name-prefix", clean_prefix])
        if all_matching:
            cmd.append("--all-matching")
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd, timeout=120)

    rjob_client = client or _build_rjob_client(eff_ns)
    api_client = rjob_client.api.api_client

    user_filter, ambiguous = _resolve_gpu_task_username_filter(
        api_client,
        raw_user,
        strict_for_write=True,
    )
    if raw_user and not is_all_users and user_filter is None:
        return {
            "ok": False,
            "requires_username_confirmation": bool(ambiguous),
            "query": raw_user,
            "error": (
                f"`{raw_user}` 不是精确的集群英文用户名；为防误杀他人任务，请确认具体英文 `username` 后再执行。"
                if ambiguous
                else f"在 `{DEFAULT_TENANT}` 租户中未找到用户 `{raw_user}`。"
            ),
            "candidates": ambiguous,
        }

    caller_info = _verify_caller_can_manage_operators(
        api_client,
        need_project_level=False,
        target_quota_groups=[norm_qg],
        namespace=eff_ns,
    )

    inventory = _collect_gpu_tasks(
        rjob_client,
        quota_group=norm_qg,
        namespace=eff_ns,
        task_type=norm_type,
        state=norm_state,
        user_filter=user_filter,
        include_zero_gpu=bool(parsed_names) and not parsed_nodes and not idle_only,
        include_nodes=bool(parsed_nodes),
    )
    if parsed_nodes:
        node_tokens = [n.strip().casefold() for n in parsed_nodes if n.strip()]
        inventory = [
            t
            for t in inventory
            if int(t.get("gpus") or 0) > 0
            and str(t.get("node_name") or "").strip()
            and any(tok in str(t.get("node_name") or "").casefold() for tok in node_tokens)
        ]
    if idle_only:
        wl = load_kill_whitelist(whitelist_file=whitelist_file)
        wl_users = {u.casefold() for u in (wl.get("usernames") or [])}
        for grp in _normalize_quota_groups(wl.get("quota_groups")):
            for u in grp.get("users") or []:
                wl_users.add(u.casefold())
        wl_patterns = [p.casefold() for p in (wl.get("task_patterns") or []) if p]
        import fnmatch as _fnmatch

        def _in_whitelist(item: dict[str, Any]) -> bool:
            if str(item.get("username") or "").strip().casefold() in wl_users:
                return True
            nm = str(item.get("name") or "").casefold()
            dn = str(item.get("display_name") or "").casefold()
            for pat in wl_patterns:
                if "*" in pat or "?" in pat:
                    if _fnmatch.fnmatchcase(nm, pat) or _fnmatch.fnmatchcase(dn, pat):
                        return True
                elif pat in nm or pat in dn:
                    return True
            return False

        inventory = [
            t
            for t in inventory
            if int(t.get("gpus") or 0) > 0 and not _in_whitelist(t)
        ]
    missing_names: list[str] = []
    targets = _select_gpu_targets(
        inventory,
        task_names=parsed_names,
        all_matching=effective_all_matching,
        name_prefix=clean_prefix,
        missing_out=missing_names if (parsed_names and not dry_run) else None,
    )
    if len(targets) > max_targets:
        raise ValueError(
            f"命中任务数（{len(targets)}）超过单次安全上限（{max_targets}），请缩小范围或分批操作。"
        )

    if not targets:
        if missing_names and not dry_run:
            already_rows = [
                {
                    "source": "rjob",
                    "name": m,
                    "display_name": m,
                    "username": "",
                    "state": "stopped",
                    "phase": "Stopped",
                    "gpus": 0,
                    "status": "already_stopped",
                }
                for m in missing_names
            ]
            return {
                "ok": True,
                "namespace": eff_ns,
                "quota_group": norm_qg,
                "operator": caller_info["username"],
                "dry_run": False,
                "state_filter": norm_state,
                "username_filter": user_filter or "all",
                "matched_count": len(already_rows),
                "stopped_count": len(already_rows),
                "failed_count": 0,
                "total_gpus": 0,
                "results": already_rows,
                "message": "所选任务均已自行结束或已停止。",
            }
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": norm_qg,
            "operator": caller_info["username"],
            "dry_run": bool(dry_run),
            "state_filter": norm_state,
            "username_filter": user_filter or "all",
            "matched_count": 0,
            "total_gpus": 0,
            "results": [],
            "message": "当前没有匹配的 GPU 任务。",
        }

    if dry_run:
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": norm_qg,
            "operator": caller_info["username"],
            "dry_run": True,
            "state_filter": norm_state,
            "username_filter": user_filter or "all",
            "matched_count": len(targets),
            "total_gpus": sum(int(t["gpus"]) for t in targets),
            "results": [
                {
                    "source": t["source"],
                    "name": t["name"],
                    "display_name": t["display_name"],
                    "username": t["username"],
                    "state": t["state"],
                    "phase": t["phase"],
                    "gpus": t["gpus"],
                    "node_name": t.get("node_name") or "",
                    "status": "would_kill",
                }
                for t in targets
            ],
        }

    results: list[dict[str, Any]] = [
        {
            "source": "rjob",
            "name": m,
            "display_name": m,
            "username": "",
            "state": "stopped",
            "phase": "Stopped",
            "gpus": 0,
            "status": "already_stopped",
        }
        for m in missing_names
    ]
    with _GPU_TASK_MUTATION_LOCK:
        for t in targets:
            kind = t["source"]
            tname = t["name"]
            entry: dict[str, Any] = {
                "source": kind,
                "name": tname,
                "display_name": t["display_name"],
                "username": t["username"],
                "state": t["state"],
                "phase": t["phase"],
                "gpus": t["gpus"],
                "status": "unknown",
            }
            try:
                if kind == "rjob":
                    raw = rjob_client.api.get_namespaced_custom_object(
                        group="rjob.brainpp.cn",
                        version="v1alpha1",
                        namespace=eff_ns,
                        plural="rjobs",
                        name=tname,
                        _request_timeout=15,
                    )
                    meta = raw.get("metadata") or {}
                    spec = raw.get("spec") or {}
                    labels = meta.get("labels") or {}
                    if str(meta.get("uid") or "") != t["uid"]:
                        raise RuntimeError(f"rjob `{tname}` UID 已变化，已跳过停止。")
                    if str(labels.get("quotagroup.brainpp.cn/quotagroup") or "") != norm_qg:
                        raise RuntimeError(f"rjob `{tname}` 配额组已变化，已跳过停止。")
                    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
                        entry["status"] = "already_stopped"
                        results.append(entry)
                        continue
                    rjob_client.api.create_namespaced_custom_object(
                        group="rjob.brainpp.cn",
                        version="v1alpha1",
                        namespace=eff_ns,
                        plural=f"rjobs/{tname}/stop",
                        body=raw,
                        _request_timeout=15,
                    )
                    DEFAULT_WATCHER.unwatch("rjob", tname)
                    # Post-stop readback verification
                    fresh = rjob_client.api.get_namespaced_custom_object(
                        group="rjob.brainpp.cn",
                        version="v1alpha1",
                        namespace=eff_ns,
                        plural="rjobs",
                        name=tname,
                        _request_timeout=15,
                    )
                    f_meta = fresh.get("metadata") or {}
                    f_spec = fresh.get("spec") or {}
                    f_phase = str((fresh.get("status") or {}).get("phase") or "").casefold()
                    if f_meta.get("deletionTimestamp") or f_spec.get("stopTimestamp") or f_phase in STOPPED_PHASES:
                        entry["status"] = "stopped"
                    else:
                        entry["status"] = "stop_requested"
                else:
                    raw = rjob_client.api.get_namespaced_custom_object(
                        group="workspace.brainpp.cn",
                        version="v1alpha1",
                        namespace=eff_ns,
                        plural="processes",
                        name=tname,
                        _request_timeout=15,
                    )
                    meta = raw.get("metadata") or {}
                    spec = raw.get("spec") or {}
                    labels = meta.get("labels") or {}
                    if str(meta.get("uid") or "") != t["uid"]:
                        raise RuntimeError(f"rlaunch worker `{tname}` UID 已变化，已跳过停止。")
                    if str(labels.get("quotagroup.brainpp.cn/quotagroup") or "") != norm_qg:
                        raise RuntimeError(f"rlaunch worker `{tname}` 配额组已变化，已跳过停止。")
                    if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
                        entry["status"] = "already_stopped"
                        results.append(entry)
                        continue
                    proc = subprocess.run(
                        [DEFAULT_BRAINCTL_BIN, "stop", "-n", eff_ns, f"process/{tname}"],
                        capture_output=True,
                        text=True,
                        env=_cluster_env(),
                        timeout=30,
                        check=False,
                    )
                    if proc.returncode != 0:
                        detail = "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p and p.strip())
                        raise RuntimeError(detail or f"brainctl stop exited with code {proc.returncode}")
                    DEFAULT_WATCHER.unwatch("rlaunch", tname)
                    entry["status"] = "stopped"
            except Exception as exc:  # noqa: BLE001
                entry["status"] = "failed"
                entry["error"] = str(exc)[:300]
            results.append(entry)

    stopped_count = sum(1 for r in results if r["status"] in ("stopped", "stop_requested", "already_stopped"))
    failed_count = sum(1 for r in results if r["status"] == "failed")
    return {
        "ok": failed_count == 0,
        "namespace": eff_ns,
        "quota_group": norm_qg,
        "operator": caller_info["username"],
        "dry_run": False,
        "state_filter": norm_state,
        "username_filter": user_filter or "all",
        "matched_count": len(targets),
        "stopped_count": stopped_count,
        "failed_count": failed_count,
        "total_gpus": sum(int(t["gpus"]) for t in targets),
        "results": results,
    }


def pin_gpu_tasks(
    *,
    username: str = "",
    task_names: list[str] | tuple[str, ...] | str | None = None,
    all_matching: bool = False,
    quota_group: str = "llmagent_gpu",
    dry_run: bool = False,
    max_targets: int = MAX_GPU_TASK_ACTION_TARGETS,
    client: Any = None,
) -> dict[str, Any]:
    """Pin (置顶) one or more queued GPU `rjob` tasks via `volcano.brainpp.cn/top-status: set`.

    Supported patterns:
    - Specific queued GPU rjob(s): ``task_names=["..."]`` (optional ``username`` guard)
    - All queued GPU rjob(s) of a user: ``username="alice", all_matching=True``
    """
    eff_ns, norm_qg = _parse_gpu_namespace_and_quota_group(quota_group)
    parsed_names = _parse_task_name_list(task_names)
    raw_user = (username or "").strip()
    is_all_users = not raw_user or raw_user.lower() in ("all", "*")

    if not parsed_names and not all_matching:
        raise ValueError("请提供要置顶的排队 rjob 名称 `task_names`，或设置 `all_matching=True` 置顶该用户的全部排队任务。")
    if all_matching and not parsed_names and is_all_users:
        raise ValueError("批量置顶全部排队任务必须指定具体用户名 `username`（不支持无差别置顶所有人的任务）。")

    if client is None and not _has_brainpp_sdk():
        qg_arg = f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg
        cmd = [
            "pin-gpu-tasks",
            "--quota-group",
            qg_arg,
            "--max-targets",
            str(max_targets),
        ]
        if raw_user:
            cmd.extend(["--username", raw_user])
        if parsed_names:
            cmd.extend(["--task-names", ",".join(parsed_names)])
        if all_matching:
            cmd.append("--all-matching")
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd, timeout=120)

    rjob_client = client or _build_rjob_client(eff_ns)
    api_client = rjob_client.api.api_client

    user_filter, ambiguous = _resolve_gpu_task_username_filter(
        api_client,
        raw_user,
        strict_for_write=True,
    )
    if raw_user and not is_all_users and user_filter is None:
        return {
            "ok": False,
            "requires_username_confirmation": bool(ambiguous),
            "query": raw_user,
            "error": (
                f"`{raw_user}` 不是精确的集群英文用户名，请确认具体英文 `username` 后再置顶。"
                if ambiguous
                else f"在 `{DEFAULT_TENANT}` 租户中未找到用户 `{raw_user}`。"
            ),
            "candidates": ambiguous,
        }

    caller_info = _verify_caller_can_manage_operators(
        api_client,
        need_project_level=False,
        target_quota_groups=[norm_qg],
        namespace=eff_ns,
    )

    queued_all = _collect_gpu_tasks(
        rjob_client,
        quota_group=norm_qg,
        namespace=eff_ns,
        task_type="all",
        state="queued",
        user_filter=user_filter,
    )
    queued_rjobs = [t for t in queued_all if t["source"] == "rjob"]
    queued_rlaunch = [t for t in queued_all if t["source"] == "rlaunch"]

    targets = _select_gpu_targets(queued_rjobs, task_names=parsed_names, all_matching=bool(all_matching))
    if len(targets) > max_targets:
        raise ValueError(
            f"命中排队任务数（{len(targets)}）超过单次安全上限（{max_targets}），请分批置顶。"
        )

    skipped_non_rjob = [
        {"name": t["name"], "username": t["username"], "gpus": t["gpus"], "reason": "rlaunch 不支持置顶"}
        for t in queued_rlaunch
    ]

    if not targets:
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": norm_qg,
            "operator": caller_info["username"],
            "dry_run": bool(dry_run),
            "username_filter": user_filter or "all",
            "matched_count": 0,
            "total_gpus": 0,
            "results": [],
            "skipped_non_rjob": skipped_non_rjob,
            "message": "当前没有匹配的排队 GPU rjob 任务。",
        }

    if dry_run:
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": norm_qg,
            "operator": caller_info["username"],
            "dry_run": True,
            "username_filter": user_filter or "all",
            "matched_count": len(targets),
            "total_gpus": sum(int(t["gpus"]) for t in targets),
            "results": [
                {
                    "name": t["name"],
                    "display_name": t["display_name"],
                    "username": t["username"],
                    "phase": t["phase"],
                    "gpus": t["gpus"],
                    "status": "already_pinned" if t["is_pinned"] else "would_pin",
                }
                for t in targets
            ],
            "skipped_non_rjob": skipped_non_rjob,
        }

    results: list[dict[str, Any]] = []
    with _GPU_TASK_MUTATION_LOCK:
        for t in targets:
            tname = t["name"]
            entry: dict[str, Any] = {
                "name": tname,
                "display_name": t["display_name"],
                "username": t["username"],
                "phase": t["phase"],
                "gpus": t["gpus"],
                "status": "unknown",
            }
            try:
                raw = rjob_client.api.get_namespaced_custom_object(
                    group="rjob.brainpp.cn",
                    version="v1alpha1",
                    namespace=eff_ns,
                    plural="rjobs",
                    name=tname,
                    _request_timeout=15,
                )
                meta = raw.get("metadata") or {}
                labels = meta.get("labels") or {}
                annotations = meta.get("annotations") or {}
                fresh_phase = str((raw.get("status") or {}).get("phase") or "").casefold()
                if str(meta.get("uid") or "") != t["uid"]:
                    raise RuntimeError(f"rjob `{tname}` UID 已变化，已跳过置顶。")
                if str(labels.get("quotagroup.brainpp.cn/quotagroup") or "") != norm_qg:
                    raise RuntimeError(f"rjob `{tname}` 配额组已变化，已跳过置顶。")
                if fresh_phase in GPU_RUNNING_PHASES:
                    entry["status"] = "already_running_skipped"
                    results.append(entry)
                    continue
                if fresh_phase not in GPU_QUEUED_PHASES:
                    entry["status"] = f"not_queued_skipped({fresh_phase or 'unknown'})"
                    results.append(entry)
                    continue
                if (
                    str(annotations.get("volcano.brainpp.cn/top-status") or "").strip().lower() == "set"
                    and str(labels.get("volcano.brainpp.cn/top-status") or "").strip().lower() == "set"
                ):
                    entry["status"] = "already_pinned"
                    results.append(entry)
                    continue

                now_iso = datetime.now().astimezone().isoformat()
                rjob_client.patch(
                    rjob_name=tname,
                    body={
                        "metadata": {
                            "uid": str(meta.get("uid") or ""),
                            "resourceVersion": str(meta.get("resourceVersion") or ""),
                            "annotations": {
                                "volcano.brainpp.cn/top-status": "set",
                                "volcano.brainpp.cn/top-time": now_iso,
                            },
                            "labels": {"volcano.brainpp.cn/top-status": "set"},
                        }
                    },
                )
                verify = rjob_client.api.get_namespaced_custom_object(
                    group="rjob.brainpp.cn",
                    version="v1alpha1",
                    namespace=eff_ns,
                    plural="rjobs",
                    name=tname,
                    _request_timeout=15,
                )
                v_meta = verify.get("metadata") or {}
                v_ann = v_meta.get("annotations") or {}
                if str(v_meta.get("uid") or "") != t["uid"] or v_ann.get("volcano.brainpp.cn/top-status") != "set":
                    raise RuntimeError(f"rjob `{tname}` 置顶回读校验未生效。")
                entry["status"] = "pinned"
            except Exception as exc:  # noqa: BLE001
                entry["status"] = "failed"
                entry["error"] = str(exc)[:300]
            results.append(entry)

    pinned_count = sum(1 for r in results if r["status"] in ("pinned", "already_pinned"))
    failed_count = sum(1 for r in results if r["status"] == "failed")
    return {
        "ok": failed_count == 0,
        "namespace": eff_ns,
        "quota_group": norm_qg,
        "operator": caller_info["username"],
        "dry_run": False,
        "username_filter": user_filter or "all",
        "matched_count": len(targets),
        "pinned_count": pinned_count,
        "failed_count": failed_count,
        "total_gpus": sum(int(t["gpus"]) for t in targets),
        "results": results,
        "skipped_non_rjob": skipped_non_rjob,
    }


def verify_cluster_user_can_approve(
    approver_identifier: str,
    kind: str,
    *,
    quota_groups: list[str] | None = None,
    storage_query: str = "",
    quota_group: str = "llmagent_gpu",
    client: Any = None,
) -> dict[str, Any]:
    """Verify whether *approver_identifier* (enterprise email or exact cluster username)
    holds real H-cluster manager/ADMIN permission over the requested target resource.

    Fail-closed: returns ``{"allowed": False, "reason": "..."}`` unless verified.
    """
    ident = (approver_identifier or "").strip()
    norm_kind = (kind or "").strip().lower()
    if not ident:
        return {"allowed": False, "reason": "无法识别审批人的企业邮箱或集群账号，已拒绝审批。"}
    if norm_kind not in ("operator", "storage", "pin", "kill"):
        return {"allowed": False, "reason": f"不支持的审批类型 `{norm_kind}`。"}

    if client is None and not _has_brainpp_sdk():
        cmd = [
            "verify-approver",
            "--approver",
            ident,
            "--kind",
            norm_kind,
            "--quota-group",
            quota_group or "llmagent_gpu",
        ]
        if quota_groups:
            cmd.extend(["--quota-groups", ",".join(quota_groups)])
        if storage_query:
            cmd.extend(["--storage", storage_query])
        return _delegate_to_system_python(cmd, timeout=45)

    rjob_client = client or _build_rjob_client(DEFAULT_NAMESPACE)
    api_client = rjob_client.api.api_client

    # 1. Resolve approver's exact H-cluster account
    tenant_users = _fetch_tenant_users(api_client)
    approver_user: dict[str, str] | None = None
    ident_low = ident.casefold()
    for u in tenant_users:
        if (
            str(u.get("email") or "").strip().casefold() == ident_low
            or str(u.get("name") or "").strip().casefold() == ident_low
        ):
            approver_user = u
            break
    if approver_user is None:
        return {
            "allowed": False,
            "reason": f"未在 H 集群租户 `{DEFAULT_TENANT}` 中找到审批人 `{ident}` 对应的集群账号，无权审批。",
        }
    approver_name = str(approver_user["name"])
    approver_uid = str(approver_user.get("id") or "")

    # 2. Storage approval -> must be owner or ADMIN of target GPFS bucket (personal storage still forbidden)
    if norm_kind == "storage":
        sq_lower = (storage_query or "").strip().lower()
        for protected in _EXTRA_PROTECTED_STORAGES:
            if protected and protected in sq_lower:
                return {"allowed": False, "reason": f"`{protected}` 为管理员受保护存储，禁止审批开放。"}
        caller_info = _fetch_caller_userinfo(api_client)
        caller = str(caller_info.get("name") or current_brain_username() or "").strip()
        buckets = _fetch_all_fs_buckets(api_client, caller)
        match = _resolve_storage_bucket(storage_query, buckets, caller)
        if match["status"] != "matched":
            return {
                "allowed": False,
                "approver_username": approver_name,
                "reason": f"未能唯一匹配到目标存储 `{storage_query}`（状态：{match['status']}），无法校验存储管理员权限。",
            }
        st_info = match["storage"]
        if _is_personal_protected_storage(st_info["bucket"], caller):
            return {"allowed": False, "reason": f"存储 `{st_info['bucket']}` 受个人保护，禁止审批开放。"}
        detail = _fetch_fs_bucket_detail(
            api_client,
            bucket=st_info["bucket"],
            fs=st_info["fs"],
            fs_cluster=st_info["fs_cluster"],
            caller_username=caller,
        )
        br = detail.get("bucket_response") or {}
        if _is_caller_storage_admin(br, approver_name):
            return {
                "allowed": True,
                "approver_username": approver_name,
                "role_matched": f"存储 `{st_info['bucket']}` 管理员",
                "bucket": st_info["bucket"],
            }
        return {
            "allowed": False,
            "approver_username": approver_name,
            "reason": f"权限不足：你的集群账号 `{approver_name}` 不是存储 `{st_info['bucket']}` 的管理员（owner/ADMIN），无权审批。",
        }

    # 3. Project / Quota-group manager check (for operator, pin, kill)
    # 3a. Check project-level manager first
    try:
        proj_mgr_bindings = _kb_call_api(
            api_client,
            "/kapi/auth/groupbindings",
            "GET",
            scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
            query_params=[("group_id", PROJECT_MANAGER_GROUP_ID)],
        )
        mgr_rows = proj_mgr_bindings.get("result") or [] if isinstance(proj_mgr_bindings, dict) else []
        for row in mgr_rows:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("subject_id") or row.get("user_id") or "").strip()
            if approver_uid and sid == approver_uid:
                return {
                    "allowed": True,
                    "approver_username": approver_name,
                    "role_matched": f"项目 `{DEFAULT_NAMESPACE}` 管理员",
                }
    except Exception:  # noqa: BLE001
        pass

    # 3b. Check quota-group manager for every target quota group
    if norm_kind == "operator":
        raw_qgs = quota_groups or ["default"]
        if any(str(q).strip().lower() == "default" for q in raw_qgs):
            target_qgs = list(DEFAULT_OPERATOR_QUOTA_GROUPS)
        elif any(str(q).strip().lower() == "none" for q in raw_qgs):
            return {
                "allowed": False,
                "approver_username": approver_name,
                "reason": f"权限不足：仅项目 `{DEFAULT_NAMESPACE}` 管理员可审批项目级操作员权限（`{approver_name}` 非项目管理员）。",
            }
        else:
            target_qgs = [str(q).strip() for q in raw_qgs if str(q).strip()]
    else:
        _, norm_qg = _parse_gpu_namespace_and_quota_group(quota_group or "llmagent_gpu")
        target_qgs = [norm_qg]

    missing_mgr_qgs: list[str] = []
    for qg in target_qgs:
        try:
            qg_detail = _kb_call_api(
                api_client,
                f"/kapis/quota.brainpp.cn/v1alpha1/tenants/{DEFAULT_TENANT}/projects/{DEFAULT_NAMESPACE}/quotagroups/{DEFAULT_TENANT}:{DEFAULT_NAMESPACE}:{qg}",
                "GET",
                scope=f"/{DEFAULT_TENANT}/{DEFAULT_NAMESPACE}",
            )
            data_obj = qg_detail.get("data") if isinstance(qg_detail, dict) else {}
            subjects = (data_obj.get("subjects") or []) if isinstance(data_obj, dict) else []
            is_qg_mgr = any(
                isinstance(s, dict)
                and str(s.get("role") or "").strip().lower() == "manager"
                and (
                    str(s.get("subjectName") or "").strip().casefold() == approver_name.casefold()
                    or (approver_uid and str(s.get("subjectID") or "").strip() == approver_uid)
                )
                for s in subjects
            )
            if not is_qg_mgr:
                missing_mgr_qgs.append(qg)
        except Exception:  # noqa: BLE001
            missing_mgr_qgs.append(qg)

    if not missing_mgr_qgs:
        return {
            "allowed": True,
            "approver_username": approver_name,
            "role_matched": f"配额组 `{', '.join(target_qgs)}` 管理员",
        }
    return {
        "allowed": False,
        "approver_username": approver_name,
        "reason": f"权限不足：你的集群账号 `{approver_name}` 不是配额组 `{', '.join(missing_mgr_qgs)}` 的管理员，无权审批该申请。",
    }


def list_tenant_users(*, client: Any = None) -> list[dict[str, str]]:
    """Return tenant users list, auto-delegating to system Python when brainpp SDK is absent."""
    if client is None and not _has_brainpp_sdk():
        data = _delegate_to_system_python(["tenant-users"])
        users = data.get("users")
        return list(users) if isinstance(users, list) else []
    rjob_client = client if client is not None else _build_rjob_client(DEFAULT_NAMESPACE)
    return _fetch_tenant_users(rjob_client.api.api_client)


SERVICE_ACCOUNT_NOTIFY_ALIASES: dict[str, str] = {}


def notify_cluster_users(
    recipients: list[str] | tuple[str, ...] | str,
    title: str,
    content: str,
    *,
    template: str = "blue",
    dry_run: bool = False,
    client: Any = None,
    send_user_card_callback: Callable[[str, str, str, str], str] | None = None,
    lookup_open_ids_fn: Callable[[list[str]], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Send a Feishu Card 2.0 direct message to one or more cluster users.

    Each recipient may be a cluster English username (e.g. ``alice``),
    an enterprise email, a uniquely matching Chinese display name, or a Feishu
    ``open_id`` (``ou_...``). Ambiguous matches are never sent blindly and are
    returned under ``ambiguous`` with ``needs_confirmation=True``.
    """
    from tools import feishu_api

    raw_tokens = _parse_user_tokens(recipients)
    if not raw_tokens:
        raise ValueError("请提供至少一个通知收件人（集群英文用户名、邮箱、姓名或 open_id）。")

    clean_title = (title or "").strip() or "WorkBuddy · 集群操作通知"
    clean_content = (content or "").strip()
    if not clean_content:
        raise ValueError("通知正文 content 不能为空。")

    allowed_templates = {"blue", "green", "orange", "red", "purple", "indigo", "turquoise", "grey"}
    clean_template = (template or "blue").strip().lower()
    if clean_template not in allowed_templates:
        clean_template = "blue"

    needs_cluster_lookup = any(
        not tok.startswith("ou_") and "@" not in tok for tok in raw_tokens
    )
    tenant_users: list[dict[str, str]] = []
    if needs_cluster_lookup or client is not None:
        tenant_users = list_tenant_users(client=client)

    resolved_targets: list[dict[str, str]] = []
    ambiguous: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for orig_tok in raw_tokens:
        tok = SERVICE_ACCOUNT_NOTIFY_ALIASES.get(orig_tok.strip().lower(), orig_tok)
        if tok.startswith("ou_"):
            resolved_targets.append(
                {
                    "recipient": tok,
                    "username": "",
                    "display_name": "",
                    "email": "",
                    "open_id": tok,
                }
            )
            continue

        if "@" in tok:
            matched_u = next(
                (u for u in tenant_users if u.get("email", "").casefold() == tok.casefold()),
                None,
            )
            resolved_targets.append(
                {
                    "recipient": tok,
                    "username": matched_u["name"] if matched_u else "",
                    "display_name": matched_u["display_name"] if matched_u else "",
                    "email": tok,
                    "open_id": "",
                }
            )
            continue

        exact_user, candidates = _resolve_user_for_operator_query(tok, tenant_users)
        chosen: dict[str, str] | None = exact_user
        if chosen is None and len(candidates) == 1:
            cand = candidates[0]
            disp = (cand.get("display_name") or "").strip()
            cn_token = disp.split()[0].casefold() if disp else ""
            if disp and (disp.casefold() == tok.casefold() or cn_token == tok.casefold()):
                chosen = cand

        if chosen is not None:
            email = (chosen.get("email") or "").strip()
            if not email:
                failed.append(
                    {
                        "recipient": tok,
                        "username": chosen["name"],
                        "display_name": chosen["display_name"],
                        "email": "",
                        "reason": f"集群账号 `{chosen['name']}` 未配置企业邮箱，无法反查飞书账号。",
                    }
                )
            else:
                resolved_targets.append(
                    {
                        "recipient": tok,
                        "username": chosen["name"],
                        "display_name": chosen["display_name"],
                        "email": email,
                        "open_id": "",
                    }
                )
            continue

        if candidates:
            ambiguous.append(
                {
                    "recipient": tok,
                    "candidates": [
                        {
                            "username": c["name"],
                            "display_name": c["display_name"],
                            "email": c["email"],
                        }
                        for c in candidates[:10]
                    ],
                }
            )
        else:
            failed.append(
                {
                    "recipient": tok,
                    "username": "",
                    "display_name": "",
                    "email": "",
                    "reason": f"未在集群中找到用户 `{tok}`，请核对精确英文用户名或邮箱。",
                }
            )

    emails_to_lookup = [t["email"] for t in resolved_targets if not t["open_id"] and t["email"]]
    email_to_open_id: dict[str, str] = {}
    if emails_to_lookup:
        lookup_fn = lookup_open_ids_fn or feishu_api.lookup_open_ids_by_emails
        email_to_open_id = lookup_fn(emails_to_lookup)

    sender_fn = send_user_card_callback or feishu_api.send_open_id_card
    sent: list[dict[str, Any]] = []
    seen_open_ids: set[str] = set()

    for target in resolved_targets:
        open_id = target["open_id"] or email_to_open_id.get(target["email"].casefold(), "")
        if not open_id:
            failed.append(
                {
                    "recipient": target["recipient"],
                    "username": target["username"],
                    "display_name": target["display_name"],
                    "email": target["email"],
                    "reason": f"未在飞书通讯录找到邮箱 `{target['email']}` 对应的用户（或不在应用可见范围内）。",
                }
            )
            continue

        if open_id in seen_open_ids:
            continue
        seen_open_ids.add(open_id)

        if dry_run:
            sent.append(
                {
                    "recipient": target["recipient"],
                    "username": target["username"],
                    "display_name": target["display_name"],
                    "email": target["email"],
                    "open_id": open_id,
                    "message_id": "",
                    "status": "dry_run",
                }
            )
            continue

        try:
            msg_id = sender_fn(open_id, clean_title, clean_content, clean_template)
            sent.append(
                {
                    "recipient": target["recipient"],
                    "username": target["username"],
                    "display_name": target["display_name"],
                    "email": target["email"],
                    "open_id": open_id,
                    "message_id": str(msg_id or ""),
                    "status": "sent",
                }
            )
        except Exception as exc:  # noqa: BLE001
            failed.append(
                {
                    "recipient": target["recipient"],
                    "username": target["username"],
                    "display_name": target["display_name"],
                    "email": target["email"],
                    "open_id": open_id,
                    "reason": str(exc)[:300],
                }
            )

    return {
        "ok": len(sent) > 0 and not failed and not ambiguous,
        "dry_run": bool(dry_run),
        "title": clean_title,
        "template": clean_template,
        "sent_count": len(sent),
        "failed_count": len(failed),
        "ambiguous_count": len(ambiguous),
        "needs_confirmation": bool(ambiguous),
        "sent": sent,
        "failed": failed,
        "ambiguous": ambiguous,
    }


def _valid_notify_username(username: Any) -> str:
    u = str(username or "").strip()
    if not u or u.casefold() in ("all", "unknown", "none", "-", "mine"):
        return ""
    return u


def build_user_notify_payload(
    tool_name: str,
    tool_result: dict[str, Any],
) -> dict[str, Any] | None:
    """Build per-recipient Feishu notification payloads from a cluster write tool result.

    Covers all non-query cluster actions:
    - ``cluster_pin_gpu_tasks`` (real execution)
    - ``cluster_kill_gpu_tasks`` (both ``dry_run=True`` pre-kill warning & ``dry_run=False`` post-kill result)
    - ``cluster_grant_operator`` (real execution)
    - ``cluster_revoke_operator`` (real execution)
    - ``cluster_grant_storage_permission`` (real execution)

    Returns a dict ``{"type": "user_notify", "action_label": ..., "notifications": [...]}``
    where each notification is strictly scoped to a single recipient's own items,
    or ``None`` if no valid target users exist.
    """
    if not isinstance(tool_result, dict):
        return None
    if not tool_result.get("ok") and not tool_result.get("results"):
        return None

    is_dry_run = bool(tool_result.get("dry_run"))
    notifications: list[dict[str, str]] = []
    action_label = "通知用户"

    if tool_name == "cluster_pin_gpu_tasks":
        if is_dry_run:
            return None
        qg = str(tool_result.get("quota_group") or "llmagent_gpu")
        status_map = {
            "pinned": "已置顶",
            "already_pinned": "原本已置顶",
            "skipped_running": "已运行跳过",
            "failed": "置顶失败",
        }
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in tool_result.get("results") or []:
            if not isinstance(item, dict):
                continue
            uname = _valid_notify_username(item.get("username"))
            if not uname:
                continue
            grouped.setdefault(uname, []).append(item)
        for uname, items in grouped.items():
            lines = [
                f"管理员已为您处理排队 GPU 任务置顶（配额组 `{qg}`）：",
                "",
                "| 任务名 | 卡数 | 结果 |",
                "| --- | --- | --- |",
            ]
            for it in items:
                st = str(it.get("status") or "")
                st_txt = status_map.get(st, st)
                if st == "failed" and it.get("error"):
                    st_txt = f"失败: {str(it['error'])[:80]}"
                lines.append(f"| {it.get('name') or '-'} | {it.get('gpus', 0)} | {st_txt} |")
            notifications.append(
                {
                    "username": uname,
                    "title": "WorkBuddy · GPU 任务置顶通知",
                    "content": "\n".join(lines),
                    "template": "green",
                }
            )

    elif tool_name == "cluster_kill_gpu_tasks":
        qg = str(tool_result.get("quota_group") or "llmagent_gpu")
        raw_kill_items = [it for it in (tool_result.get("results") or []) if isinstance(it, dict)]
        has_gpu_items = any(int(it.get("gpus") or 0) > 0 for it in raw_kill_items)
        grouped_kill: dict[str, list[dict[str, Any]]] = {}
        for item in raw_kill_items:
            if is_dry_run and has_gpu_items and int(item.get("gpus") or 0) <= 0:
                continue
            uname = _valid_notify_username(item.get("username"))
            if not uname:
                continue
            grouped_kill.setdefault(uname, []).append(item)

        if is_dry_run:
            action_label = "提前通知用户"
            for uname, items in grouped_kill.items():
                total_gpus = sum(int(it.get("gpus") or 0) for it in items)
                alias_target = SERVICE_ACCOUNT_NOTIFY_ALIASES.get(uname.lower())
                acct_hint = f"（服务账号 `{uname}`）" if alias_target else ""
                lines = [
                    f"管理员计划停止您名下{acct_hint}的 **{len(items)}** 个任务（配额组 `{qg}`，共 **{total_gpus}** 卡），停止后不会自动备份或重建。如有紧急保留需求请尽快联系管理员：",
                    "",
                    "| 任务名 | 类型 | 状态 | 卡数 |",
                    "| --- | --- | --- | --- |",
                ]
                for it in items:
                    lines.append(
                        f"| {it.get('name') or '-'} | {it.get('type') or '-'} "
                        f"| {it.get('phase') or it.get('state') or '-'} | {it.get('gpus', 0)} |"
                    )
                notifications.append(
                    {
                        "username": uname,
                        "title": "WorkBuddy · GPU 任务即将停止提醒",
                        "content": "\n".join(lines),
                        "template": "orange",
                    }
                )
        else:
            status_map = {
                "stopped": "已停止",
                "stop_requested": "已提交停止",
                "already_stopped": "原本已停止",
                "failed": "停止失败",
            }
            for uname, items in grouped_kill.items():
                total_gpus = sum(int(it.get("gpus") or 0) for it in items)
                alias_target = SERVICE_ACCOUNT_NOTIFY_ALIASES.get(uname.lower())
                acct_hint = f"（服务账号 `{uname}`）" if alias_target else ""
                lines = [
                    f"管理员已停止您名下{acct_hint}的 GPU 任务（配额组 `{qg}`，共涉及 **{len(items)}** 个任务 / **{total_gpus}** 卡）：",
                    "",
                    "| 任务名 | 类型 | 卡数 | 状态 |",
                    "| --- | --- | --- | --- |",
                ]
                for it in items:
                    st = str(it.get("status") or "")
                    st_txt = status_map.get(st, st)
                    if st == "failed" and it.get("error"):
                        st_txt = f"失败: {str(it['error'])[:80]}"
                    lines.append(
                        f"| {it.get('name') or '-'} | {it.get('type') or '-'} "
                        f"| {it.get('gpus', 0)} | {st_txt} |"
                    )
                notifications.append(
                    {
                        "username": uname,
                        "title": "WorkBuddy · GPU 任务已停止通知",
                        "content": "\n".join(lines),
                        "template": "red",
                    }
                )

    elif tool_name == "cluster_grant_operator":
        if is_dry_run:
            return None
        op_status_map = {
            "granted": "新增开通",
            "already_granted": "原本已有",
            "already_project_manager": "已是项目管理员",
            "already_manager": "已是组管理员",
            "skipped": "未变更",
        }
        for item in tool_result.get("results") or []:
            if not isinstance(item, dict):
                continue
            uname = _valid_notify_username(item.get("username"))
            if not uname:
                continue
            proj_st = str(item.get("project_operator") or "skipped")
            lines = [
                f"管理员已为您的集群账号 **`{uname}`** 开通 `ailab-llmagent` 操作员权限：",
                "",
                "| 权限项 | 状态 |",
                "| --- | --- |",
                f"| 项目操作员 (`ailab-llmagent`) | {op_status_map.get(proj_st, proj_st)} |",
            ]
            for qg_row in item.get("quota_groups") or []:
                if not isinstance(qg_row, dict):
                    continue
                q_name = str(qg_row.get("quota_group") or "")
                q_st = str(qg_row.get("status") or "")
                lines.append(f"| 配额组 `{q_name}` | {op_status_map.get(q_st, q_st)} |")
            notifications.append(
                {
                    "username": uname,
                    "title": "WorkBuddy · 集群操作员权限已开通",
                    "content": "\n".join(lines),
                    "template": "green",
                }
            )

    elif tool_name == "cluster_revoke_operator":
        if is_dry_run:
            return None
        rev_status_map = {
            "revoked": "已移除",
            "not_member": "原本不在组内",
            "protected_manager": "管理员已保护",
            "skipped": "未变更",
        }
        for item in tool_result.get("results") or []:
            if not isinstance(item, dict):
                continue
            uname = _valid_notify_username(item.get("username"))
            if not uname:
                continue
            proj_st = str(item.get("project_operator") or "skipped")
            lines = [
                f"管理员已调整您的集群账号 **`{uname}`** 在 `ailab-llmagent` 的操作员权限：",
                "",
                "| 权限项 | 状态 |",
                "| --- | --- |",
            ]
            if proj_st != "skipped":
                lines.append(f"| 项目操作员 (`ailab-llmagent`) | {rev_status_map.get(proj_st, proj_st)} |")
            for qg_row in item.get("quota_groups") or []:
                if not isinstance(qg_row, dict):
                    continue
                q_name = str(qg_row.get("quota_group") or "")
                q_st = str(qg_row.get("status") or "")
                lines.append(f"| 配额组 `{q_name}` | {rev_status_map.get(q_st, q_st)} |")
            notifications.append(
                {
                    "username": uname,
                    "title": "WorkBuddy · 集群操作员权限变更通知",
                    "content": "\n".join(lines),
                    "template": "orange",
                }
            )

    elif tool_name == "cluster_grant_storage_permission":
        if is_dry_run:
            return None
        st = tool_result.get("storage") or {}
        bucket = str(st.get("bucket") or "")
        backend = str(st.get("backend") or "")
        st_status_map = {
            "granted": "新增开通",
            "updated": "权限变更",
            "already_granted": "原本已有",
            "already_admin_protected": "已是管理员（已保护）",
            "already_owner_protected": "已是所有者（已保护）",
        }
        for item in tool_result.get("results") or []:
            if not isinstance(item, dict):
                continue
            uname = _valid_notify_username(item.get("username"))
            if not uname:
                continue
            st_raw = str(item.get("status") or "")
            mode_label = str(item.get("mode_label") or item.get("mode") or tool_result.get("mode_label") or "")
            lines = [
                f"管理员已为您的集群账号 **`{uname}`** 配置 GPFS 存储权限：",
                "",
                "| 存储名称 | 后端 | 当前权限 | 状态 |",
                "| --- | --- | --- | --- |",
                f"| {bucket} | {backend or '-'} | {mode_label} | {st_status_map.get(st_raw, st_raw)} |",
            ]
            notifications.append(
                {
                    "username": uname,
                    "title": "WorkBuddy · GPFS 存储权限已开通",
                    "content": "\n".join(lines),
                    "template": "green",
                }
            )

    else:
        return None

    if not notifications:
        return None
    return {
        "type": "user_notify",
        "action_label": action_label,
        "notifications": notifications,
    }


# ---------------------------------------------------------------------------
# Weekly Kill-Protection Whitelist & Pinned-Task Acceleration Watcher
# ---------------------------------------------------------------------------

DEFAULT_WHITELIST_FILE = (
    Path(__file__).resolve().parent.parent / "data" / "cluster_kill_whitelist.json"
)
DEFAULT_PIN_PENDING_REMIND_SECONDS = int(
    os.environ.get("WORKBUDDY_PIN_REMIND_SECONDS", "600")
)
DEFAULT_PIN_CHECK_INTERVAL_SECONDS = int(
    os.environ.get("WORKBUDDY_PIN_CHECK_INTERVAL_SECONDS", "300")
)
_WHITELIST_LOCK = threading.Lock()


def _normalize_str_list(raw: list[str] | tuple[str, ...] | str | None) -> list[str]:
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = re.split(r"[,，、;\n\s]+", raw.strip())
    else:
        parts = []
        for item in raw:
            parts.extend(re.split(r"[,，、;\n\s]+", str(item or "").strip()))
    seen: set[str] = set()
    for p in parts:
        cleaned = p.strip().lstrip("@").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)
    return tokens


def _normalize_quota_groups(raw: Any) -> list[dict[str, Any]]:
    """Normalize quota-capped whitelist groups to ``[{"users": [...], "max_gpus": int}]``."""
    if not raw or not isinstance(raw, list):
        return []
    groups: list[dict[str, Any]] = []
    seen_keys: dict[tuple[str, ...], int] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        users = _normalize_str_list(item.get("users") or item.get("usernames"))
        if not users:
            continue
        try:
            max_gpus = int(item.get("max_gpus") if item.get("max_gpus") is not None else item.get("gpus"))
        except (TypeError, ValueError):
            continue
        if max_gpus < 0:
            continue
        key = tuple(sorted(u.casefold() for u in users))
        entry = {"users": users, "max_gpus": max_gpus}
        if key in seen_keys:
            groups[seen_keys[key]] = entry
        else:
            seen_keys[key] = len(groups)
            groups.append(entry)
    return groups


def parse_whitelist_text(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse pasted weekly whitelist lines into ``(quota_groups, unlimited_usernames)``.

    - Lines with a GPU count (e.g. ``32 alice,grace`` or ``frank 64卡``)
      become capped ``quota_groups``.
    - Lines with only usernames and no GPU count (e.g. ``alice, bob``) become
      unlimited ``usernames`` (no GPU cap).
    """
    if not text or not str(text).strip():
        return [], []
    parsed_groups: list[dict[str, Any]] = []
    unlimited_users: list[str] = []
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Pattern A: "<num>[卡|GPU] <users...>"
        m_num_first = re.match(r"^(\d+)\s*(?:卡|张|gpus?|GPU)?\s*[:：|\t ]+\s*(.+)$", line, re.IGNORECASE)
        if m_num_first:
            gpus = int(m_num_first.group(1))
            users = [
                u for u in _normalize_str_list(m_num_first.group(2))
                if not re.fullmatch(r"\d+(?:卡|张|gpus?)?", u, re.IGNORECASE)
            ]
            if users:
                parsed_groups.append({"users": users, "max_gpus": gpus})
            continue
        # Pattern B: "<users...> <num>[卡|GPU]"
        m_num_last = re.match(r"^(.+?)\s*[:：|\t ]+\s*(\d+)\s*(?:卡|张|gpus?|GPU)?$", line, re.IGNORECASE)
        if m_num_last:
            gpus = int(m_num_last.group(2))
            users = [
                u for u in _normalize_str_list(m_num_last.group(1))
                if not re.fullmatch(r"\d+(?:卡|张|gpus?)?", u, re.IGNORECASE)
            ]
            if users:
                parsed_groups.append({"users": users, "max_gpus": gpus})
            continue
        # Pattern C: No GPU count -> unlimited username(s)
        plain_users = [
            u for u in _normalize_str_list(line)
            if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9._-]{1,40}", u)
        ]
        unlimited_users.extend(plain_users)
    return _normalize_quota_groups(parsed_groups), _normalize_str_list(unlimited_users)


def parse_whitelist_quota_text(text: str) -> list[dict[str, Any]]:
    """Parse pasted weekly whitelist lines like ``32 alice,grace`` or ``frank 64卡``."""
    groups, _ = parse_whitelist_text(text)
    return groups


def load_kill_whitelist(whitelist_file: str | Path | None = None) -> dict[str, Any]:
    path = Path(whitelist_file) if whitelist_file else DEFAULT_WHITELIST_FILE
    with _WHITELIST_LOCK:
        if not path.exists():
            return {"usernames": [], "task_patterns": [], "quota_groups": [], "note": "", "updated_at": ""}
        try:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Failed to read/parse kill whitelist %s: %s", path, exc)
            raise RuntimeError(
                f"白名单文件读取或解析失败（{path.name}），为防止误杀白名单任务已拒绝降级为空白名单：{exc}"
            ) from exc
        if not isinstance(data, dict):
            logger.error("Kill whitelist %s is not a JSON object (type=%s)", path, type(data).__name__)
            raise RuntimeError(
                f"白名单文件格式异常（{path.name} 顶层不是 JSON 对象），已拒绝降级为空白名单。"
            )
        return {
            "usernames": _normalize_str_list(data.get("usernames")),
            "task_patterns": _normalize_str_list(data.get("task_patterns")),
            "quota_groups": _normalize_quota_groups(data.get("quota_groups")),
            "note": str(data.get("note") or "").strip(),
            "updated_at": str(data.get("updated_at") or "").strip(),
        }


def _save_kill_whitelist(data: dict[str, Any], whitelist_file: str | Path | None = None) -> Path:
    path = Path(whitelist_file) if whitelist_file else DEFAULT_WHITELIST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "usernames": _normalize_str_list(data.get("usernames")),
        "task_patterns": _normalize_str_list(data.get("task_patterns")),
        "quota_groups": _normalize_quota_groups(data.get("quota_groups")),
        "note": str(data.get("note") or "").strip(),
        "updated_at": str(data.get("updated_at") or ""),
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with _WHITELIST_LOCK:
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return path


def _safe_nonneg_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _allocate_quota_group_usage(
    qgroups: list[dict[str, Any]] | None,
    user_gpus: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Allocate each user's running GPUs across whitelist quota groups without double-counting.

    Rules:
    1. Inputs are normalized up front (case-insensitive & stripped usernames, per-group dedup,
       non-negative integers, resilient to ``None``/malformed fields).
    2. Non-overlapping users (belonging to 1 group) are assigned directly to that group.
    3. Overlapping users first fill their solo groups (size 1), then any remaining GPUs are
       assigned across their shared groups via Edmonds-Karp max-flow so greedy ordering never
       causes false over-quota when a 0-overflow assignment exists.
    4. Any remaining unavoidable overflow is placed on the user's last group so
       ``sum(used_gpus)`` always equals unique whitelisted user GPUs.
    """
    from collections import deque

    # 0. Normalize user_gpus (case-insensitive, stripped, non-negative)
    norm_user_gpus: dict[str, int] = {}
    if isinstance(user_gpus, dict):
        for raw_k, raw_v in user_gpus.items():
            u_low = str(raw_k or "").strip().casefold()
            if u_low:
                norm_user_gpus[u_low] = norm_user_gpus.get(u_low, 0) + _safe_nonneg_int(raw_v)

    # 1. Normalize qgroups (dedup users within each group, strip whitespace, safe limits)
    norm_groups: list[dict[str, Any]] = []
    user_to_groups: dict[str, list[int]] = {}
    for raw_g in qgroups or []:
        if not isinstance(raw_g, dict):
            continue
        raw_users = raw_g.get("users")
        if not isinstance(raw_users, (list, tuple, set)):
            raw_users = []
        clean_users: list[str] = []
        seen_in_group: set[str] = set()
        for raw_u in raw_users:
            if raw_u is None:
                continue
            u_clean = str(raw_u).strip()
            u_low = u_clean.casefold()
            if u_low and u_low not in seen_in_group:
                seen_in_group.add(u_low)
                clean_users.append(u_clean)
        idx = len(norm_groups)
        norm_groups.append(
            {
                "users": clean_users,
                "max_gpus": _safe_nonneg_int(raw_g.get("max_gpus")),
                "canon_by_low": {u.casefold(): u for u in clean_users},
            }
        )
        for u_low in seen_in_group:
            user_to_groups.setdefault(u_low, []).append(idx)

    n_groups = len(norm_groups)
    alloc_by_group: list[dict[str, int]] = [
        {u: 0 for u in g["users"]} for g in norm_groups
    ]
    used_by_group: list[int] = [0] * n_groups
    limits: list[int] = [int(g["max_gpus"]) for g in norm_groups]

    # Step 1: non-overlapping users first (fixed single group)
    for idx, g in enumerate(norm_groups):
        for u in g["users"]:
            u_low = u.casefold()
            if len(user_to_groups.get(u_low) or []) == 1:
                g_used = norm_user_gpus.get(u_low, 0)
                alloc_by_group[idx][u] = g_used
                used_by_group[idx] += g_used

    # Step 2a: overlapping users fill solo groups (len == 1) first
    overlapping_users = sorted(
        u_low for u_low, g_idxs in user_to_groups.items() if len(g_idxs) > 1
    )
    overlapping_set = set(overlapping_users)
    rem_by_user: dict[str, int] = {
        u_low: norm_user_gpus.get(u_low, 0) for u_low in overlapping_users
    }
    for u_low in overlapping_users:
        if rem_by_user[u_low] <= 0:
            continue
        solo_g_idxs = [i for i in user_to_groups[u_low] if len(norm_groups[i]["users"]) == 1]
        for g_idx in solo_g_idxs:
            if rem_by_user[u_low] <= 0:
                break
            cap_left = max(0, limits[g_idx] - used_by_group[g_idx])
            take = min(rem_by_user[u_low], cap_left)
            if take > 0:
                canon_u = norm_groups[g_idx]["canon_by_low"].get(u_low, u_low)
                alloc_by_group[g_idx][canon_u] = alloc_by_group[g_idx].get(canon_u, 0) + take
                used_by_group[g_idx] += take
                rem_by_user[u_low] -= take

    # Step 2b: Edmonds-Karp max-flow across remaining groups for all overlapping users with remaining GPUs
    active_users = [u_low for u_low in overlapping_users if rem_by_user[u_low] > 0]
    if active_users:
        src = 0
        u_offset = 1
        g_offset = u_offset + len(active_users)
        sink = g_offset + n_groups
        num_nodes = sink + 1
        cap: list[dict[int, int]] = [{} for _ in range(num_nodes)]

        def _add_edge(a: int, b: int, c: int) -> None:
            if c <= 0:
                return
            cap[a][b] = cap[a].get(b, 0) + c
            cap[b].setdefault(a, 0)

        user_group_edges: list[tuple[int, int, str, int]] = []
        for ui, u_low in enumerate(active_users):
            u_node = u_offset + ui
            rem_u = rem_by_user[u_low]
            _add_edge(src, u_node, rem_u)
            for g_idx in sorted(
                user_to_groups[u_low],
                key=lambda i: (len(norm_groups[i]["users"]), i),
            ):
                g_node = g_offset + g_idx
                _add_edge(u_node, g_node, rem_u)
                user_group_edges.append((u_node, g_node, u_low, g_idx))

        for g_idx in range(n_groups):
            cap_left = max(0, limits[g_idx] - used_by_group[g_idx])
            if cap_left > 0:
                _add_edge(g_offset + g_idx, sink, cap_left)

        # Edmonds-Karp BFS augmenting paths
        while True:
            parent: dict[int, int] = {src: -1}
            q: deque[int] = deque([src])
            while q and sink not in parent:
                cur = q.popleft()
                for nxt, avail in cap[cur].items():
                    if avail > 0 and nxt not in parent:
                        parent[nxt] = cur
                        q.append(nxt)
            if sink not in parent:
                break
            pushed = 10**18
            node = sink
            while node != src:
                prev = parent[node]
                pushed = min(pushed, cap[prev][node])
                node = prev
            node = sink
            while node != src:
                prev = parent[node]
                cap[prev][node] -= pushed
                cap[node][prev] = cap[node].get(prev, 0) + pushed
                node = prev

        # Apply max-flow assignments
        for u_node, g_node, u_low, g_idx in user_group_edges:
            assigned = cap[g_node].get(u_node, 0)
            if assigned > 0:
                canon_u = norm_groups[g_idx]["canon_by_low"].get(u_low, u_low)
                alloc_by_group[g_idx][canon_u] = alloc_by_group[g_idx].get(canon_u, 0) + assigned
                used_by_group[g_idx] += assigned
                rem_by_user[u_low] -= assigned

    # Step 2c: Place any genuine unavoidable overflow onto the user's last (most-shared) group
    for u_low in overlapping_users:
        overflow = rem_by_user[u_low]
        if overflow > 0:
            sorted_g_idxs = sorted(
                user_to_groups[u_low],
                key=lambda i: (len(norm_groups[i]["users"]), i),
            )
            last_idx = sorted_g_idxs[-1]
            canon_u = norm_groups[last_idx]["canon_by_low"].get(u_low, u_low)
            alloc_by_group[last_idx][canon_u] = alloc_by_group[last_idx].get(canon_u, 0) + overflow
            used_by_group[last_idx] += overflow

    quota_status: list[dict[str, Any]] = []
    for idx, g in enumerate(norm_groups):
        per_user = alloc_by_group[idx]
        used = used_by_group[idx]
        limit_g = limits[idx]
        over = max(0, used - limit_g)
        shared_in_group = [u for u in g["users"] if u.casefold() in overlapping_set]
        entry: dict[str, Any] = {
            "users": g["users"],
            "max_gpus": limit_g,
            "used_gpus": used,
            "remaining_gpus": max(0, limit_g - used),
            "over_gpus": over,
            "is_over_quota": over > 0,
            "per_user_gpus": per_user,
        }
        if shared_in_group:
            entry["shared_users"] = shared_in_group
            entry["dedup_note"] = (
                f"{','.join(shared_in_group)} 跨组优先抵扣独享组额度，超出部分再计入共享组，不重复计卡"
            )
        quota_status.append(entry)

    return quota_status, set(user_to_groups.keys())


def _summarize_whitelist_totals(wl: dict[str, Any]) -> dict[str, Any]:
    qgroups = _normalize_quota_groups(wl.get("quota_groups"))
    all_users: list[str] = list(wl.get("usernames") or [])
    for g in qgroups:
        all_users.extend(g["users"])
    return {
        "total_quota_gpus": sum(int(g["max_gpus"]) for g in qgroups),
        "all_whitelisted_users": _normalize_str_list(all_users),
    }


def manage_kill_whitelist(
    action: str = "get",
    *,
    usernames: list[str] | str | None = None,
    task_patterns: list[str] | str | None = None,
    quota_entries: list[dict[str, Any]] | None = None,
    quota_text: str = "",
    note: str = "",
    quota_group: str = "llmagent_gpu",
    whitelist_file: str | Path | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Manage weekly kill-protection whitelist (users, task patterns, and per-group GPU quotas)."""
    act = (action or "get").strip().lower()
    if act not in ("get", "set", "add", "remove", "clear", "check"):
        raise ValueError(f"不支持的白名单操作 `{action}`（可选：get / set / add / remove / clear / check）。")

    current = load_kill_whitelist(whitelist_file=whitelist_file)
    if act == "get":
        return {"ok": True, "action": "get", **current, **_summarize_whitelist_totals(current)}

    if act == "check":
        live = list_gpu_tasks(
            username="all",
            state="running",
            quota_group=quota_group,
            task_type="all",
            include_nodes=True,
            limit=0,
            client=client,
        )
        if not live.get("ok"):
            return live
        user_gpus: dict[str, int] = {}
        user_tasks: dict[str, int] = {}
        running_only_user_gpus: dict[str, int] = {}
        starting_user_gpus: dict[str, int] = {}
        starting_user_tasks: dict[str, int] = {}
        scheduled_starting_tasks: list[dict[str, Any]] = []
        unscheduled_starting_tasks: list[dict[str, Any]] = []
        # Count tasks that actually occupy GPU quota:
        # 1) phase == "running"
        # 2) phase == "starting"/"creating" AND scheduled onto a node (node_name non-empty)
        # Unscheduled phantom Starting tasks (no node_name) do NOT occupy GPU quota and are excluded.
        for t in live.get("tasks") or []:
            if not isinstance(t, dict):
                continue
            phase_low = str(t.get("phase") or "").strip().casefold()
            uname = str(t.get("username") or "").strip()
            g_cnt = int(t.get("gpus") or 0)
            if not uname or g_cnt <= 0:
                continue
            u_key = uname.casefold()
            node = str(t.get("node_name") or "").strip()
            if phase_low != "running":
                item_info = {
                    "name": str(t.get("name") or ""),
                    "username": uname,
                    "phase": str(t.get("phase") or ""),
                    "gpus": g_cnt,
                    "node_name": node,
                }
                if not node:
                    unscheduled_starting_tasks.append(item_info)
                    continue
                scheduled_starting_tasks.append(item_info)
                starting_user_gpus[u_key] = starting_user_gpus.get(u_key, 0) + g_cnt
                starting_user_tasks[u_key] = starting_user_tasks.get(u_key, 0) + 1
                user_gpus[u_key] = user_gpus.get(u_key, 0) + g_cnt
                user_tasks[u_key] = user_tasks.get(u_key, 0) + 1
                continue
            running_only_user_gpus[u_key] = running_only_user_gpus.get(u_key, 0) + g_cnt
            user_gpus[u_key] = user_gpus.get(u_key, 0) + g_cnt
            user_tasks[u_key] = user_tasks.get(u_key, 0) + 1
        # Fallback for unit-test mocks that only populate by_user without tasks
        if not user_gpus and not (live.get("tasks") or []):
            for row in live.get("by_user") or []:
                u = str(row.get("username") or "").strip().casefold()
                if u:
                    user_gpus[u] = int(row.get("running_gpus") or 0)
                    user_tasks[u] = int(row.get("running_tasks") or 0)

        qgroups = _normalize_quota_groups(current.get("quota_groups"))
        quota_status, covered_users = _allocate_quota_group_usage(qgroups, user_gpus)

        unlimited_usage: list[dict[str, Any]] = []
        for u in current.get("usernames") or []:
            u_low = u.casefold()
            covered_users.add(u_low)
            unlimited_usage.append(
                {"username": u, "used_gpus": user_gpus.get(u_low, 0), "running_tasks": user_tasks.get(u_low, 0)}
            )

        # Preserve canonical display casing for non-whitelisted users
        canon_names: dict[str, str] = {}
        for t in live.get("tasks") or []:
            if isinstance(t, dict) and t.get("username"):
                canon_names[str(t["username"]).strip().casefold()] = str(t["username"]).strip()
        for row in live.get("by_user") or []:
            if isinstance(row, dict) and row.get("username"):
                canon_names.setdefault(str(row["username"]).strip().casefold(), str(row["username"]).strip())

        non_whitelisted: list[dict[str, Any]] = []
        for u_key, g_total in user_gpus.items():
            if g_total <= 0 or u_key in covered_users:
                continue
            g_run_only = running_only_user_gpus.get(u_key, 0)
            g_start = starting_user_gpus.get(u_key, 0)
            if g_run_only > 0 and g_start > 0:
                st_label = "Running + Starting"
            elif g_start > 0:
                st_label = "Starting"
            else:
                st_label = "Running"
            non_whitelisted.append(
                {
                    "username": canon_names.get(u_key, u_key),
                    "running_gpus": g_total,
                    "running_tasks": user_tasks.get(u_key, 0),
                    "starting_gpus": g_start,
                    "starting_tasks": starting_user_tasks.get(u_key, 0),
                    "total_gpus": g_total,
                    "status": st_label,
                }
            )
        non_whitelisted.sort(key=lambda r: (-r["running_gpus"], r["username"]))

        whitelisted_used_gpus = sum(
            user_gpus.get(u_key, 0) for u_key in covered_users
        )
        whitelisted_running_tasks = sum(
            user_tasks.get(u_key, 0) for u_key in covered_users
        )
        idle_gpus = sum(r["running_gpus"] for r in non_whitelisted)
        idle_tasks = sum(r["running_tasks"] for r in non_whitelisted)
        idle_starting_gpus = sum(r["starting_gpus"] for r in non_whitelisted)
        actual_running_gpus = whitelisted_used_gpus + idle_gpus
        scheduled_starting_gpus = sum(s["gpus"] for s in scheduled_starting_tasks)
        unscheduled_starting_gpus = sum(s["gpus"] for s in unscheduled_starting_tasks)
        summary_line = (
            f"{live.get('quota_group') or quota_group} 实际占卡 **{actual_running_gpus} 卡**"
            f" = 白名单任务 **{whitelisted_used_gpus} 卡** + 闲时任务 **{idle_gpus} 卡**"
        )
        if scheduled_starting_gpus > 0:
            summary_line += f"（其中含 {len(scheduled_starting_tasks)} 个已落机 Starting / {scheduled_starting_gpus} 卡）"
        if unscheduled_starting_tasks:
            summary_line += f"；已剔除 {len(unscheduled_starting_tasks)} 个未落机不占卡的僵尸 Starting（{unscheduled_starting_gpus} 卡）"

        return {
            "ok": True,
            "action": "check",
            "quota_group": live.get("quota_group") or quota_group,
            **current,
            **_summarize_whitelist_totals(current),
            "summary_line": summary_line,
            "total_running_gpus": actual_running_gpus,
            "whitelisted_used_gpus": whitelisted_used_gpus,
            "whitelisted_running_tasks": whitelisted_running_tasks,
            "quota_status": quota_status,
            "unlimited_users_usage": unlimited_usage,
            "non_whitelisted_users": non_whitelisted,
            "non_whitelisted_gpus": idle_gpus,
            "idle_tasks_users": non_whitelisted,
            "idle_tasks_gpus": idle_gpus,
            "idle_starting_gpus": idle_starting_gpus,
            "idle_tasks_count": idle_tasks,
            "starting_tasks": scheduled_starting_tasks,
            "starting_gpus": scheduled_starting_gpus,
            "unscheduled_starting_tasks": unscheduled_starting_tasks,
            "unscheduled_starting_gpus": unscheduled_starting_gpus,
        }

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text_groups, text_unlimited = parse_whitelist_text(quota_text)
    in_users = _normalize_str_list(_normalize_str_list(usernames) + text_unlimited)
    in_patterns = _normalize_str_list(task_patterns)
    in_qgroups = _normalize_quota_groups(
        (list(quota_entries) if isinstance(quota_entries, list) else []) + text_groups
    )
    capped_user_keys = {u.casefold() for g in in_qgroups for u in g["users"]}

    if act == "clear":
        updated = {"usernames": [], "task_patterns": [], "quota_groups": [], "note": "", "updated_at": now_iso}
    elif act == "set":
        # Users inside quota_groups should be governed by their GPU cap, not duplicated in unlimited usernames.
        clean_uncapped = [u for u in in_users if u.casefold() not in capped_user_keys]
        updated = {
            "usernames": clean_uncapped,
            "task_patterns": in_patterns,
            "quota_groups": in_qgroups,
            "note": (note or "").strip(),
            "updated_at": now_iso,
        }
    elif act == "add":
        merged_qgroups = _normalize_quota_groups(list(current.get("quota_groups") or []) + in_qgroups)
        all_capped = {u.casefold() for g in merged_qgroups for u in g["users"]}
        merged_users = [
            u for u in _normalize_str_list(current["usernames"] + in_users)
            if u.casefold() not in all_capped
        ]
        updated = {
            "usernames": merged_users,
            "task_patterns": _normalize_str_list(current["task_patterns"] + in_patterns),
            "quota_groups": merged_qgroups,
            "note": (note or "").strip() or current["note"],
            "updated_at": now_iso,
        }
    else:  # remove
        rm_u = {u.casefold() for u in in_users}
        rm_p = {p.casefold() for p in in_patterns}
        new_qgroups: list[dict[str, Any]] = []
        for g in current.get("quota_groups") or []:
            remaining_users = [u for u in g["users"] if u.casefold() not in rm_u]
            if remaining_users:
                new_qgroups.append({"users": remaining_users, "max_gpus": g["max_gpus"]})
        updated = {
            "usernames": [u for u in current["usernames"] if u.casefold() not in rm_u],
            "task_patterns": [p for p in current["task_patterns"] if p.casefold() not in rm_p],
            "quota_groups": new_qgroups,
            "note": (note or "").strip() or current["note"],
            "updated_at": now_iso,
        }

    _save_kill_whitelist(updated, whitelist_file=whitelist_file)
    return {"ok": True, "action": act, **updated, **_summarize_whitelist_totals(updated)}


def _is_task_whitelisted(username: str, task_name: str, whitelist: dict[str, Any]) -> bool:
    import fnmatch

    u_low = (username or "").strip().casefold()
    t_low = (task_name or "").strip().casefold()
    for wu in whitelist.get("usernames") or []:
        if u_low and u_low == str(wu).strip().casefold():
            return True
    for pat in whitelist.get("task_patterns") or []:
        p_low = str(pat).strip().casefold()
        if not p_low or not t_low:
            continue
        if any(ch in p_low for ch in ("*", "?", "[")):
            if fnmatch.fnmatch(t_low, p_low):
                return True
        elif p_low in t_low:
            return True
    return False


def _prioritize_whole_node_candidates(
    candidates: list[dict[str, Any]],
    *,
    needed_gpus: int,
    target_per_node: int,
    node_used_gpus: dict[str, int],
    max_items: int,
) -> tuple[list[dict[str, Any]], int, bool, str]:
    """Select kill candidates prioritizing whole-node releases over scattered sub-node kills.

    Prevents the anti-pattern of killing e.g. 3 GPUs on node A + 5 GPUs on node B
    when an 8-GPU task needs a full contiguous 8-GPU node.

    Returns ``(recommended, freed_whole_nodes, whole_node_achievable, warning)``.
    """
    has_node_info = bool(node_used_gpus) or any(str(c.get("node_name") or "").strip() for c in candidates)
    if target_per_node < 2 or not has_node_info:
        # Fallback when target is 1-GPU or unit tests provide no node placement info:
        # still prefer whole-node tasks (>= target_per_node) within each tier.
        if target_per_node >= 2:
            tier1 = [c for c in candidates if c.get("category") != "over_quota"]
            tier2 = [c for c in candidates if c.get("category") == "over_quota"]
            tier1.sort(key=lambda x: (0 if int(x.get("gpus") or 0) >= target_per_node else 1, float(x.get("avg_gpu_util_pct") if x.get("avg_gpu_util_pct") is not None else 999.0), -int(x.get("gpus") or 0), x["name"]))
            tier2.sort(key=lambda x: (0 if int(x.get("gpus") or 0) >= target_per_node else 1, float(x.get("avg_gpu_util_pct") if x.get("avg_gpu_util_pct") is not None else 999.0), -int(x.get("gpus") or 0), x["name"]))
            ordered = tier1 + tier2
        else:
            ordered = candidates
        rec: list[dict[str, Any]] = []
        acc_gpus = 0
        for c in ordered:
            if len(rec) >= max_items:
                break
            if c.get("category") == "over_quota" and needed_gpus > 0 and acc_gpus >= needed_gpus:
                break
            rec.append(c)
            acc_gpus += int(c.get("gpus") or 0)
            if needed_gpus > 0 and acc_gpus >= needed_gpus and len(rec) >= 3:
                break
        freed_nodes = sum(int(c.get("gpus") or 0) // target_per_node for c in rec) if target_per_node >= 2 else 0
        return rec, freed_nodes, True, ""

    needed_nodes = max(1, (needed_gpus + target_per_node - 1) // target_per_node) if needed_gpus > 0 else 1

    def _build_units(tier_cands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        units: list[dict[str, Any]] = []
        by_single_node: dict[str, list[dict[str, Any]]] = {}
        leftover: list[dict[str, Any]] = []
        for c in tier_cands:
            g = int(c.get("gpus") or 0)
            raw_nodes = [n.strip() for n in str(c.get("node_name") or "").split(",") if n.strip()]
            if g >= target_per_node:
                freed_n = max(1, g // target_per_node)
                item_copy = dict(c)
                item_copy["release_mode"] = "whole_node_task"
                item_copy["over_quota_note"] = (
                    f"{item_copy.get('over_quota_note') or '闲时任务'}·整机释放({freed_n}台)"
                )
                util_v = float(c["avg_gpu_util_pct"]) if c.get("avg_gpu_util_pct") is not None else 999.0
                units.append(
                    {
                        "kind_rank": 0,  # whole-node task strictly first
                        "util": util_v,
                        "task_count": 1,
                        "freed_nodes": freed_n,
                        "tasks": [item_copy],
                    }
                )
            elif len(raw_nodes) == 1:
                by_single_node.setdefault(raw_nodes[0], []).append(c)
            else:
                leftover.append(c)

        for node, ncands in by_single_node.items():
            already_free = max(0, DEFAULT_GPU_NODE_CARDS - int(node_used_gpus[node])) if node in node_used_gpus else 0
            ncands_sorted = sorted(
                ncands,
                key=lambda x: (
                    float(x["avg_gpu_util_pct"]) if x.get("avg_gpu_util_pct") is not None else 999.0,
                    -int(x.get("gpus") or 0),
                    x["name"],
                ),
            )
            if already_free + sum(int(x.get("gpus") or 0) for x in ncands_sorted) >= target_per_node:
                picked: list[dict[str, Any]] = []
                acc = already_free
                for x in ncands_sorted:
                    xc = dict(x)
                    xc["release_mode"] = "clear_node"
                    short_node = node.split(".")[0]
                    xc["over_quota_note"] = (
                        f"{xc.get('over_quota_note') or '闲时任务'}·清整机({short_node})"
                    )
                    picked.append(xc)
                    acc += int(x.get("gpus") or 0)
                    if acc >= target_per_node:
                        break
                utils = [
                    float(x["avg_gpu_util_pct"]) if x.get("avg_gpu_util_pct") is not None else 999.0
                    for x in picked
                ]
                units.append(
                    {
                        "kind_rank": 1,  # clearing a single node to >= target_per_node free GPUs
                        "util": sum(utils) / max(1, len(utils)),
                        "task_count": len(picked),
                        "freed_nodes": 1,
                        "tasks": picked,
                    }
                )
            else:
                leftover.extend(ncands_sorted)

        units.sort(key=lambda u: (u["kind_rank"], u["util"], u["task_count"], -u["freed_nodes"]))
        return units, leftover

    tier1 = [c for c in candidates if c.get("category") != "over_quota"]
    tier2 = [c for c in candidates if c.get("category") == "over_quota"]
    t1_units, t1_left = _build_units(tier1)
    t2_units, t2_left = _build_units(tier2)

    recommended: list[dict[str, Any]] = []
    seen: set[str] = set()
    freed_whole_nodes = 0

    for u in t1_units:
        if freed_whole_nodes >= needed_nodes:
            break
        if len(recommended) + len(u["tasks"]) > max_items and recommended:
            continue
        for t in u["tasks"]:
            if t["name"] not in seen and len(recommended) < max_items:
                seen.add(t["name"])
                recommended.append(t)
        freed_whole_nodes += int(u["freed_nodes"])

    if freed_whole_nodes < needed_nodes:
        for u in t2_units:
            if freed_whole_nodes >= needed_nodes:
                break
            if len(recommended) + len(u["tasks"]) > max_items and recommended:
                continue
            for t in u["tasks"]:
                if t["name"] not in seen and len(recommended) < max_items:
                    seen.add(t["name"])
                    recommended.append(t)
            freed_whole_nodes += int(u["freed_nodes"])

    if freed_whole_nodes >= needed_nodes:
        return recommended, freed_whole_nodes, True, ""

    # No (or insufficient) whole-node release options found: do NOT silently pretend
    # scattered kills (e.g. 3 GPUs on A + 5 GPUs on B) will free an 8-GPU node.
    warning = (
        f"当前可释放候选中仅能腾出 {freed_whole_nodes}/{needed_nodes} 台整机（单机 {target_per_node} 卡）；"
        f"跨机器零散关闭碎卡任务（如 A 机 3 卡 + B 机 5 卡）无法凑出单机 {target_per_node} 卡，未自动拼凑推荐。"
    )
    return recommended, freed_whole_nodes, False, warning


def suggest_kill_candidates_for_pinned_tasks(
    pinned_tasks: list[dict[str, Any]],
    *,
    quota_group: str = "llmagent_gpu",
    hours: float = 3.0,
    util_threshold: float = 20.0,
    min_run_hours: float = 1.0,
    limit: int = 12,
    whitelist_file: str | Path | None = None,
    low_util_fn: Callable[..., dict[str, Any]] | None = None,
    running_tasks_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze running low-GPU-util tasks outside (or over-quota of) the weekly whitelist.

    When pinned tasks require multi-GPU / whole-node scheduling (e.g., 8 GPUs per replica),
    strictly prioritizes whole-node tasks or clearing a single node to a full 8-GPU slot
    rather than mixing scattered sub-node kills across different machines.
    """
    whitelist = load_kill_whitelist(whitelist_file=whitelist_file)
    pinned_names = {str(t.get("name") or "").strip() for t in pinned_tasks if t.get("name")}
    needed_gpus = sum(int(t.get("gpus") or 0) for t in pinned_tasks)
    target_per_node = 0
    for pt in pinned_tasks:
        g = int(pt.get("gpus") or 0)
        rep = max(1, int(pt.get("replicas") or 1))
        per_rep = g // rep if g >= rep else g
        target_per_node = max(target_per_node, min(per_rep, DEFAULT_GPU_NODE_CARDS))

    fetcher = low_util_fn or get_low_gpu_util_tasks
    low_report = fetcher(
        quota_group=quota_group,
        hours=hours,
        util_threshold=util_threshold,
        min_run_hours=min_run_hours,
        active_only=True,
        min_gpus=1,
        limit=100,
    )

    raw_tasks = [t for t in (low_report.get("tasks") or []) if isinstance(t, dict)]

    # Build total running GPUs per user (prefer full by_user from low_report; fallback to raw_tasks sum)
    user_total_gpus: dict[str, int] = {}
    for row in low_report.get("by_user") or []:
        if isinstance(row, dict) and row.get("username"):
            u_key = str(row["username"]).strip().casefold()
            g_val = row.get("total_gpus")
            if g_val is None:
                g_val = row.get("running_gpus", 0)
            user_total_gpus[u_key] = int(g_val or 0)
    if not user_total_gpus:
        for t in raw_tasks:
            u_key = str(t.get("username") or "").strip().casefold()
            if u_key:
                user_total_gpus[u_key] = user_total_gpus.get(u_key, 0) + int(t.get("gpus") or 0)

    # Map each user in quota_groups -> group indices, and compute over-quota GPUs without double-counting
    qgroups = _normalize_quota_groups(whitelist.get("quota_groups"))
    group_status, qg_covered_users = _allocate_quota_group_usage(qgroups, user_total_gpus)
    user_to_group_indices: dict[str, list[int]] = {}
    remaining_over: dict[int, int] = {}
    for idx, gs in enumerate(group_status):
        remaining_over[idx] = int(gs.get("over_gpus") or 0)
        for u in gs.get("users") or []:
            user_to_group_indices.setdefault(u.casefold(), []).append(idx)

    # Sort lowest utilization first so over-quota groups release their most idle tasks first
    normalized_raw: list[dict[str, Any]] = []
    for t in raw_tasks:
        tname = str(t.get("task_name") or t.get("name") or "").strip()
        uname = str(t.get("username") or "").strip()
        gpus = int(t.get("gpus") or 0)
        if not tname or tname in pinned_names or gpus <= 0:
            continue
        normalized_raw.append(
            {
                "name": tname,
                "username": uname or "unknown",
                "type": str(t.get("source") or t.get("type") or "rjob"),
                "gpus": gpus,
                "node_name": str(t.get("node_name") or "").strip(),
                "avg_gpu_util_pct": float(t.get("avg_gpu_util_pct") or 0.0),
                "avg_power_watts": t.get("avg_power_watts"),
                "run_hours": t.get("run_hours"),
            }
        )
    normalized_raw.sort(key=lambda x: (x["avg_gpu_util_pct"], -x["gpus"], x["name"]))

    idle_candidates: list[dict[str, Any]] = []
    over_quota_candidates: list[dict[str, Any]] = []
    skipped_wl_count = 0
    skipped_wl_gpus = 0

    for item in normalized_raw:
        tname = item["name"]
        uname = item["username"]
        gpus = item["gpus"]
        # 1. Unlimited username / task_pattern protection
        if _is_task_whitelisted(uname, tname, whitelist):
            skipped_wl_count += 1
            skipped_wl_gpus += gpus
            continue
        # 2. Quota-group protection: protected within max_gpus; over-quota portion is Tier 2
        g_indices = user_to_group_indices.get(uname.casefold())
        if g_indices:
            over_g_idx = next(
                (
                    gi
                    for gi in g_indices
                    if remaining_over.get(gi, 0) > 0
                    and any(
                        k.casefold() == uname.casefold() and int(v or 0) > 0
                        for k, v in (group_status[gi].get("per_user_gpus") or {}).items()
                    )
                ),
                None,
            )
            if over_g_idx is None:
                skipped_wl_count += 1
                skipped_wl_gpus += gpus
                continue
            gs = group_status[over_g_idx]
            item["category"] = "over_quota"
            item["over_quota_note"] = f"白名单超额({gs['used_gpus']}/{gs['max_gpus']}卡,超{gs['over_gpus']}卡)"
            remaining_over[over_g_idx] = max(0, remaining_over[over_g_idx] - gpus)
            over_quota_candidates.append(item)
            continue
        # 3. Non-whitelisted = Idle task (Tier 1a: low-util idle tasks, highest release priority)
        item["category"] = "idle"
        item["over_quota_note"] = "闲时任务（低利用·优先释放）"
        idle_candidates.append(item)

    # Fetch live running GPU tasks WITH node placement when running live (or via running_tasks_fn)
    # so we know which machine each task runs on and how many GPUs are currently used per node.
    live_running_tasks: list[dict[str, Any]] = []
    node_used_gpus: dict[str, int] = {}
    task_node_map: dict[str, str] = {}
    if running_tasks_fn is not None or low_util_fn is None:
        try:
            r_fetcher = running_tasks_fn or list_gpu_tasks
            live_run = r_fetcher(
                username="all",
                state="running",
                quota_group=quota_group,
                task_type="all",
                include_zero_gpu=False,
                include_nodes=True,
                limit=0,
            )
            for t in live_run.get("tasks") or []:
                if not isinstance(t, dict):
                    continue
                if str(t.get("phase") or "").strip().casefold() != "running":
                    continue
                g = int(t.get("gpus") or 0)
                if g <= 0:
                    continue
                live_running_tasks.append(t)
                tname = str(t.get("name") or "").strip()
                raw_node = str(t.get("node_name") or "").strip()
                if tname and raw_node:
                    task_node_map[tname] = raw_node
                nodes = [n.strip() for n in raw_node.split(",") if n.strip()]
                if nodes:
                    per_node_g = g // len(nodes) if len(nodes) > 1 and g >= len(nodes) else g
                    for n in nodes:
                        node_used_gpus[n] = node_used_gpus.get(n, 0) + per_node_g
        except Exception:  # noqa: BLE001
            pass

    for c in idle_candidates + over_quota_candidates:
        if not c.get("node_name") and c["name"] in task_node_map:
            c["node_name"] = task_node_map[c["name"]]

    # Tier 1b: If low-util idle tasks cannot cover needed_gpus (or cannot form enough whole nodes),
    # also pull other Running idle (non-whitelisted) tasks before touching whitelisted over-quota tasks.
    idle_gpus_so_far = sum(c["gpus"] for c in idle_candidates)
    if needed_gpus > 0 and live_running_tasks and (
        idle_gpus_so_far < needed_gpus or target_per_node >= 2
    ):
        seen_names = {c["name"] for c in idle_candidates} | pinned_names
        extra_idle: list[dict[str, Any]] = []
        for t in live_running_tasks:
            tname = str(t.get("name") or "").strip()
            uname = str(t.get("username") or "").strip()
            gpus = int(t.get("gpus") or 0)
            if not tname or tname in seen_names or gpus <= 0:
                continue
            if _is_task_whitelisted(uname, tname, whitelist):
                continue
            if uname.casefold() in qg_covered_users:
                continue
            seen_names.add(tname)
            extra_idle.append(
                {
                    "name": tname,
                    "username": uname or "unknown",
                    "type": str(t.get("source") or "rjob"),
                    "gpus": gpus,
                    "node_name": str(t.get("node_name") or "").strip(),
                    "avg_gpu_util_pct": None,
                    "avg_power_watts": None,
                    "run_hours": None,
                    "category": "idle",
                    "over_quota_note": "闲时任务（优先释放）",
                }
            )
        extra_idle.sort(key=lambda x: (-x["gpus"], x["name"]))
        idle_candidates.extend(extra_idle)

    # Strictly prioritize Tier 1 (idle tasks) before Tier 2 (whitelisted over-quota tasks),
    # and prefer whole-node releases over scattered cross-node sub-node kills.
    candidates: list[dict[str, Any]] = idle_candidates + over_quota_candidates
    max_items = max(1, min(int(limit or 12), 30))

    recommended, freed_whole_nodes, whole_node_achievable, whole_node_warning = (
        _prioritize_whole_node_candidates(
            candidates,
            needed_gpus=needed_gpus,
            target_per_node=target_per_node,
            node_used_gpus=node_used_gpus,
            max_items=max_items,
        )
    )

    return {
        "ok": True,
        "quota_group": str(low_report.get("quota_group") or quota_group),
        "namespace": str(low_report.get("namespace") or DEFAULT_NAMESPACE),
        "pinned_tasks": [
            {
                "name": str(t.get("name") or ""),
                "username": str(t.get("username") or ""),
                "gpus": int(t.get("gpus") or 0),
            }
            for t in pinned_tasks
            if t.get("name")
        ],
        "needed_gpus": needed_gpus,
        "target_gpus_per_node": target_per_node,
        "freed_whole_nodes": freed_whole_nodes,
        "whole_node_achievable": whole_node_achievable,
        "whole_node_warning": whole_node_warning,
        "window_hours": float(hours),
        "min_run_hours": float(min_run_hours),
        "util_threshold_pct": float(util_threshold),
        "whitelist": whitelist,
        "whitelist_quota_status": group_status,
        "skipped_whitelist_count": skipped_wl_count,
        "skipped_whitelist_gpus": skipped_wl_gpus,
        "total_candidate_count": len(candidates),
        "total_candidate_gpus": sum(c["gpus"] for c in candidates),
        "recommended_tasks": recommended,
        "recommended_gpus": sum(c["gpus"] for c in recommended),
    }


DEFAULT_GPU_NODE_CARDS = 8


def _analyze_fragmentation_from_running_tasks(
    running_tasks: list[dict[str, Any]],
    *,
    gpus_per_replica: int,
    node_gpu_capacity: int = DEFAULT_GPU_NODE_CARDS,
) -> dict[str, Any]:
    """Detect GPU fragmentation (碎卡) across partially occupied GPU nodes."""
    node_used_gpus: dict[str, int] = {}
    node_tasks: dict[str, list[dict[str, Any]]] = {}
    for t in running_tasks or []:
        if not isinstance(t, dict):
            continue
        if str(t.get("phase") or "").strip().casefold() != "running":
            continue
        raw_nodes = str(t.get("node_name") or "").strip()
        if not raw_nodes:
            continue
        nodes = [n.strip() for n in raw_nodes.split(",") if n.strip()]
        if not nodes:
            continue
        t_gpus = int(t.get("gpus") or 0)
        if t_gpus <= 0:
            # 0-GPU CPU tasks do NOT occupy GPU cards and do NOT cause GPU fragmentation.
            continue
        per_node_g = t_gpus // len(nodes) if len(nodes) > 1 and t_gpus >= len(nodes) else t_gpus
        for n in nodes:
            node_used_gpus[n] = node_used_gpus.get(n, 0) + per_node_g
            node_tasks.setdefault(n, []).append(
                {
                    "name": str(t.get("name") or ""),
                    "username": str(t.get("username") or "unknown"),
                    "gpus": per_node_g,
                    "cpus": int(t.get("cpus") or 0),
                }
            )

    fragmented_nodes: list[dict[str, Any]] = []
    whole_free_on_partial = 0
    total_partial_free_gpus = 0
    for node, used in sorted(node_used_gpus.items()):
        if used <= 0 or used >= node_gpu_capacity:
            continue
        free_g = node_gpu_capacity - used
        total_partial_free_gpus += free_g
        if free_g < gpus_per_replica:
            fragmented_nodes.append(
                {
                    "node_name": node,
                    "used_gpus": used,
                    "free_gpus": free_g,
                    "occupants": node_tasks.get(node) or [],
                }
            )
        else:
            whole_free_on_partial += free_g // max(1, gpus_per_replica)

    return {
        "node_gpu_capacity": node_gpu_capacity,
        "gpus_per_replica_needed": gpus_per_replica,
        "fragmented_node_count": len(fragmented_nodes),
        "fragmented_free_gpus": sum(x["free_gpus"] for x in fragmented_nodes),
        "fragmented_nodes": fragmented_nodes[:10],
        "zero_gpu_blocker_nodes": [],
        "total_partial_free_gpus": total_partial_free_gpus,
        "fit_replicas_on_partial_nodes": whole_free_on_partial,
    }


def diagnose_pending_gpu_tasks(
    *,
    task_names: list[str] | str | None = None,
    username: str = "all",
    quota_group: str = "llmagent_gpu",
    pinned_only: bool = False,
    quota_fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    list_tasks_fn: Callable[..., dict[str, Any]] | None = None,
    task_detail_fn: Callable[..., dict[str, Any]] | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Diagnose why queued / pinned GPU tasks have not started running yet.

    Distinguishes:
    1) GPU quota insufficient (GPU 资源不够)
    2) GPU enough, CPU quota insufficient (GPU 够了但 CPU 资源不够)
    3) GPU enough, Memory quota insufficient (GPU 够了但内存不够)
    4) GPU fragmentation across nodes (存在碎卡现象)
    5) Scheduler affinity / queue / Volcano pending conditions
    """
    eff_ns, norm_qg = _parse_gpu_namespace_and_quota_group(quota_group)
    wanted_names = _parse_task_name_list(task_names)

    if (
        client is None
        and quota_fetch_fn is None
        and list_tasks_fn is None
        and not _has_brainpp_sdk()
    ):
        qg_arg = f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg
        cmd = [
            "diagnose-pending",
            "--username",
            username or "all",
            "--quota-group",
            qg_arg,
        ]
        if wanted_names:
            cmd.extend(["--task-names", ",".join(wanted_names)])
        if pinned_only:
            cmd.append("--pinned-only")
        return _delegate_to_system_python(cmd, timeout=120)

    q_fetcher = quota_fetch_fn or (lambda qg: get_quota_info(qg, client=client))
    l_fetcher = list_tasks_fn or (lambda **kw: list_gpu_tasks(client=client, **kw))

    # 1. Quota group totals
    free_gpus = total_gpus = used_gpus = None
    free_cpus = total_cpus = used_cpus = None
    free_mem_gib = total_mem_gib = used_mem_gib = None
    try:
        q_info = q_fetcher(f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg)
        groups = q_info.get("quota_groups") or []
        if groups and isinstance(groups[0], dict):
            g0 = groups[0]
            free_gpus = int(g0.get("free_gpus") if g0.get("free_gpus") is not None else g0.get("gpu_free", 0))
            total_gpus = int(g0.get("total_gpus") if g0.get("total_gpus") is not None else g0.get("gpu_total", 0))
            used_gpus = int(g0.get("used_gpus") if g0.get("used_gpus") is not None else g0.get("gpu_used", 0))
            free_cpus = int(g0.get("free_cpus") or 0)
            total_cpus = int(g0.get("total_cpus") or 0)
            used_cpus = int(g0.get("used_cpus") or 0)
            free_mem_gib = float(g0.get("free_memory_gib") or 0.0)
            total_mem_gib = float(g0.get("total_memory_gib") or 0.0)
            used_mem_gib = float(g0.get("used_memory_gib") or 0.0)
    except Exception:  # noqa: BLE001
        pass

    # 2. Fetch queued tasks
    q_res = l_fetcher(
        username="all" if wanted_names else (username or "all"),
        state="queued",
        quota_group=f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg,
        task_type="all",
        pinned_only=bool(pinned_only and not wanted_names),
        limit=100,
    )
    queued_all = [t for t in (q_res.get("tasks") or []) if isinstance(t, dict)]
    if wanted_names:
        wanted_low = {w.casefold() for w in wanted_names}
        queued_targets = [
            t
            for t in queued_all
            if str(t.get("name") or "").casefold() in wanted_low
            or str(t.get("display_name") or "").casefold() in wanted_low
        ]
    else:
        queued_targets = queued_all

    if not queued_targets:
        return {
            "ok": True,
            "quota_group": norm_qg,
            "namespace": eff_ns,
            "pending_count": 0,
            "quota": {
                "free_gpus": free_gpus,
                "total_gpus": total_gpus,
                "free_cpus": free_cpus,
                "total_cpus": total_cpus,
                "free_memory_gib": free_mem_gib,
                "total_memory_gib": total_mem_gib,
            },
            "diagnoses": [],
            "summary": "当前没有匹配的排队中 GPU 任务（可能已进入 Running 或已停止）。",
        }

    # 3. Fetch running tasks WITH nodes (for fragmentation analysis) whenever GPU quota might cover at least one task
    running_with_nodes: list[dict[str, Any]] | None = None
    need_frag_check = any(
        free_gpus is not None
        and int(t.get("gpus") or 0) > 0
        and free_gpus >= int(t.get("gpus") or 0)
        for t in queued_targets
    )
    if need_frag_check:
        try:
            r_res = l_fetcher(
                username="all",
                state="running",
                quota_group=f"{eff_ns}:{norm_qg}" if eff_ns != DEFAULT_NAMESPACE else norm_qg,
                task_type="all",
                include_zero_gpu=False,
                include_nodes=True,
                limit=0,
            )
            running_with_nodes = [t for t in (r_res.get("tasks") or []) if isinstance(t, dict)]
        except Exception:  # noqa: BLE001
            running_with_nodes = None

    # 4. Diagnose each queued task
    diagnoses: list[dict[str, Any]] = []
    for t in queued_targets[:20]:
        tname = str(t.get("name") or "")
        uname = str(t.get("username") or "unknown")
        gpus = int(t.get("gpus") or 0)
        cpus = int(t.get("cpus") or 0)
        mem_gib = float(t.get("memory_gib") or 0.0)
        replicas = max(1, int(t.get("replicas") or 1))
        gpus_per_rep = max(1, gpus // replicas) if gpus > 0 else 0
        src = str(t.get("source") or "rjob")

        # Best-effort scheduler message from task detail
        sched_msg = ""
        if task_detail_fn is not None or (src == "rjob" and _has_brainpp_sdk() and len(queued_targets) <= 5):
            try:
                det_fn = task_detail_fn or (lambda kind, nm: get_task(kind, nm, client=client))
                det = det_fn(src, tname)
                if isinstance(det, dict):
                    sched_msg = str(det.get("message") or "").strip()
                    if not sched_msg:
                        for c in reversed(det.get("conditions") or []):
                            if isinstance(c, dict) and c.get("message"):
                                sched_msg = str(c["message"]).strip()
                                break
            except Exception:  # noqa: BLE001
                pass

        reasons: list[str] = []
        reason_tags: list[str] = []
        frag_info: dict[str, Any] | None = None

        if free_gpus is not None and gpus > free_gpus:
            short = gpus - free_gpus
            reason_tags.append("GPU资源不足")
            reasons.append(f"GPU 配额不足：任务需 {gpus} 卡（{replicas}×{gpus_per_rep}卡），配额组仅剩 {free_gpus}/{total_gpus} 卡，缺口 {short} 卡。")
        else:
            # GPU quota is sufficient! Check CPU, Memory, Fragmentation, and Scheduler message
            if free_cpus is not None and cpus > 0 and cpus > free_cpus:
                reason_tags.append("CPU资源不足")
                reasons.append(f"GPU 够了但 CPU 配额不足：任务需 {cpus} 核，配额组仅剩 {free_cpus}/{total_cpus} 核，缺口 {cpus - free_cpus} 核。")
            if free_mem_gib is not None and mem_gib > 0 and mem_gib > free_mem_gib:
                reason_tags.append("内存资源不足")
                reasons.append(f"GPU 够了但内存不足：任务需 {mem_gib:.0f} GiB，配额组仅剩 {free_mem_gib:.0f}/{total_mem_gib:.0f} GiB。")
            if running_with_nodes is not None and gpus_per_rep >= 2:
                frag_info = _analyze_fragmentation_from_running_tasks(
                    running_with_nodes, gpus_per_replica=gpus_per_rep
                )
                if frag_info["fragmented_node_count"] > 0:
                    reason_tags.append("存在碎卡现象")
                    sample_nodes = "、".join(
                        f"{fn['node_name'].split('.')[0]}(剩{fn['free_gpus']}卡)"
                        for fn in frag_info["fragmented_nodes"][:4]
                    )
                    reasons.append(
                        f"存在碎卡现象：任务每副本需整机/连续 {gpus_per_rep} 卡，但有 {frag_info['fragmented_node_count']} 台机器存在碎卡（共散落 {frag_info['fragmented_free_gpus']} 张空闲卡：{sample_nodes}），无法拼出单机 {gpus_per_rep} 卡。"
                    )

        low_msg = sched_msg.lower()
        if sched_msg:
            if "insufficient cpu" in low_msg and "CPU资源不足" not in reason_tags:
                reason_tags.append("单机CPU不足")
                reasons.append(f"调度器反馈单机 CPU 不足：{sched_msg[:180]}")
            elif "insufficient memory" in low_msg and "内存资源不足" not in reason_tags:
                reason_tags.append("单机内存不足")
                reasons.append(f"调度器反馈单机内存不足：{sched_msg[:180]}")
            elif ("affinity" in low_msg or "selector" in low_msg or "taint" in low_msg) and "节点亲和/污点限制" not in reason_tags:
                reason_tags.append("节点亲和/污点限制")
                reasons.append(f"节点亲和性/标签限制导致无匹配机器：{sched_msg[:180]}")
            elif "insufficient nvidia.com/gpu" in low_msg and not reason_tags:
                reason_tags.append("存在碎卡或单机卡数不足")
                reasons.append(f"配额组总 GPU 看似足够，但调度器反馈无满足单副本 {gpus_per_rep} 卡的机器（典型碎卡）：{sched_msg[:180]}")

        if not reason_tags:
            reason_tags.append("队列调度等待")
            reasons.append(
                f"配额组剩余 GPU {free_gpus} 卡、CPU {free_cpus} 核均满足总量，正在等待 Volcano 调度器分配连续节点或更高优先级任务释放。"
                + (f"（调度信息：{sched_msg[:150]}）" if sched_msg else "")
            )

        diagnoses.append(
            {
                "name": tname,
                "username": uname,
                "source": src,
                "phase": str(t.get("phase") or "Queued"),
                "is_pinned": bool(t.get("is_pinned")),
                "gpus": gpus,
                "replicas": replicas,
                "gpus_per_replica": gpus_per_rep,
                "cpus": cpus,
                "memory_gib": mem_gib,
                "reason_tags": reason_tags,
                "reasons": reasons,
                "scheduler_message": sched_msg[:300],
                "fragmentation": frag_info,
            }
        )

    return {
        "ok": True,
        "quota_group": norm_qg,
        "namespace": eff_ns,
        "pending_count": len(diagnoses),
        "quota": {
            "free_gpus": free_gpus,
            "used_gpus": used_gpus,
            "total_gpus": total_gpus,
            "free_cpus": free_cpus,
            "used_cpus": used_cpus,
            "total_cpus": total_cpus,
            "free_memory_gib": free_mem_gib,
            "used_memory_gib": used_mem_gib,
            "total_memory_gib": total_mem_gib,
        },
        "diagnoses": diagnoses,
    }


class PinnedTaskAccelerationWatcher:
    """Background helper triggered when GPU tasks are pinned.

    1) Immediately analyzes non-whitelisted low-GPU-util tasks and pushes an
       actionable release-suggestion card (with one-click Confirm Kill buttons).
    2) After ``remind_after_seconds`` (default 600s = 10 min), checks whether
       any pinned task is still queued/not running; if so, sends a reminder card.
    """

    def __init__(
        self,
        remind_after_seconds: int = DEFAULT_PIN_PENDING_REMIND_SECONDS,
        check_interval_seconds: int = DEFAULT_PIN_CHECK_INTERVAL_SECONDS,
    ) -> None:
        self.remind_after_seconds = max(1, int(remind_after_seconds))
        self.check_interval_seconds = max(1, int(check_interval_seconds))
        self._lock = threading.Lock()
        self._active_stops: list[threading.Event] = []

    def schedule(
        self,
        *,
        pinned_tasks: list[dict[str, Any]],
        quota_group: str,
        chat_id: str,
        sender_open_id: str,
        notify_fn: Callable[[str, str, str, str], None],
        suggestion_card_fn: Callable[[str, str, dict[str, Any]], None] | None = None,
        running_card_fn: Callable[[str, str, str, list[dict[str, Any]]], None] | None = None,
        remind_after_seconds: int | float | None = None,
        check_interval_seconds: int | float | None = None,
        whitelist_file: str | Path | None = None,
        low_util_fn: Callable[..., dict[str, Any]] | None = None,
        status_fetch_fn: Callable[[list[tuple[str, str]]], list[dict[str, Any]]] | None = None,
        quota_fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        valid_tasks = [t for t in (pinned_tasks or []) if isinstance(t, dict) and t.get("name")]
        if not valid_tasks or not chat_id:
            return {"scheduled": False}

        delay = (
            float(remind_after_seconds)
            if remind_after_seconds is not None
            else float(self.remind_after_seconds)
        )
        raw_interval = (
            float(check_interval_seconds)
            if check_interval_seconds is not None
            else float(self.check_interval_seconds)
        )
        interval = min(max(0.01, raw_interval), delay) if delay > 0 else 0.0
        stop_ev = threading.Event()
        with self._lock:
            self._active_stops.append(stop_ev)

        def _unwrap_status_rows(raw_statuses: Any) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            if isinstance(raw_statuses, dict):
                for key, val in raw_statuses.items():
                    if not isinstance(val, dict) or val.get("ok") is False:
                        continue
                    inner = val.get("detail") if isinstance(val.get("detail"), dict) else val
                    row = inner.get("task") if isinstance(inner.get("task"), dict) else inner
                    if not isinstance(row, dict):
                        continue
                    if not row.get("name") and isinstance(key, str) and ":" in key:
                        row = {**row, "name": key.split(":", 1)[1]}
                    rows.append(row)
            else:
                for val in raw_statuses or []:
                    if not isinstance(val, dict) or val.get("ok") is False:
                        continue
                    inner = val.get("detail") if isinstance(val.get("detail"), dict) else val
                    row = inner.get("task") if isinstance(inner.get("task"), dict) else inner
                    if isinstance(row, dict):
                        rows.append(row)
            return rows

        def _worker() -> None:
            # Step 1: Immediate non-whitelisted low-util analysis & suggestion push
            try:
                suggestion = suggest_kill_candidates_for_pinned_tasks(
                    valid_tasks,
                    quota_group=quota_group,
                    whitelist_file=whitelist_file,
                    low_util_fn=low_util_fn,
                )
                if suggestion_card_fn is not None:
                    suggestion_card_fn(chat_id, sender_open_id, suggestion)
                else:
                    rec = suggestion.get("recommended_tasks") or []
                    if rec:
                        names = ", ".join(r["name"] for r in rec[:5])
                        notify_fn(
                            chat_id,
                            "WorkBuddy · 置顶加速：建议释放低利用任务",
                            f"置顶任务共需 **{suggestion['needed_gpus']}** 卡，白名单外发现 **{len(rec)}** 个低利用任务（共 {suggestion['recommended_gpus']} 卡）：{names}",
                            "orange",
                        )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pinned-task low-util suggestion failed: %s", exc)

            # Step 2: Poll every check_interval_seconds (default 5 min) up to remind_after_seconds (default 10 min).
            # Notify once when a task enters Running (with a Notify User button) and stop tracking it;
            # if all tasks are Running/finished, exit early without further reminders.
            remaining_by_name: dict[str, dict[str, Any]] = {
                str(t["name"]): dict(t) for t in valid_tasks
            }
            elapsed = 0.0
            try:
                while remaining_by_name:
                    sleep_for = min(interval, max(0.0, delay - elapsed)) if delay > 0 else 0.0
                    if stop_ev.wait(timeout=sleep_for):
                        return
                    elapsed += sleep_for
                    is_final_check = (delay <= 0) or (elapsed + 1e-6 >= delay)

                    pairs = [("rjob", tname) for tname in remaining_by_name]
                    fetcher = status_fetch_fn or get_tasks_batch
                    status_rows = _unwrap_status_rows(fetcher(pairs))

                    newly_running: list[dict[str, Any]] = []
                    still_queued: list[dict[str, Any]] = []
                    for st in status_rows:
                        tname = str(st.get("name") or "").strip()
                        if not tname or tname not in remaining_by_name:
                            continue
                        phase = str(st.get("phase") or st.get("status") or "").strip()
                        p_low = phase.casefold()
                        if not p_low:
                            continue
                        orig = remaining_by_name[tname]
                        info = {
                            "name": tname,
                            "username": str(orig.get("username") or st.get("username") or st.get("creator") or "-"),
                            "gpus": int(orig.get("gpus") or st.get("gpus") or 0),
                            "phase": phase or "Queued",
                        }
                        if p_low in GPU_RUNNING_PHASES:
                            newly_running.append(info)
                            remaining_by_name.pop(tname, None)
                        elif p_low in ("succeeded", "completed", "failed", "stopped", "cancelled", "not_found"):
                            remaining_by_name.pop(tname, None)
                        else:
                            still_queued.append(info)

                    if newly_running and running_card_fn is not None:
                        running_card_fn(chat_id, sender_open_id, quota_group, newly_running)

                    if not remaining_by_name or is_final_check:
                        if not is_final_check or not still_queued:
                            return

                        # Final check (10 min): run pending root-cause diagnosis for tasks still queued
                        diag_by_name: dict[str, dict[str, Any]] = {}
                        quota_summary_note = ""
                        try:
                            diag = diagnose_pending_gpu_tasks(
                                task_names=[x["name"] for x in still_queued],
                                quota_group=quota_group,
                                quota_fetch_fn=quota_fetch_fn,
                                list_tasks_fn=(
                                    (lambda **kw: {"ok": True, "tasks": still_queued})
                                    if quota_fetch_fn is not None and status_fetch_fn is not None
                                    else None
                                ),
                            )
                            for d in diag.get("diagnoses") or []:
                                if isinstance(d, dict) and d.get("name"):
                                    diag_by_name[str(d["name"])] = d
                            q_meta = diag.get("quota") or {}
                            if q_meta.get("total_gpus") is not None:
                                quota_summary_note = (
                                    f"\n\n当前配额组 `{quota_group}` 余量："
                                    f"GPU **{q_meta.get('free_gpus', '-')} / {q_meta.get('total_gpus', '-')} 卡**"
                                    f"，CPU **{q_meta.get('free_cpus', '-')} / {q_meta.get('total_cpus', '-')} 核**"
                                    f"，内存 **{q_meta.get('free_memory_gib', '-')} / {q_meta.get('total_memory_gib', '-')} GiB**。"
                                )
                        except Exception:  # noqa: BLE001
                            pass

                        mins = max(1, int(round(delay / 60.0)))
                        lines = [
                            f"已过去 **{mins} 分钟**，以下置顶任务仍未进入 Running 状态（共 **{len(still_queued)}** 个 / **{sum(x['gpus'] for x in still_queued)}** 卡）：",
                            "",
                            "| 任务名 | 发起人 | 卡数 | 状态 | 未排上原因 |",
                            "| --- | --- | --- | --- | --- |",
                        ]
                        detail_reasons: list[str] = []
                        for item in still_queued:
                            d_item = diag_by_name.get(item["name"]) or {}
                            tags = " / ".join(d_item.get("reason_tags") or []) or "排队等待中"
                            lines.append(
                                f"| {item['name']} | {item['username']} | {item['gpus']} | {item['phase']} | {tags} |"
                            )
                            for r_txt in (d_item.get("reasons") or [])[:2]:
                                detail_reasons.append(f"- `{item['name']}`：{r_txt}")
                        if detail_reasons:
                            lines.append("")
                            lines.append("**详细诊断：**")
                            lines.extend(detail_reasons)
                        lines.append(
                            f"{quota_summary_note}\n\n如需腾出资源，优先关闭**闲时任务**（可回复「看一下白名单任务和闲时任务」或直接点击上方释放建议卡中的关闭按钮）。"
                        )
                        notify_fn(
                            chat_id,
                            f"WorkBuddy · 置顶任务 {mins} 分钟仍未运行提醒",
                            "\n".join(lines),
                            "orange",
                        )
                        return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pinned-task periodic check failed: %s", exc)
            finally:
                with self._lock:
                    if stop_ev in self._active_stops:
                        self._active_stops.remove(stop_ev)

        t = threading.Thread(target=_worker, name="wb-pin-accel", daemon=True)
        t.start()
        return {
            "scheduled": True,
            "task_count": len(valid_tasks),
            "check_interval_seconds": int(interval),
            "remind_after_seconds": int(delay),
        }

    def stop_all(self) -> None:
        with self._lock:
            for ev in self._active_stops:
                ev.set()
            self._active_stops.clear()


DEFAULT_PIN_WATCHER = PinnedTaskAccelerationWatcher()


def _parse_any_namespace_and_quota_group(
    quota_group: str, default_qg: str = "llmagent_cpu"
) -> tuple[str, str]:
    """Parse quota_group accepting ``qg``, ``ns:qg``, ``tenant:ns:qg`` or a Kubebrain quota URL."""
    raw = (quota_group or default_qg).strip()
    m_url = re.search(r"/quota/detail/([^/?#\s]+)", raw)
    if m_url:
        raw = m_url.group(1).strip()
    parts = [p.strip() for p in re.split(r"[:/]", raw) if p.strip()]
    if len(parts) >= 3:
        ns, qg = parts[-2], parts[-1]
    elif len(parts) == 2:
        ns, qg = parts[0], parts[1]
    elif len(parts) == 1:
        ns, qg = DEFAULT_NAMESPACE, parts[0]
    else:
        ns, qg = DEFAULT_NAMESPACE, default_qg
    qg = re.sub(r"\s+", "_", qg.strip())
    return ns, qg


def get_idle_dev_machines(
    quota_group: str = "llmagent_cpu",
    *,
    window_hours: int = 24,
    cpu_max_threshold: float = 1.0,
    mem_max_threshold: float = 100.0,
    username: str = "",
    limit: int = 50,
    client: Any = None,
) -> dict[str, Any]:
    """List running dev machines (workspaces) that have been idle over 24h and/or 7d.

    Always computes both 24h and 7d CPU/Memory avg & max percentages from Kubebrain
    Prometheus so callers can inspect 24h and 7d idle machines in a single query.
    """
    eff_ns, eff_qg = _parse_any_namespace_and_quota_group(quota_group, default_qg="llmagent_cpu")
    eff_window = 168 if int(window_hours or 24) >= 168 else max(1, int(window_hours or 24))
    cpu_thresh = max(0.0, float(cpu_max_threshold if cpu_max_threshold is not None else 1.0))
    mem_thresh = max(0.0, float(mem_max_threshold if mem_max_threshold is not None else 100.0))
    raw_user = (username or "").strip().lstrip("@").strip()
    clamped = max(1, min(int(limit or 50), 200))

    if client is None and not _has_brainpp_sdk():
        qg_arg = f"{eff_ns}:{eff_qg}" if eff_ns != DEFAULT_NAMESPACE else eff_qg
        cmd = [
            "idle-dev-machines",
            "--quota-group",
            qg_arg,
            "--window-hours",
            str(eff_window),
            "--cpu-max-threshold",
            str(cpu_thresh),
            "--mem-max-threshold",
            str(mem_thresh),
            "--limit",
            str(clamped),
        ]
        if raw_user:
            cmd.extend(["--username", raw_user])
        return _delegate_to_system_python(cmd, timeout=90)

    rjob_client = client or _build_rjob_client(eff_ns)
    api_client = rjob_client.api.api_client

    user_filter = raw_user.lower() if raw_user and raw_user.lower() not in ("all", "*") else ""
    selector = f"quotagroup.brainpp.cn/quotagroup={eff_qg}"

    ws_info: dict[str, dict[str, str]] = {}
    try:
        workspaces = _list_custom_objects(
            rjob_client, "workspace.brainpp.cn", "v1alpha1", eff_ns, "workspaces", label_selector=selector
        )
        for w in workspaces:
            meta = w.get("metadata") or {}
            labels = meta.get("labels") or {}
            ann = meta.get("annotations") or {}
            wn = str(meta.get("name") or "")
            if wn:
                ws_info[wn] = {
                    "ws_name": str(labels.get("workspace.brainpp.cn/name") or wn),
                    "origin_creator": str(labels.get("kubebrain.brainpp.cn/transferred-origin-creator") or ""),
                    "running_since": str(ann.get("workspace.brainpp.cn/workspace-running") or ""),
                }
    except Exception:  # noqa: BLE001
        pass

    procs = _list_custom_objects(
        rjob_client, "workspace.brainpp.cn", "v1alpha1", eff_ns, "processes", label_selector=selector
    )
    running_map: dict[str, dict[str, Any]] = {}
    stopped_count = 0
    failed_count = 0
    for p in procs:
        meta = p.get("metadata") or {}
        st = p.get("status") or {}
        phase = str(st.get("phase") or st.get("state") or "").strip().lower()
        if phase in ("stopped", "cancelled", "canceled"):
            stopped_count += 1
            continue
        if phase in ("failed", "error"):
            failed_count += 1
            continue
        if phase != "running":
            continue
        pod_name = str(meta.get("name") or "")
        if not pod_name:
            continue
        labels = meta.get("labels") or {}
        creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown").strip()
        if user_filter and user_filter != creator.lower():
            continue
        ws_id = str(labels.get("workspace.brainpp.cn/workspace") or pod_name.removesuffix("-master"))
        wi = ws_info.get(ws_id, {})
        spec = p.get("spec") or {}
        cpus = 0.0
        mem_gib = 0.0
        for c in (spec.get("containers") or []):
            res = (c.get("resources") or {}).get("requests") or (c.get("resources") or {}).get("limits") or {}
            if res.get("cpu"):
                cpus += float(parse_quantity_decimal(res["cpu"]))
            if res.get("memory"):
                mem_gib += float(parse_quantity_decimal(res["memory"])) / (1024**3)
        running_map[pod_name] = {
            "pod": pod_name,
            "workspace_id": ws_id,
            "dev_name": wi.get("ws_name") or str(labels.get("workspace.brainpp.cn/name") or ws_id),
            "username": creator,
            "origin_creator": wi.get("origin_creator") or "",
            "cpus": round(cpus, 1),
            "memory_gib": round(mem_gib, 1),
            "node_name": str(st.get("nodeName") or ""),
            "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
            "running_since": wi.get("running_since") or "",
        }

    def _query_prom_map(expr: str) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            for r in _prom_instant_query(api_client, expr):
                metric = r.get("metric") or {}
                pod = str(metric.get("exported_pod") or metric.get("pod") or "")
                if pod in running_map:
                    val = r.get("value")
                    if isinstance(val, (list, tuple)) and len(val) >= 2:
                        out[pod] = float(val[1])
        except Exception:  # noqa: BLE001
            pass
        return out

    from concurrent.futures import ThreadPoolExecutor

    ns_sel = f'exported_namespace="{eff_ns}"'
    prom_specs = {
        "c24_avg": f"avg_over_time(kubebrain_exporter_pod_resources_usage_percent_cpu_cores{{{ns_sel}}}[24h])",
        "c24_max": f"max_over_time(kubebrain_exporter_pod_resources_usage_percent_cpu_cores{{{ns_sel}}}[24h])",
        "m24_avg": f"avg_over_time(kubebrain_exporter_pod_resources_usage_percent_memory_bytes{{{ns_sel}}}[24h])",
        "m24_max": f"max_over_time(kubebrain_exporter_pod_resources_usage_percent_memory_bytes{{{ns_sel}}}[24h])",
        "c7_avg": f"avg_over_time(kubebrain_exporter_pod_resources_usage_percent_cpu_cores{{{ns_sel}}}[7d])",
        "c7_max": f"max_over_time(kubebrain_exporter_pod_resources_usage_percent_cpu_cores{{{ns_sel}}}[7d])",
        "m7_avg": f"avg_over_time(kubebrain_exporter_pod_resources_usage_percent_memory_bytes{{{ns_sel}}}[7d])",
        "m7_max": f"max_over_time(kubebrain_exporter_pod_resources_usage_percent_memory_bytes{{{ns_sel}}}[7d])",
    }
    prom_results: dict[str, dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {k: pool.submit(_query_prom_map, expr) for k, expr in prom_specs.items()}
        for k, fut in futs.items():
            prom_results[k] = fut.result()

    cpu_24h_avg = prom_results["c24_avg"]
    cpu_24h_max = prom_results["c24_max"]
    mem_24h_avg = prom_results["m24_avg"]
    mem_24h_max = prom_results["m24_max"]
    cpu_7d_avg = prom_results["c7_avg"]
    cpu_7d_max = prom_results["c7_max"]
    mem_7d_avg = prom_results["m7_avg"]
    mem_7d_max = prom_results["m7_max"]

    all_rows: list[dict[str, Any]] = []
    for pod_name, info in running_map.items():
        has_24h = pod_name in cpu_24h_max and pod_name in mem_24h_max
        has_7d = pod_name in cpu_7d_max and pod_name in mem_7d_max
        c24_avg = round(cpu_24h_avg[pod_name], 2) if pod_name in cpu_24h_avg else None
        c24_max = round(cpu_24h_max[pod_name], 2) if pod_name in cpu_24h_max else None
        m24_avg = round(mem_24h_avg[pod_name], 2) if pod_name in mem_24h_avg else None
        m24_max = round(mem_24h_max[pod_name], 2) if pod_name in mem_24h_max else None
        c7_avg = round(cpu_7d_avg[pod_name], 2) if pod_name in cpu_7d_avg else None
        c7_max = round(cpu_7d_max[pod_name], 2) if pod_name in cpu_7d_max else None
        m7_avg = round(mem_7d_avg[pod_name], 2) if pod_name in mem_7d_avg else None
        m7_max = round(mem_7d_max[pod_name], 2) if pod_name in mem_7d_max else None
        is_idle_24h = bool(has_24h and c24_max is not None and m24_max is not None and c24_max < cpu_thresh and m24_max <= mem_thresh)
        # 7d idle requires valid 7d metrics AND must also be idle over 24h
        is_idle_7d = bool(
            is_idle_24h
            and has_7d
            and c7_max is not None
            and m7_max is not None
            and c7_max < cpu_thresh
            and m7_max <= mem_thresh
        )
        all_rows.append(
            {
                **info,
                "cpu_24h_avg": c24_avg,
                "cpu_24h_max": c24_max,
                "mem_24h_avg": m24_avg,
                "mem_24h_max": m24_max,
                "cpu_7d_avg": c7_avg,
                "cpu_7d_max": c7_max,
                "mem_7d_avg": m7_avg,
                "mem_7d_max": m7_max,
                "idle_24h": is_idle_24h,
                "idle_7d": is_idle_7d,
                "dead_idle_24h": bool(is_idle_24h and m24_max is not None and m24_max < 10.0),
                "dead_idle_7d": bool(is_idle_7d and m7_max is not None and m7_max < 10.0),
            }
        )

    idle_24h_rows = sorted(
        [r for r in all_rows if r["idle_24h"]],
        key=lambda x: (x["mem_24h_max"] or 0.0, x["cpu_24h_max"] or 0.0, x["username"]),
    )
    idle_7d_rows = sorted(
        [r for r in all_rows if r["idle_7d"]],
        key=lambda x: (x["mem_7d_max"] or 0.0, x["cpu_7d_max"] or 0.0, x["username"]),
    )
    primary_rows = idle_7d_rows if eff_window >= 168 else idle_24h_rows

    return {
        "ok": True,
        "namespace": eff_ns,
        "quota_group": eff_qg,
        "window_hours": eff_window,
        "cpu_max_threshold": cpu_thresh,
        "mem_max_threshold": mem_thresh,
        "running_total": len(running_map),
        "stopped_total": stopped_count,
        "failed_total": failed_count,
        "idle_24h_count": len(idle_24h_rows),
        "idle_24h_cpus": round(sum(r["cpus"] for r in idle_24h_rows), 1),
        "idle_24h_memory_gib": round(sum(r["memory_gib"] for r in idle_24h_rows), 1),
        "idle_7d_count": len(idle_7d_rows),
        "idle_7d_cpus": round(sum(r["cpus"] for r in idle_7d_rows), 1),
        "idle_7d_memory_gib": round(sum(r["memory_gib"] for r in idle_7d_rows), 1),
        "machines": primary_rows[:clamped],
        "idle_7d_machines": idle_7d_rows[:clamped],
    }


def stop_dev_machines(
    dev_names: list[str] | tuple[str, ...] | str | None = None,
    *,
    username: str = "",
    quota_group: str = "llmagent_cpu",
    dry_run: bool = True,
    max_targets: int = 20,
    client: Any = None,
) -> dict[str, Any]:
    """Stop one or more running dev machines (workspaces) in a quota group (admin only).

    ``dev_names`` accepts dev machine display names (``workspace.brainpp.cn/name``),
    exact workspace IDs (``ws-...``), or master pod names (``ws-...-master``).
    Defaults to ``dry_run=True`` so callers preview targets before stopping.
    """
    eff_ns, eff_qg = _parse_any_namespace_and_quota_group(quota_group, default_qg="llmagent_cpu")
    parsed_names = _parse_task_name_list(dev_names)
    raw_user = (username or "").strip().lstrip("@").strip()
    user_filter = raw_user.lower() if raw_user and raw_user.lower() not in ("all", "*") else ""
    if not parsed_names and not user_filter:
        raise ValueError("请指定要关闭的开发机名称 / workspace ID（`dev_names`），或指定目标用户名（`username`）。")

    if client is None and not _has_brainpp_sdk():
        qg_arg = f"{eff_ns}:{eff_qg}" if eff_ns != DEFAULT_NAMESPACE else eff_qg
        cmd = [
            "stop-dev-machines",
            "--quota-group",
            qg_arg,
            "--max-targets",
            str(max(1, min(int(max_targets or 20), 50))),
        ]
        if parsed_names:
            cmd.extend(["--dev-names", ",".join(parsed_names)])
        if user_filter:
            cmd.extend(["--username", user_filter])
        if dry_run:
            cmd.append("--dry-run")
        return _delegate_to_system_python(cmd, timeout=90)

    rjob_client = client or _build_rjob_client(eff_ns)
    api_client = rjob_client.api.api_client
    caller_info = _verify_caller_can_manage_operators(
        api_client,
        need_project_level=False,
        target_quota_groups=[eff_qg],
        namespace=eff_ns,
    )

    selector = f"quotagroup.brainpp.cn/quotagroup={eff_qg}"
    workspaces = _list_custom_objects(
        rjob_client, "workspace.brainpp.cn", "v1alpha1", eff_ns, "workspaces", label_selector=selector
    )
    procs = _list_custom_objects(
        rjob_client, "workspace.brainpp.cn", "v1alpha1", eff_ns, "processes", label_selector=selector
    )
    proc_by_ws: dict[str, dict[str, Any]] = {}
    for p in procs:
        pmeta = p.get("metadata") or {}
        plabels = pmeta.get("labels") or {}
        ws_id = str(plabels.get("workspace.brainpp.cn/workspace") or str(pmeta.get("name") or "").removesuffix("-master"))
        if ws_id:
            proc_by_ws[ws_id] = p

    running_ws: list[dict[str, Any]] = []
    stopped_ws_keys: set[str] = set()
    for w in workspaces:
        meta = w.get("metadata") or {}
        labels = meta.get("labels") or {}
        spec = w.get("spec") or {}
        st = w.get("status") or {}
        ws_id = str(meta.get("name") or "").strip()
        if not ws_id:
            continue
        dev_name = str(labels.get("workspace.brainpp.cn/name") or ws_id).strip()
        creator = str(labels.get("kubebrain.brainpp.cn/creator") or "unknown").strip()
        origin_creator = str(labels.get("kubebrain.brainpp.cn/transferred-origin-creator") or "").strip()
        phase = str(st.get("phase") or st.get("state") or "").strip()
        if phase.lower() != "running" or spec.get("stopTimestamp") or meta.get("deletionTimestamp"):
            stopped_ws_keys.add(ws_id.lower())
            stopped_ws_keys.add(f"{ws_id}-master".lower())
            stopped_ws_keys.add(dev_name.lower())
            continue
        if user_filter and creator.lower() != user_filter:
            continue
        p = proc_by_ws.get(ws_id) or {}
        pspec = p.get("spec") or {}
        pst = p.get("status") or {}
        cpus = 0.0
        mem_gib = 0.0
        for c in (pspec.get("containers") or []):
            res = (c.get("resources") or {}).get("requests") or (c.get("resources") or {}).get("limits") or {}
            if res.get("cpu"):
                cpus += float(parse_quantity_decimal(res["cpu"]))
            if res.get("memory"):
                mem_gib += float(parse_quantity_decimal(res["memory"])) / (1024**3)
        running_ws.append(
            {
                "workspace_id": ws_id,
                "pod": f"{ws_id}-master",
                "dev_name": dev_name,
                "uid": str(meta.get("uid") or ""),
                "username": creator,
                "origin_creator": origin_creator,
                "phase": phase,
                "cpus": round(cpus, 1),
                "memory_gib": round(mem_gib, 1),
                "node_name": str(pst.get("nodeName") or ""),
                "created_at": parse_datetime_iso(meta.get("creationTimestamp")),
            }
        )

    targets: list[dict[str, Any]] = []
    missing_names: list[str] = []
    if parsed_names:
        seen_ids: set[str] = set()
        for wanted in parsed_names:
            w_low = wanted.strip().lower()
            exact = [
                item
                for item in running_ws
                if w_low in (item["workspace_id"].lower(), item["pod"].lower(), item["dev_name"].lower())
            ]
            if not exact:
                pref = [
                    item
                    for item in running_ws
                    if item["workspace_id"].lower().startswith(w_low)
                    or item["dev_name"].lower().startswith(w_low)
                ]
                if len(pref) == 1:
                    exact = pref
            if not exact:
                if not dry_run or w_low in stopped_ws_keys:
                    missing_names.append(wanted)
                    continue
                raise ValueError(
                    f"未在 `{eff_ns}:{eff_qg}` 中找到运行中的开发机 `{wanted}`（请核对开发机名称、workspace ID 或确认是否已停止）。"
                )
            if len(exact) > 1:
                cands = "、".join(f"{it['dev_name']}({it['workspace_id']}, {it['username']})" for it in exact[:5])
                raise ValueError(
                    f"开发机名称 `{wanted}` 命中多个运行中开发机：{cands}。请补充 `username` 或使用精确 `workspace_id`（`ws-...`）。"
                )
            item = exact[0]
            if item["workspace_id"] not in seen_ids:
                seen_ids.add(item["workspace_id"])
                targets.append(item)
    else:
        targets = list(running_ws)

    clamped_max = max(1, min(int(max_targets or 20), 50))
    if len(targets) > clamped_max:
        raise ValueError(f"命中开发机数（{len(targets)}）超过单次安全上限（{clamped_max}），请缩小范围或分批关闭。")

    if not targets:
        if missing_names:
            already_rows = [
                {
                    "workspace_id": m,
                    "dev_name": m,
                    "username": "",
                    "cpus": 0.0,
                    "memory_gib": 0.0,
                    "phase": "Stopped",
                    "status": "already_stopped",
                }
                for m in missing_names
            ]
            return {
                "ok": True,
                "namespace": eff_ns,
                "quota_group": eff_qg,
                "operator": caller_info["username"],
                "dry_run": bool(dry_run),
                "matched_count": len(already_rows),
                "stopped_count": len(already_rows) if not dry_run else 0,
                "failed_count": 0,
                "results": already_rows,
                "message": "所选开发机均已处于停止状态。",
            }
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": eff_qg,
            "operator": caller_info["username"],
            "dry_run": bool(dry_run),
            "matched_count": 0,
            "results": [],
            "message": "当前没有匹配的运行中开发机。",
        }

    if dry_run:
        return {
            "ok": True,
            "namespace": eff_ns,
            "quota_group": eff_qg,
            "operator": caller_info["username"],
            "dry_run": True,
            "matched_count": len(targets),
            "total_cpus": round(sum(float(t["cpus"]) for t in targets), 1),
            "total_memory_gib": round(sum(float(t["memory_gib"]) for t in targets), 1),
            "already_stopped_names": missing_names,
            "results": [
                {
                    "workspace_id": t["workspace_id"],
                    "dev_name": t["dev_name"],
                    "username": t["username"],
                    "origin_creator": t["origin_creator"],
                    "cpus": t["cpus"],
                    "memory_gib": t["memory_gib"],
                    "node_name": t["node_name"],
                    "phase": t["phase"],
                    "status": "would_stop",
                }
                for t in targets
            ],
        }

    results: list[dict[str, Any]] = [
        {
            "workspace_id": m,
            "dev_name": m,
            "username": "",
            "cpus": 0.0,
            "memory_gib": 0.0,
            "phase": "Stopped",
            "status": "already_stopped",
        }
        for m in missing_names
    ]
    with _GPU_TASK_MUTATION_LOCK:
        for t in targets:
            ws_id = t["workspace_id"]
            entry: dict[str, Any] = {
                "workspace_id": ws_id,
                "dev_name": t["dev_name"],
                "username": t["username"],
                "cpus": t["cpus"],
                "memory_gib": t["memory_gib"],
                "phase": t["phase"],
                "status": "unknown",
            }
            try:
                raw = rjob_client.api.get_namespaced_custom_object(
                    group="workspace.brainpp.cn",
                    version="v1alpha1",
                    namespace=eff_ns,
                    plural="workspaces",
                    name=ws_id,
                    _request_timeout=15,
                )
                meta = raw.get("metadata") or {}
                spec = raw.get("spec") or {}
                labels = meta.get("labels") or {}
                if t["uid"] and str(meta.get("uid") or "") != t["uid"]:
                    raise RuntimeError(f"开发机 `{ws_id}` UID 已变化，已跳过停止。")
                if str(labels.get("quotagroup.brainpp.cn/quotagroup") or "") != eff_qg:
                    raise RuntimeError(f"开发机 `{ws_id}` 配额组已变化，已跳过停止。")
                if meta.get("deletionTimestamp") or spec.get("stopTimestamp"):
                    entry["status"] = "already_stopped"
                    results.append(entry)
                    continue

                proc = subprocess.run(
                    [DEFAULT_BRAINCTL_BIN, "stop", "-n", eff_ns, f"workspace/{ws_id}"],
                    capture_output=True,
                    text=True,
                    env=_cluster_env(),
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0:
                    # Fallback to direct Kubebrain workspace stop subresource
                    try:
                        rjob_client.api.create_namespaced_custom_object(
                            group="workspace.brainpp.cn",
                            version="v1alpha1",
                            namespace=eff_ns,
                            plural=f"workspaces/{ws_id}/stop",
                            body=raw,
                            _request_timeout=15,
                        )
                    except Exception as sub_exc:  # noqa: BLE001
                        detail = "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p and p.strip())
                        raise RuntimeError(detail or str(sub_exc)) from sub_exc

                # Post-stop readback verification
                fresh = rjob_client.api.get_namespaced_custom_object(
                    group="workspace.brainpp.cn",
                    version="v1alpha1",
                    namespace=eff_ns,
                    plural="workspaces",
                    name=ws_id,
                    _request_timeout=15,
                )
                f_meta = fresh.get("metadata") or {}
                f_spec = fresh.get("spec") or {}
                f_phase = str((fresh.get("status") or {}).get("phase") or "").casefold()
                if f_meta.get("deletionTimestamp") or f_spec.get("stopTimestamp") or f_phase in STOPPED_PHASES:
                    entry["status"] = "stopped"
                else:
                    entry["status"] = "stop_requested"
            except Exception as exc:  # noqa: BLE001
                entry["status"] = "failed"
                entry["error"] = str(exc)[:300]
            results.append(entry)

    stopped_count = sum(1 for r in results if r["status"] in ("stopped", "stop_requested", "already_stopped"))
    failed_count = sum(1 for r in results if r["status"] == "failed")
    return {
        "ok": failed_count == 0,
        "namespace": eff_ns,
        "quota_group": eff_qg,
        "operator": caller_info["username"],
        "dry_run": False,
        "matched_count": len(results),
        "stopped_count": stopped_count,
        "failed_count": failed_count,
        "results": results,
    }


RUNNING_PHASES = {"running"}
SUCCESS_PHASES = {"succeeded", "completed"}
FAILED_PHASES = {"failed", "error", "oomkilled", "evicted", "timeout"}
STOPPED_PHASES = {"stopped", "cancelled", "canceled"}
TERMINAL_PHASES = SUCCESS_PHASES | FAILED_PHASES | STOPPED_PHASES

DEFAULT_WATCH_POLL_SECONDS = max(5, int(os.environ.get("CLUSTER_WATCH_POLL_SECONDS", "20")))
DEFAULT_WATCH_RUNNING_POLL_SECONDS = max(15, int(os.environ.get("CLUSTER_WATCH_RUNNING_POLL_SECONDS", "60")))
DEFAULT_WATCH_TIMEOUT_SECONDS = max(60, int(os.environ.get("CLUSTER_WATCH_TIMEOUT_SECONDS", "1800")))


@dataclass
class WatchedTask:
    task_type: str
    name: str
    chat_id: str
    quota_group: str
    notify_fn: Callable[[str, str, str, str], None]
    submitted_at: float = field(default_factory=time.monotonic)
    timeout_seconds: float = DEFAULT_WATCH_TIMEOUT_SECONDS
    started_notified: bool = False
    last_phase: str = "Submitted"
    consecutive_errors: int = 0
    spec_summary: str = ""
    next_poll_at: float = 0.0

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.task_type, self.name, self.chat_id)


class ClusterTaskWatcher:
    """Non-blocking background watcher with batch polling & adaptive Running backoff."""

    def __init__(
        self,
        *,
        poll_interval: float = DEFAULT_WATCH_POLL_SECONDS,
        running_poll_interval: float = DEFAULT_WATCH_RUNNING_POLL_SECONDS,
        get_task_fn: Callable[..., dict[str, Any]] | None = None,
        get_tasks_batch_fn: Callable[[list[tuple[str, str]]], dict[str, dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.poll_interval = max(0.05, float(poll_interval))
        self.running_poll_interval = max(self.poll_interval, float(running_poll_interval))
        self._get_task_fn = get_task_fn or get_task
        self._get_tasks_batch_fn = get_tasks_batch_fn
        self._use_default_batch = get_task_fn is None and get_tasks_batch_fn is None
        self._clock = clock
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._tasks: dict[tuple[str, str, str], WatchedTask] = {}
        self._store: PermissionStore | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def restore(self, store: PermissionStore, notify_fn: Callable[[str, str, str, str], None],
                *, start_thread: bool = True) -> None:
        with self._lock:
            self._store = store
            with store.connect() as db:
                rows = db.execute("SELECT * FROM cluster_subscriptions").fetchall()
            for row in rows:
                item = WatchedTask(
                    task_type=row["task_type"], name=row["name"], chat_id=row["chat_id"],
                    quota_group=row["quota_group"], notify_fn=notify_fn,
                    started_notified=bool(row["started"]), timeout_seconds=row["timeout_seconds"],
                    submitted_at=self._clock() - max(0, time.time() - row["submitted_at"]),
                )
                self._tasks[item.key] = item
            if start_thread and self._tasks:
                self._start_locked()

    def _start_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="cluster-task-watcher", daemon=True)
            self._thread.start()

    def _save_locked(self, item: WatchedTask) -> None:
        if self._store:
            with self._store.connect() as db:
                db.execute(
                    "INSERT OR REPLACE INTO cluster_subscriptions "
                    "(task_type,name,chat_id,quota_group,started,submitted_at,timeout_seconds) VALUES(?,?,?,?,?,?,?)",
                    (*item.key, item.quota_group, item.started_notified,
                     time.time() - (self._clock() - item.submitted_at), item.timeout_seconds),
                )

    def _remove_locked(self, key: tuple[str, str, str]) -> None:
        if self._store:
            with self._store.connect() as db:
                db.execute("DELETE FROM cluster_subscriptions WHERE task_type=? AND name=? AND chat_id=?", key)
        self._tasks.pop(key, None)

    def watch(
        self,
        *,
        task_type: str,
        name: str,
        chat_id: str,
        quota_group: str,
        notify_fn: Callable[[str, str, str, str], None],
        timeout_seconds: float = DEFAULT_WATCH_TIMEOUT_SECONDS,
        spec_summary: str = "",
        start_thread: bool = True,
    ) -> dict[str, Any]:
        kind = (task_type or "").strip().lower()
        clean_name = (name or "").strip()
        if kind not in ("rjob", "rlaunch") or not clean_name:
            raise ValueError("watch 需要有效的 task_type (rjob/rlaunch) 与任务名。")
        if not chat_id:
            raise ValueError("watch 需要有效的 chat_id。")

        now = self._clock()
        item = WatchedTask(
            task_type=kind,
            name=clean_name,
            chat_id=chat_id,
            quota_group=quota_group,
            notify_fn=notify_fn,
            submitted_at=now,
            timeout_seconds=max(10.0, float(timeout_seconds)),
            spec_summary=spec_summary,
            next_poll_at=now,
        )
        with self._lock:
            self._save_locked(item)
            self._tasks[item.key] = item
            if start_thread:
                self._start_locked()
        self._wake.set()
        return {
            "watching": True,
            "task_type": kind,
            "name": clean_name,
            "poll_interval_seconds": self.poll_interval,
            "running_poll_interval_seconds": self.running_poll_interval,
            "timeout_seconds": item.timeout_seconds,
        }

    def unwatch(self, task_type: str, name: str, *, chat_id: str | None = None) -> bool:
        key = ((task_type or "").strip().lower(), (name or "").strip())
        with self._lock:
            matches = [k for k in self._tasks if k[:2] == key and (chat_id is None or k[2] == chat_id)]
            for k in matches:
                self._remove_locked(k)
            return bool(matches)

    def list_watches(self, *, chat_id: str | None = None) -> list[dict[str, Any]]:
        now = self._clock()
        with self._lock:
            items = [it for it in self._tasks.values() if chat_id is None or it.chat_id == chat_id]
        return [
            {
                "task_type": it.task_type,
                "name": it.name,
                "quota_group": it.quota_group,
                "last_phase": it.last_phase,
                "started_notified": it.started_notified,
                "elapsed_seconds": int(max(0.0, now - it.submitted_at)),
            }
            for it in items
        ]

    def stop(self) -> None:
        self._stop_event.set()
        self._wake.set()

    @staticmethod
    def _safe_notify(item: WatchedTask, title: str, body: str, template: str) -> None:
        try:
            item.notify_fn(item.chat_id, title, body, template)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to send cluster task notification for %s/%s: %s", item.task_type, item.name, exc)

    @staticmethod
    def _format_conditions(detail: dict[str, Any]) -> str:
        parts: list[str] = []
        msg = str(detail.get("message") or "").strip()
        if msg:
            parts.append(msg)
        for cond in detail.get("conditions") or []:
            if not isinstance(cond, dict):
                continue
            c_status = str(cond.get("status") or "")
            c_reason = str(cond.get("reason") or "")
            c_msg = str(cond.get("message") or "")
            if c_status == "False" or c_reason:
                line = f"{cond.get('type', '')}: {c_reason}"
                if c_msg:
                    line += f" — {c_msg}"
                parts.append(line.strip(": "))
        return "\n".join(parts[:3])

    def _fetch_batch(self, due_items: list[WatchedTask]) -> dict[str, dict[str, Any]]:
        pairs = list(dict.fromkeys((it.task_type, it.name) for it in due_items))
        if self._get_tasks_batch_fn is not None:
            return self._get_tasks_batch_fn(pairs)
        if self._use_default_batch:
            return get_tasks_batch(pairs)
        out: dict[str, dict[str, Any]] = {}
        for kind, name in pairs:
            key = f"{kind}:{name}"
            try:
                detail = self._get_task_fn(kind, name, include_logs=False)
                out[key] = {"ok": True, "detail": detail}
            except Exception as exc:  # noqa: BLE001
                out[key] = {"ok": False, "error": str(exc)}
        return out

    def _process_item_result(self, item: WatchedTask, entry: dict[str, Any], *,
                             notify: Callable[[WatchedTask, str, str, str], None]) -> bool:
        """Process one fetched task status. Returns True to keep watching, False to remove."""
        now = self._clock()
        elapsed_s = int(max(0.0, now - item.submitted_at))
        if not entry.get("ok"):
            err_msg = str(entry.get("error") or "unknown error")
            item.consecutive_errors += 1
            if item.consecutive_errors >= 5:
                notify(
                    item,
                    "WorkBuddy · 集群任务监听中断",
                    (
                        f"任务 `{item.name}`（`{item.task_type}` / `{item.quota_group}`）"
                        f"连续 {item.consecutive_errors} 次查询状态失败，已停止自动监听。\n\n"
                        f"- 最近错误：`{err_msg[:300]}`\n"
                        f"- 可随时发 `/job 查下 {item.name}` 手动查看最新状态。"
                    ),
                    "orange",
                )
                return False
            item.next_poll_at = now + (self.running_poll_interval if item.started_notified else self.poll_interval)
            return True

        item.consecutive_errors = 0
        detail = entry.get("detail") or {}

        task = detail.get("task") or {}
        phase_raw = str(task.get("phase") or "Unknown")
        phase = phase_raw.casefold()
        item.last_phase = phase_raw

        node_name = str(task.get("node_name") or "").strip()
        res_line = f"GPU {task.get('gpus', 0)} / CPU {task.get('cpus', 0)} / 内存 {task.get('memory_gib', 0)} GiB"
        if item.spec_summary and task.get("cpus", 0) == 0 and task.get("gpus", 0) == 0:
            res_line = item.spec_summary

        # 1) Transitioned to Running for the first time
        if phase in RUNNING_PHASES and not item.started_notified:
            item.started_notified = True
            lines = [
                f"**{item.name}** 已启动（Running，耗时约 {elapsed_s}s）",
                f"- 类型/配额组：{item.task_type} · {item.quota_group}",
                f"- 资源：{res_line}",
            ]
            if node_name:
                lines.append(f"- 节点：{node_name}")
            lines.append("后台继续关注，若异常退出或完成会再通知。")
            notify(item, "WorkBuddy · 集群任务已启动", "\n".join(lines), "green")
            item.next_poll_at = now + self.running_poll_interval
            return True

        # 2) Failed / Crashed
        if phase in FAILED_PHASES:
            logs_snippet = ""
            if item.task_type == "rjob":
                try:
                    with_logs = self._get_task_fn(item.task_type, item.name, include_logs=True, tail_lines=20)
                    logs_snippet = str(with_logs.get("logs_tail") or "").strip()
                except Exception:  # noqa: BLE001
                    logs_snippet = ""
            cond_text = self._format_conditions(detail)
            lines = [
                f"**{item.name}** 异常退出（{phase_raw}，已运行/等待约 {elapsed_s}s）",
                f"- 类型/配额组：{item.task_type} · {item.quota_group} · {res_line}",
            ]
            if cond_text:
                lines.append(f"- 原因：{cond_text[:300]}")
            if logs_snippet:
                lines.append(f"```\n{logs_snippet[-1000:]}\n```")
            notify(item, "WorkBuddy · 集群任务异常退出", "\n".join(lines), "red")
            return False

        # 3) Succeeded / Completed
        if phase in SUCCESS_PHASES:
            lines = [
                f"**{item.name}** 已正常完成（{phase_raw}，总耗时约 {elapsed_s}s）",
                f"- 类型/配额组：{item.task_type} · {item.quota_group}",
            ]
            notify(item, "WorkBuddy · 集群任务已完成", "\n".join(lines), "blue")
            return False

        # 4) Stopped
        if phase in STOPPED_PHASES:
            lines = [
                f"**{item.name}** 已停止（{phase_raw}）",
                f"- 类型/配额组：{item.task_type} · {item.quota_group}",
            ]
            notify(item, "WorkBuddy · 集群任务已停止", "\n".join(lines), "grey")
            return False

        # 5) Watch timeout reached
        if (now - item.submitted_at) >= item.timeout_seconds:
            if not item.started_notified:
                cond_text = self._format_conditions(detail)
                lines = [
                    f"**{item.name}** 已等待超 {int(item.timeout_seconds // 60)} 分钟，仍处于 {phase_raw}，已暂停自动轮询",
                    f"- 类型/配额组：{item.task_type} · {item.quota_group} · {res_line}",
                ]
                if cond_text:
                    lines.append(f"- 调度信息：{cond_text[:300]}")
                lines.append(f"可随时发 `/job 查下 {item.name}` 查看进展。")
                notify(item, "WorkBuddy · 集群任务仍在排队", "\n".join(lines), "orange")
            return False

        item.next_poll_at = now + (self.running_poll_interval if item.started_notified else self.poll_interval)
        return True

    def poll_once(self) -> int:
        """Poll all due watched tasks in a single batch call. Returns count of remaining watched tasks."""
        now = self._clock()
        with self._lock:
            snapshot = list(self._tasks.values())
        due = [it for it in snapshot if now >= it.next_poll_at]
        if due:
            batches: dict[tuple[str, int, str, str], list[tuple[WatchedTask, str]]] = {}

            def collect(task: WatchedTask, title: str, body: str, color: str) -> None:
                key = (task.chat_id, id(task.notify_fn), title, color)
                batches.setdefault(key, []).append((task, body))

            try:
                batch_results = self._fetch_batch(due)
            except Exception as exc:  # noqa: BLE001
                batch_results = {
                    f"{it.task_type}:{it.name}": {"ok": False, "error": str(exc)} for it in due
                }
            changes = []
            for item in due:
                with self._lock:
                    if self._tasks.get(item.key) is not item:
                        continue
                was_started = item.started_notified
                entry = batch_results.get(
                    f"{item.task_type}:{item.name}",
                    {"ok": False, "error": "批量查询未返回该任务状态"},
                )
                keep = self._process_item_result(item, entry, notify=collect)
                if not keep or was_started != item.started_notified:
                    changes.append((item, keep))
            for (_, _, title, color), notices in batches.items():
                for offset in range(0, len(notices), 4):
                    chunk = notices[offset:offset + 4]
                    label = f"{title}（{len(chunk)} 项）" if len(chunk) > 1 else title
                    self._safe_notify(chunk[0][0], label, "\n\n".join(body for _, body in chunk), color)
            with self._lock:
                for item, keep in changes:
                    if self._tasks.get(item.key) is item:
                        if keep:
                            self._save_locked(item)
                        else:
                            self._remove_locked(item.key)
        with self._lock:
            return len(self._tasks)

    def _next_wait_seconds(self) -> float:
        now = self._clock()
        with self._lock:
            if not self._tasks:
                return 0.0
            soonest = min(it.next_poll_at for it in self._tasks.values())
        return max(0.05, min(self.running_poll_interval, soonest - now))

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake.clear()
            try:
                self.poll_once()
                with self._lock:
                    if not self._tasks:
                        self._thread = None
                        return
                wait_s = self._next_wait_seconds()
            except sqlite3.Error:
                logger.exception("Failed to persist watcher state")
                wait_s = self.poll_interval
            self._wake.wait(timeout=wait_s)


DEFAULT_WATCHER = ClusterTaskWatcher()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cluster rjob/rlaunch helper CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_quota = sub.add_parser("quota", help="Show quota usage for allowed quota groups")
    p_quota.add_argument("--quota-group", default="all")

    p_list = sub.add_parser("list", help="List rjob/rlaunch tasks")
    p_list.add_argument("--quota-group", default="all")
    p_list.add_argument("--task-type", default="all")
    p_list.add_argument("--username", default="mine")
    p_list.add_argument("--include-inactive", action="store_true")
    p_list.add_argument("--limit", type=int, default=50)

    p_get = sub.add_parser("get", help="Inspect a single task")
    p_get.add_argument("--task-type", required=True, choices=["rjob", "rlaunch"])
    p_get.add_argument("--name", required=True)
    p_get.add_argument("--logs", action="store_true")
    p_get.add_argument("--tail", type=int, default=80)

    p_batch = sub.add_parser("get-batch", help="Inspect multiple tasks in one process")
    p_batch.add_argument("--items", required=True, help="Comma-separated list of task_type:name")

    p_low = sub.add_parser("low-util", help="Summarize low GPU-utilization tasks over last N hours")
    p_low.add_argument("--quota-group", default="llmagent_gpu")
    p_low.add_argument("--hours", type=float, default=3.0)
    p_low.add_argument("--threshold", type=float, default=20.0)
    p_low.add_argument("--min-run-hours", type=float, default=None)
    p_low.add_argument("--min-gpus", type=int, default=1)
    p_low.add_argument("--username", default="")
    p_low.add_argument("--limit", type=int, default=10)
    p_low.add_argument("--include-finished", action="store_true")

    p_stop = sub.add_parser("stop", help="Stop a single task")
    p_stop.add_argument("--task-type", required=True, choices=["rjob", "rlaunch"])
    p_stop.add_argument("--name", required=True)
    p_stop.add_argument("--allow-others", action="store_true")

    p_ops = sub.add_parser("operators", help="Inspect ailab-llmagent project/quota-group operators")
    p_ops.add_argument("--user", default="", help="Username, Chinese name, or email to inspect")
    p_ops.add_argument("--quota-group", default="all", help="Quota group name or 'all'")

    p_grant = sub.add_parser("grant-operator", help="Grant ailab-llmagent operator permissions")
    p_grant.add_argument("--username", required=True, help="Exact cluster username(s) or email(s), comma-separated")
    p_grant.add_argument(
        "--quota-groups",
        default="default",
        help="Comma-separated quota groups, 'default' (cpu+cpu_task+gpu), 'none' (project only), or 'all'",
    )
    p_grant.add_argument("--no-project-operator", action="store_true")
    p_grant.add_argument("--dry-run", action="store_true")

    p_revoke = sub.add_parser("revoke-operator", help="Revoke ailab-llmagent operator permissions")
    p_revoke.add_argument("--username", required=True, help="Exact cluster username(s) or email(s), comma-separated")
    p_revoke.add_argument(
        "--quota-groups",
        default="none",
        help="Comma-separated quota groups to remove from, 'all', or 'none'",
    )
    p_revoke.add_argument("--revoke-project-operator", action="store_true")
    p_revoke.add_argument("--dry-run", action="store_true")

    p_sp = sub.add_parser("storage-permissions", help="List manageable GPFS storages or inspect storage permissions")
    p_sp.add_argument("--storage", default="", help="Optional full or partial storage name")
    p_sp.add_argument("--user", default="", help="Optional username, Chinese name, or email")
    p_sp.add_argument("--all-visible", action="store_true", help="Include non-admin visible storages")

    p_gs = sub.add_parser("grant-storage", help="Grant READONLY or READWRITE permission on a GPFS storage")
    p_gs.add_argument("--storage", required=True, help="Full or abbreviated manageable storage name")
    p_gs.add_argument("--username", required=True, help="Exact cluster username(s) or email(s), comma-separated")
    p_gs.add_argument("--mode", required=True, help="READONLY/只读 or READWRITE/读写")
    p_gs.add_argument("--dry-run", action="store_true")

    p_gt = sub.add_parser("gpu-tasks", help="List running/queued GPU tasks for a user or queue")
    p_gt.add_argument("--username", default="all", help="Username, Chinese name, email, 'mine', or 'all'")
    p_gt.add_argument("--state", default="all", help="running, queued, or all")
    p_gt.add_argument("--quota-group", default="llmagent_gpu", help="GPU quota group (default llmagent_gpu)")
    p_gt.add_argument("--task-type", default="all", choices=["all", "rjob", "rlaunch"])
    p_gt.add_argument("--node-name", default="", help="Optional node name substring filter")
    p_gt.add_argument("--include-zero-gpu", action="store_true", help="Include 0-GPU workers in GPU quota group")
    p_gt.add_argument("--include-nodes", action="store_true", help="Populate scheduled node_name for running rjobs")
    p_gt.add_argument("--pinned-only", action="store_true", help="Only list pinned (top-status=set) GPU tasks")
    p_gt.add_argument("--limit", type=int, default=100)

    p_kill = sub.add_parser("kill-gpu-tasks", help="Kill specific or bulk running/queued GPU tasks")
    p_kill.add_argument("--username", default="", help="Target exact cluster username, email, or 'all' (queued only)")
    p_kill.add_argument("--state", default="all", help="running, queued, or all")
    p_kill.add_argument("--task-names", default="", help="Comma-separated exact task names")
    p_kill.add_argument("--name-prefix", default="", help="Optional task name/display_name prefix filter")
    p_kill.add_argument("--node-names", default="", help="Comma-separated node name/suffix filters (strictly GPU tasks on those nodes)")
    p_kill.add_argument("--idle-only", action="store_true", help="Only match non-whitelisted idle GPU tasks")
    p_kill.add_argument("--all-matching", action="store_true")
    p_kill.add_argument("--quota-group", default="llmagent_gpu")
    p_kill.add_argument("--task-type", default="all", choices=["all", "rjob", "rlaunch"])
    p_kill.add_argument("--max-targets", type=int, default=MAX_GPU_TASK_ACTION_TARGETS)
    p_kill.add_argument("--dry-run", action="store_true")

    p_pin = sub.add_parser("pin-gpu-tasks", help="Pin specific or all queued GPU rjob tasks for a user")
    p_pin.add_argument("--username", default="", help="Target exact cluster username or email")
    p_pin.add_argument("--task-names", default="", help="Comma-separated exact queued rjob names")
    p_pin.add_argument("--all-matching", action="store_true")
    p_pin.add_argument("--quota-group", default="llmagent_gpu")
    p_pin.add_argument("--max-targets", type=int, default=MAX_GPU_TASK_ACTION_TARGETS)
    p_pin.add_argument("--dry-run", action="store_true")

    p_diag = sub.add_parser("diagnose-pending", help="Diagnose why queued/pinned GPU tasks have not started")
    p_diag.add_argument("--username", default="all")
    p_diag.add_argument("--task-names", default="")
    p_diag.add_argument("--quota-group", default="llmagent_gpu")
    p_diag.add_argument("--pinned-only", action="store_true")

    p_va = sub.add_parser("verify-approver", help="Verify if a cluster user has manager/ADMIN rights to approve a request")
    p_va.add_argument("--approver", required=True, help="Approver enterprise email or exact cluster username")
    p_va.add_argument("--kind", required=True, choices=["operator", "storage", "pin", "kill"])
    p_va.add_argument("--quota-groups", default="", help="Comma-separated target quota groups (for operator)")
    p_va.add_argument("--storage", default="", help="Target storage name/keyword (for storage)")
    p_va.add_argument("--quota-group", default="llmagent_gpu", help="Target GPU quota group (for pin/kill)")

    p_idle = sub.add_parser("idle-dev-machines", help="List 24h/7d idle running dev machines in a quota group")
    p_idle.add_argument("--quota-group", default="llmagent_cpu", help="Quota group or ns:qg or quota URL")
    p_idle.add_argument("--window-hours", type=int, default=24, help="Primary window: 24 (24h) or 168 (7d)")
    p_idle.add_argument("--cpu-max-threshold", type=float, default=1.0, help="Max CPU%% threshold (default 1.0)")
    p_idle.add_argument("--mem-max-threshold", type=float, default=100.0, help="Optional max Mem%% threshold")
    p_idle.add_argument("--username", default="", help="Optional creator username filter")
    p_idle.add_argument("--limit", type=int, default=50)

    p_stop_dev = sub.add_parser("stop-dev-machines", help="Stop running dev machines (workspaces) in a quota group")
    p_stop_dev.add_argument("--dev-names", default="", help="Comma-separated dev machine names or workspace IDs")
    p_stop_dev.add_argument("--username", default="", help="Optional creator username filter")
    p_stop_dev.add_argument("--quota-group", default="llmagent_cpu", help="Quota group or ns:qg")
    p_stop_dev.add_argument("--dry-run", action="store_true")
    p_stop_dev.add_argument("--max-targets", type=int, default=20)

    sub.add_parser("tenant-users", help="List tenant cluster users (name, display_name, email)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "quota":
            res = get_quota_info(args.quota_group)
        elif args.cmd == "list":
            res = list_tasks(
                quota_group=args.quota_group,
                task_type=args.task_type,
                username=args.username,
                include_inactive=args.include_inactive,
                limit=args.limit,
            )
        elif args.cmd == "get":
            res = get_task(
                args.task_type,
                args.name,
                include_logs=args.logs,
                tail_lines=args.tail,
            )
        elif args.cmd == "get-batch":
            pairs: list[tuple[str, str]] = []
            for part in (args.items or "").split(","):
                part = part.strip()
                if ":" in part:
                    k, n = part.split(":", 1)
                    pairs.append((k, n))
            res = {"ok": True, "results": get_tasks_batch(pairs)}
        elif args.cmd == "low-util":
            res = get_low_gpu_util_tasks(
                quota_group=args.quota_group,
                hours=args.hours,
                util_threshold=args.threshold,
                min_run_hours=args.min_run_hours,
                active_only=not args.include_finished,
                min_gpus=args.min_gpus,
                username=args.username,
                limit=args.limit,
            )
        elif args.cmd == "stop":
            res = stop_task(args.task_type, args.name, allow_others=args.allow_others)
        elif args.cmd == "operators":
            res = get_operator_permissions(user_query=args.user, quota_group=args.quota_group)
        elif args.cmd == "grant-operator":
            res = grant_operator_permissions(
                args.username,
                include_project_operator=not args.no_project_operator,
                quota_groups=args.quota_groups,
                dry_run=args.dry_run,
            )
        elif args.cmd == "revoke-operator":
            res = revoke_operator_permissions(
                args.username,
                revoke_project_operator=args.revoke_project_operator,
                quota_groups=args.quota_groups,
                dry_run=args.dry_run,
            )
        elif args.cmd == "storage-permissions":
            res = get_storage_permissions(
                storage_query=args.storage,
                user_query=args.user,
                manageable_only=not args.all_visible,
            )
        elif args.cmd == "grant-storage":
            res = grant_storage_permission(
                storage=args.storage,
                username=args.username,
                mode=args.mode,
                dry_run=args.dry_run,
            )
        elif args.cmd == "gpu-tasks":
            res = list_gpu_tasks(
                username=args.username,
                state=args.state,
                quota_group=args.quota_group,
                task_type=args.task_type,
                node_name=args.node_name,
                include_zero_gpu=args.include_zero_gpu,
                include_nodes=args.include_nodes,
                pinned_only=args.pinned_only,
                limit=args.limit,
            )
        elif args.cmd == "kill-gpu-tasks":
            res = kill_gpu_tasks(
                username=args.username,
                state=args.state,
                task_names=args.task_names or None,
                name_prefix=args.name_prefix,
                node_names=args.node_names or None,
                idle_only=args.idle_only,
                all_matching=args.all_matching,
                quota_group=args.quota_group,
                task_type=args.task_type,
                dry_run=args.dry_run,
                max_targets=args.max_targets,
            )
        elif args.cmd == "pin-gpu-tasks":
            res = pin_gpu_tasks(
                username=args.username,
                task_names=args.task_names or None,
                all_matching=args.all_matching,
                quota_group=args.quota_group,
                dry_run=args.dry_run,
                max_targets=args.max_targets,
            )
        elif args.cmd == "diagnose-pending":
            res = diagnose_pending_gpu_tasks(
                task_names=args.task_names or None,
                username=args.username,
                quota_group=args.quota_group,
                pinned_only=args.pinned_only,
            )
        elif args.cmd == "verify-approver":
            res = verify_cluster_user_can_approve(
                approver_identifier=args.approver,
                kind=args.kind,
                quota_groups=[x.strip() for x in args.quota_groups.split(",") if x.strip()] or None,
                storage_query=args.storage,
                quota_group=args.quota_group,
            )
        elif args.cmd == "idle-dev-machines":
            res = get_idle_dev_machines(
                quota_group=args.quota_group,
                window_hours=args.window_hours,
                cpu_max_threshold=args.cpu_max_threshold,
                mem_max_threshold=args.mem_max_threshold,
                username=args.username,
                limit=args.limit,
            )
        elif args.cmd == "stop-dev-machines":
            res = stop_dev_machines(
                dev_names=args.dev_names or None,
                username=args.username,
                quota_group=args.quota_group,
                dry_run=args.dry_run,
                max_targets=args.max_targets,
            )
        elif args.cmd == "tenant-users":
            res = {"ok": True, "users": list_tenant_users()}
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1

    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
