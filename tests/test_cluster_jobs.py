"""Unit tests for cluster_jobs tool, cluster agent config, and routing."""

from __future__ import annotations

import os
import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

BRIDGE_DIR = Path(__file__).resolve().parent.parent
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from agents.registry import load_agents
from agents.router import route_message
from tools import cluster_jobs


class _FakeApiClient:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def call_api(self, path, method, query_params=None, **_kwargs):
        return ({"data": {"data": self._rows}}, 200, {})


class _FakeApi:
    def __init__(self, quota_rows: list[dict], custom_objects: dict[tuple[str, str], list[dict]]) -> None:
        self.api_client = _FakeApiClient(quota_rows)
        self._custom_objects = custom_objects

    def list_namespaced_custom_object(self, group, version, namespace, plural, label_selector="", **_kwargs):
        items = self._custom_objects.get((group, plural), [])
        if label_selector:
            for part in label_selector.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    items = [
                        it for it in items
                        if ((it.get("metadata") or {}).get("labels") or {}).get(k) == v
                    ]
        return {"items": items, "metadata": {}}

    def get_namespaced_custom_object(self, group, version, namespace, plural, name, **_kwargs):
        for it in self._custom_objects.get((group, plural), []):
            if (it.get("metadata") or {}).get("name") == name:
                return it
        raise RuntimeError(f"Not found: {name}")


class _FakeRJobClient:
    def __init__(self, quota_rows: list[dict], custom_objects: dict[tuple[str, str], list[dict]]) -> None:
        self.api = _FakeApi(quota_rows, custom_objects)
        self.stopped: list[str] = []

    def stop(self, name: str) -> str:
        self.stopped.append(name)
        return f"stopped {name}"


class ClusterJobsTests(unittest.TestCase):
    def test_target_normalization_and_whitelist(self) -> None:
        gpu = cluster_jobs.normalize_quota_group("ailab-llmagent:llmagent_gpu")
        self.assertEqual(gpu["quota_group"], "llmagent_gpu")
        self.assertEqual(gpu["private_machine"], "group")

        cpu = cluster_jobs.normalize_quota_group("llmagent_cpu_task")
        self.assertEqual(cpu["quota_group"], "llmagent_cpu_task")
        self.assertIsNone(cpu["private_machine"])
        self.assertFalse(cpu["allow_rdma"])

        with self.assertRaises(ValueError):
            cluster_jobs.normalize_quota_group("other-ns:other_gpu")

    def test_build_rjob_gpu_command(self) -> None:
        with mock.patch.dict(os.environ, {"BRAIN_USERNAME": "admin_user"}):
            argv, meta = cluster_jobs.build_rjob_command(
                quota_group="ailab-llmagent:llmagent_gpu",
                command="python3 train.py",
                name="exp-demo-1",
                gpu=2,
                cpu=32,
                memory_mb=400000,
                replicas=2,
                priority=7,
                enable_sshd=True,
                rdma=True,
            )
        self.assertEqual(meta["job_name"], "exp-demo-1")
        self.assertIn("--charged-group=llmagent_gpu", argv)
        self.assertIn("--private-machine=group", argv)
        self.assertIn("--namespace=ailab-llmagent", argv)
        self.assertIn("--gpu=2", argv)
        self.assertIn("--cpu=32", argv)
        self.assertIn("--memory=400000", argv)
        self.assertIn("--priority=7", argv)
        self.assertIn("--enable-sshd", argv)
        self.assertIn("DISTRIBUTED_JOB=true", argv)
        self.assertIn("rdma/mlnx_shared=8", argv)
        self.assertIn("--mount=gpfs://gpfs1/admin_user:/mnt/shared-storage-user/admin_user", argv)

    def test_build_rjob_cpu_task_forbids_gpu_private_machine_and_rdma(self) -> None:
        with mock.patch.dict(os.environ, {"BRAIN_USERNAME": "admin_user"}):
            argv, meta = cluster_jobs.build_rjob_command(
                quota_group="llmagent_cpu_task",
                command="bash run.sh",
                name="cpu-eval-1",
                cpu=16,
                memory_mb=32000,
            )
        self.assertEqual(meta["gpu"], 0)
        self.assertIn("--charged-group=llmagent_cpu_task", argv)
        self.assertNotIn("--private-machine=group", argv)
        self.assertNotIn("--custom-resources", argv)

        with self.assertRaises(ValueError):
            cluster_jobs.build_rjob_command(
                quota_group="llmagent_cpu_task",
                command="bash run.sh",
                gpu=1,
            )
        with self.assertRaises(ValueError):
            cluster_jobs.build_rjob_command(
                quota_group="llmagent_cpu_task",
                command="bash run.sh",
                rdma=True,
            )

    def test_build_rlaunch_detached_and_guards(self) -> None:
        with mock.patch.dict(os.environ, {"BRAIN_USERNAME": "admin_user"}):
            argv_gpu, meta_gpu = cluster_jobs.build_rlaunch_command(
                quota_group="llmagent_gpu",
                gpu=1,
                cpu=16,
                memory_mb=160000,
                command="sleep 3600",
            )
        self.assertIn("--charged-group=llmagent_gpu", argv_gpu)
        self.assertIn("--private-machine=group", argv_gpu)
        self.assertIn("-d", argv_gpu)
        self.assertIn("--enable-sshd", argv_gpu)
        self.assertFalse(any(a.startswith("--image=") for a in argv_gpu))
        self.assertEqual(meta_gpu["image"], "(继承当前开发机环境)")

        with mock.patch.dict(os.environ, {"BRAIN_USERNAME": "admin_user"}):
            argv_cpu, _ = cluster_jobs.build_rlaunch_command(
                quota_group="llmagent_cpu_task",
                cpu=8,
                memory_mb=16000,
            )
        self.assertIn("--charged-group=llmagent_cpu_task", argv_cpu)
        self.assertNotIn("--private-machine=group", argv_cpu)

        with self.assertRaises(ValueError):
            cluster_jobs.build_rlaunch_command(
                quota_group="llmagent_gpu",
                replicas=2,
            )

    def test_quota_and_list_and_stop_ownership_guard(self) -> None:
        quota_rows = [
            {
                "quotagroup": {
                    "name": "llmagent_gpu",
                    "totalQuota": {"gpu": "408", "cpu": "9792", "memory": str(100 * 1024**3)},
                    "usedQuota": {"gpu": "400", "cpu": "6000", "memory": str(60 * 1024**3)},
                }
            },
            {
                "quotagroup": {
                    "name": "llmagent_cpu_task",
                    "totalQuota": {"gpu": "0", "cpu": "1024", "memory": str(4096 * 1024**3)},
                    "usedQuota": {"gpu": "0", "cpu": "400", "memory": str(1024 * 1024**3)},
                }
            },
        ]
        custom_objects = {
            ("rjob.brainpp.cn", "rjobs"): [
                {
                    "metadata": {
                        "name": "my-train-job",
                        "namespace": "ailab-llmagent",
                        "creationTimestamp": "2026-12-07T04:00:00Z",
                        "labels": {
                            "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                            "kubebrain.brainpp.cn/creator": "admin_user",
                        },
                        "annotations": {"volcano.brainpp.cn/priority": "5"},
                    },
                    "spec": {
                        "taskSpecs": {
                            "worker": {
                                "replicas": 1,
                                "template": {
                                    "spec": {
                                        "containers": [
                                            {"resources": {"limits": {"nvidia.com/gpu": "2", "cpu": "32", "memory": "200Gi"}}}
                                        ]
                                    }
                                },
                            }
                        }
                    },
                    "status": {"phase": "Running"},
                },
                {
                    "metadata": {
                        "name": "other-user-job",
                        "namespace": "ailab-llmagent",
                        "creationTimestamp": "2026-12-07T03:00:00Z",
                        "labels": {
                            "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                            "kubebrain.brainpp.cn/creator": "alice",
                        },
                    },
                    "spec": {},
                    "status": {"phase": "Running"},
                },
            ],
            ("workspace.brainpp.cn", "processes"): [
                {
                    "metadata": {
                        "name": "ws-abc-worker-123",
                        "namespace": "ailab-llmagent",
                        "creationTimestamp": "2026-12-07T04:10:00Z",
                        "labels": {
                            "quotagroup.brainpp.cn/quotagroup": "llmagent_cpu_task",
                            "kubebrain.brainpp.cn/creator": "admin_user",
                            "kubebrain.brainpp.cn/resourcetype": "worker",
                        },
                    },
                    "spec": {
                        "containers": [
                            {"resources": {"limits": {"cpu": "8", "memory": "16Gi"}}}
                        ]
                    },
                    "status": {"phase": "Running", "nodeName": "cpu-node-01"},
                }
            ],
        }
        fake_client = _FakeRJobClient(quota_rows, custom_objects)

        with mock.patch.dict(os.environ, {"BRAIN_USERNAME": "admin_user"}):
            q = cluster_jobs.get_quota_info("all", client=fake_client)
            self.assertEqual(len(q["quota_groups"]), 2)
            self.assertEqual(q["quota_groups"][0]["free_gpus"], 8)
            self.assertEqual(q["quota_groups"][1]["free_cpus"], 624)

            mine = cluster_jobs.list_tasks("all", "all", "mine", client=fake_client)
            self.assertEqual(mine["total"], 2)
            names = {t["name"] for t in mine["tasks"]}
            self.assertEqual(names, {"my-train-job", "ws-abc-worker-123"})

            everyone = cluster_jobs.list_tasks("llmagent_gpu", "rjob", "all", client=fake_client)
            self.assertEqual(everyone["total"], 2)

            with self.assertRaises(PermissionError):
                cluster_jobs.stop_task("rjob", "other-user-job", client=fake_client)

            stopped = cluster_jobs.stop_task("rjob", "my-train-job", client=fake_client)
            self.assertTrue(stopped["ok"])
            self.assertEqual(fake_client.stopped, ["my-train-job"])

    def test_agent_registry_and_routing(self) -> None:
        registry = load_agents(BRIDGE_DIR / "agents")
        cluster_agent = registry.get("cluster")
        self.assertIsNotNone(cluster_agent)
        assert cluster_agent is not None
        self.assertEqual(cluster_agent.access, "member")
        self.assertEqual(cluster_agent.toolset, "cluster")

        r1 = route_message("/rjob 帮我起一个 1 卡任务", registry, llm_classifier=lambda *_: None)
        self.assertEqual(r1.agent.id if r1.agent else "", "cluster")

        r2 = route_message("帮我在集群起一个任务", registry, llm_classifier=lambda *_: None)
        self.assertEqual(r2.agent.id if r2.agent else "", "cluster")

        r3 = route_message("看看 llmagent_gpu 上我有哪些 rlaunch 任务", registry, llm_classifier=lambda *_: None)
        self.assertEqual(r3.agent.id if r3.agent else "", "cluster")

    def test_async_watcher_notifies_running_then_failed_with_logs(self) -> None:
        notifications: list[tuple[str, str, str, str]] = []
        now = [100.0]
        states = [
            {"task": {"phase": "Pending", "gpus": 1, "cpus": 16, "memory_gib": 200.0, "node_name": ""}, "conditions": []},
            {"task": {"phase": "Running", "gpus": 1, "cpus": 16, "memory_gib": 200.0, "node_name": "gpu-node-01"}, "conditions": []},
            {"task": {"phase": "Running", "gpus": 1, "cpus": 16, "memory_gib": 200.0, "node_name": "gpu-node-01"}, "conditions": []},
            {
                "task": {"phase": "Failed", "gpus": 1, "cpus": 16, "memory_gib": 200.0, "node_name": "gpu-node-01"},
                "conditions": [{"type": "PodReady", "status": "False", "reason": "OOMKilled", "message": "exit 137"}],
            },
        ]
        idx = [0]

        def fake_get_task(task_type: str, name: str, *, include_logs: bool = False, tail_lines: int = 80):
            if include_logs:
                return {"task": states[-1]["task"], "logs_tail": "CUDA out of memory"}
            cur = states[min(idx[0], len(states) - 1)]
            idx[0] += 1
            return cur

        watcher = cluster_jobs.ClusterTaskWatcher(
            poll_interval=0.05,
            running_poll_interval=20.0,
            get_task_fn=fake_get_task,
            clock=lambda: now[0],
        )
        watcher.watch(
            task_type="rjob",
            name="exp-async-1",
            chat_id="oc_test_chat",
            quota_group="llmagent_gpu",
            notify_fn=lambda cid, title, body, tpl: notifications.append((cid, title, body, tpl)),
            timeout_seconds=600,
            start_thread=False,
        )

        # Poll 1: Pending -> no notification, stays watched
        self.assertEqual(watcher.poll_once(), 1)
        self.assertEqual(len(notifications), 0)

        # Poll 2: Running -> green "started" notification, keeps watching for crash
        now[0] = 130.0
        self.assertEqual(watcher.poll_once(), 1)
        self.assertEqual(len(notifications), 1)
        self.assertEqual(notifications[0][3], "green")
        self.assertIn("Running", notifications[0][2])
        self.assertIn("gpu-node-01", notifications[0][2])

        # Poll 3: still Running -> no duplicate notification
        now[0] = 160.0
        self.assertEqual(watcher.poll_once(), 1)
        self.assertEqual(len(notifications), 1)

        # Poll 4: Failed -> red notification with logs & reason, removed from watch list
        now[0] = 200.0
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(notifications), 2)
        self.assertEqual(notifications[1][3], "red")
        self.assertIn("OOMKilled", notifications[1][2])
        self.assertIn("CUDA out of memory", notifications[1][2])

    def test_async_watcher_timeout_while_pending_notifies_orange(self) -> None:
        notifications: list[tuple[str, str, str, str]] = []
        now = [0.0]

        def fake_get_task(task_type: str, name: str, *, include_logs: bool = False, tail_lines: int = 80):
            return {
                "task": {"phase": "Pending", "gpus": 8, "cpus": 128, "memory_gib": 1600.0, "node_name": ""},
                "conditions": [{"type": "PodScheduled", "status": "False", "reason": "Unschedulable", "message": "insufficient GPU"}],
            }

        watcher = cluster_jobs.ClusterTaskWatcher(
            poll_interval=0.05,
            running_poll_interval=20.0,
            get_task_fn=fake_get_task,
            clock=lambda: now[0],
        )
        watcher.watch(
            task_type="rlaunch",
            name="ws-test-worker-1",
            chat_id="oc_test_chat",
            quota_group="llmagent_gpu",
            notify_fn=lambda cid, title, body, tpl: notifications.append((cid, title, body, tpl)),
            timeout_seconds=120,
            start_thread=False,
        )
        now[0] = 125.0
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(notifications), 1)
        self.assertEqual(notifications[0][3], "orange")
        self.assertIn("Unschedulable", notifications[0][2])

    def test_async_watcher_batch_polling_and_running_backoff(self) -> None:
        notifications: list[tuple[str, str, str, str]] = []
        now = [100.0]
        batch_calls: list[list[tuple[str, str]]] = []

        def fake_batch(pairs: list[tuple[str, str]]):
            batch_calls.append(list(pairs))
            out = {}
            for kind, name in pairs:
                if name == "job-fast":
                    out[f"{kind}:{name}"] = {
                        "ok": True,
                        "detail": {"task": {"phase": "Running", "gpus": 1, "cpus": 16, "memory_gib": 200.0, "node_name": "n1"}, "conditions": []},
                    }
                else:
                    out[f"{kind}:{name}"] = {
                        "ok": True,
                        "detail": {"task": {"phase": "Pending", "gpus": 0, "cpus": 8, "memory_gib": 16.0, "node_name": ""}, "conditions": []},
                    }
            return out

        watcher = cluster_jobs.ClusterTaskWatcher(
            poll_interval=20.0,
            running_poll_interval=60.0,
            get_tasks_batch_fn=fake_batch,
            clock=lambda: now[0],
        )
        watcher.watch(
            task_type="rjob",
            name="job-fast",
            chat_id="oc_chat",
            quota_group="llmagent_gpu",
            notify_fn=lambda cid, t, b, tpl: notifications.append((cid, t, b, tpl)),
            start_thread=False,
        )
        watcher.watch(
            task_type="rlaunch",
            name="worker-slow",
            chat_id="oc_chat",
            quota_group="llmagent_cpu_task",
            notify_fn=lambda cid, t, b, tpl: notifications.append((cid, t, b, tpl)),
            start_thread=False,
        )

        # t=100: both due -> fetched together in ONE batch call
        self.assertEqual(watcher.poll_once(), 2)
        self.assertEqual(len(batch_calls), 1)
        self.assertEqual(set(batch_calls[0]), {("rjob", "job-fast"), ("rlaunch", "worker-slow")})
        self.assertEqual(len(notifications), 1)  # job-fast entered Running

        # t=120 (+20s): only Pending worker-slow is due; Running job-fast backed off to +60s
        now[0] = 120.0
        self.assertEqual(watcher.poll_once(), 2)
        self.assertEqual(len(batch_calls), 2)
        self.assertEqual(batch_calls[1], [("rlaunch", "worker-slow")])

        # t=160 (+60s since t=100): both due again -> fetched in ONE batch call
        now[0] = 160.0
        self.assertEqual(watcher.poll_once(), 2)
        self.assertEqual(len(batch_calls), 3)
        self.assertEqual(set(batch_calls[2]), {("rjob", "job-fast"), ("rlaunch", "worker-slow")})

    def test_low_gpu_util_tasks_aggregation_and_autoolchain_owner_resolution(self) -> None:
        class _FakePromApiClient:
            def call_api(self, path, method, query_params=None, **_kwargs):
                params = dict(query_params or [])
                if "/quotagroups" in path:
                    return (
                        {
                            "data": {
                                "data": [
                                    {
                                        "quotagroup": {
                                            "name": "llmagent_gpu",
                                            "totalQuota": {"gpu": "408", "cpu": "9792", "memory": "100Gi"},
                                            "usedQuota": {"gpu": "100", "cpu": "1000", "memory": "50Gi"},
                                        },
                                        "subjects": [
                                            {"type": "user", "name": "wangguoqiang"},
                                            {"type": "user", "name": "zhangsan"},
                                        ],
                                    }
                                ]
                            }
                        },
                        200,
                        {},
                    )
                q = str(params.get("query") or "")
                if "offset " in q and "DCGM_FI_DEV_GPU_TEMP" in q:
                    # Only wangguoqiang, zhangsan, and lisi have been running >= 6h; young-job just started!
                    return (
                        {
                            "data": {
                                "result": [
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w0"}, "value": [0, "4"]},
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w1"}, "value": [0, "4"]},
                                    {"metric": {"exported_pod": "ws-zhangsan-worker-1"}, "value": [0, "2"]},
                                    {"metric": {"exported_pod": "busy-train-0"}, "value": [0, "8"]},
                                ]
                            }
                        },
                        200,
                        {},
                    )
                if "DCGM_FI_DEV_GPU_TEMP" in q:
                    return (
                        {
                            "data": {
                                "result": [
                                    {
                                        "metric": {
                                            "exported_pod": "deploy-api--wangguoqiang-1001-w0",
                                            "creator": "autoolchain",
                                            "job_workload": "deploy-api--wangguoqiang-1001",
                                            "kind": "rjob",
                                        },
                                        "value": [0, "4"],
                                    },
                                    {
                                        "metric": {
                                            "exported_pod": "deploy-api--wangguoqiang-1001-w1",
                                            "creator": "autoolchain",
                                            "job_workload": "deploy-api--wangguoqiang-1001",
                                            "kind": "rjob",
                                        },
                                        "value": [0, "4"],
                                    },
                                    {
                                        "metric": {
                                            "exported_pod": "ws-zhangsan-worker-1",
                                            "creator": "zhangsan",
                                            "job_workload": "zhangsan-debug",
                                            "kind": "rlaunch",
                                        },
                                        "value": [0, "2"],
                                    },
                                    {
                                        "metric": {
                                            "exported_pod": "young-job-0",
                                            "creator": "zhangsan",
                                            "job_workload": "young-job-just-started",
                                            "kind": "rjob",
                                        },
                                        "value": [0, "8"],
                                    },
                                    {
                                        "metric": {
                                            "exported_pod": "busy-train-0",
                                            "creator": "lisi",
                                            "job_workload": "busy-train",
                                            "kind": "rjob",
                                        },
                                        "value": [0, "8"],
                                    },
                                ]
                            }
                        },
                        200,
                        {},
                    )
                if "DCGM_FI_DEV_GPU_UTIL" in q:
                    return (
                        {
                            "data": {
                                "result": [
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w0"}, "value": [0, "2.0"]},
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w1"}, "value": [0, "6.0"]},
                                    {"metric": {"exported_pod": "ws-zhangsan-worker-1"}, "value": [0, "0.5"]},
                                    {"metric": {"exported_pod": "young-job-0"}, "value": [0, "0.0"]},
                                    {"metric": {"exported_pod": "busy-train-0"}, "value": [0, "88.0"]},
                                ]
                            }
                        },
                        200,
                        {},
                    )
                if "DCGM_FI_DEV_POWER_USAGE" in q:
                    return (
                        {
                            "data": {
                                "result": [
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w0"}, "value": [0, "80.0"]},
                                    {"metric": {"exported_pod": "deploy-api--wangguoqiang-1001-w1"}, "value": [0, "90.0"]},
                                    {"metric": {"exported_pod": "ws-zhangsan-worker-1"}, "value": [0, "65.0"]},
                                    {"metric": {"exported_pod": "young-job-0"}, "value": [0, "70.0"]},
                                    {"metric": {"exported_pod": "busy-train-0"}, "value": [0, "550.0"]},
                                ]
                            }
                        },
                        200,
                        {},
                    )
                return ({"data": {"result": []}}, 200, {})

        fake_client = mock.Mock()
        fake_client.api.api_client = _FakePromApiClient()

        res = cluster_jobs.get_low_gpu_util_tasks(
            quota_group="ailab-llmagent:llmagent_gpu",
            hours=6,
            util_threshold=20,
            client=fake_client,
        )
        self.assertEqual(res["scanned_tasks"], 4)
        self.assertEqual(res["scanned_gpus"], 26)
        self.assertEqual(res["eligible_tasks"], 3)
        self.assertEqual(res["skipped_young_tasks"], 1)
        self.assertEqual(res["skipped_young_gpus"], 8)
        self.assertEqual(res["low_util_task_count"], 2)
        self.assertEqual(res["low_util_gpus"], 10)
        self.assertNotIn("young-job-just-started", [t["task_name"] for t in res["tasks"]])
        # Sorted by gpus desc: wangguoqiang (8 GPUs, avg 4.0%) first, then zhangsan (2 GPUs, 0.5%)
        self.assertEqual(res["tasks"][0]["username"], "wangguoqiang")
        self.assertEqual(res["tasks"][0]["gpus"], 8)
        self.assertEqual(res["tasks"][0]["avg_gpu_util_pct"], 4.0)
        self.assertEqual(res["tasks"][0]["avg_power_watts"], 85.0)
        self.assertEqual(res["tasks"][1]["username"], "zhangsan")
        self.assertEqual(res["tasks"][1]["source"], "rlaunch")
        self.assertEqual(res["by_user"][0]["username"], "wangguoqiang")
        self.assertEqual(res["by_user"][0]["total_gpus"], 8)
        self.assertEqual(res["by_user"][0]["overall_avg_gpu_util_pct"], 4.0)
        self.assertEqual(res["by_user"][0]["overall_avg_power_watts"], 85.0)
        self.assertEqual(res["by_user"][0]["low_util_gpus"], 8)
        self.assertEqual(res["by_user"][0]["low_util_avg_gpu_util_pct"], 4.0)
        self.assertTrue(res["compact_groups"])
        self.assertEqual(res["compact_groups"][0]["gpus"], 8)

        with self.assertRaises(ValueError):
            cluster_jobs.get_low_gpu_util_tasks(quota_group="llmagent_cpu_task", client=fake_client)

        registry = load_agents(BRIDGE_DIR / "agents")
        routed = route_message(
            "统计一下 ailab-llmagent:llmagent_gpu 6小时内利用率低的任务",
            registry,
            llm_classifier=lambda *_: None,
        )
        self.assertEqual(routed.agent.id if routed.agent else "", "cluster")

    def test_operator_permissions_inspect_grant_revoke_and_safety_guards(self) -> None:
        class _StatefulIamQuotaApiClient:
            def __init__(self, *, caller_is_manager: bool = True) -> None:
                self.caller_is_manager = caller_is_manager
                self.calls: list[tuple[str, str, dict | None]] = []
                self.buckets_created: list[str] = []
                self.tenant_users = [
                    {
                        "id": "uid-admin",
                        "name": "admin_user",
                        "display_name": "Admin User admin_user",
                        "email": "admin_user@example.com",
                        "status": "approved",
                    },
                    {
                        "id": "uid-bob",
                        "name": "bob",
                        "display_name": "Bob bob",
                        "email": "bob@example.com",
                        "status": "approved",
                    },
                    {
                        "id": "uid-zhangsan-1",
                        "name": "zhangsan",
                        "display_name": "张三 zhangsan",
                        "email": "zhangsan@example.com",
                        "status": "approved",
                    },
                    {
                        "id": "uid-zhangsan-p",
                        "name": "zhangsan-p",
                        "display_name": "张三 zhangsan.p",
                        "email": "zhangsan.p@example.com",
                        "status": "approved",
                    },
                ]
                self.bindings: list[dict] = [
                    {
                        "id": "ailab:ailab-llmagent:ailab:ailab-llmagent:project-ailab-llmagent-manager:user:uid-admin",
                        "scope": "/ailab/ailab-llmagent/",
                        "group_id": "ailab:ailab-llmagent:project-ailab-llmagent-manager",
                        "user_id": "uid-admin",
                        "subject_type": "user",
                        "subject_id": "uid-admin",
                    },
                ]
                self.quotagroups: dict[str, dict] = {
                    "llmagent_cpu": self._make_qg("llmagent_cpu", cpu="631", gpu="0", mem_gib=1292),
                    "llmagent_cpu_task": self._make_qg("llmagent_cpu_task", cpu="1024", gpu="0", mem_gib=4096),
                    "llmagent_gpu": self._make_qg("llmagent_gpu", cpu="9792", gpu="408", mem_gib=51200),
                    "rl_gpu": self._make_qg("rl_gpu", cpu="1024", gpu="64", mem_gib=8192),
                    "systemquotagroup": self._make_qg("systemquotagroup", cpu="0", gpu="0", mem_gib=0, with_group_acc=False),
                }

            def _make_qg(
                self,
                name: str,
                *,
                cpu: str,
                gpu: str,
                mem_gib: int,
                with_group_acc: bool = True,
            ) -> dict:
                subjects = [
                    {
                        "subjectType": "user",
                        "subjectName": "admin_user",
                        "subjectID": "uid-admin",
                        "role": "manager",
                    }
                ]
                if with_group_acc:
                    gacc = f"group-ailab-llmagent-{name.replace('_', '-')}"
                    subjects.append(
                        {
                            "subjectType": "user",
                            "subjectName": gacc,
                            "subjectID": gacc,
                            "role": "group-account",
                        }
                    )
                return {
                    "quotagroup": {
                        "id": f"ailab:ailab-llmagent:{name}",
                        "name": name,
                        "projectName": "ailab-llmagent",
                        "site": "h",
                        "totalQuota": {
                            "cpu": cpu,
                            "gpu": gpu,
                            "memory": str(mem_gib * (1024**3)),
                            "ephemeral-storage": "0",
                            "storage@hdd": str(100 * (1024**3)),
                            "storage@ssd": "0",
                            "oss": "0",
                        },
                        "usedQuota": {"cpu": "0", "gpu": "0", "memory": "0"},
                    },
                    "subjects": subjects,
                }

            def call_api(self, path, method, header_params=None, query_params=None, body=None, **_kwargs):
                self.calls.append((method, path, body))
                qmap = dict(query_params or [])

                if method == "GET" and path == "/kapi/auth/userinfo":
                    groups = (
                        ["ailab:ailab-llmagent:project-ailab-llmagent-manager"]
                        if self.caller_is_manager
                        else ["ailab:ailab-llmagent:project-ailab-llmagent-operator"]
                    )
                    return (
                        {
                            "sub": "uid-admin",
                            "name": "admin_user",
                            "preferred_username": "Admin User admin_user",
                            "groups": groups,
                        },
                        200,
                        {},
                    )

                if method == "GET" and path.endswith("/tenants_subjects"):
                    return ({"status": "Success", "code": 200, "data": {"users": self.tenant_users}}, 200, {})

                if method == "GET" and path == "/kapi/auth/groupbindings":
                    gid = qmap.get("group_id", "")
                    matched = [b for b in self.bindings if b["group_id"] == gid]
                    return ({"result": matched}, 200, {})

                if method == "GET" and path == "/kapi/auth/userbindings":
                    uid = qmap.get("user_id", "")
                    matched = [b for b in self.bindings if b["user_id"] == uid]
                    return ({"result": matched}, 200, {})

                if method == "POST" and path == "/kapi/bucketadm.kubebrain.io/bucketadm/fs/user-bucket":
                    bname = ((body or {}).get("bucket_request") or {}).get("bucket", "")
                    self.buckets_created.append(bname)
                    return ({"status": "Success"}, 200, {})

                if method == "POST" and path == "/capis/auth.brainpp.cn/v1alpha1/groupbindings":
                    uid = ((body or {}).get("subject") or {}).get("id", "")
                    gid = (body or {}).get("group_id", "")
                    bid = f"ailab:ailab-llmagent:{gid}:user:{uid}"
                    if not any(b["id"] == bid for b in self.bindings):
                        self.bindings.append(
                            {
                                "id": bid,
                                "scope": "/ailab/ailab-llmagent/",
                                "group_id": gid,
                                "user_id": uid,
                                "subject_type": "user",
                                "subject_id": uid,
                            }
                        )
                    return ({"result": {"id": bid}}, 200, {})

                if method == "DELETE" and path.startswith("/capis/auth.brainpp.cn/v1alpha1/userbindings/"):
                    bid = path.rsplit("/", 1)[-1]
                    self.bindings = [b for b in self.bindings if b["id"] != bid]
                    return ("", 204, {})

                if method == "GET" and path == "/kapis/quota.brainpp.cn/v1alpha1/tenants/ailab/projects/ailab-llmagent/quotagroups":
                    rows = []
                    for qg_data in self.quotagroups.values():
                        rows.append(
                            {
                                "quotagroup": qg_data["quotagroup"],
                                "subjects": [
                                    {"type": "user", "name": s["subjectName"]}
                                    for s in qg_data["subjects"]
                                ],
                            }
                        )
                    return ({"status": "Success", "code": 200, "data": {"data": rows}}, 200, {})

                qg_detail_prefix = "/kapis/quota.brainpp.cn/v1alpha1/tenants/ailab/projects/ailab-llmagent/quotagroups/ailab:ailab-llmagent:"
                if method == "GET" and path.startswith(qg_detail_prefix):
                    qg_name = path[len(qg_detail_prefix) :]
                    return ({"status": "Success", "code": 200, "data": self.quotagroups[qg_name]}, 200, {})

                qg_edit_prefix = "/capis/hierarchy.brainpp.cn/v1alpha1/tenants/ailab/projects/ailab-llmagent/quotagroups/ailab:ailab-llmagent:"
                if method == "PUT" and path.startswith(qg_edit_prefix) and path.endswith("/users"):
                    qg_name = path[len(qg_edit_prefix) : -len("/users")]
                    uid = ((body or {}).get("subject") or {}).get("id", "")
                    self.quotagroups[qg_name]["subjects"] = [
                        s for s in self.quotagroups[qg_name]["subjects"] if s["subjectID"] != uid
                    ]
                    return ({"status": "Success"}, 200, {})

                if method == "PUT" and path.startswith(qg_edit_prefix):
                    qg_name = path[len(qg_edit_prefix) :]
                    assert body.get("option") == "user"
                    # Verify memory & storage@hdd were converted to integer GiB
                    assert body["quota"]["memory"] == int(
                        int(self.quotagroups[qg_name]["quotagroup"]["totalQuota"]["memory"]) // (1024**3)
                    )
                    assert body["quota"]["storage@hdd"] == 100
                    uid_to_name = {u["id"]: u["name"] for u in self.tenant_users}
                    new_subjects: list[dict] = []
                    for m in body["subjects"]["manager"]:
                        new_subjects.append(
                            {
                                "subjectType": m["type"] or "user",
                                "subjectName": uid_to_name.get(m["id"], m["id"]),
                                "subjectID": m["id"],
                                "role": "manager",
                            }
                        )
                    for op in body["subjects"]["operator"]:
                        oid = op["id"]
                        role = "group-account" if oid.startswith("group-") else "operator"
                        new_subjects.append(
                            {
                                "subjectType": op["type"] or "user",
                                "subjectName": uid_to_name.get(oid, oid),
                                "subjectID": oid,
                                "role": role,
                            }
                        )
                    self.quotagroups[qg_name]["subjects"] = new_subjects
                    return ({"status": "Success"}, 200, {})

                raise AssertionError(f"Unexpected API call: {method} {path}")

        api = _StatefulIamQuotaApiClient()
        fake_client = mock.Mock()
        fake_client.api.api_client = api

        # 1) Chinese name with multiple accounts (zhangsan / zhangsan-p) must NOT mutate blindly
        ambig = cluster_jobs.grant_operator_permissions("张三", client=fake_client)
        self.assertFalse(ambig["ok"])
        self.assertTrue(ambig["requires_username_confirmation"])
        self.assertEqual(
            [c["username"] for c in ambig["unresolved"][0]["candidates"]],
            ["zhangsan", "zhangsan-p"],
        )
        self.assertEqual(api.buckets_created, [])

        # 2) Dry-run on exact username must report would_grant without mutating
        preview = cluster_jobs.grant_operator_permissions("bob", dry_run=True, client=fake_client)
        self.assertTrue(preview["ok"])
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["target_quota_groups"], ["llmagent_cpu", "llmagent_cpu_task", "llmagent_gpu"])
        self.assertEqual(preview["results"][0]["project_operator"], "would_grant")
        self.assertEqual(api.buckets_created, [])

        # 3) Live grant with default bundle: project operator + 3 base quota groups, preserving group-account & manager
        granted = cluster_jobs.grant_operator_permissions("bob", client=fake_client)
        self.assertTrue(granted["ok"])
        r0 = granted["results"][0]
        self.assertEqual(r0["project_operator"], "granted")
        self.assertEqual(
            {x["quota_group"]: x["status"] for x in r0["quota_groups"]},
            {
                "llmagent_cpu": "granted",
                "llmagent_cpu_task": "granted",
                "llmagent_gpu": "granted",
            },
        )
        # Ensure group-account was NOT dropped during editQuotaGroup
        gpu_sub_ids = {s["subjectID"] for s in api.quotagroups["llmagent_gpu"]["subjects"]}
        self.assertIn("group-ailab-llmagent-llmagent-gpu", gpu_sub_ids)
        self.assertIn("uid-admin", gpu_sub_ids)
        self.assertIn("uid-bob", gpu_sub_ids)

        # 4) Re-running same grant is idempotent (already_granted)
        again = cluster_jobs.grant_operator_permissions("bob", client=fake_client)
        self.assertEqual(again["results"][0]["project_operator"], "already_granted")
        self.assertTrue(all(x["status"] == "already_granted" for x in again["results"][0]["quota_groups"]))

        # 5) Grant explicit extra quota group (`rl_gpu`) and inspect permissions
        extra = cluster_jobs.grant_operator_permissions(
            "bob@example.com",
            quota_groups=["rl_gpu"],
            client=fake_client,
        )
        self.assertEqual(extra["results"][0]["quota_groups"], [{"quota_group": "rl_gpu", "status": "granted"}])

        inspected = cluster_jobs.get_operator_permissions(user_query="bob", client=fake_client)
        self.assertTrue(inspected["ok"])
        uinfo = inspected["user_results"][0]["matches"][0]
        self.assertTrue(uinfo["is_project_operator"])
        self.assertEqual(
            sorted(q["quota_group"] for q in uinfo["quota_groups"]),
            ["llmagent_cpu", "llmagent_cpu_task", "llmagent_gpu", "rl_gpu"],
        )

        # 6) Safety guards on revoke: cannot revoke caller self or project manager or systemquotagroup
        with self.assertRaises(PermissionError):
            cluster_jobs.revoke_operator_permissions(
                "admin_user",
                quota_groups=["llmagent_gpu"],
                client=fake_client,
            )
        with self.assertRaises(ValueError):
            cluster_jobs.grant_operator_permissions(
                "bob",
                quota_groups=["systemquotagroup"],
                client=fake_client,
            )

        # 7) Revoke single quota group (`rl_gpu`) then revoke remaining + project operator
        rev_one = cluster_jobs.revoke_operator_permissions(
            "bob",
            quota_groups=["rl_gpu"],
            revoke_project_operator=False,
            client=fake_client,
        )
        self.assertEqual(rev_one["results"][0]["quota_groups"], [{"quota_group": "rl_gpu", "status": "revoked"}])
        self.assertEqual(rev_one["results"][0]["project_operator"], "skipped")

        rev_all = cluster_jobs.revoke_operator_permissions(
            "bob",
            quota_groups="all",
            revoke_project_operator=True,
            client=fake_client,
        )
        self.assertEqual(rev_all["results"][0]["project_operator"], "revoked")

        # 8) Non-manager caller must be rejected by PermissionError
        non_mgr_client = mock.Mock()
        non_mgr_client.api.api_client = _StatefulIamQuotaApiClient(caller_is_manager=False)
        with self.assertRaises(PermissionError):
            cluster_jobs.grant_operator_permissions("bob", client=non_mgr_client)

        # 9) Verify Feishu routing for operator permission intents
        registry = load_agents(BRIDGE_DIR / "agents")
        for msg in [
            "/operator 给 bob 添加操作员权限",
            "/grant bob rl_gpu",
            "帮我给 bob 开通 ailab-llmagent 的操作员权限",
        ]:
            r = route_message(msg, registry, llm_classifier=lambda *_: None)
            self.assertEqual(r.agent.id if r.agent else "", "cluster", msg)

    def test_storage_permissions_match_grant_and_guards(self) -> None:
        """Verify GPFS storage fuzzy matching, personal storage protection, RO/RW grant, and routing."""

        class _StatefulStorageApiClient:
            def __init__(self) -> None:
                self.put_calls: list[dict] = []
                self.check_calls: list[list[dict]] = []
                self.reject_check_names: set[str] = set()
                self.tenant_users = [
                    {
                        "id": "uid-admin",
                        "name": "admin_user",
                        "display_name": "Admin User",
                        "email": "admin_user@example.com",
                        "status": "activated",
                    },
                    {
                        "id": "uid-bob",
                        "name": "bob",
                        "display_name": "Bob",
                        "email": "bob@example.com",
                        "status": "activated",
                    },
                    {
                        "id": "uid-bob-p",
                        "name": "bob-p",
                        "display_name": "Bob (实习)",
                        "email": "bob-p@example.com",
                        "status": "activated",
                    },
                    {
                        "id": "uid-owner",
                        "name": "xiaozhunya",
                        "display_name": "肖准雅",
                        "email": "xiaozhunya@example.com",
                        "status": "activated",
                    },
                    {
                        "id": "uid-co-admin",
                        "name": "shangjunlin",
                        "display_name": "商俊林",
                        "email": "shangjunlin@example.com",
                        "status": "activated",
                    },
                ]
                self.buckets: dict[str, dict] = {
                    "gpfs2-agent-deepresearch": {
                        "fs": "GPFS",
                        "fs_cluster": "gpfs2",
                        "bucket_response": {
                            "bucket": "gpfs2-agent-deepresearch",
                            "owner": "xiaozhunya",
                            "permission": "ADMIN",
                            "capacity": "10995116277760",
                            "description": "deep research shared",
                            "disable_auth": False,
                            "is_shared": False,
                            "feishu_webhook": "",
                            "authorizations": [
                                {"type": "USER", "name": "admin_user", "mode": "ADMIN"},
                                {"type": "USER", "name": "shangjunlin", "mode": "ADMIN"},
                                {"type": "GROUP", "name": "ailab-llmagent", "mode": "READONLY"},
                            ],
                        },
                    },
                    "gpfs1-agent-rl": {
                        "fs": "GPFS",
                        "fs_cluster": "gpfs1",
                        "bucket_response": {
                            "bucket": "gpfs1-agent-rl",
                            "owner": "admin_user",
                            "permission": "ADMIN",
                            "capacity": "2199023255552",
                            "description": "",
                            "disable_auth": False,
                            "is_shared": False,
                            "feishu_webhook": "",
                            "authorizations": [
                                {"type": "USER", "name": "admin_user", "mode": "ADMIN"},
                            ],
                        },
                    },
                    "gpfs1-agent-rl-prod": {
                        "fs": "GPFS",
                        "fs_cluster": "gpfs1",
                        "bucket_response": {
                            "bucket": "gpfs1-agent-rl-prod",
                            "owner": "songsirui",
                            "permission": "ADMIN",
                            "capacity": "2199023255552",
                            "description": "",
                            "disable_auth": False,
                            "is_shared": False,
                            "feishu_webhook": "",
                            "authorizations": [
                                {"type": "USER", "name": "admin_user", "mode": "ADMIN"},
                            ],
                        },
                    },
                    "admin_user": {
                        "fs": "GPFS",
                        "fs_cluster": "gpfs1",
                        "bucket_response": {
                            "bucket": "admin_user",
                            "owner": "admin_user",
                            "permission": "ADMIN",
                            "capacity": "1099511627776",
                            "description": "personal",
                            "disable_auth": False,
                            "is_shared": False,
                            "feishu_webhook": "",
                            "authorizations": [],
                        },
                    },
                    "gpfs2-shared-public": {
                        "fs": "GPFS",
                        "fs_cluster": "gpfs2",
                        "bucket_response": {
                            "bucket": "gpfs2-shared-public",
                            "owner": "lixingpu",
                            "permission": "READONLY",
                            "capacity": "10995116277760",
                            "description": "",
                            "disable_auth": False,
                            "is_shared": False,
                            "feishu_webhook": "",
                            "authorizations": [
                                {"type": "USER", "name": "admin_user", "mode": "READONLY"},
                            ],
                        },
                    },
                }

            def call_api(self, path, method, **kwargs):
                qparams = kwargs.get("query_params") or []
                qmap = {k: v for k, v in qparams}
                body = kwargs.get("body")

                if method == "GET" and path == "/kapi/auth/userinfo":
                    return (
                        {
                            "sub": "uid-admin",
                            "name": "admin_user",
                            "preferred_username": "Admin User",
                            "groups": [],
                        },
                        200,
                        {},
                    )

                if method == "GET" and path.endswith("/tenants_subjects"):
                    return ({"status": "Success", "code": 200, "data": {"users": self.tenant_users}}, 200, {})

                if method == "GET" and path == "/kapi/bucketadm.kubebrain.io/bucketadm/fs/buckets":
                    rows = list(self.buckets.values())
                    return ({"total": len(rows), "FSBuckets": rows}, 200, {})

                if method == "GET" and path == "/kapi/bucketadm.kubebrain.io/bucketadm/fs/bucket":
                    bname = qmap.get("bucket_request.bucket", "")
                    item = self.buckets.get(bname)
                    if not item:
                        raise RuntimeError(f"not found: {bname}")
                    return (copy.deepcopy(item), 200, {})

                if method == "POST" and path == "/kapi/bucketadm.kubebrain.io/bucketadm/authorizations/check":
                    auths = (body or {}).get("authorizations") or []
                    self.check_calls.append(auths)
                    invalid = [a for a in auths if a.get("name") in self.reject_check_names]
                    return ({"authorizations": invalid}, 200, {})

                if method == "PUT" and path == "/kapi/bucketadm.kubebrain.io/bucketadm/fs/bucket":
                    self.put_calls.append(body)
                    br = (body or {}).get("bucket_request") or {}
                    bname = br.get("bucket", "")
                    if bname in self.buckets:
                        self.buckets[bname]["bucket_response"]["authorizations"] = list(br.get("authorizations") or [])
                        self.buckets[bname]["bucket_response"]["disable_auth"] = bool(br.get("disable_auth"))
                    return ({"status": "Success"}, 200, {})

                raise AssertionError(f"Unexpected call: {method} {path} q={qparams}")

        api = _StatefulStorageApiClient()
        fake_client = mock.Mock()
        fake_client.api.api_client = api

        # 1) List manageable storages: excludes personal `admin_user` and non-admin `gpfs2-shared-public`
        listed = cluster_jobs.get_storage_permissions(client=fake_client)
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["protected_personal_storages"], ["admin_user"])
        names = [s["bucket"] for s in listed["storages"]]
        self.assertEqual(sorted(names), ["gpfs1-agent-rl", "gpfs1-agent-rl-prod", "gpfs2-agent-deepresearch"])

        # 2) Fuzzy match: unique abbreviation & mount path
        m_unique = cluster_jobs.get_storage_permissions(
            storage_query="deepresearch",
            user_query="bob",
            client=fake_client,
        )
        self.assertEqual(m_unique["storage_match"]["status"], "matched")
        self.assertEqual(m_unique["matched_storage"]["bucket"], "gpfs2-agent-deepresearch")
        self.assertEqual(m_unique["matched_storage"]["user_permissions"][0]["current_mode"], "NONE")

        m_path = cluster_jobs.get_storage_permissions(
            storage_query="/mnt/shared-storage-gpfs2/gpfs2-agent-deepresearch",
            client=fake_client,
        )
        self.assertEqual(m_path["matched_storage"]["bucket"], "gpfs2-agent-deepresearch")

        # 3) Ambiguous abbreviation (`rl` hits `gpfs1-agent-rl` & `gpfs1-agent-rl-prod`) vs prefix-exact (`agent-rl`)
        amb = cluster_jobs.grant_storage_permission("rl", "bob", "只读", client=fake_client)
        self.assertFalse(amb["ok"])
        self.assertTrue(amb["requires_storage_confirmation"])
        self.assertEqual(sorted(c["bucket"] for c in amb["candidates"]), ["gpfs1-agent-rl", "gpfs1-agent-rl-prod"])

        prefix_ok = cluster_jobs.grant_storage_permission("agent-rl", "bob", "ro", dry_run=True, client=fake_client)
        self.assertTrue(prefix_ok["ok"])
        self.assertEqual(prefix_ok["storage"]["bucket"], "gpfs1-agent-rl")
        self.assertEqual(prefix_ok["results"][0]["status"], "would_grant")

        # 4) Personal storage protection & non-admin guard & mode guard
        personal = cluster_jobs.grant_storage_permission("admin_user", "bob", "READONLY", client=fake_client)
        self.assertFalse(personal["ok"])
        self.assertIn("个人受保护存储", personal["error"])

        non_admin = cluster_jobs.grant_storage_permission("shared-public", "bob", "READONLY", client=fake_client)
        self.assertFalse(non_admin["ok"])
        self.assertIn("不是存储", non_admin["error"])

        with self.assertRaises(ValueError):
            cluster_jobs.grant_storage_permission("deepresearch", "bob", "ADMIN", client=fake_client)

        # 5) Chinese name must require username confirmation before writing
        cn = cluster_jobs.grant_storage_permission("deepresearch", "Bob", "只读", client=fake_client)
        self.assertFalse(cn["ok"])
        self.assertTrue(cn["requires_username_confirmation"])
        self.assertEqual(api.put_calls, [])

        # 6) Grant READONLY via abbreviated name, preserving GROUP & existing users and integer capacity
        g_ro = cluster_jobs.grant_storage_permission("deepresearch", "bob", "只读", client=fake_client)
        self.assertTrue(g_ro["ok"])
        self.assertEqual(g_ro["storage"]["bucket"], "gpfs2-agent-deepresearch")
        self.assertEqual(g_ro["mode"], "READONLY")
        self.assertEqual(g_ro["results"][0]["status"], "granted")
        self.assertEqual(len(api.put_calls), 1)
        sent_br = api.put_calls[0]["bucket_request"]
        self.assertIsInstance(sent_br["capacity"], int)
        self.assertEqual(sent_br["capacity"], 10995116277760)
        self.assertIn({"type": "GROUP", "name": "ailab-llmagent", "mode": "READONLY"}, sent_br["authorizations"])
        self.assertIn({"type": "USER", "name": "bob", "mode": "READONLY"}, sent_br["authorizations"])

        # 7) Idempotent repeat does not call PUT again
        g_again = cluster_jobs.grant_storage_permission("deepresearch", "bob", "READONLY", client=fake_client)
        self.assertTrue(g_again["ok"])
        self.assertEqual(g_again["results"][0]["status"], "already_granted")
        self.assertEqual(len(api.put_calls), 1)

        # 8) Upgrade READONLY -> READWRITE
        g_rw = cluster_jobs.grant_storage_permission("deepresearch", "bob", "读写", client=fake_client)
        self.assertTrue(g_rw["ok"])
        self.assertEqual(g_rw["mode"], "READWRITE")
        self.assertEqual(g_rw["results"][0]["previous_mode"], "READONLY")
        self.assertEqual(g_rw["results"][0]["status"], "updated")
        self.assertEqual(len(api.put_calls), 2)

        # 9) Existing ADMIN / owner must NOT be downgraded
        g_protect = cluster_jobs.grant_storage_permission(
            "deepresearch",
            "shangjunlin,xiaozhunya",
            "READONLY",
            client=fake_client,
        )
        self.assertTrue(g_protect["ok"])
        statuses = {r["username"]: r["status"] for r in g_protect["results"]}
        self.assertEqual(statuses["shangjunlin"], "already_admin_protected")
        self.assertEqual(statuses["xiaozhunya"], "already_owner_protected")
        self.assertEqual(len(api.put_calls), 2)

        # 10) Failed pre-check aborts PUT
        api.reject_check_names.add("bob-p")
        with self.assertRaises(RuntimeError):
            cluster_jobs.grant_storage_permission("deepresearch", "bob-p", "READONLY", client=fake_client)
        self.assertEqual(len(api.put_calls), 2)

        # 11) Verify Feishu routing for storage permission intents
        registry = load_agents(BRIDGE_DIR / "agents")
        for msg in [
            "我要给 bob 开 deepresearch 存储的权限",
            "/storage 查一下我能管哪些存储",
            "帮我给张三开 gpfs2-agent-coding 读写权限",
        ]:
            r = route_message(msg, registry, llm_classifier=lambda *_: None)
            self.assertEqual(r.agent.id if r.agent else "", "cluster", msg)

    def test_gpu_tasks_list_kill_and_pin_workflows_and_safety_guards(self) -> None:
        import copy

        class _StatefulGpuTaskClient:
            def __init__(self, *, caller_is_manager: bool = True) -> None:
                self.caller_is_manager = caller_is_manager
                self.rjobs: dict[str, dict] = {
                    "alice-run-1": {
                        "metadata": {
                            "name": "alice-run-1",
                            "uid": "uid-r1",
                            "resourceVersion": "101",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:00:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "alice",
                            },
                            "annotations": {"volcano.brainpp.cn/priority": "5"},
                        },
                        "spec": {
                            "taskSpecs": {
                                "worker": {
                                    "replicas": 1,
                                    "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "8", "cpu": "64", "memory": "400Gi"}}}]}},
                                }
                            }
                        },
                        "status": {"phase": "Running"},
                    },
                    "deploy--alice-2026": {
                        "metadata": {
                            "name": "deploy--alice-2026",
                            "uid": "uid-q1",
                            "resourceVersion": "102",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:10:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "autoolchain",
                            },
                            "annotations": {"volcano.brainpp.cn/priority": "5"},
                        },
                        "spec": {
                            "taskSpecs": {
                                "worker": {
                                    "replicas": 1,
                                    "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]}},
                                }
                            }
                        },
                        "status": {"phase": "Inqueue"},
                    },
                    "alice-q-pinned": {
                        "metadata": {
                            "name": "alice-q-pinned",
                            "uid": "uid-q2",
                            "resourceVersion": "103",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:15:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "alice",
                                "volcano.brainpp.cn/top-status": "set",
                            },
                            "annotations": {
                                "volcano.brainpp.cn/priority": "7",
                                "volcano.brainpp.cn/top-status": "set",
                            },
                        },
                        "spec": {
                            "taskSpecs": {
                                "worker": {
                                    "replicas": 1,
                                    "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "2"}}}]}},
                                }
                            }
                        },
                        "status": {"phase": "Pending"},
                    },
                    "bob-q-1": {
                        "metadata": {
                            "name": "bob-q-1",
                            "uid": "uid-q3",
                            "resourceVersion": "104",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:20:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "bob",
                            },
                            "annotations": {"volcano.brainpp.cn/priority": "3"},
                        },
                        "spec": {
                            "taskSpecs": {
                                "worker": {
                                    "replicas": 1,
                                    "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "8"}}}]}},
                                }
                            }
                        },
                        "status": {"phase": "Inqueue"},
                    },
                    "alice-cpu-zero": {
                        "metadata": {
                            "name": "alice-cpu-zero",
                            "uid": "uid-c0",
                            "resourceVersion": "105",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:25:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "alice",
                            },
                        },
                        "spec": {"resources": {"cpu": "8"}},
                        "status": {"phase": "Running"},
                    },
                }
                self.replicas: list[dict] = [
                    {
                        "metadata": {
                            "name": "alice-cpu-zero-rep1",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "rjob.brainpp.cn/rjob-name": "alice-cpu-zero",
                            },
                        },
                        "status": {
                            "phase": "Running",
                            "nodeName": "gpu-node-01.cluster.example.com",
                        },
                    },
                    {
                        "metadata": {
                            "name": "old-stopped-rjob-rep1",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "rjob.brainpp.cn/rjob-name": "old-stopped-rjob",
                            },
                        },
                        "status": {
                            "phase": "Succeeded",
                            "nodeName": "gpu-node-01.cluster.example.com",
                        },
                    },
                ]
                self.processes: dict[str, dict] = {
                    "ws-alice-worker-run": {
                        "metadata": {
                            "name": "ws-alice-worker-run",
                            "uid": "uid-p1",
                            "resourceVersion": "201",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:05:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "alice",
                                "kubebrain.brainpp.cn/resourcetype": "worker",
                            },
                        },
                        "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "2"}}}]},
                        "status": {"phase": "Running", "nodeName": "gpu-node-01"},
                    },
                    "ws-alice-worker-wait": {
                        "metadata": {
                            "name": "ws-alice-worker-wait",
                            "uid": "uid-p2",
                            "resourceVersion": "202",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:30:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "alice",
                                "kubebrain.brainpp.cn/resourcetype": "worker",
                            },
                        },
                        "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "1"}}}]},
                        "status": {
                            "phase": "Pending",
                            "conditions": [{"type": "PodScheduled", "status": "False"}],
                        },
                    },
                    "ws-puyu-worker-0gpu": {
                        "metadata": {
                            "name": "ws-puyu-worker-0gpu",
                            "uid": "uid-p3",
                            "resourceVersion": "203",
                            "namespace": "ailab-llmagent",
                            "creationTimestamp": "2026-12-10T01:35:00Z",
                            "labels": {
                                "quotagroup.brainpp.cn/quotagroup": "llmagent_gpu",
                                "kubebrain.brainpp.cn/creator": "svc_bot",
                                "kubebrain.brainpp.cn/resourcetype": "worker",
                                "workspace.brainpp.cn/name": "lightclaw-official-2xngw-worker-0",
                            },
                        },
                        "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "0", "cpu": "20"}}}]},
                        "status": {
                            "phase": "Running",
                            "nodeName": "gpu-node-01.cluster.example.com",
                        },
                    },
                }
                self.stopped_rjobs: list[str] = []
                self.patched_rjobs: list[tuple[str, dict]] = []
                self.api = self
                self.api_client = self

            def call_api(self, path, method, **kwargs):
                if method == "GET" and path == "/kapi/auth/userinfo":
                    groups = (
                        ["ailab:ailab-llmagent:project-ailab-llmagent-manager"]
                        if self.caller_is_manager
                        else ["ailab:ailab-llmagent:project-ailab-llmagent-operator"]
                    )
                    return ({"sub": "uid-admin", "name": "admin_user", "groups": groups}, 200, {})
                if method == "GET" and path.endswith("/quotagroups"):
                    return (
                        {
                            "data": {
                                "data": [
                                    {
                                        "quotagroup": {"name": "llmagent_gpu"},
                                        "subjects": [
                                            {"type": "user", "name": "alice"},
                                            {"type": "user", "name": "bob"},
                                        ],
                                    }
                                ]
                            }
                        },
                        200,
                        {},
                    )
                if method == "GET" and path.endswith("/tenants_subjects"):
                    return (
                        {
                            "data": {
                                "users": [
                                    {"id": "u-a", "name": "alice", "display_name": "爱丽丝 alice", "email": "alice@example.com"},
                                    {"id": "u-b", "name": "bob", "display_name": "鲍勃 bob", "email": "bob@example.com"},
                                ]
                            }
                        },
                        200,
                        {},
                    )
                raise AssertionError(f"Unexpected call_api: {method} {path}")

            def list_namespaced_custom_object(self, group, version, namespace, plural, label_selector="", **_kwargs):
                if plural == "rjobs":
                    return {"items": [copy.deepcopy(v) for v in self.rjobs.values()], "metadata": {}}
                if plural == "replicas":
                    return {"items": copy.deepcopy(self.replicas), "metadata": {}}
                if plural == "processes":
                    return {"items": [copy.deepcopy(v) for v in self.processes.values()], "metadata": {}}
                raise AssertionError(f"Unexpected plural: {plural}")

            def get_namespaced_custom_object(self, group, version, namespace, plural, name, **_kwargs):
                store = self.rjobs if plural == "rjobs" else self.processes
                if name not in store:
                    raise RuntimeError(f"Not found: {name}")
                return copy.deepcopy(store[name])

            def create_namespaced_custom_object(self, group, version, namespace, plural, body, **_kwargs):
                assert plural.startswith("rjobs/") and plural.endswith("/stop")
                name = plural[len("rjobs/") : -len("/stop")]
                self.stopped_rjobs.append(name)
                self.rjobs[name]["status"]["phase"] = "Stopped"
                self.rjobs[name]["spec"]["stopTimestamp"] = "2026-12-10T02:00:00Z"
                return {"ok": True}

            def patch(self, rjob_name: str, body: dict):
                self.patched_rjobs.append((rjob_name, body))
                meta = self.rjobs[rjob_name]["metadata"]
                meta.setdefault("annotations", {}).update((body.get("metadata") or {}).get("annotations") or {})
                meta.setdefault("labels", {}).update((body.get("metadata") or {}).get("labels") or {})
                return {"ok": True}

        fake = _StatefulGpuTaskClient()

        # 1) List alice's running GPU tasks (excludes CPU-only job)
        run_alice = cluster_jobs.list_gpu_tasks(username="alice", state="running", client=fake)
        self.assertTrue(run_alice["ok"])
        self.assertEqual(run_alice["running_count"], 2)
        self.assertEqual(run_alice["running_gpus"], 10)
        self.assertEqual(sorted(t["name"] for t in run_alice["tasks"]), ["alice-run-1", "ws-alice-worker-run"])

        # 2) List alice's queued GPU tasks (includes autoolchain job resolved to alice + rlaunch worker)
        q_alice = cluster_jobs.list_gpu_tasks(username="爱丽丝", state="queued", client=fake)
        self.assertTrue(q_alice["ok"])
        self.assertEqual(q_alice["queued_count"], 3)
        self.assertEqual(q_alice["queued_gpus"], 7)
        self.assertIn("deploy--alice-2026", [t["name"] for t in q_alice["tasks"]])

        # 3) Pin all queued GPU rjobs of alice: pins deploy--alice-2026, skips already-pinned, notes rlaunch
        pin_res = cluster_jobs.pin_gpu_tasks(username="alice", all_matching=True, client=fake)
        self.assertTrue(pin_res["ok"])
        self.assertEqual({r["name"]: r["status"] for r in pin_res["results"]}, {
            "alice-q-pinned": "already_pinned",
            "deploy--alice-2026": "pinned",
        })
        self.assertEqual([s["name"] for s in pin_res["skipped_non_rjob"]], ["ws-alice-worker-wait"])
        self.assertEqual([n for n, _ in fake.patched_rjobs], ["deploy--alice-2026"])

        # 4) Safety guard: cannot bulk-kill ALL users' running GPU tasks
        with self.assertRaises(ValueError):
            cluster_jobs.kill_gpu_tasks(username="all", state="running", all_matching=True, client=fake)

        # 5) Dry-run kill of alice's running GPU tasks makes zero stop calls
        dry_kill = cluster_jobs.kill_gpu_tasks(username="alice", state="running", all_matching=True, dry_run=True, client=fake)
        self.assertTrue(dry_kill["ok"])
        self.assertEqual(dry_kill["matched_count"], 2)
        self.assertEqual(dry_kill["total_gpus"], 10)
        self.assertEqual(fake.stopped_rjobs, [])

        # 6) Kill all running GPU tasks of alice (rjob via /stop + rlaunch via brainctl)
        with mock.patch("tools.cluster_jobs.subprocess.run") as mock_subproc:
            mock_subproc.return_value = mock.Mock(returncode=0, stdout="stopped", stderr="")
            kill_run = cluster_jobs.kill_gpu_tasks(username="alice", state="running", all_matching=True, client=fake)
        self.assertTrue(kill_run["ok"])
        self.assertEqual(kill_run["stopped_count"], 2)
        self.assertEqual(fake.stopped_rjobs, ["alice-run-1"])
        mock_subproc.assert_called_once()

        # 7) Kill ALL queued GPU tasks across the entire queue (alice + bob)
        with mock.patch("tools.cluster_jobs.subprocess.run") as mock_subproc:
            mock_subproc.return_value = mock.Mock(returncode=0, stdout="stopped", stderr="")
            kill_all_q = cluster_jobs.kill_gpu_tasks(username="all", state="queued", all_matching=True, client=fake)
        self.assertTrue(kill_all_q["ok"])
        self.assertEqual(kill_all_q["stopped_count"], 4)
        self.assertIn("bob-q-1", fake.stopped_rjobs)
        self.assertIn("deploy--alice-2026", fake.stopped_rjobs)
        self.assertIn("alice-q-pinned", fake.stopped_rjobs)

        # 8) Non-manager caller rejected for kill & pin
        non_mgr = _StatefulGpuTaskClient(caller_is_manager=False)
        with self.assertRaises(PermissionError):
            cluster_jobs.kill_gpu_tasks(username="alice", state="running", all_matching=True, client=non_mgr)
        with self.assertRaises(PermissionError):
            cluster_jobs.pin_gpu_tasks(username="alice", all_matching=True, client=non_mgr)

        # 8b) Node filter & 0-GPU rjob + rlaunch matching (rjob via replicas, rlaunch via process status)
        by_node = cluster_jobs.list_gpu_tasks(
            username="all",
            state="running",
            node_name="gpu-lg-cmc-h-h200-2295",
            client=fake,
        )
        self.assertTrue(by_node["ok"])
        self.assertEqual(sorted(t["name"] for t in by_node["tasks"]), ["alice-cpu-zero", "ws-puyu-worker-0gpu"])
        by_name = {t["name"]: t for t in by_node["tasks"]}
        self.assertEqual(by_name["ws-puyu-worker-0gpu"]["display_name"], "lightclaw-official-2xngw-worker-0")
        self.assertEqual(by_name["ws-puyu-worker-0gpu"]["username"], "svc_bot")
        self.assertEqual(by_name["alice-cpu-zero"]["source"], "rjob")
        self.assertEqual(by_name["alice-cpu-zero"]["gpus"], 0)
        self.assertEqual(by_name["alice-cpu-zero"]["cpus"], 8)
        self.assertEqual(by_name["alice-cpu-zero"]["node_name"], "gpu-node-01.cluster.example.com")

        dry_url = cluster_jobs.kill_gpu_tasks(
            username="all",
            state="all",
            task_names=[
                "https://cluster.example.com/kubebrain/ailab-llmagent/workspace/ws-puyu/workerdetail/ailab-llmagent/ws-puyu-worker-0gpu"
            ],
            dry_run=True,
            client=fake,
        )
        self.assertTrue(dry_url["ok"])
        self.assertEqual(dry_url["matched_count"], 1)
        self.assertEqual(dry_url["results"][0]["name"], "ws-puyu-worker-0gpu")

        dry_disp = cluster_jobs.kill_gpu_tasks(
            username="all",
            state="all",
            task_names=["lightclaw-official-2xngw-worker-0"],
            dry_run=True,
            client=fake,
        )
        self.assertTrue(dry_disp["ok"])
        self.assertEqual(dry_disp["matched_count"], 1)
        self.assertEqual(dry_disp["results"][0]["name"], "ws-puyu-worker-0gpu")

        # 9) Feishu routing checks
        registry = load_agents(BRIDGE_DIR / "agents")
        for msg in [
            "查看 alice 的 running GPU 任务",
            "查看 alice 排队的 GPU 任务",
            "/kill alice 所有 running gpu 任务",
            "kill 所有排队 GPU 任务",
            "/top 置顶 alice 排队的所有 GPU 任务",
            "/pin alice-q-1",
        ]:
            r = route_message(msg, registry, llm_classifier=lambda *_: None)
            self.assertEqual(r.agent.id if r.agent else "", "cluster", msg)

        # 10) Cross-project namespace:quota_group parsing
        self.assertEqual(
            cluster_jobs._parse_gpu_namespace_and_quota_group("ailab-mlcoding:mlcoding_gpu"),
            ("ailab-mlcoding", "mlcoding_gpu"),
        )
        self.assertEqual(
            cluster_jobs._parse_gpu_namespace_and_quota_group("ailab-mlcoding:mlcoding gpu"),
            ("ailab-mlcoding", "mlcoding_gpu"),
        )
        self.assertEqual(
            cluster_jobs._parse_gpu_namespace_and_quota_group("llmagent_gpu"),
            (cluster_jobs.DEFAULT_NAMESPACE, "llmagent_gpu"),
        )
        # 11) Quota URL / 3-part parsing for idle dev machines
        self.assertEqual(
            cluster_jobs._parse_any_namespace_and_quota_group(
                "https://cluster.example.com/ailab-llmagent/quota/detail/ailab:ailab-llmagent:llmagent_cpu?lang=zh_CN&tab=user"
            ),
            ("ailab-llmagent", "llmagent_cpu"),
        )
        self.assertEqual(
            cluster_jobs._parse_any_namespace_and_quota_group("ailab-mlcoding:mlcoding_cpu"),
            ("ailab-mlcoding", "mlcoding_cpu"),
        )
        r_idle = route_message("查一下 llmagent_cpu 7天闲置开发机", registry, llm_classifier=lambda *_: None)
        self.assertEqual(r_idle.agent.id if r_idle.agent else "", "cluster")

    def test_notify_cluster_users_resolves_username_dedups_and_protects_ambiguous(self) -> None:
        fake_users = [
            {"id": "u1", "name": "frank", "display_name": "彭敏龙", "email": "frank@example.com"},
            {"id": "u2", "name": "zhangsan", "display_name": "张三", "email": "zhangsan@example.com"},
            {"id": "u3", "name": "zhangsan2", "display_name": "张三", "email": "zhangsan2@example.com"},
        ]

        class _FakeClient:
            class api:
                api_client = object()

        sent_calls: list[tuple[str, str, str, str]] = []

        def fake_send(open_id: str, title: str, content: str, template: str) -> str:
            sent_calls.append((open_id, title, content, template))
            return f"om_sent_{len(sent_calls)}"

        def fake_lookup(emails: list[str]) -> dict[str, str]:
            mapping = {
                "frank@example.com": "ou_peng_001",
            }
            return {e.casefold(): mapping[e.casefold()] for e in emails if e.casefold() in mapping}

        with mock.patch.object(cluster_jobs, "_fetch_tenant_users", return_value=fake_users):
            # 1) Exact username + duplicate email -> deduped to 1 send
            res = cluster_jobs.notify_cluster_users(
                recipients=["frank", "frank@example.com"],
                title="WorkBuddy · GPU 任务置顶通知",
                content="已置顶你的排队任务 `job-1`。",
                template="green",
                client=_FakeClient(),
                send_user_card_callback=fake_send,
                lookup_open_ids_fn=fake_lookup,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["sent_count"], 1)
            self.assertEqual(res["sent"][0]["open_id"], "ou_peng_001")
            self.assertEqual(res["sent"][0]["message_id"], "om_sent_1")
            self.assertEqual(len(sent_calls), 1)
            self.assertEqual(sent_calls[0][3], "green")

            # 2) Ambiguous Chinese name -> never sends blindly
            res_amb = cluster_jobs.notify_cluster_users(
                recipients=["张三"],
                title="WorkBuddy · GPU 任务即将停止提醒",
                content="即将停止任务。",
                template="orange",
                client=_FakeClient(),
                send_user_card_callback=fake_send,
                lookup_open_ids_fn=fake_lookup,
            )
            self.assertFalse(res_amb["ok"])
            self.assertTrue(res_amb["needs_confirmation"])
            self.assertEqual(res_amb["sent_count"], 0)
            self.assertEqual(res_amb["ambiguous_count"], 1)
            self.assertEqual(len(res_amb["ambiguous"][0]["candidates"]), 2)
            self.assertEqual(len(sent_calls), 1)

            # 3) Direct open_id + unknown user
            res_mix = cluster_jobs.notify_cluster_users(
                recipients=["ou_direct_999", "nobody_here"],
                title="WorkBuddy · GPU 任务已停止通知",
                content="任务已停止。",
                template="red",
                client=_FakeClient(),
                send_user_card_callback=fake_send,
                lookup_open_ids_fn=fake_lookup,
            )
            self.assertFalse(res_mix["ok"])
            self.assertEqual(res_mix["sent_count"], 1)
            self.assertEqual(res_mix["failed_count"], 1)
            self.assertEqual(res_mix["sent"][0]["open_id"], "ou_direct_999")

    def test_cluster_notify_user_owner_guard(self) -> None:
        import llm_runner

        non_owner_handlers = llm_runner._build_cluster_handlers(is_owner=False)
        denied = non_owner_handlers["cluster_notify_user"](
            recipients=["frank"], title="t", content="c"
        )
        self.assertIn("权限不足", str(denied.get("error") or ""))

        schema_names = [s["function"]["name"] for s in llm_runner.CLUSTER_TOOL_SCHEMAS]
        self.assertIn("cluster_notify_user", schema_names)

    def test_build_user_notify_payload_for_all_write_actions_and_button_attachment(self) -> None:
        import json
        import long_connection as lc

        # 1) Pin tasks (per-user privacy isolation)
        pin_payload = cluster_jobs.build_user_notify_payload(
            "cluster_pin_gpu_tasks",
            {
                "ok": True,
                "dry_run": False,
                "quota_group": "llmagent_gpu",
                "results": [
                    {"name": "job-p1", "username": "frank", "gpus": 8, "status": "pinned"},
                    {"name": "job-z1", "username": "zhangsan", "gpus": 4, "status": "already_pinned"},
                ],
            },
        )
        self.assertIsNotNone(pin_payload)
        self.assertEqual(pin_payload["type"], "user_notify")
        self.assertEqual(pin_payload["action_label"], "通知用户")
        self.assertEqual(len(pin_payload["notifications"]), 2)
        peng_msg = next(n for n in pin_payload["notifications"] if n["username"] == "frank")
        self.assertIn("job-p1", peng_msg["content"])
        self.assertNotIn("job-z1", peng_msg["content"])

        # 2) Kill dry_run (pre-kill warning) vs real kill (post-kill result)
        pre_kill = cluster_jobs.build_user_notify_payload(
            "cluster_kill_gpu_tasks",
            {
                "ok": True,
                "dry_run": True,
                "quota_group": "llmagent_gpu",
                "results": [
                    {"name": "job-k1", "username": "frank", "type": "rjob", "phase": "Running", "gpus": 8}
                ],
            },
        )
        self.assertIsNotNone(pre_kill)
        self.assertEqual(pre_kill["action_label"], "提前通知用户")
        self.assertEqual(pre_kill["notifications"][0]["template"], "orange")

        post_kill = cluster_jobs.build_user_notify_payload(
            "cluster_kill_gpu_tasks",
            {
                "ok": True,
                "dry_run": False,
                "quota_group": "llmagent_gpu",
                "results": [
                    {"name": "job-k1", "username": "frank", "type": "rjob", "gpus": 8, "status": "stopped"}
                ],
            },
        )
        self.assertIsNotNone(post_kill)
        self.assertEqual(post_kill["action_label"], "通知用户")
        self.assertEqual(post_kill["notifications"][0]["template"], "red")

        # 3) Grant & revoke operator + grant storage
        grant_op = cluster_jobs.build_user_notify_payload(
            "cluster_grant_operator",
            {
                "ok": True,
                "dry_run": False,
                "results": [
                    {
                        "username": "frank",
                        "project_operator": "granted",
                        "quota_groups": [{"quota_group": "llmagent_gpu", "status": "granted"}],
                    }
                ],
            },
        )
        self.assertIsNotNone(grant_op)
        self.assertIn("新增开通", grant_op["notifications"][0]["content"])

        revoke_op = cluster_jobs.build_user_notify_payload(
            "cluster_revoke_operator",
            {
                "ok": True,
                "dry_run": False,
                "results": [
                    {
                        "username": "frank",
                        "project_operator": "skipped",
                        "quota_groups": [{"quota_group": "llmagent_gpu", "status": "revoked"}],
                    }
                ],
            },
        )
        self.assertIsNotNone(revoke_op)
        self.assertEqual(revoke_op["notifications"][0]["template"], "orange")
        self.assertIn("已移除", revoke_op["notifications"][0]["content"])

        grant_st = cluster_jobs.build_user_notify_payload(
            "cluster_grant_storage_permission",
            {
                "ok": True,
                "dry_run": False,
                "storage": {"bucket": "gpfs2-agent-demo", "backend": "GPFS/gpfs2"},
                "mode_label": "只读 (READONLY)",
                "results": [
                    {"username": "frank", "status": "granted", "mode_label": "只读 (READONLY)"}
                ],
            },
        )
        self.assertIsNotNone(grant_st)
        self.assertIn("gpfs2-agent-demo", grant_st["notifications"][0]["content"])

        # 4) Card button attachment with pre-send content preview
        sample_card = lc.card("WorkBuddy · 集群任务", "已置顶完成", "purple")
        lc.attach_user_notify_buttons(
            sample_card,
            proposal_id="prop_123",
            recipients=["frank"],
            action_label="通知用户",
            notifications=pin_payload["notifications"],
        )
        card_json = json.dumps(sample_card, ensure_ascii=False)
        self.assertIn("wb_notify_confirm", card_json)
        self.assertIn("wb_notify_cancel", card_json)
        self.assertIn("通知用户 (frank)", card_json)
        self.assertIn("私聊预览", card_json)
        self.assertIn("job-p1", card_json)

        # 5) Notify buttons are enabled by default in p2p, skipped in group chats, and can be toggled off
        self.assertTrue(lc.ENABLE_USER_NOTIFY_BUTTONS)
        group_card = lc.card("WorkBuddy · 集群任务", "已置顶完成", "purple")
        lc._maybe_attach_user_notify_proposal(
            group_card,
            notify_act=pin_payload,
            chat_id="oc_group_1",
            message_id="om_test",
            sender_open_id="ou_owner",
            chat_type="group",
        )
        self.assertNotIn("wb_notify_confirm", json.dumps(group_card, ensure_ascii=False))
        clean_card = lc.card("WorkBuddy · 集群任务", "已置顶完成", "purple")
        with mock.patch.object(lc, "ENABLE_USER_NOTIFY_BUTTONS", False):
            lc._maybe_attach_user_notify_proposal(
                clean_card,
                notify_act=pin_payload,
                chat_id="oc_test",
                message_id="om_test",
                sender_open_id="ou_owner",
                chat_type="p2p",
            )
        self.assertNotIn("wb_notify_confirm", json.dumps(clean_card, ensure_ascii=False))

    def test_weekly_whitelist_and_pinned_task_acceleration_watcher(self) -> None:
        import tempfile
        import time
        from pathlib import Path
        import llm_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            wl_path = Path(tmpdir) / "whitelist.json"

            # 1) CRUD on weekly whitelist
            res_set = cluster_jobs.manage_kill_whitelist(
                "set",
                usernames=["alice", "bob"],
                task_patterns=["sft-prod-*"],
                note="第50周白名单",
                whitelist_file=wl_path,
            )
            self.assertEqual(res_set["usernames"], ["alice", "bob"])
            self.assertEqual(res_set["task_patterns"], ["sft-prod-*"])

            res_add = cluster_jobs.manage_kill_whitelist(
                "add", usernames=["carol"], whitelist_file=wl_path
            )
            self.assertEqual(res_add["usernames"], ["alice", "bob", "carol"])

            res_rm = cluster_jobs.manage_kill_whitelist(
                "remove", usernames=["bob"], whitelist_file=wl_path
            )
            self.assertEqual(res_rm["usernames"], ["alice", "carol"])

            # 2) Non-whitelisted low-util suggestion
            fake_low = {
                "quota_group": "llmagent_gpu",
                "namespace": "ailab-llmagent",
                "tasks": [
                    {"task_name": "alice-job", "username": "alice", "source": "rjob", "gpus": 8, "avg_gpu_util_pct": 0.0, "avg_power_watts": 65.0},
                    {"task_name": "sft-prod-v2", "username": "dave", "source": "rjob", "gpus": 8, "avg_gpu_util_pct": 1.0, "avg_power_watts": 70.0},
                    {"task_name": "idle-job-1", "username": "eve", "source": "rjob", "gpus": 8, "avg_gpu_util_pct": 2.5, "avg_power_watts": 75.0},
                    {"task_name": "idle-job-2", "username": "frank", "source": "rlaunch", "gpus": 4, "avg_gpu_util_pct": 8.0, "avg_power_watts": 90.0},
                ],
            }
            sugg = cluster_jobs.suggest_kill_candidates_for_pinned_tasks(
                [{"name": "pinned-job-a", "username": "frank", "gpus": 8}],
                quota_group="llmagent_gpu",
                whitelist_file=wl_path,
                low_util_fn=lambda **_: fake_low,
            )
            self.assertEqual(sugg["skipped_whitelist_count"], 2)
            self.assertEqual(sugg["skipped_whitelist_gpus"], 16)
            rec_names = [r["name"] for r in sugg["recommended_tasks"]]
            self.assertEqual(rec_names, ["idle-job-1", "idle-job-2"])

            # 3) Watcher: triggers suggestion immediately + reminder when still queued
            suggestions_seen: list[dict] = []
            reminders_seen: list[tuple[str, str, str, str]] = []
            watcher = cluster_jobs.PinnedTaskAccelerationWatcher(remind_after_seconds=1)
            watcher.schedule(
                pinned_tasks=[{"name": "pinned-job-a", "username": "frank", "gpus": 8}],
                quota_group="llmagent_gpu",
                chat_id="oc_chat_1",
                sender_open_id="ou_owner",
                notify_fn=lambda cid, title, body, tpl: reminders_seen.append((cid, title, body, tpl)),
                suggestion_card_fn=lambda cid, uid, s: suggestions_seen.append(s),
                remind_after_seconds=0.05,
                whitelist_file=wl_path,
                low_util_fn=lambda **_: fake_low,
                status_fetch_fn=lambda pairs: [{"name": "pinned-job-a", "phase": "InQueue", "gpus": 8}],
                quota_fetch_fn=lambda qg: {"quota_groups": [{"gpu_free": 0, "gpu_total": 64}]},
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (not suggestions_seen or not reminders_seen):
                time.sleep(0.02)
            self.assertEqual(len(suggestions_seen), 1)
            self.assertEqual(len(reminders_seen), 1)
            self.assertIn("仍未进入 Running", reminders_seen[0][2])
            self.assertIn("pinned-job-a", reminders_seen[0][2])

            # 4) Watcher: silent when pinned task already reached Running
            reminders_running: list[tuple[str, str, str, str]] = []
            watcher.schedule(
                pinned_tasks=[{"name": "pinned-job-b", "username": "frank", "gpus": 8}],
                quota_group="llmagent_gpu",
                chat_id="oc_chat_1",
                sender_open_id="ou_owner",
                notify_fn=lambda cid, title, body, tpl: reminders_running.append((cid, title, body, tpl)),
                suggestion_card_fn=lambda cid, uid, s: None,
                remind_after_seconds=0.05,
                whitelist_file=wl_path,
                low_util_fn=lambda **_: fake_low,
                status_fetch_fn=lambda pairs: [{"name": "pinned-job-b", "phase": "Running", "gpus": 8}],
            )
            time.sleep(0.2)
            self.assertEqual(len(reminders_running), 0)

            # 5) Owner guard & routing
            non_owner = llm_runner._build_cluster_handlers(is_owner=False)
            self.assertIn("权限不足", str(non_owner["cluster_kill_whitelist"](action="set", usernames=["alice"]).get("error") or ""))
            registry = load_agents(BRIDGE_DIR / "agents")
            r_wl = route_message("本周白名单是 alice, bob", registry, llm_classifier=lambda *_: None)
            self.assertEqual(r_wl.agent.id if r_wl.agent else "", "cluster")


if __name__ == "__main__":
    unittest.main()
