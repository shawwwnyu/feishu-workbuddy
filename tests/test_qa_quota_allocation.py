"""Adversarial QA tests targeting edge cases in cluster_jobs._allocate_quota_group_usage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from tools import cluster_jobs


class TestQuotaAllocationQA(unittest.TestCase):
    def test_1_mixed_case_user_gpus_keys_should_not_drop_usage(self) -> None:
        """Rank #1: Caller passes mixed-case usernames in user_gpus."""
        qgroups = [
            {"users": ["alice", "grace"], "max_gpus": 32},
            {"users": ["grace"], "max_gpus": 64},
        ]
        status, _ = cluster_jobs._allocate_quota_group_usage(
            qgroups,
            {"Grace": 32, "Alice": 16},
        )
        self.assertEqual(status[0]["used_gpus"], 16)
        self.assertEqual(status[1]["used_gpus"], 32)
        self.assertEqual(sum(g["used_gpus"] for g in status), 48)

    def test_2_whitespace_in_group_usernames_should_not_lose_gpus(self) -> None:
        """Rank #2: Leading/trailing whitespace in qgroups[i]['users'] breaks step 1 & step 2."""
        qgroups = [
            {"users": [" alice ", " grace "], "max_gpus": 32},
            {"users": ["grace"], "max_gpus": 64},
        ]
        status, _ = cluster_jobs._allocate_quota_group_usage(
            qgroups,
            {"alice": 16, "grace": 80},
        )
        # alice's 16 GPUs must not be silently dropped to 0
        self.assertEqual(status[0]["used_gpus"], 32)
        self.assertEqual(status[1]["used_gpus"], 64)
        self.assertEqual(sum(g["used_gpus"] for g in status), 96)

    def test_3_duplicate_user_within_same_group_is_not_cross_group_shared(self) -> None:
        """Rank #3: Same user listed twice in one group should not be flagged as cross-group shared."""
        qgroups = [
            {"users": ["grace", "Grace"], "max_gpus": 64},
        ]
        status, _ = cluster_jobs._allocate_quota_group_usage(
            qgroups,
            {"grace": 32},
        )
        self.assertEqual(status[0]["used_gpus"], 32)
        self.assertNotIn("shared_users", status[0])
        self.assertNotIn("dedup_note", status[0])

    def test_4_multi_overlapping_users_should_not_false_over_quota_due_to_greedy_order(self) -> None:
        """Rank #4: Alphabetical greedy order starves 'b' even though a 0-overflow assignment exists."""
        # Valid 0-overflow assignment: a -> G1 (32/32), b -> G0 (32/32), d -> G2 (32/32)
        qgroups = [
            {"users": ["a", "b"], "max_gpus": 32},
            {"users": ["a", "c"], "max_gpus": 32},
            {"users": ["b", "d"], "max_gpus": 32},
        ]
        status, _ = cluster_jobs._allocate_quota_group_usage(
            qgroups,
            {"a": 32, "b": 32, "c": 0, "d": 32},
        )
        self.assertEqual(sum(g["used_gpus"] for g in status), 96)
        self.assertEqual(sum(g["over_gpus"] for g in status), 0)

    def test_5_malformed_none_and_negative_inputs_handled_safely(self) -> None:
        """Rank #5: Missing/None 'users' or None/negative GPU counts should not crash or inflate capacity."""
        qgroups = [
            {"users": None, "max_gpus": 32},
            {"users": ["alice", "bob"], "max_gpus": 32},
        ]
        status, _ = cluster_jobs._allocate_quota_group_usage(
            qgroups,
            {"alice": None, "bob": -8},  # type: ignore[dict-item]
        )
        self.assertEqual(status[0]["used_gpus"], 0)
        self.assertEqual(status[1]["used_gpus"], 0)
        self.assertGreaterEqual(status[1]["remaining_gpus"], 0)
        self.assertLessEqual(status[1]["remaining_gpus"], 32)


if __name__ == "__main__":
    unittest.main()
