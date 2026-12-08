from datetime import datetime
from pathlib import Path
import sys
import unittest
from zoneinfo import ZoneInfo


BASELINES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINES))

from policy_adapter import (  # noqa: E402
    AdapterUnavailable,
    ExperimentRequest,
    build_plan,
)


class PolicyAdapterTest(unittest.TestCase):

    def setUp(self):
        self.root = Path("/workspace/IJCAI")
        self.now = datetime(2026, 12, 8, 16, 30, tzinfo=ZoneInfo("Asia/Shanghai"))

    def test_dreamerv3_plan_uses_latest_semantic_set_contract(self):
        request = ExperimentRequest(method="dreamerv3_graph", steps=2000)
        plan = build_plan(request, self.root, now=self.now, git_sha="abcdef123456")
        command = list(plan.command)
        self.assertEqual(
            plan.run_id,
            "yuexin_smoke_dreamerv3_graph_dev_s20261208_b2000_abcdef1_20261208_163000")
        self.assertIn("--actor-type", command)
        self.assertEqual(command[command.index("--actor-type") + 1], "semantic_set")
        self.assertEqual(
            command[command.index("--action-input") + 1], "semantic_action_v2")
        self.assertEqual(command[command.index("--worker-gpu-offset") + 1], "1")

    def test_legacy_mappo_is_not_mappo_bc(self):
        plan = build_plan(
            ExperimentRequest(method="mappo_legacy", steps=128),
            self.root, now=self.now, git_sha="abcdef123456")
        self.assertTrue(plan.command[2].endswith("train_c3_mappo_baseline.py"))
        with self.assertRaises(AdapterUnavailable):
            build_plan(
                ExperimentRequest(method="mappo_bc", steps=128),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_ppo_bc_pilot_requires_teacher(self):
        with self.assertRaises(ValueError):
            build_plan(
                ExperimentRequest(method="ppo_bc_same_teacher", steps=128),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_suite_ab_cannot_be_opened_by_smoke(self):
        with self.assertRaises(AdapterUnavailable):
            build_plan(
                ExperimentRequest(
                    method="dreamerv3_graph", suite="suite_ab", steps=2000),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_formal_run_fails_closed_even_with_expected_tag(self):
        with self.assertRaises(AdapterUnavailable):
            build_plan(
                ExperimentRequest(
                    method="dreamerv3_graph", phase="formal", suite="suite_ab",
                    frozen_tag="v2.1-nsr-frozen", steps=20000),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_manifest_hash_is_stable(self):
        request = ExperimentRequest(method="ppo", steps=256)
        first = build_plan(
            request, self.root, now=self.now, git_sha="abcdef123456")
        second = build_plan(
            request, self.root, now=self.now, git_sha="abcdef123456")
        self.assertEqual(first.manifest_sha256(), second.manifest_sha256())


if __name__ == "__main__":
    unittest.main()
