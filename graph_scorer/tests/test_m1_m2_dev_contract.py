import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

GRAPH_SCORER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRAPH_SCORER))
sys.path.insert(0, str(GRAPH_SCORER / "scripts"))

from audit_c3_feasibility_replay import audit_pair
from train_c3_dreamerv3_official import validate_frozen_observation_spaces, verify_frozen_holdout
from graph_scorer.c3.planning.feasibility_adapter import ConditionFrame
from graph_scorer.c3.planning.feasibility_contract import (
    Boundary, CHANNELS, Check, Condition, EntityContext, Fact, FactSource, SKILLS, conjunction,
)
from graph_scorer.c3.planning.feasibility_tensor import read_record, tensorize_frame, write_record


class DevTrainingContractTest(unittest.TestCase):
    def test_ppo_and_actor_share_frozen_start_check(self):
        from evaluate_c3_policy import observation_sha256, verify_episode_start
        with TemporaryDirectory() as directory:
            data = Path(directory)
            observation = {"candidate_valid": np.array([True, False])}
            np.savez(data / "episode.npz", obs__candidate_valid=observation["candidate_valid"][None])
            ref = {"file": "episode.npz"}
            digest = observation_sha256(observation, observation)
            verify_episode_start(data, ref, observation, digest)
            with self.assertRaisesRegex(ValueError, "initial observation"):
                verify_episode_start(data, ref, observation, "changed")
            with self.assertRaisesRegex(ValueError, "escapes"):
                verify_episode_start(data, {"file": "../episode.npz"}, observation, digest)

    def test_holdout_rejects_missing_v2_audit_and_changed_episode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dev"
            data.mkdir()
            episode = data / "episode.npz"
            episode.write_bytes(b"fixture")
            manifest = dict(
                schema="c3_frozen_observed_openloop", max_horizon=20, seed=22,
                training_replay_excluded=True, observation_spaces={
                    "candidatevalid": {"dtype": "<f4", "shape": [4]}},
                episodes=[dict(file=episode.name, episode_seed=23, scene_id="dev-room",
                               sha256=sha256(episode.read_bytes()).hexdigest())])
            content = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False).encode()
            manifest["frozen_sha256"] = sha256(content).hexdigest()
            (data / "manifest.json").write_text(json.dumps(manifest))
            spec = {"exclude_scene_ids": ["dev-room"]}
            with self.assertRaisesRegex(ValueError, "v2 independence audit required"):
                verify_frozen_holdout(data, 10, root / "training", spec)
            episode.write_bytes(b"changed fixture")
            with self.assertRaisesRegex(ValueError, "episode hash mismatch"):
                verify_frozen_holdout(data, 10, root / "training", spec)

    def test_verified_dev_holdout_exclusion_only(self):
        from test_holdout_audit_v2 import HoldoutAuditV2Tests
        fixture = HoldoutAuditV2Tests()
        self.addCleanup(fixture.doCleanups)
        root, data, _, _, training_spec, _, finalize = fixture.fixture()
        finalize()
        spec = json.loads(training_spec.read_text())
        holdout = verify_frozen_holdout(data, 1, root / "training", spec)
        with self.assertRaisesRegex(ValueError, "training seed"):
            verify_frozen_holdout(data, 10, root / "training", spec)
        current = {"candidate_valid": SimpleNamespace(dtype=np.dtype(bool), shape=(4,))}
        with self.assertRaisesRegex(ValueError, "observation ABI differs"):
            validate_frozen_observation_spaces(holdout, current)
        validate_frozen_observation_spaces(dict(holdout, use="exclusion_audit_only"), current)

    def test_m2_replay_distinguishes_unlock_from_new_evidence(self):
        def batch(step, value):
            context = EntityContext("a" * 64, f"route-ref-{step}", "binding",
                                    "task", "predicate", "ASSIGN_FRONTIER", True)
            boundary = Boundary("door-smoke", step, f"snapshot-{step}", step)
            facts = (() if value is None else (
                Fact.create(boundary, ("route",), value, FactSource.OBSERVATION,
                            "route_admission", "b" * 64),
            ))
            conditions = {}
            for skill in SKILLS:
                for channel in CHANNELS:
                    if skill in {"KEEP", "HOLD"}:
                        condition = Condition("not_applicable", "targetless_control", reason="no_target")
                    elif skill != context.skill:
                        condition = Condition("unknown_applicability", "unobserved_skill_variant",
                                              reason="binding_does_not_certify_other_skills")
                    elif channel == "reachable":
                        condition = conjunction(
                            [Check("route", value, ("b" * 64,) if value is not None else ())],
                            "delivered_single_robot_path_reachability")
                    elif channel == "interactable":
                        condition = Condition("not_applicable", "target_preconditions_excluding_navigation:dispatch",
                                              reason="navigation_not_interaction")
                    else:
                        condition = Condition("unknown_value", "compiler_precedence_and_hard_readiness",
                                              reason="missing_required_evidence")
                    conditions[context.key, "wheeled", skill, channel] = condition
            skills = {("wheeled", skill): Condition("unknown_value", "robot_local_support",
                                                   reason="missing_required_evidence")
                      for skill in SKILLS}
            return tensorize_frame(ConditionFrame(
                boundary, ("wheeled",), (context,), conditions, skills, facts))

        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("before.npz", "after.npz")]
            # Use actual Replay roundtrip; unknown data remains masked.
            for path, frame in zip(paths, (batch(0, False), batch(1, True))):
                write_record(path, frame)
            observed = audit_pair(*(read_record(path) for path in paths))
            newly_observed = audit_pair(batch(0, None), read_record(paths[1]))
        self.assertEqual(observed["coverage"]["matched_entities"], 1)
        self.assertEqual(observed["channels"]["reachable"]["unlock"], 1)
        self.assertEqual(newly_observed["channels"]["reachable"]["unlock"], 0)
        self.assertEqual(newly_observed["channels"]["reachable"]["unknown_to_known"], 1)
        self.assertEqual(observed["channels"]["interactable"]["known_both"], 0)


if __name__ == "__main__":
    unittest.main()
