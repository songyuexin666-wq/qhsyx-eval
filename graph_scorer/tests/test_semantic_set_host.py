"""Host-side C2 collection guards; NumPy only."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parents[1])]
from graph_scorer.c3.planning.candidate_semantics import SKILLS, SEMANTIC_FIELDS
from train_c3_dreamerv3_official import observed_prefill_actions, DecisionDataGuard
from evaluate_c3_world_model import choose_observed_plan


class SemanticSetHostTests(unittest.TestCase):
    def test_semantic_prefill_respects_validity_and_is_deterministic(self):
        sem = np.zeros((1, 3, 3, len(SEMANTIC_FIELDS)), np.float32)
        sem[..., SKILLS.index('HOLD')] = 1
        obs = dict(candidate_semantics=sem, candidate_valid=np.array([[False, True, False]]),
                   candidate_unknown=np.ones((1, 3), bool))
        np.testing.assert_array_equal(observed_prefill_actions(obs, 7, 0), [1])
        row = {key: value[0] for key, value in obs.items()}
        self.assertEqual(choose_observed_plan(row, step=0, burnin=0, seed=7), 1)
        changed = dict(obs, candidate_unknown=np.zeros((1, 3), bool))
        np.testing.assert_array_equal(observed_prefill_actions(obs, 7, 0), observed_prefill_actions(changed, 7, 0))
        with self.assertRaises(ValueError):
            observed_prefill_actions(dict(obs, candidate_valid=np.zeros((1, 3), bool)), 7, 0)

    def test_semantic_all_hold_guard_and_legacy_guard(self):
        sem = np.zeros((3, 3, len(SEMANTIC_FIELDS)), np.float32)
        sem[..., SKILLS.index('HOLD')] = 1
        row = dict(is_first=False, is_last=False, candidate_valid=np.ones(3, bool),
                   candidate_semantics=sem)
        guard = DecisionDataGuard(limit=2)
        guard.check(row, 0)
        with self.assertRaisesRegex(RuntimeError, 'only HOLD'):
            guard.check(row, 0)
        legacy = np.zeros((3, 3, 12), np.float32)
        legacy[..., 4] = 1
        row = dict(is_first=False, is_last=False, candidatevalid=np.ones(3), candidates=legacy.reshape(-1))
        guard = DecisionDataGuard(limit=2)
        guard.check(row, 0)
        with self.assertRaisesRegex(RuntimeError, 'only HOLD'):
            guard.check(row, 0)


if __name__ == '__main__':
    unittest.main()
