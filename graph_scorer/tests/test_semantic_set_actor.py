"""C2 tests run in the pinned JAX learner environment (no Habitat needed)."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parents[2] / 'third_party/dreamerv3'),
                str(Path(__file__).resolve().parents[1])]
try:
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import embodied.jax.nets as nn
except ImportError as exc:
    raise unittest.SkipTest(f'C2 requires the pinned JAX learner environment: {exc}')

from c3_semantic_set import (SemanticSetPolicy, SET_KEYS, semantic_descriptor,
    semantic_argmax, fixed_action_context, fixed_action_context_numpy)


def observations(prefix=(2,), capacity=5):
    rng = np.random.default_rng(37)
    obs = {}
    for value, known, applicable, suffix in (
        ('candidate_semantics', 'candidate_semantic_known', 'candidate_semantic_applicable', (3, 47)),
        ('candidate_route_summary', 'candidate_route_known', 'candidate_route_applicable', (3, 12)),
        ('candidate_known_state', 'candidate_state_known', 'candidate_state_applicable', (3, 7)),
        ('candidate_resource_mask', 'candidate_resource_known', None, (3, 3, 3))):
        shape = (*prefix, capacity, *suffix)
        obs[value] = rng.normal(size=shape).astype(np.float32)
        obs[known] = rng.random(shape) > .3
        if applicable:
            obs[applicable] = rng.random(shape) > .2
    obs['candidate_valid'] = np.broadcast_to(np.arange(capacity) < 3, (*prefix, capacity)).copy()
    obs['candidate_unknown'] = np.ones((*prefix, capacity), bool)
    return obs


class SemanticSetActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nn.COMPUTE_DTYPE = jnp.float32
        cls.obs = observations()
        cls.belief = np.random.default_rng(4).normal(size=(2, 16)).astype(np.float32)
        cls.model = SemanticSetPolicy(units=16, name='test_set')
        cls.fn = jax.jit(nj.pure(cls.model))
        cls.params = nj.init(cls.model)({}, cls.belief, cls.obs, seed=17)

    def score(self, obs, belief=None):
        return type(self).fn(self.params, self.belief if belief is None else belief, obs, seed=0)[1]

    def test_permutation_equivariance_including_padding(self):
        original = self.score(self.obs)
        rng = np.random.default_rng(23)
        for _ in range(20):
            order = rng.permutation(5)
            reordered = {key: np.take(value, order, axis=1) for key, value in self.obs.items()}
            scores = self.score(reordered)
            for key in ('logits', 'value', 'uncertainty'):
                np.testing.assert_allclose(scores[key], np.asarray(original[key])[:, order], atol=1e-6, rtol=1e-5)
            np.testing.assert_array_equal(scores['has_valid'], original['has_valid'])
            chosen, unresolved = semantic_argmax(original['logits'], self.obs)
            chosen2, unresolved2 = semantic_argmax(scores['logits'], reordered)
            np.testing.assert_array_equal(order[np.asarray(chosen2)], chosen)
            self.assertFalse(np.asarray(unresolved).any() or np.asarray(unresolved2).any())

    def test_unknown_candidates_are_not_masked(self):
        scores = self.score(self.obs)
        self.assertTrue(np.isfinite(np.asarray(scores['logits'])[:, :3]).all())
        self.assertTrue((np.asarray(scores['logits'])[:, :3] > -1e29).all())
        self.assertTrue((np.asarray(scores['logits'])[:, 3:] < -1e29).all())

    def test_hidden_unknown_and_padding_values_cannot_affect_scores(self):
        changed = {key: value.copy() for key, value in self.obs.items()}
        for value, known, applicable in (
            ('candidate_semantics', 'candidate_semantic_known', 'candidate_semantic_applicable'),
            ('candidate_route_summary', 'candidate_route_known', 'candidate_route_applicable'),
            ('candidate_known_state', 'candidate_state_known', 'candidate_state_applicable'),
            ('candidate_resource_mask', 'candidate_resource_known', None)):
            missing = ~changed[known]
            if applicable:
                missing |= ~changed[applicable]
            changed[value][missing] = np.nan
            changed[value][:, 3:] = np.nan
        before, after = self.score(self.obs), self.score(changed)
        for key in ('logits', 'value', 'uncertainty'):
            np.testing.assert_array_equal(before[key], after[key])

    def test_reference_and_label_injection_is_ignored(self):
        extra = dict(self.obs, candidate_entity_ids=np.full((2, 5, 3), 999999),
                     feasibility_label=np.zeros((2, 5)), candidate_uid=np.arange(10).reshape(2, 5))
        np.testing.assert_array_equal(self.score(extra)['logits'], self.score(self.obs)['logits'])

    def test_shared_weights_generalize_candidate_count_and_batch_rank(self):
        short = {key: value[:, :3] for key, value in self.obs.items()}
        np.testing.assert_allclose(self.score(short)['logits'], self.score(self.obs)['logits'][:, :3], atol=1e-6)
        sequence = {key: np.repeat(value[:, None], 2, axis=1) for key, value in self.obs.items()}
        belief = np.repeat(self.belief[:, None], 2, axis=1)
        scores = self.score(sequence, belief)
        np.testing.assert_allclose(scores['logits'][:, 0], self.score(self.obs)['logits'], atol=1e-6)
        self.assertTrue((np.asarray(scores['uncertainty'])[:, :, :3] > 0).all())

    def test_ties_use_semantics_and_indistinguishable_ties_are_explicit(self):
        logits = jnp.zeros((2, 5))
        selected, bad = semantic_argmax(logits, self.obs)
        order = np.array([2, 4, 0, 3, 1])
        changed = {key: np.take(value, order, 1) for key, value in self.obs.items()}
        selected2, bad2 = semantic_argmax(logits, changed)
        np.testing.assert_array_equal(selected, order[np.asarray(selected2)])
        self.assertFalse(np.asarray(bad).any() or np.asarray(bad2).any())
        identical = {key: np.repeat(value[:, :1], 5, axis=1) for key, value in self.obs.items()}
        _, bad = semantic_argmax(logits, identical)
        self.assertTrue(np.asarray(bad).all())
        empty = dict(self.obs, candidate_valid=np.zeros((2, 5), bool))
        self.assertFalse(np.asarray(self.score(empty)['has_valid']).any())
        self.assertTrue(np.asarray(semantic_argmax(logits, empty)[1]).all())

    def test_dynamics_bridge_numpy_matches_jax(self):
        np.testing.assert_allclose(fixed_action_context_numpy(self.obs),
                                   fixed_action_context(self.obs), atol=2e-6, rtol=1e-5)

    def test_gradient_update_changes_scores_and_respects_padding(self):
        def loss(params):
            scores = type(self).fn(params, self.belief, self.obs, seed=0)[1]
            return -jax.nn.log_softmax(scores['logits'])[:, 0].mean()
        value, grads = jax.value_and_grad(loss)(self.params)
        norm = sum(float(jnp.square(g).sum()) for g in jax.tree.leaves(grads))
        self.assertGreater(norm, 0.)
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads)))
        updated = jax.tree.map(lambda p, g: p - .01 * g, self.params, grads)
        self.assertLess(float(loss(updated)), float(value))


if __name__ == '__main__':
    unittest.main()
