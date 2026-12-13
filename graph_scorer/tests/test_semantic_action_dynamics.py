"""C3 invariance uses the same latent state AND the same stochastic key."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parents[2] / 'third_party/dreamerv3'),
                str(Path(__file__).resolve().parents[1])]
from test_semantic_set_actor import observations
from test_semantic_set_agent import state_observations, spaces, small_config
import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
from c3_semantic_set import semantic_descriptor, semantic_descriptor_numpy
from c3_dreamerv3_graph_agent import SemanticActionV2RSSM, SemanticSetAgent


def next_latent(model, state, action):
    carry, (feat, _) = model.imagine(state, action, 1, False, single=True)
    return dict(deter=carry['deter'], stoch=carry['stoch'], logit=feat['logit'])


class SemanticDynamicsInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nn.COMPUTE_DTYPE = jnp.float32
        cls.obs = observations()
        cls.descriptor = semantic_descriptor_numpy(cls.obs)
        cls.state = dict(deter=np.random.default_rng(9).normal(size=(2, 32)).astype(np.float32),
                         stoch=np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4)).copy())
        cls.action = dict(plan=np.array([0, 2], np.int32),
                          _semantic=cls.descriptor[np.arange(2), [0, 2]])
        cls.model = SemanticActionV2RSSM({'plan': elements.Space(np.int32, (), 0, 5)},
            5, cls.descriptor.shape[-1], deter=32, hidden=32, stoch=4, classes=4,
            blocks=4, semantic_units=16, name='semantic_transition')
        fn = lambda state, action: next_latent(cls.model, state, action)
        cls.params = nj.init(fn)({}, cls.state, cls.action, seed=21)
        cls.fn = jax.jit(nj.pure(fn))

    def run_transition(self, action):
        return type(self).fn(self.params, self.state, action, seed=21)[1]

    def test_menu_permutation_preserves_deter_prior_and_sample(self):
        base = self.run_transition(self.action)
        for order in [np.random.default_rng(i).permutation(5) for i in range(20)]:
            changed = {k: np.take(value, order, 1) for k, value in self.obs.items()}
            moved = np.argsort(order)[self.action['plan']]
            context = semantic_descriptor_numpy(changed)
            action = dict(plan=moved.astype(np.int32), _semantic=context[np.arange(2), moved])
            np.testing.assert_array_equal(action['_semantic'], self.action['_semantic'])
            after = self.run_transition(action)
            for key in base:
                np.testing.assert_array_equal(after[key], base[key])

    def test_default_dynamics_does_not_read_slot_at_all(self):
        base = self.run_transition(self.action)
        after = self.run_transition(dict(_semantic=self.action['_semantic']))
        for key in base:
            np.testing.assert_array_equal(base[key], after[key])
        after = self.run_transition(dict(self.action, plan=np.array([4, 1], np.int32),
                                         candidate_entity_ids=np.array([1234, 5678], np.int32)))
        for key in base:
            np.testing.assert_array_equal(base[key], after[key])
        self.assertFalse(any('action_context' in key for key in self.params))

    def test_missing_or_wrong_width_semantics_fails_without_slot_fallback(self):
        with self.assertRaisesRegex(ValueError, 'selected physical descriptor'):
            self.run_transition(dict(plan=self.action['plan']))
        with self.assertRaisesRegex(ValueError, 'semantic action width'):
            self.run_transition(dict(self.action, _semantic=self.action['_semantic'][..., :64]))
        with self.assertRaisesRegex(ValueError, 'never predicts'):
            self.model.predict_action_contexts(self.state)

    def test_dynamics_remains_sensitive_to_actual_semantics(self):
        from test_semantic_candidate_abi import fixture, pack
        snapshot, plans, mission = fixture()
        physical = semantic_descriptor_numpy(pack(snapshot, plans, mission).learning_inputs())
        # Valid joint controls: A opens the door versus B opens the same door.
        first = np.repeat(physical[0:1], 2, axis=0)
        second = np.repeat(physical[1:2], 2, axis=0)
        before = self.run_transition(dict(plan=np.zeros(2, np.int32), _semantic=first))
        after = self.run_transition(dict(plan=np.ones(2, np.int32), _semantic=second))
        self.assertGreater(float(np.abs(np.asarray(before['deter']) - np.asarray(after['deter'])).max()), 1e-6)

    def test_observed_posterior_uses_the_same_semantic_action_path(self):
        tokens = np.random.default_rng(4).normal(size=(2, 12)).astype(np.float32)
        def observed(state, action):
            _, _, feat = self.model.observe(state, tokens, action,
                jnp.zeros(2, bool), training=False, single=True)
            return feat
        params = nj.init(observed)(dict(self.params), self.state, self.action, seed=12)
        run = jax.jit(nj.pure(observed))
        before = run(params, self.state, self.action, seed=12)[1]
        after = run(params, self.state, dict(self.action, plan=np.array([4, 1], np.int32)), seed=12)[1]
        for key in ('deter', 'stoch', 'logit'):
            np.testing.assert_array_equal(before[key], after[key])

    def test_unselected_candidates_and_capacity_do_not_change_action(self):
        smaller = {key: value[:, :3].copy() for key, value in self.obs.items()}
        selected = semantic_descriptor_numpy(smaller)[np.arange(2), self.action['plan']]
        np.testing.assert_array_equal(selected, self.action['_semantic'])
        for key in self.run_transition(self.action):
            np.testing.assert_array_equal(self.run_transition(dict(self.action, _semantic=selected))[key],
                                          self.run_transition(self.action)[key])

    def test_full_descriptor_numpy_matches_jax_and_ignores_hidden_values(self):
        self.assertEqual(self.descriptor.shape[-1], 676)
        np.testing.assert_array_equal(semantic_descriptor(self.obs), self.descriptor)
        changed = {key: value.copy() for key, value in self.obs.items()}
        changed['candidate_semantics'][~changed['candidate_semantic_known']] = np.nan
        np.testing.assert_array_equal(semantic_descriptor_numpy(changed), self.descriptor)

    def test_slot_ablation_is_explicit_and_detectably_slot_dependent(self):
        model = SemanticActionV2RSSM({'plan': elements.Space(np.int32, (), 0, 5)},
            5, 676, deter=32, hidden=32, stoch=4, classes=4, blocks=4,
            semantic_units=16, slot_id_ablation=True, name='slot_ablation')
        fn = lambda state, action: next_latent(model, state, action)
        params = nj.init(fn)({}, self.state, self.action, seed=21)
        run = jax.jit(nj.pure(fn))
        before = run(params, self.state, self.action, seed=21)[1]
        after = run(params, self.state, dict(self.action, plan=np.array([4, 1], np.int32)), seed=21)[1]
        self.assertGreater(float(np.abs(np.asarray(before['deter']) - np.asarray(after['deter'])).max()), 1e-6)


class SemanticDynamicsTrainingTests(unittest.TestCase):
    def test_replay_binds_previous_actions_before_and_after_context_cut(self):
        nn.COMPUTE_DTYPE = jnp.float32
        for offset in (0, 1):
            obs = state_observations(prefix=(1, 4))
            config = elements.Config(dict(small_config(), action_input='semantic_action_v2',
                                          semantic_action_units=16, replay_context=offset))
            model = object.__new__(SemanticSetAgent)
            model.__init__(spaces(obs, 2), {'plan': elements.Space(np.int32, (), 0, 5)}, config)
            data = dict(obs, plan=np.array([[0, 1, 2, 0]], np.int32),
                stepid=np.zeros((1, 4, 20), np.uint8), consec=np.zeros((1, 4), np.int32),
                **{'dyn/deter': np.zeros((1, 4, 64), np.float32),
                   'dyn/stoch': np.zeros((1, 4, 4, 4), np.float32)})
            changed = {key: value.copy() for key, value in data.items()}
            rng = np.random.default_rng(8)
            for time in range(4):
                order = rng.permutation(5)
                for key in obs:
                    if key.startswith('candidate_'):
                        changed[key][:, time] = np.take(data[key][:, time], order, axis=1)
                changed['plan'][0, time] = np.argsort(order)[data['plan'][0, time]]
            def previous(value):
                carry = model.init_train(1)
                _, _, actions, _ = model._apply_replay_context(carry, value)
                return actions['_semantic']
            run = jax.jit(nj.pure(previous))
            before = run({}, data, seed=0)[1]
            after = run({}, changed, seed=0)[1]
            self.assertEqual(before.shape, (1, 4 - offset, 676))
            np.testing.assert_array_equal(before, after)

    def test_world_loss_trains_semantic_encoder_without_slot_auxiliary_heads(self):
        nn.COMPUTE_DTYPE = jnp.float32
        obs = state_observations()
        config = elements.Config(dict(small_config(), action_input='semantic_action_v2', semantic_action_units=16))
        model = object.__new__(SemanticSetAgent)
        model.__init__(spaces(obs, 2), {'plan': elements.Space(np.int32, (), 0, 5)}, config)
        batch = dict(obs, _action_plan=np.zeros((1, 3), np.int32))
        def objective(value):
            carry = model.init_policy(1)
            selected = model._select_context(model._action_context(value), value['_action_plan'])
            previous = dict(plan=value['_action_plan'], _semantic=jnp.concatenate(
                (jnp.zeros_like(selected[:, :1]), selected[:, :-1]), 1))
            return model.loss(carry[:3], value, previous, False)
        params = jax.jit(nj.init(objective))({}, batch, seed=33)
        _, (loss, aux) = jax.jit(nj.pure(objective))(params, batch, seed=33)
        self.assertTrue(np.isfinite(float(loss)))
        self.assertNotIn('actsem', aux[2]['losses'])
        self.assertNotIn('candidatevalid', aux[2]['losses'])
        self.assertFalse(any('action_context' in key or 'candidatevalid_logit' in key for key in params))
        def gradient(value):
            return nj.grad(lambda x: objective(x)[0], model.dyn)(value)
        _, (_, _, grads) = jax.jit(nj.pure(gradient))(params, batch, seed=33)
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads)))
        action_grad = [g for key, g in grads.items() if 'semantic_action' in key]
        self.assertTrue(action_grad)
        self.assertGreater(sum(float(jnp.square(g).sum()) for g in action_grad), 0.)

    def test_precompiled_updates_keep_full_semantics_in_carry(self):
        obs = state_observations()
        config = dict(small_config(), action_input='semantic_action_v2', semantic_action_units=16)
        with tempfile.TemporaryDirectory() as directory:
            config.update(logdir=directory, seed=3, batch_size=1, batch_length=3,
                report_length=3, replica=0, replicas=1,
                jax=dict(platform='cpu', compute_dtype='float32', prealloc=False,
                         precompile=True, profiler=False, transfer_guard=False))
            agent = SemanticSetAgent(spaces(obs, 2),
                {'plan': elements.Space(np.int32, (), 0, 5)}, elements.Config(config))
            key = next(k for k in agent.params if 'dyn/semantic_action' in k and k.endswith('/kernel'))
            before = np.asarray(jax.device_get(agent.params[key])).copy()
            data = dict(obs, plan=np.zeros((1, 3), np.int32),
                        consec=np.zeros((1, 3), np.int32), stepid=np.zeros((1, 3, 20), np.uint8))
            stream = iter(agent.stream(iter([dict(data), dict(data), dict(data)])))
            carry = agent.init_train(1)
            for _ in range(2):
                carry, _, metrics = agent.train(carry, next(stream))
                self.assertEqual(carry[-1]['_semantic'].shape[-1], 676)
            after = np.asarray(jax.device_get(agent.params[key]))
            self.assertGreater(float(np.abs(after - before).max()), 0.)
            self.assertTrue(all(np.isfinite(float(value)) for value in metrics.values()))
            # Verify the property with UPDATED parameters, not just random initialization.
            state = dict(deter=np.zeros((1, 64), np.float32),
                         stoch=np.eye(4, dtype=np.float32)[None])
            action = dict(plan=np.array([0], np.int32),
                          _semantic=semantic_descriptor_numpy(obs)[:, 0, 0])
            transition = jax.jit(nj.pure(lambda s, a: next_latent(agent.model.dyn, s, a)))
            before = transition(agent.params, state, action, seed=7)[1]
            after = transition(agent.params, state, dict(action, plan=np.array([2], np.int32)), seed=7)[1]
            for field in ('deter', 'stoch', 'logit'):
                np.testing.assert_array_equal(before[field], after[field])


if __name__ == '__main__':
    unittest.main()
