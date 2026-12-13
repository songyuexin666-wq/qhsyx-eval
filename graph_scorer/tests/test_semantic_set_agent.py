"""State encoder and full RSSM/imagination loss smoke tests for C2."""
import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parents[2] / 'third_party/dreamerv3'),
                str(Path(__file__).resolve().parents[1])]
from test_semantic_set_actor import observations
import jax
import jax.numpy as jnp
import ninjax as nj
import elements
from ruamel.yaml import YAML
import embodied.jax.nets as nn
from c3_dreamerv3_graph_agent import GraphEncoder, SemanticSetAgent


def state_observations(prefix=(1, 3)):
    obs = observations(prefix)
    rng = np.random.default_rng(7)
    obs.update(graphnodes=rng.normal(size=(*prefix, 6 * 70)).astype(np.float32),
               graphmask=np.ones((*prefix, 6), np.float32),
               graphtypes=np.broadcast_to(np.array([0, 0, 0, 6, 6, 1], np.float32), (*prefix, 6)).copy(),
               graphedges=np.zeros((*prefix, 4), np.float32),
               edgemask=np.zeros((*prefix, 1), np.float32), frameage=np.zeros((*prefix, 6), np.float32),
               reward=np.zeros(prefix, np.float32), is_first=np.zeros(prefix, bool),
               is_last=np.zeros(prefix, bool), is_terminal=np.zeros(prefix, bool))
    obs['is_first'][..., 0] = True
    return obs


def spaces(obs, prefix_dims):
    return {key: elements.Space(value.dtype, value.shape[prefix_dims:]) for key, value in obs.items()}


def small_config():
    path = Path(__file__).resolve().parents[2] / 'third_party/dreamerv3/dreamerv3/configs.yaml'
    defaults = YAML(typ='safe').load(path.read_text())['defaults']['agent']
    config = dict(defaults)
    config['dyn'] = dict(config['dyn'])
    config['dyn']['rssm'] = dict(config['dyn']['rssm'], deter=64, hidden=32, stoch=4, classes=4, blocks=4)
    for key in ('enc', 'dec'):
        config[key] = dict(config[key])
        config[key]['simple'] = dict(config[key]['simple'], units=32, layers=1, depth=4)
    for key in ('rewhead', 'conhead', 'policy', 'value'):
        config[key] = dict(config[key], units=32, layers=1)
    config.update(set_units=16, teacher_bc_scale=0., replay_context=0,
                  imag_length=2, imag_last=2)
    return elements.Config(config)


class SemanticSetAgentTests(unittest.TestCase):
    def test_unknown_future_schema_is_rejected_before_initialization(self):
        obs = state_observations()
        schema = spaces(obs, 2)
        schema['candidate_applicability_known'] = elements.Space(bool, (5, 3, 47))
        model = object.__new__(SemanticSetAgent)
        with self.assertRaisesRegex(ValueError, 'schema mismatch'):
            model.__init__(schema, {'plan': elements.Space(np.int32, (), 0, 5)}, small_config())

    def test_wrapped_agent_initializes_and_performs_optimizer_updates(self):
        obs = state_observations()
        config = dict(small_config())
        with tempfile.TemporaryDirectory() as directory:
            config.update(logdir=directory, seed=19, batch_size=1, batch_length=3,
                report_length=3, replica=0, replicas=1,
                jax=dict(platform='cpu', compute_dtype='float32', prealloc=False,
                         precompile=True, profiler=False, transfer_guard=False))
            agent = SemanticSetAgent(spaces(obs, 2),
                {'plan': elements.Space(np.int32, (), 0, 5)}, elements.Config(config))
            key = next(k for k in agent.params if 'pol/candidates' in k and k.endswith('/kernel'))
            before = np.asarray(jax.device_get(agent.params[key])).copy()
            data = dict(obs, plan=np.zeros((1, 3), np.int32),
                        consec=np.zeros((1, 3), np.int32), stepid=np.zeros((1, 3, 20), np.uint8))
            carry = agent.init_train(1)
            stream = iter(agent.stream(iter([dict(data), dict(data), dict(data)])))
            metrics = {}
            for _ in range(2):
                carry, _, metrics = agent.train(carry, next(stream))
            after = np.asarray(jax.device_get(agent.params[key]))
            self.assertGreater(float(np.abs(after - before).max()), 0.)
            self.assertTrue(all(np.isfinite(float(value)) for value in metrics.values()))
            self.assertEqual(int(agent.n_updates), 2)

    def test_state_encoder_does_not_read_candidate_menu(self):
        nn.COMPUTE_DTYPE = jnp.float32
        obs = state_observations()
        encoder = GraphEncoder(spaces(obs, 2), units=16, layers=1, state_only=True, name='state_test')
        fn = lambda value: encoder({}, value, value['is_first'], False)[-1]
        params = nj.init(fn)({}, obs, seed=0)
        run = jax.jit(nj.pure(fn))
        original = run(params, obs, seed=0)[1]
        changed = dict(obs)
        for key in tuple(obs):
            if key.startswith('candidate_'):
                changed[key] = np.flip(obs[key], axis=2).copy()
        np.testing.assert_array_equal(original, run(params, changed, seed=0)[1])
        # No candidate feature is required at all on the state path.
        state_only = {k: v for k, v in obs.items() if not k.startswith('candidate_')}
        np.testing.assert_array_equal(original, run(params, state_only, seed=0)[1])

    def test_full_loss_and_gradients_include_candidate_encoder(self):
        nn.COMPUTE_DTYPE = jnp.float32
        obs = state_observations()
        model = object.__new__(SemanticSetAgent)  # Test the raw model under Ninjax.
        model.__init__(spaces(obs, 2), {'plan': elements.Space(np.int32, (), 0, 5)}, small_config())
        batch = dict(obs, _action_plan=np.zeros((1, 3), np.int32))
        def objective(value):
            carry = model.init_policy(1)
            previous = dict(plan=jnp.zeros((1, 3), jnp.int32),
                            _semantic=jnp.zeros((1, 3, 64), jnp.float32))
            return model.loss(carry[:3], value, previous, training=False)
        params = jax.jit(nj.init(objective))({}, batch, seed=11)
        run = jax.jit(nj.pure(objective))
        _, (total, auxiliary) = run(params, batch, seed=11)
        self.assertTrue(np.isfinite(float(total)))
        losses, metrics = auxiliary[2]['losses'], auxiliary[3]
        for key in ('policy', 'value', 'candidate_td', 'actsem', 'graphnodes'):
            self.assertIn(key, losses)
            self.assertTrue(np.isfinite(np.asarray(losses[key])).all())
        self.assertEqual(float(metrics['imag/invalid_action_rate']), 0.)
        self.assertEqual(float(metrics['imag/frozen_current_pool']), 1.)
        # Only trainable parameters are differentiated; normalization state
        # and frozen slow targets are excluded by Ninjax module selection.
        def gradient(value):
            return nj.grad(lambda x: objective(x)[0], model.pol)(value)
        _, (value, _, grads) = jax.jit(nj.pure(gradient))(params, batch, seed=11)
        self.assertTrue(np.isfinite(float(value)))
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads)))
        self.assertTrue(any('candidates' in key for key in grads))
        self.assertGreater(sum(float(jnp.square(g).sum()) for g in jax.tree.leaves(grads)), 0.)


if __name__ == '__main__':
    unittest.main()
