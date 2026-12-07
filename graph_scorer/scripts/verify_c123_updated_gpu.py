"""GPU full-optimizer smoke + updated-parameter invariance, NOT performance."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_semantic_set_agent import state_observations, spaces, small_config
from test_semantic_action_dynamics import next_latent
from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_semantic_set import semantic_argmax, semantic_descriptor_numpy, SET_KEYS
import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=2)
    parser.add_argument('--permutations', type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or args.updates < 2 or args.permutations < 1:
        raise ValueError('new output, >=2 updates, positive permutation count required')
    args.output.mkdir(parents=True)
    report = dict(scope='synthetic full optimizer GPU structure verification only',
                  status='running', trained_for_task_performance=False)
    try:
        obs = state_observations()
        config = dict(small_config(), action_input='semantic_action_v2', semantic_action_units=16)
        config.update(logdir=str(args.output), seed=3, batch_size=1, batch_length=3,
            report_length=3, replica=0, replicas=1,
            jax=dict(platform='cuda', compute_dtype='float32', prealloc=False,
                     precompile=True, profiler=False, transfer_guard=False))
        agent = SemanticSetAgent(spaces(obs, 2),
            {'plan': elements.Space(np.int32, (), 0, 5)}, elements.Config(config))
        assert jax.default_backend() == 'gpu', jax.devices()
        report.update(devices=[str(d) for d in jax.devices()], jax_version=jax.__version__,
                      dtype='float32', action_input='semantic_action_v2')
        tracked = {name: next(k for k in agent.params if fragment in k and k.endswith('/kernel'))
                   for name, fragment in [('candidate_encoder', 'pol/candidates'),
                                          ('shared_scorer', 'pol/scorer'),
                                          ('semantic_action_encoder', 'dyn/semantic_action')]}
        initial = {name: np.array(jax.device_get(agent.params[key]), copy=True)
                   for name, key in tracked.items()}
        data = dict(obs, plan=np.zeros((1, 3), np.int32),
                    consec=np.zeros((1, 3), np.int32), stepid=np.zeros((1, 3, 20), np.uint8))
        stream = iter(agent.stream(iter([dict(data) for _ in range(args.updates + 1)])))
        carry = agent.init_train(1)
        for _ in range(args.updates):
            carry, _, metrics = agent.train(carry, next(stream))
            assert carry[-1]['_semantic'].shape[-1] == 676
        assert all(np.isfinite(float(v)) for v in metrics.values())
        changes = {name: float(np.abs(np.asarray(jax.device_get(agent.params[key])) - initial[name]).max())
                   for name, key in tracked.items()}
        assert all(value > 0 for value in changes.values()), changes
        report.update(updates=int(agent.n_updates), max_parameter_change=changes)

        # Use trained parameters directly, not a stale policy replica.
        params = agent.params
        menu = {k: obs[k][:, 0] for k in SET_KEYS}
        state = dict(deter=np.zeros((1, 64), np.float32), stoch=np.eye(4, dtype=np.float32)[None])
        belief = jax.device_put(np.concatenate([state['deter'], state['stoch'].reshape(1, -1)], -1))
        state = jax.device_put(state)
        score = jax.jit(nj.pure(agent.model.pol))
        transition = jax.jit(nj.pure(lambda s, a: next_latent(agent.model.dyn, s, a)))
        seed = jax.device_put(np.array([0, 7], np.uint32))
        base = score(params, belief, jax.device_put(menu), seed=seed)[1]
        chosen, bad = semantic_argmax(base['logits'], menu)
        assert not np.asarray(bad).any()
        chosen = int(chosen[0])
        action = dict(plan=np.array([chosen], np.int32),
                      _semantic=semantic_descriptor_numpy(menu)[:, chosen])
        prior = transition(params, state, jax.device_put(action), seed=seed)[1]
        errors = {k: 0. for k in ('logits', 'value', 'uncertainty', 'deter', 'stoch', 'logit')}
        rng = np.random.default_rng(20261204)
        for _ in range(args.permutations):
            order = rng.permutation(5)
            moved_menu = {k: np.take(v, order, 1) for k, v in menu.items()}
            scores = score(params, belief, jax.device_put(moved_menu), seed=seed)[1]
            for key in ('logits', 'value', 'uncertainty'):
                expected = np.asarray(base[key])[:, order]
                errors[key] = max(errors[key], float(np.abs(np.asarray(scores[key]) - expected).max()))
                np.testing.assert_allclose(scores[key], expected, atol=1e-5, rtol=1e-5)
            selected, bad = semantic_argmax(scores['logits'], moved_menu)
            assert not np.asarray(bad).any() and order[int(selected[0])] == chosen
            moved = int(np.argsort(order)[chosen])
            moved_action = dict(plan=np.array([moved], np.int32),
                                _semantic=semantic_descriptor_numpy(moved_menu)[:, moved])
            np.testing.assert_array_equal(action['_semantic'], moved_action['_semantic'])
            after = transition(params, state, jax.device_put(moved_action), seed=seed)[1]
            for key in ('deter', 'stoch', 'logit'):
                errors[key] = max(errors[key], float(np.abs(np.asarray(after[key]) - np.asarray(prior[key])).max()))
                np.testing.assert_allclose(after[key], prior[key], atol=1e-6, rtol=1e-6)

        # Even deliberately injected audit labels/IDs cannot affect the scorer
        # or its action descriptor; the full Agent separately rejects extra keys.
        injected = dict(menu, precondition_label=np.ones((1, 5), np.int8),
            feasibility_label=np.zeros((1, 5), np.int8), outcome_label=-np.ones((1, 5), np.int8),
            candidate_entity_ids=np.full((1, 5, 3), 9999, np.int32))
        extra = score(params, belief, jax.device_put(injected), seed=seed)[1]
        for key in ('logits', 'value', 'uncertainty'):
            np.testing.assert_array_equal(base[key], extra[key])
        np.testing.assert_array_equal(semantic_descriptor_numpy(menu), semantic_descriptor_numpy(injected))
        report.update(status='passed', permutations=args.permutations, max_abs_error=errors,
                      physical_choice_invariant=True, audit_injection_ignored=True,
                      fixed_belief=True, common_dynamics_rng=True)
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
