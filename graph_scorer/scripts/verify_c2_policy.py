"""Untrained C2 integration/E0 checks on original DEVELOPMENT task specs.

No final-test manifests or pretrained checkpoints are loaded. This checks
real candidate sets, fixed-belief equivariance and executor IPC, not return.
"""
import argparse
import hashlib
import json
from pathlib import Path

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
from ruamel.yaml import YAML

from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_semantic_set import SET_KEYS, semantic_argmax, semantic_descriptor
from train_c3_dreamerv3_official import WorkerEnv, same_spaces


def config_for(output, seed, action_input='legacy_identity_semantic', slot_id_ablation=False,
               platform='cpu'):
    upstream = Path(__file__).resolve().parents[2] / 'third_party/dreamerv3/dreamerv3/configs.yaml'
    raw = YAML(typ='safe').load(upstream.read_text())
    config = dict(elements.Config(raw['defaults']).update(raw['size1m']).agent)
    # A small, explicitly untrained CPU model for interface checks only.
    config['dyn'] = dict(config['dyn'])
    config['dyn']['rssm'] = dict(config['dyn']['rssm'], deter=64, hidden=32, stoch=4, classes=4, blocks=4)
    for key in ('enc', 'dec'):
        config[key] = dict(config[key])
        config[key]['simple'] = dict(config[key]['simple'], units=32, layers=1)
    for key in ('rewhead', 'conhead', 'policy', 'value'):
        config[key] = dict(config[key], units=32, layers=1)
    config.update(set_units=32, actor_type='semantic_set', teacher_bc_scale=0.,
        action_input=action_input, slot_id_ablation=slot_id_ablation,
        logdir=str(output), seed=seed, batch_size=1, batch_length=3, report_length=3,
        replay_context=0, replica=0, replicas=1, imag_length=2, imag_last=2,
        jax=dict(platform=platform, compute_dtype='float32', prealloc=False,
                 precompile=False, profiler=False, transfer_guard=False))
    return elements.Config(config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--specs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--action-input', choices=('legacy_identity_semantic', 'semantic_action_v2'),
                        default='legacy_identity_semantic')
    parser.add_argument('--check-dynamics', action='store_true')
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.steps < 1 or (args.output.exists() and any(args.output.iterdir())):
        raise ValueError('positive steps and new output directory required')
    if args.check_dynamics and args.action_input != 'semantic_action_v2':
        raise ValueError('the semantic dynamics invariant requires semantic_action_v2')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(untrained_initialization=True, checkpoint=None,
        action_input=args.action_input, slot_id_ablation=False, platform=args.platform,
        max_abs_error=dict(logits=0., value=0., uncertainty=0., deter=0., stoch=0., logit=0.),
        scope=('C3 fixed-belief dynamics + C2 E0 on original development tasks'
               if args.check_dynamics else 'C2 original-development E0 and IPC only'), tasks={})
    agent, obs_spaces = None, None
    try:
        for path in args.specs:
            spec = json.loads(path.read_text())
            if spec.get('task_origin') != 'original_benchmark_training_pool':
                raise ValueError('original training-pool development task required')
            spec['kwargs'].update(candidate_abi='semantic_v2', seed=args.seed,
                                  output=str(args.output / path.stem / 'habitat'), gpu_device_id=1)
            worker = WorkerEnv(args.worker_python, spec, timeout=600, threads=1)
            try:
                spaces = {k: v for k, v in worker.obs_space.items() if not k.startswith('log/')}
                if agent is None:
                    obs_spaces = spaces
                    agent = SemanticSetAgent(spaces, {k: v for k, v in worker.act_space.items() if k != 'reset'},
                                             config_for(args.output, args.seed, args.action_input,
                                                        platform=args.platform))
                    report['devices'] = [str(d) for d in jax.devices()]
                    if args.platform == 'cuda' and jax.default_backend() != 'gpu':
                        raise AssertionError('CUDA verification requires actual GPU execution')
                elif not same_spaces(obs_spaces, spaces):
                    raise ValueError('development tasks changed ABI spaces')
                carry = agent.init_policy(1)
                observation = worker.step(dict(reset=True, plan=np.int32(0)))
                rows = []
                scorefn = jax.jit(nj.pure(agent.model.pol))
                choosefn = jax.jit(semantic_argmax)
                def transition(state, action):
                    carry, (feat, _) = agent.model.dyn.imagine(
                        state, action, 1, training=False, single=True)
                    return dict(deter=carry['deter'], stoch=carry['stoch'], logit=feat['logit'])
                dynamicsfn = jax.jit(nj.pure(transition))
                score_seed = jax.device_put(np.array([0, 0], np.uint32))
                rng = np.random.default_rng(args.seed)
                for step in range(args.steps):
                    batch = {k: np.asarray(observation[k])[None] for k in spaces}
                    if any('label' in k or 'evidence' in k for k in batch):
                        raise AssertionError('audit data leaked into learner observations')
                    if not batch['candidate_valid'].any():
                        raise ValueError('empty candidate set')
                    carry, actions, outputs = agent.policy(carry, batch, mode='eval')
                    if any(np.asarray(outputs[k]).any() for k in ('log/empty_candidates', 'log/unresolved_semantic_tie')):
                        raise ValueError('no unique semantic selection; no action submitted')
                    belief = jax.device_put(outputs['log/belief'])
                    menu = {k: batch[k] for k in SET_KEYS}
                    _, base = scorefn(agent.policy_params, belief, jax.device_put(menu), seed=score_seed)
                    np.testing.assert_allclose(jax.device_get(base['logits']), outputs['log/policy_logits'], atol=1e-5, rtol=1e-5)
                    chosen = int(actions['plan'][0])
                    if args.check_dynamics:
                        prior_state = jax.device_put(dict(
                            deter=outputs['log/belief_deter'], stoch=outputs['log/belief_stoch']))
                        descriptor = jax.device_get(jax.jit(semantic_descriptor)(jax.device_put(menu)))
                        action = dict(plan=np.array([chosen], np.int32),
                                      _semantic=descriptor[:, chosen])
                        _, base_transition = dynamicsfn(agent.policy_params, prior_state,
                                                         jax.device_put(action), seed=score_seed)
                    for _ in range(5):
                        order = rng.permutation(menu['candidate_valid'].shape[-1])
                        changed = {k: np.take(value, order, axis=1) for k, value in menu.items()}
                        changed_device = jax.device_put(changed)
                        _, scored = scorefn(agent.policy_params, belief, changed_device, seed=score_seed)
                        for key in ('logits', 'value', 'uncertainty'):
                            expected = np.take(jax.device_get(base[key]), order, axis=1)
                            report['max_abs_error'][key] = max(report['max_abs_error'][key],
                                float(np.abs(jax.device_get(scored[key]) - expected).max()))
                            np.testing.assert_allclose(jax.device_get(scored[key]),
                                np.take(jax.device_get(base[key]), order, axis=1), atol=1e-5, rtol=1e-5)
                        slot, bad = jax.device_get(choosefn(scored['logits'], changed_device))
                        if bad.any() or int(order[int(slot[0])]) != chosen:
                            raise AssertionError('physical action changed under menu permutation')
                        if args.check_dynamics:
                            moved = int(np.flatnonzero(order == chosen)[0])
                            changed_descriptor = jax.device_get(jax.jit(semantic_descriptor)(changed_device))
                            changed_action = dict(plan=np.array([moved], np.int32),
                                                  _semantic=changed_descriptor[:, moved])
                            np.testing.assert_array_equal(action['_semantic'], changed_action['_semantic'])
                            _, after = dynamicsfn(agent.policy_params, prior_state,
                                                  jax.device_put(changed_action), seed=score_seed)
                            for key in ('deter', 'stoch', 'logit'):
                                report['max_abs_error'][key] = max(report['max_abs_error'][key],
                                    float(np.abs(jax.device_get(after[key]) -
                                                 jax.device_get(base_transition[key])).max()))
                                np.testing.assert_allclose(jax.device_get(after[key]),
                                    jax.device_get(base_transition[key]), atol=1e-6, rtol=1e-6)
                    rows.append(dict(step=step, slot=chosen,
                        valid=int(menu['candidate_valid'].sum()), permutation_trials=5,
                        dynamics_trials=(5 if args.check_dynamics else 0),
                        unknown=int((menu['candidate_valid'] & menu['candidate_unknown']).sum())))
                    print(json.dumps(dict(task=path.stem, **rows[-1])), flush=True)
                    observation = worker.step(dict(reset=False, plan=np.int32(chosen)))
                    if bool(observation['is_last']):
                        break
                report['tasks'][path.stem] = dict(steps=len(rows), rows=rows,
                    specification_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            finally:
                worker.close()
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
