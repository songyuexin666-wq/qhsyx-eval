"""Paired legacy/new structural comparison; never a task-performance result.

capture: one original teacher trajectory, both ABIs from each SAME boundary.
compare: independent seeded models; compare each model with its own permuted
input, not legacy latent values against unrelated new latent values.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def permute_menu(obs, order, mode):
    result = dict(obs)
    k = len(order)
    if mode == 'legacy':
        for key in ('candidates', 'candidatecontext'):
            value = np.asarray(obs[key])
            result[key] = np.take(value.reshape((value.shape[0], k, -1)), order, 1).reshape(value.shape)
        result['candidatevalid'] = np.take(obs['candidatevalid'], order, 1)
    else:
        for key in obs:
            if key.startswith('candidate_'):
                result[key] = np.take(obs[key], order, 1)
    return result


def capture(args):
    from c3_dreamerv3_habitat_env import make_env
    from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures
    from graph_scorer.c3.planning.canonical import canonical_bytes
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'cases').mkdir()
    manifest = dict(scope='same-boundary original training-pool capture', cases=[])
    for spec_path in args.specs:
        spec = json.loads(spec_path.read_text())
        if spec.get('task_origin') != 'original_benchmark_training_pool':
            raise ValueError('only original training-pool development specs allowed')
        kwargs = dict(spec['kwargs'], output=str(args.output / spec_path.stem),
                      candidate_abi='semantic_v2', gpu_device_id=1, seed=args.capture_seed)
        env = make_env(**kwargs)
        old = RawGraphFeatures(**{k: kwargs[k] for k in (
            'max_plans', 'max_nodes', 'max_frontiers', 'max_edges', 'max_topology') if k in kwargs})
        try:
            observation = env.reset()
            for step in range(args.steps):
                legacy = old(env.boundary, env.decision)
                semantic = {k: v for k, v in observation.items() if not k.startswith('log/')}
                for key in ('reward', 'is_first', 'is_last', 'is_terminal'):
                    legacy[key] = semantic[key]
                for key in ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask', 'frameage'):
                    np.testing.assert_array_equal(legacy[key], semantic[key])
                count = len(env.decision.plan_menu)
                np.testing.assert_array_equal(legacy['candidatevalid'].astype(bool), semantic['candidate_valid'])
                teacher = int(env.provider.observed_teacher_plan(seed=args.capture_seed, step=step))
                case_id = len(manifest['cases'])
                path = args.output / 'cases' / f'{case_id:03d}.npz'
                np.savez_compressed(path, **{f'legacy__{k}': v for k, v in legacy.items()},
                                    **{f'semantic__{k}': v for k, v in semantic.items()})
                signatures = [hashlib.sha256(canonical_bytes(plan.controls)).hexdigest()
                              for plan in env.decision.plan_menu]
                manifest['cases'].append(dict(case_id=case_id, task=spec_path.stem, step=step,
                    observation_sha256=env.boundary.identity,
                    specification_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                    candidate_count=count, capacity=env.encoder.max_plans, teacher_slot=teacher,
                    control_signatures=signatures, file=str(path.relative_to(args.output)),
                    file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
                print(json.dumps(dict(captured=case_id, task=spec_path.stem, step=step,
                                      candidates=count)), flush=True)
                observation = env.step(dict(reset=False, plan=np.int32(teacher)))
                if bool(observation['is_last']):
                    break
        finally:
            env.close()


def compare(args):
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import embodied.jax.nets as nn
    from c3_dreamerv3_graph_agent import GraphAgent, SemanticSetAgent
    from c3_semantic_set import semantic_argmax
    from verify_c2_policy import config_for
    jax.config.update('jax_platforms', 'cuda')
    assert jax.default_backend() == 'gpu', jax.devices()
    nn.COMPUTE_DTYPE = jnp.float32
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    cases = []
    for row in manifest['cases']:
        path = args.capture / row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['file_sha256']
        with np.load(path, allow_pickle=False) as data:
            observations = {mode: {k.split('__', 1)[1]: data[k][None]
                for k in data.files if k.startswith(mode + '__')} for mode in ('legacy', 'semantic')}
        cases.append((row, observations))
    report = dict(scope='paired untrained architecture sensitivity, not task performance',
        checkpoint=None, status='running', initialization_seeds=args.seeds, permutations_per_case=args.permutations,
        devices=[str(d) for d in jax.devices()], dtype='float32', cases=len(cases),
        same_boundary_both_abis=True, teacher_history_shared=True,
        capture_manifest_sha256=hashlib.sha256((args.capture / 'manifest.json').read_bytes()).hexdigest(),
        comparison_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Old/new models have independent parameters. Compare within-model permutation deltas only.',
        rows=[], summary={})
    for seed in args.seeds:
        for mode in ('legacy', 'semantic'):
            first = cases[0][1][mode]
            config = dict(config_for(args.output / f'{mode}_{seed}', seed,
                                     action_input='semantic_action_v2', platform='cuda'))
            config['actor_type'] = 'legacy_actor' if mode == 'legacy' else 'semantic_set'
            cls = GraphAgent if mode == 'legacy' else SemanticSetAgent
            model = object.__new__(cls)  # Raw Ninjax model, not a second wrapped trainer.
            obs_space = {k: elements.Space(v.dtype, v.shape[1:]) for k, v in first.items()}
            k = cases[0][0]['capacity']
            model.__init__(obs_space, {'plan': elements.Space(np.int32, (), 0, k)}, elements.Config(config))

            def scores(feat, obs):
                if mode == 'legacy':
                    return model._masked_policy(feat, 1, obs['candidatevalid'])['plan'].logits
                return model._set_policy(feat, obs)[1]['logits']

            def select(logits, obs):
                if mode == 'legacy':
                    return jnp.argmax(logits, -1), jnp.zeros(logits.shape[:-1], bool)
                return semantic_argmax(logits, obs)

            def infer(carry, obs):
                if carry is None:
                    carry = model.init_policy(1)
                enc, _, tokens = model.enc(carry[0], obs, obs['is_first'], False, single=True)
                dyn, _, feat = model.dyn.observe(carry[1], tokens, carry[-1], obs['is_first'],
                                                  False, single=True)
                logits = scores(feat, obs)
                chosen, unresolved = select(logits, obs)
                return (enc, dyn, carry[2], carry[-1]), dict(
                    tokens=tokens, feat=feat, logits=logits, chosen=chosen, unresolved=unresolved)

            def descriptor(obs, slot):
                contexts = obs['candidatecontext'] if mode == 'legacy' else model._action_context(obs)
                return model._select_context(contexts, slot)

            def transition(state, action):
                nxt, (feat, _) = model.dyn.imagine(state, action, 1, False, single=True)
                return dict(deter=nxt['deter'], stoch=nxt['stoch'], logit=feat['logit'])

            def initialize(obs):
                carry, out = infer(None, obs)
                action = dict(plan=jnp.zeros(1, jnp.int32), _semantic=descriptor(obs, jnp.zeros(1, jnp.int32)))
                transition(carry[1], action)
                return out

            params = jax.jit(nj.init(initialize))({}, jax.device_put(first), seed=seed)
            inferfn, scorefn, dynfn = (jax.jit(nj.pure(f)) for f in (infer, scores, transition))
            history, previous_task = None, None
            for case, observations in cases:
                if case['task'] != previous_task:
                    history = None
                    previous_task = case['task']
                obs = jax.device_put(observations[mode])
                key = jax.device_put(np.array([seed, 1000 + case['case_id']], np.uint32))
                _, (next_history, base) = inferfn(params, history, obs, seed=key)
                teacher = np.array([case['teacher_slot']], np.int32)
                action = dict(plan=teacher, _semantic=descriptor(obs, jax.device_put(teacher)))
                baseline_transition = dynfn(params, next_history[1], jax.device_put(action), seed=key)[1]
                valid = np.arange(k) < case['candidate_count']
                measured = dict(mode=mode, seed=seed, task=case['task'], case_id=case['case_id'],
                    candidates=case['candidate_count'], trials=0,
                    fixed_belief_logit_max_abs=0., fixed_belief_logit_abs_sum=0.,
                    e2e_logit_max_abs=0., e2e_logit_abs_sum=0., logit_elements=0,
                    state_token_max_abs=0., dynamics_deter_max_abs=0., dynamics_prior_max_abs=0.,
                    dynamics_sample_changed_trials=0, fixed_choice_same=0, e2e_choice_same=0,
                    fixed_choice_comparable=0, e2e_choice_comparable=0, unresolved_choices=0)
                measured.update(repeat_control_trials=5, repeat_state_token_max_abs=0.,
                                repeat_logit_max_abs=0.)
                for _ in range(5):
                    repeated = inferfn(params, history, obs, seed=key)[1][1]
                    measured['repeat_state_token_max_abs'] = max(measured['repeat_state_token_max_abs'],
                        float(np.abs(np.asarray(repeated['tokens']) - np.asarray(base['tokens'])).max()))
                    measured['repeat_logit_max_abs'] = max(measured['repeat_logit_max_abs'],
                        float(np.abs(np.asarray(repeated['logits']) - np.asarray(base['logits'])).max()))
                baseline_choice = int(base['chosen'][0])
                rng = np.random.default_rng(20261206 + case['case_id'])  # same permutations for all models/seeds
                for _ in range(args.permutations):
                    order = rng.permutation(k)
                    inverse = np.argsort(order)
                    changed = jax.device_put(permute_menu(observations[mode], order, mode))
                    fixed = scorefn(params, base['feat'], changed, seed=key)[1]
                    _, (_, end_to_end) = inferfn(params, history, changed, seed=key)
                    measured['trials'] += 1
                    for name, value in (('fixed_belief', fixed), ('e2e', end_to_end['logits'])):
                        aligned = np.asarray(value)[:, inverse]
                        error = np.abs(aligned[:, valid] - np.asarray(base['logits'])[:, valid])
                        measured[name + '_logit_max_abs'] = max(measured[name + '_logit_max_abs'], float(error.max()))
                        measured[name + '_logit_abs_sum'] += float(error.sum())
                    measured['logit_elements'] += int(valid.sum())
                    measured['state_token_max_abs'] = max(measured['state_token_max_abs'],
                        float(np.abs(np.asarray(base['tokens']) - np.asarray(end_to_end['tokens'])).max()))
                    for name, value in (('fixed', fixed), ('e2e', end_to_end['logits'])):
                        chosen, unresolved = select(value, changed)
                        if bool(base['unresolved'][0]) or bool(unresolved[0]):
                            measured['unresolved_choices'] += 1
                            continue
                        measured[name + '_choice_comparable'] += 1
                        moved_choice = int(order[int(chosen[0])])
                        measured[name + '_choice_same'] += int(
                            case['control_signatures'][moved_choice] == case['control_signatures'][baseline_choice])
                    moved = inverse[teacher].astype(np.int32)
                    changed_action = dict(plan=moved, _semantic=descriptor(changed, jax.device_put(moved)))
                    np.testing.assert_array_equal(action['_semantic'], changed_action['_semantic'])
                    after = dynfn(params, next_history[1], jax.device_put(changed_action), seed=key)[1]
                    for field, metric in (('deter', 'dynamics_deter_max_abs'), ('logit', 'dynamics_prior_max_abs')):
                        measured[metric] = max(measured[metric],
                            float(np.abs(np.asarray(after[field]) - np.asarray(baseline_transition[field])).max()))
                    measured['dynamics_sample_changed_trials'] += int(
                        not np.array_equal(after['stoch'], baseline_transition['stoch']))
                if mode == 'semantic':
                    for metric in ('fixed_belief_logit_max_abs', 'e2e_logit_max_abs', 'state_token_max_abs',
                                   'dynamics_deter_max_abs', 'dynamics_prior_max_abs'):
                        assert measured[metric] <= 1e-5, (metric, measured)
                    assert measured['dynamics_sample_changed_trials'] == 0
                    assert measured['fixed_choice_same'] == measured['fixed_choice_comparable']
                    assert measured['e2e_choice_same'] == measured['e2e_choice_comparable']
                history = (*next_history[:-1], jax.device_put(action))  # shared physical teacher history
                report['rows'].append(measured)
                (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps(measured), flush=True)
            del params, history, model, inferfn, scorefn, dynfn
            jax.clear_caches()

    for mode in ('legacy', 'semantic'):
        rows = [r for r in report['rows'] if r['mode'] == mode]
        trials = sum(r['trials'] for r in rows)
        summary = dict(trials=trials, unresolved_choices=sum(r['unresolved_choices'] for r in rows))
        for name in ('fixed_belief', 'e2e'):
            summary[name + '_logit_max_abs'] = max(r[name + '_logit_max_abs'] for r in rows)
            summary[name + '_logit_mean_abs'] = sum(r[name + '_logit_abs_sum'] for r in rows) / sum(r['logit_elements'] for r in rows)
        for name in ('fixed', 'e2e'):
            summary[name + '_choice_same'] = sum(r[name + '_choice_same'] for r in rows)
            summary[name + '_choice_comparable'] = sum(r[name + '_choice_comparable'] for r in rows)
            summary[name + '_choice_consistency'] = (summary[name + '_choice_same'] /
                summary[name + '_choice_comparable']) if summary[name + '_choice_comparable'] else None
        for metric in ('state_token_max_abs', 'dynamics_deter_max_abs', 'dynamics_prior_max_abs',
                       'repeat_state_token_max_abs', 'repeat_logit_max_abs'):
            summary[metric] = max(r[metric] for r in rows)
        summary['repeat_control_trials'] = sum(r['repeat_control_trials'] for r in rows)
        summary['dynamics_sample_changed_trials'] = sum(r['dynamics_sample_changed_trials'] for r in rows)
        report['summary'][mode] = summary
    report['status'] = 'passed'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('capture', 'compare'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--specs', type=Path, nargs='+')
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--capture-seed', type=int, default=20261203)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261203, 20261204, 20261205])
    parser.add_argument('--permutations', type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1 or args.permutations < 1 or not args.seeds:
        raise ValueError('positive budgets required')
    if args.mode == 'capture':
        if not args.specs:
            raise ValueError('--specs required')
        capture(args)
    else:
        if not args.capture:
            raise ValueError('--capture required')
        compare(args)


if __name__ == '__main__':
    main()
