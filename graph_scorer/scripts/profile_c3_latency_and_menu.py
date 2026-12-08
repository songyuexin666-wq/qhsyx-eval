"""Strict menu coverage and synchronized semantic actor architecture profiling.

Examples (set PYTHONPATH to graph_scorer, scripts, third_party/dreamerv3):
  --output results/menu_profile_cpu_smoke.json
  --model-mode semantic_actor --platform cuda --output results/actor_gpu.json
  --snapshot-json snapshot.json --model-mode semantic_actor --platform cuda

Snapshot JSON is dataclasses.asdict(PlanningSnapshot), with enums as their values.
This is untrained actor-only timing, never end-to-end RSSM/worker latency or
evidence of trained-policy quality. Input belief is zero. Full-agent checkpoint
profiling must use the existing pin_checkpoint/make_agent integration when a
formal checkpoint becomes available.
"""
import argparse
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import types
import typing

import numpy as np

from graph_scorer.c3.planning.action_space import (
    MENU_CONTRACT_VERSION, enumerate_legal_plans, rank_plan_menu)
from graph_scorer.c3.planning.contracts import (
    INTERACTION_REQUEST_ARMS, BindingKind, PlanningSnapshot, RequestArm, RobotCapability, RouteFacts, SpatialBindingV3)
from graph_scorer.c3.planning.candidate_semantics import tensorize_semantic_candidates


def synchronize_tree(tree):
    """Wait for every async output leaf, including auxiliary outputs/state."""
    if isinstance(tree, dict):
        for value in tree.values():
            synchronize_tree(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            synchronize_tree(value)
    elif hasattr(tree, 'block_until_ready'):
        tree.block_until_ready()


def timing_summary(samples):
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('timing samples must be nonempty, finite and nonnegative')
    return dict(samples_ms=values.tolist(), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), percentile_method='linear',
                sample_count=len(values))


def measure(call, *, repeats, warmup=0, prepare=None):
    """Measure synchronized calls; optional fresh inputs are prepared untimed.

    D2H uses fresh device outputs each time, since repeatedly device_get'ing
    the same JAX array can measure its cached host value instead of a transfer.
    """
    if repeats < 1 or warmup < 0:
        raise ValueError('positive repeats and nonnegative warmup required')
    samples = []
    for index in range(warmup + repeats):
        inputs = prepare() if prepare is not None else None
        synchronize_tree(inputs)
        start = time.perf_counter_ns() if index >= warmup else None
        output = call(inputs) if prepare is not None else call()
        synchronize_tree(output)
        if start is not None:
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return dict(timing_summary(samples), warmup_iterations=warmup,
                synchronization='all_output_tree_leaves_before_timer_stop',
                input_preparation='excluded_and_synchronized' if prepare is not None else 'already_ready')


def menu_coverage(snapshot, capacities, *, max_candidates=None, max_atoms_per_robot=8):
    full = enumerate_legal_plans(snapshot, max_candidates=max_candidates)
    pruned = enumerate_legal_plans(snapshot, max_candidates=max_candidates,
                                   max_atoms_per_robot=max_atoms_per_robot)
    # An incomplete prefix is not an online menu: ranking it would bias both
    # counts and timings. Leave selected menus unavailable until complete.
    ranked = rank_plan_menu(snapshot, pruned.plans) if pruned.complete else None
    full_ids = {p.plan_id for p in full.plans}
    pruned_ids = {p.plan_id for p in pruned.plans}
    known = full.complete and pruned.complete
    by_k = {}
    for k in capacities:
        selected = {p.plan_id for p in ranked[:k]} if ranked is not None else None
        by_k[str(k)] = dict(selected_count=len(selected) if selected is not None else None,
            full_miss_fraction=(len(full_ids - selected) / len(full_ids) if known else None),
            k_pruning_missed_count=(len(pruned_ids - selected) if selected is not None else None),
            k_pruning_miss_fraction=(len(pruned_ids - selected) / len(pruned_ids)
                                     if selected is not None else None))
    bindings = {b.binding_id: b for b in snapshot.bindings}
    definitions = dict(
        interaction=('any member requests an interaction arm',
                     lambda p: any(m.request_arm in INTERACTION_REQUEST_ARMS for m in p.members)),
        joint=('more than one non-HOLD member', lambda p: len(p.members) > 1),
        coalition=('any member uses a binding requiring a coalition',
                   lambda p: any(bindings[m.binding_id].coalition_required for m in p.members)))
    def loss(denominator, selected, *, complete):
        if not complete:
            return dict(missed_count=None, miss_fraction=None, status='unknown_denominator')
        if selected is None:
            return dict(missed_count=None, miss_fraction=None, status='unknown_selection')
        missed = len(denominator - selected)
        return dict(missed_count=missed,
            miss_fraction=missed / len(denominator) if denominator else None,
            status='known' if denominator else 'empty_denominator')
    groups = {}
    for name, (definition, predicate) in definitions.items():
        full_group = {p.plan_id for p in full.plans if predicate(p)}
        pruned_group = {p.plan_id for p in pruned.plans if predicate(p)}
        atom = loss(full_group, pruned_group if pruned.complete else None, complete=full.complete)
        per_k = {}
        for k in capacities:
            selected = ({p.plan_id for p in ranked[:k] if predicate(p)}
                        if ranked is not None else None)
            k_loss = loss(pruned_group, selected, complete=pruned.complete)
            full_loss = loss(full_group, selected, complete=full.complete)
            per_k[str(k)] = dict(selected_count=len(selected) if selected is not None else None,
                **{'k_pruning_' + key: value for key, value in k_loss.items()},
                full_miss_fraction=full_loss['miss_fraction'],
                full_missed_count=full_loss['missed_count'], full_status=full_loss['status'])
        groups[name] = dict(definition=definition, groups_may_overlap=True,
            full_count=len(full_group) if full.complete else None,
            pruned_count=len(pruned_group) if pruned.complete else None,
            full_observed_count=len(full_group), pruned_observed_count=len(pruned_group),
            **{'atom_pruning_' + key: value for key, value in atom.items()}, by_k=per_k)
    return dict(menu_contract_version=MENU_CONTRACT_VERSION,
        full_set_complete=full.complete, full_set_total=full.total_candidates,
        full_set_retained_count=len(full.plans), full_set_observed_count=full.observed_candidates,
        atom_pruned_set_complete=pruned.complete, atom_pruned_set_total=pruned.total_candidates,
        atom_pruned_set_observed_count=pruned.observed_candidates,
        max_atoms_per_robot=max_atoms_per_robot, max_candidates=max_candidates,
        atom_pruning_missed_count=len(full_ids - pruned_ids) if known else None,
        atom_pruning_miss_fraction=len(full_ids - pruned_ids) / len(full_ids) if known else None,
        by_k=by_k, groups=groups)


def cpu_fixture():
    robots = tuple(RobotCapability(name, skill_profile=frozenset({'button_press'}))
                   for name in ('a', 'b', 'c'))
    bindings = tuple(SpatialBindingV3('binding-' + str(i), BindingKind.FRONTIER,
        'target-' + str(i), 'resource-' + str(i),
        RequestArm.PRESS if i == 6 else RequestArm.ASSIGN_FRONTIER,
        RouteFacts('route-' + str(i), 1., .2, distance_m=float(i + 1)),
        coalition_required=(i == 5)) for i in range(7))
    return PlanningSnapshot('cpu-fixture-v2', 1, robots, bindings)


def _decode(annotation, value):
    if value is None:
        return None
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return _decode(next(t for t in args if t is not type(None)), value)
    if origin in (tuple, list, frozenset):
        return origin(_decode(args[0], item) for item in value)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(value)
    if is_dataclass(annotation):
        hints = typing.get_type_hints(annotation)
        names = {f.name for f in fields(annotation)}
        if set(value) - names:
            raise ValueError('unknown snapshot fields: ' + str(set(value) - names))
        return annotation(**{key: _decode(hints[key], item) for key, item in value.items()})
    return value


def load_snapshot(path):
    return _decode(PlanningSnapshot, json.loads(Path(path).read_text()))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actor_profile(features, args, host_pipeline):
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import embodied.jax.nets as nn
    from c3_semantic_set import SemanticSetPolicy, semantic_argmax
    if args.platform == 'cuda' and jax.default_backend() != 'gpu':
        raise ValueError('CUDA requested but JAX is not using a GPU')
    nn.COMPUTE_DTYPE = jnp.float32
    # New model and JIT for EACH K; setup/compile excluded from samples.
    host_obs = {key: value[None] for key, value in features.items()}
    start = time.perf_counter_ns()
    obs = jax.device_put(host_obs)
    belief = jax.device_put(np.zeros((1, args.belief_width), np.float32))
    seed = jax.device_put(np.array([0, args.seed], np.uint32))
    model = SemanticSetPolicy(units=args.units, name='profile_set')
    params = nj.init(model)({}, belief, obs, seed=args.seed)
    synchronize_tree((obs, belief, seed, params))
    init_ms = (time.perf_counter_ns() - start) / 1e6
    score = jax.jit(nj.pure(model))
    start = time.perf_counter_ns()
    compiled = score.lower(params, belief, obs, seed=seed).compile()
    compile_ms = (time.perf_counter_ns() - start) / 1e6
    forward = lambda: compiled(params, belief, obs, seed=seed)
    timing = measure(forward, repeats=args.repeats, warmup=args.warmup)
    result = forward()
    synchronize_tree(result)
    choose = jax.jit(semantic_argmax)
    start = time.perf_counter_ns()
    choose_compiled = choose.lower(result[1]['logits'], obs).compile()
    selection_compile_ms = (time.perf_counter_ns() - start) / 1e6
    selection = measure(lambda: choose_compiled(result[1]['logits'], obs),
                        repeats=args.repeats, warmup=args.warmup)
    # Measure real transfers. D2H receives fresh output objects so JAX cannot
    # serve a previously cached host copy. The inference is untimed here.
    h2d = measure(lambda: jax.device_put(host_obs), repeats=args.repeats, warmup=args.warmup)
    def fresh_device_output():
        scores = forward()[1]
        return scores, choose_compiled(scores['logits'], obs)
    d2h = measure(jax.device_get, repeats=args.repeats, warmup=args.warmup,
                  prepare=fresh_device_output)
    def component_pipeline():
        current_host = {key:value[None] for key,value in host_pipeline().items()}
        current_obs = jax.device_put(current_host)
        scores = compiled(params, belief, current_obs, seed=seed)
        chosen = choose_compiled(scores[1]['logits'], current_obs)
        synchronize_tree((current_obs, scores, chosen))
        return jax.device_get((scores[1], chosen))
    component = measure(component_pipeline, repeats=args.repeats, warmup=args.warmup)
    return dict(initialization_and_transfer_ms=init_ms, compile_ms=compile_ms,
        selection_compile_ms=selection_compile_ms, actor_forward=timing,
        action_selection=selection, host_to_device=h2d, device_to_host=d2h,
        component_end_to_end=component, devices=[str(d) for d in jax.devices()],
        backend=jax.default_backend(), jax_version=jax.__version__,
        source_sha256=_sha(Path(__file__).with_name('c3_semantic_set.py')),
        checkpoint_sha256=None, model_evidence='untrained_architecture_only',
        zero_belief_input=True, dtype='float32', units=args.units,
        belief_width=args.belief_width, seed=args.seed,
        input_shapes={key:list(value.shape) for key,value in obs.items()},
        belief_shape=list(belief.shape), output_shapes={key:list(value.shape) for key,value in result[1].items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot-json', type=Path)
    parser.add_argument('--model-mode', choices=('none', 'semantic_actor'), default='none')
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--capacities', type=int, nargs='+', default=[8, 16, 32, 64])
    parser.add_argument('--max-atoms-per-robot', type=int, default=8)
    parser.add_argument('--max-candidates', type=int, default=100000)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--units', type=int, default=256)
    parser.add_argument('--belief-width', type=int, default=1024)
    args = parser.parse_args(argv)
    if min(args.capacities + [args.repeats, args.units, args.belief_width]) < 1 or args.warmup < 0:
        parser.error('positive capacities/repeats/model dimensions and nonnegative warmup required')
    os.environ['JAX_PLATFORMS'] = args.platform
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    start = time.perf_counter_ns()
    snapshot = load_snapshot(args.snapshot_json) if args.snapshot_json else cpu_fixture()
    setup_ms = (time.perf_counter_ns() - start) / 1e6
    coverage = menu_coverage(snapshot, args.capacities, max_candidates=args.max_candidates,
                            max_atoms_per_robot=args.max_atoms_per_robot)
    report = dict(schema='c3_menu_latency_v2', menu_contract_version=MENU_CONTRACT_VERSION,
        input_kind='supplied_planning_snapshot' if args.snapshot_json else 'cpu_fixture',
        snapshot_sha256=_sha(args.snapshot_json) if args.snapshot_json else None,
        snapshot_id=snapshot.snapshot_id, setup_ms=setup_ms, worker_reset_ms=None,
        graph_encoder_latency=None, rssm_latency=None, full_policy_latency=None,
        model_mode=args.model_mode, platform=args.platform,
        scope='menu + semantic tensorization + optional actor architecture; not end-to-end policy',
        timing_contract='exclusive stage samples; component_end_to_end is separately measured and overlaps all stages, never sum it with stages; coverage/setup/compile/warmup excluded',
        coverage=coverage, by_k={})
    if args.platform == 'cuda':
        load = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,utilization.gpu',
                               '--format=csv,noheader'], capture_output=True, text=True, check=False)
        report['gpu_load_before'] = load.stdout.strip() or load.stderr.strip()
    for k in args.capacities:
        if not coverage['atom_pruned_set_complete']:
            report['by_k'][str(k)] = dict(status='unavailable_incomplete_enumeration')
            continue
        enumerate_menu = lambda: enumerate_legal_plans(snapshot,
            max_atoms_per_robot=args.max_atoms_per_robot, max_candidates=args.max_candidates)
        enumerated = enumerate_menu()
        rank = lambda: rank_plan_menu(snapshot, enumerated.plans)[:k]
        menu = rank()
        def tensorize(plans):
            return tensorize_semantic_candidates(snapshot, plans,
                robot_ids=tuple(sorted(r.robot_id for r in snapshot.robots)), max_plans=k)
        batch = tensorize(menu)
        def host_pipeline():
            result = enumerate_menu()
            if not result.complete:
                raise RuntimeError('component pipeline enumeration incomplete')
            return tensorize(rank_plan_menu(snapshot, result.plans)[:k]).learning_inputs()
        row = dict(status='complete', valid_count=len(menu),
            legality_and_enumeration=measure(enumerate_menu, repeats=args.repeats, warmup=args.warmup),
            menu_ranking=measure(rank, repeats=args.repeats, warmup=args.warmup),
            semantic_tensorization=measure(lambda: tensorize(menu), repeats=args.repeats, warmup=args.warmup),
            actor=None, host_to_device=None, device_to_host=None)
        if args.model_mode == 'semantic_actor':
            row['actor'] = actor_profile(batch.learning_inputs(), args, host_pipeline)
            for key in ('host_to_device', 'device_to_host', 'component_end_to_end'):
                row[key] = row['actor'].pop(key)
            row['component_end_to_end_scope'] = 'enumerate+rank+semantic_tensorize+H2D+actor+selection+D2H'
        else:
            row['component_end_to_end'] = measure(host_pipeline, repeats=args.repeats, warmup=args.warmup)
            row['component_end_to_end_scope'] = 'enumerate+rank+semantic_tensorize (CPU only)'
        report['by_k'][str(k)] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), full_set_complete=coverage['full_set_complete'],
                         full_set_total=coverage['full_set_total'], capacities=args.capacities)))
    return report


if __name__ == '__main__':
    main()
