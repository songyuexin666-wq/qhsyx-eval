"""C1 development acceptance: scripted Habitat runs, not learned-policy scores.

Uses current captured boundaries for permutation/reference checks. Never calls
capture/observe for auditing, and never opens frozen evaluation manifests.
"""
import argparse
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from c3_dreamerv3_habitat_env import make_env
from graph_scorer.c3.planning.candidate_semantics import tensorize_semantic_candidates
from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def remap(value, mapping):
    if isinstance(value, Enum):
        return value
    if isinstance(value, str):
        return mapping.get(value, value)
    if is_dataclass(value):
        return replace(value, **{f.name: remap(getattr(value, f.name), mapping) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(remap(v, mapping) for v in value)
    if isinstance(value, list):
        return [remap(v, mapping) for v in value]
    if isinstance(value, (set, frozenset)):
        return type(value)(remap(v, mapping) for v in value)
    if isinstance(value, dict):
        return {remap(k, mapping): remap(v, mapping) for k, v in value.items()}
    return value


def audit_boundary(env, seed):
    boundary, decision = env.boundary, env.decision
    snapshot, plans = decision.planning_snapshot, decision.plan_menu
    kwargs = dict(robot_ids=boundary.metadata['robot_ids'], max_plans=env.encoder.max_plans,
                  skill_state=boundary.metadata.get('skill_state'),
                  mission=decision.cycle_result.get('mission'))
    original = tensorize_semantic_candidates(snapshot, plans, **kwargs)
    rng = np.random.default_rng(seed)  # Audit owns an independent RNG.
    for _ in range(5):
        order = rng.permutation(len(plans))
        permuted = tensorize_semantic_candidates(snapshot, tuple(plans[i] for i in order), **kwargs)
        for key, value in original.features.items():
            np.testing.assert_array_equal(permuted.features[key][:len(plans)], value[order])
        assert [r['candidate_uid'] for r in permuted.audit['candidates']] == [
            original.audit['candidates'][i]['candidate_uid'] for i in order]
    ids = set()
    for binding in snapshot.bindings:
        ids.update((binding.binding_id, binding.target_id, binding.source_task_id, binding.conflict_key))
    for row in snapshot.robot_binding_routes:
        ids.update((row.route.route_id, row.route.corridor_id))
    for binding in snapshot.bindings:
        ids.update((binding.route.route_id, binding.route.corridor_id))
    for plan in plans:
        ids.add(plan.plan_id)
        for control in plan.controls:
            ids.update((control.binding_id, control.target_id))
    for task in getattr(kwargs['mission'], 'subtasks', ()):
        ids.add(task.task_id)
    ids.discard('')
    ids.discard(None)
    mapping = {identity: f'c1-remap-{i:05d}' for i, identity in enumerate(sorted(ids))}
    renamed = tensorize_semantic_candidates(remap(snapshot, mapping), remap(plans, mapping),
        **dict(kwargs, skill_state=remap(kwargs['skill_state'], mapping),
               mission=remap(kwargs['mission'], mapping)))
    for key in original.features:
        np.testing.assert_array_equal(original.features[key], renamed.features[key])
    # Both packers read the SAME captured boundary; no additional observations.
    legacy = RawGraphFeatures(max_plans=env.encoder.max_plans, max_nodes=32,
                             max_frontiers=96, max_edges=2048, max_topology=192)
    semantic = RawGraphFeatures(max_plans=env.encoder.max_plans, max_nodes=32,
                               max_frontiers=96, max_edges=2048, max_topology=192,
                               candidate_abi='semantic_v2')
    left, right = legacy(boundary, decision), semantic(boundary, decision)
    for key in ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask', 'frameage'):
        np.testing.assert_array_equal(left[key], right[key])
    count = len(plans)
    assert all(np.isfinite(value).all() for value in right.values())
    return dict(observation_sha256=boundary.identity, candidates=count,
                remapped_reference_count=len(mapping), permutation_trials=5,
                unknown_candidates=int(original.features['candidate_unknown'][:count].sum()),
                skills=dict(Counter(c.arm.value for plan in plans for c in plan.controls)),
                task_bindings=sum(bool(c['task_id']) for row in original.audit['candidates']
                                  for c in row['controls']),
                delivered_routes=sum(bool(c['route_id']) for row in original.audit['candidates']
                                     for c in row['controls']),
                schema_sha256=original.manifest['schema_sha256'])


def run(args, spec_path, abi):
    task = spec_path.stem
    root = args.output / task / abi
    root.mkdir(parents=True, exist_ok=False)
    spec = json.loads(spec_path.read_text())
    if spec.get('task_origin') != 'original_benchmark_training_pool':
        raise ValueError('primary acceptance requires original training-pool task specs')
    spec['kwargs'].update(output=str(root / 'habitat'), gpu_device_id=args.gpu,
                          candidate_abi=abi, seed=args.seed)
    write_json(root / 'development_spec.json', spec)
    env = make_env(**spec['kwargs'])
    rows, audits = [], []
    try:
        obs = env.reset()
        for step in range(args.max_segments):
            audits.append(audit_boundary(env, args.seed + step))
            slot = env.provider.observed_teacher_plan(seed=args.seed, step=step)
            phase = 'original_observed_teacher'
            plan = env.decision.plan_menu[slot]
            controls = [dict(robot=c.robot_id, skill=c.arm.value, target=c.target_id,
                             binding=c.binding_id) for c in plan.controls]
            obs = env.step(dict(reset=False, plan=np.int32(slot)))
            row = dict(step=step + 1, phase=phase, controls=controls, plan_id=plan.plan_id,
                       reward=float(obs['reward']), is_last=bool(obs['is_last']),
                       is_terminal=bool(obs['is_terminal']),
                       completed=sorted(env.provider.task_order.completed_task_ids),
                       skill_state=env.boundary.metadata['skill_state'])
            rows.append(row)
            with (root / 'execution.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(json.dumps(dict(task=task, abi=abi, step=step + 1, phase=phase,
                                 completed=row['completed']), ensure_ascii=False), flush=True)
            if row['is_last']:
                break
        audits.append(audit_boundary(env, args.seed + len(rows)))
        summary = dict(task=task, abi=abi, reference_only=True, segments=len(rows),
                       terminated=rows[-1]['is_terminal'], environment_ended=rows[-1]['is_last'],
                       stopped_at_acceptance_budget=not rows[-1]['is_last'],
                       execution_sha256=digest(rows), audits=audits,
                       return_sum=sum(row['reward'] for row in rows),
                       completed=rows[-1]['completed'])
        write_json(root / 'report.json', summary)
        return rows, summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--specs', nargs='+', type=Path, required=True,
                        help='unchanged original training-pool task definitions')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-segments', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    if args.max_segments < 1:
        parser.error('--max-segments must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(scope='C1 development ABI acceptance, not learned-policy performance', tasks={})
    write_json(args.output / 'report.json', report)
    try:
        for spec_path in args.specs:
            task = spec_path.stem
            legacy, left = run(args, spec_path, 'legacy_v1')
            semantic, right = run(args, spec_path, 'semantic_v2')
            same = legacy == semantic
            report['tasks'][task] = dict(paired_execution_exact_match=same,
                legacy_segments=len(legacy), semantic_segments=len(semantic),
                legacy_return=left['return_sum'], semantic_return=right['return_sum'],
                legacy_execution_sha256=left['execution_sha256'],
                semantic_execution_sha256=right['execution_sha256'],
                first_mismatch_step=next((i + 1 for i, (a, b) in enumerate(zip(legacy, semantic))
                                          if a != b), None))
            write_json(args.output / 'report.json', report)
            if not same:
                raise AssertionError(f'{task}: paired execution differs; see execution.jsonl')
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
