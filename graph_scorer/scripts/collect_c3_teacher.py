#!/usr/bin/env python3
"""Collect replay-ready rule-teacher episodes for interaction curricula."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import inspect

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import jax
import numpy as np

from graph_scorer.c3.world_model.crossfloor_data import (
    directional_targets_reached, floor_transitions)
from evaluate_c3_policy import make_agent
from c3_evaluation_contract import pin_checkpoint
from c3_training_provenance import freeze_worker_spec, teacher_generator, actual_reset
from evaluate_c3_world_model import file_sha256
from train_c3_dreamerv3_official import (
    WorkerEnv, _scene_pool, verify_upstream, worker_specs)


COLLECTION_SKILLS = (
    'HOLD', 'GOTO', 'OPEN', 'CLOSE', 'PRESS_BUTTON', 'PICK', 'PLACE',
    'CLIMB_STAIRS',
)


def _parse_skill_requirements(values):
    result = {}
    for value in values:
        try:
            name, raw_count = value.split('=', 1)
            name, count = name.strip().upper(), int(raw_count)
        except (AttributeError, ValueError) as error:
            raise ValueError(
                f'invalid skill quota {value!r}; use SKILL=COUNT') from error
        if name not in COLLECTION_SKILLS or count < 1 or name in result:
            raise ValueError(f'invalid or duplicate skill quota: {value!r}')
        result[name] = count
    return result


def _default_skill_requirements(scene_category):
    """Require actionable demonstrations before a targeted collection ends."""
    return {
        'elevator_multifloor': {'PRESS_BUTTON': 4},
        'openable_doors': {'OPEN': 4},
        'interactive_objects_cups': {'PICK': 4, 'PLACE': 4},
        'general_physical': {},
    }.get(scene_category, {})


def _new_skill_stats():
    return {skill: dict(attempts=0, successes=0, failures=0,
                        failure_reasons=Counter())
            for skill in COLLECTION_SKILLS}


def _update_skill_stats(stats, receipts):
    """Accumulate only executed physical receipts, preserving failure causes."""
    for receipt in receipts:
        skill = str(receipt.get('skill', '')).upper()
        if skill not in stats:
            continue
        stats[skill]['attempts'] += 1
        successful = (receipt.get('status') == 'completed'
                      and bool(receipt.get('effect')))
        if successful:
            stats[skill]['successes'] += 1
        else:
            stats[skill]['failures'] += 1
            reason = str(receipt.get('failure_reason') or 'unknown')
            stats[skill]['failure_reasons'][reason] += 1


def _serializable_skill_stats(stats):
    return {skill: dict(attempts=int(row['attempts']),
                        successes=int(row['successes']),
                        failures=int(row['failures']),
                        success_rate=(row['successes'] / row['attempts']
                                      if row['attempts'] else 0.0),
                        failure_reasons=dict(row['failure_reasons']))
            for skill, row in stats.items()}


def _requirements_met(stats, requirements):
    return all(stats[skill]['successes'] >= count
               for skill, count in requirements.items())


def _read_episode_receipts(path, episode_id):
    if not path.exists():
        return []
    result = []
    for line in path.open():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('episode_id') == episode_id:
            result.extend(row.get('receipts', {}).values())
    return result


def _force_previous_action(carry, observation, slot):
    contexts = np.asarray(observation['candidatecontext'], np.float32).reshape(
        len(observation['candidatevalid']), -1)
    previous = dict(carry[-1])
    previous['plan'] = jax.tree.map(
        lambda value: jax.device_put(
            np.full(value.shape, slot, np.int32), value.sharding),
        previous['plan'])
    previous['_semantic'] = jax.tree.map(
        lambda value: jax.device_put(
            np.broadcast_to(contexts[slot], value.shape).copy(),
            value.sharding),
        previous['_semantic'])
    return (*carry[:-1], previous)


def _model_state(output):
    result = {}
    for key, tail in (('dyn/deter', 1), ('dyn/stoch', 2)):
        array = np.asarray(output[key])
        trailing = array.shape[-tail:]
        if int(np.prod(array.shape[:-tail])) != 1:
            raise ValueError(f'expected one policy state for {key}: {array.shape}')
        result[key] = array.reshape(trailing).copy()
    return result


def _write_manifest(output, metadata, episodes, skill_stats, requirements):
    successful = [row for row in episodes if row['task_complete']]
    manifest = dict(**metadata, episodes=episodes,
                    completed_episode_count=len(episodes),
                    successful_crossings=sum(row['crossings'] for row in successful),
                    successful_up_crossings=sum(
                        row.get('up_crossings', 0) for row in successful),
                    successful_down_crossings=sum(
                        row.get('down_crossings', 0) for row in successful),
                    task_successes=sum(row['task_complete'] for row in episodes),
                    required_skill_successes=requirements,
                    skill_statistics=_serializable_skill_stats(skill_stats),
                    skill_requirements_met=_requirements_met(
                        skill_stats, requirements))
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')


def collect(args):
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'output must be new and empty: {output}')
    output.mkdir(parents=True)
    original = json.loads(args.worker_spec.read_text())
    if original.get('qualification') != 'habitat_observed_exploration':
        raise ValueError('collector requires the formal Habitat training spec')
    if original.get('kwargs', {}).get('candidate_abi', 'legacy_v1') != 'legacy_v1':
        raise ValueError('semantic teacher Replay collector/importer is unavailable')
    matches = [row for row in _scene_pool(original)
               if row['scene_id'] == args.scene_id
               and row.get('scene_category') == args.scene_category]
    if len(matches) != 1:
        raise ValueError(
            f'requested {args.scene_category} scene is absent from the training pool')
    assignment = matches[0]
    if not assignment.get('skill_targets'):
        raise ValueError('training scene has no structured interaction task')
    if (args.scene_category == 'elevator_multifloor'
            and not assignment.get('task_variants')):
        raise ValueError('elevator scene has no structured task variants')
    if args.variant_id:
        variants = [row for row in assignment['task_variants']
                    if row['variant_id'] == args.variant_id]
        if len(variants) != 1:
            raise ValueError('requested task variant is absent from the training scene')
        assignment = deepcopy(assignment)
        assignment.update(deepcopy(variants[0]))
        assignment['task_variants'] = deepcopy(variants)
    spec = deepcopy(original)
    spec.pop('scene_manifest', None)
    spec.pop('exclude_scene_ids', None)
    spec.pop('exclude_task_variant_ids', None)
    spec['worker_scenes'] = [assignment]
    spec['kwargs']['seed'] = args.seed
    spec = freeze_worker_spec(args.worker_spec, output, resolved=spec)
    worker_spec = worker_specs(spec, 1, 1, 0,
                               output_root=output / 'habitat')[0]
    worker = WorkerEnv(str(args.worker_python), worker_spec,
                       timeout=args.worker_timeout, threads=1)
    episodes = []
    skill_stats = _new_skill_stats()
    requirements = (args.required_skill or
                    _default_skill_requirements(args.scene_category))
    progress_path = output / 'collection_progress.jsonl'
    try:
        upstream = verify_upstream(args.upstream)
        import sys
        sys.path.insert(0, str(upstream))
        if getattr(args, 'model_free', False):
            pinned = agent = agent_sha = None
            obs_space = {key:value for key,value in worker.obs_space.items() if not key.startswith('log/')}
        else:
            pinned = pin_checkpoint(args.run.resolve(), output)
            agent, obs_space, agent_sha = make_agent(
                args.run.resolve(), output, worker, 'greedy', 'cpu', pinned=pinned)
        spaces = {key:dict(dtype=value.dtype.str, shape=list(value.shape))
                  for key, value in obs_space.items()}
        action_space = worker.act_space['plan']
        environment_source = Path(inspect.getfile(WorkerEnv)).with_name(
            'c3_dreamerv3_habitat_env.py')
        metadata = dict(schema='c3_training_teacher_replay_v1',
            source='training_scene_only', scene_id=args.scene_id,
            scene_category=args.scene_category,
            selected_variant_id=args.variant_id,
            worker_spec_path=str(output / 'worker_spec.json'),
            worker_spec_sha256=file_sha256(output / 'worker_spec.json'),
            worker_spec_inputs_path=str(output / 'worker_spec_inputs.json'),
            environment_source_sha256=file_sha256(environment_source),
            **teacher_generator(pinned),
            policy_impl_sha256=agent_sha,
            behavior='observed_task_progress_teacher_v1',
            seed=args.seed,
            behavior_seed=(args.seed if args.behavior_seed is None
                           else args.behavior_seed),
            max_segments=args.max_segments,
            nsr_schema=worker.worker_info.get('nsr_schema'),
            observation_spaces=spaces,
            action_space=dict(dtype=action_space.dtype.str,
                              shape=list(action_space.shape),
                              low=int(action_space.low), high=int(action_space.high)),
            replay_extras=(['dyn/deter', 'dyn/stoch'] if agent is not None else []))
        reward_path = output / 'habitat' / 'worker_000' / 'segment_rewards.jsonl'
        skill_path = output / 'habitat' / 'worker_000' / 'skill_receipts.jsonl'
        for index in range(args.max_episodes):
            observation = worker.step({'reset': True, 'plan': np.int32(0)})
            assignment_info = worker.worker_info.get('scene_assignment') or {}
            if assignment_info.get('scene_id') != args.scene_id:
                raise ValueError('worker rotated into a scene outside the training target')
            carry = agent.init_policy(1) if agent is not None else None
            observations = {key:[] for key in obs_space}
            extras = {'dyn/deter':[], 'dyn/stoch':[]} if agent is not None else {}
            actions = []
            for step in range(args.max_segments + 1):
                batch = {key:np.asarray(observation[key])[None] for key in obs_space}
                if agent is not None:
                    carry, _, policy_out = agent.policy(carry, batch, mode='eval')
                    state = _model_state(policy_out)
                for key in obs_space:
                    observations[key].append(np.asarray(observation[key]).copy())
                for key in extras:
                    extras[key].append(state[key])
                if bool(observation['is_last']) or step == args.max_segments:
                    actions.append(0)
                    break
                slot = worker.observed_teacher_plan(
                    seed=(args.seed if args.behavior_seed is None
                          else args.behavior_seed) + index,
                    step=step)
                if np.asarray(observation['candidatevalid'])[slot] <= .5:
                    raise ValueError('behavior chose a padded plan')
                actions.append(slot)
                if agent is not None:
                    carry = _force_previous_action(carry, observation, slot)
                observation = worker.step({'reset': False,
                                           'plan': np.int32(slot)})
            arrays = {f'obs__{key}':np.stack(values)
                      for key,values in observations.items()}
            arrays.update({f'extra__{key}':np.stack(values)
                           for key,values in extras.items()})
            arrays['plan'] = np.asarray(actions,np.int32)
            nsr_directory = worker.worker_info.get('nsr_directory')
            if nsr_directory:
                from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA
                metadata['nsr_target_schema']=NSR_TARGET_SCHEMA
                from graph_scorer.c3.world_model.nsr_delivered import teacher_supervision
                arrays.update({'extra__'+key:value for key,value in
                    teacher_supervision(nsr_directory,len(actions)).items()})
            path = output / f'episode_{index:03d}.npz'
            np.savez_compressed(path, **arrays)
            reward_rows = [json.loads(line) for line in reward_path.open()]
            episode_id = reward_rows[-1]['episode_id']
            selected_rewards = [row for row in reward_rows
                                if row['episode_id'] == episode_id]
            selected_skills = [json.loads(line)
                               for line in skill_path.open()] if skill_path.exists() else []
            selected_receipts = _read_episode_receipts(skill_path, episode_id)
            _update_skill_stats(skill_stats, selected_receipts)
            transitions = floor_transitions(selected_skills, episode_id)
            directions = Counter(row['direction'] for row in transitions)
            crossings = len(transitions)
            row = dict(file=path.name, sha256=file_sha256(path),
                scene_id=args.scene_id,
                variant_id=assignment_info.get('variant_id'),
                episode_seed=worker.worker_info.get('episode_seed'),
                observations=len(actions), transitions=len(actions)-1,
                task_complete=bool(sum(row['raw']['task_completion']
                                       for row in selected_rewards)),
                crossings=crossings, up_crossings=directions['up'],
                down_crossings=directions['down'],
                floor_transitions=transitions,
                final_floor_coverage=selected_rewards[-1]['floor_coverage_fraction'],
                failure_reason=selected_rewards[-1]['failure_reason'])
            row.update(actual_reset(dict(worker.worker_info,
                scene_id=args.scene_id, variant_id=assignment_info.get('variant_id'))))
            episodes.append(row)
            _write_manifest(output, metadata, episodes, skill_stats, requirements)
            progress = dict(
                cycle=(len(episodes) - 1) // args.cycle_episodes + 1,
                episode_count=len(episodes), latest_episode=row['file'],
                requirements=requirements,
                requirements_met=_requirements_met(skill_stats, requirements),
                skill_statistics=_serializable_skill_stats(skill_stats))
            with progress_path.open('a') as stream:
                stream.write(json.dumps(progress, ensure_ascii=False) + '\n')
            if len(episodes) % args.cycle_episodes == 0:
                (output / f"cycle_{len(episodes) // args.cycle_episodes:04d}.json").write_text(
                    json.dumps(progress, indent=2, ensure_ascii=False) + '\n')
            print(json.dumps(dict(index=index, **row), ensure_ascii=False), flush=True)
            directional_ok = (args.scene_category != 'elevator_multifloor' or
                directional_targets_reached(
                    episodes, args.target_crossings,
                    args.target_up_crossings, args.target_down_crossings))
            if directional_ok and _requirements_met(skill_stats, requirements):
                break
        if args.scene_category == 'elevator_multifloor':
            if not directional_targets_reached(
                    episodes, args.target_crossings,
                    args.target_up_crossings, args.target_down_crossings):
                raise RuntimeError('collection did not reach requested directional crossings')
        if not _requirements_met(skill_stats, requirements):
            missing = {skill: count - skill_stats[skill]['successes']
                       for skill, count in requirements.items()
                       if skill_stats[skill]['successes'] < count}
            raise RuntimeError(
                f'collection did not reach skill quotas: {missing}; '
                f'statistics={_serializable_skill_stats(skill_stats)}')
        if not requirements and not any(row['task_complete'] for row in episodes):
            raise RuntimeError('collection did not complete the requested interaction task')
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument('--model-free', action='store_true',
                        help='collect observed rule actions without a model or inherited cache')
    parser.add_argument('--worker-spec', type=Path, required=True)
    parser.add_argument('--worker-python', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene-id', default='g1_simple_two_floor_elevator')
    parser.add_argument('--scene-category',
                        choices=('elevator_multifloor', 'openable_doors',
                                 'interactive_objects_cups'),
                        default='elevator_multifloor')
    parser.add_argument('--target-crossings', type=int, default=12)
    parser.add_argument('--target-up-crossings', type=int, default=0)
    parser.add_argument('--target-down-crossings', type=int, default=0)
    parser.add_argument('--variant-id')
    parser.add_argument('--max-episodes', type=int, default=24)
    parser.add_argument('--max-segments', type=int, default=64)
    parser.add_argument('--worker-timeout', type=int, default=900)
    parser.add_argument('--seed', type=int, default=20260914)
    parser.add_argument('--behavior-seed', type=int,
                        help='separate deterministic tie-break seed for the teacher')
    parser.add_argument('--required-skill', action='append', default=[],
                        metavar='SKILL=COUNT',
                        help='successful physical skill rows required before collection ends')
    parser.add_argument('--cycle-episodes', type=int, default=4,
                        help='write a collection cycle snapshot every N episodes')
    args = parser.parse_args()
    try:
        args.required_skill = _parse_skill_requirements(args.required_skill)
    except ValueError as error:
        parser.error(str(error))
    if (min(args.target_crossings, args.target_up_crossings,
            args.target_down_crossings) < 0
            or min(args.max_episodes, args.max_segments, args.worker_timeout) < 1
            or args.cycle_episodes < 1
            or (args.scene_category == 'elevator_multifloor' and
                max(args.target_crossings, args.target_up_crossings,
                    args.target_down_crossings) < 1)):
        parser.error('collection limits must be positive')
    collect(args)


if __name__ == '__main__':
    main()
