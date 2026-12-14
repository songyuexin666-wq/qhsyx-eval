#!/usr/bin/env python3
"""Freeze observed Habitat trajectories and audit JAX Dreamer open-loop forecasts.

Collection uses a deterministic observation-only behavior policy. Scoring loads
an immutable dataset and a checkpoint; it never executes Habitat or writes to
replay. Report horizons are 1, 5, 10, and 20 decision segments.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from c3_evaluation_contract import (file_sha256, pin_checkpoint, verify_checkpoint, load_checkpoint,
    validate_checkpoint_audit, horizon_valid_counts, aggregate_openloop_metrics, code_identity)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode()


def choose_observed_plan(observation, step, burnin, seed):
    """Prefer legal task skills after a fixed history prefix.

    This reads only the same candidate tensor and mask delivered to the policy.
    It cannot access simulator target poses, facility state, or future outcomes.
    """
    semantic = 'candidate_valid' in observation
    mask_key = 'candidate_valid' if semantic else 'candidatevalid'
    valid = np.flatnonzero(np.asarray(observation[mask_key]) > .5)
    if not len(valid):
        raise ValueError('frozen behavior received no valid joint plan')
    plans = len(observation[mask_key])
    if semantic:
        from graph_scorer.c3.planning.candidate_semantics import SKILLS, SEMANTIC_FIELDS
        tensor = np.asarray(observation['candidate_semantics'], np.float32)
        skills = tensor[..., :len(SKILLS)]
        skill, present = skills.argmax(-1), skills.sum(-1) > .5
        hold_index = SKILLS.index('HOLD')
        interaction = np.isin(skill, [SKILLS.index(s) for s in ('OPEN', 'CLOSE', 'PRESS', 'PICK', 'PLACE')]) & present
        task_bound = (tensor[..., SEMANTIC_FIELDS.index('task_bound')] > .5) & present
    else:
        tensor = np.asarray(observation['candidates'], np.float32).reshape(plans, 3, -1)
        skill = tensor[:, :, 4:12].argmax(-1)
        present = tensor[:, :, 4:12].sum(-1) > .5
        hold_index = 0
        interaction = np.isin(skill, (2, 3, 4, 5, 6)) & present
        task_bound = (tensor[:, :, 3] > .5) & present
    if step < burnin - 1:
        hold = valid[np.all((skill == hold_index) | ~present, axis=1)[valid]]
        if len(hold):
            return int(hold[0])
    # OPEN/CLOSE/PRESS/PICK/PLACE receive the largest score. This makes rare
    # observed effects evaluable without using a privileged scripted action.
    nonhold = (skill != hold_index) & present
    score = (100 * interaction.sum(-1) + 30 * task_bound.sum(-1)
             + 3 * nonhold.sum(-1))
    best = valid[score[valid] == score[valid].max()]
    rng = np.random.default_rng([int(seed), int(step)])
    return int(rng.choice(best))


def collect(args):
    from train_c3_dreamerv3_official import WorkerEnv, worker_specs
    from c3_evaluation_contract import observation_sha256

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'frozen output must be new and empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.worker_spec.read_text())
    spec = deepcopy(spec)
    spec = worker_specs(spec, 1, 1, 0)[0]
    spec['kwargs']['output'] = str(output / 'habitat_receipts')
    worker = WorkerEnv(str(args.worker_python), spec,
                       timeout=args.worker_timeout, threads=1)
    episode_rows = []
    try:
        space_rows = {key: dict(dtype=space.dtype.str, shape=list(space.shape))
                      for key, space in worker.obs_space.items()
                      if not key.startswith('log/')}
        for episode in range(args.episodes):
            observation = worker.step({'reset': np.asarray(True),
                                       'plan': np.asarray(0, np.int32)})
            initial_observation_sha256 = observation_sha256(observation, space_rows)
            observations = {key: [np.asarray(observation[key]).copy()]
                            for key in space_rows}
            actions = []
            for step in range(args.max_segments):
                slot = choose_observed_plan(
                    observation, step, args.burnin, args.seed + episode)
                actions.append(slot)
                observation = worker.step({'reset': np.asarray(False),
                                           'plan': np.asarray(slot, np.int32)})
                for key in observations:
                    observations[key].append(np.asarray(observation[key]).copy())
                if bool(observation['is_last']):
                    break
            arrays = {f'obs__{key}': np.stack(value)
                      for key, value in observations.items()}
            arrays['plan'] = np.asarray(actions + [0], np.int32)
            path = output / f'episode_{episode:03d}.npz'
            np.savez_compressed(path, **arrays)
            sidecars={}
            if worker.worker_info.get('nsr_directory'):
                import shutil
                source=Path(worker.worker_info['nsr_directory'])
                destination=output/f'nsr_episode_{episode:03d}'
                shutil.copytree(source,destination)
                sidecars=dict(nsr_directory=destination.name,nsr_sidecars={
                    str(p.relative_to(output)):file_sha256(p) for p in destination.iterdir() if p.is_file()})
            assignment = deepcopy(worker.worker_info.get('scene_assignment') or {})
            episode_rows.append(dict(
                file=path.name, sha256=file_sha256(path), **sidecars,
                observations=len(actions) + 1, transitions=len(actions),
                terminal=bool(observation['is_terminal']),
                scene_id=assignment.get('scene_id', worker.current_scene),
                variant_id=assignment.get('variant_id'),
                worker_seed=worker.worker_info.get('seed'),
                episode_seed=worker.worker_info.get('episode_seed'),
                spawn_center_xyz=worker.worker_info.get('spawn_center_xyz'),
                robot_spawns_xyz=worker.worker_info.get('robot_spawns_xyz'),
                protocol_episode_id=assignment.get('protocol_episode_id'),
                condition_id=assignment.get('condition_id'),
                semantic_seed=worker.worker_info.get('semantic_seed'),
                interaction_failure_seed=worker.worker_info.get('interaction_failure_seed'),
                semantic_noise=worker.worker_info.get('semantic_noise'),
                interaction_failure_probability=worker.worker_info.get('interaction_failure_probability'),
                initial_observation_sha256=initial_observation_sha256,
                spawn_resolution_distance_m=worker.worker_info.get(
                    'spawn_resolution_distance_m')))
    finally:
        worker.close()
    manifest = dict(
        schema='c3_frozen_observed_openloop', seed=int(args.seed),
        burnin=int(args.burnin), max_horizon=20,
        behavior='deterministic_observation_only_task_skill_priority_v2',
        worker_spec_sha256=file_sha256(args.worker_spec),
        observation_spaces=space_rows,
        action_space=dict(dtype='<i4', shape=[], low=0,
                          high=int(worker.act_space['plan'].high)),
        episodes=episode_rows,
        training_replay_excluded=True,
        protocol=('actual prefix posterior; recorded future joint actions and their '
                  'dispatch-time descriptors; prior-only future observations'))
    manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(output), frozen_sha256=manifest['frozen_sha256'],
                          episodes=episode_rows), indent=2, ensure_ascii=False))


def verify_dataset(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    if not isinstance(manifest, dict) or 'frozen_sha256' not in manifest:
        raise ValueError('invalid frozen holdout manifest')
    expected = manifest.pop('frozen_sha256')
    actual = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    manifest['frozen_sha256'] = expected
    if actual != expected:
        raise ValueError('frozen holdout manifest hash mismatch')
    episodes = manifest.get('episodes')
    if not isinstance(episodes, list) or not episodes:
        raise ValueError('invalid frozen holdout episodes')
    for row in episodes:
        if not isinstance(row, dict) or not isinstance(row.get('file'), str):
            raise ValueError('invalid frozen episode entry')
        episode = (directory / row['file']).resolve()
        if (directory not in episode.parents or not episode.is_file()
                or file_sha256(episode) != row.get('sha256')):
            raise ValueError(f"frozen episode hash mismatch: {row['file']}")
    if manifest.get('nsr_derivation'):
        from c3_nsr_evaluation import verify_derivation
        verify_derivation(directory,manifest)
    return directory, manifest


def padded_episode(path, spaces, length):
    with np.load(path, allow_pickle=False) as data:
        obs = {key: np.asarray(data[f'obs__{key}']) for key in spaces}
        plan = np.asarray(data['plan'], np.int32)
    rows = len(plan)
    if rows > length:
        obs = {key: value[:length] for key, value in obs.items()}
        plan = plan[:length]
        rows = length
    if rows < length:
        padding = length - rows
        obs = {key: np.concatenate([
            value, np.repeat(value[-1:], padding, axis=0)], axis=0)
               for key, value in obs.items()}
        obs['is_first'][rows:] = False
        obs['is_last'][rows:] = True
        obs['is_terminal'][rows:] = True
        plan = np.concatenate([plan, np.zeros(padding, np.int32)])
    return obs, plan


def add_training_only_report_fields(batch, agent_spaces):
    """Satisfy checkpoint training extras without changing frozen observations."""
    if 'teacher_mask' in agent_spaces:
        batch['teacher_mask'] = np.zeros_like(batch['plan'], dtype=np.bool_)
    for key,space in agent_spaces.items():
        if key.startswith('nsr_next_') or key in ('nsr_execution_label','nsr_execution_mask'):
            fill=0 if np.dtype(space.dtype).kind=='b' or key=='nsr_execution_label' else -1
            batch[key]=np.full((*batch['plan'].shape,*space.shape),fill,dtype=space.dtype)
    return batch


def score(args):
    os.environ['JAX_PLATFORMS'] = args.platform
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    dataset, manifest = verify_dataset(args.dataset)
    audit = None
    if args.require_independent:
        from c3_holdout_audit import validate_independence
        audit = validate_independence(manifest, required_scope=args.independence_scope)
        if str(dataset) != audit['dataset']:
            raise ValueError('audit belongs to another holdout dataset')
        if str(args.run.resolve()) not in audit['source_runs']:
            raise ValueError('evaluated run is not covered by the independence audit')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'evaluation output must be new and empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    pinned = pin_checkpoint(args.run, output, getattr(args, 'checkpoint_id', None))
    if audit is not None:
        validate_checkpoint_audit(pinned, audit)
    from train_c3_dreamerv3_official import verify_upstream
    upstream = verify_upstream(args.upstream)
    sys.path.insert(0, str(upstream))
    import elements
    from c3_dreamerv3_graph_agent import create_graph_agent

    spaces = {key: elements.Space(np.dtype(row['dtype']), tuple(row['shape']))
              for key, row in manifest['observation_spaces'].items()}
    action = manifest['action_space']
    act_space = {'plan': elements.Space(
        np.dtype(action['dtype']), tuple(action['shape']),
        int(action['low']), int(action['high']))}
    length = (max(row['observations'] for row in manifest['episodes'])
              if args.audit_full_episode else
              manifest['burnin'] + manifest['max_horizon'])
    config = elements.Config.load(pinned['config_path']).update(
        logdir=str(args.output.resolve()), replay_context=0,
        batch_size=args.batch_size,
        batch_length=length,
        report_length=length,
        **{'jax.platform': args.platform, 'jax.prealloc': False})
    actor_type = getattr(config.agent, 'actor_type', 'legacy_actor')
    if actor_type == 'legacy_actor' and manifest['burnin'] != min(8, length - 1):
        raise ValueError('legacy forecast prefix is fixed at min(8, length - 1); dataset burnin differs')
    agent = create_graph_agent(spaces, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed, jax=config.jax,
        batch_size=config.batch_size, batch_length=config.batch_length,
        replay_context=config.replay_context, report_length=config.report_length,
        replica=0, replicas=1,
        audit_select_recall=args.audit_full_episode))
    nsr_audit=None
    if bool(getattr(config.agent,'nsr_schema','')):
        from c3_nsr_evaluation import validate_binding
        nsr_audit=validate_binding(args.run,pinned,getattr(args,'nsr_experiment',None),manifest,dict(config.agent))
    load_checkpoint(elements, agent, pinned)
    if nsr_audit is not None:
        from c3_nsr_evaluation import evaluate_dataset
        metrics=evaluate_dataset(agent,dataset,manifest,seed=int(config.seed))
        verify_checkpoint(pinned)
        result=dict(schema='c3_nsr_openloop_report_v1',checkpoint=pinned,nsr_audit=nsr_audit,
            frozen_sha256=manifest['frozen_sha256'],metrics=metrics,**code_identity())
        (output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,allow_nan=False))
        return

    episodes = [padded_episode(dataset / row['file'], spaces, length)
                for row in manifest['episodes']]
    if len(episodes) % args.batch_size:
        raise ValueError('frozen episode count must divide by evaluation batch size')
    reports = []
    for offset in range(0, len(episodes), args.batch_size):
        rows = episodes[offset:offset + args.batch_size]
        batch = {key: np.stack([row[0][key] for row in rows]) for key in spaces}
        batch['plan'] = np.stack([row[1] for row in rows])
        add_training_only_report_fields(batch, agent.spaces)
        batch['consec'] = np.broadcast_to(
            np.arange(length, dtype=np.int32), (args.batch_size, length)).copy()
        batch['stepid'] = np.zeros((args.batch_size, length, 20), np.uint8)
        def repeat_batch():
            while True:
                yield batch
        with closing(iter(agent.stream(repeat_batch()))) as stream:
            _, metrics = agent.report(agent.init_report(args.batch_size), next(stream))
        reports.append({key: float(np.asarray(value))
                        for key, value in metrics.items()
                        if (np.asarray(value).shape == ()
                            and np.issubdtype(np.asarray(value).dtype, np.number))})
    aggregate = aggregate_openloop_metrics(reports)
    eligible = horizon_valid_counts(episodes, manifest['burnin'])
    evaluated = {str(h): aggregate.get(f'openloop/h{h}/valid_count')
                 for h in (1, 5, 10, 20)}
    availability = {str(h): ('available' if evaluated[str(h)] else
        'no_valid_windows' if evaluated[str(h)] == 0 else
        'configured_actor_has_no_forecast_interface') for h in (1, 5, 10, 20)}
    for h in (1, 5, 10, 20):
        if evaluated[str(h)] is None:
            aggregate[f'openloop/h{h}/valid_count'] = None
            for field in ('reward_mae', 'continue_accuracy', 'active_base_symlog_rmse',
                          'candidatecontext_rmse', 'graphmask/f1', 'candidatevalid/f1'):
                aggregate[f'openloop/h{h}/{field}'] = None
    for batch_report in reports:
        for key in batch_report:
            if not key.startswith('openloop/') or key.endswith(('valid_count', 'facility_node_count', '/tp', '/fp', '/fn')):
                continue
            horizon = '/'.join(key.split('/')[:2])
            weight = 'facility_node_count' if '/facility_' in key else 'valid_count'
            if not batch_report.get(f'{horizon}/{weight}', 0):
                batch_report[key] = None
    verify_checkpoint(pinned)
    result = dict(
        schema='c3_frozen_openloop_report',
        frozen_sha256=manifest['frozen_sha256'],
        independence=manifest.get('independence'),
        checkpoint=pinned, checkpoint_id=pinned['id'],
        checkpoint_agent_sha256=pinned['agent_sha256'],
        checkpoint_latest=pinned['id'], actor_type=actor_type,
        eligible_window_counts=eligible, evaluated_window_counts=evaluated,
        eligible_prefix_length=manifest['burnin'],
        forecast_prefix_length=(manifest['burnin'] if any(
            value is not None for value in evaluated.values()) else None),
        forecast_availability=availability, **code_identity(),
        episode_count=len(episodes), batch_size=args.batch_size,
        metrics=aggregate, batches=reports)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'report.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    collect_parser = subparsers.add_parser('collect')
    collect_parser.add_argument('--worker-python', type=Path, required=True)
    collect_parser.add_argument('--worker-spec', type=Path, required=True)
    collect_parser.add_argument('--output', type=Path, required=True)
    collect_parser.add_argument('--episodes', type=int, default=8)
    collect_parser.add_argument('--max-segments', type=int, default=28)
    collect_parser.add_argument('--burnin', type=int, default=8)
    collect_parser.add_argument('--seed', type=int, default=20270000)
    collect_parser.add_argument('--worker-timeout', type=int, default=900)
    score_parser = subparsers.add_parser('score')
    score_parser.add_argument(
        '--upstream', type=Path,
        default=Path(__file__).resolve().parents[2] / 'third_party' / 'dreamerv3')
    score_parser.add_argument('--run', type=Path, required=True)
    score_parser.add_argument('--nsr-experiment',type=Path,help='Required immutable NSR checkpoint/rule/KB experiment binding')
    score_parser.add_argument('--checkpoint-id', help='completed save id; defaults to latest selected once')
    score_parser.add_argument('--dataset', type=Path, required=True)
    score_parser.add_argument('--output', type=Path, required=True)
    score_parser.add_argument('--batch-size', type=int, default=4)
    score_parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    score_parser.add_argument('--audit-full-episode', action='store_true',
                              help='Include later observed states in posterior-only audits')
    score_parser.add_argument('--independence-scope', choices=('scene_disjoint', 'task_disjoint'),
                              default='scene_disjoint')
    score_parser.add_argument('--require-independent', action='store_true',
                              help='reject a holdout without the SHA-256 independence audit')
    args = parser.parse_args()
    if args.command == 'collect':
        if min(args.episodes, args.max_segments, args.burnin) < 1:
            parser.error('collection counts must be positive')
        if args.burnin + 20 > args.max_segments + 1:
            parser.error('max segments must provide burnin + 20 observations')
        collect(args)
    else:
        score(args)


if __name__ == '__main__':
    main()
