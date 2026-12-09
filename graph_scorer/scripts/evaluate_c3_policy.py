#!/usr/bin/env python3
"""Evaluate a saved policy on the fixed, unseen Habitat holdout episodes.

This is an online task score. It complements evaluate_c3_world_model.py's
open-loop prediction score and never adds holdout transitions to replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from evaluate_c3_world_model import choose_observed_plan, file_sha256, verify_dataset
from train_c3_dreamerv3_official import WorkerEnv, worker_specs, verify_upstream

SKILL_STATE_WIDTH = 26


def observation_sha256(observation, keys):
    digest = hashlib.sha256()
    for key in sorted(keys):
        value = np.ascontiguousarray(observation[key])
        digest.update(key.encode() + b'\0')
        digest.update(value.dtype.str.encode() + b'\0')
        digest.update(json.dumps(value.shape).encode() + b'\0')
        digest.update(value.tobytes())
    return digest.hexdigest()


def verify_episode_start(dataset, reference, spaces, actual_hash):
    path = (dataset / reference['file']).resolve()
    if dataset.resolve() not in path.parents:
        raise ValueError('frozen episode path escapes the dataset')
    with np.load(path, allow_pickle=False) as episode:
        expected = {key: episode[f'obs__{key}'][0] for key in spaces}
    if observation_sha256(expected, spaces) != actual_hash:
        raise ValueError('initial observation differs from the frozen trajectory')


def observed_candidate_audit(observation):
    """Classify legal button plans from the delivered action and graph ABI."""
    if 'candidate_valid' in observation:
        from graph_scorer.c3.planning.candidate_semantics import SKILLS
        valid = np.flatnonzero(np.asarray(observation['candidate_valid']))
        semantics = np.asarray(observation['candidate_semantics'])
        press = [int(i) for i in valid if semantics[i, :, SKILLS.index('PRESS')].any()]
        return dict(valid_plan_count=len(valid), press_slots=press,
                    call_slots=None, select_slots=None,
                    facility_action_audit='unavailable_in_semantic_r1')
    valid = np.flatnonzero(np.asarray(observation['candidatevalid']) > .5)
    plans = len(observation['candidatevalid'])
    candidates = np.asarray(observation['candidates'], np.float32).reshape(
        plans, 3, -1)
    mask = np.asarray(observation['graphmask'])
    node_width = len(observation['graphnodes']) // len(mask)
    nodes = np.asarray(observation['graphnodes'], np.float32).reshape(
        len(mask), node_width)
    types = np.asarray(observation['graphtypes'])
    # This lightweight evaluator runs without PyTorch, so its constant is
    # cross-checked against the producer in a regression test.
    # FACILITY_ACTIONS=('NONE','CALL','SELECT') occupies offsets 12:15.
    state_start = node_width - SKILL_STATE_WIDTH
    if state_start < 0:
        raise ValueError('graph node width cannot contain skill state')
    press, call, select = [], [], []
    for slot in valid:
        control = candidates[slot, 0]  # Only G1 supports PRESS_BUTTON.
        if control[8] <= .5:
            continue
        press.append(int(slot))
        target = int(control[0])
        if (control[1] <= .5 or target < 0 or target >= len(mask)
                or mask[target] <= .5 or types[target] != 6):
            continue
        if nodes[target, state_start + 13] > .5:
            call.append(int(slot))
        if nodes[target, state_start + 14] > .5:
            select.append(int(slot))
    return dict(valid_plan_count=len(valid), press_slots=press,
                call_slots=call, select_slots=select)


def resolve_actor_checkpoint(run, checkpoint_id=None):
    checkpoint_id = checkpoint_id or (run / 'ckpt/latest').read_text().strip()
    if not checkpoint_id or Path(checkpoint_id).name != checkpoint_id or checkpoint_id in {'.', '..'}:
        raise ValueError('invalid checkpoint ID')
    directory = run / 'ckpt' / checkpoint_id
    return directory, file_sha256(directory / 'agent.pkl'), file_sha256(run / 'config.yaml')


def make_agent(run, output, worker, action_selection, policy_platform, checkpoint_binding=None):
    import elements
    import c3_dreamerv3_graph_agent as agent_module

    checkpoint_dir, checkpoint_sha256, config_sha256 = (
        resolve_actor_checkpoint(run) if checkpoint_binding is None else checkpoint_binding)

    obs_space = {key: value for key, value in worker.obs_space.items()
                 if not key.startswith('log/')}
    act_space = {key: value for key, value in worker.act_space.items()
                 if key != 'reset'}
    config = elements.Config.load(str(run / 'config.yaml')).update(
        logdir=str(output),
        **{'jax.platform': policy_platform, 'jax.prealloc': False,
           'jax.profiler': False})
    if file_sha256(run / 'config.yaml') != config_sha256:
        raise ValueError('actor config changed during loading')
    nested = dict(config)
    nested['jax'] = dict(config.jax)
    nested['jax']['precompile'] = False
    config = elements.Config(nested)
    actor_class = (agent_module.SemanticSetAgent if getattr(config.agent, 'actor_type', 'legacy_actor')
                   == 'semantic_set' else agent_module.GraphAgent)
    if action_selection == 'greedy' and getattr(actor_class, 'eval_action_selection', None) not in (
            'argmax_observed_valid', 'semantic_argmax_observed_valid'):
        raise ValueError('greedy evaluation requires an explicit argmax contract')
    agent = agent_module.create_graph_agent(obs_space, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length, replica=0, replicas=1))
    checkpoint = elements.Checkpoint(elements.Path(str(run / 'ckpt')))
    checkpoint.agent = agent
    checkpoint.load(path=str(checkpoint_dir), keys=['agent'])
    if file_sha256(checkpoint_dir / 'agent.pkl') != checkpoint_sha256:
        raise ValueError('actor checkpoint changed during loading')
    return agent, obs_space, file_sha256(Path(agent_module.__file__))


def evaluate(args):
    os.environ['JAX_PLATFORMS'] = args.policy_platform
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'evaluation output must be new and empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    if args.method == 'actor' and args.run is None:
        raise ValueError('actor evaluation requires --run')
    run = args.run.resolve() if args.method == 'actor' else None
    checkpoint_id = checkpoint_sha256 = config_sha256 = checkpoint_dir = None
    if run is not None:
        checkpoint_dir, checkpoint_sha256, config_sha256 = resolve_actor_checkpoint(
            run, args.checkpoint_id)
        checkpoint_id = checkpoint_dir.name
        if args.checkpoint_sha256 and checkpoint_sha256 != args.checkpoint_sha256:
            raise ValueError('checkpoint digest differs from the declared run')
        if args.config_sha256 and config_sha256 != args.config_sha256:
            raise ValueError('config digest differs from the declared run')
    _, frozen = verify_dataset(args.dataset)
    if (args.require_independent and
            (frozen.get('independence') or {}).get('status') != 'verified'):
        raise ValueError('dataset has no verified independent holdout audit')
    if (frozen.get('schema') != 'c3_frozen_observed_openloop'
            or not frozen.get('training_replay_excluded')
            or file_sha256(args.worker_spec) != frozen['worker_spec_sha256']):
        raise ValueError('holdout spec or manifest mismatch')
    expected = frozen['episodes'][args.start_index:args.start_index + args.episodes]
    if len(expected) != args.episodes:
        raise ValueError('requested more episodes than the fixed holdout contains')
    spec = json.loads(args.worker_spec.read_text())
    spec = worker_specs(spec, 1, 1, args.worker_gpu_offset,
                        output_root=output / 'habitat')[0]
    worker = WorkerEnv(str(args.worker_python), spec, timeout=args.worker_timeout,
                       threads=1)
    try:
        actual_spaces = {
            key: dict(dtype=value.dtype.str, shape=list(value.shape))
            for key, value in worker.obs_space.items()
            if not key.startswith('log/')}
        if actual_spaces != frozen['observation_spaces']:
            raise ValueError('holdout observation spaces differ from the frozen ABI')
        # Reset-only skips reproduce the collector's scene/variant/seed schedule
        # without executing or scoring earlier holdout episodes again.
        for _ in range(args.start_index):
            worker.step({'reset': True, 'plan': np.int32(0)})
        agent = obs_space = agent_source_sha256 = None
        if args.method == 'actor':
            upstream = verify_upstream(args.upstream)
            sys.path.insert(0, str(upstream))
            agent, obs_space, agent_source_sha256 = make_agent(
                run, output, worker, args.action_selection,
                args.policy_platform, (checkpoint_dir, checkpoint_sha256, config_sha256))
        reward_path = output / 'habitat' / 'worker_000' / 'segment_rewards.jsonl'
        reward_rows_seen = 0
        episodes = []
        for index, reference in enumerate(expected, start=args.start_index):
            observation = worker.step({'reset': True, 'plan': np.int32(0)})
            assignment = worker.worker_info.get('scene_assignment') or {}
            actual = (assignment.get('scene_id'), assignment.get('variant_id'),
                      worker.worker_info.get('episode_seed'))
            wanted = (reference['scene_id'], reference.get('variant_id'),
                      reference['episode_seed'])
            if actual != wanted:
                raise ValueError(f'holdout episode {index} changed: {actual} != {wanted}')
            start_hash = observation_sha256(observation, actual_spaces)
            if args.require_independent:
                verify_episode_start(args.dataset, reference, actual_spaces, start_hash)
            with (output / 'episode_starts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=index, scene_id=actual[0],
                    episode_seed=actual[2], observation_sha256=start_hash)) + '\n')
            carry = agent.init_policy(1) if agent is not None else None
            total_reward = 0.0
            discounted_return = 0.0
            steps = 0
            decision_times = []
            for step in range(args.max_segments):
                started = time.perf_counter()
                if agent is None:
                    slot = choose_observed_plan(observation, step, 1,
                                                int(frozen['seed']) + index)
                else:
                    batch = {key: np.asarray(observation[key])[None]
                             for key in obs_space}
                    mode = 'eval' if args.action_selection == 'greedy' else 'train'
                    carry, action, policy_out = agent.policy(carry, batch, mode=mode)
                    slot = int(np.asarray(action['plan'])[0])
                decision_times.append((time.perf_counter() - started) * 1000)
                if agent is not None and any(bool(np.asarray(policy_out.get(key, False)).any())
                        for key in ('log/empty_candidates', 'log/unresolved_semantic_tie')):
                    raise ValueError('semantic policy has no unique valid physical selection')
                mask_key = 'candidate_valid' if 'candidate_valid' in observation else 'candidatevalid'
                if not np.asarray(observation[mask_key])[slot]:
                    raise ValueError(f'policy selected invalid plan {slot}')
                candidate_audit = observed_candidate_audit(observation)
                ranking = None
                if agent is not None and args.action_selection == 'greedy':
                    logits = np.asarray(policy_out['log/policy_logits'])[0]
                    decoder_logits = (np.asarray(policy_out['log/predicted_candidatevalid_logits'])[0]
                                      if 'log/predicted_candidatevalid_logits' in policy_out else None)
                    selected_logit = float(logits[slot])
                    select_slots = candidate_audit['select_slots'] or []
                    best_select = (max(select_slots, key=lambda index: logits[index])
                                   if select_slots else None)
                    ranking = dict(selected_logit=selected_logit,
                        best_select_slot=best_select,
                        best_select_logit=(float(logits[best_select])
                                           if best_select is not None else None),
                        select_margin=(selected_logit - float(logits[best_select])
                                       if best_select is not None else None),
                        select_decoder_logits={str(index): float(decoder_logits[index])
                                               for index in select_slots})
                with (output / 'actions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(index=index,
                        decision_step=step + 1, plan_slot=slot,
                        candidate_audit=candidate_audit,
                        ranking=ranking)) + '\n')
                try:
                    observation = worker.step({'reset': False,
                                               'plan': np.int32(slot)})
                except Exception as error:
                    try:
                        worker_return_code = worker.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        worker_return_code = None
                    failure = dict(index=index, scene_id=actual[0],
                                   variant_id=actual[1], episode_seed=actual[2],
                                   decision_step=step + 1, plan_slot=slot,
                                   action_selection=args.action_selection,
                                   worker_return_code=worker_return_code,
                                   error=repr(error))
                    (output / 'failure.json').write_text(
                        json.dumps(failure, indent=2, ensure_ascii=False) + '\n')
                    raise
                reward = float(observation['reward'])
                total_reward += reward
                discounted_return += args.gamma ** steps * reward
                steps += 1
                if bool(observation['is_last']):
                    break
            reward_rows = [json.loads(line) for line in reward_path.read_text().splitlines()]
            current = reward_rows[reward_rows_seen:]
            reward_rows_seen = len(reward_rows)
            if len(current) != steps or not current:
                raise ValueError('reward ledger does not match policy transitions')
            last = current[-1]
            row = dict(index=index, scene_id=actual[0], variant_id=actual[1],
                       episode_seed=actual[2],
                       initial_observation_sha256=start_hash, steps=steps,
                       terminal=bool(observation['is_terminal']),
                       truncated=bool(observation['is_last'] and not
                                      observation['is_terminal']),
                       task_complete=bool(sum(v['raw']['task_completion']
                                              for v in current)),
                       task_failed=bool(sum(v['raw']['task_failure']
                                            for v in current)),
                       return_=total_reward,
                       discounted_return=discounted_return,
                       gamma=args.gamma,
                       simulated_time_s=sum(v['raw']['time_s'] for v in current),
                       collision_count=sum(v['raw']['collision_count'] for v in current),
                       energy_wh=sum(v['raw']['energy_wh'] for v in current),
                       decision_latency_p95_ms=float(np.percentile(decision_times, 95)),
                       coverage_fraction=last['coverage_fraction'],
                       minimum_floor_coverage_fraction=(
                           last['minimum_floor_coverage_fraction']),
                       task_order_valid=last.get('task_order_valid'),
                       task_completion_order=last.get('task_completion_order'),
                       task_order_rejected=last.get('task_order_rejected'),
                       failure_reason=last['failure_reason'])
            episodes.append(row)
            # A long Habitat run may hit its scheduler limit before all held-out
            # episodes finish. Keep completed episode outcomes reviewable.
            with (output / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(json.dumps(row, ensure_ascii=False), flush=True)
        report = dict(schema='c3_frozen_closedloop_report', method=args.method,
                      action_selection=(args.action_selection if agent is not None
                                        else 'priority'),
                      policy_platform=(args.policy_platform if agent is not None
                                       else None),
                      policy_impl_sha256=agent_source_sha256,
                      checkpoint_id=checkpoint_id,
                      checkpoint_agent_sha256=checkpoint_sha256,
                      config_sha256=config_sha256,
                      frozen_sha256=frozen['frozen_sha256'],
                      independence=frozen.get('independence'),
                      episode_count=len(episodes),
                      completion_rate=float(np.mean([v['task_complete']
                                                     for v in episodes])),
                      mean_coverage_fraction=float(np.mean([
                          v['coverage_fraction'] for v in episodes])),
                      mean_minimum_floor_coverage_fraction=float(np.mean([
                          v['minimum_floor_coverage_fraction'] for v in episodes])),
                      mean_return=float(np.mean([v['return_'] for v in episodes])),
                      mean_discounted_return=float(np.mean(
                          [v['discounted_return'] for v in episodes])),
                      failure_reasons=dict(Counter(v['failure_reason']
                                                   for v in episodes if v['failure_reason'])),
                      episodes=episodes)
        (output / 'report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--checkpoint-id')
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--config-sha256')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--worker-spec', type=Path, required=True)
    parser.add_argument('--worker-python', type=Path, required=True)
    parser.add_argument('--upstream', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'third_party/dreamerv3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('actor', 'priority'), default='actor')
    parser.add_argument('--action-selection', choices=('sampled', 'greedy'),
                        default='sampled')
    parser.add_argument('--policy-platform', choices=('cuda', 'cpu'),
                        default='cuda')
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-segments', type=int, default=64)
    parser.add_argument('--gamma', type=float, default=1 - 1 / 333,
                        help='discount per decision segment for reported Return')
    parser.add_argument('--worker-timeout', type=int, default=900)
    parser.add_argument('--worker-gpu-offset', type=int, default=0,
                        help='place Habitat on another allocated GPU while the policy uses GPU 0')
    parser.add_argument('--require-independent', action='store_true',
                        help='reject a holdout without the SHA-256 independence audit')
    args = parser.parse_args()
    if (min(args.episodes, args.max_segments, args.worker_timeout) < 1
            or min(args.start_index, args.worker_gpu_offset) < 0
            or not 0. < args.gamma <= 1.):
        parser.error('episodes, max-segments and worker-timeout must be positive')
    evaluate(args)


if __name__ == '__main__':
    main()
