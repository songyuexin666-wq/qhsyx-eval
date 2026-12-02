#!/usr/bin/env python3
"""Measure a Habitat worker driven by the saved Actor without learner updates."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--duration-seconds', type=float, default=900)
    parser.add_argument('--action-source', choices=(
        'actor', 'priority', 'priority_with_actor_call'),
                        default='actor')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['JAX_PLATFORMS'] = 'cuda'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    sys.path.insert(0, str(args.upstream.resolve()))
    import elements
    import jax
    import numpy as np
    from c3_dreamerv3_graph_agent import GraphAgent
    from train_c3_dreamerv3_official import WorkerEnv, observed_prefill_actions

    jax.devices('gpu')
    manifest = json.loads((args.run / 'integration.json').read_text())
    spec = deepcopy(manifest['workers'][args.worker_index])
    spec['kwargs']['gpu_device_id'] = 0
    spec['kwargs']['output'] = str(args.output / 'worker')
    worker = WorkerEnv(args.worker_python, spec, timeout=900, threads=1)
    try:
        obs_space = {key: value for key, value in worker.obs_space.items()
                     if not key.startswith('log/')}
        act_space = {key: value for key, value in worker.act_space.items()
                     if key != 'reset'}
        config = elements.Config.load(str(args.run / 'config.yaml')).update(
            logdir=str(args.output.resolve()),
            **{'jax.platform': 'cuda', 'jax.prealloc': False,
               'jax.profiler': False})
        nested = dict(config)
        nested['jax'] = dict(config.jax)
        nested['jax']['precompile'] = False
        config = elements.Config(nested)
        agent = GraphAgent(obs_space, act_space, elements.Config(
            **config.agent, logdir=config.logdir, seed=config.seed,
            jax=config.jax, batch_size=config.batch_size,
            batch_length=config.batch_length,
            replay_context=config.replay_context,
            report_length=config.report_length, replica=0, replicas=1))
        checkpoint = elements.Checkpoint(elements.Path(str(args.run / 'ckpt')))
        checkpoint.agent = agent
        checkpoint.load(keys=['agent'])
        carry = agent.init_policy(1)
        obs = worker.step({'reset': True, 'plan': np.int32(0)})
        first = {key: np.asarray(value)[None] for key, value in obs.items()
                 if key in obs_space}
        carry, action, _ = agent.policy(carry, first, mode='train')
        obs = worker.step({'reset': False,
                           'plan': np.int32(np.asarray(action['plan'])[0])})
        policy_seconds = worker_seconds = 0.
        steps = resets = 0
        start = time.monotonic()
        next_report = start + 60
        while time.monotonic() - start < args.duration_seconds:
            batch = {key: np.asarray(value)[None] for key, value in obs.items()
                     if key in obs_space}
            before = time.monotonic()
            if args.action_source != 'priority':
                carry, action, _ = agent.policy(carry, batch, mode='train')
                plan = np.int32(np.asarray(action['plan'])[0])
            if args.action_source != 'actor':
                plan = observed_prefill_actions(batch,
                    int(spec['kwargs'].get('seed', 0)), steps)[0]
            policy_seconds += time.monotonic() - before
            reset = bool(obs['is_last'])
            resets += int(reset)
            before = time.monotonic()
            obs = worker.step({'reset': reset, 'plan': plan})
            worker_seconds += time.monotonic() - before
            steps += 1
            now = time.monotonic()
            if now >= next_report:
                print(json.dumps(dict(steps=steps, resets=resets,
                    elapsed_seconds=now-start,
                    steps_per_hour=steps*3600/(now-start),
                    policy_seconds=policy_seconds,
                    worker_seconds=worker_seconds)), flush=True)
                next_report = now + 60
        elapsed = time.monotonic() - start
        result = dict(steps=steps, resets=resets, elapsed_seconds=elapsed,
            steps_per_hour=steps*3600/elapsed, policy_seconds=policy_seconds,
            worker_seconds=worker_seconds, worker_index=args.worker_index,
            action_source=args.action_source,
            source_checkpoint=(args.run/'ckpt'/'latest').read_text().strip())
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    main()
