#!/usr/bin/env python3
"""Measure synchronous Habitat worker scaling on one GPU without a learner.

Every worker starts from the same frozen scene and seed. The same observed-valid
action selector drives each worker, so changes in throughput chiefly reflect
CPU/GPU contention rather than a different initial scene. The runs omit Actor
calls and replay callbacks; longer runs may encounter different episode mixes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from train_c3_dreamerv3_official import WorkerEnv, observed_prefill_actions


def run_group(base_spec, count, duration, output, worker_python):
    output.mkdir(parents=True, exist_ok=True)
    specs = []
    for index in range(count):
        spec = deepcopy(base_spec)
        spec['kwargs']['gpu_device_id'] = 0
        spec['kwargs']['output'] = str(output / f'worker_{index:03d}')
        specs.append(spec)
    workers = []
    with ThreadPoolExecutor(max_workers=count) as pool:
        try:
            futures = [pool.submit(WorkerEnv, worker_python, spec,
                                   timeout=900, threads=1) for spec in specs]
            errors = []
            for future in futures:
                try:
                    workers.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
            futures = [pool.submit(worker.step,
                                   {'reset': True, 'plan': np.int32(0)})
                       for worker in workers]
            observations = [future.result() for future in futures]
            start = time.monotonic()
            rounds = resets = 0
            next_report = start + 60
            while time.monotonic() - start < duration:
                actions = []
                for observation, spec in zip(observations, specs):
                    reset = bool(observation['is_last'])
                    resets += int(reset)
                    valid = {key: value[None] for key, value in observation.items()
                             if key in ('candidatevalid', 'candidates')}
                    choice = observed_prefill_actions(
                        valid, int(spec['kwargs']['seed']), rounds)[0]
                    actions.append({'reset': reset, 'plan': np.int32(choice)})
                futures = [pool.submit(worker.step, action)
                           for worker, action in zip(workers, actions)]
                observations = [future.result() for future in futures]
                rounds += 1
                now = time.monotonic()
                if now >= next_report:
                    print(json.dumps(dict(workers=count, rounds=rounds,
                        steps=count * rounds, seconds=now-start,
                        steps_per_hour=count * rounds * 3600/(now-start))),
                        flush=True)
                    next_report = now + 60
            elapsed = time.monotonic() - start
            result = dict(workers=count, rounds=rounds, steps=count * rounds,
                          elapsed_seconds=elapsed,
                          steps_per_hour=count * rounds * 3600/elapsed,
                          resets=resets,
                          source_scene=base_spec['scene_assignment']['scene_id'],
                          source_seed=int(base_spec['kwargs']['seed']))
            (output / 'result.json').write_text(
                json.dumps(result, indent=2) + '\n')
            print(json.dumps(result), flush=True)
            return result
        finally:
            for worker in workers:
                worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--counts', default='1,4,8,12')
    parser.add_argument('--duration-seconds', type=float, default=180)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(',')]
    if not counts or any(value < 1 for value in counts) or args.duration_seconds <= 0:
        parser.error('counts and duration must be positive')
    manifest = json.loads(args.integration.read_text())
    spec = manifest['workers'][args.worker_index]
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_group(spec, count, args.duration_seconds,
                         args.output / f'workers_{count:02d}',
                         args.worker_python)
               for count in counts]
    (args.output / 'summary.json').write_text(
        json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
