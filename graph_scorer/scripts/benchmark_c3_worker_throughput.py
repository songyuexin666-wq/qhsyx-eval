#!/usr/bin/env python3
"""Measure Habitat decision-segment throughput without a learner.

Uses one of the formal run's frozen worker specifications, but writes all
receipts to a separate directory. The observed-skill prefill selector supplies
valid actions without invoking JAX or changing the running experiment.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time

import numpy as np

from train_c3_dreamerv3_official import WorkerEnv, observed_prefill_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--worker-python', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--duration-seconds', type=float, default=1800)
    parser.add_argument('--max-steps', type=int, default=0)
    args = parser.parse_args()
    if args.duration_seconds <= 0 or args.max_steps < 0:
        parser.error('duration-seconds must be positive and max-steps nonnegative')

    manifest = json.loads(args.integration.read_text())
    specs = manifest['workers']
    if not 0 <= args.worker_index < len(specs):
        parser.error('worker-index is outside integration workers')
    spec = deepcopy(specs[args.worker_index])
    args.output.mkdir(parents=True, exist_ok=True)
    # A one-GPU Slurm allocation exposes that GPU as local ordinal zero.
    spec['kwargs']['gpu_device_id'] = 0
    spec['kwargs']['output'] = str(args.output / 'worker')
    start = time.monotonic()
    durations = []
    steps = resets = 0
    worker = WorkerEnv(args.worker_python, spec, timeout=900, threads=1)
    try:
        obs = worker.step({'reset': True, 'plan': np.int32(0)})
        collect_start = time.monotonic()
        next_report = collect_start + 60
        while time.monotonic() - collect_start < args.duration_seconds:
            if args.max_steps and steps >= args.max_steps:
                break
            reset = bool(obs['is_last'])
            if reset:
                resets += 1
            choice = observed_prefill_actions(
                {k: value[None] for k, value in obs.items()
                 if k in ('candidatevalid', 'candidates')},
                seed=int(spec['kwargs'].get('seed', 0)), step=steps)[0]
            before = time.monotonic()
            obs = worker.step({'reset': reset, 'plan': np.int32(choice)})
            durations.append(time.monotonic() - before)
            steps += 1
            now = time.monotonic()
            if now >= next_report:
                print(json.dumps(dict(steps=steps, resets=resets,
                    elapsed_seconds=now-collect_start,
                    steps_per_hour=steps * 3600 / (now-collect_start))), flush=True)
                next_report = now + 60
        elapsed = time.monotonic() - collect_start
        result = dict(steps=steps, resets=resets, elapsed_seconds=elapsed,
            steps_per_hour=steps * 3600 / elapsed,
            startup_seconds=collect_start-start,
            step_seconds_median=statistics.median(durations) if durations else None,
            step_seconds_p90=(sorted(durations)[int(.9 * (len(durations)-1))]
                              if durations else None),
            worker_index=args.worker_index,
            source_integration=str(args.integration))
        (args.output / 'result.json').write_text(
            json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    main()
