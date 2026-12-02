#!/usr/bin/env python3
"""Replay a failed worker episode and inspect same-floor spawn feasibility."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

import c3_dreamerv3_habitat_env as habitat
from train_c3_dreamerv3_official import episode_worker_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--episode-index', type=int, required=True)
    args = parser.parse_args()
    integration = json.loads(args.integration.read_text())
    spec = episode_worker_spec(
        integration['workers'][args.worker_index], args.episode_index)
    spec['kwargs']['gpu_device_id'] = 0
    spec['kwargs']['output'] = str(args.integration.parent / 'spawn_diagnostic')
    assignment = spec.get('scene_assignment', {})
    print(json.dumps(dict(episode_index=args.episode_index,
                          scene=assignment.get('scene'),
                          seed=spec['kwargs'].get('seed'))), flush=True)
    original = habitat._same_floor_spawn

    def inspect(pathfinder, start, floor_y, occupied, index, seed, **kwargs):
        try:
            return original(pathfinder, start, floor_y, occupied, index, seed,
                            **kwargs)
        except ValueError:
            radius = float(kwargs.get('required_clearance_m') or 0)
            island = kwargs.get('required_island')
            counts = dict(finite=0, floor=0, island=0, clearance=0)
            safe = []
            for _ in range(10000):
                point = np.asarray(pathfinder.get_random_navigable_point(),
                                   dtype=float)
                if not np.isfinite(point).all():
                    continue
                counts['finite'] += 1
                if abs(float(point[1]) - floor_y) > .15:
                    continue
                counts['floor'] += 1
                if island is not None and pathfinder.get_island(point) != island:
                    continue
                counts['island'] += 1
                clearance = (pathfinder.distance_to_closest_obstacle(point,
                             radius) if radius > 0 else radius)
                if clearance < radius - .01:
                    continue
                counts['clearance'] += 1
                if len(safe) < 5:
                    safe.append(point.tolist())
            print(json.dumps(dict(failed_spawn_index=index,
                episode_seed=seed, start=np.asarray(start).tolist(),
                floor_y=floor_y, occupied=[np.asarray(x).tolist()
                for x in occupied], required_island=island,
                required_clearance_m=radius,
                baked_radius=float(pathfinder.nav_mesh_settings.agent_radius),
                num_islands=int(pathfinder.num_islands),
                counts_10000_random_points=counts,
                safe_samples=safe)), flush=True)
            raise

    habitat._same_floor_spawn = inspect
    module, name = spec['factory'].split(':')
    env = getattr(importlib.import_module(module), name)(**spec['kwargs'])
    try:
        env.reset()
        print(json.dumps(dict(result='reset_succeeded')),
              flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
