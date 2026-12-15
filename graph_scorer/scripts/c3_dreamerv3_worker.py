#!/usr/bin/env python3
"""Private pipe worker: runs Habitat/PyTorch independently of JAX Python.

Only the parent-created inherited pipe is accepted. No network pickle service.
Factories are trusted local Python code supplied by the experiment owner.
"""
import argparse
import importlib
import json
import os
from multiprocessing.connection import Connection
import traceback


def worker_metadata(env, spec):
    """Describe the episode that was actually activated by the provider."""
    provider = getattr(env, 'provider', None)
    assignment = dict(spec.get('scene_assignment') or {})
    assignment.update(dict(
        getattr(provider, 'current_scene_assignment', None) or {}))
    semantic_noise = getattr(provider, 'semantic_noise', None)
    semantic_batch = getattr(getattr(env, 'encoder', None), 'last_semantic_batch', None)
    return dict(
        nsr_directory=str(env.nsr_directory) if getattr(env,'nsr_enabled',False) else None,
        nsr_schema=(json.loads((env.nsr_directory/'manifest.json').read_text())
                    if getattr(env,'nsr_enabled',False) else None),
        candidate_schema=(semantic_batch.manifest if semantic_batch is not None else None),
        candidate_abi=getattr(getattr(env, 'encoder', None), 'candidate_abi', None),
        index=spec.get('worker_index', 0), pid=os.getpid(),
        seed=spec['kwargs'].get('seed', 20260909),
        episode_seed=getattr(provider, 'episode_seed', None),
        semantic_seed=getattr(provider, 'semantic_seed', None),
        interaction_failure_seed=getattr(provider, 'interaction_failure_seed', None),
        semantic_noise=semantic_noise.canonical() if semantic_noise is not None else None,
        interaction_failure_probability=getattr(provider, 'interaction_failure_probability', None),
        spawn_center_xyz=getattr(provider, 'actual_spawn_center_xyz', None),
        robot_spawns_xyz=getattr(provider, 'robot_spawns_xyz', None),
        output=spec['kwargs']['output'],
        scene=str(getattr(provider, 'scene', spec['kwargs'].get('scene'))),
        spawn_resolution_distance_m=getattr(
            provider, 'spawn_resolution_distance_m', None),
        scene_assignment=assignment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fd', type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--spec')
    source.add_argument('--spec-from-pipe', action='store_true')
    args = parser.parse_args()
    conn = Connection(args.fd)
    env = None
    try:
        spec = conn.recv() if args.spec_from_pipe else json.loads(args.spec)
        module, name = spec['factory'].split(':')
        env = getattr(importlib.import_module(module), name)(**spec['kwargs'])
        if 'frozen_reset_ids' in spec:
            env.provider.frozen_reset_id = spec['frozen_reset_ids'][spec['worker_episode_index']]
        first = env.reset()
        conn.send(('ok', dict(observations={k: (v.dtype.str, v.shape) for k, v in first.items()},
                             max_plans=env.encoder.max_plans,
                             worker=worker_metadata(env, spec))))
        pending = first
        while True:
            command, value = conn.recv()
            if command == 'close':
                break
            if command == 'teacher_plan':
                result = env.provider.observed_teacher_plan(**value)
                conn.send(('ok', int(result)))
                continue
            if command != 'step':
                raise ValueError(f'unsupported command: {command}')
            if pending is not None and bool(value['reset']):
                result, pending = pending, None
            else:
                pending = None
                result = env.step(value)
            conn.send(('ok', result))
    except EOFError:
        pass
    except BaseException:
        conn.send(('error', traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        conn.close()


if __name__ == '__main__':
    main()
