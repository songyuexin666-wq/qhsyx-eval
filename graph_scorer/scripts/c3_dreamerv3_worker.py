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


def legacy_start_fields(env):
    """Rebuild only the waypoint-era candidate fields at the same delivered reset."""
    from graph_scorer.c3.planning.candidate_semantics import tensorize_semantic_candidates
    from graph_scorer.c3.world_model.nsr_delivered import current_templates
    if env.writer.count!=0:
        raise ValueError('reset evidence requested after a decision')
    snapshot=env.decision.planning_snapshot
    args=dict(skill_state=env.boundary.metadata.get('skill_state'),
              mission=env.decision.cycle_result.get('mission'))
    raw=tensorize_semantic_candidates(snapshot,env.decision.plan_menu,robot_ids=env.robot_ids,
                                      max_plans=env.encoder.max_plans,**args).learning_inputs()
    if env.nsr_enabled:
        raw.update(current_templates(snapshot,env.provider.nsr_frame,entity_capacity=env.nsr_entity_capacity,**args))
    return {k:v for k,v in raw.items() if k.removeprefix('nsr_template_') in
            ('candidate_semantics','candidate_semantic_known','candidate_unknown')}


def physical_targets(env, slots):
    """Ordered by robot. Never include menu, plan, target or binding identifiers."""
    snapshot=env.decision.planning_snapshot
    output=[]
    for slot in slots:
        controls={c.robot_id:c for c in env.decision.plan_menu[slot].controls}
        targets=[]
        for robot in env.robot_ids:
            control=controls[robot]
            key=(robot,control.binding_id)
            route=snapshot.route_for(*key) if control.binding_id else None
            offset=path=None
            if route is not None and route.delivered:
                offset=env.encoder.last_goal_offsets.get(key)
                path=tuple(tuple(map(float,xy)) for xy in route.world_waypoints_xy)
            targets.append((control.arm.value,offset,path))
        output.append(targets)
    return output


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
            if command == 'legacy_start_fields':
                conn.send(('ok',legacy_start_fields(env)))
                continue
            if command == 'physical_targets':
                conn.send(('ok',physical_targets(env,value)))
                continue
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
