#!/usr/bin/env python3
"""Replay one recorded Habitat episode and inspect interaction route commits."""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np

import c3_dreamerv3_habitat_env as habitat


def diagnostic_commit(original, provider, plan, paths, traces, *,
                      atomic_endpoint_robots=(), progress_indices=None):
    rows = []
    for control in plan.controls:
        if control.arm not in habitat.INTERACTION_REQUEST_ARMS:
            continue
        robot = control.robot_id
        path = paths.get(robot, ())
        point = np.asarray(provider.agents[robot].get_state().position, dtype=float)
        target = provider.skills.internal_target(control.target_id)
        target_point = np.asarray(target['position_xyz'], dtype=float)
        start_index = int((progress_indices or {}).get(robot, 0))
        row = dict(segment=provider.segment + 1, skill=control.arm.value,
                   robot=robot, target_id=control.target_id,
                   target_xyz=target_point.tolist(), low_level_end_xyz=point.tolist(),
                   route_waypoints=len(path), progress_index=start_index,
                   route_end_xz=(list(path[-1]) if path else None),
                   low_level_distance_to_target_m=float(np.linalg.norm(
                       point[[0, 2]] - target_point[[0, 2]])),
                   route_end_distance_to_target_m=(float(np.linalg.norm(
                       np.asarray(path[-1]) - target_point[[0, 2]])) if path else None))
        reason = 'route_exhausted'
        stop_index = len(path)
        radius = habitat._navmesh_extra_clearance(
            provider.sim.pathfinder, habitat.ROBOT_PROFILES[robot]['radius_m'])
        for index in range(start_index, len(path)):
            waypoint = path[index]
            requested = np.asarray([float(waypoint[0]), float(point[1]),
                                    float(waypoint[1])], dtype=float)
            candidate = np.asarray(provider.sim.pathfinder.try_step(
                point, requested), dtype=float)
            invalid = (not np.isfinite(candidate).all()
                       or abs(float(candidate[1]) - provider.robot_floor_y[robot])
                       > habitat._MAX_PLANAR_FLOOR_DEVIATION_M)
            if invalid:
                reason = 'invalid_navmesh_or_floor_step'
            elif provider._closed_door_blocks(
                    point, candidate, habitat.ROBOT_PROFILES[robot]['radius_m']):
                reason = 'closed_door_blocks'
            elif radius > 0 and provider.sim.pathfinder.distance_to_closest_obstacle(
                    candidate, radius) < radius - .01:
                reason = 'body_clearance_blocks'
            if reason != 'route_exhausted':
                stop_index = index
                row['blocked_requested_xyz'] = requested.tolist()
                row['blocked_candidate_xyz'] = candidate.tolist()
                row['blocked_step_m'] = float(np.linalg.norm(
                    candidate[[0, 2]] - point[[0, 2]]))
                row['blocked_clearance_m'] = (
                    float(provider.sim.pathfinder.distance_to_closest_obstacle(
                        candidate, radius)) if np.isfinite(candidate).all() else None)
                break
            point = candidate
        row.update(commit_stop_reason=reason, commit_stop_index=stop_index,
                   predicted_commit_end_xyz=point.tolist(),
                   predicted_end_distance_to_target_m=float(np.linalg.norm(
                       point[[0, 2]] - target_point[[0, 2]])),
                   low_level_stationary_ticks=sum(
                       math.dist((a[0], a[2]), (b[0], b[2])) < 1e-8
                       for a, b in zip(traces[robot], traces[robot][1:])))
        rows.append(row)
    outcome = original(plan, paths, traces,
                       atomic_endpoint_robots=atomic_endpoint_robots,
                       progress_indices=progress_indices)
    for row in rows:
        point = np.asarray(provider.agents[row['robot']].get_state().position,
                           dtype=float)
        row['actual_commit_end_xyz'] = point.tolist()
        row['actual_end_distance_to_target_m'] = float(np.linalg.norm(
            point[[0, 2]] - np.asarray(row['target_xyz'])[[0, 2]]))
    provider.route_diagnostics.extend(rows)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--episode-index', type=int, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--max-segments', type=int, default=15)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-env', type=Path, required=True)
    parser.add_argument('--fix-segment', type=int, required=True)
    args = parser.parse_args()
    integration = json.loads(args.integration.read_text())
    worker = integration['workers'][args.worker_index]
    kwargs = dict(worker['kwargs'])
    schedule = kwargs.pop('scene_schedule')
    assignment = dict(schedule[args.episode_index % len(schedule)])
    variants = assignment.get('task_variants') or ()
    if variants:
        assignment.update(dict(variants[(args.episode_index // len(schedule))
                                        % len(variants)]))
    for name in ('scene', 'navmesh', 'scene_dataset_config', 'instruction',
                 'taskir', 'skill_targets', 'spawn_center_xyz'):
        if name in assignment:
            kwargs[name] = assignment[name]
    kwargs['task_variants'] = ()
    kwargs['episode_index_offset'] = args.episode_index
    # The isolated Slurm job receives one visible GPU, unlike worker 1 in the
    # original two-GPU training job. Device ordinal does not affect episode seed.
    kwargs['gpu_device_id'] = 0
    kwargs['output'] = str(args.output / 'habitat')
    args.output.mkdir(parents=True, exist_ok=True)
    recorded = [json.loads(line) for line in args.receipt.open()
                if args.episode_id in line]
    expected = [row for row in recorded if row['robot_id'] == 'g1']
    assert len(expected) >= args.max_segments
    env = habitat.make_env(**kwargs)
    provider = env.provider
    provider.route_diagnostics = []
    detour_diagnostics = []
    original = provider._commit_high_level_route_endpoints
    tree = ast.parse(args.candidate_env.read_text())
    provider_class = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef)
                          and node.name == 'HabitatObservedProvider')
    methods = [node for node in provider_class.body
               if isinstance(node, ast.FunctionDef) and node.name in {
                   '_delivered_interaction_detour',
                   '_commit_high_level_route_endpoints'}]
    isolated = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
        name='CandidateRouteMethods', bases=[], keywords=[],
        body=methods, decorator_list=[])], type_ignores=[]))
    habitat._MAX_INTERACTION_DETOURS = 4
    namespace = {}
    exec(compile(isolated, str(args.candidate_env), 'exec'),
         habitat.__dict__, namespace)
    candidate_methods = namespace['CandidateRouteMethods']
    provider._commit_high_level_route_endpoints = lambda *a, **kw: (
        diagnostic_commit(original, provider, *a, **kw))
    matches = []
    try:
        env.reset()
        if provider.episode_seed != expected[0]['episode_seed']:
            raise ValueError(f'episode seed differs: {provider.episode_seed} '
                             f'!= {expected[0]["episode_seed"]}')
        first = provider.agents['g1'].get_state().position
        if not np.allclose(first, expected[0]['points_xyz'][0], atol=1e-4):
            raise ValueError(f'initial G1 pose differs: {first}')
        for step in range(args.max_segments):
            if step + 1 == args.fix_segment:
                detour_method = MethodType(
                    candidate_methods._delivered_interaction_detour,
                    provider)
                def diagnostic_detour(*values, **kwargs):
                    route = detour_method(*values, **kwargs)
                    detour_diagnostics.append(dict(
                        start=np.asarray(values[1]).tolist(),
                        goal=np.asarray(values[2]).tolist(),
                        blocked=np.asarray(values[3]).tolist(),
                        delivered_free_cells=int((provider.producer.grid == 0).sum()),
                        route=[list(p) for p in route]))
                    return route
                provider._delivered_interaction_detour = diagnostic_detour
                fixed_commit = MethodType(
                    candidate_methods._commit_high_level_route_endpoints,
                    provider)
                provider._commit_high_level_route_endpoints = lambda *a, **kw: (
                    diagnostic_commit(fixed_commit, provider, *a, **kw))
            plan_id = expected[step]['plan_id']
            slot = next((index for index, plan in enumerate(env.decision.plan_menu)
                         if plan.plan_id == plan_id), None)
            if slot is None:
                raise ValueError(f'plan absent at step {step+1}: {plan_id}; '
                                 f'menu={len(env.decision.plan_menu)}')
            observation = env.step({'reset': False, 'plan': np.int32(slot)})
            actual = provider.agents['g1'].get_state().position
            reference = expected[step]['points_xyz'][-1]
            matches.append(dict(segment=step + 1, plan_id=plan_id,
                                plan_slot=slot,
                                g1_endpoint_match=bool(np.allclose(
                                    actual, reference, atol=1e-3)),
                                actual_g1_xyz=np.asarray(actual).tolist(),
                                expected_g1_xyz=reference,
                                terminal=bool(observation['is_last'])))
            if bool(observation['is_last']):
                break
            if step + 1 == args.fix_segment:
                break
    finally:
        env.close()
    result = dict(schema='c3_interaction_route_replay_v1',
                  episode_id=args.episode_id, episode_seed=provider.episode_seed,
                  assignment_scene_id=assignment.get('scene_id'),
                  variant_id=assignment.get('variant_id'),
                  matches=matches, routes=provider.route_diagnostics,
                  contact_detours=detour_diagnostics,
                  route_execution=provider.route_execution_details,
                  fixed_segment=args.fix_segment,
                  skill_receipts=[json.loads(line) for line in
                      (args.output/'habitat'/'skill_receipts.jsonl').open()
                      if json.loads(line)['segment'] == args.fix_segment])
    (args.output / 'route_diagnostics.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(segments=len(matches),
                          endpoint_matches=sum(r['g1_endpoint_match'] for r in matches),
                          interaction_routes=provider.route_diagnostics), indent=2))


if __name__ == '__main__':
    main()
