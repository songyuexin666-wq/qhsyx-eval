#!/usr/bin/env python3
"""Check whether cup-task receptacles admit a body-safe same-floor approach."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import habitat_sim
import numpy as np
from c3_dreamerv3_scene_pool import load_scene_pool


def probe(manifest, ids):
    pool = {row['scene_id']: row for row in load_scene_pool(manifest)}
    result = []
    for scene_id in ids:
        scene = pool[scene_id]
        variant = next(row for row in scene['task_variants']
                       if row['variant_id'].endswith(':pick_place_cup'))
        cup = next(row for row in variant['skill_targets'] if row['kind'] == 'object')
        goal = next(row for row in variant['skill_targets']
                    if row['kind'] == 'receptacle')
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(scene['navmesh']):
            raise ValueError(f'cannot load NavMesh for {scene_id}')
        start = np.asarray(pf.snap_point(cup['position_xyz']), float)
        if not np.isfinite(start).all():
            raise ValueError(f'cup has no navigable anchor: {scene_id}')
        island = pf.get_island(start)
        target = np.asarray(goal['position_xyz'], float)
        direct = np.asarray(pf.snap_point(target), float)
        settings = getattr(pf, 'nav_mesh_settings', None)
        extra = max(0., .36 - float(getattr(settings, 'agent_radius', 0.)))
        viable = {}
        snapped = 0
        for radius in np.linspace(0., 2., 81):
            for angle in np.linspace(0., 2 * math.pi, 96, endpoint=False):
                proposal = target.copy()
                proposal[0] += radius * math.cos(angle)
                proposal[2] += radius * math.sin(angle)
                proposal[1] = start[1]
                point = np.asarray(pf.snap_point(proposal), float)
                if not np.isfinite(point).all():
                    continue
                snapped += 1
                if (pf.get_island(point) != island
                        or abs(float(point[1] - start[1])) > .35):
                    continue
                if (extra and pf.distance_to_closest_obstacle(point, extra)
                        < extra - .01):
                    continue
                distance = float(np.linalg.norm(point[[0, 2]] - target[[0, 2]]))
                if not viable or distance < viable['planar_distance_m']:
                    viable = dict(point_xyz=point.tolist(), planar_distance_m=distance)
        result.append(dict(scene_id=scene_id, navmesh=scene['navmesh'],
                           cup_xyz=cup['position_xyz'],
                           receptacle_xyz=goal['position_xyz'],
                           cup_anchor_xyz=start.tolist(), cup_island=int(island),
                           direct_snap_xyz=direct.tolist(),
                           direct_snap_planar_distance_m=float(np.linalg.norm(
                               direct[[0, 2]] - target[[0, 2]])),
                           navmesh_baked_agent_radius_m=float(
                               getattr(settings, 'agent_radius', 0.)),
                           probe_count=snapped, best_same_floor_island=viable,
                           within_g1_reach=bool(viable and
                                                viable['planar_distance_m'] <= 1.3)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--scene-id', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.manifest, args.scene_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
