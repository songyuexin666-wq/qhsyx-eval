#!/usr/bin/env python3
"""Compare recorded interaction endpoints with static NavMesh connectivity."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import habitat_sim
import numpy as np
from c3_dreamerv3_scene_pool import load_scene_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scenes = {row['scene_id']: row for row in load_scene_pool(args.manifest)}
    audit = json.loads(args.audit.read_text())
    pathfinders = {}
    rows = []
    for row in audit['rows']:
        scene_id = row['target_id'].split(':')[1]
        if scene_id not in pathfinders:
            pf = habitat_sim.PathFinder()
            if not pf.load_nav_mesh(scenes[scene_id]['navmesh']):
                raise ValueError(f'could not load NavMesh for {scene_id}')
            pathfinders[scene_id] = pf
        pf = pathfinders[scene_id]
        target = np.asarray(row['target_xyz'], np.float32)
        start = np.asarray(row['start_xyz'], np.float32)
        final = np.asarray(row['final_xyz'], np.float32)
        snapped = {name: np.asarray(pf.snap_point(point), np.float32)
                   for name, point in (('start', start), ('final', final),
                                       ('target', target))}
        islands = {name: int(pf.get_island(point))
                   for name, point in snapped.items()}
        path = habitat_sim.ShortestPath()
        path.requested_start = snapped['final']
        path.requested_end = snapped['target']
        path_exists = bool(pf.find_path(path))
        rows.append(dict(skill=row['skill'], status=row['status'],
                         target_id=row['target_id'],
                         endpoint_planar_distance_m=row['endpoint_planar_distance_m'],
                         planar_displacement_m=row['planar_displacement_m'],
                         collision_count=row['collision_count'],
                         start_clearance_m=float(pf.distance_to_closest_obstacle(start, .5)),
                         final_clearance_m=float(pf.distance_to_closest_obstacle(final, .5)),
                         start_snap_distance_m=float(np.linalg.norm(start-snapped['start'])),
                         final_snap_distance_m=float(np.linalg.norm(final-snapped['final'])),
                         target_snap_distance_m=float(np.linalg.norm(target-snapped['target'])),
                         islands=islands, path_exists=path_exists,
                         path_distance_m=(float(path.geodesic_distance)
                                          if path_exists else None)))
    counts = {}
    for skill in ('PLACE', 'PICK', 'OPEN'):
        failures = [row for row in rows if row['skill'] == skill and
                    row['status'] == 'failed']
        counts[skill] = dict(failures=len(failures),
                             static_path_exists=sum(r['path_exists'] for r in failures),
                             same_island=sum(r['islands']['final'] == r['islands']['target']
                                             for r in failures),
                             start_low_clearance=sum(r['start_clearance_m'] < .25
                                                     for r in failures),
                             final_low_clearance=sum(r['final_clearance_m'] < .25
                                                     for r in failures),
                             failed_targets=dict(Counter(r['target_id'] for r in failures)))
    result = dict(schema='c3_interaction_navmesh_audit_v1', counts=counts,
                  rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
