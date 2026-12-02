#!/usr/bin/env python3
"""Check whether a recorded failed interaction has a body-clearance route."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path

import habitat_sim
import numpy as np


def probe(navmesh, start_xyz, target_xyz, *, body_radius=.36,
          resolution=.15, margin=3.):
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(navmesh)):
        raise ValueError('NavMesh failed to load')
    baked = float(pf.nav_mesh_settings.agent_radius)
    extra = max(body_radius - baked, 0.)
    start = np.asarray(start_xyz, float)
    target = np.asarray(target_xyz, float)
    low = np.minimum(start[[0, 2]], target[[0, 2]]) - margin
    high = np.maximum(start[[0, 2]], target[[0, 2]]) + margin
    shape = tuple(int(math.ceil((high[i] - low[i]) / resolution)) + 1
                  for i in (1, 0))
    passable = np.zeros(shape, bool)
    for row in range(shape[0]):
        for col in range(shape[1]):
            proposal = np.asarray([low[0] + col * resolution,
                                   start[1], low[1] + row * resolution])
            snapped = np.asarray(pf.snap_point(proposal), float)
            if (np.isfinite(snapped).all()
                    and np.linalg.norm(snapped[[0, 2]] - proposal[[0, 2]]) < .06
                    and abs(snapped[1] - start[1]) < .35
                    and pf.distance_to_closest_obstacle(snapped, extra)
                        >= extra - .01):
                passable[row, col] = True
    origin_cell = (int(round((start[2] - low[1]) / resolution)),
                   int(round((start[0] - low[0]) / resolution)))
    queue = deque([origin_cell])
    visited = {origin_cell}
    best = (math.inf, None)
    while queue:
        row, col = queue.popleft()
        xy = np.asarray([low[0] + col * resolution,
                         low[1] + row * resolution])
        distance = float(np.linalg.norm(xy - target[[0, 2]]))
        if distance < best[0]:
            best = (distance, xy.tolist())
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = (row + dr, col + dc)
            if (0 <= neighbor[0] < shape[0] and
                    0 <= neighbor[1] < shape[1] and
                    passable[neighbor] and neighbor not in visited):
                visited.add(neighbor)
                queue.append(neighbor)
    shortest = habitat_sim.ShortestPath()
    shortest.requested_start = start
    shortest.requested_end = np.asarray(pf.snap_point(target), float)
    path_exists = bool(pf.find_path(shortest))
    path_clearance = []
    if path_exists:
        for first, second in zip(shortest.points, shortest.points[1:]):
            first, second = np.asarray(first, float), np.asarray(second, float)
            for fraction in np.linspace(0., 1., max(2, int(np.linalg.norm(second-first)/.05)+1)):
                point = first * (1 - fraction) + second * fraction
                path_clearance.append(float(pf.distance_to_closest_obstacle(point, extra)))
    return dict(baked_radius_m=baked, extra_clearance_m=extra,
                start_clearance_m=float(pf.distance_to_closest_obstacle(start, extra)),
                raster_resolution_m=resolution, raster_shape=shape,
                raster_passable_cells=int(passable.sum()),
                raster_reachable_cells=len(visited),
                nearest_reachable_target_distance_m=best[0],
                nearest_reachable_xz=best[1], within_reach=best[0] <= 1.3,
                navmesh_shortest_path_exists=path_exists,
                navmesh_shortest_path_distance_m=(float(shortest.geodesic_distance)
                                                   if path_exists else None),
                navmesh_shortest_path_min_extra_clearance_m=(min(path_clearance)
                                                              if path_clearance else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--navmesh', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--segment', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.diagnostics.read_text())
    row = next(row for row in data['routes'] if row['segment'] == args.segment
               and row['skill'] in ('PICK', 'PLACE'))
    result = probe(args.navmesh, row['low_level_end_xyz'], row['target_xyz'])
    result.update(segment=args.segment, skill=row['skill'],
                  scene_id=data['assignment_scene_id'])
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
