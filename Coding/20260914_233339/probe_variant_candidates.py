#!/usr/bin/env python3
"""Compare MP3D cup/receptacle pairs under G1 body clearance."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import habitat_sim
import numpy as np

from probe_body_clearance import probe


def point(matrix):
    return [float(matrix[i][3]) for i in range(3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--scene-id', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    episodes = json.load(gzip.open(args.root /
        'interactive_objects_mp3d_ycb/mp3d_episodes.json.gz', 'rt'))['episodes']
    results = []
    for scene_id in args.scene_id:
        navmesh = (args.root / 'interactive_objects_mp3d_ycb/mp3d' /
                   scene_id / f'{scene_id}.navmesh')
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(str(navmesh)):
            raise ValueError(f'NavMesh load failed: {scene_id}')
        rows = []
        for episode in episodes:
            if f'/{scene_id}/' not in str(episode['scene_id']):
                continue
            cups = [row for row in episode.get('rigid_objs', ())
                    if 'cup' in str(row[0]).lower() or 'mug' in str(row[0]).lower()]
            for cup in cups:
                for goal in episode.get('goal_receptacles', ()):
                    cup_xyz, goal_xyz = point(cup[1]), point(goal[1])
                    planar = math.hypot(cup_xyz[0]-goal_xyz[0],
                                        cup_xyz[2]-goal_xyz[2])
                    vertical = abs(cup_xyz[1]-goal_xyz[1])
                    if vertical > 1.:
                        continue
                    rows.append(dict(episode_id=int(episode['episode_id']),
                                     cup_handle=str(cup[0]),
                                     receptacle_handle=str(goal[0]),
                                     cup_xyz=cup_xyz, goal_xyz=goal_xyz,
                                     planar_distance_m=planar,
                                     vertical_delta_m=vertical))
        rows.sort(key=lambda row:(row['planar_distance_m'],
                                  row['vertical_delta_m'], row['episode_id']))
        for row in rows:
            cup_anchor = np.asarray(pf.snap_point(row['cup_xyz']), float)
            if not np.isfinite(cup_anchor).all():
                row['failure'] = 'cup_no_navmesh_anchor'
                continue
            result = probe(navmesh, cup_anchor, row['goal_xyz'],
                           resolution=.15, margin=3.)
            row['cup_anchor_xyz'] = cup_anchor.tolist()
            row['body_clearance'] = result
        results.append(dict(scene_id=scene_id,total_pairs=len(rows),
                            candidates=rows))
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps([{ 'scene_id': r['scene_id'], 'total_pairs':r['total_pairs'],
        'top':[(x['episode_id'],round(x['planar_distance_m'],2),
                x.get('body_clearance',{}).get('within_reach'))
               for x in r['candidates'][:10]],
        'accessible_pairs':sum(bool(x.get('body_clearance',{}).get('within_reach'))
                               for x in r['candidates'])}
        for r in results], indent=2))


if __name__ == '__main__':
    main()
