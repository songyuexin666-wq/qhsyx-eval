#!/usr/bin/env python3
"""Audit execution-time interaction positions against configured target anchors."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from c3_dreamerv3_scene_pool import load_scene_pool


def target_positions(manifest):
    result = {}
    for scene in load_scene_pool(manifest):
        for variant in scene.get('task_variants', (scene,)):
            for target in variant.get('skill_targets', ()):
                if target.get('facility') is not None:
                    continue
                key = target['target_id']
                position = tuple(target['position_xyz'])
                if key in result and result[key] != position:
                    raise ValueError(f'target position changed across variants: {key}')
                result[key] = position
    return result


def audit(manifest, workers):
    positions = target_positions(manifest)
    rows = []
    for worker in workers:
        for line in (worker / 'execution_receipts.jsonl').open():
            receipt = json.loads(line)
            skill = receipt.get('high_level_skill') or {}
            name = skill.get('skill')
            if name not in {'PICK', 'PLACE', 'OPEN', 'CLOSE'}:
                continue
            target_id = skill.get('target_id', '')
            target = positions.get(target_id)
            points = receipt.get('points_xyz') or []
            if not points:
                raise ValueError('interaction receipt lacks physical positions')
            final = points[-1]
            distance = (math.dist((final[0], final[2]), (target[0], target[2]))
                        if target is not None else None)
            displacement = math.dist((points[0][0], points[0][2]),
                                     (final[0], final[2]))
            rows.append(dict(
                worker=worker.name, episode_id=receipt['episode_id'],
                episode_seed=receipt.get('episode_seed'),
                robot_id=receipt['robot_id'], skill=name,
                target_id=target_id, status=('success' if skill.get('effect') else 'failed'),
                effect=skill.get('effect', ''),
                failure_reason=skill.get('failure_reason', ''),
                target_found=target is not None,
                target_xyz=target, start_xyz=points[0], final_xyz=final,
                endpoint_planar_distance_m=distance,
                endpoint_vertical_delta_m=(abs(final[1] - target[1])
                                           if target is not None else None),
                planar_displacement_m=displacement,
                collision_count=receipt.get('collision_count', 0),
                navigation_failure=receipt.get('navigation_failure', ''),
                plan_id=receipt['plan_id']))
    counts = {}
    for skill in sorted(set(row['skill'] for row in rows)):
        grouped = [row for row in rows if row['skill'] == skill]
        reached = [row for row in grouped if row['target_found']]
        failed = [row for row in reached if row['status'] == 'failed']
        counts[skill] = dict(
            attempts=len(grouped), success=sum(row['status'] == 'success' for row in grouped),
            targets_found=len(reached),
            reasons=dict(Counter(row['failure_reason'] for row in grouped
                                 if row['status'] == 'failed')),
            failed_above_g1_1p3m=sum(row['endpoint_planar_distance_m'] > 1.3
                                     for row in failed if row['robot_id'] == 'g1'),
            failed_within_g1_1p3m=sum(row['endpoint_planar_distance_m'] <= 1.3
                                      for row in failed if row['robot_id'] == 'g1'),
            failed_stationary_10cm=sum(row['planar_displacement_m'] <= .1
                                       for row in failed),
            failed_collision_10plus=sum(row['collision_count'] >= 10
                                        for row in failed),
            failed_distance_min_m=(min(row['endpoint_planar_distance_m'] for row in failed)
                                   if failed else None),
            failed_distance_max_m=(max(row['endpoint_planar_distance_m'] for row in failed)
                                   if failed else None))
    return dict(schema='c3_skill_execution_precondition_audit_v1',
                manifest=str(manifest), workers=[str(w) for w in workers],
                counts=counts, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--worker', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest, args.worker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(args.output), counts=result['counts']),
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
