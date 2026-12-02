#!/usr/bin/env python3
"""Summarize recorded skill endpoints and static NavMesh probes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def summarize(audit, navmesh):
    if len(audit['rows']) != len(navmesh['rows']):
        raise ValueError('audit and NavMesh row counts differ')
    result = {}
    for skill in ('PLACE', 'PICK', 'OPEN'):
        rows = [row for row in audit['rows'] if row['skill'] == skill]
        failures = [row for row in rows if row['status'] == 'failed']
        successes = [row for row in rows if row['status'] == 'success']
        nav_failed = [row for row in navmesh['rows']
                      if row['skill'] == skill and row['status'] == 'failed']
        if len(failures) != len(nav_failed):
            raise ValueError(f'NavMesh failure count differs for {skill}')
        result[skill] = dict(
            attempts=len(rows), successes=len(successes), failures=len(failures),
            failures_over_reach_1p3m=sum(
                row['endpoint_planar_distance_m'] > 1.3 for row in failures),
            failures_with_at_least_10_collisions=sum(
                row['collision_count'] >= 10 for row in failures),
            failures_stationary_within_10cm=sum(
                row['planar_displacement_m'] <= .1 for row in failures),
            failure_distance_median_m=median(
                row['endpoint_planar_distance_m'] for row in failures),
            failure_distance_range_m=[
                min(row['endpoint_planar_distance_m'] for row in failures),
                max(row['endpoint_planar_distance_m'] for row in failures)],
            success_distance_max_m=max(
                row['endpoint_planar_distance_m'] for row in successes),
            failed_static_navmesh_path_exists=sum(
                row['path_exists'] for row in nav_failed),
            failure_targets=dict(sorted(Counter(
                row['target_id'] for row in failures).items())),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--navmesh', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.audit.read_text()),
                       json.loads(args.navmesh.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
