"""Read-only artifact checks for verify_c1_habitat_abi.py development runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = load(args.root / 'report.json')
    summary = dict(scope=report['scope'], run_status=report.get('status', 'running'), tasks={})
    for task, pair in report['tasks'].items():
        item = dict(pair)
        initial_arrays = []
        observation_sequences, physical_sequences = [], []
        for abi in ('legacy_v1', 'semantic_v2'):
            directory = args.root / task / abi
            detail = load(directory / 'report.json')
            episodes = list((directory / 'habitat' / 'episodes').iterdir())
            if len(episodes) != 1:
                raise ValueError(f'{task}/{abi}: expected exactly one episode')
            episode = episodes[0]
            observation_sequences.append(sorted(episode.glob('observe_*')))
            # Episode UUIDs and receipt hashes naturally differ; compare the
            # actual physical trace fields, preserving their order and values.
            physical_keys = ('robot_id', 'plan_id', 'points_xyz', 'physics_tick_begin',
                             'physics_tick_end', 'collision_count', 'episode_seed',
                             'navigation_failure')
            physical_rows = [json.loads(line) for line in
                (directory / 'habitat' / 'execution_receipts.jsonl').read_text().splitlines()]
            skill_status = Counter()
            for row in physical_rows:
                receipt = row.get('high_level_skill') or {}
                if receipt:
                    skill_status[(str(receipt.get('status', 'unavailable')),
                                  str(receipt.get('failure_reason', '')))] += 1
            physical_sequences.append([{key: row[key] for key in physical_keys}
                                       for row in physical_rows])
            with np.load(episode / 'observe_000000' / 'observation.npz', allow_pickle=False) as data:
                initial_arrays.append({key: data[key] for key in data.files})
            execution_bytes = (directory / 'execution.jsonl').read_bytes()
            rows = [json.loads(line) for line in execution_bytes.decode().splitlines()]
            skills = Counter(c['skill'] for row in rows for c in row['controls'])
            audits = detail['audits']
            item[abi] = dict(segments=detail['segments'], environment_ended=detail['environment_ended'],
                completed=detail['completed'], executed_skills=dict(skills),
                skill_receipt_status=[dict(status=status, failure_reason=reason, count=count)
                                      for (status, reason), count in sorted(skill_status.items())],
                boundary_count=len(audits),
                permutation_trials=sum(a['permutation_trials'] for a in audits),
                reference_remapping_trials=len(audits),
                candidate_rows=sum(a['candidates'] for a in audits),
                unknown_candidate_rows=sum(a['unknown_candidates'] for a in audits),
                task_bindings=sum(a['task_bindings'] for a in audits),
                delivered_route_bindings=sum(a['delivered_routes'] for a in audits),
                menu_skills=dict(sum((Counter(a['skills']) for a in audits), Counter())),
                execution_file_sha256=hashlib.sha256(execution_bytes).hexdigest())
            item[abi]['unknown_fraction'] = (item[abi]['unknown_candidate_rows'] /
                item[abi]['candidate_rows'] if item[abi]['candidate_rows'] else None)
            manifest = load(episode / 'candidate_abi.json')
            if manifest['abi_version'] != abi:
                raise AssertionError('ABI manifest mismatch')
            if abi == 'semantic_v2':
                audit_rows = [json.loads(line) for line in (episode / 'candidate_audit.jsonl').read_text().splitlines()]
                if len(audit_rows) != len(audits):
                    raise AssertionError('audit boundary count mismatch')
                for row in audit_rows:
                    count = len(row['candidates'])
                    if row['schema_sha256'] != manifest['schema_sha256']:
                        raise AssertionError('schema changed within episode')
                    if row['feasibility_label'][:count] != [-1] * count:
                        raise AssertionError('menu existence was incorrectly made a known feasibility label')
                    if any(value != -2 for value in row['feasibility_label'][count:]):
                        raise AssertionError('padding feasibility mismatch')
                item[abi]['audit_labels_unknown_and_padding_verified'] = True
        left, right = initial_arrays
        if left.keys() != right.keys():
            raise AssertionError('initial observation tensor names differ')
        different = [key for key in left if not np.array_equal(left[key], right[key])]
        item['initial_observation_tensor_count'] = len(left)
        item['initial_observation_different_tensors'] = different
        item['initial_observation_exact_match'] = not different
        before, after = observation_sequences
        mismatches = []
        for index, (left_path, right_path) in enumerate(zip(before, after)):
            with np.load(left_path / 'observation.npz', allow_pickle=False) as left_data, \
                    np.load(right_path / 'observation.npz', allow_pickle=False) as right_data:
                if set(left_data.files) != set(right_data.files):
                    mismatches.append(dict(boundary=index, field='tensor_names'))
                else:
                    mismatches.extend(dict(boundary=index, field=key) for key in left_data.files
                                      if not np.array_equal(left_data[key], right_data[key]))
        item['recorded_observation_boundary_count'] = [len(before), len(after)]
        item['recorded_observation_mismatches'] = mismatches
        item['recorded_observation_exact_match'] = len(before) == len(after) and not mismatches
        item['physical_receipt_count'] = [len(value) for value in physical_sequences]
        item['physical_traces_exact_match'] = physical_sequences[0] == physical_sequences[1]
        summary['tasks'][task] = item
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if report.get('status') != 'passed':
        raise SystemExit('acceptance has not passed')
    if any(not value['paired_execution_exact_match'] or not value['initial_observation_exact_match']
           or not value['recorded_observation_exact_match'] or not value['physical_traces_exact_match']
           for value in summary['tasks'].values()):
        raise SystemExit('artifact comparison failed')


if __name__ == '__main__':
    main()
