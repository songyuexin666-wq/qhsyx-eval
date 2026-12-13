#!/usr/bin/env python3
"""Finalize and audit a C3 holdout before it is used for model evaluation.

The collector records episode bytes, but collection alone does not prove that
the episodes are independent of training.  This command makes that proof
explicit: holdout scenes/variants must be listed as excluded by the training
spec, the reset seed must differ, and no episode byte hash may occur in the
training replay roots.  Only after these checks does it rewrite the manifest
with a new frozen hash and an auditable independence record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha256_values(value):
    """Find recorded file hashes in JSON replay metadata."""
    values = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower().endswith('sha256') and isinstance(item, str):
                if SHA256_RE.fullmatch(item):
                    values.add(item)
            values.update(_sha256_values(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            values.update(_sha256_values(item))
    return values


def replay_fingerprints(roots):
    """Return file and metadata hashes found below training replay roots."""
    fingerprints = set()
    checked_files = 0
    for raw_root in roots:
        root = Path(raw_root).resolve()
        if not root.exists():
            raise FileNotFoundError(f'training replay root does not exist: {root}')
        files = [root] if root.is_file() else sorted(
            path for path in root.rglob('*') if path.is_file())
        for path in files:
            checked_files += 1
            fingerprints.add(file_sha256(path))
            if path.suffix.lower() == '.json':
                try:
                    fingerprints.update(_sha256_values(
                        json.loads(path.read_text())))
                except (OSError, ValueError, TypeError):
                    # A non-JSON artifact with a .json suffix cannot establish
                    # a collision, but its own byte hash is still checked.
                    pass
    return fingerprints, checked_files


def _load_manifest(dataset: Path):
    path = dataset / 'manifest.json'
    manifest = json.loads(path.read_text())
    expected = str(manifest.pop('frozen_sha256', ''))
    actual = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    if actual != expected:
        raise ValueError('holdout manifest hash mismatch')
    manifest['frozen_sha256'] = expected
    return manifest


def _episode_rows(dataset, manifest):
    raw_rows = manifest.get('episodes')
    if (manifest.get('schema') != 'c3_frozen_observed_openloop'
            or not isinstance(raw_rows, list) or not raw_rows
            or any(not isinstance(row, dict) for row in raw_rows)):
        raise ValueError('dataset is not a c3 frozen open-loop holdout')
    try:
        if int(manifest.get('max_horizon', 0)) < 20:
            raise ValueError('dataset horizon is too short')
        rows = tuple(raw_rows)
        seeds = [int(row['episode_seed']) for row in rows]
        files = [row['file'] for row in rows]
        if (any(not isinstance(file, str) or not file for file in files)
                or len(set(files)) != len(files) or len(set(seeds)) != len(seeds)):
            raise ValueError('holdout files and seeds must be present and unique')
    except (KeyError, TypeError) as exc:
        raise ValueError('malformed holdout episode') from exc
    hashes = set()
    for row in rows:
        episode = (dataset / str(row.get('file', ''))).resolve()
        if (dataset not in episode.parents or not episode.is_file()
                or file_sha256(episode) != str(row.get('sha256', ''))):
            raise ValueError(f'holdout episode hash mismatch: {row.get("file")}')
        hashes.add(str(row['sha256']))
    return rows, hashes



def finalize(dataset: Path, training_spec: Path, training_seed: int,
             training_replay, *, holdout_spec=None, source_runs=None,
             teacher_datasets=None, teacher_specs=None, scope='scene_disjoint'):
    from c3_holdout_audit import audit_sources
    if holdout_spec is None or source_runs is None or teacher_datasets is None:
        raise ValueError('explicit holdout spec, source runs, and teacher datasets required')
    dataset = dataset.resolve()
    manifest = _load_manifest(dataset)
    independence = audit_sources(manifest, dataset=dataset, training_spec=training_spec,
        holdout_spec=holdout_spec, training_seed=training_seed,
        training_replay=training_replay, source_runs=source_runs,
        teacher_datasets=teacher_datasets, teacher_specs=teacher_specs, scope=scope)
    manifest['training_replay_excluded'] = True
    manifest['independence'] = independence
    manifest.pop('frozen_sha256', None)
    manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (dataset / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    return dict(dataset=str(dataset), frozen_sha256=manifest['frozen_sha256'],
                episodes=len(manifest['episodes']), independence=independence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True,
                        help='output directory created by evaluate_c3_world_model.py collect')
    parser.add_argument('--training-spec', type=Path, required=True)
    parser.add_argument('--training-seed', type=int, required=True)
    parser.add_argument('--training-replay', type=Path, action='append', required=True,
                        help='training Replay directory or file; repeat for multiple roots')
    parser.add_argument('--holdout-spec', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, action='append', required=True)
    parser.add_argument('--teacher-dataset', type=Path, action='append', default=[])
    parser.add_argument('--teacher-spec', action='append', default=[], metavar='DATASET=SPEC',
                        help='worker spec evidence for a teacher dataset; repeat as needed')
    parser.add_argument('--scope', choices=('scene_disjoint', 'task_disjoint'),
                        default='scene_disjoint')
    args = parser.parse_args()
    teacher_specs = {}
    for entry in args.teacher_spec:
        if '=' not in entry:
            parser.error('--teacher-spec requires DATASET=SPEC')
        dataset, spec = entry.split('=', 1)
        if not dataset or not spec or dataset in teacher_specs:
            parser.error('invalid or duplicate --teacher-spec')
        teacher_specs[dataset] = spec
    result = finalize(args.dataset, args.training_spec, args.training_seed,
                      args.training_replay, holdout_spec=args.holdout_spec,
                      source_runs=args.source_run, teacher_datasets=args.teacher_dataset,
                      teacher_specs=teacher_specs, scope=args.scope)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
