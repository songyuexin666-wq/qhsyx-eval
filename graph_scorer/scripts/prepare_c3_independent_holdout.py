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
    rows = tuple(manifest.get('episodes', ()))
    if (manifest.get('schema') != 'c3_frozen_observed_openloop'
            or int(manifest.get('max_horizon', 0)) < 20 or not rows):
        raise ValueError('dataset is not a c3 frozen open-loop holdout')
    seeds = [row.get('episode_seed') for row in rows]
    if any(seed is None for seed in seeds) or len(set(map(int, seeds))) != len(seeds):
        raise ValueError('holdout episode seeds must be present and unique')
    hashes = set()
    for row in rows:
        episode = (dataset / str(row.get('file', ''))).resolve()
        if (dataset not in episode.parents or not episode.is_file()
                or file_sha256(episode) != str(row.get('sha256', ''))):
            raise ValueError(f'holdout episode hash mismatch: {row.get("file")}')
        hashes.add(str(row['sha256']))
    return rows, hashes


def finalize(dataset: Path, training_spec: Path, training_seed: int,
             training_replay):
    dataset = dataset.resolve()
    training_spec = training_spec.resolve()
    manifest = _load_manifest(dataset)
    rows, episode_hashes = _episode_rows(dataset, manifest)
    spec = json.loads(training_spec.read_text())
    excluded_scenes = {str(value) for value in spec.get('exclude_scene_ids', ())}
    excluded_variants = {
        str(value) for value in spec.get('exclude_task_variant_ids', ())}
    if not excluded_scenes and not excluded_variants:
        raise ValueError('training spec must explicitly exclude holdout scenes or variants')
    bad_rows = [
        dict(scene_id=row.get('scene_id'), variant_id=row.get('variant_id'))
        for row in rows
        if (str(row.get('scene_id', '')) not in excluded_scenes
            and str(row.get('variant_id', '')) not in excluded_variants)
    ]
    if bad_rows:
        raise ValueError(f'holdout rows are not excluded by training spec: {bad_rows[:3]}')
    holdout_seed = int(manifest.get('seed', -1))
    if holdout_seed == int(training_seed):
        raise ValueError('holdout seed must differ from training seed')
    replay_roots = [Path(path).resolve() for path in training_replay]
    if not replay_roots:
        raise ValueError('at least one training replay root is required')
    for root in replay_roots:
        if root == dataset or root in dataset.parents or dataset in root.parents:
            raise ValueError('holdout dataset must be separate from training replay')
    replay_hashes, checked_files = replay_fingerprints(replay_roots)
    overlap = sorted(episode_hashes & replay_hashes)
    if overlap:
        raise ValueError(f'holdout episode bytes occur in training replay: {overlap[:3]}')

    independence = dict(
        schema='c3_independence_audit_v1',
        status='verified',
        training_seed=int(training_seed),
        holdout_seed=holdout_seed,
        training_spec_sha256=file_sha256(training_spec),
        excluded_scene_ids=sorted(excluded_scenes),
        excluded_task_variant_ids=sorted(excluded_variants),
        training_replay_roots=[str(root) for root in replay_roots],
        training_replay_files_checked=checked_files,
        episode_hashes_checked=len(episode_hashes),
        episode_hash_overlap_count=0,
        verifier='prepare_c3_independent_holdout.py',
    )
    manifest['training_replay_excluded'] = True
    manifest['independence'] = independence
    manifest.pop('frozen_sha256', None)
    manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (dataset / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    return dict(dataset=str(dataset), frozen_sha256=manifest['frozen_sha256'],
                episodes=len(rows), independence=independence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True,
                        help='output directory created by evaluate_c3_world_model.py collect')
    parser.add_argument('--training-spec', type=Path, required=True)
    parser.add_argument('--training-seed', type=int, required=True)
    parser.add_argument('--training-replay', type=Path, action='append', required=True,
                        help='training Replay directory or file; repeat for multiple roots')
    args = parser.parse_args()
    result = finalize(args.dataset, args.training_spec, args.training_seed,
                      args.training_replay)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
