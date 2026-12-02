#!/usr/bin/env python3
"""Relocate a resumable C3 run without changing its learning contract."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil


def _replace_prefix(value, old, new):
    value, old, new = str(value), str(old), str(new)
    if value == old:
        return new
    prefix = old.rstrip('/') + '/'
    if value.startswith(prefix):
        return new.rstrip('/') + '/' + value[len(prefix):]
    return value


def _replace_dataset_marker(value, marker, destination):
    value = str(value)
    token = '/' + marker
    if token not in value:
        return value
    prefix, suffix = value.split(token, 1)
    del prefix
    if suffix and not suffix.startswith('/'):
        return value
    return str(destination).rstrip('/') + suffix


def relocate_manifest(source, run, data, frozen_holdout,
                      worker_gpus, worker_gpu_offset):
    """Rewrite paths and GPU placement while preserving model/data settings."""
    manifest = deepcopy(source)
    workers = manifest.get('workers', [])
    if not workers:
        raise ValueError('saved integration manifest has no workers')
    first_output = Path(workers[0]['kwargs']['output'])
    if first_output.parent.name != 'habitat_workers':
        raise ValueError(f'cannot infer source run from worker output: {first_output}')
    old_run = first_output.parent.parent
    old_frozen = Path(manifest['frozen_holdout']['path'])
    run, data = Path(run).resolve(), Path(data).resolve()
    frozen_holdout = Path(frozen_holdout).resolve()
    replacements = {
        'training_scenes_50': data / 'training_scenes_50',
        'ReplicaCAD_dataset': data / 'ReplicaCAD_dataset',
    }

    def rewrite(value):
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if not isinstance(value, str):
            return value
        value = _replace_prefix(value, old_run, run)
        value = _replace_prefix(value, old_frozen, frozen_holdout)
        for marker, destination in replacements.items():
            value = _replace_dataset_marker(value, marker, destination)
        return value

    manifest = rewrite(manifest)
    worker_gpus = int(worker_gpus)
    worker_gpu_offset = int(worker_gpu_offset)
    if worker_gpus < 1 or worker_gpu_offset < 0:
        raise ValueError('worker GPU count must be positive and offset nonnegative')
    manifest['worker_gpus'] = worker_gpus
    manifest['worker_gpu_offset'] = worker_gpu_offset
    for index, worker in enumerate(manifest['workers']):
        worker['kwargs']['gpu_device_id'] = (
            worker_gpu_offset + index % worker_gpus)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True,
                        help='unpacked checkpoint and Replay directory')
    parser.add_argument('--data', type=Path, required=True,
                        help='configured c3-explore-data-v1 directory')
    parser.add_argument('--frozen-holdout', type=Path,
                        help='defaults to DATA/runtime/frozen_evaluation')
    parser.add_argument('--worker-gpus', type=int, default=1)
    parser.add_argument('--worker-gpu-offset', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    run, data = args.run.resolve(), args.data.resolve()
    frozen = (args.frozen_holdout or
              data / 'runtime' / 'frozen_evaluation').resolve()
    required = [run / 'config.yaml', run / 'integration.json',
                run / 'ckpt' / 'latest', run / 'replay',
                data / 'training_scenes_50' / 'MANIFEST.json',
                data / 'ReplicaCAD_dataset',
                data / 'runtime' / 'train_spec.json',
                frozen / 'manifest.json']
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f'missing resume inputs: {missing}')

    backup = run / 'integration.source.json'
    source_path = backup if backup.exists() else run / 'integration.json'
    source = json.loads(source_path.read_text())
    relocated = relocate_manifest(source, run, data, frozen,
                                  args.worker_gpus,
                                  args.worker_gpu_offset)
    if not args.dry_run:
        if not backup.exists():
            shutil.copy2(run / 'integration.json', backup)
        (run / 'integration.json').write_text(
            json.dumps(relocated, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(
        run=str(run), data=str(data), frozen_holdout=str(frozen),
        worker_gpus=args.worker_gpus,
        worker_gpu_offset=args.worker_gpu_offset,
        checkpoint=(run / 'ckpt' / 'latest').read_text().strip(),
        dry_run=args.dry_run), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
