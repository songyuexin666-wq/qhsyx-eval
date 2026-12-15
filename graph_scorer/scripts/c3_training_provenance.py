"""Actual input and reset evidence for new auditable training runs.

Physical reset poses are audit-only metadata; they never enter policy tensors.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def validate_selected_assets(spec, pool, output):
    if spec.get('qualification') != 'habitat_observed_exploration':
        return
    from c3_holdout_audit import _scene_identity
    for row in pool:
        try:
            _scene_identity(row)
            if row.get('navmesh') and not Path(row['navmesh']).is_file():
                raise FileNotFoundError(row['navmesh'])
        except (ValueError, OSError) as error:
            write_json(Path(output) / 'asset_failure.json', dict(scene_id=row.get('scene_id'),
                error=str(error), classification='selected_required_asset_missing_or_invalid'))
            raise


def freeze_worker_spec(source, output, *, resolved=None):
    from train_c3_dreamerv3_official import _scene_pool
    source, output = Path(source).resolve(), Path(output).resolve()
    original = json.loads(source.read_text())
    inputs = {str(source): sha256(source)}
    if original.get('scene_manifest'):
        manifest = Path(original['scene_manifest']).resolve()
        inputs[str(manifest)] = sha256(manifest)
    target = output / 'worker_spec.json'
    record = output / 'worker_spec_inputs.json'
    if target.exists():
        saved = json.loads(record.read_text())
        if saved['inputs'] != inputs or saved['resolved_sha256'] != sha256(target):
            raise ValueError('worker spec input or frozen resolved contract changed')
        frozen = json.loads(target.read_text())
        validate_selected_assets(frozen, frozen.get('worker_scenes', ()), output)
        return frozen
    spec = deepcopy(original if resolved is None else resolved)
    pool = _scene_pool(spec)
    for key in ('scene_manifest', 'exclude_scene_ids', 'exclude_task_variant_ids'):
        spec.pop(key, None)
    validate_selected_assets(spec, pool, output)
    if pool:
        spec['worker_scenes'] = pool
    write_json(target, spec)
    write_json(record, dict(schema='c3_resolved_worker_spec_v1', inputs=inputs,
                            resolved_sha256=sha256(target)))
    return spec


def dataset_record(path):
    path = Path(path).resolve()
    return dict(path=str(path), manifest_sha256=sha256(path / 'manifest.json'))


def ensure_lineage(run, datasets=()):
    run = Path(run)
    path = run / 'lineage.json'
    fork = run / 'fork_origin.json'
    if fork.exists():
        path = fork
    if path.exists():
        doc = json.loads(path.read_text())
        sources = doc.get('source_datasets')
        if not isinstance(sources, list):
            raise ValueError('run lineage lacks source datasets')
        for row in sources:
            if dataset_record(row['path'])['manifest_sha256'] != row['manifest_sha256']:
                raise ValueError('historical teacher manifest hash changed')
        declared = {row['path'] for row in sources}
        for dataset in datasets:
            if str(Path(dataset).resolve()) not in declared:
                raise ValueError('resume cannot add undeclared teacher inputs; prepare an explicit new run')
        return doc
    if any(p.is_file() for name in ('replay', 'ckpt') for p in (run / name).rglob('*')):
        raise ValueError('existing Replay/checkpoint lacks lineage; cannot infer scratch')
    sources = [dataset_record(path) for path in datasets]
    if len({row['path'] for row in sources}) != len(sources):
        raise ValueError('duplicate teacher dataset')
    doc = dict(schema='c3_training_lineage_v1', initialization='scratch',
               source_run=None, source_datasets=sources)
    write_json(path, doc)
    return doc


def actual_reset(metadata):
    """Validate physical poses captured after simulator reset/spawn correction."""
    center = np.asarray(metadata.get('spawn_center_xyz'), dtype=float)
    robots = metadata.get('robot_spawns_xyz')
    if (center.shape != (3,) or not np.isfinite(center).all()
            or not isinstance(robots, dict) or not robots):
        raise ValueError('actual spawn evidence missing')
    for point in robots.values():
        value = np.asarray(point, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('actual spawn evidence invalid')
    if metadata.get('episode_seed') is None or not metadata.get('scene_id'):
        raise ValueError('actual reset scene/seed missing')
    return dict(scene_id=str(metadata['scene_id']), episode_seed=int(metadata['episode_seed']),
                spawn_center_xyz=center.tolist(), robot_spawns_xyz=deepcopy(robots),
                variant_id=metadata.get('variant_id'))


def append_reset(run, metadata, stepid):
    row = actual_reset(metadata)
    stepid = np.asarray(stepid)
    if stepid.dtype != np.uint8 or stepid.shape != (20,):
        raise ValueError('reset stepid must be 20 actual Replay bytes')
    row['stepid'] = stepid.tobytes().hex()
    path = Path(run) / 'reset_history.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(row, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return row


def add_replay_row(replay, row, worker, *, run, reset=None):
    if bool(row['is_first']):
        reset = actual_reset(reset)
    stepid = replay.add(row, worker)
    if bool(row['is_first']):
        append_reset(run, reset, stepid)


def copy_replay_inventory(source, output):
    """Retain proven empty tails while isolated migrations rewrite NPZ hashes."""
    source, output = Path(source), Path(output)
    if not (source / 'replay_inventory.json').exists():
        return
    verify_replay_inventory(source)
    inventory = json.loads((source / 'replay_inventory.json').read_text())
    for row in inventory['chunks']:
        path = output / 'replay' / row['file']
        row.update(sha256=sha256(path), bytes=path.stat().st_size)
    write_json(output / 'replay_inventory.json', inventory)


def publish_replay_inventory(run, replay):
    """Publish only after synchronous save; retain previously observed empty tails."""
    if not replay.save_complete:
        raise ValueError('Replay inventory requires completed synchronous save')
    run = Path(run).resolve()
    target = run / 'replay_inventory.json'
    old = json.loads(target.read_text()) if target.exists() else None
    chunks = []
    for path in sorted((run / 'replay').glob('*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            count = len(archive['stepid'])
        chunks.append(dict(file=path.name, rows=count, bytes=path.stat().st_size, sha256=sha256(path)))
    current_files = {row['file']: row for row in chunks}
    if old and any(current_files.get(row['file']) != row for row in old['chunks']):
        raise ValueError('previously saved Replay files changed or disappeared')
    present = {row['file'].rsplit('-', 3)[1] for row in chunks}
    tails = {row['uuid']: row for row in (old or {}).get('open_tails', [])
             if row['uuid'] not in present}
    for worker, (uuid, index) in replay.current.items():
        chunk = replay.chunks[uuid]
        if index != 0 or chunk.length != 0:
            raise ValueError('Replay inventory requires completed synchronous save')
        tails[str(uuid)] = dict(worker=int(worker), uuid=str(uuid), length=0)
    doc = dict(schema='c3_replay_inventory_v1', chunks=chunks, open_tails=list(tails.values()))
    write_json(target, doc)
    return doc


def verify_replay_inventory(run):
    run = Path(run).resolve()
    doc = json.loads((run / 'replay_inventory.json').read_text())
    if doc.get('schema') != 'c3_replay_inventory_v1':
        raise ValueError('invalid Replay inventory schema')
    actual = {str(path.relative_to(run / 'replay')): path
              for path in (run / 'replay').rglob('*.npz')}
    declared = {row['file']: row for row in doc['chunks']}
    if len(declared) != len(doc['chunks']) or set(actual) != set(declared):
        raise ValueError('Replay inventory file coverage mismatch')
    successors, present = set(), set()
    for name, path in actual.items():
        row = declared[name]
        _, uuid, successor, count = path.stem.rsplit('-', 3)
        if (row['sha256'] != sha256(path) or row['bytes'] != path.stat().st_size
                or row['rows'] != int(count)):
            raise ValueError('Replay inventory chunk hash/count mismatch')
        import zipfile
        from c3_holdout_audit import _array_shape
        with zipfile.ZipFile(path) as archive:
            shape = _array_shape(archive, 'stepid')
            if not shape or shape[0] != int(count):
                raise ValueError('Replay inventory row count mismatch')
        present.add(uuid); successors.add(successor)
    tails = set()
    for row in doc['open_tails']:
        uuid = row.get('uuid')
        if (set(row) != {'worker', 'uuid', 'length'} or row['length'] != 0
                or not isinstance(row['worker'], int) or not isinstance(uuid, str)
                or len(uuid) != 22 or not uuid.isalnum() or uuid in present or uuid in tails):
            raise ValueError('Replay inventory invalid empty tail')
        tails.add(uuid)
    if (successors - present - {'0'}) - tails:
        raise ValueError('Replay inventory has undeclared missing successor')
    return tails


def publish_reset_identities(run, replay=None):
    run = Path(run).resolve()
    path = run / 'reset_history.jsonl'
    if not path.exists():
        raise ValueError('complete reset history missing')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    lookup = {row['stepid']: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('duplicate reset stepid')
    current = []
    for chunk in sorted((run / 'replay').glob('*.npz')):
        with np.load(chunk, allow_pickle=False) as archive:
            for index in np.flatnonzero(archive['is_first']):
                stepid = archive['stepid'][index].tobytes().hex()
                if stepid not in lookup:
                    raise ValueError('Replay reset lacks actual history evidence')
                current.append(lookup[stepid])
    doc = dict(schema='c3_reset_identities_v2', resets=current,
               history=dict(path=str(path), sha256=sha256(path)))
    write_json(run / 'reset_identities.json', doc)
    if replay is not None:
        publish_replay_inventory(run, replay)
    return doc


def teacher_generator(record=None):
    if record is None:
        return dict(generator=dict(schema='c3_teacher_generator_v1', kind='model_free'),
                    source_datasets=[])
    run = Path(record['source_run'])
    if not any((run / name).is_file() for name in ('lineage.json', 'fork_origin.json')):
        raise ValueError('source model lineage missing')
    lineage = ensure_lineage(run)
    return dict(generator=dict(schema='c3_teacher_generator_v1', kind='model',
                    source_run=str(run), source_checkpoint=record['id']),
                source_checkpoint_agent_sha256=record['agent_sha256'],
                source_checkpoint_config_sha256=record['config_sha256'],
                source_datasets=deepcopy(lineage['source_datasets']))


def import_scratch_teachers(replay, datasets, obs_space, ext_space, run, *,
                            semantic_worker_spec=None, semantic_train_pool=None):
    """Import exact immutable episode rows into a NEW scratch agent's Replay."""
    from prepare_c3_teacher_replay import _validate_teacher_rows
    expected = {k:(v.dtype, v.shape) for spaces in (obs_space, ext_space)
                for k,v in spaces.items() if k not in ('stepid', 'teacher_mask', 'consec')}
    expected['plan'] = (np.dtype('int32'), ())
    semantic='candidate_valid' in expected
    if semantic and (semantic_worker_spec is None or semantic_train_pool is None):
        raise ValueError('semantic teacher importer requires declared train-only scene/task/source pool')
    records = []
    for dataset in datasets:
        dataset = Path(dataset).resolve()
        manifest = json.loads((dataset / 'manifest.json').read_text())
        if 'nsr_next_labels' in expected:
            from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA
            if manifest.get('nsr_target_schema')!=NSR_TARGET_SCHEMA:
                raise ValueError('NSR teacher target schema mismatch')
        if semantic:
            from c3_semantic_teacher import validate_semantic_dataset
            validate_semantic_dataset(manifest,dataset,semantic_worker_spec,semantic_train_pool)
            receipts = None
            if 'bc_local_success' in expected:
                from c3_semantic_teacher import native_index
                receipts = native_index(dataset)
                if not receipts:
                    raise ValueError('partial BC requires the native teacher receipt ledger')
        if manifest.get('generator', {}).get('kind') not in ('model', 'model_free'):
            raise ValueError('teacher generator provenance missing')
        if not isinstance(manifest.get('source_datasets'), list):
            raise ValueError('teacher input provenance missing')
        for episode in manifest.get('episodes', ()):
            path = (dataset / episode['file']).resolve()
            if dataset not in path.parents or sha256(path) != episode['sha256']:
                raise ValueError('teacher episode hash mismatch')
            reset = actual_reset(episode)
            with np.load(path, allow_pickle=False) as archive:
                rows = {key[5:]:archive[key] for key in archive.files if key.startswith('obs__')}
                rows.update({key[7:]:archive[key] for key in archive.files if key.startswith('extra__')})
                rows['plan'] = archive['plan']
            if manifest['generator']['kind'] == 'model_free':
                # These are initialization caches, never teacher observations.
                # The pinned learner recomputes them during Replay updates.
                for key in ('dyn/deter', 'dyn/stoch'):
                    if key in expected and key not in rows:
                        dtype, shape = expected[key]
                        rows[key] = np.zeros((len(rows['plan']), *shape), dtype=dtype)
            if 'nsr_next_labels' in expected:
                from c3_nsr_replay import validate_target_fields
                validate_target_fields(rows)
            if 'bc_local_success' in expected:
                rows['bc_local_success'] = np.zeros((len(rows['plan']),3),bool)
            _validate_teacher_rows(rows, expected, episode)
            if semantic:
                from c3_semantic_teacher import validate_semantic_bindings
                validate_semantic_bindings(rows,episode,dataset,receipts=receipts)
            for index in range(len(rows['plan'])):
                row = {k:v[index] for k,v in rows.items()}
                row['teacher_mask'] = np.bool_(True)
                add_replay_row(replay, row, 1000000, run=run, reset=reset)
            records.append(dict(dataset=dataset_record(dataset), file=episode['file'],
                                sha256=episode['sha256'], rows=len(rows['plan'])))
    if not records:
        raise ValueError('declared teacher datasets contain no episodes')
    write_json(Path(run) / 'teacher_imports.json', dict(schema='c3_teacher_imports_v1', imports=records))
    return records
