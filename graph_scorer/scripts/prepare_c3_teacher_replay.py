#!/usr/bin/env python3
"""Build an isolated Dreamer Replay fork from verified teacher datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np

from evaluate_c3_world_model import file_sha256
from train_c3_dreamerv3_official import _scene_pool
from c3_training_provenance import (add_replay_row, actual_reset, publish_reset_identities,
                                    verify_replay_inventory, write_json)


TEACHER_MASK = 'teacher_mask'
TEACHER_SKILLS = (
    'HOLD', 'GOTO', 'OPEN', 'CLOSE', 'PRESS_BUTTON', 'PICK', 'PLACE',
    'CLIMB_STAIRS', 'SELECT',
)


def _teacher_skill_rows(rows):
    """Count actionable demonstration rows containing each selected skill."""
    if not {'candidatevalid', 'candidates'} <= rows.keys():
        raise ValueError('semantic teacher Replay importer is unavailable; legacy candidate fields required')
    plan = np.asarray(rows['plan']).reshape(-1)
    valid = np.asarray(rows['candidatevalid']).reshape(len(plan), -1)
    packed = np.asarray(rows['candidates'], np.float32).reshape(len(plan), -1)
    denominator = valid.shape[1] * 3
    if packed.shape[1] % denominator:
        raise ValueError('candidate tensor cannot be split into plans and robots')
    width = packed.shape[1] // denominator
    if width < 12:
        raise ValueError('candidate skill tensor is narrower than the action ABI')
    candidates = packed.reshape(len(plan), valid.shape[1], 3, width)
    counts = Counter({name: 0 for name in TEACHER_SKILLS})
    graphnodes = rows.get('graphnodes')
    for index, slot in enumerate(plan[:-1]):
        slot = int(slot)
        if slot < 0 or slot >= valid.shape[1] or valid[index, slot] <= .5:
            raise ValueError('teacher plan selects a padded candidate')
        controls = candidates[index, slot]
        present = set()
        for name, column in (('HOLD', 4), ('GOTO', 5), ('OPEN', 6),
                             ('CLOSE', 7), ('PRESS_BUTTON', 8), ('PICK', 9),
                             ('PLACE', 10), ('CLIMB_STAIRS', 11)):
            if np.any(controls[:, column] > .5):
                present.add(name)
        press = (controls[:, 8] > .5) & (controls[:, 1] > .5)
        if press.any() and graphnodes is not None:
            nodes = np.asarray(graphnodes[index], np.float32).reshape(-1)
            if nodes.size % 70 == 0:
                nodes = nodes.reshape(-1, 70)
                targets = controls[press, 0].astype(np.int64)
                targets = targets[(targets >= 0) & (targets < len(nodes))]
                if len(targets) and np.any(nodes[targets, 58] > .5):
                    present.add('SELECT')
        counts.update(present)
    return dict(counts)


def _parse_skill_minimums(values):
    result = {}
    for value in values:
        try:
            raw_name, raw_count = value.split('=', 1)
            name, count = raw_name.strip().upper(), int(raw_count)
        except (AttributeError, ValueError) as error:
            raise ValueError(
                f'invalid required teacher skill {value!r}; use SKILL=COUNT') from error
        if name not in TEACHER_SKILLS or count < 1 or name in result:
            raise ValueError(f'invalid or duplicate teacher skill minimum: {value!r}')
        result[name] = count
    return result


def _validate_bc_source_provenance(source):
    """Require the unmodified base Replay when teacher row identity is absent."""
    path = Path(source) / 'fork_origin.json'
    if not path.exists():
        return
    origin = json.loads(path.read_text())
    if int(origin.get('added_rows', 0)) > 0:
        raise ValueError(
            'teacher BC source is already a mixed Replay fork; rebuild from '
            'the original base run because old mixed rows have no provenance')


def _fork_config(source_config, output, teacher_bc_scale, config_type):
    """Keep legacy config identity unless this fork explicitly enables BC."""
    nested = dict(source_config)
    nested['agent'] = dict(source_config.agent)
    nested['agent']['teacher_bc_scale'] = teacher_bc_scale
    return config_type(nested).update(logdir=str(output))


def _chunk_length(path):
    try:
        return int(path.stem.rsplit('-', 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f'invalid Replay chunk filename: {path.name}') from error


def _load_chunk(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def _validate_chunk(path, arrays, expected_fields=None):
    """Validate a serialized Replay chunk without importing Dreamer internals."""
    length = _chunk_length(path)
    if not arrays or 'stepid' not in arrays:
        raise ValueError(f'Replay chunk has no stepid: {path}')
    if expected_fields is not None and set(arrays) != set(expected_fields):
        raise ValueError(
            f'Replay chunk fields differ in {path.name}: '
            f'{set(arrays) ^ set(expected_fields)}')
    for key, value in arrays.items():
        if value.shape[:1] != (length,):
            raise ValueError(
                f'Replay chunk row count differs for {key} in {path.name}: '
                f'{value.shape[:1]} != {(length,)}')
    stepids = arrays['stepid']
    if stepids.shape != (length, 20) or stepids.dtype != np.uint8:
        raise ValueError(f'invalid Replay stepid shape or dtype: {path.name}')
    # elements.UUID uses a compact base62 filename, while serialized stepids
    # store its 16 raw bytes plus a 4-byte big-endian row offset. Validate the
    # raw identity and offsets without reimplementing the upstream codec.
    if (not np.all(stepids[:, :16] == stepids[0, :16])
            or any(int.from_bytes(row[-4:].tobytes(), 'big') != index
                   for index,row in enumerate(stepids))):
        raise ValueError(f'Replay stepids are inconsistent in {path.name}')
    return length


def _migrate_source_replay(source, output):
    """Copy source chunks into an isolated, teacher-mask-aware Replay directory."""
    chunks = sorted(source.glob('*.npz'))
    if not chunks:
        raise ValueError('source Replay is missing')
    output.mkdir(parents=True)
    expected_fields = None
    expected_schema = None
    rows = actionable = terminal = 0
    for path in chunks:
        arrays = _load_chunk(path)
        if TEACHER_MASK in arrays and np.asarray(arrays[TEACHER_MASK]).any():
            raise ValueError(
                'source Replay already contains teacher rows; use the original '
                'unmixed Replay so provenance is not erased')
        arrays.pop(TEACHER_MASK, None)
        fields = set(arrays)
        if expected_fields is None:
            expected_fields = fields
            expected_schema = {
                key:(value.dtype, value.shape[1:]) for key,value in arrays.items()
                if key != 'stepid'}
        _validate_chunk(path, arrays, expected_fields)
        for key, value in arrays.items():
            if key != 'stepid' and (
                    value.dtype != expected_schema[key][0]
                    or value.shape[1:] != expected_schema[key][1]):
                raise ValueError(
                    f'Replay dtype/shape differs for {key} in {path.name}')
        length = len(arrays['stepid'])
        arrays[TEACHER_MASK] = np.zeros(length, bool)
        np.savez_compressed(output / path.name, **arrays)
        rows += length
        if 'is_last' in arrays:
            is_last = np.asarray(arrays['is_last'], bool).reshape(length, -1)
            if is_last.shape[1] != 1:
                raise ValueError(f'is_last must be scalar per Replay row: {path.name}')
            terminal += int(is_last[:, 0].sum())
            actionable += int((~is_last[:, 0]).sum())
    return dict(chunks=len(chunks), rows=rows, actionable_rows=actionable,
                terminal_or_padding_rows=terminal,
                original_fields=sorted(expected_fields), schema=expected_schema)


def _source_schema(source):
    chunks = sorted(source.glob('*.npz'))
    if not chunks:
        raise ValueError('source Replay is missing')
    arrays = _load_chunk(chunks[0])
    _validate_chunk(chunks[0], arrays)
    arrays.pop(TEACHER_MASK, None)
    return {key:(value.dtype, value.shape[1:]) for key,value in arrays.items()
            if key != 'stepid'}


def _validate_teacher_rows(rows, expected_schema, episode):
    expected_keys = set(expected_schema)
    if set(rows) != expected_keys:
        raise ValueError(f'Replay fields differ: {set(rows) ^ expected_keys}')
    length = len(rows['plan'])
    if (length != episode['observations']
            or episode['transitions'] != length - 1):
        raise ValueError('episode observation/transition counts are inconsistent')
    for key, value in rows.items():
        dtype, shape = expected_schema[key]
        if value.shape != (length, *shape) or value.dtype != dtype:
            raise ValueError(f'Replay dtype/shape differs for {key}')
    is_first = np.asarray(rows['is_first'], bool).reshape(length, -1)
    is_last = np.asarray(rows['is_last'], bool).reshape(length, -1)
    is_terminal = np.asarray(rows['is_terminal'], bool).reshape(length, -1)
    if any(value.shape[1] != 1 for value in (is_first,is_last,is_terminal)):
        raise ValueError('episode boundary flags must be scalar per Replay row')
    is_first, is_last, is_terminal = (
        value[:, 0] for value in (is_first,is_last,is_terminal))
    plan = np.asarray(rows['plan']).reshape(length, -1)
    if plan.shape[1] != 1:
        raise ValueError('plan must be scalar per Replay row')
    plan = plan[:, 0]
    if (length < 2 or not is_first[0] or not is_last[-1]
            or is_first[1:].any() or is_last[:-1].any()
            or is_terminal[:-1].any() or plan[-1] != 0):
        raise ValueError('episode action/reward boundary alignment is invalid')
    mask_key='candidate_valid' if 'candidate_valid' in rows else 'candidatevalid'
    if mask_key not in rows:
        raise ValueError('teacher candidate validity required')
    valid = np.asarray(rows[mask_key]).reshape(length, -1)
    plans = plan[:-1]
    if (not np.isfinite(rows['reward']).all()
            or (plans < 0).any() or (plans >= valid.shape[1]).any()
            or (valid[np.arange(length - 1), plans] <= .5).any()):
        raise ValueError('episode includes a padded plan or invalid reward')
    return dict(rows=length, actionable_rows=length - 1,
                terminal_or_padding_rows=1)


def _audit_replay_masks(directory, source_filenames):
    audit = dict(chunks=0, rows=0, source_rows=0, teacher_rows=0,
                 source_mask_true=0, teacher_mask_false=0,
                 teacher_actionable_rows=0,
                 teacher_terminal_or_padding_rows=0)
    fields = None
    for path in sorted(directory.glob('*.npz')):
        arrays = _load_chunk(path)
        fields = set(arrays) if fields is None else fields
        _validate_chunk(path, arrays, fields)
        if TEACHER_MASK not in arrays:
            raise ValueError(f'Replay chunk is missing {TEACHER_MASK}: {path.name}')
        mask = np.asarray(arrays[TEACHER_MASK])
        if mask.dtype != np.bool_ or mask.shape != (len(arrays['stepid']),):
            raise ValueError(f'invalid {TEACHER_MASK} in {path.name}')
        is_source = path.name in source_filenames
        if is_source:
            audit['source_rows'] += len(mask)
            audit['source_mask_true'] += int(mask.sum())
        else:
            audit['teacher_rows'] += len(mask)
            audit['teacher_mask_false'] += int((~mask).sum())
            is_last = np.asarray(arrays['is_last'], bool).reshape(len(mask), -1)
            if is_last.shape[1] != 1:
                raise ValueError(f'is_last must be scalar per Replay row: {path.name}')
            audit['teacher_actionable_rows'] += int((mask & ~is_last[:, 0]).sum())
            audit['teacher_terminal_or_padding_rows'] += int(
                (mask & is_last[:, 0]).sum())
        audit['chunks'] += 1
        audit['rows'] += len(mask)
    if audit['source_mask_true'] or audit['teacher_mask_false']:
        raise RuntimeError(f'teacher provenance audit failed: {audit}')
    return audit


def _tree_sha256(directory):
    digest = hashlib.sha256()
    paths = sorted(path for path in directory.rglob('*') if path.is_file())
    total = 0
    for path in paths:
        digest.update(str(path.relative_to(directory)).encode() + b'\0')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
                total += len(block)
    return dict(files=len(paths), bytes=total, sha256=digest.hexdigest())


def prepare(args):
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'fork output must be new and empty: {output}')
    formal_spec = json.loads(args.worker_spec.read_text())
    train_scenes = {row['scene_id']:row for row in _scene_pool(formal_spec)}
    spec_sha = file_sha256(args.worker_spec)
    source = args.source_run.resolve()
    from train_c3_dreamerv3_official import ensure_menu_contract
    ensure_menu_contract(source, require_existing=True)
    bc_enabled = args.teacher_bc_scale > 0
    if bc_enabled:
        _validate_bc_source_provenance(source)
    checkpoint_id = (source / 'ckpt/latest').read_text().strip()
    agent_sha = file_sha256(source / 'ckpt' / checkpoint_id / 'agent.pkl')
    config_sha = file_sha256(source / 'config.yaml')
    datasets, episode_rows, seen = [], [], set()
    successful_crossings = successful_up_crossings = successful_down_crossings = 0
    for raw_dataset in args.dataset:
        dataset = raw_dataset.resolve()
        manifest_path = dataset / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get('schema') not in {
                'c3_training_crossfloor_replay_v1',
                'c3_training_crossfloor_replay_v2',
                'c3_training_teacher_replay_v1'}
                or manifest.get('source') != 'training_scene_only'):
            raise ValueError('dataset is not a training-scene collection')
        if manifest.get('generator', {}).get('kind') == 'model_free':
            raise ValueError('model-free teacher data must use scratch training --teacher-dataset')
        scene = train_scenes.get(manifest['scene_id'])
        allowed_variants = {row['variant_id'] for row in
                            scene.get('task_variants', ())} if scene else set()
        if not allowed_variants:
            allowed_variants = {None, ''}
        original_spec_sha = manifest['worker_spec_sha256']
        if manifest.get('worker_spec_inputs_path'):
            inputs = json.loads(Path(manifest['worker_spec_inputs_path']).read_text())
            original_spec_sha = inputs['inputs'].get(str(args.worker_spec.resolve()))
            if file_sha256(manifest['worker_spec_path']) != manifest['worker_spec_sha256']:
                raise ValueError('frozen teacher worker spec hash changed')
        if (original_spec_sha != spec_sha or scene is None
                or manifest['scene_id'] in formal_spec.get('exclude_scene_ids', ())
                or manifest['source_checkpoint_agent_sha256'] != agent_sha
                or manifest['source_checkpoint_config_sha256'] != config_sha):
            raise ValueError('dataset scene or source checkpoint is invalid')
        kept = 0
        for episode in manifest['episodes']:
            if episode['variant_id'] not in allowed_variants:
                raise ValueError('dataset task variant is outside the training pool')
            key = (episode['scene_id'],episode['variant_id'],episode['episode_seed'])
            if key in seen:
                raise ValueError(f'duplicate train episode: {key}')
            seen.add(key)
            is_crossfloor = (
                manifest.get('scene_category') == 'elevator_multifloor'
                or manifest.get('schema') in {
                    'c3_training_crossfloor_replay_v1',
                    'c3_training_crossfloor_replay_v2'})
            if episode['task_complete'] and (episode['crossings'] > 0 or not is_crossfloor):
                if manifest['schema'] == 'c3_training_crossfloor_replay_v2':
                    transitions = episode.get('floor_transitions', ())
                    if (episode.get('up_crossings') != sum(
                            row.get('direction') == 'up' for row in transitions)
                            or episode.get('down_crossings') != sum(
                                row.get('direction') == 'down' for row in transitions)
                            or episode['crossings'] != len(transitions)):
                        raise ValueError('directional crossing evidence is inconsistent')
                episode_rows.append((dataset, manifest, episode))
                successful_crossings += episode['crossings']
                successful_up_crossings += episode.get('up_crossings', 0)
                successful_down_crossings += episode.get('down_crossings', 0)
                kept += 1
        datasets.append(dict(path=str(dataset),
            manifest_sha256=file_sha256(manifest_path),
            collected_episodes=len(manifest['episodes']),
            imported_episodes=kept))
    if (successful_crossings < args.min_crossings
            or successful_up_crossings < args.min_up_crossings
            or successful_down_crossings < args.min_down_crossings):
        raise ValueError('datasets have too few successful real crossings')
    teacher_skill_rows = Counter({name: 0 for name in TEACHER_SKILLS})
    for dataset, manifest, episode in episode_rows:
        path = dataset / episode['file']
        if (episode['scene_id'] != manifest['scene_id']
                or file_sha256(path) != episode['sha256']):
            raise ValueError(f'collection file is wrong: {path}')
        with np.load(path, allow_pickle=False) as archive:
            observed = {key[5:]: archive[key] for key in archive.files
                        if key.startswith('obs__')}
            observed['plan'] = archive['plan']
            teacher_skill_rows.update(_teacher_skill_rows(observed))
    skill_minimums = dict(args.required_teacher_skills)
    missing = {name: dict(required=minimum,
                          observed=int(teacher_skill_rows[name]))
               for name, minimum in skill_minimums.items()
               if teacher_skill_rows[name] < minimum}
    if missing:
        raise ValueError(f'teacher skill coverage is insufficient: {missing}')
    sys.path.insert(0, str(args.upstream.resolve()))
    import elements
    from dreamerv3.main import make_replay

    output.mkdir(parents=True)
    shutil.copy2(source / 'menu_contract.json', output / 'menu_contract.json')
    shutil.copytree(source / 'ckpt', output / 'ckpt')
    if args.mode == 'mixed' and (source / 'reset_history.jsonl').exists():
        shutil.copy2(source / 'reset_history.jsonl', output / 'reset_history.jsonl')
    source_replay = source / 'replay'
    source_filenames = {path.name for path in source_replay.glob('*.npz')}
    if args.mode == 'mixed':
        migration = _migrate_source_replay(source_replay, output / 'replay')
    else:
        (output / 'replay').mkdir()
        schema = _source_schema(source_replay)
        migration = dict(chunks=0, rows=0, actionable_rows=0,
                         terminal_or_padding_rows=0,
                         original_fields=sorted(schema), schema=schema)
        source_filenames = set()
    if args.mode == 'mixed' and (source / 'replay_inventory.json').exists():
        verify_replay_inventory(source)
        inventory = json.loads((source / 'replay_inventory.json').read_text())
        # Migration only adds false teacher masks to the copied source chunks;
        # retain their proven empty-tail identities across the new stream.
        for row in inventory['chunks']:
            path = output / 'replay' / row['file']
            row.update(sha256=file_sha256(path), bytes=path.stat().st_size)
        write_json(output / 'replay_inventory.json', inventory)
    source_config = elements.Config.load(str(source / 'config.yaml'))
    config = _fork_config(
        source_config, output, args.teacher_bc_scale, elements.Config)
    config.save(str(output / 'config.yaml'))
    replay = make_replay(config, 'replay')
    replay.save_wait = True
    replay.load()
    before = len(replay)
    expected_schema = migration['schema']
    unique_rows = 0
    unique_actionable_rows = 0
    unique_terminal_or_padding_rows = 0
    added = 0
    for dataset, manifest, episode in episode_rows:
        path = dataset / episode['file']
        if (episode['scene_id'] != manifest['scene_id']
                or file_sha256(path) != episode['sha256']):
            raise ValueError(f'collection file is wrong: {path}')
        with np.load(path, allow_pickle=False) as archive:
            rows = {key[5:]:archive[key] for key in archive.files
                    if key.startswith('obs__')}
            rows.update({key[7:]:archive[key] for key in archive.files
                         if key.startswith('extra__')})
            rows['plan'] = archive['plan']
            episode_audit = _validate_teacher_rows(rows, expected_schema, episode)
            length = episode_audit['rows']
            rows[TEACHER_MASK] = np.ones(length, bool)
            reset = actual_reset(episode)
            for _ in range(args.repeat):
                for index in range(length):
                    add_replay_row(replay, {key:value[index] for key,value in rows.items()},
                                   1000000, run=output, reset=reset)
                added += length
            unique_rows += length
            unique_actionable_rows += episode_audit['actionable_rows']
            unique_terminal_or_padding_rows += episode_audit[
                'terminal_or_padding_rows']
    replay.save()
    replay.workers.shutdown(wait=True)
    after = len(replay)
    if after <= before or after - before < added - replay.length:
        raise RuntimeError('new crossfloor rows did not enter Replay')
    reloaded = make_replay(config, 'replay')
    reloaded.load()
    reloaded_items = len(reloaded)
    reloaded.workers.shutdown(wait=True)
    if reloaded_items != after:
        raise RuntimeError('saved Replay differs from in-memory Replay')
    mask_audit = _audit_replay_masks(output / 'replay', source_filenames)
    if (mask_audit['teacher_rows'] != added
            or mask_audit['teacher_actionable_rows'] !=
            unique_actionable_rows * args.repeat
            or mask_audit['teacher_terminal_or_padding_rows'] !=
            unique_terminal_or_padding_rows * args.repeat):
        raise RuntimeError(
            f'saved teacher provenance counts differ: {mask_audit}')
    report = dict(schema='c3_crossfloor_replay_fork_v2', mode=args.mode,
        source_run=str(source), source_checkpoint=checkpoint_id,
        source_datasets=datasets,
        collected_episodes=sum(row['collected_episodes'] for row in datasets),
        episodes=len(episode_rows),
        successful_crossings=successful_crossings,
        successful_up_crossings=successful_up_crossings,
        successful_down_crossings=successful_down_crossings,
        repeat=args.repeat, unique_rows=unique_rows,
        unique_actionable_rows=unique_actionable_rows,
        unique_terminal_or_padding_rows=unique_terminal_or_padding_rows,
        initial_replay_items=before, added_rows=added,
        final_replay_items=after, reloaded_replay_items=reloaded_items,
        teacher_bc_scale=args.teacher_bc_scale,
        teacher_skill_rows=dict(teacher_skill_rows),
        required_teacher_skill_rows=skill_minimums,
        teacher_mask=dict(enabled=True, dtype='bool',
            scope='replay_training_metadata',
            environment_observation=False, graph_node_width_unchanged=True,
            source_rows=migration['rows'],
            teacher_rows=added,
            teacher_actionable_rows=(unique_actionable_rows * args.repeat),
            teacher_terminal_or_padding_rows=(
                unique_terminal_or_padding_rows * args.repeat),
            audit=mask_audit),
        replay_tree=_tree_sha256(output / 'replay'),
        checkpoint_tree=_tree_sha256(output / 'ckpt'))
    if args.mode != 'mixed' or (source / 'reset_history.jsonl').exists():
        publish_reset_identities(output, replay)
    (output / 'fork_origin.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append', required=True,
                        help='repeat to combine independent training collections')
    parser.add_argument('--worker-spec', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('targeted', 'mixed'), default='targeted')
    parser.add_argument('--repeat', type=int, default=1,
                        help='repeat verified episodes to upweight them in a mixed fork')
    parser.add_argument('--teacher-bc-scale', type=float, default=0.0,
                        help='Actor teacher cross-entropy scale saved into the fork config')
    parser.add_argument('--min-crossings', type=int, default=0)
    parser.add_argument('--min-up-crossings', type=int, default=0)
    parser.add_argument('--min-down-crossings', type=int, default=0)
    parser.add_argument(
        '--required-teacher-skill', action='append', default=[],
        metavar='SKILL=COUNT',
        help='require at least COUNT successful demonstration rows for SKILL')
    args = parser.parse_args()
    try:
        args.required_teacher_skills = _parse_skill_minimums(
            args.required_teacher_skill)
    except ValueError as error:
        parser.error(str(error))
    if (args.min_crossings < 0 or args.repeat < 1
            or not np.isfinite(args.teacher_bc_scale)
            or args.teacher_bc_scale < 0
            or min(args.min_up_crossings, args.min_down_crossings) < 0):
        parser.error('counts and repeat must be positive; teacher BC scale must be finite and nonnegative')
    prepare(args)


if __name__ == '__main__':
    main()
