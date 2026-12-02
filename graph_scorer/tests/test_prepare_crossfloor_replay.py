from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_c3_crossfloor_replay import (
    TEACHER_MASK, _audit_replay_masks, _fork_config, _migrate_source_replay,
    _validate_bc_source_provenance, _validate_teacher_rows)


def _chunk_arrays(uuid, length=3):
    stepid = np.stack([
        np.frombuffer(bytes.fromhex(uuid) + index.to_bytes(4, 'big'), np.uint8)
        for index in range(length)])
    return {
        'stepid': stepid,
        'is_first': np.asarray([True, False, False]),
        'is_last': np.asarray([False, False, True]),
        'is_terminal': np.asarray([False, False, True]),
        'reward': np.asarray([0., 1., 2.], np.float32),
        'candidatevalid': np.asarray([
            [1., 1., 0., 0.], [0., 1., 1., 0.], [1., 0., 0., 0.]],
            np.float32),
        'plan': np.asarray([1, 2, 0], np.int32),
    }


def _write_chunk(directory, uuid, arrays):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        f'20260917T000000F000000-{uuid}-'
        f'00000000000000000000000000000000-{len(arrays["stepid"])}.npz')
    np.savez_compressed(path, **arrays)
    return path


class _FakeConfig(dict):
    def __getattr__(self, key):
        return self[key]

    def update(self, *args, **kwargs):
        updated = _FakeConfig(self)
        for mapping in args:
            dict.update(updated, dict(mapping))
        dict.update(updated, kwargs)
        return updated


def test_zero_bc_scale_preserves_legacy_agent_config():
    source = _FakeConfig(logdir='/source', agent=_FakeConfig(units=64))
    legacy = _fork_config(source, Path('/fork'), 0.0, _FakeConfig)
    assert legacy == {'logdir': '/fork', 'agent': {'units': 64}}
    assert 'teacher_bc_scale' not in legacy['agent']
    enabled = _fork_config(source, Path('/bc-fork'), 0.5, _FakeConfig)
    assert enabled['agent'] == {'units': 64, 'teacher_bc_scale': 0.5}
    assert source == {'logdir': '/source', 'agent': {'units': 64}}


def test_source_replay_migration_is_isolated_and_marks_only_teacher(tmp_path):
    source = tmp_path / 'source'
    target = tmp_path / 'target'
    source_uuid = '00000000000000000000000000000001'
    source_path = _write_chunk(source, source_uuid, _chunk_arrays(source_uuid))
    migration = _migrate_source_replay(source, target)

    with np.load(source_path, allow_pickle=False) as original:
        assert TEACHER_MASK not in original.files
    with np.load(target / source_path.name, allow_pickle=False) as migrated:
        assert migrated[TEACHER_MASK].dtype == np.bool_
        assert not migrated[TEACHER_MASK].any()
    assert migration['rows'] == 3

    teacher_uuid = '00000000000000000000000000000002'
    teacher = _chunk_arrays(teacher_uuid)
    teacher[TEACHER_MASK] = np.ones(3, bool)
    _write_chunk(target, teacher_uuid, teacher)
    audit = _audit_replay_masks(target, {source_path.name})
    assert audit == {
        'chunks': 2,
        'rows': 6,
        'source_rows': 3,
        'teacher_rows': 3,
        'source_mask_true': 0,
        'teacher_mask_false': 0,
        'teacher_actionable_rows': 2,
        'teacher_terminal_or_padding_rows': 1,
    }


def test_teacher_action_alignment_rejects_terminal_and_invalid_plans():
    uuid = '00000000000000000000000000000003'
    arrays = _chunk_arrays(uuid)
    rows = {key:value for key,value in arrays.items() if key != 'stepid'}
    schema = {key:(value.dtype, value.shape[1:]) for key,value in rows.items()}
    episode = {'observations': 3, 'transitions': 2}
    assert _validate_teacher_rows(rows, schema, episode) == {
        'rows': 3, 'actionable_rows': 2, 'terminal_or_padding_rows': 1}

    invalid = {key:value.copy() for key,value in rows.items()}
    invalid['candidatevalid'][1, 2] = 0.
    with pytest.raises(ValueError, match='padded plan'):
        _validate_teacher_rows(invalid, schema, episode)
    invalid = {key:value.copy() for key,value in rows.items()}
    invalid['is_last'][1] = True
    with pytest.raises(ValueError, match='boundary alignment'):
        _validate_teacher_rows(invalid, schema, episode)


def test_source_with_existing_teacher_rows_cannot_be_relabelled(tmp_path):
    source = tmp_path / 'source'
    uuid = '00000000000000000000000000000004'
    arrays = _chunk_arrays(uuid)
    arrays[TEACHER_MASK] = np.asarray([False, True, True])
    _write_chunk(source, uuid, arrays)
    with pytest.raises(ValueError, match='already contains teacher rows'):
        _migrate_source_replay(source, tmp_path / 'target')


def test_old_mixed_fork_cannot_be_used_as_bc_source(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    _validate_bc_source_provenance(base)

    mixed = tmp_path / 'mixed'
    mixed.mkdir()
    (mixed / 'fork_origin.json').write_text(
        '{"schema":"c3_crossfloor_replay_fork_v1","added_rows":1211}\n')
    with pytest.raises(ValueError, match='already a mixed Replay fork'):
        _validate_bc_source_provenance(mixed)
