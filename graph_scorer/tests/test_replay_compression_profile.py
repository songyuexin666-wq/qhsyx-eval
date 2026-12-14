"""The capacity check must reject corruption outside its reference sequence."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import profile_c3_replay_compression as profile


@pytest.fixture
def args(tmp_path):
    rows = tmp_path / 'rows.npz'
    np.savez(rows, stepid=np.zeros((3, 20), np.uint8),
             is_first=np.array([True, False, False]), is_last=np.array([False, False, True]),
             reward=np.arange(3, dtype=np.float32), scalar=np.arange(3, dtype='>i4'),
             bits=np.array([0x80000000, 0x7fc00001, 0x7fc00002], np.uint32).view(np.float32))
    return SimpleNamespace(rows=rows, expected_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),
                           output=tmp_path / 'profile', items=129, samples=1, max_rss_gib=8,
                           min_disk_gib=0, min_available_gib=0, max_seconds=30)


def test_profile_counts_both_workers_after_whole_chunk_eviction(args, monkeypatch):
    monkeypatch.setattr(profile, 'CAPACITY', 129, raising=False)
    profile.run(args)
    state = json.loads((args.output / 'state.json').read_text())
    assert state['added_rows'] == 319
    report = json.loads((args.output / 'report.json').read_text())
    assert report['inserted_rows'] == 319 and report['evicted_starts'] == 128
    assert report['items_occupancy'] == report['reloaded_items'] == 129
    assert report['retained_rows'] == 191
    assert report['source_fields']['scalar'] == {'dtype': '>i4', 'shape': []}
    assert report['update_field'] == 'reward'
    for phase in ('before_save', 'after_load'):
        checked = report['validated'][phase]
        assert checked['rows'] == checked['stepids'] == checked['is_first'] == checked['is_last'] == 191
        assert checked['field_values'] == 191 * 6
        assert checked['bytes'] == 191 * 34


@pytest.mark.parametrize('key', ['is_first', 'is_last', 'stepid', 'bits', 'scalar', 'reward'])
def test_profile_rejects_tail_corruption(args, monkeypatch, key):
    load = profile.Replay.load

    def corrupt(replay, checkpoint):
        load(replay, checkpoint)
        chunk = min(replay.chunks.values(), key=lambda c: c.length)
        index = chunk.length - 1
        value = chunk.slice(index, 1, [key])[key]
        if key == 'reward':  # Another valid row is still wrong here.
            value[:] = (value + 1) % 3
        else:
            value.view(np.uint8).flat[0] ^= 1
        chunk.update(index, 1, {key: value})

    monkeypatch.setattr(profile.Replay, 'load', corrupt)
    with pytest.raises(ValueError, match=key):
        profile.run(args)
    assert json.loads((args.output / 'state.json').read_text())['status'] == 'failed'
    assert not (args.output / 'report.json').exists()


@pytest.mark.parametrize('dtype, shape', [('<i4', ()), ('>i4', (1,))])
def test_profile_rejects_same_bytes_wrong_schema(args, monkeypatch, dtype, shape):
    load = profile.Replay.load

    def corrupt(replay, checkpoint):
        load(replay, checkpoint)
        chunk = min(replay.chunks.values(), key=lambda c: c.length)
        chunk._schema['scalar'] = (np.dtype(dtype), shape)

    monkeypatch.setattr(profile.Replay, 'load', corrupt)
    with pytest.raises(ValueError, match='scalar'):
        profile.run(args)
