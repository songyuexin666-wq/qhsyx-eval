"""Real Replay integration contracts for opt-in lossless resident storage."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import threading

import elements
import numpy as np
import pytest
from embodied.core.chunk import Chunk
from embodied.core.replay import Replay
from embodied.core import selectors


def row(i=0, worker=0):
    return dict(value=np.full((32, 16), i, np.float32), scalar=np.asarray(i, '>i4'),
                mask=np.asarray([False, True]), reward=np.asarray(i, np.float32),
                is_first=np.asarray(i % 9 == 0), is_last=np.asarray(i % 9 == 8),
                is_terminal=np.asarray(i % 9 == 8), worker=np.asarray(worker),
                plan=np.asarray(0, np.int32), teacher_mask=np.asarray(True),
                candidate_valid=np.asarray([True, False]),
                candidate_semantics=np.zeros((2, 3, 10), np.float32))


def exact(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert (a[key].dtype, a[key].shape, a[key].tobytes()) == (b[key].dtype, b[key].shape, b[key].tobytes()), key
        assert b[key].flags.c_contiguous


def test_chunk_bits_key_pushdown_updates_and_no_mutable_views(monkeypatch):
    import zlib
    chunk = Chunk(4, compression='zlib1')
    source = row(); source['stepid'] = np.arange(20, dtype=np.uint8)
    source['bits'] = np.asarray([0x7fc00001, 0x80000000], np.uint32).view(np.float32)
    chunk.append(source)
    source['value'][:] = 999
    expected = row(); expected['stepid'] = np.arange(20, dtype=np.uint8); expected['bits'] = source['bits']
    exact({k: v[None] for k, v in expected.items()}, chunk.slice(0, 1))
    calls = []; original = zlib.decompress
    monkeypatch.setattr(zlib, 'decompress', lambda x: (calls.append(len(x)), original(x))[1])
    chunk.slice(0, 1, ['stepid']); assert calls == []
    chunk.slice(0, 1, ['value']); assert len(calls) == 1
    old = chunk.slice(0, 1, ['value'])
    chunk.update(0, 1, {'value': np.full((1, 32, 16), 7, np.float32)})
    assert (old['value'] == 0).all()
    assert (chunk.slice(0, 1, ['value'])['value'] == 7).all()
    assert chunk.storage_stats()['decoded_cache_bytes'] == 0
    assert chunk.storage_stats()['payload_bytes'] < chunk.storage_stats()['logical_bytes']


def test_entropy_expansion_scalar_empty_and_rejection():
    rng = np.random.default_rng(1)
    values = dict(random=rng.integers(0, 256, (6000,), dtype=np.uint8),
                  scalar=np.asarray(-0., '>f8'), empty=np.empty((0, 3), np.int16),
                  flag=np.asarray(False))
    chunk = Chunk(1, compression='zlib1'); chunk.append(values)
    exact({k: v[None] for k, v in values.items()}, chunk.slice(0, 1))
    assert chunk.storage_stats()['raw_fallback_bytes'] >= values['random'].nbytes
    with pytest.raises((TypeError, ValueError)): Chunk(1, compression='zlib1').append({'bad': np.asarray(object())})


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_real_replay_multichunk_priority_update_eviction_and_teacher(compression):
    replay = Replay(5, 17, chunksize=3, compression=compression, selector=selectors.Prioritized())
    for i in range(24):
        for worker in range(2): replay.add(row(i, worker), worker)
    assert len(replay) == 17
    for chunkid, index in list(replay.items.values()):
        seq = replay._getseq(chunkid, index)
        assert np.array_equal(seq['reward'], np.arange(seq['reward'][0], seq['reward'][0] + 5))
        assert (seq['worker'] == seq['worker'][0]).all()
        assert replay._getseq(chunkid, index, ['stepid']).keys() == {'stepid'}
    sample = replay.sample(2)
    saved = sample['value'].copy()
    replay.update(dict(stepid=sample['stepid'].copy(), priority=np.full((2, 5), 9.),
                       value=np.full_like(sample['value'], 88)))
    assert np.array_equal(saved, sample['value'])
    from train_c3_dreamerv3_official import configure_teacher_replay
    audit, mask, sampler = configure_teacher_replay(replay, dict(requires_teacher_schema=True, sampling_enabled=True), .5, 0, 1)
    assert audit['teacher_rows'] > 0 and mask and sampler['teacher_items'] == len(replay)
    sampled = replay.sample(1)
    assert sampled['is_first'][0, 0] and all(v.flags.c_contiguous for v in sampled.values())


def test_npz_checkpoint_legacy_migration_and_metadata_rejection(tmp_path):
    old = Replay(3, 12, directory=tmp_path/'old', chunksize=4, save_wait=True)
    for i in range(14): old.add(row(i))
    old.save()
    # The existing ordinary NPZ contract remains readable by C5 consumers.
    files = list((tmp_path/'old').glob('*.npz'))
    with np.load(files[0], allow_pickle=False) as archive: assert 'stepid' in archive and 'teacher_mask' in archive
    (tmp_path/'old'/'replay_storage.json').unlink()
    target = Replay(3, 12, directory=tmp_path/'new', chunksize=4, compression='zlib1', save_wait=True)
    with pytest.raises(ValueError, match='legacy'): target.load(directory=tmp_path/'old')
    target.load(directory=tmp_path/'old', migrate_legacy=True)
    state = target.save(); assert state['compression'] == 'zlib1'
    restored = Replay(3, 12, directory=tmp_path/'new', chunksize=4, compression='zlib1')
    restored.load(state); assert len(restored) == len(target)
    chunkid, index = next(iter(restored.items.values()))
    exact(target._getseq(chunkid, index), restored._getseq(chunkid, index))
    with pytest.raises(ValueError, match='storage'): restored.load(dict(state, version=999))
    meta = tmp_path/'new'/'replay_storage.json'; meta.write_text('{broken')
    with pytest.raises(ValueError, match='metadata'): restored.load()


def test_concurrent_sample_add_update_save_load_are_bounded(tmp_path):
    replay = Replay(4, 40, directory=tmp_path/'replay', chunksize=5, compression='zlib1', save_wait=True)
    for i in range(12): replay.add(row(i))
    def writer():
        for i in range(12, 70): replay.add(row(i), i % 2)
    def reader():
        for _ in range(12):
            sample = replay.sample(2)
            replay.update(dict(stepid=sample['stepid'], value=sample['value']))
    def saver():
        for _ in range(3): replay.save()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda f: f(), [writer, reader, saver]))
    state = replay.save()
    restored = Replay(4, 40, directory=tmp_path/'replay', chunksize=5, compression='zlib1')
    restored.load(state); assert len(restored) == 40
    assert all(v.flags.c_contiguous for v in restored.sample(2).values())


def test_full_real_nsr_row_roundtrip():
    asset = os.environ.get('C3_NSR_ROWS')
    if asset is None:
        pytest.skip('Set C3_NSR_ROWS to the Task 5 rows.npz integration fixture')
    path = Path(asset)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == '704c595f939f6ae59ce3515635f9a6d3a0423d6ed50c7aaa6c0694ed22e5961d', path
    with np.load(path, allow_pickle=False) as archive: source = {k: archive[k][0] for k in archive.files}
    chunk = Chunk(64, compression='zlib1'); chunk.append(source)
    exact({k: v[None] for k, v in source.items()}, chunk.slice(0, 1))
    from c3_nsr_replay import validate_target_replay
    class Buffer: chunks = {0: chunk}
    validate_target_replay(Buffer())


def test_fair_runs_reject_capacity_or_codec_bypass(tmp_path):
    from test_nsr_experiments import fair_config
    from c3_nsr_experiments import fair_commands
    config = fair_config(tmp_path)
    config['common_args'][config['common_args'].index('--replay-size') + 1] = '10000'
    with pytest.raises(ValueError, match='100000'): fair_commands(config, tmp_path/'run')
    config['common_args'][config['common_args'].index('--replay-size') + 1] = '100000'
    config['common_args'] += ['--replay-compression', 'none']
    with pytest.raises(ValueError, match='zlib1'): fair_commands(config, tmp_path/'run')


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_first_successful_save_freezes_disk_but_not_memory(tmp_path, compression):
    replay = Replay(1, 8, directory=tmp_path/'replay', chunksize=4,
                    compression=compression, save_wait=True)
    try:
        stepid = replay.add(row())
        def update(value):
            replay.update(dict(stepid=stepid[None, None],
                               value=np.full((1, 1, 32, 16), value, np.float32)))
        update(7)
        state = replay.save()
        path, = (tmp_path/'replay').glob('*.npz')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            assert (archive['value'] == 7).all()
        update(9)
        assert (replay.sample(1)['value'] == 9).all()
        replay.save()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        restored = Replay(1, 8, directory=tmp_path/'replay', compression=compression)
        try:
            restored.load(state)
            assert (restored.sample(1)['value'] == 7).all()
        finally:
            restored.workers.shutdown(wait=True)
    finally:
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
@pytest.mark.parametrize('save_wait', [False, True])
def test_failed_partial_save_is_visible_retryable_and_not_inventory(tmp_path, monkeypatch, compression, save_wait):
    from c3_training_provenance import publish_replay_inventory, verify_replay_inventory
    replay = Replay(1, 8, directory=tmp_path/'replay', chunksize=4,
                    compression=compression, save_wait=save_wait)
    stepid = replay.add(row())
    uuid = elements.UUID(stepid[:-4].tobytes())
    failed = threading.Event()
    def fail_write(stream, value, **kwargs):
        stream.write(b'partial npy')
        failed.set()
        raise OSError('injected disk failure')
    try:
        with monkeypatch.context() as patch:
            patch.setattr(np.lib.format, 'write_array', fail_write)
            if save_wait:
                with pytest.raises(OSError, match='injected disk failure'):
                    replay.save()
            else:
                replay.save()
                assert failed.wait(5)
                replay.workers.shutdown(wait=True)
                with pytest.raises(OSError, match='injected disk failure'):
                    replay.save()
                replay.workers = ThreadPoolExecutor(2)
            assert uuid not in replay.saved
            assert not replay.chunks[uuid].saved
            assert not list((tmp_path/'replay').glob('*.npz'))
            with pytest.raises(ValueError, match='completed synchronous save'):
                publish_replay_inventory(tmp_path, replay)
            assert not (tmp_path/'replay_inventory.json').exists()
        replay.save_wait = True
        state = replay.save()
        assert uuid in replay.saved and replay.chunks[uuid].saved
        inventory = publish_replay_inventory(tmp_path, replay)
        assert len(inventory['chunks']) == 1
        verify_replay_inventory(tmp_path)
        restored = Replay(1, 8, directory=tmp_path/'replay', compression=compression)
        try:
            restored.load(state)
            exact(replay.sample(1), restored.sample(1))
        finally:
            restored.workers.shutdown(wait=True)
    finally:
        replay.workers.shutdown(wait=True)


def test_inventory_rejects_pending_background_save(tmp_path, monkeypatch):
    from c3_training_provenance import publish_replay_inventory
    replay = Replay(1, 8, directory=tmp_path/'replay', compression='zlib1')
    replay.add(row())
    started, release = threading.Event(), threading.Event()
    original = Chunk.save
    def delayed(chunk, *args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(chunk, *args, **kwargs)
    try:
        monkeypatch.setattr(Chunk, 'save', delayed)
        replay.save()
        assert started.wait(5)
        with pytest.raises(ValueError, match='completed synchronous save'):
            publish_replay_inventory(tmp_path, replay)
        assert not (tmp_path/'replay_inventory.json').exists()
    finally:
        release.set()
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('in_place', [False, True], ids=['save', 'legacy-import'])
def test_failed_storage_metadata_write_is_retryable(tmp_path, monkeypatch, in_place):
    directory = tmp_path/'replay'
    metadata = directory/'replay_storage.json'
    if in_place:
        source = Replay(1, 8, directory=directory, save_wait=True)
        try:
            source.add(row())
            source.save()
        finally:
            source.workers.shutdown(wait=True)
        metadata.unlink()

    replay = Replay(1, 8, directory=directory, compression='zlib1', save_wait=True)
    if not in_place:
        replay.add(row())
    try:
        def fail_write(path, content):
            with path.open('w') as stream:
                stream.write(content[:4])
            raise OSError('injected metadata failure')

        with monkeypatch.context() as patch:
            patch.setattr(type(replay.directory), 'write', fail_write)
            with pytest.raises(OSError, match='injected metadata failure'):
                if in_place:
                    replay.load(migrate_legacy=True)
                else:
                    replay.save()
        assert not metadata.exists()
        if in_place:
            assert not replay.chunks and not replay.saved and len(replay) == 0
            replay.load(migrate_legacy=True)
        else:
            assert not replay.save_complete
        state = replay.save()
        replay.load(state)
        assert replay.save_complete and len(replay) == 1
    finally:
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('different_name', [False, True])
def test_external_import_rejects_uuid_already_on_disk(tmp_path, different_name):
    source, target = tmp_path/'source', tmp_path/'target'
    writer = Replay(1, 8, directory=source, save_wait=True)
    try:
        writer.add(row())
        writer.save()
    finally:
        writer.workers.shutdown(wait=True)
    source_file, = source.glob('*.npz')
    target.mkdir()
    original = target/source_file.name
    with np.load(source_file, allow_pickle=False) as archive:
        data = dict(archive)
    data['reward'][:] = 42
    if different_name:
        original = target/('20010101T000000F000000-' + source_file.name.split('-', 1)[1])
    np.savez_compressed(original, **data)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    replay = Replay(1, 8, directory=target, save_wait=True)
    try:
        with pytest.raises(ValueError, match='UUID'):
            replay.load(directory=source)
        assert not replay.chunks
        replay.save()
        assert list(target.glob('*.npz')) == [original]
        assert hashlib.sha256(original.read_bytes()).hexdigest() == digest
    finally:
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('in_place', [False, True])
def test_load_rejects_duplicate_source_uuid_before_migration(tmp_path, in_place):
    source = tmp_path/'source'
    writer = Replay(1, 8, directory=source, save_wait=True)
    try:
        writer.add(row())
        writer.save()
    finally:
        writer.workers.shutdown(wait=True)
    (source/'replay_storage.json').unlink()
    original, = source.glob('*.npz')
    duplicate = source/('20010101T000000F000000-' + original.name.split('-', 1)[1])
    duplicate.write_bytes(original.read_bytes())
    replay = Replay(1, 8, directory=source if in_place else tmp_path/'target',
                    compression='zlib1')
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    try:
        with pytest.raises(ValueError, match='UUID'):
            replay.load(directory=source, amount=1, migrate_legacy=True)
        assert not replay.chunks and not replay.refs and not replay.saved and not len(replay)
        assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == before
    finally:
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_cross_chunk_sequence_preserves_big_endian_bytes(compression):
    replay = Replay(3, 8, chunksize=2, compression=compression)
    for i in (1, 258, -3):
        replay.add(row(i))
    start, = replay.items.values()
    exact({'scalar': np.array([1, 258, -3], dtype='>i4')},
          replay._getseq(*start, keys=['scalar']))
