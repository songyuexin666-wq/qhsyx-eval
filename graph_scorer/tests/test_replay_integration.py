"""Exercise the pinned Dreamer runtime through its public factory and streams."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


def test_pinned_runtime_rejects_modified_source_and_lock(tmp_path, monkeypatch):
    import train_c3_dreamerv3_official as runner

    root = runner.verify_upstream(runner.DEFAULT_UPSTREAM)
    lock = json.loads(runner.UPSTREAM_LOCK.read_bytes())
    assert lock['commit'] == runner.UPSTREAM_COMMIT
    assert len(lock['files']) == 61
    assert set(lock['project_modifications']) == {
        'dreamerv3/configs.yaml', 'dreamerv3/main.py', 'embodied/core/chunk.py',
        'embodied/core/replay.py', 'embodied/core/streams.py'}
    for name, digest in lock['project_modifications'].items():
        assert digest != lock['files'][name]
        assert digest == runner.file_sha256(root / name)
    for name in lock['files']:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    for name in [*lock['project_modifications'], 'dreamerv3/agent.py']:
        (tmp_path / name).write_bytes(b'modified')
        with pytest.raises(ValueError, match=name):
            runner.verify_upstream(tmp_path)
        shutil.copyfile(root / name, tmp_path / name)
    lock['files'].clear()
    monkeypatch.setattr(runner, 'UPSTREAM_LOCK', tmp_path / 'lock.json')
    runner.UPSTREAM_LOCK.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match='manifest'):
        runner.verify_upstream(tmp_path)


def test_prefetch_failure_reaches_consumer_without_process_exit():
    # portal.Thread normally shuts the whole process down on an unhandled error.
    result = subprocess.run([sys.executable, '-c', '''
from embodied.core.streams import Prefetch, Stateless

def fail():
    raise ValueError('broken row')

stream = iter(Prefetch(Stateless(fail), amount=2))
for call in (lambda: next(stream), lambda: stream.load(None), lambda: next(stream)):
    try:
        call()
    except RuntimeError as exc:
        assert 'broken row' in str(exc)
    else:
        raise AssertionError('lost producer failure')
stream.close()
assert not stream.worker.running
class InvalidState(Stateless):
    def load(self, state):
        raise ValueError('invalid state')

stream = iter(Prefetch(InvalidState(lambda: 1)))
try:
    stream.load(None)
except ValueError as exc:
    assert 'invalid state' in str(exc)
else:
    raise AssertionError('lost restore failure')
assert not stream.worker.running
print('recovered')
'''], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0 and 'recovered' in result.stdout, result.stderr


def _config(directory, compression):
    import elements
    from ruamel.yaml import YAML
    from train_c3_dreamerv3_official import DEFAULT_UPSTREAM

    defaults = YAML(typ='safe').load((DEFAULT_UPSTREAM / 'dreamerv3/configs.yaml').read_text())['defaults']
    if compression is None:  # Old saved configs predate both switches.
        defaults['replay'].pop('compression')
        defaults['replay'].pop('migrate_legacy')
    else:
        defaults['replay'].update(compression=compression, migrate_legacy=True)
    defaults['replay'].update(size=100000, chunksize=3)
    defaults.update(logdir=str(directory), batch_size=2, batch_length=2,
                    replay_context=1, consec_train=2)
    return elements.Config(defaults)


@pytest.mark.parametrize('codec', [None, 'none', 'zlib1'])
def test_factory_roundtrips_saved_config_with_legacy_defaults(tmp_path, codec):
    import elements
    from dreamerv3.main import make_replay

    path = str(tmp_path / 'config.yaml')
    _config(tmp_path, codec).save(path)
    replay = make_replay(elements.Config.load(path), 'replay')
    try:
        assert replay.compression == (codec or 'none')
        assert replay.migrate_legacy is (codec is not None)
        assert (replay.capacity, replay.chunksize, replay.length) == (100000, 3, 5)
        replay.add(dict(is_first=np.bool_(True)))
        replay.save_wait = True
        state = replay.save()
        assert state['compression'] == (codec or 'none')
        assert json.loads((tmp_path / 'replay/replay_storage.json').read_text()) == state
    finally:
        replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('codec', ['none', 'zlib1'])
def test_prefetch_concurrent_updates_save_and_resume(tmp_path, codec):
    # A blocked call in any thread must fail the test, not hang pytest teardown.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path), codec],
                   check=True, timeout=30)


def _exercise_pipeline(directory, codec):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from dreamerv3.main import make_replay, make_stream
    from embodied.core.streams import Prefetch

    config = _config(directory, codec)
    replay = make_replay(config, 'replay')
    replay.save_wait = True
    barrier = threading.Barrier(3, timeout=10)

    def append(start, stop):
        for index in range(start, stop):
            for worker in range(2):
                replay.add(dict(worker=np.int32(worker), index=np.int32(index),
                                code=np.int32(worker * 1000 + index),
                                is_first=np.bool_(index % 4 == 0), is_last=np.bool_(False),
                                left=np.zeros(128, np.float32), right=np.zeros(128, np.float32)), worker)

    def write():
        for i in range(8):
            barrier.wait()
            append(9 + 4*i, 13 + 4*i)

    def save():
        for _ in range(8):
            barrier.wait()
            replay.save()

    def check(first, second):
        for offset, batch in enumerate((first, second)):
            assert batch['stepid'].shape == (2, 3, 20) and batch['stepid'].dtype == np.uint8
            assert all(v.flags.c_contiguous for v in batch.values())
            assert (batch['consec'] == offset).all()
            np.testing.assert_array_equal(batch['left'], batch['right'])
            np.testing.assert_array_equal(batch['code'], batch['worker'] * 1000 + batch['index'])
        np.testing.assert_array_equal(first['stepid'][:, -1], second['stepid'][:, 0])
        sequence = {k: np.concatenate((first[k], second[k][:, 1:]), axis=1) for k in first}
        assert (np.diff(sequence['index'], axis=1) == 1).all()
        assert (np.diff(sequence['worker'], axis=1) == 0).all()
        assert sequence['is_first'][:, 0].all()
        np.testing.assert_array_equal(sequence['is_first'][:, 1:], sequence['index'][:, 1:] % 4 == 0)
        np.testing.assert_array_equal(sequence['is_last'][:, :-1], sequence['is_first'][:, 1:])
        assert not sequence['is_last'][:, -1].any()

    append(0, 9)
    stream = Prefetch(make_stream(config, replay, 'train'), amount=2)
    initial = stream.save()
    iter(stream)
    try:
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(fn) for fn in (write, save)]
            for i in range(8):
                barrier.wait()
                first, second = next(stream), next(stream)
                check(first, second)
                before = first['left'].copy()
                value = np.full_like(before, i + 1)
                replay.update(dict(stepid=first['stepid'], left=value, right=value))
                np.testing.assert_array_equal(before, first['left'])
                assert stream.queue.qsize() <= 2
            for task in tasks:
                task.result(timeout=10)
        stream.load(initial)
        check(next(stream), next(stream))
        state = replay.save()
    finally:
        stream.close()
        replay.workers.shutdown(wait=True)
    assert not stream.worker.running
    with pytest.raises(RuntimeError, match='closed'):
        next(stream)
    restored = make_replay(config, 'replay')
    try:
        restored.load(state)
        assert len(restored) > 0
        resumed = iter(Prefetch(make_stream(config, restored, 'train')))
        try:
            check(next(resumed), next(resumed))
        finally:
            resumed.close()
        assert not resumed.worker.running
    finally:
        restored.workers.shutdown(wait=True)


def test_fair_cli_writes_matching_trainer_and_factory_configs(tmp_path, monkeypatch):
    import elements
    import portal
    import train_c3_dreamerv3_official as trainer
    from dreamerv3.main import make_replay
    from c3_nsr_experiments import fair_commands, verify_fair_runs
    from c3_nsr_replay import validate_target_replay
    from test_nsr_experiments import fair_config
    from test_nsr_learner import nsr_observations

    class ConfigSaved(Exception):
        pass

    def stop_before_devices():
        raise ConfigSaved

    monkeypatch.setattr(portal, 'setup', stop_before_devices)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    for key in ('JAX_PLATFORMS', 'XLA_PYTHON_CLIENT_PREALLOCATE'):
        monkeypatch.delenv(key, raising=False)
    config = fair_config(tmp_path)
    (tmp_path / 'worker.json').write_text(json.dumps(dict(qualification='contract_test_only', kwargs={})))
    args = config['common_args']
    args[args.index('--steps') + 1] = '512'
    args.extend(['--allow-contract-test', '--platform', 'cpu'])
    commands = fair_commands(config, tmp_path)['commands']
    observations, targets = nsr_observations()
    rows = dict(observations, **targets, plan=np.zeros((1, 3), np.int32))
    schemas = []
    runs = {}
    for mode, command in commands.items():
        parsed = trainer.argument_parser().parse_args(command[2:])
        with pytest.raises(ConfigSaved):
            trainer.train(parsed)
        run = runs[mode] = Path(parsed.logdir)
        saved = elements.Config.load(str(run / 'config.yaml'))
        manifest = json.loads((run / 'integration.json').read_text())
        assert manifest['runtime_lock_sha256'] == trainer.file_sha256(trainer.UPSTREAM_LOCK)
        assert manifest['nsr']['feasibility_mode'] == mode
        replay = make_replay(saved, 'replay')
        try:
            storage = manifest['replay_storage']
            assert storage['capacity'] == replay.capacity == 100000
            assert storage['compression'] == replay.compression == 'zlib1'
            assert storage['chunksize'] == replay.chunksize == 64
            assert storage['migrate_legacy'] is replay.migrate_legacy is False
            for i in range(replay.length):
                replay.add({name: value[0, i % 3] for name, value in rows.items()})
            validate_target_replay(replay)
            sample = replay.sample(1)
            assert set(sample) == set(rows) | {'stepid'}
            schemas.append({k: (v.dtype, v.shape) for k, v in sample.items()})
        finally:
            replay.workers.shutdown(wait=True)
        # Only the config comparison is under test. No optimizer was started.
        (run / 'nsr_parameter_counts.json').write_text('{"backbone": 1}')
    assert schemas[0] == schemas[1] == schemas[2]
    assert set(verify_fair_runs(runs)['sources']) == {'nsr', 'blackbox', 'no_feas'}
    path = str(runs['blackbox'] / 'config.yaml')
    elements.Config.load(path).update({'replay.compression': 'none'}).save(path)
    with pytest.raises(ValueError, match='configs differ'):
        verify_fair_runs(runs)


@pytest.mark.parametrize('codec', ['none', 'zlib1'])
def test_nsr_audit_respects_block_size_and_rejects_late_invalid_target(tmp_path, monkeypatch, codec):
    from embodied.core.chunk import Chunk
    from embodied.core.replay import Replay
    from c3_nsr_replay import validate_target_replay
    from test_nsr_target_schema import targets

    data = targets(tmp_path)
    replay = Replay(1, 64, chunksize=1024, compression=codec)
    for _ in range(33):
        replay.add(dict(image=np.zeros((64, 64), np.uint8), **{k: v[0] for k, v in data.items()}))
    chunk = next(iter(replay.chunks.values()))
    reads = []
    original = Chunk.slice

    def track(chunk, index, length, keys=None):
        assert length <= 16 and keys and set(keys) == set(data)
        reads.extend(range(index, index + length))
        return original(chunk, index, length, keys)

    monkeypatch.setattr(Chunk, 'slice', track)
    validate_target_replay(replay)
    assert reads == list(range(33))
    chunk.update(32, 1, dict(nsr_next_matched=np.zeros_like(data['nsr_next_matched'][:1]),
                             nsr_next_applicability_known=np.ones_like(data['nsr_next_applicability_known'][:1])))
    with pytest.raises(ValueError, match='unmatched'):
        validate_target_replay(replay)


def test_condition_candidate_mask_and_nsr_remain_exclusive():
    import elements
    from c3_dreamerv3_graph_agent import SemanticSetAgent
    from test_nsr_learner import config, nsr_observations
    from test_semantic_set_agent import spaces

    observations, _ = nsr_observations()
    cfg = elements.Config(dict(config(), condition_effect_probe=True,
                               condition_effect_scale=1., condition_candidate_mask=True))
    with pytest.raises(ValueError, match='mutually exclusive'):
        object.__new__(SemanticSetAgent).__init__(spaces(observations, 2),
            {'plan': elements.Space(np.int32, (), 0, 5)}, cfg)


def test_prefetch_close_during_startup_and_before_first_consume():
    import threading
    from embodied.core.streams import Prefetch, Stateless

    with pytest.raises(ValueError):
        Prefetch(Stateless(lambda: 1), amount=0)
    unused = Prefetch(Stateless(lambda: 1))
    unused.close()
    assert not unused.worker.running

    entered = threading.Event()
    release = threading.Event()

    def produce():
        entered.set()
        assert release.wait(timeout=3)
        return 1

    stream = iter(Prefetch(Stateless(produce)))
    assert entered.wait(timeout=3)
    assert stream.queue.empty()
    closer = threading.Thread(target=stream.close, daemon=True)
    closer.start()
    try:
        assert stream.closed.wait(timeout=3)
        with pytest.raises(RuntimeError, match='closed'):
            next(stream)
    finally:
        release.set()
        closer.join(timeout=3)
    assert not closer.is_alive() and not stream.worker.running
    stream.close()


if __name__ == '__main__':
    _exercise_pipeline(*sys.argv[1:])


@pytest.mark.parametrize('config,storage', [
    (dict(size=10000, compression='zlib1'), dict(capacity=10000, compression='zlib1')),
    (dict(size=100000, compression='none'), dict(capacity=100000, compression='none')),
    (dict(size=10000, compression='zlib1'), dict(capacity=100000, compression='zlib1')),
    (dict(size=100000, compression='none'), dict(capacity=100000, compression='zlib1')),
    (dict(size=100000, compression='zlib1'), dict(capacity=10000, compression='zlib1')),
    (dict(size=100000, compression='zlib1'), dict(capacity=100000, compression='none')),
    (dict(size=100000, compression='zlib1'), None),
    (dict(size=100000), dict(capacity=100000, compression='zlib1')),
])
def test_fair_audit_rejects_identical_replay_bypass(tmp_path, config, storage):
    import elements
    from c3_nsr_experiments import MODES, verify_fair_runs

    runs = {mode: tmp_path / mode for mode in MODES}
    for mode, run in runs.items():
        run.mkdir()
        elements.Config(agent=dict(feasibility_mode=mode), replay=config).save(str(run / 'config.yaml'))
        manifest = {} if storage is None else dict(replay_storage=storage)
        (run / 'integration.json').write_text(json.dumps(manifest))
        (run / 'nsr_parameter_counts.json').write_text('{"backbone": 1}')
    with pytest.raises(ValueError, match='replay'):
        verify_fair_runs(runs)
