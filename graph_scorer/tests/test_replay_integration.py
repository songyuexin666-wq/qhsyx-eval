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
for call in (lambda: next(stream), lambda: stream.load(None)):
    try:
        call()
    except RuntimeError as exc:
        assert 'broken row' in str(exc)
    else:
        raise AssertionError('lost producer failure')
stream.close()
assert not stream.worker.running
print('recovered')
'''], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0 and 'recovered' in result.stdout, result.stderr
