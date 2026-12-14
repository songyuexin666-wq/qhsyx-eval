"""CPU-only repeated-real-row Replay engineering check; never a training run."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'third_party/dreamerv3'))
from embodied.core.replay import Replay


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def resources():
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return dict(rss_bytes=int(status['VmRSS'].split()[0]) * 1024,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                available_ram_bytes=int(memory['MemAvailable'].split()[0]) * 1024)


def fingerprint(row):
    digest = hashlib.sha256()
    for key in sorted(set(row) - {'stepid', 'is_first', 'is_last'}):
        value = np.asarray(row[key])
        digest.update(key.encode()); digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def run(args):
    args.output = args.output.resolve()
    args.rows = args.rows.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = dict(schema='c3_replay_engineering_state_v1', status='running', pid=os.getpid(), phase='source',
                 source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                 source_root=str(ROOT), items=args.items, capacity=100000, limits=dict(
                     max_rss_bytes=args.max_rss_gib * 2**30, min_available_ram_bytes=args.min_available_gib * 2**30,
                     min_disk_bytes=args.min_disk_gib * 2**30, max_seconds=args.max_seconds))
    state_path = args.output / 'state.json'
    atomic_json(state_path, state)
    stop = threading.Event()
    def monitor():
        while not stop.wait(.2):
            current = resources()
            free = os.statvfs(args.output).f_bavail * os.statvfs(args.output).f_frsize
            reason = ('rss_limit' if current['rss_bytes'] > args.max_rss_gib * 2**30 else
                      'available_ram_reserve' if current['available_ram_bytes'] < args.min_available_gib * 2**30 else
                      'disk_reserve' if free < args.min_disk_gib * 2**30 else
                      'timeout' if time.monotonic() - started > args.max_seconds else None)
            if reason:
                atomic_json(state_path, dict(state, status='aborted', reason=reason, resources=current, disk_free_bytes=free))
                os._exit(70)
    watcher = threading.Thread(target=monitor, daemon=True); watcher.start()
    def phase(name, **extra):
        state.update(phase=name, elapsed_seconds=time.monotonic()-started, resources=resources(), **extra)
        atomic_json(state_path, state)
    try:
        source_sha = hashlib.sha256(args.rows.read_bytes()).hexdigest()
        if source_sha != args.expected_sha256: raise ValueError('source row SHA mismatch')
        with np.load(args.rows, allow_pickle=False) as archive: arrays = {k: archive[k] for k in archive.files}
        count = len(next(iter(arrays.values())))
        if not count or any(len(v) != count for v in arrays.values()): raise ValueError('source row lengths differ')
        sources = [{k: value[i:i+1].reshape(value.shape[1:]) for k, value in arrays.items()} for i in range(count)]
        fingerprints = {fingerprint(row) for row in sources}
        row_bytes = sum(v.nbytes for v in sources[0].values())
        report = dict(schema='c3_replay_compression_profile_v1', scope='repeated_saved_dev_engineering_only',
                      source_rows=str(args.rows), source_sha256=source_sha, source_row_count=count,
                      source_unique_row_fingerprints=len(fingerprints), source_context_coverage='historical Dev; no native KB reset; not independent',
                      source_commit=state['source_commit'], source_root=str(ROOT), capacity=100000,
                      requested_items=args.items, sequence_length=32, workers=2, batch=8,
                      row_bytes=row_bytes, nominal_raw_100000_bytes=row_bytes*100000,
                      initial_resources=resources(), limits=state['limits'], timing_seconds={})
        replay = Replay(32, capacity=100000, chunksize=64, compression='zlib1',
                        directory=str(args.output/'replay'), save_wait=True, online=True)
        phase('add'); before = time.monotonic()
        # Two worker tails cost 2*(T-1) extra rows beyond the sequence-start count.
        total_rows = args.items + 2*31
        for i in range(total_rows):
            replay.add(sources[i % count], i % 2)
            if i % 2048 == 0: phase('add', added_rows=i+1)
        report['timing_seconds']['add'] = time.monotonic()-before
        assert len(replay) == args.items, (len(replay), args.items)
        report['items_occupancy'] = len(replay)
        report['retained_rows'] = sum(c.length for c in replay.chunks.values())
        report['storage'] = replay.storage_stats()
        report['after_add_resources'] = resources()
        phase('sample'); before = time.monotonic()
        samples = []
        for _ in range(args.samples):
            batch = replay.sample(8)
            for b in range(8):
                for t in range(32):
                    assert fingerprint({k: v[b, t:t+1].reshape(v.shape[2:]) for k, v in batch.items()}) in fingerprints
            samples.append(time.monotonic()-before)
            report['sample_array_bytes'] = sum(v.nbytes for v in batch.values())
            report['sample_resources'] = resources()
            del batch
            before = time.monotonic()
        report['timing_seconds']['sample_b8_t32_each'] = samples
        chunkid, index = next(iter(replay.items.values()))
        before = time.monotonic(); reference = replay._getseq(chunkid, index)
        report['timing_seconds']['decode_t32'] = time.monotonic()-before
        report['reference_array_bytes'] = sum(v.nbytes for v in reference.values())
        phase('save'); before = time.monotonic(); checkpoint = replay.save()
        report['timing_seconds']['save'] = time.monotonic()-before
        report['disk_npz_bytes'] = sum(p.stat().st_size for p in (args.output/'replay').glob('*.npz'))
        report['npz_chunks'] = len(list((args.output/'replay').glob('*.npz')))
        assert report['disk_npz_bytes'] > 0 and report['npz_chunks'] > 0
        report['after_save_resources'] = resources()
        replay.workers.shutdown(wait=True); del replay; gc.collect()
        phase('load'); before = time.monotonic()
        replay = Replay(32, capacity=100000, chunksize=64, compression='zlib1', directory=str(args.output/'replay'))
        replay.load(checkpoint)
        report['timing_seconds']['load'] = time.monotonic()-before
        assert len(replay) == args.items, (len(replay), args.items)
        restored = replay._getseq(chunkid, index)
        for key in reference:
            assert (reference[key].shape, reference[key].dtype, reference[key].tobytes()) == (restored[key].shape, restored[key].dtype, restored[key].tobytes()), key
        report['reloaded_items'] = len(replay)
        report['reloaded_storage'] = replay.storage_stats()
        report['final_resources'] = resources()
        report['storage_config'] = checkpoint
        report['elapsed_seconds'] = time.monotonic()-started
        report['status'] = 'passed' if args.items==100000 else 'prefix_passed_capacity_pending'
        report['limitations'] = ['Repeated 9 historical rows are not 100000 unique interactions or a universal high-entropy fit guarantee.',
                                'No GPU/model/learner training fit measured; decode adds CPU overhead.',
                                'Storage accounting is shallow container/object accounting; RSS includes interpreter/allocator/temp buffers.']
        atomic_json(args.output/'report.json', report)
        phase('complete'); state['status'] = report['status']; atomic_json(state_path, state)
        print(json.dumps(report, sort_keys=True), flush=True)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), elapsed_seconds=time.monotonic()-started, resources=resources())
        atomic_json(state_path, state); raise
    finally:
        stop.set(); watcher.join(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--items', type=int, default=100000)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--max-rss-gib', type=float, default=8)
    parser.add_argument('--min-available-gib', type=float, default=16)
    parser.add_argument('--min-disk-gib', type=float, default=50)
    parser.add_argument('--max-seconds', type=int, default=7200)
    args = parser.parse_args()
    if not 1 <= args.items <= 100000 or args.samples < 1: parser.error('items 1..100000 and positive samples required')
    run(args)


if __name__ == '__main__': main()
