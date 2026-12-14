"""CPU-only repeated-real-row Replay engineering check; never a training run."""
import argparse
import gc
import hashlib
import io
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
    temporary = path.with_suffix(f'.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def resources():
    if sys.platform == 'darwin':
        import psutil
        rss = psutil.Process().memory_info().rss
        # Darwin reports ru_maxrss in bytes, Linux in KiB.
        return dict(rss_bytes=rss, peak_rss_bytes=max(rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    available_ram_bytes=psutil.virtual_memory().available)
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return dict(rss_bytes=int(status['VmRSS'].split()[0]) * 1024,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                available_ram_bytes=int(memory['MemAvailable'].split()[0]) * 1024)


def fingerprint(row):
    digest = hashlib.sha256()
    for key in sorted(set(row) - {'stepid'}):
        value = np.asarray(row[key])
        digest.update(key.encode()); digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


CAPACITY = 100000
CHUNK_SIZE = 64


def check_block(data, indices, arrays, sampled=False):
    if data.keys() != arrays.keys():
        raise ValueError(f'field mismatch: {data.keys() ^ arrays.keys()}')
    for key, column in arrays.items():
        if key == 'stepid':  # Replay generates new IDs, checked against add() separately.
            continue
        expected = column[indices]
        if sampled:  # Replay annotates sampled sequences only.
            if key == 'is_first':
                expected[0] = True
            elif key == 'is_last':
                expected[:-1] |= arrays['is_first'][indices[1:]]
        value = data[key]
        if (value.dtype != expected.dtype or value.shape != expected.shape
                or value.tobytes() != expected.tobytes()):
            raise ValueError(f'{key} mismatch at source indices {indices}')


def check_retained(replay, positions, arrays):
    # Physical IDs bind each location to its add() ordinal, independent of load order.
    remaining = positions.copy()
    checked_bytes = 0
    for uuid, chunk in replay.chunks.items():
        if not chunk.length:
            continue
        data = chunk.slice(0, chunk.length)
        ids = data['stepid']
        if ids.dtype != np.uint8 or ids.shape != (chunk.length, 20):
            raise ValueError('stepid schema mismatch')
        indices = []
        for index, stepid in enumerate(ids):
            physical = bytes(uuid) + index.to_bytes(4, 'big')
            if stepid.tobytes() != physical or physical not in remaining:
                raise ValueError(f'stepid mismatch at {uuid}/{index}')
            indices.append(remaining.pop(physical) % len(arrays['stepid']))
        check_block(data, indices, arrays)
        checked_bytes += sum(v.nbytes for v in data.values())
    if remaining:
        raise ValueError(f'{len(remaining)} missing retained stepids')
    rows = len(positions)
    return dict(rows=rows, stepids=rows, is_first=rows, is_last=rows,
                field_values=rows * len(arrays), bytes=checked_bytes)


def check_update(replay, positions, arrays):
    uuid, index = next(iter(replay.items.values()))
    chunk = replay.chunks[uuid]
    key = 'dyn/deter' if 'dyn/deter' in arrays else 'reward'
    stepid = chunk.slice(index, 1, ['stepid'])['stepid']
    row = positions[stepid.tobytes()] % len(arrays[key])
    original = arrays[key][row:row + 1]
    other = next((i for i in range(len(arrays[key]))
                  if arrays[key][i:i + 1].tobytes() != original.tobytes()), None)
    if other is None:
        raise ValueError(f'need distinct source values to check {key} update')
    for expected in (arrays[key][other:other + 1], original):
        replay.update({'stepid': stepid[None], key: expected[None]})
        value = chunk.slice(index, 1, [key])[key]
        if (value.dtype != expected.dtype or value.shape != expected.shape
                or value.tobytes() != expected.tobytes()):
            raise ValueError(f'{key} update failed')
    return key


def run(args):
    args.output = args.output.resolve()
    args.rows = args.rows.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = dict(schema='c3_replay_engineering_state_v1', status='running', pid=os.getpid(), phase='source',
                 source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                 source_root=str(ROOT), items=args.items, capacity=CAPACITY, limits=dict(
                     max_rss_bytes=args.max_rss_gib * 2**30, min_available_ram_bytes=args.min_available_gib * 2**30,
                     min_disk_bytes=args.min_disk_gib * 2**30, max_seconds=args.max_seconds))
    state_path = args.output / 'state.json'
    atomic_json(state_path, state)
    stop = threading.Event()
    def monitor():
        while not stop.wait(.2):
            current = resources()
            free = os.statvfs(args.output).f_bavail * os.statvfs(args.output).f_frsize
            reason = ('rss_limit' if current['peak_rss_bytes'] > args.max_rss_gib * 2**30 else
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
        payload = args.rows.read_bytes()
        source_sha = hashlib.sha256(payload).hexdigest()
        if source_sha != args.expected_sha256: raise ValueError('source row SHA mismatch')
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        del payload
        count = len(next(iter(arrays.values())))
        if not count or any(len(v) != count for v in arrays.values()): raise ValueError('source row lengths differ')
        if (arrays['stepid'].shape != (count, 20) or arrays['stepid'].dtype != np.uint8
                or any(arrays[k].shape != (count,) or arrays[k].dtype != bool for k in ('is_first', 'is_last'))):
            raise ValueError('invalid source stepid or boundary flags')
        for value in arrays.values():
            value.flags.writeable = False
        sources = [{k: value[i:i+1].reshape(value.shape[1:]) for k, value in arrays.items()} for i in range(count)]
        fingerprints = {fingerprint(row) for row in sources}
        row_bytes = sum(v.nbytes for v in sources[0].values())
        report = dict(schema='c3_replay_compression_profile_v1', scope='repeated_saved_dev_engineering_only',
                      source_rows=str(args.rows), source_sha256=source_sha, source_row_count=count,
                      source_unique_row_fingerprints=len(fingerprints),
                      source_fields={k: dict(dtype=v.dtype.str, shape=list(v.shape[1:])) for k, v in arrays.items()},
                      source_context_coverage=('apt_5 Dev NSR+KB size1m B1/T4 smoke; repeated'
                          if source_sha == 'a2c8d7350bef2c3d26b11e98694ba55077f74c7b72c5ffaba3355b5d4472dffb'
                          else 'repeated saved rows; not independent'),
                      validated={}, stepid_origin='Replay.add return value and physical UUID/index',
                      source_commit=state['source_commit'], source_root=str(ROOT), capacity=CAPACITY,
                      requested_items=args.items, sequence_length=32, workers=2, batch=8,
                      row_bytes=row_bytes, nominal_raw_100000_bytes=row_bytes*100000,
                      initial_resources=resources(), limits=state['limits'], timing_seconds={})
        replay = Replay(32, capacity=CAPACITY, chunksize=CHUNK_SIZE, compression='zlib1',
                        directory=str(args.output/'replay'), save_wait=True, online=True)
        phase('add'); before = time.monotonic()
        # Two worker tails cost 2*(T-1) extra rows beyond the sequence-start count.
        # Overflow by one whole chunk per worker so no evicted partial chunks remain.
        evict = 2 * CHUNK_SIZE if args.items == CAPACITY else 0
        total_rows = args.items + 2*31 + evict
        positions = {}
        for i in range(total_rows):
            stepid = replay.add(sources[i % count], i % 2)
            if stepid.shape != (20,) or stepid.dtype != np.uint8 or stepid.tobytes() in positions:
                raise ValueError('invalid or duplicate stepid from Replay.add')
            positions[stepid.tobytes()] = i
            if i % 2048 == 0: phase('add', added_rows=i+1)
        report['timing_seconds']['add'] = time.monotonic()-before
        phase('storage', added_rows=total_rows)
        if len(replay) != args.items or replay.itemid != args.items + evict:
            raise ValueError('Replay occupancy or eviction mismatch')
        report['inserted_rows'] = total_rows
        report['evicted_starts'] = replay.itemid - len(replay)
        positions = {key: i for key, i in positions.items() if i >= evict}
        report['items_occupancy'] = len(replay)
        report['retained_rows'] = sum(c.length for c in replay.chunks.values())
        report['storage'] = replay.storage_stats()
        report['after_add_resources'] = resources()
        phase('before_save'); before = time.monotonic()
        report['validated']['before_save'] = check_retained(replay, positions, arrays)
        report['timing_seconds']['before_save'] = time.monotonic()-before
        phase('update'); before = time.monotonic()
        report['update_field'] = check_update(replay, positions, arrays)
        report['timing_seconds']['update_and_restore'] = time.monotonic()-before
        phase('sample')
        before = time.monotonic()
        samples = []
        for _ in range(args.samples):
            batch = replay.sample(8)
            for b in range(8):
                ids = batch['stepid'][b]
                ordinals = np.array([positions[v.tobytes()] for v in ids])
                if ids.dtype != np.uint8 or ids.shape != (32, 20) or not np.all(np.diff(ordinals) == 2):
                    raise ValueError('sample stepid schema or worker order mismatch')
                check_block({k: v[b] for k, v in batch.items()}, ordinals % count, arrays, sampled=True)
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
        if not replay.save_complete or not report['disk_npz_bytes'] or not report['npz_chunks']:
            raise ValueError('incomplete Replay save')
        report['after_save_resources'] = resources()
        replay.workers.shutdown(wait=True); del replay; gc.collect()
        phase('load'); before = time.monotonic()
        replay = Replay(32, capacity=CAPACITY, chunksize=CHUNK_SIZE, compression='zlib1', directory=str(args.output/'replay'))
        replay.load(checkpoint)
        report['timing_seconds']['load'] = time.monotonic()-before
        if len(replay) != args.items:
            raise ValueError('reloaded Replay occupancy mismatch')
        phase('after_load'); before = time.monotonic()
        report['validated']['after_load'] = check_retained(replay, positions, arrays)
        report['timing_seconds']['after_load'] = time.monotonic()-before
        restored = replay._getseq(chunkid, index)
        if reference.keys() != restored.keys():
            raise ValueError('restored reference fields differ')
        for key, value in reference.items():
            other = restored[key]
            if (value.shape != other.shape or value.dtype != other.dtype
                    or value.tobytes() != other.tobytes()):
                raise ValueError(f'restored reference mismatch: {key}')
        report['reloaded_items'] = len(replay)
        report['reloaded_storage'] = replay.storage_stats()
        report['final_resources'] = resources()
        report['storage_config'] = checkpoint
        report['elapsed_seconds'] = time.monotonic()-started
        if (report['final_resources']['peak_rss_bytes'] > state['limits']['max_rss_bytes']
                or report['elapsed_seconds'] > args.max_seconds or not watcher.is_alive()):
            raise RuntimeError('profile exceeded limits or resource monitor failed')
        report['status'] = 'passed' if args.items == CAPACITY else 'prefix_passed_capacity_pending'
        report['limitations'] = [f'Repeating {count} source rows cannot establish unique interactions or universal high-entropy fit.',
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
    if not 1 <= args.items <= CAPACITY or args.samples < 1: parser.error('items 1..100000 and positive samples required')
    run(args)


if __name__ == '__main__': main()
