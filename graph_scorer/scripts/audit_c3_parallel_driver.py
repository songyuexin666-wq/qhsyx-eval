#!/usr/bin/env python3
"""Audit batched upstream Driver transport with two spawned fake workers."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys


def _fake_server(conn, barrier, worker_id, last_at):
    import numpy as np

    count = 0
    try:
        while True:
            command, value = conn.recv()
            if command == 'close':
                break
            if command != 'step':
                raise ValueError(f'unsupported command: {command}')
            # A sequential driver would block on worker 0 here before sending to
            # worker 1. Passing this barrier proves each round sends to both first.
            barrier.wait()
            reset = bool(value['reset'])
            plan = int(value['plan'])
            conn.send(('result', {
                'worker_id': np.asarray(worker_id, np.int32),
                'worker_pid': np.asarray(mp.current_process().pid, np.int64),
                'env_step': np.asarray(count, np.int32),
                'env_reset': np.asarray(reset, bool),
                'env_plan': np.asarray(plan, np.int32),
                'is_first': np.asarray(reset, bool),
                'is_last': np.asarray(count == last_at, bool),
                'is_terminal': np.asarray(False, bool),
                'reward': np.asarray(float(worker_id * 10 + count), np.float32),
            }))
            count += 1
    except BaseException as error:
        try:
            conn.send(('error', f'{type(error).__name__}: {error}'))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


class FakeWorker:
    def __init__(self, context, barrier, worker_id, last_at, timeout):
        import elements
        import numpy as np

        self.timeout = timeout
        self.closed = False
        self.conn, child = context.Pipe()
        self.process = context.Process(
            target=_fake_server,
            args=(child, barrier, worker_id, last_at),
            name=f'c3-parallel-audit-{worker_id}',
        )
        self.process.start()
        child.close()
        self.obs_space = {
            'worker_id': elements.Space(np.int32),
            'worker_pid': elements.Space(np.int64),
            'env_step': elements.Space(np.int32),
            'env_reset': elements.Space(bool),
            'env_plan': elements.Space(np.int32),
            'is_first': elements.Space(bool),
            'is_last': elements.Space(bool),
            'is_terminal': elements.Space(bool),
            'reward': elements.Space(np.float32),
        }
        self.act_space = {
            'reset': elements.Space(bool),
            'plan': elements.Space(np.int32, (), 0, 1000),
        }

    def send(self, command):
        if len(command) != 2 or command[0] != 'step':
            raise ValueError('fake worker only accepts Driver step commands')
        self.conn.send(command)

    def receive(self):
        if not self.conn.poll(self.timeout):
            raise TimeoutError('fake worker timed out; batched send likely regressed')
        status, value = self.conn.recv()
        if status != 'result':
            raise RuntimeError(value)
        return value

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.is_alive():
            try:
                self.conn.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            self.process.join(self.timeout)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(self.timeout)
        self.conn.close()


def _plain_transition(row, worker):
    return {
        'callback_worker': int(worker),
        'worker_id': int(row['worker_id']),
        'worker_pid': int(row['worker_pid']),
        'env_step': int(row['env_step']),
        'env_reset': bool(row['env_reset']),
        'env_plan': int(row['env_plan']),
        'is_first': bool(row['is_first']),
        'is_last': bool(row['is_last']),
        'plan': int(row['plan']),
        'prevact': int(row['prevact']),
    }


def audit(upstream, output, timeout):
    # Verify the pinned source before making it importable as the author's
    # embodied package. The adapter must inherit that exact Driver class.
    from train_c3_dreamerv3_official import verify_upstream

    upstream = verify_upstream(upstream)
    sys.path.insert(0, str(upstream))
    import numpy as np
    from embodied.core.driver import Driver
    from c3_dreamerv3_parallel import ParallelHabitatDriver

    if not issubclass(ParallelHabitatDriver, Driver):
        raise AssertionError('adapter does not inherit the pinned upstream Driver')

    context = mp.get_context('spawn')
    barrier = context.Barrier(2, timeout=timeout)
    workers = [
        FakeWorker(context, barrier, worker_id=0, last_at=1, timeout=timeout),
        FakeWorker(context, barrier, worker_id=1, last_at=2, timeout=timeout),
    ]
    driver = None
    transitions = []
    try:
        driver = ParallelHabitatDriver(workers)
        driver.on_step(lambda row, worker: transitions.append(
            _plain_transition(row, worker)))

        def init_policy(batch):
            return np.zeros(batch, np.int32)

        def policy(prevact, obs):
            # Dreamer masks prevact internally on is_first. Keep the raw chosen
            # action in carry so this audit also covers independent reset masks.
            effective = np.where(obs['is_first'], 0, prevact).astype(np.int32)
            action = (obs['worker_id'] * 100 + obs['env_step'] + 1).astype(np.int32)
            return action.copy(), {'plan': action}, {'prevact': effective}

        driver.reset(init_policy)
        driver(policy, steps=10)
    finally:
        if driver is not None:
            driver.close()
        else:
            for worker in workers:
                worker.close()

    by_worker = {
        worker_id: [row for row in transitions if row['callback_worker'] == worker_id]
        for worker_id in range(2)
    }
    if len(transitions) != 10 or any(len(rows) != 5 for rows in by_worker.values()):
        raise AssertionError('unexpected callback count')
    if any(row['worker_id'] != row['callback_worker'] for row in transitions):
        raise AssertionError('callback worker identity mismatch')

    pids = [worker.process.pid for worker in workers]
    observed_pids = sorted({row['worker_pid'] for row in transitions})
    if len(set(pids)) != 2 or observed_pids != sorted(pids):
        raise AssertionError('fake workers did not execute in two distinct processes')

    expected_resets = {0: [True, False, True, False, False],
                       1: [True, False, False, True, False]}
    expected_lasts = {0: [False, True, False, False, False],
                      1: [False, False, True, False, False]}
    for worker_id, rows in by_worker.items():
        if [row['env_step'] for row in rows] != list(range(5)):
            raise AssertionError(f'worker {worker_id} step sequence mismatch')
        if [row['env_reset'] for row in rows] != expected_resets[worker_id]:
            raise AssertionError(f'worker {worker_id} reset sequence mismatch')
        if [row['is_first'] for row in rows] != expected_resets[worker_id]:
            raise AssertionError(f'worker {worker_id} is_first sequence mismatch')
        if [row['is_last'] for row in rows] != expected_lasts[worker_id]:
            raise AssertionError(f'worker {worker_id} is_last sequence mismatch')
        # The environment receives the action recorded on the preceding row.
        if rows[0]['env_plan'] != 0:
            raise AssertionError(f'worker {worker_id} initial action was not zero')
        for previous, current in zip(rows, rows[1:]):
            if current['env_plan'] != previous['plan']:
                raise AssertionError(f'worker {worker_id} actor action shifted incorrectly')
        for row in rows:
            expected_prevact = 0 if row['is_first'] else row['env_plan']
            if row['prevact'] != expected_prevact:
                raise AssertionError(f'worker {worker_id} prevact reset mismatch')

    alive_after_close = [worker.process.is_alive() for worker in workers]
    exitcodes = [worker.process.exitcode for worker in workers]
    if any(alive_after_close) or any(code != 0 for code in exitcodes):
        raise AssertionError('fake worker process remained or exited abnormally')

    report = {
        'ok': True,
        'upstream': str(upstream),
        'driver_class': f'{Driver.__module__}.{Driver.__name__}',
        'adapter_class': f'{ParallelHabitatDriver.__module__}.{ParallelHabitatDriver.__name__}',
        'start_method': context.get_start_method(),
        'worker_pids': pids,
        'worker_exitcodes': exitcodes,
        'alive_after_close': alive_after_close,
        'barrier_rounds_passed': 5,
        'callbacks': len(transitions),
        'transitions_by_worker': by_worker,
    }
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--upstream',
        default=Path(__file__).resolve().parents[2] / 'third_party' / 'dreamerv3')
    parser.add_argument('--output', default='parallel_driver_audit.json')
    parser.add_argument('--timeout', type=float, default=10.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    print(json.dumps(audit(args.upstream, args.output, args.timeout), indent=2))


if __name__ == '__main__':
    main()
