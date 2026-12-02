#!/usr/bin/env python3
"""Profile isolated Dreamer updates against a live run's saved checkpoint/replay.

The source run is only read. Parameter updates and replay-context writes stay
in this process and its separate output directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import threading
import time


def emit(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--agent-dir', type=Path,
                        help='optional isolated directory containing a replacement agent module')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--replay-items', type=int, default=8192)
    parser.add_argument('--trace-iteration', type=int, default=1,
                        help='zero-based update to trace; -1 disables tracing')
    parser.add_argument('--trace-window-seconds', type=float, default=0,
                        help='capture only this many seconds inside an update')
    parser.add_argument('--trace-delay-seconds', type=float, default=5,
                        help='wait this long after update starts before short trace')
    parser.add_argument('--dump-hlo', action='store_true',
                        help='compile and save the train HLO, then exit')
    parser.add_argument('--nondeterministic', action='store_true',
                        help='disable deterministic GPU scatter for this isolated process')
    parser.add_argument('--save-agent', action='store_true',
                        help='save updated agent weights in the isolated output directory')
    args = parser.parse_args()
    if min(args.batch_size, args.iterations, args.replay_items) < 1:
        parser.error('batch-size, iterations and replay-items must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / 'timings.jsonl'
    os.environ['JAX_PLATFORMS'] = 'cuda'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    sys.path.insert(0, str(args.upstream.resolve()))
    if args.agent_dir is not None:
        sys.path.insert(0, str(args.agent_dir.resolve()))
    import elements
    import jax
    import numpy as np
    from c3_dreamerv3_graph_agent import GraphAgent
    from dreamerv3.main import make_replay, make_stream

    # The production driver initializes the GPU backend before constructing
    # GraphAgent, whose upstream setup writes the XLA flags.
    jax.devices('gpu')

    started = time.monotonic()
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    spaces = {key: elements.Space(np.dtype(row['dtype']), tuple(row['shape']))
              for key, row in manifest['observation_spaces'].items()}
    action = manifest['action_space']
    act_space = {'plan': elements.Space(
        np.dtype(action['dtype']), tuple(action['shape']),
        int(action['low']), int(action['high']))}
    config = elements.Config.load(str(args.run / 'config.yaml')).update(
        logdir=str(args.output.resolve()), batch_size=args.batch_size,
        **{'jax.platform': 'cuda', 'jax.prealloc': False,
           'jax.profiler': False})
    # The training process precompiles train *and* report at startup. A timing
    # job only needs train; its first update below still includes train compile.
    nested_config = dict(config)
    nested_config['jax'] = dict(config.jax)
    nested_config['jax']['precompile'] = False
    if args.nondeterministic:
        nested_config['jax']['deterministic'] = False
    config = elements.Config(nested_config)
    agent = GraphAgent(spaces, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed, jax=config.jax,
        batch_size=config.batch_size, batch_length=config.batch_length,
        replay_context=config.replay_context, report_length=config.report_length,
        replica=0, replicas=1))
    init_seconds = time.monotonic() - started
    groups = defaultdict(int)
    top = []
    for name, value in agent.params.items():
        count = int(value.size)
        groups[name.split('/')[0]] += count
        top.append((name, count))
    emit(metrics_path, dict(phase='init', seconds=init_seconds,
        device=str(jax.devices('gpu')[0]),
        params_by_prefix=dict(sorted(groups.items())),
        largest_arrays=sorted(top, key=lambda row: row[1], reverse=True)[:15]))
    if args.dump_hlo:
        before = time.monotonic()
        agent._compile_train()
        hlo = agent._train.as_text()
        path = args.output / 'train_hlo.txt'
        path.write_text(hlo)
        emit(metrics_path, dict(phase='train_hlo',
            compile_seconds=time.monotonic()-before,
            hlo_bytes=path.stat().st_size, hlo_path=str(path)))
        return

    checkpoint = elements.Checkpoint(elements.Path(str(args.run / 'ckpt')))
    checkpoint.agent = agent
    before = time.monotonic()
    checkpoint.load(keys=['agent'])
    emit(metrics_path, dict(phase='checkpoint_load',
                            seconds=time.monotonic()-before))

    replay = make_replay(config, 'replay')
    before = time.monotonic()
    replay.load(directory=str(args.run / 'replay'), amount=args.replay_items)
    emit(metrics_path, dict(phase='replay_load',
                            seconds=time.monotonic()-before,
                            replay_items=len(replay)))
    stream = iter(agent.stream(make_stream(config, replay, 'train')))
    carry = agent.init_train(args.batch_size)
    jax.block_until_ready(carry)
    for index in range(args.iterations):
        before = time.monotonic()
        batch = next(stream)
        sample_seconds = time.monotonic() - before
        trace = index == args.trace_iteration
        short_trace = trace and args.trace_window_seconds > 0
        trace_errors = []
        trace_thread = None
        if short_trace:
            def capture_window():
                try:
                    time.sleep(args.trace_delay_seconds)
                    jax.profiler.start_trace(str(args.output / 'trace'))
                    time.sleep(args.trace_window_seconds)
                    jax.profiler.stop_trace()
                except BaseException as error:
                    trace_errors.append(repr(error))
            trace_thread = threading.Thread(target=capture_window,
                                            name='short_jax_trace')
            trace_thread.start()
        elif trace:
            jax.profiler.start_trace(str(args.output / 'trace'))
        try:
            before = time.monotonic()
            carry, outs, mets = agent.train(carry, batch)
            return_seconds = time.monotonic() - before
            jax.block_until_ready(agent.params)
            sync_seconds = time.monotonic() - before
            before_replay = time.monotonic()
            if 'replay' in outs:
                replay.update(outs['replay'])
            replay_update_seconds = time.monotonic() - before_replay
        finally:
            if trace_thread is not None:
                trace_thread.join()
            elif trace:
                jax.profiler.stop_trace()
        emit(metrics_path, dict(phase='update', index=index,
            batch_size=args.batch_size, sample_seconds=sample_seconds,
            train_return_seconds=return_seconds,
            train_synced_seconds=sync_seconds,
            replay_update_seconds=replay_update_seconds,
            trace=trace, trace_window_seconds=args.trace_window_seconds,
            trace_errors=trace_errors, metrics_count=len(mets),
            key_metrics={key: float(np.asarray(value)) for key, value in
                         mets.items() if key in ('opt/update_rms',
                         'opt/grad_norm', 'opt/updates', 'loss/dyn',
                         'loss/policy', 'loss/bc', 'bc/loss',
                         'bc/teacher_count', 'bc/accuracy',
                         'bc/valid_teacher_fraction',
                         'imag/invalid_action_rate') and
                         np.asarray(value).shape == ()}))
    if args.save_agent:
        (args.output / 'config.yaml').write_bytes(
            (args.run / 'config.yaml').read_bytes())
        saved = elements.Checkpoint(elements.Path(str(args.output / 'ckpt')))
        saved.agent = agent
        saved.save()
        checkpoint_id = (args.output / 'ckpt/latest').read_text().strip()
        emit(metrics_path, dict(phase='agent_saved', iterations=args.iterations,
            source_checkpoint=(args.run / 'ckpt/latest').read_text().strip(),
            checkpoint=checkpoint_id,
            output=str(args.output.resolve())))


if __name__ == '__main__':
    main()
