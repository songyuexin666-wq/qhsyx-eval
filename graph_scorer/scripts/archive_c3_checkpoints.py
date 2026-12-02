#!/usr/bin/env python3
"""Preserve selected Dreamer checkpoints while the training job keeps running.

The upstream checkpoint writer keeps only its latest save. This watcher links
complete checkpoint files into an independent milestone directory before the
next save deletes them, then optionally submits a frozen-set score job.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
            raise
        shutil.copy2(source, target)


def inspect_latest(run):
    latest = run / 'ckpt/latest'
    if not latest.is_file():
        return None
    checkpoint_id = latest.read_text().strip()
    source = run / 'ckpt' / checkpoint_id
    if not (source / 'done').is_file():
        return None
    # step.pkl comes from this trusted, local training job.
    with (source / 'step.pkl').open('rb') as stream:
        step = pickle.load(stream)
    if type(step) is not int or step < 0:
        raise ValueError(f'invalid saved step: {step!r}')
    return step, checkpoint_id, source


def archive(run, destination, step, checkpoint_id, source):
    final = destination / f'step_{step:06d}'
    if final.exists():
        metadata = json.loads((final / 'archive.json').read_text())
        if metadata['step'] != step or metadata['checkpoint_id'] != checkpoint_id:
            raise ValueError(f'conflicting milestone archive: {final}')
        return final
    destination.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.step_{step:06d}.', dir=destination))
    try:
        checkpoint = temporary / 'ckpt'
        checkpoint.mkdir()
        shutil.copytree(source, checkpoint / checkpoint_id,
                        copy_function=link_or_copy)
        (checkpoint / 'latest').write_text(checkpoint_id)
        shutil.copy2(run / 'config.yaml', temporary / 'config.yaml')
        metadata = dict(step=step, checkpoint_id=checkpoint_id,
                        agent_sha256=sha256(checkpoint / checkpoint_id / 'agent.pkl'),
                        source_run=str(run.resolve()),
                        source_checkpoint=str(source.resolve()))
        (temporary / 'archive.json').write_text(json.dumps(metadata, indent=2) + '\n')
        temporary.rename(final)
        print(json.dumps(dict(event='archived', path=str(final), **metadata)),
              flush=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return final


def submit_evaluation(snapshot, script, kind, output_name):
    record = snapshot / f'{kind}_submission.json'
    if record.exists():
        return
    output = snapshot / output_name
    output.mkdir(exist_ok=True)
    export = f'ALL,C3_EVAL_SNAPSHOT={snapshot},C3_EVAL_OUTPUT={output}'
    result = subprocess.run(['sbatch', '--parsable', f'--export={export}',
                             str(script)], check=True, capture_output=True,
                            text=True)
    job_id = result.stdout.strip().split(';')[0]
    if not job_id.isdecimal():
        raise ValueError(f'unexpected sbatch result: {result.stdout!r}')
    record.write_text(json.dumps(dict(job_id=int(job_id), output=str(output),
                                      submitted_at=time.time()), indent=2) + '\n')
    print(json.dumps(dict(event=f'{kind}_submitted', step=int(snapshot.name[-6:]),
                          job_id=int(job_id))), flush=True)


def job_active(job_id):
    result = subprocess.run(['squeue', '-h', '-j', str(job_id), '-o', '%T'],
                            check=True, capture_output=True, text=True)
    return bool(result.stdout.strip())


def pause_after_milestone(snapshot, job_id):
    """Request a resumable stop after the checkpoint and evaluations are safe."""
    record = snapshot / 'pause_requested.json'
    if not record.exists():
        record.write_text(json.dumps(dict(
            job_id=job_id, checkpoint=str(snapshot / 'ckpt'),
            requested_at=time.time(), reason='review milestone evaluation'),
            indent=2) + '\n')
    print(json.dumps(dict(event='pause_requested', step=int(snapshot.name[-6:]),
                          job_id=job_id)), flush=True)
    subprocess.run(['scancel', str(job_id)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--first-step', type=int, default=15000)
    parser.add_argument('--interval', type=int, default=5000)
    parser.add_argument('--max-step', type=int, default=100000)
    parser.add_argument('--pause-step', type=int,
                        help='cancel the training job after this milestone is archived and evaluations are submitted')
    parser.add_argument('--poll-seconds', type=float, default=30)
    parser.add_argument('--job-id', type=int)
    parser.add_argument('--score-script', type=Path)
    parser.add_argument('--policy-script', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if (min(args.first_step, args.interval, args.max_step) < 1
            or args.poll_seconds <= 0):
        parser.error('step bounds and poll interval must be positive')
    if args.pause_step is not None and (
            args.job_id is None or args.pause_step < args.first_step
            or args.pause_step > args.max_step
            or (args.pause_step - args.first_step) % args.interval):
        parser.error('pause-step must be an archived milestone with job-id')
    run = args.run.resolve()
    root = args.archive_root.resolve()
    while True:
        current = inspect_latest(run)
        if current is not None:
            step, checkpoint_id, source = current
            if (step >= args.first_step and step <= args.max_step
                    and (step - args.first_step) % args.interval == 0):
                snapshot = archive(run, root, step, checkpoint_id, source)
                if args.score_script:
                    submit_evaluation(snapshot, args.score_script.resolve(),
                                      'score', 'score')
                if args.policy_script:
                    submit_evaluation(snapshot, args.policy_script.resolve(),
                                      'policy', 'actor_first5')
                if step == args.pause_step:
                    pause_after_milestone(snapshot, args.job_id)
                    return
            if step >= args.max_step:
                return
        if args.once or args.job_id is not None and not job_active(args.job_id):
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
