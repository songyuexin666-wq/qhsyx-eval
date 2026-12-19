#!/usr/bin/env python3
"""Train the pinned author's DreamerV3 core on delivered C3 GNN observations.

Custom code adapts the observation graph encoder, decoder targets, environment
bridge and orchestration. RSSM, imagination and actor/critic losses are upstream.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import os
import signal
import socket
from pathlib import Path
from multiprocessing import Pipe
import subprocess
import sys
import threading
import time

UPSTREAM_COMMIT = 'e3f02248693a79dc8b0ebd62c93683888ddaccfe'
UPSTREAM_LOCK = Path(__file__).resolve().parents[2] / 'deploy/dreamer/upstream_source.lock.json'
RUNTIME_LOCK_SHA256 = '7bbb529f8bb1eb246707c08d2eac74ce3c666177ffd9df8c33e275734897e12c'
DEFAULT_UPSTREAM = (
    Path(__file__).resolve().parents[2] / 'third_party' / 'dreamerv3'
)
SCENE_ASSIGNMENT_FIELDS = ('scene','navmesh','scene_dataset_config','instruction',
                           'taskir','skill_targets','spawn_center_xyz','task_variants')
MIN_EFFECTIVE_TEACHER_BC_SCALE = 1e-4


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure_menu_contract(logdir, *, require_existing=False):
    """Fail before loading Replay/checkpoints whose slots predate this menu."""
    from graph_scorer.c3.planning.action_space import MENU_CONTRACT_VERSION
    root = Path(logdir)
    path = root / 'menu_contract.json'
    contract = dict(menu_contract_version=MENU_CONTRACT_VERSION)
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError('menu contract mismatch; start a new run with new Replay')
    elif require_existing or any(p.is_file() for name in ('replay', 'ckpt') for p in (root / name).rglob('*')):
        raise ValueError('existing Replay/checkpoint lacks menu contract; legacy slots cannot be reused')
    else:
        path.write_text(json.dumps(contract, indent=2) + '\n')


def write_or_verify_manifest(path, manifest):
    """Compare the persisted JSON contract, including tuple-to-list conversion."""
    path = Path(path)
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        saved = json.loads(path.read_text())
        current = json.loads(serialized)
        # Checkpoint cadence is an operational safety setting. It may change
        # when host RAM is tight without changing the data/model contract.
        if 'checkpoint_every_env_steps' in saved:
            current['checkpoint_every_env_steps'] = saved[
                'checkpoint_every_env_steps']
        # BC scale and teacher sampling are tunable learner controls. They do
        # not alter observation/action ABI, Replay alignment, or task labels.
        # Keep those structural fields strict while allowing a continuation to
        # change the strength of valid teacher supervision.
        if 'teacher_bc' not in saved and 'teacher_bc' in current:
            saved['teacher_bc'] = dict(current['teacher_bc'])
        if 'teacher_bc' in saved and 'teacher_bc' in current:
            saved['teacher_bc'].setdefault('sampling_enabled', saved['teacher_bc'].get('scale', 0) > 0)
            for key in ('scale', 'sampling_enabled', 'target_sample_fraction',
                        'min_teacher_rows_per_update'):
                if key in saved['teacher_bc']:
                    current['teacher_bc'][key] = saved['teacher_bc'][key]
        # The v2 ordering already had this tier; only its description was
        # incomplete. Permit exactly this wording correction on the same menu.
        old_priority = 'interaction_coverage_then_target_diversity_then_actual_route_distance'
        new_priority = 'interaction_coverage_then_bounded_atomic_treatment_then_target_diversity_then_actual_route_distance'
        if (saved.get('menu_contract_version') == current.get('menu_contract_version')
                == 'strict_legal_diverse_menu_v2'
                and saved.get('action_proposal', {}).get('priority') == old_priority
                and current.get('action_proposal', {}).get('priority') == new_priority):
            saved['action_proposal']['priority'] = new_priority
        if saved != current:
            raise ValueError('resume experiment contract differs from saved manifest')
        return
    path.write_text(serialized)


def save_checkpoint_with_record(checkpoint, logdir, step, updates, reason):
    """Persist a checkpoint and an atomic, human-readable cadence record."""
    checkpoint.save()
    logdir = Path(logdir)
    if (logdir / 'reset_history.jsonl').exists():
        from c3_training_provenance import publish_reset_identities
        publish_reset_identities(logdir, checkpoint.replay)
    checkpoint_root = logdir / 'ckpt'
    latest_file = checkpoint_root / 'latest'
    checkpoint_id = latest_file.read_text().strip() if latest_file.exists() else None
    record = dict(step=int(step), updates=int(updates), reason=str(reason),
                  checkpoint=checkpoint_id,
                  saved_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    history = logdir / 'checkpoint_history.jsonl'
    with history.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary = logdir / 'checkpoint_status.json.tmp'
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(logdir / 'checkpoint_status.json')
    return record


def verify_upstream(path):
    path = Path(path).resolve()
    lock = UPSTREAM_LOCK.read_bytes()
    if hashlib.sha256(lock).hexdigest() != RUNTIME_LOCK_SHA256:
        raise ValueError('pinned Dreamer runtime manifest was modified')
    manifest = json.loads(lock)
    if manifest['commit'] != UPSTREAM_COMMIT:
        raise ValueError('upstream source manifest has a different commit')
    runtime = {**manifest['files'], **manifest['project_modifications']}
    for name, expected in runtime.items():
        source = path / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f'pinned upstream source missing or modified: {name}')
    return path


def verify_frozen_holdout(path, training_seed, logdir, training_spec, *, required_scope='scene_disjoint'):
    path = Path(path).resolve()
    manifest_path = path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected = str(manifest.pop('frozen_sha256', ''))
    payload = json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False).encode()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected or not manifest.get('training_replay_excluded'):
        raise ValueError('invalid or mutable frozen holdout manifest')
    episodes = tuple(manifest.get('episodes', ()))
    if (manifest.get('schema') != 'c3_frozen_observed_openloop'
            or int(manifest.get('max_horizon', 0)) < 20 or not episodes):
        raise ValueError('frozen holdout does not satisfy the open-loop protocol')
    files = [str(row.get('file', '')) for row in episodes]
    seeds = [row.get('episode_seed') for row in episodes]
    if (len(set(files)) != len(files) or any(seed is None for seed in seeds)
            or len(set(map(int,seeds))) != len(seeds)):
        raise ValueError('frozen holdout files and episode seeds must be unique')
    for row,relative in zip(episodes,files):
        episode_path = (path / relative).resolve()
        if (path not in episode_path.parents or not episode_path.is_file()
                or file_sha256(episode_path) != str(row.get('sha256', ''))):
            raise ValueError(f'frozen holdout episode hash mismatch: {relative}')
    from c3_holdout_audit import validate_independence
    manifest['frozen_sha256'] = expected
    audit = validate_independence(manifest, required_scope=required_scope)
    if int(training_seed) != audit['training_seed']:
        raise ValueError('training seed differs from audited training seed')
    if str(path) != audit['dataset']:
        raise ValueError('audit belongs to another holdout dataset')
    if json.loads(Path(audit['training_spec']).read_text()) != training_spec:
        raise ValueError('training spec differs from audited training spec')
    if int(manifest.get('seed', training_seed)) == int(training_seed):
        raise ValueError('frozen holdout seed must differ from the training seed')
    resolved_logdir = Path(logdir).resolve()
    if (path == resolved_logdir or path in resolved_logdir.parents
            or resolved_logdir in path.parents):
        raise ValueError('training logdir must not contain or replace the frozen holdout')
    return dict(path=str(path), frozen_sha256=expected,
                episodes=len(episodes),files_verified=len(episodes))


def episode_worker_spec(spec, episode_index):
    """Pin one episode to one scene so Habitat is recycled between assets."""
    item=deepcopy(spec)
    kwargs=item['kwargs']
    schedule=tuple(kwargs.pop('scene_schedule',()))
    if schedule and kwargs.get('schedule_semantics') == 'benchmark_per_scene_v1':
        # The versioned provider owns the same canonical schedule in direct
        # capture and in recycled workers. Do not strip its per-reset overrides.
        absolute = int(kwargs.get('episode_index_offset', 0)) + int(episode_index)
        kwargs['scene_schedule'] = schedule
        kwargs['episode_index_offset'] = absolute
        item['scene_assignment'] = deepcopy(schedule[absolute % len(schedule)])
        item['worker_episode_index'] = int(episode_index)
        return item
    if schedule:
        assignment=deepcopy(schedule[int(episode_index)%len(schedule)])
        variants=tuple(assignment.get('task_variants',()))
        if variants:
            occurrence=int(episode_index)//len(schedule)
            assignment.update(deepcopy(dict(variants[occurrence%len(variants)])))
            # The worker owns one episode and must not apply a second variant
            # rotation inside the provider.
            assignment['task_variants']=()
        for name in SCENE_ASSIGNMENT_FIELDS:
            if name in assignment:
                kwargs[name]=assignment[name]
        item['scene_assignment']=assignment
        kwargs['episode_index_offset']=int(episode_index)
    item['worker_episode_index']=int(episode_index)
    return item


def validate_frozen_observation_spaces(frozen_holdout, obs_space):
    if frozen_holdout is None or frozen_holdout.get('use') == 'exclusion_audit_only':
        return
    manifest = json.loads((Path(frozen_holdout['path'])/'manifest.json').read_text())
    actual = {k:dict(dtype=v.dtype.str,shape=list(v.shape)) for k,v in obs_space.items()}
    expected = manifest.get('observation_spaces')
    if actual != expected:
        mismatch = sorted(k for k in set(actual)|set(expected or {})
                          if actual.get(k) != (expected or {}).get(k))
        raise ValueError(f'frozen holdout observation ABI differs: {mismatch}; recollect before training')


class WorkerEnv:
    def __init__(self, python, spec, timeout=180, threads=1):
        import elements
        import numpy as np
        self.timeout = timeout
        self.worker_index = int(spec.get('worker_index',0))
        self.python, self.spec, self.threads = python, deepcopy(spec), int(threads)
        self.elements, self.np = elements, np
        self.episode_index = 0
        self.pending_initial = True
        self.awaiting_description = False
        self.deferred_command = None
        self.process = self.conn = None
        self.closed = False
        self._spawn()
        try:
            description = self._receive()
            self._accept_description(description, initial=True)
            self.step_count = 0
        except BaseException:
            self.close()
            raise

    def _spawn(self):
        spec = episode_worker_spec(self.spec,self.episode_index)
        self.current_scene = spec.get('scene_assignment',{}).get(
            'scene_id',spec['kwargs'].get('scene'))
        self.conn, child = Pipe()
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONNOUSERSITE='1', OMP_NUM_THREADS=str(self.threads),
                   OPENBLAS_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   PYTHONPATH=os.pathsep.join(map(str, [
                       root / 'graph_scorer', root / 'graph_scorer/scripts'])))
        sender = None
        try:
            self.process = subprocess.Popen([self.python, str(Path(__file__).with_name('c3_dreamerv3_worker.py')),
                '--fd', str(child.fileno()), '--spec-from-pipe'],
                pass_fds=(child.fileno(),), env=env, start_new_session=True)
            # Release the parent's extra reader before writing: an early child
            # exit must break the pipe even when a large spec fills its buffer.
            child.close()
            errors = []
            def transmit():
                try:
                    self.conn.send(spec)
                except BaseException as error:
                    errors.append(error)
            sender = threading.Thread(target=transmit)
            sender.start()
            sender.join(self.timeout)
            if sender.is_alive():
                raise TimeoutError(
                    f'Habitat/GNN worker {self.worker_index} spec transfer timed out after {self.timeout}s')
            if errors:
                raise errors[0]
        except BaseException:
            # The reader may never have received the spec. Sending the normal
            # close command would itself block behind the unfinished transfer.
            self._abort_startup()
            if sender is not None:
                sender.join()
            raise
        finally:
            child.close()

    def _abort_startup(self):
        try:
            if self.conn is not None:
                # Closing a descriptor cannot cancel another thread's blocked
                # write. Shutdown the duplex Pipe socket through an owned dup.
                with socket.socket(fileno=os.dup(self.conn.fileno())) as endpoint:
                    endpoint.shutdown(socket.SHUT_RDWR)
        finally:
            try:
                if self.process is not None:
                    # Popen starts a private session. Its forked readers may
                    # survive the launcher, including readers ignoring TERM.
                    try:
                        os.killpg(self.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        self.process.wait(timeout=min(1., self.timeout))
                    except subprocess.TimeoutExpired:
                        pass
                    finally:
                        try:
                            os.killpg(self.process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        self.process.wait()
            finally:
                if self.conn is not None:
                    self.conn.close()
                self.process = self.conn = None

    def _accept_description(self, description, *, initial):
        observations = {k:self.elements.Space(self.np.dtype(dtype),shape)
                        for k,(dtype,shape) in description['observations'].items()}
        actions = dict(reset=self.elements.Space(bool),
            plan=self.elements.Space(self.np.int32,(),0,description['max_plans']))
        if not initial and (not same_spaces(observations,self.obs_space)
                            or not same_spaces(actions,self.act_space)):
            raise ValueError(f'worker {self.worker_index} changed spaces after scene rotation')
        self.worker_info = description['worker']
        if initial:
            self.obs_space,self.act_space = observations,actions

    def _receive(self):
        if not self.conn.poll(self.timeout):
            raise TimeoutError(
                f'Habitat/GNN worker {self.worker_index} timed out after {self.timeout}s')
        try:
            status, value = self.conn.recv()
        except EOFError as error:
            code=self.process.poll()
            raise RuntimeError(f'Habitat/GNN worker {self.worker_index} exited while '
                f'loading or running scene {self.current_scene!r}; exit_code={code}') from error
        if status != 'ok':
            raise RuntimeError(f'Habitat/GNN worker {self.worker_index} failed in '
                f'scene {self.current_scene!r}:\n{value}')
        return value

    def send(self, command):
        if len(command) != 2 or command[0] != 'step':
            raise ValueError('driver may only send step commands')
        reset=bool(command[1]['reset'])
        if reset and not self.pending_initial:
            self._stop_process()
            self.episode_index += 1
            self._spawn()
            # All workers are spawned in the driver's send phase. Their slow
            # Habitat initialization therefore overlaps; receive validates the
            # description before returning the new initial observation.
            self.awaiting_description=True
            self.deferred_command=command
            return
        self.conn.send(command)

    def receive(self):
        if self.awaiting_description:
            description=self._receive()
            self._accept_description(description,initial=False)
            self.conn.send(self.deferred_command)
            self.awaiting_description=False
            self.deferred_command=None
        result = self._receive()
        self.pending_initial=False
        self.step_count += 1
        return result

    def step(self, action):
        self.send(('step', action))
        return self.receive()

    def decision_evidence(self,command,slots=None):
        if command not in ('legacy_start_fields','physical_targets') or self.awaiting_description or self.pending_initial:
            raise ValueError('invalid observation evidence request')
        self.conn.send((command,slots))
        return self._receive()

    def observed_teacher_plan(self, *, seed, step):
        """Query a collection-only policy without advancing Habitat."""
        if self.awaiting_description or self.pending_initial:
            raise ValueError('teacher plan requires the current observation')
        self.conn.send(('teacher_plan', dict(seed=int(seed), step=int(step))))
        return int(self._receive())

    def _stop_process(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                self.conn.send(('close', None))
                self.process.wait(timeout=5)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.conn.close()
        self.process=self.conn=None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._stop_process()


def _scene_pool(spec):
    if 'worker_scenes' in spec and 'scene_manifest' in spec:
        raise ValueError('use worker_scenes or scene_manifest, not both')
    if 'worker_scenes' in spec:
        pool = deepcopy(spec['worker_scenes'])
    elif 'scene_manifest' in spec:
        from c3_dreamerv3_scene_pool import load_scene_pool
        pool = load_scene_pool(spec['scene_manifest'])
    else:
        pool = []
    excluded_scenes = set(map(str, spec.get('exclude_scene_ids', ())))
    excluded_variants = set(map(str, spec.get('exclude_task_variant_ids', ())))
    known_scenes = {str(row.get('scene_id', '')) for row in pool}
    known_variants = {str(variant.get('variant_id', ''))
                      for row in pool for variant in row.get('task_variants', ())}
    if not excluded_scenes.issubset(known_scenes):
        raise ValueError('unknown excluded holdout scene')
    if not excluded_variants.issubset(known_variants):
        raise ValueError('unknown excluded holdout task variant')
    result = []
    for raw in pool:
        if str(raw.get('scene_id', '')) in excluded_scenes:
            continue
        row = deepcopy(raw)
        if row.get('task_variants'):
            variants = [variant for variant in row['task_variants']
                        if str(variant.get('variant_id', '')) not in excluded_variants]
            if not variants:
                raise ValueError(f"all task variants excluded for {row.get('scene_id')}")
            row.update(deepcopy(variants[0]))
            row['task_variants'] = variants
        result.append(row)
    return result


def worker_specs(spec, count, gpu_count=1, gpu_offset=0, output_root=None):
    """Shard every scene across stable workers and preserve deterministic resets."""
    gpu_count, gpu_offset = int(gpu_count), int(gpu_offset)
    if gpu_count < 1 or gpu_offset < 0:
        raise ValueError('worker GPU count must be positive and offset nonnegative')
    pool = _scene_pool(spec)
    habitat = spec.get('qualification') == 'habitat_observed_exploration'
    if habitat and count > 1 and len(pool) < count:
        raise ValueError('parallel Habitat workers require at least one distinct scene per worker')
    schedules = [[] for _ in range(count)]
    # The scene loader already interleaves categories. Rotate the worker that
    # receives each position in successive batches, otherwise a simple stride
    # makes worker 0 receive every elevator and worker 2 every manipulation
    # scene when there are four categories and four workers.
    for offset,row in enumerate(pool):
        batch,slot=divmod(offset,count)
        schedules[(slot+batch)%count].append(row)
    if pool:
        scenes = [str(Path(row['scene']).resolve()) for row in pool]
        if len(set(scenes)) != len(scenes):
            raise ValueError('Habitat scene schedule must not contain duplicate scenes')
    result = []
    for index in range(count):
        item = deepcopy(spec)
        item.pop('worker_scenes', None)
        item.pop('scene_manifest', None)
        kwargs = item['kwargs']
        if schedules[index]:
            defaults = dict(instruction=kwargs.get('instruction','探索当前楼层'),
                taskir=kwargs.get('taskir'),skill_targets=kwargs.get('skill_targets',()),
                spawn_center_xyz=kwargs.get('spawn_center_xyz'),task_variants=())
            schedule = []
            for raw in schedules[index]:
                assignment = deepcopy(defaults)
                assignment.update(deepcopy(raw))
                schedule.append(assignment)
            assignment = schedule[0]
            for name in SCENE_ASSIGNMENT_FIELDS:
                if name in assignment:
                    kwargs[name] = assignment[name]
            kwargs['scene_schedule'] = schedule
            item['scene_assignment'] = assignment
            item['scene_schedule_ids'] = [row.get('scene_id',str(row['scene'])) for row in schedule]
        if output_root is not None:
            # Receipt files are experiment evidence. Keep them next to the
            # checkpoint instead of mutating a shared immutable release tree.
            kwargs['output'] = str(Path(output_root).resolve() /
                                   f'worker_{index:03d}')
        elif count > 1:
            kwargs['output'] = str(Path(kwargs['output']) /
                                   f'worker_{index:03d}')
        if count > 1:
            # Avoid worker 0 episode 1 reusing worker 1 episode 0's reset seed.
            import numpy as np
            kwargs['seed'] = int(np.random.SeedSequence(
                [int(kwargs.get('seed', 20260909)),index]).generate_state(1)[0])
        if habitat:
            # Slurm exposes allocated GPUs as local ordinals. An offset of one
            # reserves GPU 0 for JAX and places Habitat EGL contexts on later
            # devices; offset zero remains available for smaller shared runs.
            kwargs['gpu_device_id'] = gpu_offset + index % gpu_count
        item['worker_index'] = index
        result.append(item)
    return result


TEACHER_EVENT_ORDER = (
    'HOLD', 'GOTO', 'OPEN', 'CLOSE', 'PRESS_BUTTON', 'PICK', 'PLACE',
    'CLIMB_STAIRS', 'SELECT', 'FLOOR_TRANSITION', 'ENTER_BEHIND_DOOR',
    'OTHER')


def _chunk_keys(chunk):
    return chunk.keys() if hasattr(chunk, 'keys') else (chunk.data or {}).keys()


def _chunk_slice(chunk, index, length, keys):
    if hasattr(chunk, 'slice'):
        return chunk.slice(index, length, keys)
    return {k: chunk.data[k][index:index + length].copy() for k in keys}


def _chunk_schema(chunk):
    if hasattr(chunk, 'schema'):
        return chunk.schema
    return {k: (v.dtype, v.shape[1:]) for k, v in chunk.data.items()}


def _teacher_event_row(chunk, index):
    available = _chunk_keys(chunk)
    flags = _chunk_slice(chunk, index, 1, {'teacher_mask', 'is_last'}.intersection(available))
    if not flags.get('teacher_mask', [False])[0] or flags.get('is_last', [False])[0]:
        return {}
    keys = {'plan', 'candidate_valid', 'candidate_semantics',
            'candidatevalid', 'candidates', 'graphnodes'}
    return {**flags, **_chunk_slice(chunk, index, 1, keys.intersection(available))}


class TeacherSequenceSelector:
    """Stratify teacher sequences by rare event, then mix with ordinary replay."""
    def __init__(self, replay, teacher_fraction, replay_context=0, seed=0):
        import threading
        import numpy as np
        self.replay = replay
        self.teacher_fraction = float(teacher_fraction)
        self.replay_context = int(replay_context)
        if (not math.isfinite(self.teacher_fraction)
                or not 0.0 <= self.teacher_fraction <= 1.0):
            raise ValueError('teacher sample fraction must be in [0, 1]')
        if self.replay_context < 0:
            raise ValueError('replay context must be nonnegative')
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()
        self.event_keys = {event: [] for event in TEACHER_EVENT_ORDER}
        self.other_keys = []
        self.bucket = {}
        self.indices = {}
        self.teacher_count = 0

    def __len__(self):
        return len(self.bucket)

    def __call__(self):
        with self.lock:
            if self.teacher_count and (
                    not self.other_keys
                    or self.rng.random() < self.teacher_fraction):
                active = [self.event_keys[event] for event in TEACHER_EVENT_ORDER
                          if self.event_keys[event]]
                keys = active[int(self.rng.integers(0, len(active)))]
            else:
                if self.other_keys:
                    keys = self.other_keys
                else:
                    active = [self.event_keys[event]
                              for event in TEACHER_EVENT_ORDER
                              if self.event_keys[event]]
                    keys = active[int(self.rng.integers(0, len(active)))]
            if not keys:
                raise KeyError('teacher-aware selector is empty')
            return keys[int(self.rng.integers(0, len(keys)))]

    def __setitem__(self, key, stepids):
        events = self._teacher_events(stepids)
        with self.lock:
            if key in self.bucket:
                raise KeyError(f'duplicate replay item: {key}')
            self.bucket[key] = events
            if events:
                self.teacher_count += 1
                for event in events:
                    self._append(event, key)
            else:
                self._append(None, key)

    def __delitem__(self, key):
        with self.lock:
            events = self.bucket.pop(key)
            if events:
                self.teacher_count -= 1
                for event in events:
                    self._remove(event, key)
            else:
                self._remove(None, key)

    def _append(self, event, key):
        keys = self.other_keys if event is None else self.event_keys[event]
        self.indices[(event, key)] = len(keys)
        keys.append(key)

    def _remove(self, event, key):
        keys = self.other_keys if event is None else self.event_keys[event]
        index = self.indices.pop((event, key))
        last = keys.pop()
        if index != len(keys):
            keys[index] = last
            self.indices[(event, last)] = index

    def prioritize(self, stepids, priorities):
        # Teacher-aware replay is an explicit sampling contract. Keep priority
        # updates from the upstream agent as a no-op instead of silently changing
        # the teacher-row fraction.
        return None

    def stats(self):
        return dict(teacher_items=self.teacher_count,
                    other_items=len(self.other_keys),
                    event_items={event: len(self.event_keys[event])
                                 for event in TEACHER_EVENT_ORDER},
                    teacher_event_sampling='uniform_nonempty_event_then_uniform_item',
                    teacher_sample_fraction=self.teacher_fraction,
                    replay_context=self.replay_context)

    def _teacher_events(self, stepids):
        import elements
        import numpy as np
        rows = np.asarray(stepids)
        resolved = []
        for row in rows:
            raw = row.tobytes()
            chunkid = elements.UUID(raw[:-4])
            index = int.from_bytes(raw[-4:], 'big')
            chunk = self.replay.chunks.get(chunkid)
            resolved.append((chunk, index) if (
                chunk is not None and index < chunk.length) else (None, index))
        events = set()
        usable = False
        for offset, row in enumerate(rows):
            if offset < self.replay_context:
                continue
            chunk, index = resolved[offset]
            if chunk is None:
                continue
            data = _teacher_event_row(chunk, index)
            index = 0
            if not data:
                continue
            usable = True
            actions = self._plan_events(data, index)
            events.update(actions)
            if offset + 1 < len(resolved):
                next_chunk, next_index = resolved[offset + 1]
                if (next_chunk is not None and 'graphnodes' in data
                        and 'graphnodes' in _chunk_keys(next_chunk)
                        and self._floor_changed(data, index,
                            _chunk_slice(next_chunk, next_index, 1, ['graphnodes']), 0)):
                    events.add('FLOOR_TRANSITION')
            if offset:
                previous_chunk, previous_index = resolved[offset - 1]
                if (previous_chunk is not None and 'GOTO' in actions
                        and 'OPEN' in self._plan_events(
                            _teacher_event_row(previous_chunk, previous_index), 0)):
                    events.add('ENTER_BEHIND_DOOR')
        if usable and not events:
            events.add('OTHER')
        return tuple(event for event in TEACHER_EVENT_ORDER if event in events)

    @staticmethod
    def _plan_events(data, index):
        import numpy as np
        if {'plan','candidate_valid','candidate_semantics'}<=set(data):
            valid=np.asarray(data['candidate_valid'][index],bool)
            slot=int(np.asarray(data['plan'][index]).reshape(()))
            if slot<0 or slot>=len(valid) or not valid[slot]:return set()
            semantics=np.asarray(data['candidate_semantics'][index,slot])[...,:10]
            skill=semantics.argmax(-1);present=semantics.sum(-1)>.5
            names=('GOTO','GOTO','OTHER','HOLD','PRESS_BUTTON','PICK','PLACE','OPEN','CLOSE','CLIMB_STAIRS')
            return {names[int(k)] for k in skill[present]}
        required = {'plan', 'candidatevalid', 'candidates'}
        if not required.issubset(data):
            return set()
        valid = np.asarray(data['candidatevalid'][index]).reshape(-1)
        slot = int(np.asarray(data['plan'][index]).reshape(()))
        if slot < 0 or slot >= len(valid) or valid[slot] <= .5:
            return set()
        packed = np.asarray(data['candidates'][index], np.float32).reshape(-1)
        if packed.size % (len(valid) * 3):
            return set()
        width = packed.size // (len(valid) * 3)
        if width < 12:
            return set()
        controls = packed.reshape(len(valid), 3, width)[slot]
        actions = set()
        for name, column in (('HOLD', 4), ('GOTO', 5), ('OPEN', 6),
                             ('CLOSE', 7), ('PICK', 9), ('PLACE', 10),
                             ('CLIMB_STAIRS', 11)):
            if np.any(controls[:, column] > .5):
                actions.add(name)
        press = (controls[:, 8] > .5) & (controls[:, 1] > .5)
        if press.any():
            actions.add('PRESS_BUTTON')
        if press.any() and 'graphnodes' in data:
            nodes = np.asarray(data['graphnodes'][index], np.float32).reshape(-1)
            if nodes.size % 70 == 0:
                nodes = nodes.reshape(-1, 70)
                targets = controls[press, 0].astype(np.int64)
                targets = targets[(targets >= 0) & (targets < len(nodes))]
                if len(targets) and np.any(nodes[targets, 58] > .5):
                    actions.add('SELECT')
        return actions

    @staticmethod
    def _floor_changed(data, index, next_data, next_index):
        import numpy as np
        if 'graphnodes' not in data or 'graphnodes' not in next_data:
            return False
        before = np.asarray(data['graphnodes'][index], np.float32).reshape(-1)
        after = np.asarray(next_data['graphnodes'][next_index], np.float32).reshape(-1)
        if before.size % 70 or after.size != before.size:
            return False
        before = before.reshape(-1, 70)[:3, 45]
        after = after.reshape(-1, 70)[:3, 45]
        return bool(np.any(np.abs(after - before) > 1e-6))


def install_teacher_sequence_selector(replay, teacher_fraction, replay_context, seed):
    selector = TeacherSequenceSelector(
        replay, teacher_fraction, replay_context=replay_context, seed=seed)
    for itemid, (chunkid, index) in list(replay.items.items()):
        stepids = replay._getseq(chunkid, index, ['stepid'])['stepid']
        selector[itemid] = stepids
    replay.sampler = selector
    stats = selector.stats()
    if not stats['teacher_items']:
        raise RuntimeError(
            'teacher BC is enabled but no replay sequence contains a usable teacher row')
    return stats


class TrainRatioScheduler:
    """Convert replayed transitions/env transition into optimizer update counts."""
    def __init__(self, train_ratio, batch_steps):
        self.updates_per_step = float(train_ratio) / int(batch_steps)
        if not math.isfinite(self.updates_per_step) or self.updates_per_step <= 0:
            raise ValueError('train_ratio must be finite and positive')
        self.credit = 0.0

    def step(self):
        self.credit += self.updates_per_step
        count = math.floor(self.credit + 1e-12)
        self.credit -= count
        return count


def resolve_train_ratio(train_ratio, train_every, batch_size, batch_length):
    batch_steps = int(batch_size) * int(batch_length)
    if train_ratio is not None and train_every is not None:
        raise ValueError('use --train-ratio or legacy --train-every, not both')
    if train_every is not None:
        if train_every <= 0:
            raise ValueError('train_every must be positive')
        return batch_steps / int(train_every), 'legacy_train_every'
    # The former defaults (batch 8 x length 32, train every 4) replayed 64
    # transitions per environment transition. Keep that calibration explicit.
    return (64.0 if train_ratio is None else float(train_ratio)), 'train_ratio'


def observed_prefill_actions(observation, seed, step):
    """Choose diverse legal plans while ensuring rare observed skills enter replay."""
    import numpy as np
    semantic = 'candidate_valid' in observation
    valid = np.asarray(observation['candidate_valid'] if semantic else observation['candidatevalid']) > .5
    batch, plans = valid.shape
    if semantic:
        from graph_scorer.c3.planning.candidate_semantics import SKILLS
        skills = np.asarray(observation['candidate_semantics'])[..., :len(SKILLS)]
        skill_id = skills.argmax(-1)
        present = skills.sum(-1) > .5
        interaction = np.isin(skill_id, [SKILLS.index(s) for s in ('OPEN', 'CLOSE', 'PRESS', 'PICK', 'PLACE')]) & present
        nonhold = (skill_id != SKILLS.index('HOLD')) & present
    else:
        candidates = np.asarray(observation['candidates'], np.float32).reshape(batch, plans, 3, -1)
        skills = candidates[..., 4:12]
        skill_id = skills.argmax(-1)
        present = skills.sum(-1) > .5
        interaction = np.isin(skill_id, (2, 3, 4, 5, 6)) & present
        nonhold = (skill_id != 0) & present
    score = 100 * interaction.sum(-1) + 3 * nonhold.sum(-1)
    selected = []
    for worker in range(batch):
        choices = np.flatnonzero(valid[worker])
        if not len(choices):
            raise ValueError(f'worker {worker} has no valid plan during prefill')
        rng = np.random.default_rng([int(seed), int(step), worker])
        preferred = choices[score[worker, choices] == score[worker, choices].max()]
        # Keep broad behavior coverage while admitting the sparse facility and
        # manipulation effects often enough for the replay to contain them.
        pool = preferred if score[worker, preferred[0]] > 0 and rng.random() < .75 else choices
        selected.append(rng.choice(pool))
    return np.asarray(selected, np.int32)


def validate_episode_horizon(spec, batch_length, replay_context):
    """Reject episodes that can never produce one replay training sequence."""
    if spec.get('qualification') != 'habitat_observed_exploration':
        return
    segments = int(spec.get('kwargs', {}).get('episode_segments', 0))
    available = segments + 1  # reset observation plus one row per decision segment
    required = int(batch_length) + int(replay_context)
    if available < required:
        raise ValueError(
            f'episode_segments={segments} yields only {available} replay rows, '
            f'but batch_length + replay_context requires {required}')


def validate_replay_budget(steps, envs, batch_size, replay_length, prefill_steps):
    """Ensure the requested run can reach this runner's replay warmup gate."""
    rows_per_worker = int(steps) // int(envs)
    possible_items = int(envs) * max(0, rows_per_worker - int(replay_length) + 1)
    required_items = int(batch_size) * int(replay_length)
    if int(steps) < int(prefill_steps):
        raise ValueError(
            f'steps={steps} cannot reach prefill_steps={prefill_steps}')
    if possible_items < required_items:
        raise ValueError(
            f'steps={steps} across {envs} workers can create at most '
            f'{possible_items} replay items, but training warmup requires '
            f'{required_items}; increase steps')
    return required_items


def validate_training_progress(report, min_new_updates):
    """Make Slurm dependencies fail closed when collection never trains."""
    minimum = int(min_new_updates)
    if int(report.get('new_updates', 0)) < minimum:
        raise RuntimeError(
            f'Dreamer learner made {report.get("new_updates", 0)} new updates; '
            f'at least {minimum} required')
    if minimum and not float(report.get('gnn_parameter_update_l2', 0.0)) > 0.0:
        raise RuntimeError('Dreamer learner did not update the observation encoder')
    teacher = report.get('teacher_bc', {})
    scale = float(teacher.get('scale', 0.0))
    if scale > 0.0:
        audited = int(teacher.get('audited_updates', 0))
        new_updates = int(report.get('new_updates', 0))
        if not audited:
            raise RuntimeError(
                'teacher BC was enabled but no completed update exposed BC metrics')
        # The pinned JAX wrapper returns metrics asynchronously, so at most the
        # final update can still be in flight when the driver stops.
        if audited < max(1, new_updates - 1):
            raise RuntimeError(
                f'teacher BC audited only {audited}/{new_updates} new updates')
        active = teacher.get('semantic_audit')
        if active and active['active_updates'] and not active['active_teacher_rows']:
            raise RuntimeError('no retained teacher rows while semantic BC had positive weight')
        minimum_rows = int(teacher.get('min_teacher_rows_per_update', 0))
        total = float(teacher.get('total_teacher_rows', 0.0))
        required = minimum_rows * audited
        if total < required:
            raise RuntimeError(
                f'teacher BC sampled {total:g} teacher rows across {audited} '
                f'audited updates; at least {required} required')


def resolve_teacher_controls(sampling, scale, minimum=0, fraction=.5, *, actor_type='legacy_actor',
                             semantic_teacher_schema=''):
    """Sampling controls the selector; BC controls only the auxiliary loss.

    None preserves the legacy CLI's BC-implies-sampling behavior. Explicit
    booleans support all four combinations, including uniform-sampled BC.
    """
    if sampling is not None and not isinstance(sampling, bool):
        raise ValueError('teacher_sampling_enabled must be a boolean')
    enabled = scale > 0 if sampling is None else sampling
    validate_teacher_bc_options(scale, minimum, fraction, sampling=enabled)
    if actor_type == 'semantic_set' and (enabled or scale > 0) and semantic_teacher_schema!='c3_semantic_teacher_replay_v1':
        raise ValueError('semantic_set requires a versioned semantic teacher Replay importer; legacy teacher Replay is unsupported')
    return dict(sampling_enabled=enabled, bc_enabled=scale > 0,
                requires_teacher_schema=enabled or scale > 0)


def teacher_mask_required(replay, required):
    """Keep the persisted Replay schema even after both controls turn off."""
    present = [bool('teacher_mask' in _chunk_keys(chunk)) for chunk in replay.chunks.values()
               if _chunk_keys(chunk) and chunk.length]
    if any(present):
        import numpy as np
        for chunk in replay.chunks.values():
            if _chunk_keys(chunk) and chunk.length and 'teacher_mask' in _chunk_keys(chunk):
                if _chunk_schema(chunk)['teacher_mask'] != (np.bool_, ()):
                    raise RuntimeError('Replay teacher_mask must be one scalar bool per transition')
    if any(present) and not all(present):
        raise RuntimeError('restored Replay mixes chunks with and without teacher_mask')
    return bool(required or any(present))


def configure_teacher_replay(replay, controls, fraction, context, seed):
    audit = validate_teacher_replay_schema(replay, controls['requires_teacher_schema'])
    preserve_mask = teacher_mask_required(replay, controls['requires_teacher_schema'])
    sampler = (install_teacher_sequence_selector(replay, fraction, context, seed)
               if controls['sampling_enabled'] else None)
    return audit, preserve_mask, sampler


def validate_teacher_bc_options(
        scale, min_teacher_rows_per_update, teacher_sample_fraction=0.5, *, sampling=None):
    """Keep an enabled BC run from silently degrading to ordinary Dreamer."""
    scale = float(scale)
    minimum = int(min_teacher_rows_per_update)
    teacher_sample_fraction = float(teacher_sample_fraction)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError('teacher BC scale must be finite and nonnegative')
    if minimum < 0:
        raise ValueError('minimum teacher rows per update must be nonnegative')
    if (not math.isfinite(teacher_sample_fraction)
            or not 0.0 <= teacher_sample_fraction <= 1.0):
        raise ValueError('teacher sample fraction must be in [0, 1]')
    if scale > 0.0 and scale < MIN_EFFECTIVE_TEACHER_BC_SCALE:
        raise ValueError(
            'positive teacher BC scale is below the effective minimum '
            f'{MIN_EFFECTIVE_TEACHER_BC_SCALE:g}; use 0 for audit-disabled '
            'runs or a real BC weight for teacher training')
    if scale > 0.0 and minimum < 1:
        raise ValueError(
            'positive teacher BC scale requires at least one teacher row per update')
    if (scale > 0.0 if sampling is None else sampling) and teacher_sample_fraction <= 0.0:
        raise ValueError(
            'positive teacher BC scale requires a positive teacher sample fraction')
    if scale == 0.0 and minimum:
        raise ValueError(
            'minimum teacher rows per update requires positive teacher BC scale')


def validate_teacher_replay_schema(replay, enabled):
    """Audit restored chunks before an enabled BC learner starts updating."""
    if not enabled:
        return dict(chunks=0, rows=0, teacher_rows=0,
                    teacher_actionable_rows=0,
                    teacher_terminal_or_padding_rows=0)
    import numpy as np
    chunks = rows = teacher_rows = teacher_actionable = teacher_terminal = 0
    for chunk in replay.chunks.values():
        if not _chunk_keys(chunk) or not chunk.length:
            continue
        chunks += 1
        rows += int(chunk.length)
        if 'teacher_mask' not in _chunk_keys(chunk):
            raise RuntimeError(
                'teacher BC is enabled but restored Replay has a chunk without '
                'teacher_mask; rebuild the Replay from source data')
        schema = _chunk_schema(chunk)
        if schema['teacher_mask'] != (np.bool_, ()):
            raise RuntimeError(
                'Replay teacher_mask must be one scalar bool per transition')
        valid_key = 'candidate_valid' if 'candidate_valid' in schema else 'candidatevalid'
        required = ('is_last', 'plan', valid_key)
        missing = [key for key in required if key not in schema]
        if missing:
            raise RuntimeError(
                f'teacher Replay chunk is missing alignment fields: {missing}')
        if schema['is_last'][1] or schema['plan'][1]:
            raise RuntimeError(
                'teacher Replay boundary flags and plans must be scalar per row')
        if len(schema[valid_key][1]) != 1:
            raise RuntimeError(
                'teacher Replay candidatevalid must be one plan mask per row')
        for start in range(0, chunk.length, 16):
            flags = _chunk_slice(chunk, start, min(16, chunk.length - start),
                                 ['teacher_mask', 'is_last'])
            mask = flags['teacher_mask']
            terminal = flags['is_last'].astype(bool)
            actionable = np.flatnonzero(mask & ~terminal)
            for offset in actionable:
                row = _chunk_slice(chunk, start + offset, 1, ['plan', valid_key])
                slot = int(row['plan'][0])
                valid = row[valid_key][0]
                if not (0 <= slot < len(valid) and valid[slot] > .5):
                    raise RuntimeError(
                        'teacher Replay contains an out-of-range, illegal, or '
                        'misaligned teacher action')
            teacher_rows += int(mask.sum())
            teacher_actionable += len(actionable)
            teacher_terminal += int((mask & terminal).sum())
    if not teacher_actionable:
        raise RuntimeError(
            'teacher BC is enabled but restored Replay contains no actionable '
            'teacher rows')
    return dict(chunks=chunks, rows=rows, teacher_rows=teacher_rows,
                teacher_actionable_rows=teacher_actionable,
                teacher_terminal_or_padding_rows=teacher_terminal)


def validate_teacher_training_batch(batch, enabled):
    """Give a direct error instead of an opaque compiled-agent key mismatch."""
    if enabled and 'teacher_mask' not in batch:
        raise RuntimeError(
            'teacher BC is enabled but sampled Replay batch has no teacher_mask')


class DecisionDataGuard:
    """Catch unavailable actions, independently of the actor choosing HOLD."""
    def __init__(self, limit=20):
        self.limit = int(limit)
        self.streaks = {}
        self.maximum = 0

    def check(self, row, worker):
        import numpy as np
        if bool(row['is_first']) or bool(row['is_last']):
            self.streaks[worker] = 0
            return
        semantic = 'candidate_valid' in row
        valid = np.asarray(row['candidate_valid'] if semantic else row['candidatevalid']) > .5
        if not valid.any():
            raise RuntimeError(f'worker {worker}: no legal joint plan')
        if semantic:
            from graph_scorer.c3.planning.candidate_semantics import SKILLS
            skills = np.asarray(row['candidate_semantics'])[valid, :, :len(SKILLS)]
            hold_index = SKILLS.index('HOLD')
        else:
            candidates = np.asarray(row['candidates']).reshape(len(valid),3,-1)
            skills = candidates[valid,:,4:12]
            hold_index = 0
        active = skills.sum(-1) > .5
        only_hold = bool(np.all((skills.argmax(-1)==hold_index) | ~active))
        self.streaks[worker] = self.streaks.get(worker,0)+1 if only_hold else 0
        self.maximum = max(self.maximum,self.streaks[worker])
        if self.streaks[worker] >= self.limit:
            raise RuntimeError(f'worker {worker}: unfinished task has only HOLD for '
                               f'{self.streaks[worker]} consecutive menus; audit environment data')


def validate_training_metrics(metrics, teacher_bc_scale=0.0):
    """Fail immediately when an update leaves the sampled policy support."""
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise FloatingPointError('nonfinite Dreamer training metric')
    policy_loss = abs(float(metrics.get('loss/policy', 0.0)))
    if policy_loss > 1e6:
        raise FloatingPointError(
            f'Dreamer policy loss exceeded stability limit: {policy_loss}')
    invalid_rate = float(metrics.get('imag/invalid_action_rate', 0.0))
    if invalid_rate != 0.0:
        raise FloatingPointError(
            f'imagined action escaped its sampling mask: {invalid_rate}, '
            f'empty_sampling_mask_rate={metrics.get("imag/empty_sampling_mask_rate")}, '
            f'mask_disagreement_rate={metrics.get("imag/mask_disagreement_rate")}, '
            f'recomputed_rejection_rate={metrics.get("imag/recomputed_rejection_rate")}')
    if float(teacher_bc_scale) > 0.0 and metrics:
        required = ('bc/loss', 'bc/teacher_count', 'bc/accuracy',
                    'bc/valid_teacher_fraction')
        missing = [key for key in required if key not in metrics]
        if missing:
            raise RuntimeError(
                f'teacher BC metrics missing from learner update: {missing}')
        if float(metrics['bc/teacher_count']) < 0.0:
            raise FloatingPointError('teacher BC row count cannot be negative')
        if float(metrics['bc/loss']) < 0.0:
            raise FloatingPointError('teacher BC loss cannot be negative')
        probability_tolerance = 1e-6
        for key in ('bc/accuracy', 'bc/valid_teacher_fraction'):
            value = float(metrics[key])
            # Reductions are emitted as float32. A mathematically exact ratio
            # can therefore land a few ULPs outside [0, 1] (for example,
            # 1.000000119). Keep rejecting real contract violations while
            # accepting that harmless representation error.
            if not (-probability_tolerance <= value
                    <= 1.0 + probability_tolerance):
                raise FloatingPointError(f'{key} must be in [0, 1]: {value}')
        if (float(metrics['bc/teacher_count']) > 0.0
                and float(metrics['bc/valid_teacher_fraction']) < 1.0 - 1e-6):
            raise RuntimeError(
                'teacher Replay contains an out-of-range, illegal, or '
                'misaligned teacher action')


def audit_trajectory_diversity(worker_specs, segment_limit=10, atol=1e-5):
    """Reject duplicated first decision-segment trajectories across workers."""
    import numpy as np
    def summarize(points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            raise ValueError('trajectory receipt contains no points')
        path_length = (np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                       if len(points) > 1 else 0.0)
        # Habitat can emit a different number of repeated physics samples for
        # otherwise comparable segments. Fixed-size geometry keeps the audit
        # meaningful instead of silently skipping every unequal-shape pair.
        return np.concatenate((points[0], points[-1], [path_length]))
    tracks = []
    for spec in worker_specs:
        path = Path(spec['kwargs']['output']) / 'execution_receipts.jsonl'
        if not path.is_file():
            raise FileNotFoundError(f'trajectory audit receipt missing: {path}')
        segments = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row['episode_id'], int(row['physics_tick_begin']))
            segments.setdefault(key, {})[row['robot_id']] = row['points_xyz']
            if len(segments) >= segment_limit and all(len(x) >= 3 for x in segments.values()):
                break
        values = []
        for robots in list(segments.values())[:segment_limit]:
            if len(robots) >= 3:
                values.append(np.concatenate(
                    [summarize(robots[name]) for name in sorted(robots)]))
        if not values:
            raise ValueError(f'trajectory audit found no complete three-robot segment: {path}')
        tracks.append(values)
    comparisons, duplicates, minimum_rms = 0, [], None
    for left in range(len(tracks)):
        for right in range(left + 1, len(tracks)):
            common = min(len(tracks[left]), len(tracks[right]), segment_limit)
            for segment in range(common):
                a, b = tracks[left][segment], tracks[right][segment]
                comparisons += 1
                rms = float(np.sqrt(np.mean(np.square(a - b))))
                minimum_rms = rms if minimum_rms is None else min(minimum_rms, rms)
                if np.allclose(a, b, rtol=0.0, atol=atol):
                    duplicates.append(dict(left=left, right=right, segment=segment, rms=rms))
    if duplicates:
        raise RuntimeError(f'duplicate worker trajectories detected: {duplicates[:3]}')
    if len(tracks) > 1 and not comparisons:
        raise RuntimeError('worker trajectory diversity audit made no comparisons')
    return dict(passed=True, workers=len(tracks), first_segments=segment_limit,
                comparisons=comparisons, minimum_pair_rms=minimum_rms,
                tolerance=atol)


def parameter_devices(agent, expected):
    devices = {device for value in agent.params.values() for device in value.devices()}
    if not devices or any(device.platform != expected for device in devices):
        raise RuntimeError(f'learner parameters must reside on {expected}: {devices}')
    return [dict(id=d.id, platform=d.platform, kind=d.device_kind)
            for d in sorted(devices, key=lambda d: d.id)]


def same_spaces(left, right):
    # elements 3.19.1 Space.__eq__ returns a tuple; do not use dict equality.
    import numpy as np
    return left.keys() == right.keys() and all(
        left[k].dtype == right[k].dtype and left[k].shape == right[k].shape
        and np.array_equal(left[k].low, right[k].low)
        and np.array_equal(left[k].high, right[k].high) for k in left)


def replay_callback(replay, workers, logdir, *, qualification, preserve_teacher_mask, partial_bc=False):
    """Use actual reset evidence only for qualified physical workers."""
    import numpy as np
    from c3_training_provenance import add_replay_row
    if qualification not in ('habitat_observed_exploration', 'contract_test_only'):
        raise ValueError('unknown replay worker qualification')
    def add_replay(row, worker):
        if preserve_teacher_mask:
            row = dict(row, teacher_mask=np.bool_(False))
        if partial_bc:
            row = dict(row, bc_local_success=np.zeros(3,bool))
        if qualification == 'contract_test_only':
            replay.add(row, worker)
            return
        metadata = dict(workers[worker].worker_info)
        metadata.update(metadata.get('scene_assignment') or {})
        # Actual physical positions override any requested assignment pose.
        metadata.update({key:workers[worker].worker_info.get(key)
                         for key in ('spawn_center_xyz', 'robot_spawns_xyz')})
        add_replay_row(replay, row, worker, run=logdir, reset=metadata)
    return add_replay


def apply_d1_worker_profile(args, spec):
    # Apply the same physical executor in both arms. Graph never receives
    # the NSR agent options, teacher samples or condition features.
    final = getattr(args, 'dev_d1_final', False)
    repair = getattr(args, 'dev_d1_repair', False)
    if not (final or repair):
        return
    from c3_d1_repair import WORKER_OPTIONS
    kwargs = spec['kwargs']
    if kwargs.get('nsr_stress_protocol') or args.steps != (10000 if final else 2000):
        raise ValueError('D1 executor requires the 2k short or 10k final Dev budget')
    if final and (args.compute_dtype != 'float32' or args.platform != 'cuda'
                  or args.actor_type != 'semantic_set' or args.action_input != 'semantic_action_v2'
                  or args.environment_seed != args.seed or args.slot_id_ablation
                  or args.frozen_holdout or args.envs != 2):
        raise ValueError('invalid D1-Final training protocol')
    if repair:
        if not (args.nsr_policy_transition and args.nsr_enabled and args.nsr_kb_enabled
                and args.teacher_bc_guarded and args.teacher_bc_partial
                and args.teacher_bc_filter_enabled and args.teacher_dataset
                and not args.teacher_bc_receipts):
            raise ValueError('D1 repair requires guarded partial BC')
    elif (args.nsr_enabled or args.nsr_kb_enabled or kwargs.get('nsr_enabled')
          or kwargs.get('kb_enabled') or args.teacher_dataset or args.teacher_bc_scale
          or args.teacher_sampling_enabled or args.teacher_bc_partial):
        raise ValueError('D1-Final Graph requires a teacher-free graph worker')
    kwargs.update(WORKER_OPTIONS)


def train(args):
    # Configure before importing JAX or any upstream module. CUDA cannot silently
    # fall back to CPU, and leave GPU memory available for Habitat renderers.
    if args.nondeterministic_gpu and args.platform != 'cuda':
        raise ValueError('--nondeterministic-gpu requires --platform cuda')
    os.environ['JAX_PLATFORMS'] = 'cuda' if args.platform == 'cuda' else 'cpu'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    spec = json.loads(Path(args.worker_spec).read_text())
    if getattr(args, 'environment_seed', None) is not None:
        spec.setdefault('kwargs', {})['seed'] = args.environment_seed
    logdir = Path(args.logdir).resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    from c3_training_provenance import freeze_worker_spec
    datasets = getattr(args, 'teacher_dataset', ())
    semantic_set = getattr(args, 'actor_type', 'legacy_actor') == 'semantic_set'
    nsr_enabled = bool(getattr(args,'nsr_enabled',False))
    kb_enabled=bool(getattr(args,'nsr_kb_enabled',False))
    feasibility_mode=getattr(args,'feasibility_mode','nsr')
    if feasibility_mode!='nsr' and (not nsr_enabled or kb_enabled or spec.get('kwargs',{}).get('kb_enabled')):
        raise ValueError('ablation requires NSR ABI with KB off')
    if kb_enabled and not nsr_enabled: raise ValueError('KB requires --nsr-enabled')
    lambda_res=float(getattr(args,'nsr_lambda_res',1.))
    if not math.isfinite(lambda_res) or lambda_res<0: raise ValueError('invalid NSR residual scale')
    if nsr_enabled and (not semantic_set or args.action_input != 'semantic_action_v2' or args.slot_id_ablation):
        raise ValueError('NSR requires semantic_set + semantic_action_v2 without slot IDs')
    if args.slot_id_ablation and (not semantic_set or args.action_input != 'semantic_action_v2'):
        raise ValueError('slot_id_ablation requires semantic_set + semantic_action_v2')
    if semantic_set:
        if args.semantic_action_units < 1:
            raise ValueError('semantic_action_units must be positive')
        if not math.isfinite(args.candidate_td_scale) or args.candidate_td_scale < 0:
            raise ValueError('candidate_td_scale must be finite and nonnegative')
        spec['kwargs'] = dict(spec.get('kwargs', {}), candidate_abi='semantic_v2')
    semantic_train_pool=None
    semantic_teacher_schema=''
    if semantic_set and (datasets or args.teacher_bc_scale>0 or getattr(args,'teacher_sampling_enabled',False)):
        from c3_semantic_teacher import validate_train_pool,SEMANTIC_TEACHER_SCHEMA
        if not nsr_enabled or not getattr(args,'semantic_teacher_train_pool',None):
            raise ValueError('semantic teachers require NSR and --semantic-teacher-train-pool')
        semantic_train_pool=validate_train_pool(json.loads(Path(args.semantic_teacher_train_pool).read_text()),spec)
        semantic_teacher_schema=SEMANTIC_TEACHER_SCHEMA
    if nsr_enabled:
        spec['kwargs'] = dict(spec.get('kwargs',{}),nsr_enabled=True,nsr_entity_capacity=128)
        if kb_enabled: spec['kwargs']['kb_enabled']=True
    transition = getattr(args, 'nsr_policy_transition', False)
    repair = getattr(args,'dev_d1_repair',False)
    apply_d1_worker_profile(args, spec)
    if getattr(args, 'registered_h3', False):
        # Use the existing D1 agent options only. The registered worker must
        # already have the signed settings; never rewrite an independent spec.
        from c3_d1_repair import WORKER_OPTIONS
        if (repair or getattr(args,'dev_d1_final',False) or args.compute_dtype != 'float32'
                or any(spec['kwargs'].get(k)!=v for k,v in WORKER_OPTIONS.items())
                or not (transition and nsr_enabled and kb_enabled and args.teacher_bc_partial
                        and args.teacher_bc_guarded and args.nsr_rerank_enabled
                        and args.nsr_plan_horizon == 3 and args.imag_fallback_topk == 8)):
            raise ValueError('registered H3 training profile mismatch')
    route_counts = None
    if getattr(args, 'nsr_route_counts', None):
        if not transition:
            raise ValueError('--nsr-route-counts requires --nsr-policy-transition')
        from c3_route_calibration import validate_counts
        payload = json.loads(Path(args.nsr_route_counts).read_text(encoding='utf-8-sig'))
        route_counts = validate_counts(payload).reshape(-1).tolist()
        retry_scale = float(payload.get('open_retry_scale', 1.))
        if not 0 <= retry_scale <= 1:
            raise ValueError('invalid OPEN retry scale')
    if transition and (not nsr_enabled or feasibility_mode != 'nsr'):
        raise ValueError('--nsr-policy-transition requires NSR feasibility mode')
    if getattr(args, 'condition_effect_targets', False):
        spec.setdefault('kwargs', {})['condition_effect_targets'] = True
        spec['kwargs']['condition_shape'] = (
            int(args.condition_entities), 4, 10, 3)
    spec = freeze_worker_spec(args.worker_spec, logdir, resolved=spec)
    if spec.get('qualification') not in ('habitat_observed_exploration', 'contract_test_only'):
        raise ValueError('worker spec must explicitly identify its qualification')
    if spec['qualification'] == 'contract_test_only' and not args.allow_contract_test:
        raise ValueError('test fixture is not a Habitat experiment; pass --allow-contract-test explicitly')
    frozen_holdout = (verify_frozen_holdout(
        args.frozen_holdout, args.seed, logdir, spec,
        required_scope=args.independence_scope)
        if args.frozen_holdout else None)
    if getattr(args, 'holdout_audit_only', False):
        if frozen_holdout is None:
            raise ValueError('--holdout-audit-only requires --frozen-holdout')
        # Only skip ABI comparison. Keep the v2 independence and seed checks above.
        frozen_holdout['use'] = 'exclusion_audit_only'
    upstream = verify_upstream(args.upstream)
    sys.path.insert(0, str(upstream))
    import elements
    import embodied
    import numpy as np
    import portal
    from ruamel.yaml import YAML
    from c3_dreamerv3_graph_agent import create_graph_agent as Agent
    from c3_dreamerv3_parallel import ParallelHabitatDriver
    from graph_scorer.c3.world_model.agentic_skills import (
        GLOBAL_SKILL_ORDER, ROBOT_PROFILES)
    from dreamerv3.main import make_replay, make_stream

    ensure_menu_contract(logdir)
    from c3_training_provenance import ensure_lineage, import_scratch_teachers
    resuming = (logdir / 'ckpt' / 'latest').exists()
    ensure_lineage(logdir, datasets)
    configs = YAML(typ='safe').load((upstream / 'dreamerv3/configs.yaml').read_text())
    teacher_controls = resolve_teacher_controls(
        getattr(args, "teacher_sampling_enabled", None), args.teacher_bc_scale,
        args.min_teacher_rows_per_update, args.teacher_sample_fraction,
        actor_type=getattr(args, "actor_type", "legacy_actor"),semantic_teacher_schema=semantic_teacher_schema)
    teacher_bc_enabled = teacher_controls["bc_enabled"]
    teacher_sampling_enabled = teacher_controls["sampling_enabled"]
    train_ratio, ratio_source = resolve_train_ratio(
        args.train_ratio, args.train_every, args.batch_size, args.batch_length)
    batch_steps = args.batch_size * args.batch_length
    target_updates_per_env_step = train_ratio / batch_steps
    config = elements.Config(configs['defaults']).update(configs[args.size])
    # Profiler is an Agent option with an upstream dataclass default but is not
    # present in configs.yaml, whose immutable update() rejects unknown keys.
    # Materialize it before applying the rest of the run overrides.
    nested_config = dict(config)
    nested_config['teacher_sampling_enabled'] = teacher_sampling_enabled
    nested_config['jax'] = dict(config.jax)
    nested_config['jax']['profiler'] = False
    if semantic_set:
        nested_config['agent'] = dict(config.agent, actor_type='semantic_set',
                                      teacher_bc_scale=args.teacher_bc_scale,
                                      candidate_td_scale=args.candidate_td_scale,
                                      action_input=args.action_input,
                                      slot_id_ablation=args.slot_id_ablation,
                                      semantic_action_units=args.semantic_action_units)
        optional=dict(cooperation_schema=('robot_condition_critic_summary_v2' if args.nsr_critic_summary else ''),
            rerank_enabled=args.nsr_rerank_enabled,plan_horizon=args.nsr_plan_horizon,
            lightweight_decoder_units=args.lightweight_decoder_units,
            teacher_bc_anneal_updates=args.teacher_bc_anneal_updates,
            teacher_bc_final_scale=args.teacher_bc_final_scale,
            teacher_bc_soft_targets=args.teacher_bc_soft_targets,
            teacher_bc_filter_enabled=args.teacher_bc_filter_enabled,
            nsr_recover_uncertain=getattr(args,'nsr_recover_uncertain',False),
            teacher_bc_receipts=getattr(args,'teacher_bc_receipts',False),
            teacher_bc_filter_margin=args.teacher_bc_filter_margin,
            teacher_bc_filter_warmup_updates=getattr(args,'teacher_bc_filter_warmup_updates',0),
            teacher_bc_guarded=getattr(args,'teacher_bc_guarded',False),
            teacher_bc_partial=getattr(args,'teacher_bc_partial',False))
        for key,default in (('graph_decoder_rank',0),('plan_tau',.5),('plan_risk_weight',1.),('failure_gain',0.),
                            ('teacher_bc_interaction_weight',1.),('plan_score_mode','conjunction'),
                            ('imag_fallback_topk',0)):
            value=getattr(args,key,default)
            if value!=default:
                nested_config['agent'][key]=value
        if repair or getattr(args,'registered_h3',False):
            from c3_d1_repair import AGENT_OPTIONS
            optional.update(AGENT_OPTIONS)
        # Absent defaults preserve existing disabled checkpoint/config identity.
        nested_config['agent'].update({k:v for k,v in optional.items() if v})
        if nsr_enabled:
            nested_config['agent']['nsr_schema']='c3_condition_effect_single_control_v1'
            if route_counts is not None:
                nested_config['agent'].update(nsr_route_counts=route_counts, nsr_open_retry_scale=retry_scale)
            if transition:
                nested_config['agent'].update(nsr_transition=True, nsr_policy_transition=True,
                                              nsr_task_carry='hold_move', nsr_spatial_carry='all_hold')
            if feasibility_mode!='nsr': nested_config['agent']['feasibility_mode']=feasibility_mode
            if kb_enabled:
                nested_config['agent'].update(kb_schema='c3_empirical_execution_v1',lambda_res=lambda_res)
    nested_config['agent'] = dict(nested_config.get('agent', config.agent))
    nested_config['agent']['teacher_bc_scale'] = args.teacher_bc_scale
    if getattr(args, 'opt_warmup', None) is not None:
        if args.opt_warmup < 0:
            raise ValueError('opt_warmup must be nonnegative')
        opt_cfg = dict(nested_config['agent'].get('opt', config.agent.opt))
        opt_cfg['warmup'] = int(args.opt_warmup)
        nested_config['agent']['opt'] = opt_cfg
    if args.nondeterministic_gpu:
        # XLA otherwise lowers graph scatter-add to hundreds of thousands of
        # serialized GPU iterations per update. This changes reduction order;
        # keep it explicit in the saved config and experiment manifest.
        nested_config['jax']['deterministic'] = False
    if getattr(args, 'compute_dtype', None):
        nested_config['jax']['compute_dtype'] = str(args.compute_dtype)
    if args.condition_effect_probe or args.condition_effect_targets:
        agent_cfg = dict(nested_config.get('agent', config.agent))
        agent_cfg['condition_effect_probe'] = True
        agent_cfg['condition_effect_scale'] = float(args.condition_effect_scale)
        agent_cfg['condition_delta_scale'] = float(args.condition_delta_scale)
        agent_cfg['condition_candidate_mask'] = bool(
            args.condition_candidate_mask)
        agent_cfg['condition_candidate_threshold'] = float(
            args.condition_candidate_threshold)
        nested_config['agent'] = agent_cfg
    if args.condition_candidate_mask:
        if not semantic_set:
            raise ValueError(
                'condition candidate masking requires actor_type=semantic_set')
        if not (args.condition_effect_probe or args.condition_effect_targets):
            raise ValueError(
                'condition candidate masking requires probe or target mode')
        if args.condition_effect_scale <= 0 and args.condition_delta_scale <= 0:
            raise ValueError(
                'condition candidate masking requires a non-zero head scale')
    if ((args.condition_effect_scale > 0 or args.condition_delta_scale > 0)
            and not (args.condition_effect_probe
                     or args.condition_effect_targets)):
        raise ValueError(
            'condition-effect scales require probe or target mode')
    if (not math.isfinite(args.condition_effect_scale)
            or args.condition_effect_scale < 0
            or not math.isfinite(args.condition_delta_scale)
            or args.condition_delta_scale < 0):
        raise ValueError(
            'condition-effect scales must be finite non-negative')
    config = elements.Config(nested_config)
    config = config.update(logdir=str(logdir), batch_size=args.batch_size,
        batch_length=args.batch_length, report_length=args.batch_length,
        **{'replay.size': args.replay_size, 'replay.chunksize': 64,
           'replay.compression': args.replay_compression,
           'replay.migrate_legacy': args.replay_migrate_legacy,
           'jax.platform': args.platform, 'jax.prealloc': False,
           # The pinned upstream enables a 20-update CUPTI trace at update 100
           # by default. On the HPC CUDA stack this floods the log, stalls the
           # learner, and can terminate the process with SIGSEGV. Profiling is
           # diagnostic instrumentation and must stay off in formal training.
           'jax.profiler': False,
           'jax.compute_dtype': (args.compute_dtype if getattr(args, 'compute_dtype', None) else ('float32' if args.platform == 'cpu' else 'bfloat16')),
           'run.envs': args.envs, 'run.train_ratio': train_ratio,
           'agent.imag_length': args.imag_length,
           'agent.imag_last': args.imag_last, 'seed': args.seed})
    if args.steps >= 100000 and frozen_holdout is None:
        print(
            'Warning: continuing a 100k run without a frozen holdout; '
            'formal holdout evaluation remains unavailable.',
            file=sys.stderr)
    validate_episode_horizon(spec, config.batch_length, config.replay_context)
    replay_length = int(config.batch_length) + int(config.replay_context)
    required_replay_items = validate_replay_budget(
        args.steps, args.envs, config.batch_size, replay_length, args.prefill_steps)
    specs = worker_specs(spec, args.envs, args.worker_gpus,
                         args.worker_gpu_offset,
                         output_root=logdir / 'habitat_workers')
    scheduled_scene_ids = [scene_id for item in specs
                           for scene_id in item.get('scene_schedule_ids',())]
    semantic_defaults = dict(semantic_miss_probability=.15,
        semantic_position_std_m=.08,semantic_confidence_mean=.85,
        semantic_confidence_std=.08,semantic_max_delay_segments=2,
        semantic_stale_after_segments=8)
    semantic_noise = {name:spec.get('kwargs',{}).get(name,value)
                      for name,value in semantic_defaults.items()}
    from graph_scorer.c3.planning.action_space import MENU_CONTRACT_VERSION
    manifest = dict(menu_contract_version=MENU_CONTRACT_VERSION, upstream_commit=UPSTREAM_COMMIT,
                    runtime_lock_sha256=RUNTIME_LOCK_SHA256,
                    encoder='heterograph_with_observed_candidate_context',
                    decoder='bernoulli_masks_with_active_node_reconstruction',
                    action='joint_plan_identity_and_physical_semantics',
                    global_skill_order=[skill.value for skill in GLOBAL_SKILL_ORDER],
                    robot_skill_support={name:[skill.value for skill in GLOBAL_SKILL_ORDER
                                               if skill in profile['supports']]
                                         for name,profile in ROBOT_PROFILES.items()},
                    worker_spec=spec, size=args.size, seed=args.seed,
                    workers=specs, num_envs=args.envs, worker_threads=args.worker_threads,
                    worker_gpus=args.worker_gpus,
                    worker_gpu_offset=args.worker_gpu_offset,
                    train_ratio=train_ratio, train_ratio_source=ratio_source,
                    batch_steps=batch_steps,
                    target_updates_per_env_step=target_updates_per_env_step,
                    imag_length=args.imag_length,
                    imag_last=args.imag_last,
                    platform=args.platform,
                    jax_profiler=False,
                    checkpoint_every_env_steps=args.save_every,
                    training_environment_steps=args.steps,
                    prefill_steps=args.prefill_steps,
                    min_new_updates=args.min_new_updates,
                    replay_length=replay_length,
                    replay_storage=dict(compression=args.replay_compression,
                        version=1, level=1 if args.replay_compression=='zlib1' else 0,
                        unit='record_field', hot_keys=['stepid'], disk='ordinary_npz_v1',
                        capacity=args.replay_size, chunksize=64,
                        migrate_legacy=args.replay_migrate_legacy),
                    required_replay_items=required_replay_items,
                    scene_curriculum=dict(total=len(scheduled_scene_ids),
                        unique=len(set(scheduled_scene_ids)),ids=scheduled_scene_ids,
                        assignment='round_robin_episode_rotation'),
                    semantic_observation=dict(
                        source='c3_noisy_simulator_semantics',
                        direct_annotation_pose_exposed=False,parameters=semantic_noise),
                    action_proposal=dict(
                        max_atoms_per_robot=int(spec.get('kwargs',{}).get(
                            'max_atoms_per_robot',8)),
                        frontier_min_cluster_size=int(spec.get('kwargs',{}).get(
                            'frontier_min_cluster_size',2)),
                        rgbd_pixel_stride=int(spec.get('kwargs',{}).get(
                            'rgbd_pixel_stride',4)),
                        priority='interaction_coverage_then_bounded_atomic_treatment_then_target_diversity_then_actual_route_distance',
                        hard_legality_authority='PlanningSnapshot',
                        frontier_endpoint_observation='face_patch_and_four_rgbd_views_3p6_seconds',
                        frontier_approach_tolerance_m=.6,
                        body_clearance='body_radius_minus_baked_navmesh_radius',
                        macro_route_progress='continue_after_executed_prefix',
                        search_spawn='target_floor_and_island_off_target',
                        exploration_spawn='largest_navmesh_island_body_safe'),
                    scope='upstream RSSM + imagination + actor critic; no Q8 scalarizer',
                    reward='dimensionless_clipped_components',
                    coverage='shared_navmesh_support_and_each_floor_threshold',
                    max_unfinished_all_hold_menus=20,
                    temporal_discount='per decision segment, not per physical second')
    manifest['teacher_bc'] = dict(
            sampling_enabled=teacher_sampling_enabled,
            scale=args.teacher_bc_scale,
            min_teacher_rows_per_update=args.min_teacher_rows_per_update,
            target_sample_fraction=args.teacher_sample_fraction,
            teacher_event_sampling='uniform_nonempty_event_then_uniform_item',
            source_key='teacher_mask',
            online_rows_are_teacher=False,
            audit='cumulative_rows_per_completed_metric_update')
    if semantic_teacher_schema:
        manifest['teacher_bc'].update(schema=semantic_teacher_schema,train_pool=semantic_train_pool,
            anneal_updates=args.teacher_bc_anneal_updates,final_scale=args.teacher_bc_final_scale,
            soft_targets=args.teacher_bc_soft_targets,filter_enabled=args.teacher_bc_filter_enabled,
            filter_margin=args.teacher_bc_filter_margin,
            filter_policy='Q_teacher >= Q_actor_argmax - margin after warmup, subject to receipts',
            filter_warmup_updates=getattr(args,'teacher_bc_filter_warmup_updates',0),
            interaction_weight=getattr(args,'teacher_bc_interaction_weight',1.),
            guarded_interactions=getattr(args,'teacher_bc_guarded',False),
            receipt_gate=getattr(args,'teacher_bc_receipts',False),
            partial_bc=getattr(args,'teacher_bc_partial',False),
            denominator='valid aligned nonterminal teacher rows after optional Q filter')
    if repair:
        manifest['teacher_bc'].update(receipt_gate=True,
            filter_policy='verified joint successes only, Q filter for navigation, local success marginal on failed joints',
            interaction_loss='0.75 group NLL + 0.25 joint CE + 0.5 top-1 hinge (margin 0.2) on verified groups',
            partial_policy='mixed menus require a verified local interaction')
    if repair or getattr(args, 'dev_d1_final', False):
        from c3_d1_repair import WORKER_OPTIONS
        manifest['action_proposal'].update(dev_worker_overrides=WORKER_OPTIONS,
            recovery='post-reset admitted task atoms, single-cell frontiers after HOLD-only menus')
    manifest['frozen_holdout'] = frozen_holdout
    if args.nondeterministic_gpu:
        manifest['jax_deterministic'] = False
    manifest['prefill_behavior'] = (
        '75_percent_observed_skill_priority_then_uniform_valid_plan')
    manifest_path = logdir / 'integration.json'
    if semantic_set:
        manifest.update(encoder='state_only_graph_and_separate_candidate_set',
                        actor_type='semantic_set', candidate_abi='semantic_v2',
                        action=('semantic_joint_action_learned_encoder' if args.action_input == 'semantic_action_v2'
                                else 'legacy_slot_identity_plus_projected_semantic_v2_descriptor'),
                        action_input=args.action_input, slot_id_ablation=args.slot_id_ablation,
                        dynamics_contains_slot_id=(args.action_input == 'legacy_identity_semantic' or args.slot_id_ablation),
                        imagination_candidate_source='frozen_current_delivered_pool',
                        candidate_uncertainty='uncalibrated_one_step_TD_residual_scale')
        manifest['candidate_td_scale'] = args.candidate_td_scale
        if any(optional.values()):
            manifest['cooperation_policy']=dict(schema='nsr_cooperation_policy_v1',**optional)
        if nsr_enabled:
            manifest['imagination_candidate_source']='current_delivered_binding_robot_single_control_templates'
            from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA
            manifest['nsr']=dict(target_schema=NSR_TARGET_SCHEMA,model_schema='c3_condition_effect_single_control_v1',
                feasibility_mode=feasibility_mode,condition_schema='entity_skill_feasibility_v3',entity_capacity=128,robot_capacity=3,
                template_capacity=385,template_scope='one_active_control_plus_hold',
                condition_focal_gamma=2.,transition_weight=4.,
                reachable_scope='delivered_single_robot_path_reachability',
                joint_resource_authority='original_hard_execution_gate')
            if kb_enabled: manifest['nsr'].update(kb_schema='c3_empirical_execution_v1',lambda_res=lambda_res,
                prototype_enabled=False,kb_prior=dict(alpha0=2.,beta0=.5,decay=.95,failure_weight=1.5))
    if nsr_enabled:
        from c3_nsr_evaluation import runtime_binding
        manifest['nsr_evaluation_binding']=runtime_binding(dict(config.agent),manifest)
    write_or_verify_manifest(manifest_path, manifest)
    if (logdir / 'config.yaml').exists():
        saved_config = elements.Config.load(str(logdir / 'config.yaml'))
        # Teacher BC strength is an intentional continuation knob. Keep the
        # observation/action ABI, world-model shape, seed, and optimizer
        # contract strict while allowing this supervised auxiliary weight to
        # be tuned without creating a fresh experiment directory.
        saved_nested = dict(saved_config)
        saved_nested['teacher_sampling_enabled'] = teacher_sampling_enabled
        saved_nested['agent'] = dict(saved_config.agent, teacher_bc_scale=args.teacher_bc_scale)
        saved_config = elements.Config(saved_nested)
        if saved_config != config:
            raise ValueError('resume config differs; use a new output directory')
    config.save(str(logdir / 'config.yaml'))
    portal.setup()
    import jax
    expected = 'gpu' if args.platform == 'cuda' else 'cpu'
    devices = jax.devices(expected)
    if not devices or any(d.platform != expected for d in devices):
        raise RuntimeError(f'requested learner backend unavailable: {args.platform}')
    if (args.platform == 'cuda' and
            args.worker_gpu_offset + args.worker_gpus > len(devices)):
        raise RuntimeError(
            f'worker GPU range [{args.worker_gpu_offset}, '
            f'{args.worker_gpu_offset + args.worker_gpus}) exceeds '
            f'{len(devices)} visible devices')
    workers = []
    stream = replay = None
    replay = driver = None
    try:
        # Only launches isolated interpreters from threads; Habitat itself never
        # runs inside learner threads. Collect all futures for reliable cleanup.
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            futures = [pool.submit(WorkerEnv,args.worker_python,item,
                                  args.worker_timeout,args.worker_threads) for item in specs]
            errors = []
            for future in futures:
                try:
                    workers.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        env = workers[0]
        for worker in workers[1:]:
            if not same_spaces(worker.obs_space, env.obs_space) or not same_spaces(worker.act_space, env.act_space):
                raise ValueError('parallel workers must share observation/action spaces')
        obs_space = {k: v for k, v in env.obs_space.items() if not k.startswith('log/')}
        if semantic_set:
            from graph_scorer.c3.planning.candidate_semantics import schema_manifest
            expected_schema = schema_manifest(3, obs_space['candidate_valid'].shape[0])
            if any(worker.worker_info.get('candidate_schema') != expected_schema for worker in workers):
                raise ValueError('semantic worker schema differs from learner schema')
            schema_path = logdir / 'candidate_schema.json'
            if schema_path.exists():
                if json.loads(schema_path.read_text()) != expected_schema:
                    raise ValueError('semantic Replay/checkpoint schema mismatch; use a new output directory')
            else:
                if any(path.is_file() for name in ('replay', 'ckpt') for path in (logdir / name).rglob('*')):
                    raise ValueError('existing Replay/checkpoint lacks semantic schema provenance')
                schema_path.write_text(json.dumps(expected_schema, indent=2) + '\n')
        if nsr_enabled:
            from graph_scorer.c3.planning.feasibility_contract import schema_manifest as nsr_contract
            from graph_scorer.c3.world_model.nsr_delivered import NSR_SCHEMA
            actual_fields={k:dict(shape=list(v.shape),dtype=v.dtype.str)
                           for k,v in obs_space.items() if k.startswith('nsr_') or k in ('kb_reliability','kb_reliability_valid')}
            expected_nsr=dict(schema=NSR_SCHEMA,contract=nsr_contract(),entity_capacity=128,
                              robot_capacity=3,current_fields=actual_fields)
            if kb_enabled:
                from graph_scorer.c3.world_model.dynamic_semantic_kb import KB_INPUT_SCHEMA
                expected_nsr['schema']=KB_INPUT_SCHEMA
                extension=workers[0].worker_info['nsr_schema']['kb_extension']
                if not extension.get('kb_enabled'): raise ValueError('missing KB extension')
                expected_nsr['kb_extension']=extension
            if any(w.worker_info.get('nsr_schema') != expected_nsr for w in workers):
                raise ValueError('NSR worker schema differs from learner schema')
            nsr_path=logdir/'nsr_schema.json'
            if nsr_path.exists():
                if json.loads(nsr_path.read_text()) != expected_nsr:
                    raise ValueError('NSR Replay/checkpoint schema mismatch')
            else:
                if any(p.is_file() for name in ('replay','ckpt') for p in (logdir/name).rglob('*')):
                    raise ValueError('existing Replay/checkpoint lacks NSR schema provenance')
                nsr_path.write_text(json.dumps(expected_nsr,indent=2)+'\n')
        validate_frozen_observation_spaces(frozen_holdout,obs_space)
        act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
        agent = Agent(obs_space, act_space, elements.Config(**config.agent,
            logdir=config.logdir, seed=config.seed, jax=config.jax,
            batch_size=config.batch_size, batch_length=config.batch_length,
            replay_context=config.replay_context, report_length=config.report_length,
            replica=0, replicas=1))
        if semantic_set:
            action_contract = dict(action_input=args.action_input,
                slot_id_ablation=args.slot_id_ablation,
                semantic_action_units=args.semantic_action_units,
                descriptor_width=agent.model.context_width,
                candidate_schema_sha256=expected_schema['schema_sha256'])
            if any(optional.values()):
                action_contract['cooperation_policy']=dict(schema='nsr_cooperation_policy_v1',**optional)
            contract_path = logdir / 'action_input_schema.json'
            if contract_path.exists() and json.loads(contract_path.read_text()) != action_contract:
                raise ValueError('checkpoint action-input contract mismatch')
            contract_path.write_text(json.dumps(action_contract, indent=2) + '\n')
        if nsr_enabled:
            from c3_nsr_baselines import parameter_counts
            counts=parameter_counts(agent.params)
            decoder=sum(int(v.size) for k,v in agent.params.items() if k.startswith('dec/'))
            (logdir/'capacity.json').write_text(json.dumps(dict(
                decoder=decoder,total=sum(counts.values()),decoder_under_18m=decoder<=18000000,
                total_under_18m=sum(counts.values())<=18000000),indent=2)+'\n')
            (logdir/'nsr_parameter_counts.json').write_text(json.dumps(dict(
                feasibility_mode=feasibility_mode,**counts),indent=2)+'\n')
        replay = make_replay(config, 'replay')
        replay.save_wait = True
        step, updates = elements.Counter(), elements.Counter()
        cp = elements.Checkpoint(elements.Path(str(logdir / 'ckpt')))
        cp.agent, cp.replay, cp.step, cp.updates = agent, replay, step, updates
        cp.load_or_save()
        if nsr_enabled:
            from c3_nsr_replay import validate_target_replay
            validate_target_replay(replay)
        if resuming and datasets and not (logdir / 'teacher_imports.json').exists():
            raise ValueError('resume lacks completed teacher import evidence')
        if datasets and not resuming:
            import_scratch_teachers(replay, datasets, obs_space, agent.model.ext_space, logdir,
                semantic_worker_spec=spec if semantic_set else None,
                semantic_train_pool=semantic_train_pool)
        teacher_replay_start, preserve_teacher_mask, teacher_sampler_start = configure_teacher_replay(
            replay, teacher_controls, args.teacher_sample_fraction, config.replay_context, args.seed)
        learner_devices = parameter_devices(agent, expected)
        (logdir/'runtime.json').write_text(json.dumps(dict(
            learner_devices=learner_devices, workers=[w.worker_info for w in workers],
            num_envs=args.envs, collect='batched_send_then_receive',
            worker_gpus=args.worker_gpus,
            worker_gpu_offset=args.worker_gpu_offset,
            train_ratio=train_ratio, batch_steps=batch_steps,
            target_updates_per_env_step=target_updates_per_env_step,
            teacher_bc=dict(
                enabled=teacher_bc_enabled,
                sampling_enabled=teacher_sampling_enabled,
                scale=args.teacher_bc_scale,
                min_teacher_rows_per_update=args.min_teacher_rows_per_update,
                target_sample_fraction=args.teacher_sample_fraction,
                replay_start=teacher_replay_start,
                sampler=teacher_sampler_start)),indent=2)+'\n')
        encoder_before = {k:np.asarray(jax.device_get(v)).copy()
                          for k,v in agent.params.items() if k.startswith('enc/')}
        # Upstream driver aligns obs_t/action_t/reward_t and resets RSSM at is_first.
        driver = ParallelHabitatDriver(workers)
        data_guard = DecisionDataGuard()
        def check_data(row, worker):
            try:
                data_guard.check(row,worker)
            except RuntimeError as error:
                (logdir/'data_failure.json').write_text(json.dumps(dict(
                    step=int(step),worker=int(worker),reason=str(error)),indent=2)+'\n')
                raise
        driver.on_step(check_data)
        driver.on_step(lambda row, worker: step.increment())
        replay_add=replay_callback(replay, workers, logdir,
            qualification=spec['qualification'], preserve_teacher_mask=preserve_teacher_mask,
            partial_bc=getattr(args,'teacher_bc_partial',False))
        if nsr_enabled:
            from c3_nsr_replay import online_nsr_callback
            replay_add=online_nsr_callback(replay_add,workers)
        if getattr(args, 'condition_effect_probe', False) or getattr(args, 'condition_effect_targets', False):
            base_replay_add = replay_add
            def _condition_replay_add(row, worker):
                candidate_capacity = None
                if getattr(args, 'condition_candidate_mask', False):
                    candidate_capacity = int(np.asarray(row['candidate_valid']).shape[0])
                if getattr(args, 'condition_effect_probe', False):
                    from graph_scorer.c3.world_model.condition_effect_probe import (
                        CANDIDATE_KEYS, PROBE_KEYS, inject_probe_row)
                    required = PROBE_KEYS + (
                        CANDIDATE_KEYS if getattr(args, 'condition_candidate_mask', False) else ())
                    if not all(key in row for key in required):
                        row = inject_probe_row(
                            row, candidate_capacity=candidate_capacity)
                if getattr(args, 'condition_effect_targets', False):
                    from graph_scorer.c3.world_model.condition_effect_probe import (
                        CANDIDATE_KEYS, PROBE_KEYS)
                    required = PROBE_KEYS + (
                        CANDIDATE_KEYS if getattr(args, 'condition_candidate_mask', False) else ())
                    missing = [key for key in required if key not in row]
                    if missing:
                        raise ValueError(
                            'env did not emit condition targets: ' + ','.join(missing))
                base_replay_add(row, worker)
            replay_add = _condition_replay_add
        driver.on_step(replay_add)
        carry = [agent.init_train(config.batch_size)]
        scheduler = TrainRatioScheduler(train_ratio, batch_steps)
        eligible_env_steps = [0]
        max_abs_policy_loss = [0.0]
        max_imag_invalid_action_rate = [0.0]
        semantic_audit = dict(nav_count=0, nav_kept=0, nav_soft_count=0,
                              active_teacher_rows=0, active_updates=0, last_effective_scale=None)
        teacher_bc_audit = dict(
            audited_updates=0, total_teacher_rows=0.0,
            weighted_loss=0.0, weighted_accuracy=0.0,
            weighted_valid_fraction=0.0, zero_teacher_updates=0)
        metrics_path = logdir / 'training_metrics.jsonl'
        final_dev = getattr(args, 'dev_d1_final', False)
        pending_stamp = None

        def record_metrics(metrics, env_step, update_id, eligible, elapsed_ms):
            if final_dev and 'loss/policy' not in metrics:
                raise RuntimeError('D1-Final missing policy metrics')
            scalar = {k: float(np.asarray(v)) for k, v in metrics.items()
                      if np.asarray(v).shape == ()}
            validate_training_metrics(scalar, args.teacher_bc_scale)
            if getattr(args,'profile_updates',False):
                scalar['profile/update_ms']=elapsed_ms
            max_abs_policy_loss[0] = max(
                max_abs_policy_loss[0], abs(scalar.get('loss/policy', 0.0)))
            max_imag_invalid_action_rate[0] = max(
                max_imag_invalid_action_rate[0],
                scalar.get('imag/invalid_action_rate', 0.0))
            if teacher_bc_enabled and 'bc/teacher_count' in scalar:
                count = scalar['bc/teacher_count']
                if semantic_set and 'bc/effective_scale' in scalar:
                    effective = scalar['bc/effective_scale']
                    semantic_audit['last_effective_scale'] = effective
                    if effective > 0:
                        semantic_audit['active_updates'] += 1
                        semantic_audit['active_teacher_rows'] += int(count)
                        for name in ('nav_count', 'nav_kept', 'nav_soft_count'):
                            semantic_audit[name] += int(scalar['bc/' + name])
                teacher_bc_audit['audited_updates'] += 1
                teacher_bc_audit['total_teacher_rows'] += count
                teacher_bc_audit['weighted_loss'] += scalar['bc/loss'] * count
                teacher_bc_audit['weighted_accuracy'] += (
                    scalar['bc/accuracy'] * count)
                teacher_bc_audit['weighted_valid_fraction'] += (
                    scalar['bc/valid_teacher_fraction'] * count)
                teacher_bc_audit['zero_teacher_updates'] += int(count == 0.0)
            with metrics_path.open('a') as f:
                f.write(json.dumps(dict(step=env_step, updates=update_id,
                    eligible_env_steps=eligible, train_ratio=train_ratio,
                    target_updates_per_env_step=target_updates_per_env_step,
                    teacher_bc_scale=args.teacher_bc_scale,
                    min_teacher_rows_per_update=(
                        args.min_teacher_rows_per_update),
                    **scalar)) + '\n')

        def update(row, worker):
            nonlocal stream, pending_stamp
            if int(step) < args.prefill_steps:
                return
            if len(replay) < required_replay_items:
                return
            eligible_env_steps[0] += 1
            for _ in range(scheduler.step()):
                # Replay.sample waits for data. Never start it on an empty prefill.
                if stream is None:
                    stream = iter(agent.stream(make_stream(config, replay, 'train')))
                batch = next(stream)
                # Mixed-schema replay: origin chunks carry replay-only metadata
                # (teacher_mask on every row). A BC-disabled agent does not
                # declare it, so filter sampled batches to the agent's spaces.
                batch = {key: value for key, value in batch.items()
                         if key == 'seed' or key in agent.spaces}
                validate_teacher_training_batch(batch, teacher_bc_enabled)
                if getattr(args,'profile_updates',False):
                    jax.block_until_ready(agent.params)
                    update_start=time.perf_counter()
                carry[0], outs, metrics = agent.train(carry[0], batch)
                if getattr(args,'profile_updates',False):
                    jax.block_until_ready(agent.params)
                    elapsed_ms=(time.perf_counter()-update_start)*1000
                if 'replay' in outs:
                    replay.update(outs['replay'])
                updates.increment()
                stamp = (int(step), int(updates), eligible_env_steps[0],
                         elapsed_ms if getattr(args,'profile_updates',False) else None)
                if final_dev:
                    # The pinned Dreamer runtime returns the PREVIOUS update's
                    # metrics asynchronously. Keep the corresponding step with it.
                    if pending_stamp is None:
                        if metrics:
                            raise RuntimeError('D1-Final expected a fresh async learner')
                    else:
                        record_metrics(metrics, *pending_stamp)
                    pending_stamp = stamp
                else:
                    record_metrics(metrics, *stamp)
        driver.on_step(update)
        driver.reset(agent.init_policy)
        def policy(carry, obs):
            if semantic_set and not np.all(np.asarray(obs['candidate_valid']).any(-1)):
                raise RuntimeError('semantic_set received an empty candidate set')
            carry, actions, outputs = agent.policy(carry, obs, mode='train')
            if np.any(np.asarray(outputs.get('log/invalid_execution_probability', False)) & ~obs['is_last']):
                raise FloatingPointError('invalid execution probability on a legal candidate')
            if int(step) < args.prefill_steps:
                # Bootstrap with observed valid joint plans so padding cannot
                # consume the initial replay. This is behavior exploration,
                # not an oracle mask injected into imagined future states.
                actions = {'plan': observed_prefill_actions(obs, args.seed, int(step))}
                if semantic_set:
                    from c3_semantic_set import fixed_action_context_numpy, semantic_descriptor_numpy
                    contexts = (semantic_descriptor_numpy(obs) if args.action_input == 'semantic_action_v2'
                                else fixed_action_context_numpy(obs))
                else:
                    contexts = np.asarray(obs['candidatecontext'], np.float32).reshape(
                        len(actions['plan']), -1, carry[-1]['_semantic'][0].shape[-1])
                semantic = contexts[np.arange(len(actions['plan'])), actions['plan']]
                # Keep the RSSM carry equal to the plan Habitat receives and
                # attach that plan's observed physical meaning for next state.
                import jax
                previous = {
                    'plan': [jax.device_put(value, carry[-1]['plan'][i].sharding)
                             for i, value in enumerate(actions['plan'])],
                    '_semantic': [
                        jax.device_put(value, carry[-1]['_semantic'][i].sharding)
                        for i, value in enumerate(semantic)]}
                carry = (*carry[:3], previous)
            return carry, actions, outputs
        started = time.monotonic()
        start_step = int(step)
        start_updates = int(updates)
        next_save = (start_step // args.save_every + 1) * args.save_every
        while int(step) < args.steps:
            # Longer driver windows keep the next Habitat segment in flight
            # across most learner callbacks instead of draining the pipeline
            # for every ten aggregate environment transitions.
            driver_window = max(10,args.envs * 10)
            driver(policy,steps=min(driver_window,args.steps-int(step)))
            print(f'C3 DreamerV3: steps={int(step)} updates={int(updates)}', flush=True)
            if int(step) >= next_save:
                save_checkpoint_with_record(
                    cp, logdir, step, updates, reason='periodic')
                next_save = (int(step) // args.save_every + 1) * args.save_every
        if final_dev:
            if pending_stamp is None or not agent.pending_mets:
                raise RuntimeError('D1-Final missing last update')
            record_metrics(agent._take_outs(agent.pending_mets), *pending_stamp)
            for name, value in agent.params.items():
                if not np.isfinite(np.asarray(jax.device_get(value))).all():
                    raise FloatingPointError(f'nonfinite D1-Final parameter: {name}')
        # Large JAX graphs can temporarily exceed host RAM while pickling a
        # checkpoint. Long continuation runs may deliberately defer this write
        # and keep collecting/training; metrics and replay remain durable.
        if not args.no_final_save:
            save_checkpoint_with_record(
                cp, logdir, step, updates, reason='final')
        if args.no_final_save and (logdir / 'reset_history.jsonl').exists():
            # Preserve all consumed inputs even when weights/Replay save is deferred.
            from c3_training_provenance import publish_reset_identities
            publish_reset_identities(logdir)
        new_steps = int(step) - start_step
        new_updates = int(updates) - start_updates
        actual_updates_per_env_step = new_updates/new_steps if new_steps else None
        actual_updates_per_eligible_env_step = (new_updates/eligible_env_steps[0]
                                                if eligible_env_steps[0] else None)
        actual_train_ratio = (actual_updates_per_env_step*batch_steps
                              if actual_updates_per_env_step is not None else None)
        actual_train_ratio_eligible = (actual_updates_per_eligible_env_step*batch_steps
                                       if actual_updates_per_eligible_env_step is not None else None)
        trajectory_audit = (audit_trajectory_diversity(specs)
                            if spec['qualification'] == 'habitat_observed_exploration'
                            else None)
        teacher_rows = teacher_bc_audit['total_teacher_rows']
        audited_bc_updates = teacher_bc_audit['audited_updates']
        teacher_loss = (teacher_bc_audit['weighted_loss'] / teacher_rows
                        if teacher_rows else None)
        teacher_accuracy = (teacher_bc_audit['weighted_accuracy'] / teacher_rows
                            if teacher_rows else None)
        teacher_valid_fraction = (
            teacher_bc_audit['weighted_valid_fraction'] / teacher_rows
            if teacher_rows else None)
        teacher_bc_report = dict(
            enabled=teacher_bc_enabled,
            sampling_enabled=teacher_sampling_enabled,
            scale=args.teacher_bc_scale,
            min_teacher_rows_per_update=args.min_teacher_rows_per_update,
            replay_start=teacher_replay_start,
            sampler=teacher_sampler_start,
            target_sample_fraction=args.teacher_sample_fraction,
            audited_updates=audited_bc_updates,
            unaudited_new_updates=max(0, new_updates - audited_bc_updates),
            total_teacher_rows=teacher_rows,
            teacher_count=teacher_rows,
            mean_teacher_rows_per_update=(
                teacher_rows / audited_bc_updates if audited_bc_updates else None),
            zero_teacher_updates=teacher_bc_audit['zero_teacher_updates'],
            loss=teacher_loss,
            accuracy=teacher_accuracy,
            valid_teacher_fraction=teacher_valid_fraction)
        if semantic_set and teacher_bc_enabled:
            teacher_bc_report['semantic_audit'] = semantic_audit
        report = dict(steps=int(step), updates=int(updates), upstream_commit=UPSTREAM_COMMIT,
                    runtime_lock_sha256=RUNTIME_LOCK_SHA256,
                      qualification=spec['qualification'], trained=bool(int(updates)),
                      learner_devices=parameter_devices(agent,expected), num_envs=args.envs,
                      worker_steps=[w.step_count for w in workers],
                      collection_training_seconds=time.monotonic()-started,
                      new_steps=new_steps, new_updates=new_updates,
                      eligible_env_steps=eligible_env_steps[0], batch_steps=batch_steps,
                      train_ratio=train_ratio,
                      target_updates_per_env_step=target_updates_per_env_step,
                      actual_updates_per_env_step=actual_updates_per_env_step,
                      actual_train_ratio=actual_train_ratio,
                      actual_updates_per_eligible_env_step=actual_updates_per_eligible_env_step,
                      actual_train_ratio_eligible=actual_train_ratio_eligible,
                      max_abs_policy_loss=max_abs_policy_loss[0],
                      max_imag_invalid_action_rate=max_imag_invalid_action_rate[0],
                      teacher_bc=teacher_bc_report,
                      trajectory_diversity=trajectory_audit,
                      maximum_unfinished_all_hold_menus=data_guard.maximum)
        if final_dev:
            report.update(d1_final_metrics_aligned=True, final_parameters_finite=True)
        if encoder_before is not None:
            squares = [np.square(np.asarray(jax.device_get(agent.params[k]))-v).sum(dtype=np.float64)
                       for k,v in encoder_before.items()]
            report['gnn_parameter_update_l2'] = float(np.sqrt(sum(squares)))
            report['gnn_parameter_count'] = sum(v.size for v in encoder_before.values())
        (logdir / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        validate_training_progress(report, args.min_new_updates)
        return report
    finally:
        try:
            if stream is not None:
                stream.close()
        finally:
            if replay is not None:
                replay.workers.shutdown(wait=True)
            for worker in workers:
                worker.close()


def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--upstream', default=DEFAULT_UPSTREAM,
        help='pinned DreamerV3 source (default: repository third_party/dreamerv3)')
    p.add_argument('--worker-python', required=True)
    p.add_argument('--worker-spec', required=True)
    p.add_argument('--actor-type', choices=('legacy_actor', 'semantic_set'), default='legacy_actor')
    p.add_argument('--nsr-critic-summary',action='store_true')
    p.add_argument('--nsr-rerank-enabled',action='store_true')
    p.add_argument('--nsr-plan-horizon',type=int,choices=(0,1,3,5),default=0)
    p.add_argument('--profile-updates', action='store_true',
                   help='Synchronize parameters for matched Dev throughput measurements')
    p.add_argument('--graph-decoder-rank',type=int,default=0)
    p.add_argument('--nsr-recover-uncertain', action='store_true')
    p.add_argument('--teacher-bc-receipts', action='store_true')
    p.add_argument('--teacher-bc-guarded', action='store_true')
    p.add_argument('--teacher-bc-partial', action='store_true')
    p.add_argument('--dev-d1-repair', action='store_true')
    p.add_argument('--registered-h3', action='store_true')
    p.add_argument('--dev-d1-final', action='store_true')
    p.add_argument('--plan-tau',type=float,default=.5)
    p.add_argument('--plan-score-mode',choices=('geo','conjunction'),default='conjunction')
    p.add_argument('--imag-fallback-topk',type=int,default=0)
    p.add_argument('--plan-risk-weight',type=float,default=1.)
    p.add_argument('--failure-gain',type=float,default=0.)
    p.add_argument('--lightweight-decoder-units',type=int,default=0,
                   help='0 preserves decoder; positive uses this width and one hidden layer')
    p.add_argument('--opt-warmup',type=int,default=None,help='override DreamerV3 optimizer warmup updates')
    p.add_argument('--semantic-teacher-train-pool',type=Path)
    p.add_argument('--teacher-bc-anneal-updates',type=int,default=0)
    p.add_argument('--teacher-bc-final-scale',type=float,default=0.)
    p.add_argument('--teacher-bc-soft-targets',action='store_true')
    p.add_argument('--teacher-bc-filter-enabled',action='store_true')
    p.add_argument('--teacher-bc-filter-margin',type=float,default=0.)
    p.add_argument('--teacher-bc-filter-warmup-updates',type=int,default=0)
    p.add_argument('--teacher-bc-interaction-weight',type=float,default=1.)
    p.add_argument('--nsr-kb-enabled',action='store_true',help='Episode-local delivered KB and execution residual; requires NSR')
    p.add_argument('--nsr-lambda-res',type=float,default=1.,help='Empirical residual log-odds scale')
    p.add_argument('--feasibility-mode',choices=('nsr','blackbox','no_feas'),default='nsr')
    p.add_argument('--nsr-route-counts', help='Optional C1 calibration counts fitted on training data')
    p.add_argument('--nsr-policy-transition', action='store_true',
                   help='Propagate conditional change probabilities in multi-step forecasts')
    p.add_argument('--nsr-enabled', action='store_true',
                   help='enable versioned causal condition forecasts and current-binding future templates')
    p.add_argument('--action-input', choices=('legacy_identity_semantic', 'semantic_action_v2'),
                   default='semantic_action_v2', help='semantic_set dynamics input for NEW runs')
    p.add_argument('--slot-id-ablation', action='store_true',
                   help='explicitly add menu identity to semantic_action_v2 as a control')
    p.add_argument('--semantic-action-units', type=int, default=128)
    p.add_argument('--candidate-td-scale', type=float, default=.1,
                   help='semantic_set candidate value/TD-scale auxiliary loss; 0 for ablation')
    p.add_argument('--logdir', required=True)
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--nondeterministic-gpu', action='store_true',
                   help='allow parallel GPU scatter reductions for faster training')
    p.add_argument('--compute-dtype', choices=('bfloat16', 'float32'), default=None,
                   help='override DreamerV3 compute dtype (use float32 on sm_75 GPUs without native bf16)')
    p.add_argument('--size', choices=['size1m', 'size12m', 'size25m', 'size50m', 'size100m', 'size200m', 'size400m'], default='size12m')
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--batch-length', type=int, default=32)
    p.add_argument('--imag-length', type=int, default=15)
    p.add_argument('--imag-last', type=int, default=8,
                   help='number of latest posterior states used as imagination starts; 0 uses all')
    p.add_argument('--replay-size', type=int, default=100000)
    p.add_argument('--replay-compression', choices=('none', 'zlib1'), default='zlib1')
    p.add_argument('--replay-migrate-legacy', action='store_true',
                   help='explicitly import ordinary legacy NPZ without storage metadata')
    p.add_argument('--train-ratio', type=float)
    p.add_argument('--train-every', type=int, help=argparse.SUPPRESS)
    p.add_argument('--prefill-steps', type=int, default=256)
    p.add_argument('--min-new-updates', type=int, default=1)
    p.add_argument('--teacher-dataset', type=Path, action='append', default=[],
                   help='immutable teacher dataset imported only into a new scratch Replay')
    p.add_argument('--teacher-sampling-enabled', action=argparse.BooleanOptionalAction, default=None,
                   help='independent teacher sequence selector; omitted preserves legacy BC-implies-sampling')
    p.add_argument('--teacher-bc-scale', type=float, default=0.0,
                   help='weight of teacher-only actor cross-entropy; 0 disables BC')
    p.add_argument('--min-teacher-rows-per-update', type=int, default=0,
                   help='minimum cumulative mean teacher rows per audited update')
    p.add_argument('--teacher-sample-fraction', type=float, default=0.5,
                   help='fraction of train sequences sampled from replay items that contain usable teacher rows')
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument(
        '--no-final-save', action='store_true',
        help='skip the final checkpoint write to avoid host-RAM spikes')
    p.add_argument('--worker-timeout', type=int, default=900)
    p.add_argument('--seed', type=int, default=20260909)
    p.add_argument('--envs', type=int, default=4)
    p.add_argument('--worker-threads', type=int, default=1)
    p.add_argument('--worker-gpus', type=int, default=1)
    p.add_argument('--worker-gpu-offset', type=int, default=0)
    p.add_argument('--allow-contract-test', action='store_true')
    p.add_argument('--condition-effect-probe', action='store_true',
                   help='Replay-only dummy condition targets for wire smoke')
    p.add_argument('--condition-effect-targets', action='store_true',
                   help='Emit real same-boundary condition targets from the env')
    p.add_argument('--condition-effect-scale', type=float, default=0.0,
                   help='Loss scale for the condition-effect head (0 disables it)')
    p.add_argument('--condition-delta-scale', type=float, default=0.0,
                   help='Loss scale for the condition-change head')
    p.add_argument('--condition-candidate-mask', action='store_true',
                   help='Use ConditionEffectHead to mask imagination candidates')
    p.add_argument('--condition-candidate-threshold', type=float, default=.5,
                   help='Feasibility probability threshold for candidate masking')
    p.add_argument('--condition-entities', type=int, default=32,
                   help='Condition tensor entity capacity (32/64/128)')
    p.add_argument('--environment-seed', type=int,
                   help='set the worker seed before freezing the resolved training spec')
    p.add_argument('--holdout-audit-only', action='store_true',
                   help='check holdout independence without requiring matching observation spaces')
    p.add_argument('--frozen-holdout', type=Path)
    p.add_argument('--independence-scope', choices=('scene_disjoint', 'task_disjoint'),
                   default='scene_disjoint')
    return p


def main():
    p=argument_parser()
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.batch_length, args.imag_length,
           args.save_every,
           args.envs, args.worker_threads, args.worker_gpus) < 1:
        p.error('step and batch parameters must be positive')
    if args.imag_last < 0 or args.imag_last > args.batch_length:
        p.error('imag-last must be zero or no larger than batch-length')
    try:
        resolve_train_ratio(args.train_ratio, args.train_every,
                            args.batch_size, args.batch_length)
    except ValueError as error:
        p.error(str(error))
    if args.prefill_steps < 0:
        p.error('prefill steps must be nonnegative')
    if args.min_new_updates < 0:
        p.error('minimum new updates must be nonnegative')
    try:
        resolve_teacher_controls(args.teacher_sampling_enabled,
            args.teacher_bc_scale, args.min_teacher_rows_per_update,
            args.teacher_sample_fraction, actor_type=args.actor_type,
            semantic_teacher_schema=('c3_semantic_teacher_replay_v1' if args.semantic_teacher_train_pool else ''))
    except ValueError as error:
        p.error(str(error))
    if args.worker_gpu_offset < 0:
        p.error('worker GPU offset must be nonnegative')
    print(json.dumps(train(args), indent=2))


if __name__ == '__main__':
    main()
