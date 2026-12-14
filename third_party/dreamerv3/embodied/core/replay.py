import json
import sys
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps

import elements
import numpy as np

from . import chunk as chunklib
from . import limiters
from . import selectors


def locked(method):
  @wraps(method)
  def call(self, *args, **kwargs):
    with self._lock:
      return method(self, *args, **kwargs)
  return call


class Replay:

  def __init__(
      self, length, capacity=None, directory=None, chunksize=1024,
      online=False, selector=None, save_wait=False, name='unnamed', seed=0,
      compression='none', migrate_legacy=False):

    if compression not in ('none', 'zlib1'):
      raise ValueError(f'Unknown Replay compression: {compression}')
    self.compression = compression
    self.migrate_legacy = migrate_legacy
    # One owner spans sequence resolution, selectors, eviction, and field updates.
    self._lock = threading.RLock()
    self._io_slots = threading.BoundedSemaphore(2)
    self.length = length
    self.capacity = capacity
    self.chunksize = chunksize
    self.name = name

    self.sampler = selector if selector is not None else selectors.Uniform(seed)

    self.chunks = {}
    self.refs = {}
    self.refs_lock = threading.RLock()

    self.items = {}
    self.fifo = deque()
    self.itemid = 0

    self.current = {}
    self.streams = defaultdict(deque)
    self.rwlock = elements.RWLock()

    self.online = online
    if online:
      self.lengths = defaultdict(int)
      self.queue = deque()

    if directory:
      self.directory = elements.Path(directory)
      self.directory.mkdir()
      self.workers = ThreadPoolExecutor(16, 'replay_saver')
      self.saved = set()
      self._save_futures = {}
    else:
      self.directory = None
    self.save_wait = save_wait

    self.metrics = {'samples': 0, 'inserts': 0, 'updates': 0}

  def __len__(self):
    return len(self.items)

  @locked
  def stats(self):
    ratio = lambda x, y: x / y if y else np.nan
    m = self.metrics
    storage = self.storage_stats()
    chunk_nbytes = storage['resident_bytes']
    stats = {
        'items': len(self.items),
        'chunks': len(self.chunks),
        'streams': len(self.streams),
        'ram_gb': chunk_nbytes / (1024 ** 3),
        'inserts': m['inserts'],
        'samples': m['samples'],
        'updates': m['updates'],
        'replay_ratio': ratio(self.length * m['samples'], m['inserts']),
    }
    stats.update({'storage/' + k: v for k, v in storage.items()})
    for key in self.metrics:
      self.metrics[key] = 0
    return stats

  @locked
  def storage_stats(self):
    result = dict(logical_bytes=0, resident_bytes=0, payload_bytes=0,
                  hot_bytes=0, object_bytes=0, raw_fallback_bytes=0,
                  decoded_cache_bytes=0)
    for chunk in self.chunks.values():
      for key, value in chunk.storage_stats().items():
        result[key] += value
    # Shallow numeric/container accounting, separate from measured process RSS.
    indices = sum(sys.getsizeof(x) for x in (
        self.chunks, self.refs, self.items, self.fifo, self.current, self.streams))
    indices += sum(sys.getsizeof(k) + sys.getsizeof(v)
                   for mapping in (self.refs, self.items) for k, v in mapping.items())
    indices += sum(sys.getsizeof(v) for v in self.streams.values())
    result['index_bytes'] = indices
    result['resident_bytes'] += indices
    return result

  @property
  def storage_config(self):
    return dict(schema='embodied_replay_storage_v1', version=1,
                compression=self.compression, level=1 if self.compression == 'zlib1' else 0,
                unit='record_field', hot_keys=['stepid'], disk='ordinary_npz_v1')

  def _validate_storage(self, directory, data=None, migrate_legacy=False):
    if data is not None and data != self.storage_config:
      raise ValueError('Replay storage checkpoint settings/version mismatch')
    metadata = directory / 'replay_storage.json'
    if metadata.exists():
      try:
        stored = json.loads(metadata.read())
      except Exception as exc:
        raise ValueError('Invalid Replay storage metadata') from exc
      if stored != self.storage_config:
        raise ValueError('Replay storage metadata settings/version mismatch')
    elif (self.compression != 'none' and list(directory.glob('*.npz'))
          and not migrate_legacy):
      raise ValueError('Replay legacy NPZ import requires migrate_legacy=True')

  def _publish_storage(self):
    metadata = self.directory / 'replay_storage.json'
    if metadata.exists():  # Already validated, never truncate it on retry.
      return
    temporary = self.directory / 'replay_storage.json.tmp'
    try:
      temporary.write(json.dumps(self.storage_config, sort_keys=True))
      temporary.move(metadata)
    finally:
      if temporary.exists():
        temporary.remove()

  def _save_chunk(self, chunk):
    with self._io_slots:
      chunk.save(self.directory)

  def _flush_saves(self, wait=False):
    error = None
    for uuid, future in list(self._save_futures.items()):
      if wait or future.done():
        del self._save_futures[uuid]
        try:
          future.result()
        except Exception as exc:
          error = error or exc
        else:
          self.saved.add(uuid)
    if error is not None:
      raise error

  @property
  @locked
  def save_complete(self):
    return bool(self.directory) and not self._save_futures and all(
        chunk.length == 0 or chunk.uuid in self.saved
        for chunk in self.chunks.values())

  def _load_chunk(self, filename):
    with self._io_slots:
      return chunklib.Chunk.load(filename, error='raise', compression=self.compression)

  @elements.timer.section('replay_add')
  @locked
  def add(self, step, worker=0):
    step = {k: v for k, v in step.items() if not k.startswith('log/')}
    with self.rwlock.reading:
      step = {k: np.asarray(v) for k, v in step.items()}

      if worker not in self.current:
        chunk = chunklib.Chunk(self.chunksize, self.compression)
        with self.refs_lock:
          self.refs[chunk.uuid] = 1
        self.chunks[chunk.uuid] = chunk
        self.current[worker] = (chunk.uuid, 0)

      chunkid, index = self.current[worker]
      step['stepid'] = np.frombuffer(
          bytes(chunkid) + index.to_bytes(4, 'big'), np.uint8)
      stream = self.streams[worker]
      chunk = self.chunks[chunkid]
      assert chunk.length == index, (chunk.length, index)
      chunk.append(step)
      assert chunk.length == index + 1, (chunk.length, index + 1)
      stream.append((chunkid, index))
      with self.refs_lock:
        self.refs[chunkid] += 1

      index += 1
      if index < chunk.size:
        self.current[worker] = (chunkid, index)
      else:
        self._complete(chunk, worker)
      assert len(self.streams) == len(self.current)

      if len(stream) >= self.length:
        # Increment is not thread safe thus inaccurate but faster than locking.
        self.metrics['inserts'] += 1
        chunkid, index = stream.popleft()
        self._insert(chunkid, index)

        if self.online and self.lengths[worker] % self.length == 0:
          self.queue.append((chunkid, index))

      if self.online:
        self.lengths[worker] += 1
      return step['stepid'].copy()

  @elements.timer.section('replay_sample')
  def sample(self, batch, mode='train'):
    message = f'Replay buffer {self.name} is empty'
    limiters.wait(lambda: len(self.sampler), message)
    with self._lock:
      seqs, is_online = zip(*[self._sample(mode) for _ in range(batch)])
      data = self._assemble_batch(seqs, 0, self.length)
      data = self._annotate_batch(data, is_online, True)
      return data

  @elements.timer.section('replay_update')
  @locked
  def update(self, data):
    stepid = data.pop('stepid')
    priority = data.pop('priority', None)
    assert stepid.ndim == 3, stepid.shape
    self.metrics['updates'] += int(np.prod(stepid.shape[:-1]))
    if priority is not None:
      assert priority.ndim == 2, priority.shape
      self.sampler.prioritize(
          stepid.reshape((-1, stepid.shape[-1])),
          priority.flatten())
    if data:
      for i, stepid in enumerate(stepid):
        stepid = stepid[0].tobytes()
        chunkid = elements.UUID(stepid[:-4])
        index = int.from_bytes(stepid[-4:], 'big')
        values = {k: v[i] for k, v in data.items()}
        try:
          self._setseq(chunkid, index, values)
        except KeyError:
          pass

  def _sample(self, mode):
    assert mode in ('train', 'report', 'eval'), mode
    if mode == 'train':
      # Increment is not thread safe thus inaccurate but faster than locking.
      self.metrics['samples'] += 1
    while True:
      try:
        if self.online and self.queue and mode == 'train':
          chunkid, index = self.queue.popleft()
          is_online = True
        else:
          with elements.timer.section('sample'):
            itemid = self.sampler()
          chunkid, index = self.items[itemid]
          is_online = False
        seq = self._getseq(chunkid, index, concat=False)
        return seq, is_online
      except KeyError:
        continue

  def _insert(self, chunkid, index):
    while self.capacity and len(self.items) >= self.capacity:
      self._remove()
    itemid = self.itemid
    self.itemid += 1
    self.items[itemid] = (chunkid, index)
    stepids = self._getseq(chunkid, index, ['stepid'])['stepid']
    self.sampler[itemid] = stepids
    self.fifo.append(itemid)

  def _remove(self):
    itemid = self.fifo.popleft()
    del self.sampler[itemid]
    chunkid, index = self.items.pop(itemid)
    with self.refs_lock:
      self.refs[chunkid] -= 1
      if self.refs[chunkid] < 1:
        del self.refs[chunkid]
        chunk = self.chunks.pop(chunkid)
        if chunk.succ in self.refs:
          self.refs[chunk.succ] -= 1

  def _getseq(self, chunkid, index, keys=None, concat=True):
    chunk = self.chunks[chunkid]
    available = chunk.length - index
    if available >= self.length:
      with elements.timer.section('get_slice'):
        seq = chunk.slice(index, self.length, keys)
        if not concat:
          seq = {k: [v] for k, v in seq.items()}
        return seq
    else:
      with elements.timer.section('get_compose'):
        parts = [chunk.slice(index, available, keys)]
        remaining = self.length - available
        while remaining > 0:
          chunk = self.chunks[chunk.succ]
          used = min(remaining, chunk.length)
          parts.append(chunk.slice(0, used, keys))
          remaining -= used
        seq = {k: [p[k] for p in parts] for k in keys or parts[0].keys()}
        if concat:
          seq = {k: np.concatenate(v, dtype=v[0].dtype, casting='no')
                 for k, v in seq.items()}
        return seq

  def _setseq(self, chunkid, index, values):
    length = len(next(iter(values.values())))
    chunk = self.chunks[chunkid]
    available = chunk.length - index
    if available >= length:
      with elements.timer.section('set_slice'):
        return chunk.update(index, length, values)
    else:
      with elements.timer.section('set_compose'):
        part = {k: v[:available] for k, v in values.items()}
        values = {k: v[available:] for k, v in values.items()}
        chunk.update(index, available, part)
        remaining = length - available
        while remaining > 0:
          chunk = self.chunks[chunk.succ]
          used = min(remaining, chunk.length)
          part = {k: v[:used] for k, v in values.items()}
          values = {k: v[used:] for k, v in values.items()}
          chunk.update(0, used, part)
          remaining -= used

  # def dataset(self, batch, length=None, consec=None, prefix=0, report=False):
  #   length = length or self.length
  #   consec = consec or (self.length - prefix) // length
  #   assert consec <= (self.length - prefix) // length, (
  #       self.length, length, consec, prefix)
  #   limiters.wait(lambda: len(self.sampler), 'Replay buffer is empty')
  #   # For performance, each batch should be consecutive in memory, rather than
  #   # a non-consecutive view into a longer batch. For example, this allows
  #   # near-instant serialization when sending over the network.
  #   while True:
  #     seqs, is_online = zip(*[self._sample(report) for _ in range(batch)])
  #     for i in range(consec):
  #       offset = i * length
  #       data = self._assemble_batch(seqs, offset, offset + length + prefix)
  #       data = self._annotate_batch(data, is_online, is_first=(i == 0))
  #       data['consec'] = np.full(data['is_first'].shape, i, np.int32)
  #       yield data

  @elements.timer.section('assemble_batch')
  def _assemble_batch(self, seqs, start, stop):
    shape = (len(seqs), stop - start)
    data = {
        key: np.empty((*shape, *parts[0].shape[1:]), parts[0].dtype)
        for key, parts in seqs[0].items()}
    for n, seq in enumerate(seqs):
      st, dt = 0, 0  # Source and destination time index.
      for p in range(len(seq['stepid'])):
        partlen = len(seq['stepid'][p])
        if start < st + partlen:
          part_start = max(0, start - st)
          part_stop = min(stop - st, partlen)
          num = part_stop - part_start
          for k in data.keys():
            data[k][n, dt: dt + num] = seq[k][p][part_start: part_stop]
          dt += num
        st += partlen
        if st >= stop:
          break
    return data

  @elements.timer.section('annotate_batch')
  def _annotate_batch(self, data, is_online, is_first):
    data = data.copy()
    # if self.online:
    #   broadcasted = [[x] for x in is_online]
    #   data['is_online'] = np.full(data['is_first'].shape, broadcasted, bool)
    if 'is_first' in data:
      if is_first:
        data['is_first'] = data['is_first'].copy()
        data['is_first'][:, 0] = True
      if 'is_last' in data:
        # Make sure that abandoned episodes have is_last set.
        next_is_first = np.roll(data['is_first'], shift=-1, axis=1)
        next_is_first[:, -1] = False
        data['is_last'] = data['is_last'] | next_is_first
    return data

  @elements.timer.section('replay_save')
  @locked
  def save(self):
    if self.directory:
      self._flush_saves()
      self._validate_storage(self.directory, migrate_legacy=self.migrate_legacy)
      self._publish_storage()
      with self.rwlock.writing:
        for worker, (chunkid, _) in self.current.items():
          chunk = self.chunks[chunkid]
          if chunk.length > 0:
            self._complete(chunk, worker)
        for chunk in self.chunks.values():
          if (chunk.length > 0 and chunk.uuid not in self.saved
              and chunk.uuid not in self._save_futures):
            self._save_futures[chunk.uuid] = self.workers.submit(self._save_chunk, chunk)
        if self.save_wait:
          self._flush_saves(wait=True)
    return self.storage_config

  @elements.timer.section('replay_load')
  @locked
  def load(self, data=None, directory=None, amount=None, migrate_legacy=None):

    if self.directory:
      self._flush_saves(wait=True)
    directory = directory or self.directory
    amount = amount or self.capacity or np.inf
    if not directory:
      return
    revsorted = lambda x: list(reversed(sorted(list(x))))
    directory = elements.Path(directory)
    migrate_legacy = self.migrate_legacy if migrate_legacy is None else migrate_legacy
    self._validate_storage(directory, data, migrate_legacy)
    names_loaded = revsorted(x.filename for x in list(self.chunks.values()))
    names_ondisk = revsorted(x.name for x in directory.glob('*.npz'))
    existing = set()
    if self.directory and directory != self.directory:
      # The target may contain immutable files that were never loaded here.
      existing.update(elements.UUID(path.stem.split('-')[1])
                      for path in self.directory.glob('*.npz'))
      existing.update(self.chunks)
    for name in names_ondisk:
      uuid = elements.UUID(name.split('-')[1])
      if uuid in existing:
        raise ValueError(f'Replay import UUID conflict: {uuid}')
      existing.add(uuid)
    names_ondisk = [x for x in names_ondisk if x not in names_loaded]
    if not names_ondisk:
      return

    numitems = self._numitems(names_loaded + names_ondisk)
    uuids = [elements.UUID(x.split('-')[1]) for x in names_ondisk]
    total = 0
    numchunks = 0
    for uuid in uuids:
      numchunks += 1
      total += numitems[uuid]
      if total >= amount:
        break

    filenames = [directory / x for x in names_ondisk[:numchunks]]

    with ThreadPoolExecutor(16, 'replay_loader') as pool:
      chunks = [x for x in pool.map(self._load_chunk, filenames) if x]

    # We need to recompute the number of items per chunk now because some
    # chunks may be corrupted and thus not available.
    # numitems = self._numitems(chunks + list(self.chunks.values()))
    numitems = self._numitems(chunks)

    # A failed publication must leave all chunks eligible for another load.
    if migrate_legacy and directory == self.directory:
      self._publish_storage()

    with self.rwlock.writing:
      if directory == self.directory:
        self.saved.update([chunk.uuid for chunk in chunks])
      else:
        for chunk in chunks:
          chunk.saved = False
      with self.refs_lock:
        for chunk in chunks:
          self.chunks[chunk.uuid] = chunk
          self.refs[chunk.uuid] = 0
        for chunk in reversed(chunks):
          amount = numitems[chunk.uuid]
          self.refs[chunk.uuid] += amount
          if chunk.succ in self.refs:
            self.refs[chunk.succ] += 1
          for index in range(amount):
            self._insert(chunk.uuid, index)

  @elements.timer.section('complete_chunk')
  def _complete(self, chunk, worker):
    succ = chunklib.Chunk(self.chunksize, self.compression)
    with self.refs_lock:
      self.refs[chunk.uuid] -= 1
      self.refs[succ.uuid] = 2
    self.chunks[succ.uuid] = succ
    self.current[worker] = (succ.uuid, 0)
    chunk.succ = succ.uuid
    return succ

  def _numitems(self, chunks):
    chunks = [x.filename if hasattr(x, 'filename') else x for x in chunks]
    if not chunks:
      return 0
    chunks = list(reversed(sorted([elements.Path(x).stem for x in chunks])))
    times, uuids, succs, lengths = zip(*[x.split('-') for x in chunks])
    uuids = [elements.UUID(x) for x in uuids]
    succs = [elements.UUID(x) for x in succs]
    lengths = {k: int(v) for k, v in zip(uuids, lengths)}
    future = {}
    for uuid, succ in zip(uuids, succs):
      future[uuid] = lengths[uuid] + future.get(succ, 0)
    numitems = {}
    for uuid, succ in zip(uuids, succs):
      numitems[uuid] = lengths[uuid] + 1 - self.length + future.get(succ, 0)
    numitems = {k: np.clip(v, 0, lengths[k]) for k, v in numitems.items()}
    return numitems

  def _notempty(self, reason=False):
    if reason:
      return (True, 'ok') if len(self.sampler) else (False, 'empty buffer')
    else:
      return bool(len(self.sampler))
