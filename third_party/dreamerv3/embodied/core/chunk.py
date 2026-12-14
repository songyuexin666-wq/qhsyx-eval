import sys
import threading
import traceback
import zipfile
import zlib

import elements
import numpy as np


class Chunk:

  __slots__ = ('time', 'uuid', 'succ', 'length', 'size', 'data', 'saved',
               'compression', '_schema', '_records', '_lock')

  def __init__(self, size=1024, compression='none'):
    if compression not in ('none', 'zlib1'):
      raise ValueError(f'Unknown Replay compression: {compression}')
    self.time = elements.timestamp(millis=True)
    self.uuid = elements.UUID()
    self.succ = elements.UUID(0)
    self.length = 0
    self.size = size
    self.data = None
    self.saved = False
    self.compression = compression
    self._schema = {}
    self._records = []
    self._lock = threading.RLock()

  def __repr__(self):
    return f'Chunk({self.filename})'

  def __lt__(self, other):
    return self.time < other.time

  @property
  def filename(self):
    succ = self.succ.uuid if isinstance(self.succ, type(self)) else self.succ
    return f'{self.time}-{str(self.uuid)}-{str(succ)}-{self.length}.npz'

  def keys(self):
    return self._schema.keys()

  @property
  def schema(self):
    return self._schema.copy()

  @property
  def nbytes(self):
    return self.storage_stats()['resident_bytes']

  def storage_stats(self):
    with self._lock:
      logical = self.length * sum(
          dtype.itemsize * int(np.prod(shape))
          for dtype, shape in self._schema.values())
      if self.compression == 'none':
        payload = sum(v.nbytes for v in (self.data or {}).values())
        return dict(logical_bytes=logical, resident_bytes=payload,
                    payload_bytes=payload, hot_bytes=0, object_bytes=0,
                    raw_fallback_bytes=0, decoded_cache_bytes=0)
      payload = hot = fallback = 0
      objects = sys.getsizeof(self._records) + sys.getsizeof(self._schema)
      for key, (dtype, shape) in self._schema.items():
        objects += sys.getsizeof(key) + sys.getsizeof(dtype) + sys.getsizeof(shape)
      for record in self._records:
        objects += sys.getsizeof(record)
        for key, (compressed, value) in zip(self._schema, record):
          objects += sys.getsizeof((compressed, value)) + sys.getsizeof(value) - len(value)
          if key == 'stepid':
            hot += len(value)
          else:
            payload += len(value)
            if not compressed:
              fallback += len(value)
      return dict(logical_bytes=logical, resident_bytes=payload + hot + objects,
                  payload_bytes=payload, hot_bytes=hot, object_bytes=objects,
                  raw_fallback_bytes=fallback, decoded_cache_bytes=0)

  def _encode(self, key, value):
    raw = value.tobytes(order='C')
    encoded = zlib.compress(raw, 1) if key != 'stepid' else raw
    return (True, encoded) if len(encoded) < len(raw) else (False, raw)

  def _decode(self, key, stored):
    compressed, value = stored
    raw = zlib.decompress(value) if compressed else value
    dtype, shape = self._schema[key]
    return np.frombuffer(raw, dtype).reshape(shape)

  def append(self, step):
    with self._lock:
      assert self.length < self.size
      schema = {k: (v.dtype, v.shape) for k, v in step.items()}
      if any(dtype.hasobject for dtype, _ in schema.values()):
        raise TypeError('Replay records cannot contain object arrays')
      if self._schema and schema != self._schema:
        raise ValueError('Replay chunk schema changed')
      if not self._schema:
        self._schema = schema
      if self.compression == 'none':
        if self.data is None:
          self.data = {k: np.empty((self.size, *v.shape), v.dtype)
                       for k, v in step.items()}
        for key, value in step.items():
          self.data[key][self.length] = value
      else:
        record = tuple(self._encode(k, step[k]) for k in self._schema)
        self._records.append(record)
      self.length += 1

  def update(self, index, length, mapping):
    with self._lock:
      assert 0 <= index <= self.length
      assert 0 <= index + length <= self.length
      if self.compression == 'none':
        for key, value in mapping.items():
          self.data[key][index: index + length] = value
        return
      positions = {key: n for n, key in enumerate(self._schema)}
      # Build every replacement before publication; readers never see half an update.
      records = []
      for offset in range(length):
        record = list(self._records[index + offset])
        for key, value in mapping.items():
          dtype, shape = self._schema[key]
          converted = np.empty(shape, dtype)
          converted[...] = value[offset]
          record[positions[key]] = self._encode(key, converted)
        records.append(tuple(record))
      self._records[index:index + length] = records

  def slice(self, index, length, keys=None):
    with self._lock:
      assert 0 <= index and index + length <= self.length
      keys = tuple(self._schema if keys is None else keys)
      if self.compression == 'none':
        return {k: self.data[k][index:index + length].copy() for k in keys}
      positions = {key: n for n, key in enumerate(self._schema)}
      records = self._records[index:index + length]
      data = {k: np.empty((length, *self._schema[k][1]), self._schema[k][0])
              for k in keys}
      for offset, record in enumerate(records):
        for key in keys:
          data[key][offset] = self._decode(key, record[positions[key]])
      return data

  @elements.timer.section('chunk_save')
  def save(self, directory, log=False):
    # The chunk lock pins a consistent immutable snapshot through NPZ publication.
    with self._lock:
      assert not self.saved
      filename = elements.Path(directory) / self.filename
      # Stream one ordinary NPY column at a time, retaining the existing NPZ ABI.
      temporary = elements.Path(str(filename) + '.tmp')
      try:
        with temporary.open('wb') as stream:
          with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for key in self.keys():
              value = self.slice(0, self.length, [key])[key]
              with archive.open(key + '.npy', 'w', force_zip64=True) as entry:
                np.lib.format.write_array(entry, value, allow_pickle=False)
        temporary.move(filename)
      finally:
        if temporary.exists():
          temporary.remove()
      self.saved = True
    log and print(f'Saved chunk: {filename.name}')

  @classmethod
  def load(cls, filename, error='raise', compression='none'):
    assert error in ('raise', 'none')
    filename = elements.Path(filename)
    time, uuid, succ, length = filename.stem.split('-')
    length = int(length)
    try:
      chunk = cls(length, compression)
      with filename.open('rb') as stream:
        with np.load(stream, allow_pickle=False) as archive:
          if compression == 'none':
            chunk.data = {k: archive[k] for k in archive.files}
            chunk._schema = {k: (v.dtype, v.shape[1:]) for k, v in chunk.data.items()}
            if any(v.shape[0] != length for v in chunk.data.values()):
              raise ValueError('Replay NPZ length mismatch')
          else:
            records = [[] for _ in range(length)]
            for key in archive.files:
              value = archive[key]
              if value.ndim < 1 or len(value) != length or value.dtype.hasobject:
                raise ValueError('Replay NPZ schema/length mismatch')
              chunk._schema[key] = (value.dtype, value.shape[1:])
              for index in range(length):
                records[index].append(chunk._encode(key, value[index:index + 1].reshape(value.shape[1:])))
            chunk._records = [tuple(record) for record in records]
      chunk.time = time
      chunk.uuid = elements.UUID(uuid)
      chunk.succ = elements.UUID(succ)
      chunk.length = length
      chunk.saved = True
      return chunk
    except Exception:
      tb = ''.join(traceback.format_exception(sys.exception()))
      print(f'Error loading chunk {filename}:\n{tb}')
      if error == 'raise':
        raise
      return None
