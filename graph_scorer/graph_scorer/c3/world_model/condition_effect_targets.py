"""Fixed-shape [E,R,10,3] condition targets for the training replay."""
from __future__ import annotations

import hashlib

import numpy as np


CONDITION_SHAPE = (32, 4, 10, 3)
E_TABLE = 256


def stable_hash(text):
    return int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16], 16)


def entity_ids(contexts, shape=CONDITION_SHAPE):
    """Stable per-row entity ids so the head does not learn row positions."""
    ids = np.zeros(shape[0], np.int32)
    for index, context in enumerate(contexts):
        key = context["key"] if isinstance(context, dict) else context.key
        ids[index] = stable_hash(key) % E_TABLE
    return ids


def zero_targets(shape=CONDITION_SHAPE):
    shape = tuple(int(value) for value in shape)
    return np.zeros(shape, np.float32), np.zeros(shape, bool)


def pad_targets(labels, mask, shape=CONDITION_SHAPE):
    shape = tuple(int(value) for value in shape)
    labels = np.asarray(labels)
    mask = np.asarray(mask, bool)
    if labels.ndim != 4 or labels.shape[2:] != (10, 3):
        raise ValueError("condition labels must be [E,R,10,3]")
    if mask.shape != labels.shape:
        raise ValueError("condition mask must match labels")
    if labels.shape[0] > shape[0] or labels.shape[1] > shape[1]:
        raise ValueError(
            f"condition tensor {labels.shape[:2]} exceeds capacity {shape[:2]}")
    target = np.zeros(shape, np.float32)
    packed = np.zeros(shape, bool)
    entities, robots = labels.shape[:2]
    target[:entities, :robots] = labels
    packed[:entities, :robots] = mask
    return target, packed


def emit_targets(before_batch, current_batch, supervision,
                 shape=CONDITION_SHAPE):
    """Return fixed-shape targets for the next-frame conditions."""
    if supervision is None:
        return zero_targets(shape)
    return pad_targets(supervision.labels, supervision.mask, shape)
