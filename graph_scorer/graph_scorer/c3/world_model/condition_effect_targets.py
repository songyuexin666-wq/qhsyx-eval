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
    contexts = tuple(contexts)
    if len(contexts) > shape[0]:
        raise ValueError("entity roster exceeds capacity")
    ids = np.zeros(shape[0], np.int32)
    seen = {}
    for index, context in enumerate(contexts):
        key = context["key"] if isinstance(context, dict) else context.key
        identity = 1 + stable_hash(key) % (2**31 - 2)
        if identity in seen:
            raise ValueError("duplicate/colliding entity identity")
        seen[identity] = key
        ids[index] = identity
    return ids


def query_ids(contexts, shape=CONDITION_SHAPE):
    """Portable semantic query IDs; episode-scoped keys still pair transitions."""
    import json
    contexts = tuple(contexts)
    if len(contexts) > shape[0]:
        raise ValueError('query roster exceeds capacity')
    ids = np.zeros(shape[0], np.int32)
    seen = {}
    for i, context in enumerate(contexts):
        row = context if isinstance(context, dict) else vars(context)
        semantic = {k: row[k] for k in ('target_id', 'task_id', 'predicate_id', 'skill')}
        value = json.dumps(semantic, sort_keys=True, separators=(',', ':'))
        identity = 1 + stable_hash(value) % (2**31 - 2)
        if identity in seen and seen[identity] != value:
            raise ValueError('semantic query identity collision')
        seen[identity] = value
        ids[i] = identity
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
    """Scatter transition labels from source layout into destination layout."""
    if supervision is None:
        return zero_targets(shape)
    labels = np.zeros(current_batch.arrays['entity_feasibility'].shape, np.float32)
    mask = np.zeros(labels.shape, bool)
    old = {c['key']: i for i, c in enumerate(before_batch.audit['contexts'])}
    old_robots = before_batch.audit['robot_ids']
    for j, context in enumerate(current_batch.audit['contexts']):
        i = old.get(context['key'])
        if i is None or not supervision.matched_entities[i]:
            continue
        for rr, robot in enumerate(current_batch.audit['robot_ids']):
            r = old_robots.index(robot)
            valid = (supervision.mask[i, r]
                     & current_batch.arrays['entity_feasibility_known'][j, rr]
                     & current_batch.arrays['entity_feasibility_applicable'][j, rr]
                     & current_batch.arrays['entity_feasibility_applicability_known'][j, rr])
            labels[j, rr] = np.where(valid, supervision.labels[i, r], 0)
            mask[j, rr] = valid
    return pad_targets(labels, mask, shape)
