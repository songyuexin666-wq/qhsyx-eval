"""Condition-effect head for the three channel feasibility tensor.

This is the standalone learning core for the world-model condition-effect
head: it consumes the existing TransitionSupervision mask (known & applicable
& applicability-known) and predicts the next-frame condition plus an explicit
change logit.

The module does not train, mutate the agent, or invent labels.  Unknown cells
are excluded by the supervision mask; transition cells are weighted 4x in the
main loss.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np


LABEL = "entity_feasibility"
KNOWN = LABEL + "_known"
CHANNELS = ("reachable", "interactable", "task_ready")
R_TABLE = 8
E_TABLE = 256
SCHEMA = "condition_effect_targets_v1"


@dataclass(frozen=True)
class ConditionEffectBatch:
    entity: np.ndarray
    robot: np.ndarray
    skill: np.ndarray
    channel: np.ndarray
    before: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    delta_mask: np.ndarray
    change: np.ndarray
    weight: np.ndarray
    keys: Tuple[str, ...] = ()
    target_ids: Tuple[str, ...] = ()
    step: np.ndarray = None

    def __len__(self) -> int:
        return int(self.target.shape[0])


def _stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _empty() -> ConditionEffectBatch:
    return ConditionEffectBatch(
        entity=np.zeros(0, np.int32),
        robot=np.zeros(0, np.int32),
        skill=np.zeros(0, np.int32),
        channel=np.zeros(0, np.int32),
        before=np.zeros(0, np.float32),
        target=np.zeros(0, np.float32),
        mask=np.zeros(0, bool),
        delta_mask=np.zeros(0, bool),
        change=np.zeros(0, bool),
        weight=np.zeros(0, np.float32),
        keys=(),
        target_ids=(),
        step=np.zeros(0, np.int32),
    )


def build_targets(before, after, supervision, *,
                  entity_table: int = E_TABLE,
                  transition_weight: float = 4.0) -> ConditionEffectBatch:
    """Flatten one adjacent-frame TransitionSupervision into head targets."""
    labels = np.asarray(supervision.labels)
    mask = np.asarray(supervision.mask, bool)
    before_labels = np.asarray(before.arrays[LABEL])
    before_known = np.asarray(before.arrays[KNOWN], bool)
    if labels.shape != mask.shape or labels.shape != before_labels.shape:
        raise ValueError("condition tensors disagree in shape")
    contexts = before.audit["contexts"]
    step = int(before.audit.get("boundary", {}).get("step", -1))
    rows = []
    keys = []
    target_ids = []
    for i, r, k, c in np.argwhere(mask):
        i, r, k, c = int(i), int(r), int(k), int(c)
        target = int(labels[i, r, k, c])
        if target not in (0, 1):
            raise ValueError("supervised target must be known 0/1")
        known_before = bool(before_known[i, r, k, c])
        before_value = int(before_labels[i, r, k, c])
        if before_value not in (0, 1):
            before_value = 0
        changed = bool(known_before and before_value != target)
        rows.append((
            _stable_hash(contexts[i]["key"]) % entity_table,
            r,
            k,
            c,
            float(before_value),
            float(target),
            changed,
            float(transition_weight if changed else 1.0),
            known_before,
        ))
        keys.append(str(contexts[i]["key"]))
        target_ids.append(str(contexts[i].get("target_id", contexts[i]["key"])))
    if not rows:
        return _empty()
    array = np.asarray(rows)
    return ConditionEffectBatch(
        entity=array[:, 0].astype(np.int32),
        robot=array[:, 1].astype(np.int32),
        skill=array[:, 2].astype(np.int32),
        channel=array[:, 3].astype(np.int32),
        before=array[:, 4].astype(np.float32),
        target=array[:, 5].astype(np.float32),
        mask=np.ones(len(rows), bool),
        delta_mask=array[:, 8].astype(bool),
        change=array[:, 6].astype(bool),
        weight=array[:, 7].astype(np.float32),
        keys=tuple(keys),
        target_ids=tuple(target_ids),
        step=np.full(len(rows), step, np.int32),
    )


def build_targets_from_pairs(pairs: Iterable, **kwargs) -> ConditionEffectBatch:
    """Build targets from (before, after) TensorBatch pairs."""
    from graph_scorer.c3.planning.feasibility_tensor import transition_supervision

    batches = []
    for before, after in pairs:
        supervision = transition_supervision(before, after)
        batches.append(build_targets(before, after, supervision, **kwargs))
    if not batches:
        return _empty()
    fields = ("entity", "robot", "skill", "channel", "before", "target",
              "mask", "delta_mask", "change", "weight", "step")
    return ConditionEffectBatch(
        **{name: np.concatenate([getattr(batch, name) for batch in batches])
           for name in fields},
        keys=tuple(key for batch in batches for key in batch.keys),
        target_ids=tuple(
            target_id for batch in batches for target_id in batch.target_ids),
    )


def class_balance(batch: ConditionEffectBatch):
    """Per-channel inverse-frequency positive/negative weights."""
    positive = np.zeros(len(CHANNELS), np.float64)
    negative = np.zeros(len(CHANNELS), np.float64)
    for index in range(len(batch)):
        if not batch.mask[index]:
            continue
        channel = int(batch.channel[index])
        if batch.target[index] > 0.5:
            positive[channel] += 1.0
        else:
            negative[channel] += 1.0
    total = positive + negative
    both = (positive > 0) & (negative > 0)
    alpha_pos = np.where(both, negative / np.maximum(total, 1.0), 0.5)
    return alpha_pos.astype(np.float32), (1.0 - alpha_pos).astype(np.float32)


def delta_class_balance(batch: ConditionEffectBatch):
    positive = float(np.sum(batch.delta_mask & batch.change))
    negative = float(np.sum(batch.delta_mask & ~batch.change))
    total = positive + negative
    alpha_pos = negative / total if positive > 0 and negative > 0 else 0.5
    return np.float32(alpha_pos), np.float32(1.0 - alpha_pos)


def init_params(seed: int = 0, d_z: int = 32, d_action: int = 8,
                hidden: int = 32, embed: int = 8):
    import jax
    import jax.numpy as jnp

    keys = jax.random.split(jax.random.PRNGKey(seed), 10)
    dim = d_z + 4 * embed
    delta_dim = 2 * d_z + d_action + 4 * embed
    return {
        "emb_entity": jax.random.normal(keys[0], (E_TABLE, embed)) * 0.1,
        "emb_robot": jax.random.normal(keys[1], (R_TABLE, embed)) * 0.1,
        "emb_skill": jax.random.normal(keys[2], (10, embed)) * 0.1,
        "emb_channel": jax.random.normal(keys[3], (3, embed)) * 0.1,
        "W1": jax.random.normal(keys[4], (dim, hidden)) * 0.1,
        "b1": jnp.zeros(hidden),
        "W2": jax.random.normal(keys[5], (hidden, hidden)) * 0.1,
        "b2": jnp.zeros(hidden),
        "W3": jax.random.normal(keys[6], (hidden, 1)) * 0.1,
        "b3": jnp.zeros(1),
        "Wd1": jax.random.normal(keys[7], (delta_dim, hidden)) * 0.1,
        "bd1": jnp.zeros(hidden),
        "Wd2": jax.random.normal(keys[8], (hidden, hidden)) * 0.1,
        "bd2": jnp.zeros(hidden),
        "Wd3": jax.random.normal(keys[9], (hidden, 1)) * 0.1,
        "bd3": jnp.zeros(1),
    }


def _embeddings(params, batch):
    import jax.numpy as jnp

    return (
        params["emb_entity"][jnp.asarray(batch.entity)],
        params["emb_robot"][jnp.asarray(batch.robot)],
        params["emb_skill"][jnp.asarray(batch.skill)],
        params["emb_channel"][jnp.asarray(batch.channel)],
    )


def forward(params, z_next, batch: ConditionEffectBatch):
    import jax.numpy as jnp

    entity, robot, skill, channel = _embeddings(params, batch)
    x = jnp.concatenate(
        [jnp.asarray(z_next), entity, robot, skill, channel], axis=-1)
    h = jnp.tanh(x @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    return (h @ params["W3"] + params["b3"]).squeeze(-1)


def forward_delta(params, z_prev, action, z_next,
                  batch: ConditionEffectBatch):
    import jax.numpy as jnp

    entity, robot, skill, channel = _embeddings(params, batch)
    x = jnp.concatenate(
        [jnp.asarray(z_prev), jnp.asarray(action), jnp.asarray(z_next),
         entity, robot, skill, channel], axis=-1)
    h = jnp.tanh(x @ params["Wd1"] + params["bd1"])
    h = jnp.tanh(h @ params["Wd2"] + params["bd2"])
    return (h @ params["Wd3"] + params["bd3"]).squeeze(-1)


def masked_focal_bce(params, z_next, batch: ConditionEffectBatch,
                     alpha_pos=None, alpha_neg=None, gamma: float = 2.0):
    import jax
    import jax.numpy as jnp

    logits = forward(params, z_next, batch)
    target = jnp.asarray(batch.target)
    mask = jnp.asarray(batch.mask)
    weight = jnp.asarray(batch.weight)
    channel = jnp.asarray(batch.channel)
    if alpha_pos is None or alpha_neg is None:
        alpha_pos, alpha_neg = class_balance(batch)
    alpha_pos = jnp.asarray(alpha_pos)
    alpha_neg = jnp.asarray(alpha_neg)
    positive = target > 0.5
    alpha = jnp.where(positive, alpha_pos[channel], alpha_neg[channel])
    probability = jax.nn.sigmoid(logits)
    pt = jnp.where(positive, probability, 1.0 - probability)
    bce = jnp.where(positive, jnp.logaddexp(0.0, -logits),
                    jnp.logaddexp(0.0, logits))
    cell = alpha * jnp.power(1.0 - pt, gamma) * bce
    denominator = jnp.maximum(jnp.sum(jnp.where(mask, weight, 0.0)), 1.0)
    return jnp.sum(jnp.where(mask, weight * cell, 0.0)) / denominator


def delta_focal_bce(params, z_prev, action, z_next,
                    batch: ConditionEffectBatch, alpha_pos=None,
                    alpha_neg=None, gamma: float = 2.0):
    import jax
    import jax.numpy as jnp

    logits = forward_delta(params, z_prev, action, z_next, batch)
    target = jnp.asarray(batch.change, jnp.float32)
    mask = jnp.asarray(batch.delta_mask)
    if alpha_pos is None or alpha_neg is None:
        alpha_pos, alpha_neg = delta_class_balance(batch)
    alpha = jnp.where(target > 0.5, jnp.asarray(alpha_pos),
                      jnp.asarray(alpha_neg))
    probability = jax.nn.sigmoid(logits)
    pt = jnp.where(target > 0.5, probability, 1.0 - probability)
    bce = jnp.where(target > 0.5, jnp.logaddexp(0.0, -logits),
                    jnp.logaddexp(0.0, logits))
    cell = alpha * jnp.power(1.0 - pt, gamma) * bce
    denominator = jnp.maximum(jnp.sum(jnp.where(mask, 1.0, 0.0)), 1.0)
    return jnp.sum(jnp.where(mask, cell, 0.0)) / denominator
