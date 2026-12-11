"""Replay-only probe fields for the condition-effect head.

These spaces are deliberately absent from the policy ``obs_space``.  They
exist only to validate that the Dreamer Replay can carry the future
``[E,R,10,3]`` condition targets without touching the encoder, Set-Actor or
RSSM inputs.  The optional candidate sidecar maps each current (plan, robot)
control to the condition context row that produced its labels.
"""
from __future__ import annotations

import numpy as np
import elements

from .condition_effect_targets import CONDITION_SHAPE


PROBE_SHAPE = CONDITION_SHAPE
PROBE_KEYS = ("condition_target", "condition_mask", "condition_entity_id", "condition_query_id")
CANDIDATE_KEYS = ("condition_candidate_row", "condition_candidate_skill",
                  "condition_candidate_required", "condition_hold_slot")


def _candidate_capacity(candidate_capacity):
    if candidate_capacity is None:
        return None
    capacity = int(candidate_capacity)
    if capacity < 1:
        raise ValueError("candidate capacity must be positive")
    return capacity


def probe_spaces(shape=PROBE_SHAPE, candidate_capacity=None):
    shape = tuple(int(value) for value in shape)
    spaces = {
        "condition_target": elements.Space(np.float32, shape),
        "condition_mask": elements.Space(bool, shape),
        "condition_entity_id": elements.Space(np.int32, (shape[0],)),
        "condition_query_id": elements.Space(np.int32, (shape[0],)),
    }
    capacity = _candidate_capacity(candidate_capacity)
    if capacity is not None:
        spaces.update({
            "condition_candidate_row": elements.Space(
                np.int32, (capacity, shape[1])),
            "condition_candidate_skill": elements.Space(
                np.int32, (capacity, shape[1])),
            "condition_candidate_required": elements.Space(
                bool, (capacity, shape[1])),
            "condition_hold_slot": elements.Space(bool, (capacity,)),
        })
    return spaces


def dummy_step(shape=PROBE_SHAPE, candidate_capacity=None):
    shape = tuple(int(value) for value in shape)
    row = {
        "condition_target": np.zeros(shape, np.float32),
        "condition_mask": np.zeros(shape, bool),
        "condition_entity_id": np.zeros(shape[0], np.int32),
        "condition_query_id": np.zeros(shape[0], np.int32),
    }
    capacity = _candidate_capacity(candidate_capacity)
    if capacity is not None:
        row.update({
            "condition_candidate_row": np.full((capacity, shape[1]), -1, np.int32),
            "condition_candidate_skill": np.full((capacity, shape[1]), -1, np.int32),
            "condition_candidate_required": np.zeros((capacity, shape[1]), bool),
            "condition_hold_slot": np.zeros(capacity, bool),
        })
    return row


def inject_probe_row(row, shape=PROBE_SHAPE, candidate_capacity=None):
    """Copy a transition row and add dummy replay-only probe fields."""
    row = dict(row)
    keys = set(PROBE_KEYS)
    capacity = _candidate_capacity(candidate_capacity)
    if capacity is not None:
        keys.update(CANDIDATE_KEYS)
    if keys & set(row):
        raise ValueError("probe fields must not overwrite existing targets")
    row.update(dummy_step(shape, capacity))
    return row
