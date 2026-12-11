"""Map predicted [E,R,10,3] conditions onto observed candidate plans.

The mapping is built from the same policy-visible EntityContext roster that
produced the condition tensor.  Graph/menu indices never enter the model: the
sidecar stores the context row and skill for each (plan, robot) control.

Only controls that require a physical target are certified.  HOLD/KEEP are
non-required by contract.  A candidate is masked only when every required
control maps to a known condition row; otherwise the observed compiler mask is
kept, so missing evidence is never converted into a false negative.
"""
from dataclasses import dataclass

import numpy as np

from ..planning.contracts import RequestArm
from ..planning.feasibility_contract import CHANNELS, SKILLS

TARGETLESS = (RequestArm.KEEP, RequestArm.HOLD)


@dataclass(frozen=True)
class CandidateConditionMap:
    row: np.ndarray       # int32 [K, R], context row or -1
    skill: np.ndarray     # int32 [K, R], skill index or -1
    required: np.ndarray  # bool  [K, R], control needs a physical target
    hold_slot: np.ndarray # bool  [K], all controls are HOLD

    def __post_init__(self):
        if self.row.shape != self.skill.shape or self.row.shape != self.required.shape:
            raise ValueError("candidate condition arrays must share [K,R] shape")
        if self.hold_slot.shape != (self.row.shape[0],):
            raise ValueError("hold_slot must have shape [K]")
        if self.row.dtype != np.int32 or self.skill.dtype != np.int32:
            raise ValueError("candidate row/skill dtypes must be int32")
        if self.required.dtype != np.bool_ or self.hold_slot.dtype != np.bool_:
            raise ValueError("candidate masks must be bool")


def build_candidate_condition_map(plans, contexts, robot_ids, capacity):
    """Build the replay sidecar for one decision boundary.

    ``contexts`` is the ordered EntityContext list used by the condition
    tensor.  Matching is on (target_id, skill), not on binding or menu order.
    """
    contexts = tuple(contexts)
    robots = tuple(robot_ids)
    if type(capacity) is not int or capacity < len(plans):
        raise ValueError("candidate capacity must cover the delivered menu")
    if not robots or len(set(robots)) != len(robots):
        raise ValueError("unique robot roster required")
    # A target may appear both as a delivered binding and as a compiler task
    # goal for the same skill.  Such a candidate is ambiguous: keep it
    # unmapped so the observed compiler mask is preserved instead of guessing.
    lookup = {}
    for index, context in enumerate(contexts):
        # Auxiliary operator queries are not executable compiler bindings.
        if getattr(context, 'binding_id', '').startswith('operator-query:'):
            continue
        key = (context.target_id, context.skill)
        lookup.setdefault(key, []).append(index)
    row = np.full((capacity, len(robots)), -1, np.int32)
    skill = np.full((capacity, len(robots)), -1, np.int32)
    required = np.zeros((capacity, len(robots)), bool)
    hold_slot = np.zeros(capacity, bool)
    for slot, plan in enumerate(plans):
        controls = {control.robot_id: control for control in plan.controls}
        if set(controls) != set(robots):
            raise ValueError("plan controls must match the robot roster")
        hold_slot[slot] = all(
            control.arm == RequestArm.HOLD for control in plan.controls)
        for j, robot in enumerate(robots):
            control = controls[robot]
            if control.arm in TARGETLESS:
                continue
            required[slot, j] = True
            indices = lookup.get((control.target_id, control.arm.value))
            if not indices or len(indices) != 1:
                continue
            row[slot, j] = indices[0]
            skill[slot, j] = SKILLS.index(control.arm.value)
    return CandidateConditionMap(row, skill, required, hold_slot)


def candidate_channel_probability(logits, rows, skills):
    """Gather [...,E,R,10,3] logits for [...,K,R] candidate controls.

    Returns shape [..., K, R, 3].  Unmapped entries are gathered at index 0
    but must be ignored by the caller through ``required``.
    """
    import jax.numpy as jnp

    logits = jnp.asarray(logits)
    if logits.shape[-2:] != (len(SKILLS), len(CHANNELS)):
        # Shape ends with [R, 10, 3]; keep E and R dynamic.
        raise ValueError("condition logits must end with [R, skills, channels]")
    entities, robots, skills_n, channels = logits.shape[-4:]
    rows = jnp.asarray(rows, jnp.int32)
    skills = jnp.asarray(skills, jnp.int32)
    prefix = jnp.broadcast_shapes(logits.shape[:-4], rows.shape[:-2])
    logits = jnp.broadcast_to(logits, (*prefix, entities, robots, skills_n, channels))
    rows = jnp.broadcast_to(rows, (*prefix, *rows.shape[-2:]))
    skills = jnp.broadcast_to(skills, (*prefix, *rows.shape[-2:]))
    candidates = rows.shape[-2]
    if candidates != skills.shape[-2] or rows.shape[-1] != robots:
        raise ValueError("candidate rows must be [K,R] matching the condition robot axis")
    e = jnp.clip(rows, 0, entities - 1)
    s = jnp.clip(skills, 0, skills_n - 1)
    r = jnp.broadcast_to(jnp.arange(robots, dtype=jnp.int32), rows.shape)
    flat = logits.reshape((*prefix, entities * robots * skills_n, channels))
    index = (e * robots + r) * skills_n + s
    candidates = rows.shape[-2]
    flat = jnp.broadcast_to(
        flat[..., None, None, :, :],
        (*prefix, candidates, robots, entities * robots * skills_n, channels))
    gathered = jnp.take_along_axis(
        flat, index[..., None, None], axis=-2)
    return gathered[..., 0, :]


def candidate_condition_mask(channel_logits, mapping, observed_valid,
                             threshold=0.5, fallback_hold=True):
    """Return (valid, empty_before_fallback, fallback_used).

    ``channel_logits`` is [..., K, R, 3]; ``observed_valid`` is [..., K].
    """
    import jax.numpy as jnp

    if not 0.0 < float(threshold) < 1.0:
        raise ValueError("condition mask threshold must be in (0,1)")
    probability = jax_sigmoid(channel_logits)
    feasible = jnp.min(probability, -1) >= threshold
    row = jnp.asarray(mapping.row, jnp.int32)
    skill = jnp.asarray(mapping.skill, jnp.int32)
    required = jnp.asarray(mapping.required, bool)
    mapped = (row >= 0) & (skill >= 0)
    certified = jnp.all((~required) | mapped, -1)
    control_ok = (~required) | (mapped & feasible)
    predicted = jnp.all(control_ok, -1)
    observed = jnp.asarray(observed_valid, bool)
    hold = jnp.broadcast_to(jnp.asarray(mapping.hold_slot, bool), observed.shape)
    valid = observed & (~certified | predicted)
    # Empty means no non-HOLD candidate survived the feasibility forecast.
    empty = ~jnp.any(valid & ~hold, -1)
    if fallback_hold:
        fallback = empty & jnp.any(hold, -1)
        valid = valid | (empty[..., None] & hold)
    else:
        fallback = jnp.zeros_like(empty)
        valid = valid | empty[..., None]
    return valid, empty, fallback


def jax_sigmoid(value):
    import jax
    return jax.nn.sigmoid(value)
