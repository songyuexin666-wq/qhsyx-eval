"""Optional train-only calibration for the reachable channel in C1 rollouts."""
import numpy as np
from graph_scorer.c3.planning.feasibility_contract import SKILLS
from graph_scorer.c3.planning.candidate_semantics import ROUTE_FIELDS

SCHEMA = 'c1_route_transitions_v1'
N = 12


def validate_counts(payload):
    if payload.get('schema') != SCHEMA:
        raise ValueError('wrong route calibration schema')
    table = np.asarray(payload['counts'])
    if (table.shape != (N, 2, 2) or table.dtype.kind not in 'iu'
            or np.any(table < 0) or np.any(table > 2**31 - 1)):
        raise ValueError('expected nonnegative route counts [12,2,2]')
    return table


def route_groups(xp, obs, plan, template):
    """One group per origin entity/robot. Never read future route geometry."""
    prefix = 'nsr_template_' if template else 'nsr_candidate_'
    actions = xp.take_along_axis(obs[prefix + 'skill'], plan[..., None, None], -2)[..., 0, :]
    present = obs['nsr_robot_present']
    navigation = (SKILLS.index('ASSIGN_FRONTIER'), SKILLS.index('ASSIGN_STATIC'))
    move = xp.any(((actions == navigation[0]) | (actions == navigation[1])) & present, -1)
    opening = xp.any((actions == SKILLS.index('OPEN')) & present, -1)
    action = xp.where(opening, 2, move.astype(xp.int32))
    # current_templates packs a HOLD then one slot per (entity, robot).
    route = obs['nsr_template_candidate_route_summary']
    known = obs['nsr_template_candidate_route_known']
    e, r = obs['nsr_entity_present'].shape[-1], present.shape[-1]
    if route.shape[-3:-1] != (1 + e*r, r):
        raise ValueError('unexpected template layout')
    robot = xp.arange(r)
    slot = 1 + xp.arange(e)[:, None] * r + robot
    values = route[..., slot, robot, :]
    measured = known[..., slot, robot, :]
    def field(name):
        i = ROUTE_FIELDS.index(name)
        return xp.where(measured[..., i], values[..., i], xp.nan)
    clear = ((field('delivered') > 0) &
             (field('clearance_m') >= field('required_clearance_m')))
    skill = obs['nsr_context_skill']
    nav = (skill == navigation[0]) | (skill == navigation[1])
    return action[..., None, None] * 4 + 2 * clear.astype(xp.int32) + nav[..., None].astype(xp.int32)


def fit_counts(episodes):
    """Pool only aligned, known training labels. Axis 1 is old value, axis 2 is change."""
    counts = np.zeros((N, 2, 2), np.int64)
    for obs, plans, labels, mask in episodes:
        valid = mask[..., 0] & obs['nsr_entity_feasibility_known'][..., 0]
        valid &= obs['nsr_entity_feasibility_applicable'][..., 0]
        valid &= obs['nsr_entity_feasibility_applicability_known'][..., 0]
        valid &= obs['nsr_entity_present'][..., :, None, None] & obs['nsr_robot_present'][..., None, :, None]
        group = route_groups(np, obs, plans, False)
        row, entity, robot, skill = np.where(valid)
        old = obs['nsr_entity_feasibility'][..., 0][valid]
        new = labels[..., 0][valid]
        if not np.isin(old, [0,1]).all() or not np.isin(new, [0,1]).all():
            raise ValueError('invalid known route label')
        np.add.at(counts, (group[row,entity,robot], old.astype(int), (new != old).astype(int)), 1)
    return dict(schema=SCHEMA, counts=counts.tolist())


def calibrate_reach(logits, obs, plan, template, previous, counts, retry=None, retry_scale=1., *, events=None):
    """Use two neural pseudo-observations per group. Zero support preserves the model."""
    import jax
    import jax.numpy as jnp
    groups = route_groups(jnp, obs, plan, template)
    stats = jnp.asarray(counts, jnp.float32).reshape(N,2,2)[groups]
    old = (obs['nsr_entity_feasibility'] if previous is None else previous)[..., 0]
    current = logits['condition'][..., 0]
    def posterior(index, key):
        n = stats[..., index, :].sum(-1)[..., None]
        k = stats[..., index, 1, None]
        return (k + 2 * jax.nn.sigmoid(logits[key][..., 0])) / (n + 2)
    up = posterior(0, 'unlock')
    down = posterior(1, 'block')
    p = (1 - old) * up + old * (1 - down)
    unlock = (1 - old) * up
    block = old * down
    if retry is not None:
        scale = jnp.where(retry[..., None, None, None], retry_scale, 1.)
        # Only the positive net change is discounted on a repeated attempt.
        # Preserve the block flow so the two events still explain the state.
        unlock = jnp.where(p > old, block + scale * (unlock - block), unlock)
        p = jnp.where(p > old, old + scale * (p - old), p)
    p = jnp.clip(p, 1e-6, 1-1e-6)
    keep = (obs['nsr_entity_feasibility_known'][..., 0]
            & obs['nsr_entity_feasibility_applicable'][..., 0]
            & obs['nsr_entity_feasibility_applicability_known'][..., 0]
            & obs['nsr_entity_present'][..., :, None, None]
            & obs['nsr_robot_present'][..., None, :, None]
            & (stats.sum((-1,-2))[..., None] > 0))
    adjusted = jnp.where(keep, jnp.log(p) - jnp.log1p(-p), current)
    result = dict(logits, condition=logits['condition'].at[..., 0].set(adjusted))
    if events is None:
        return result
    return result, {
        key: events[key].at[..., 0].set(jnp.where(keep, change, events[key][..., 0]))
        for key, change in [('unlock', unlock), ('block', block)]
    }


def open_attempts(obs, plan, template, seen):
    """Track mapped OPENs within one imagined rollout, using origin slots only.

    Navigation/repositioning clears the seen failure memory for that robot so
    a retry after changing approach is not discounted as an original-route
    retry. Only an uninterrupted repeat on the same origin target is repeated.
    """
    import jax.numpy as jnp
    prefix = 'nsr_template_' if template else 'nsr_candidate_'
    def select(field):
        return jnp.take_along_axis(obs[prefix + field], plan[..., None, None], -2)[..., 0, :]
    arm = select('skill')
    present = obs['nsr_robot_present']
    active = (arm != SKILLS.index('HOLD')) & present
    navigation = (SKILLS.index('ASSIGN_FRONTIER'), SKILLS.index('ASSIGN_STATIC'))
    moved = active & ((arm == navigation[0]) | (arm == navigation[1]))
    seen = seen & ~moved[..., None, :]
    opened = active & (arm == SKILLS.index('OPEN')) & select('mapped')
    entity = select('entity')
    same = jnp.arange(seen.shape[-2])[:, None] == entity[..., None, :]
    attempts = same & opened[..., None, :]
    repeated = jnp.any(seen & attempts, axis=(-2,-1)) & (active.sum(-1) == 1)
    return seen | attempts, repeated


def failed_open_mask(audit, delivered):
    """Align earlier OPEN outcomes to the current contexts; reset after success."""
    boundary = audit['boundary']
    robots = audit['robot_ids']
    failed = set()
    last = {}
    for row in delivered:
        if row['skill'] != 'OPEN':
            continue
        key = (row['robot_id'], row['target_id'])
        step = row['delivered_step']
        if (row['episode_id'] != boundary['episode_id'] or step > boundary['step']
                or step != row['before_step'] + 1 or step <= last.get(key, 0)
                or key[0] not in robots or not key[1]):
            raise ValueError('invalid OPEN receipt history')
        last[key] = step
        if row['status'] == 'failed':
            failed.add(key)
        elif row['status'] == 'completed':
            failed.discard(key)
    mask = np.zeros((len(audit['contexts']), len(robots)), bool)
    for i, context in enumerate(audit['contexts']):
        if context['matchable'] and context['skill'] == 'OPEN':
            for j, robot in enumerate(robots):
                mask[i, j] = (robot, context['target_id']) in failed
    return mask


def open_history_at_origins(audits, receipts, entity_capacity, *,
                            delivered_xy=None, retry_radius_m=0.1):
    """Build [time, entity, robot] masks for one episode before open-loop rollouts.

    Optional delivered_xy[t] maps robot IDs to observed map-plane coordinates
    at boundary t. Compare with the delivered position at the failed receipt's
    boundary (delivered_step), so movement before the failed action does not
    clear the memory; a later departure still does. Missing poses preserve
    failure memory. Look up each target again in the origin roster; binding
    IDs can change.
    """
    if not np.isfinite(retry_radius_m) or retry_radius_m < 0:
        raise ValueError('invalid retry radius')
    if delivered_xy is not None and len(delivered_xy) != len(audits):
        raise ValueError('positions must align with origins')
    if not audits:
        raise ValueError('missing origin audits')
    episode = audits[0]['boundary']['episode_id']
    robots = tuple(audits[0]['robot_ids'])
    result = np.zeros((len(audits), entity_capacity, len(robots)), bool)
    by_step = {}
    for row in receipts:
        if row['skill'] != 'OPEN':
            continue
        if row['episode_id'] != episode:
            raise ValueError('mixed receipt episodes')
        step = row['delivered_step']
        if step < 1 or step != row['before_step'] + 1:
            raise ValueError('invalid OPEN delivery time')
        by_step.setdefault(step, []).append(row)
    latest = {}
    def pose(t, robot):
        xy = delivered_xy[t].get(robot)
        if xy is None:
            return None
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('invalid delivered position')
        return xy

    for t, audit in enumerate(audits):
        boundary = audit['boundary']
        if (boundary['episode_id'] != episode or boundary['step'] != t
                or tuple(audit['robot_ids']) != robots
                or len(audit['contexts']) > entity_capacity):
            raise ValueError('invalid origin sequence')
        updates = by_step.get(t, ())
        if updates:
            failed_open_mask(audit, updates)
        for row in updates:
            key = row['robot_id'], row['target_id']
            if row['status'] == 'failed':
                latest[key] = row
            elif row['status'] == 'completed':
                latest.pop(key, None)
        retained = []
        for (robot, _), row in latest.items():
            if delivered_xy is not None:
                before, now = pose(row['delivered_step'], robot), pose(t, robot)
                if before is not None and now is not None:
                    if np.linalg.norm(now - before) > retry_radius_m + 1e-6:
                        continue
            retained.append(row)
        result[t, :len(audit['contexts'])] = failed_open_mask(audit, retained)
    return result
