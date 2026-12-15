"""Explicit joint interventions for C1. No future observations enter the RSSM."""
import numpy as np
from graph_scorer.c3.planning.feasibility_contract import SKILLS, INTERACTION_SKILLS


def joint_actions(origin_frame, obs, interventions, *, allow_unseen=False, typed=False):
    """Resolve every robot independently. Unknown controls encode a skill.

    In typed mode, higher digits carry a within-action same-target bitset.
    No target IDs, coordinates or future state are fed to the network.

    Identity matching is exact here. Spatial correspondences computed for
    supervision must never be used to choose a future action's input features.
    """
    if typed and not allow_unseen:
        raise ValueError('typed fallback requires allow_unseen')
    ids = tuple(origin_frame.robot_ids)
    roster = set(ids)
    origin = {c.key: i for i, c in enumerate(origin_frame.contexts) if c.matchable}
    entities = obs['nsr_template_entity']
    skills = obs['nsr_template_skill']
    mapped = obs['nsr_template_mapped']
    valid = obs['nsr_template_candidate_valid']
    actions = np.full((len(interventions), len(ids)), -1, np.int32)
    reasons = []
    unknown = np.zeros_like(actions, bool)
    for j, (frame, plan) in enumerate(interventions):
        controls = {c.robot_id: c for c in plan.controls}
        if (frame.boundary.episode_id != origin_frame.boundary.episode_id or
                frame.boundary.step != origin_frame.boundary.step + j + 1 or
                tuple(frame.robot_ids) != ids or len(plan.controls) != len(ids) or
                set(controls) != roster):
            reasons.append('episode_boundary_or_robot_mismatch')
            continue
        by_binding = {c.binding_id: c for c in frame.contexts}
        reason = ''
        for r, robot in enumerate(ids):
            control = controls[robot]
            arm = control.arm.value
            if arm == 'HOLD':
                actions[j, r] = 0
                continue
            ctx = by_binding.get(control.binding_id)
            if ctx is None or ctx.skill != arm or ctx.target_id != control.target_id:
                reason = 'invalid_control_reference'
                break
            skill = SKILLS.index(arm)
            row = origin.get(ctx.key) if ctx.matchable else None
            if row is None:
                if not allow_unseen:
                    reason = 'action_context_absent_from_origin'
                    break
                unknown[j, r] = True
                peers = 0
                if typed and control.target_id:
                    peers = sum(1 << i for i, other in enumerate(ids)
                                if controls[other].target_id == control.target_id)
                actions[j, r] = -2 - skill - len(SKILLS) * peers
                continue
            candidates = np.flatnonzero(valid & mapped[:, r] & (entities[:, r] == row)
                                        & (skills[:, r] == skill) & (mapped.sum(-1) == 1))
            if len(candidates) != 1:
                reason = 'missing_or_ambiguous_template'
                break
            actions[j, r] = candidates[0]
        reasons.append(reason)
    return dict(actions=actions, valid=(actions != -1).all(-1), reasons=reasons,
                skill_only=unknown, rollout_mode=('joint_typed' if typed else
                    'joint_origin_with_unknown' if allow_unseen else 'joint_origin'))


def compose_joint(obs, slots):
    """Gather one row per robot, producing one joint descriptor per time step."""
    import jax.numpy as jnp
    from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS, KINDS, RESOURCE_FIELDS
    b, steps, r = slots.shape
    batch = jnp.arange(b)[:, None, None]
    robot = jnp.arange(r)
    ok = obs['nsr_template_candidate_valid']
    safe = jnp.clip(slots, 0, ok.shape[-1]-1)
    def take(key):
        return obs['nsr_template_' + key][batch, safe, robot]
    hold = SKILLS.index('HOLD')
    code = jnp.maximum(-2 - slots, 0)
    peers, arm = divmod(code, len(SKILLS))
    same_target = ((peers[..., None] >> robot) & 1).astype(bool)
    typed = (peers > 0) & (peers < (1 << r)) & (((peers >> robot) & 1) != 0)
    missing = (slots <= -2) & ((peers == 0) | typed) & (arm != hold)
    valid = missing | ((slots >= 0) & (slots < ok.shape[-1]) & ok[batch, safe]
                       & ((slots == 0) | take('mapped')))
    skill = jnp.where(missing, arm, take('skill'))
    entity = jnp.where(missing, -1, take('entity'))
    bound = take('mapped') & ~missing
    active = skill != hold
    valid &= ~active | obs['nsr_robot_present'][:, None, :]
    pool = {'candidate_valid': valid.all(-1)}
    for stem, known, value in [('semantic', 'semantic', 'semantics'),
                                ('route', 'route', 'route_summary'),
                                ('state', 'state', 'known_state')]:
        k = 'candidate_' + value
        selected = take(k)
        mask = take('candidate_' + known + '_known')
        applicable = take('candidate_' + stem + '_applicable')
        fallback = jnp.zeros_like(selected)
        flags = jnp.zeros_like(mask)
        if stem == 'semantic':
            target = SEMANTIC_FIELDS.index('target_applicable')
            fallback = fallback.at[..., :len(SKILLS)].set(
                (skill[..., None] == jnp.arange(len(SKILLS))).astype(selected.dtype))
            fallback = fallback.at[..., target].set(1)
            flags = flags.at[..., :len(SKILLS)].set(True).at[..., target].set(True)
            # Only binding types implied by the planning bridge are supplied.
            # Leave ambiguous static, pose, role and task attributes masked.
            kind = jnp.full_like(skill, -1)
            for name, binding in [('ASSIGN_FRONTIER', 'FRONTIER'),
                                  ('TRAVERSE_STAIR', 'PORTAL'),
                                  *((x, 'SEMANTIC_TRACK') for x in INTERACTION_SKILLS)]:
                kind = jnp.where(skill == SKILLS.index(name), KINDS.index(binding), kind)
            start = SEMANTIC_FIELDS.index('binding_kind:' + KINDS[0])
            span = slice(start, start + len(KINDS))
            known_type = typed & (kind >= 0)
            fallback = fallback.at[..., span].set(
                known_type[..., None] & (kind[..., None] == jnp.arange(len(KINDS))))
            flags = flags.at[..., span].set(known_type[..., None])
        pool[k] = jnp.where(missing[..., None], fallback, selected)
        pool['candidate_' + known + '_known'] = jnp.where(missing[..., None], flags, mask)
        pool['candidate_' + stem + '_applicable'] = jnp.where(missing[..., None], True, applicable)
    # Robot-local resources come from the origin. Cross-robot conflicts
    # remain unknown unless one participant holds or a joint menu row exists.
    diagonal = jnp.eye(r, dtype=bool)
    idle = ~active[..., :, None] | ~active[..., None, :]
    pair = idle[..., None] | diagonal[..., None]
    for key in ('candidate_resource_mask','candidate_resource_known'):
        raw = take(key)
        pool[key] = jnp.where(idle[..., None], key.endswith('known'),
                               jnp.where(pair & ~missing[..., None, None], raw, 0))
    # Equality is a relation between the commanded targets, independent
    # of geometry. Never infer corridor or conflict information from it.
    field = RESOURCE_FIELDS.index('same_target')
    available = typed[..., :, None] | typed[..., None, :]
    equal = same_target | jnp.swapaxes(same_target, -2, -1)
    for key, value in [('candidate_resource_mask', equal),
                       ('candidate_resource_known', True)]:
        raw = pool[key]
        pool[key] = raw.at[..., field].set(jnp.where(available, value, raw[..., field]))
    pool['candidate_unknown'] = (missing.any(-1) | (active.sum(-1)>1)
                                 | obs['nsr_template_candidate_unknown'][batch,safe].any(-1))
    # Exact joint actions already in the origin menu have measured pair facts.
    same = ((obs['nsr_candidate_skill'][:, None] == skill[:, :, None]) &
            (obs['nsr_candidate_entity'][:, None] == entity[:, :, None]) &
            (obs['nsr_candidate_mapped'][:, None] == bound[:, :, None])).all(-1)
    same &= obs['candidate_valid'][:, None] & ~missing.any(-1)[..., None]
    use = (same.sum(-1) == 1) & (active.sum(-1) > 1)
    for key, x in pool.items():
        orig = obs[key][jnp.arange(b)[:, None], same.argmax(-1)]
        pool[key] = jnp.where(use.reshape((b, steps) + (1,)*(x.ndim-2)), orig, x)
    tags = dict(obs, nsr_template_skill=skill, nsr_template_mapped=bound,
                nsr_template_entity=entity)
    return pool, tags, missing.any(-1)
