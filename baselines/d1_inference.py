"""Frozen-weight Dev inference. No episode metadata or simulator access."""
import math
import numpy as np

from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS, ROUTE_FIELDS, SKILLS


SOURCE = '16d3af4c1575c9c147fbf5675f62f872157d2f93'


class PackedPolicy:
    """Batch-one, single-device inference with one transfer per input dtype.

    Keep the original RSSM, sampling keys, carry layout and finite checks.
    Only export outputs consumed by closed-loop evaluation. The full belief
    and [8,E,R,S,3] forecasts stay off the host.
    """
    def __init__(self, agent):
        import jax
        import jax.numpy as jnp
        if (agent.policy_mesh.size != 1 or jax.process_count() != 1
                or not agent.jaxcfg.enable_policy or agent.pending_sync):
            raise ValueError('packed evaluation requires one frozen policy device')
        self.agent = agent
        groups = {}
        for key, space in agent.obs_space.items():
            groups.setdefault(np.dtype(space.dtype), []).append((key, (1, *space.shape)))
        self.groups = list(groups.items())
        self.device = agent.policy_mesh.devices.flat[0]

        @jax.jit
        def predict(params, seed, carry, arrays):
            obs = {}
            for (_, fields), array in zip(self.groups, arrays, strict=True):
                start = 0
                for key, shape in fields:
                    end = start + int(np.prod(shape))
                    obs[key] = array[start:end].reshape(shape)
                    start = end
            state, act, out = agent._policy(params, seed, agent._stack(carry), obs, 'eval')
            ok = jnp.stack([jnp.all(t) for t in jax.tree.leaves(out['finite'])]).all()
            keep = {key: value for key, value in out.items()
                    if key.startswith('log/') and not key.startswith('log/belief')
                    and key != 'log/nsr_rerank_condition'}
            return agent._split(state), act, keep, ok
        self.predict = predict

    def __call__(self, carry, batch):
        import jax
        agent = self.agent
        if batch.keys() != agent.obs_space.keys():
            raise ValueError('unexpected policy input keys')
        packed = []
        for dtype, fields in self.groups:
            parts = []
            for key, shape in fields:
                value = batch[key]
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f'policy input ABI mismatch: {key}')
                parts.append(value.reshape(-1))
            array = np.concatenate(parts)
            if dtype.kind in 'fc' and not np.isfinite(array).all():
                raise FloatingPointError('nonfinite policy input')
            packed.append(jax.device_put(array, self.device))
        with agent.policy_lock:
            if agent.pending_sync:
                raise ValueError('cannot update a frozen policy')
            with agent.n_actions.lock:
                counter = agent.n_actions.value
                agent.n_actions.value += 1
            seed = agent._seeds(counter, agent.policy_mirrored)
            state, action, logs, finite = self.predict(agent.policy_params, seed, carry, packed)
        action, logs, finite = jax.device_get((action, logs, finite))
        if not finite or not 0 <= int(action['plan'][0]) < len(batch['candidate_valid'][0]):
            raise FloatingPointError('invalid frozen policy output')
        return state, action, logs


class ViewpointMemory:
    """Marginal spatial novelty of delivered search frontiers within the H3 shortlist.

    Count actual observed robot positions, never intended arrivals. A second
    robot visiting the same neighbourhood adds little new search coverage.
    """
    def __init__(self):
        self.visits = []

    def score(self, obs, scores, probability):
        mask = obs['candidate_valid'].astype(bool)
        sem = obs['candidate_semantics']
        def field(name):
            i = SEMANTIC_FIELDS.index(name)
            known = obs['candidate_semantic_known'][..., i] & obs['candidate_semantic_applicable'][..., i]
            return known, sem[..., i]
        def flag(name):
            known, value = field(name)
            return known & (value > .5)
        def route(name):
            i = ROUTE_FIELDS.index(name)
            known = obs['candidate_route_known'][..., i] & obs['candidate_route_applicable'][..., i]
            return np.where(known, obs['candidate_route_summary'][..., i], 0.)

        n = sem.shape[1]
        nodes = obs['graphnodes'].reshape(len(obs['graphmask']), -1)[:n]
        if not np.all((obs['graphtypes'][:n] == 0) & (obs['graphmask'][:n] > .5)):
            raise ValueError('missing delivered robot poses')
        # Raw graph prepends robot nodes, with floor at skill-state offset 1.
        skill_state_width = 26
        poses, floors = nodes[:, :2], nodes[:, 1-skill_state_width]
        self.visits.append(np.column_stack((poses, floors)))
        known_x, dx = field('relative_goal_x')
        known_y, dy = field('relative_goal_y')
        eligible = mask & np.isfinite(scores) & (probability > 0)
        active = (eligible[:, None] & flag('skill:ASSIGN_FRONTIER') & known_x & known_y
                  & flag('task_type:semantic_search') & flag('precedence_ready') & flag('hard_ready')
                  & (route('delivered') > .5) & (route('stalled') == 0)
                  & (route('deadlock_cycle') == 0) & (route('quarantine') == 0))
        gain = np.zeros_like(scores)
        if not active.any():
            return gain
        goals = poses + np.stack((dx, dy), axis=-1)
        seen = np.concatenate(self.visits)
        # The median delivered search distance sets the spatial bandwidth.
        # No target coordinates, detection radii or scene-dependent constants.
        radius = max(float(np.median(np.hypot(dx,dy)[active])), 1e-6)
        def kernel(a, b):
            return np.exp(-np.sum((a-b)**2, axis=-1) / (2 * radius**2))
        ids, robots = np.nonzero(active)
        similarity = kernel(goals[ids,robots,None,:], seen[None,:,:2])
        similarity *= floors[robots,None] == seen[None,:,2]
        overlap = kernel(goals[ids,robots,None,:], goals[ids])
        overlap *= active[ids] & (floors[robots,None] == floors[None,:])
        novel = (1 - similarity.max(axis=1)) / np.maximum(overlap.sum(axis=1), 1)
        repeat = np.maximum(route('repeat_ratio'), route('backtrack_ratio'))
        novel *= 1 - np.clip(repeat[ids,robots], 0, 1)
        np.add.at(gain, ids, novel)
        # One within-menu standard deviation bounds the total search bonus.
        spread = np.std(scores[eligible], dtype=np.float64)
        gain[eligible] *= spread * probability[eligible] / n
        return gain


def audit_choice(obs, logits, slot):
    """Distinguish idle preference from no opportunity and KEEP from HOLD."""
    valid = obs['candidate_valid'].astype(bool)
    hold = (obs['candidate_semantics'][..., SKILLS.index('HOLD')] > .5).all(-1)
    if not valid[slot] or not np.all(np.isfinite(logits[valid])):
        raise ValueError('invalid policy choice or logits')
    weights = np.exp(logits[valid].astype(np.float64) - logits[valid].max())
    weights /= weights.sum()
    return dict(all_hold=bool(hold[slot]), has_alternative=bool((valid & ~hold).any()),
                hold_mass=float(weights[hold[valid]].sum()),
                top_is_hold=bool(hold[valid][weights == weights.max()].all()))


def search_selection(memory, obs, logs, slot):
    """Reorder only valid H3 forecasts. Leave unresolved ties to the existing resolver."""
    before = np.asarray(logs['log/policy_logits'])[0]
    search_idx = SEMANTIC_FIELDS.index('task_type:semantic_search')
    search = ((obs['candidate_semantics'][...,search_idx] > .5)
              & obs['candidate_semantic_known'][...,search_idx]
              & obs['candidate_semantic_applicable'][...,search_idx]
              & (obs['candidate_semantics'][...,SKILLS.index('ASSIGN_FRONTIER')] > .5))
    offered = obs['candidate_valid'] & search.any(axis=1)
    meta = dict(offered=int(offered.sum()))
    if logs['log/nsr_rerank_fallback'][0]:
        return slot, dict(fallback=True, changed=False, **meta)
    prob = np.asarray(logs['log/nsr_decision_probability'])[0]
    forecast = np.zeros_like(obs['candidate_valid'], dtype=bool)
    forecast[logs['log/nsr_rerank_slots'][0][logs['log/nsr_rerank_valid'][0]]] = True
    if not forecast[slot]:
        raise ValueError('selected H3 action has no matched forecast')
    gain = memory.score(obs, before, np.where(forecast, prob, 0.))
    adjusted = before + gain
    best = np.flatnonzero(forecast & (adjusted == adjusted[forecast].max()))
    slot_after = resolve_best(obs, best, slot)
    return slot_after, dict(original=int(slot), changed=slot_after != slot,
        matched=int((offered & forecast).sum()), selected=bool(offered[slot_after]), **meta,
        positive_gains={int(i):float(gain[i]) for i in np.flatnonzero(gain)},
        adjusted=float(adjusted[slot_after]), ambiguous=len(best) != 1)


def resolve_best(obs, finalists, slot):
    if slot in finalists:
        return slot
    if len(finalists) == 1:
        return int(finalists[0])
    from c3_semantic_set import semantic_descriptor_numpy
    keys = [x.astype('<f4').tobytes() for x in semantic_descriptor_numpy(obs)[finalists]]
    if keys.count(min(keys)) != 1:
        raise ValueError('identical joint descriptors in new top-score tie')
    return int(finalists[keys.index(min(keys))])


def marginal_selection(obs, logits, slot):
    """MAP joint skills, then MAP target conditional on the winning skills.

    An idle team has a single realization while a dispatch can distribute
    policy mass over many targets. No reweighting, waiting ban or NSR inputs.
    """
    valid = np.flatnonzero(obs['candidate_valid'])
    scores = logits[valid].astype(np.float64)
    skills = obs['candidate_semantics'][valid, :, :len(SKILLS)] > .5
    if not np.all(skills.sum(-1) == 1) or not np.isfinite(scores).all():
        raise ValueError('invalid joint skill signature or score')
    groups = np.unique(skills.argmax(-1), axis=0, return_inverse=True)[1].reshape(-1)
    mass = np.exp(scores - scores.max())
    total = np.array([math.fsum(mass[groups == i]) for i in range(groups.max()+1)])
    winners = total[groups] == total.max()
    finalists = valid[winners & (scores == scores[winners].max())]
    selected = resolve_best(obs, finalists, slot)
    return selected, dict(original=int(slot), changed=slot != selected,
                          groups=len(total), winning_mass=float(total.max()/mass.sum()))
