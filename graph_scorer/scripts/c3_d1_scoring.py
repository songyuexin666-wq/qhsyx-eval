"""Scale-aware D1 Dev policy. No episode identifiers or simulator truth."""
import jax
import jax.numpy as jnp
from c3_semantic_set import descriptor_tiebreak
from c3_nsr_policy import legal_shortlist


def calibrated_scores(scores, valid, probability, evidence, weight, *,
                      hold=None, ready=None, return_parts=False):
    """D1 only. Express soft costs in units of within-menu standard deviation.

    A geometric feasibility estimate is not a calibrated failure frequency.
    Discount its contribution until the KB records negative evidence. In
    imagination compare active templates against each other, not against a
    fictitious perfect-execution observation for doing nothing.
    """
    scores = jnp.asarray(scores, jnp.float32)
    p = jax.lax.stop_gradient(probability)
    valid = valid & jnp.isfinite(scores) & jnp.isfinite(p) & (p >= 0) & (p <= 1)
    positive = valid & (p > 0)
    count = jnp.maximum(positive.sum(-1, keepdims=True), 1)
    mean = jnp.where(positive, scores, 0.).sum(-1, keepdims=True) / count
    centered = jnp.where(positive, scores - mean, 0.)
    sigma = jax.lax.stop_gradient(jnp.sqrt((centered**2).sum(-1, keepdims=True) / count))
    # A tiny floor only distinguishes equal scores. Zero probabilities retain
    # the conservative legacy penalty even if the menu has no score spread.
    scale = jnp.maximum(sigma, 1e-6)
    failure = jax.lax.stop_gradient(jnp.clip(evidence, 0., 1.))
    base = 1.
    if hold is not None:
        base = jnp.max(jnp.where(positive & ~hold, p, 0.), -1, keepdims=True)
    uncertainty = jnp.maximum(base - p, 0.)
    if hold is not None:
        uncertainty = jnp.where(hold, 0., uncertainty)
    cost = weight * uncertainty * (.25 + .75 * failure) + failure
    # Soft preference only for delivered, prerequisite-ready task controls.
    # It vanishes below the KB prior, never bypasses menu validity, and
    # cannot outweigh a large return deficit. No task IDs or simulator state.
    bonus = 0. if ready is None else .35 * ready * p * (failure == 0)
    delta = jnp.where(positive, scale * (bonus - cost), jnp.minimum(-18.5, -8.*scale))
    adjusted = jnp.where(valid, scores + delta, -1e30)
    if return_parts:
        credit = jnp.where(positive, scale * bonus, 0.)
        return adjusted, dict(task_credit=credit, risk_cost=credit-delta)
    return adjusted


def ready_controls(obs):
    from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS, ROUTE_FIELDS
    def flag(key):
        i = SEMANTIC_FIELDS.index(key)
        return (obs['candidate_semantic_known'][..., i] &
                obs['candidate_semantic_applicable'][..., i] &
                (obs['candidate_semantics'][..., i] > .5))
    ready = flag('task_bound') & flag('precedence_ready') & flag('hard_ready')
    for name in ('stalled', 'deadlock_cycle', 'quarantine'):
        i = ROUTE_FIELDS.index(name)
        ready &= ~(obs['candidate_route_known'][..., i] &
                   (obs['candidate_route_summary'][..., i] > .5))
    return ready.any(-1) & obs['candidate_valid']


def fast_shortlist(logits, obs, task_ready=None):
    """Keep the interaction quota, plus one ready noninteraction if requested."""
    valid = jnp.asarray(obs['candidate_valid'], bool)
    if valid.shape[-1] < 8:
        return legal_shortlist(logits, obs)
    interaction = jnp.any(obs['candidate_semantics'][...,4:9] > .5, axis=(-1,-2))
    first, second = descriptor_tiebreak(obs)
    ids = jnp.broadcast_to(jnp.arange(valid.shape[-1],dtype=jnp.int32), valid.shape)
    _,_,_,order = jax.lax.sort((jnp.where(valid,-logits,jnp.inf),first,second,ids),
                                dimension=-1,num_keys=3,is_stable=True)
    take = lambda x,idx: jnp.take_along_axis(x,idx,-1)
    legal = take(valid,order)
    inter = take(interaction,order) & legal
    reserved = inter & (jnp.cumsum(inter,-1)<=4)
    ranks = legal.astype(jnp.int32)
    if task_ready is not None:
        task = legal & ~inter & take(task_ready,order)
        ranks = jnp.where(task & (jnp.cumsum(task,-1)==1),2,ranks)
    priority = jnp.where(reserved,3,ranks)*valid.shape[-1]-ids
    _,indices = jax.lax.top_k(priority,8)
    slots = take(order,indices)
    masks = take(valid,slots)
    # Splitting equal physical descriptors at capacity requires a fallback.
    same = jnp.ones((*slots.shape,valid.shape[-1]),bool)
    for field in (logits,first,second):
        same &= field[...,None,:] == take(field,slots)[...,None]
    remaining = valid & ~jnp.any(slots[...,None]==ids[...,None,:],-2)
    return slots,masks,jnp.any(same & masks[...,None] & remaining[...,None,:],(-2,-1))


def distinct_rescue(score, eligible, keys, k):
    """Match the sequential selector: a tied class consumes one attempt
    and none of its members are returned. No slot-based tie breaking.
    """
    ids = jnp.broadcast_to(jnp.arange(score.shape[-1],dtype=jnp.int32), score.shape)
    value, first, second, order = jax.lax.sort(
        (jnp.where(eligible,-score,jnp.inf), *keys, ids), dimension=-1, num_keys=3)
    same = ((value[...,1:]==value[...,:-1]) & (first[...,1:]==first[...,:-1])
            & (second[...,1:]==second[...,:-1]))
    edge = jnp.ones_like(value[...,:1], bool)
    start = jnp.concatenate([edge, ~same], -1)
    end = jnp.concatenate([~same, edge], -1)
    keep = start & end & (jnp.cumsum(start,-1) <= k)
    # Invert the sorting permutation. Each destination is written once.
    n = eligible.shape[-1]
    flat = order.reshape(-1,n)
    selected = jnp.zeros_like(flat, bool).at[jnp.arange(flat.shape[0])[:,None],flat].set(
        keep.reshape(-1,n), unique_indices=True)
    return eligible & selected.reshape(eligible.shape)


def lazy_template_pool(obs, condition, tau, mode, k):
    """Skip eight repeated descriptor reductions if no row needs rescue."""
    from c3_condition_effect import imagined_template_pool
    pool, result = imagined_template_pool(obs, condition, tau, recover=True,
                                          score_mode=mode, fallback_topk=0)
    hold = obs['nsr_template_hold'] & obs['nsr_template_candidate_valid']
    valid = pool['candidate_valid']
    rescue = valid & ~hold & result['strict_empty'][...,None]

    def limit(mask):
        keys = ((obs['_d1_key1'],obs['_d1_key2']) if '_d1_key1' in obs else
                descriptor_tiebreak(dict(pool,candidate_valid=obs['nsr_template_candidate_valid'])))
        chosen = distinct_rescue(result['gate_score'],mask,keys,k)
        return (valid & ~mask) | chosen

    valid = jax.lax.cond(rescue.any(),limit,lambda _:valid,rescue)
    empty = ~jnp.any(valid & ~hold,-1)
    recovered = result['strict_empty'] & ~empty
    return (dict(pool,candidate_valid=jnp.where(empty[...,None],hold,valid)),
            dict(result, fallback_hold=empty, soft_fallback=recovered, recovered=recovered))
