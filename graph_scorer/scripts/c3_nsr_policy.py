"""Numeric-only cooperation summaries and bounded legal candidate selection."""
import jax
import jax.numpy as jnp
from c3_semantic_set import semantic_argmax, descriptor_tiebreak

COOPERATION_SCHEMA = 'robot_condition_critic_summary_v2'
SUMMARY_WIDTH = 33  # R3 x (pass C3, blocked C3, unknown C3, interaction, coverage).


def condition_summary(obs, probability=None):
    present=(obs['nsr_entity_present'][..., :,None,None,None]
             & obs['nsr_robot_present'][...,None,:,None,None])
    # Only the entity's declared skill is in scope. Missing applicability is
    # potential applicability, whereas explicitly known N/A is neutral.
    declared=(jnp.arange(10)[...,None] ==
              obs['nsr_context_skill'][..., :,None,None,None])
    scope_channels=present & declared
    app_known=obs['nsr_entity_feasibility_applicability_known']
    app_value=obs['nsr_entity_feasibility_applicable']
    known_na=scope_channels & app_known & ~app_value
    applicable=scope_channels & ~known_na
    known_applicable=scope_channels & app_known & app_value
    known=known_applicable & obs['nsr_entity_feasibility_known']
    if probability is None:
        p=jnp.where(known,obs['nsr_entity_feasibility'],.5)
    else:
        p=jnp.asarray(probability,jnp.float32)
        known=known_applicable
    count=jnp.maximum(applicable.sum((-4,-2)),1)
    passed=jnp.where(known,p,0.).sum((-4,-2))/count
    blocked=jnp.where(known,1-p,0.).sum((-4,-2))/count
    unknown=(applicable & ~known).sum((-4,-2))/count
    # Joint channel conjunction for each robot's interaction variants. Unknown
    # channels stay explicit in coverage instead of becoming negative facts.
    interaction=jnp.array([False,False,False,False,True,True,True,True,True,False])
    scope=jnp.any(applicable,-1) & interaction
    support_known=obs['nsr_skill_avail_known'][...,None,:,:]
    support=obs['nsr_skill_avail'][...,None,:,:]
    blocked_condition=jnp.any(known & (p==0),-1)
    complete=scope & (blocked_condition | (support_known & ((support==0) |
        jnp.all(known | ~applicable,-1))))
    ready=jnp.prod(jnp.where(applicable,p,1.),-1)*jnp.where(support_known,support,0.)
    denominator=jnp.maximum(scope.sum((-3,-1)),1)
    executable=jnp.where(complete,ready,0.).sum((-3,-1))/denominator
    coverage=complete.sum((-3,-1))/denominator
    values=jnp.concatenate((passed,blocked,unknown,executable[...,None],coverage[...,None]),-1)
    values=values*obs['nsr_robot_present'][...,None]
    return values.reshape((*values.shape[:-2],SUMMARY_WIDTH)).astype(jnp.float32)


def legal_shortlist(logits, obs):
    """Top8, reserving up to four legal interaction plans; padding is masked."""
    valid=jnp.asarray(obs['candidate_valid'],bool)
    semantic=obs['candidate_semantics'][...,:10]
    interaction=jnp.any(semantic[...,4:9]>.5,axis=(-1,-2)) & valid
    keys=descriptor_tiebreak(obs)
    remaining=valid
    slots=[]; masks=[]
    # Ties inside the shortlist are reranked together. Only a split
    # equivalence class makes membership depend on the menu order.
    for index in range(8):
        eligible=(remaining & interaction if index<4 else remaining)
        # Fewer than four interactions: fill remaining capacity from all legal.
        eligible=jnp.where(jnp.any(eligible,-1,keepdims=True),eligible,remaining)
        available=jnp.any(eligible,-1)
        slot,_=semantic_argmax(logits,dict(obs,candidate_valid=eligible),keys)
        slots.append(slot);masks.append(available)
        remaining=remaining & ~(jnp.arange(valid.shape[-1])==slot[...,None])
    slots,masks=jnp.stack(slots,-1),jnp.stack(masks,-1)
    split=masks[...,None] & remaining[...,None,:]
    for field in (logits,*keys):
        split &= field[...,None,:] == jnp.take_along_axis(field,slots,-1)[...,None]
    return slots,masks,jnp.any(split,axis=(-2,-1))

def _select_topk_mask(score, eligible, pool, k):
    """Select up to k eligible templates using permutation-equivariant tie-breaking."""
    has_desc = isinstance(pool, dict) and 'candidate_semantics' in pool
    keys = descriptor_tiebreak(pool) if has_desc else None
    remaining = eligible
    chosen = jnp.zeros_like(eligible)
    slots = jnp.arange(eligible.shape[-1])
    for _ in range(int(k)):
        avail = jnp.any(remaining, -1, keepdims=True)
        if has_desc:
            slot, ambiguous = semantic_argmax(score, dict(pool, candidate_valid=remaining), keys)
            # A descriptor tie cannot be split by slot. Skip just the tied
            # group, leaving other distinct feasible templates recoverable.
            key_match = jnp.ones_like(remaining)
            for key in keys:
                key_match &= key == jnp.take_along_axis(key,slot[...,None],-1)
            tied = key_match & (score == jnp.take_along_axis(score,slot[...,None],-1))
            remaining &= ~(ambiguous[...,None] & tied)
            avail = avail & ~ambiguous[..., None]
        else:
            slot = jnp.argmax(jnp.where(remaining, score, -jnp.inf), -1).astype(jnp.int32)
        pick = (slots == slot[..., None]) & avail & remaining
        chosen = chosen | pick
        remaining = remaining & ~pick
    return chosen


def threshold_templates(pool, result, obs, tau, *, recover=False,
                        score_mode='conjunction', fallback_topk=0):
    """Gate future templates only. Preserve the raw conjunction for calibration."""
    if score_mode not in ('conjunction', 'geo') or fallback_topk < 0:
        raise ValueError('invalid future gating configuration')
    structural = obs['nsr_template_candidate_valid']
    hold = obs['nsr_template_hold'] & structural
    active = structural & ~hold
    score = result['rule_prob_geo'] if score_mode == 'geo' else result['rule_prob']
    score = jax.lax.stop_gradient(score)
    supported = active & result.get('template_supported', True)
    eligible = supported & jnp.isfinite(score) & (score > 0)
    if recover or score_mode == 'geo' or fallback_topk:
        eligible &= result['weakest_condition'] >= tau / 2
    valid = (hold | eligible) & (score >= tau)
    strict_empty = ~jnp.any(valid & active, -1)
    if recover or fallback_topk:
        best = jnp.max(jnp.where(eligible, score, 0.), -1, keepdims=True)
        rescue = eligible & (score >= tau * best) & strict_empty[..., None]
        if fallback_topk:
            rescue = _select_topk_mask(score, rescue, pool, fallback_topk)
        valid |= rescue
    empty = ~jnp.any(valid & active, -1)
    valid = jnp.where(empty[..., None], hold, valid)
    return (dict(pool, candidate_valid=valid),
            dict(result, empty_mask=strict_empty, fallback_hold=empty, gate_score=score,
                 soft_fallback=strict_empty & ~empty,
                 strict_empty=strict_empty, recovered=strict_empty & ~empty,
                 structural_count=active.sum(-1), supported_count=supported.sum(-1),
                 max_rule=jnp.max(jnp.where(supported, result['rule_prob'], 0.), -1),
                 max_gate=jnp.max(jnp.where(supported, score, 0.), -1)))


def risk_adjusted_return(returns, slots, scores, risk_weight, mode='log'):
    """Include first-step execution risk once in J, independent of future discounts."""
    if mode not in ('log','bounded'):
        raise ValueError('unknown final risk mode')
    if 'execution_probability' not in scores or risk_weight==0:
        return returns
    prob=jnp.take_along_axis(scores['execution_probability'],slots,-1)
    # Clipping before validation would turn +inf into perfectly safe execution.
    prob = jnp.where(jnp.isfinite(prob) & (prob >= 0.) & (prob <= 1.), prob, jnp.nan)
    # Both penalties have the same slope at p=1. Keep zero-probability
    # penalties and nonfinite values unchanged for the existing validity gate.
    if mode == 'bounded':
        penalty = jnp.where(prob > 0, risk_weight*(jnp.clip(prob,0.,1.)-1.),
                            jnp.log(jnp.clip(prob,1e-8,1.)))
        return returns + penalty
    strength = jnp.where(prob > 0,risk_weight,1.)
    return returns + strength*jnp.log(jnp.clip(prob,1e-8,1.))
