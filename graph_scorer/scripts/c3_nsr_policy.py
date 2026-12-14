"""Numeric-only cooperation summaries and bounded legal candidate selection."""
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
    ambiguous=jnp.zeros(valid.shape[:-1],bool)
    for index in range(8):
        eligible=(remaining & interaction if index<4 else remaining)
        # Fewer than four interactions: fill remaining capacity from all legal.
        eligible=jnp.where(jnp.any(eligible,-1,keepdims=True),eligible,remaining)
        available=jnp.any(eligible,-1)
        slot,tied=semantic_argmax(logits,dict(obs,candidate_valid=eligible),keys)
        ambiguous=ambiguous | (available & tied)
        slots.append(slot);masks.append(available)
        remaining=remaining & ~(jnp.arange(valid.shape[-1])==slot[...,None])
    return jnp.stack(slots,-1),jnp.stack(masks,-1),ambiguous

def threshold_templates(pool, result, obs, tau):
    """Rebuild from structural validity, so tau can move below as well as above .5."""
    structural=obs['nsr_template_candidate_valid']
    hold=obs['nsr_template_hold'] & structural
    valid=structural & (result['rule_prob']>=tau)
    empty=~jnp.any(valid & ~hold,-1)
    return (dict(pool,candidate_valid=jnp.where(empty[...,None],hold,valid)),
            dict(result,empty_mask=empty,fallback_hold=empty))


def risk_adjusted_return(returns, slots, scores, risk_weight):
    """Include first-step execution risk once in J, independent of future discounts."""
    if 'execution_probability' not in scores or risk_weight==0:
        return returns
    prob=jnp.take_along_axis(scores['execution_probability'],slots,-1)
    return returns + risk_weight*jnp.log(jnp.clip(prob,1e-8,1.))
