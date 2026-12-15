"""Causal, identity-free condition forecasts and independent pure JAX rules.

Rule products are fuzzy conjunction scores, not calibrated success probabilities.
Pure rules live in c3_feasibility_reasoner; no audit IDs become learned features.
"""
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
from c3_feasibility_reasoner import DifferentiableFeasibilityReasoner

NSR_MODEL_SCHEMA = 'c3_condition_effect_single_control_v1'
NSR_BASE_KEYS = (
    'entity_feasibility', 'entity_feasibility_known', 'entity_feasibility_applicable',
    'entity_feasibility_applicability_known', 'entity_present', 'robot_present',
    'skill_avail', 'skill_avail_known', 'candidate_entity', 'candidate_skill',
    'candidate_mapped', 'context_node', 'context_node_valid', 'context_task_node',
    'context_task_node_valid', 'context_skill', 'robot_node')
from graph_scorer.c3.planning.feasibility_tensor import NEXT_TARGET_KEYS as NEXT_KEYS


class ConditionEffectHead(nj.Module):
    units: int = 128

    def __call__(self, latent, entities, robots):
        # Project each source before broadcasting: latent width is never
        # replicated E*R*S times. This is a separable first affine layer.
        clean=lambda x: nn.cast(jnp.sign(x)*jnp.log1p(jnp.abs(x)))
        state=self.sub('state',nn.Linear,self.units)(clean(latent))
        entity=self.sub('entity',nn.Linear,self.units)(clean(entities))
        robot=self.sub('robot',nn.Linear,self.units)(clean(robots))
        skill=self.sub('skill',nn.Linear,self.units)(nn.cast(jnp.eye(10)))
        x=jax.nn.silu(state[...,None,None,None,:]+entity[..., :,None,None,:]+
                      robot[...,None,:,None,:]+skill)
        x=jax.nn.silu(self.sub('layer1',nn.Linear,self.units)(nn.cast(x)))
        logits = self.sub('events',nn.Linear,9)(nn.cast(x)).astype(jnp.float32)
        return dict(condition=logits[...,:3],unlock=logits[...,3:6],block=logits[...,6:9])


def transition_logits(logits, obs, previous=None):
    """Propagate only known applicable beliefs. Unknowns use direct readout."""
    values, known, _, _ = jnp.split(condition_query_inputs(obs), 4, axis=-1)
    p = values if previous is None else previous
    up = jax.nn.sigmoid(logits['unlock'])
    down = jax.nn.sigmoid(logits['block'])
    prob = jnp.clip((1 - p) * up + p * (1 - down), 1e-6, 1 - 1e-6)
    state = jnp.where(known > 0, jnp.log(prob) - jnp.log1p(-prob), logits['condition'])
    return dict(logits, condition=state)


def condition_effect_loss(logits, before, before_mask, target, target_mask, *, transition=False, unweighted=False):
    """Unknown, N/A and padding are removed before BCE and its denominator."""
    valid = jnp.asarray(target_mask,bool)
    pair = valid & jnp.asarray(before_mask,bool)
    y = jnp.where(valid,target,0.).astype(jnp.float32)
    old = jnp.where(pair,before,0.)
    unlock, block = pair & (old==0) & (y==1), pair & (old==1) & (y==0)
    weight = jnp.where(unlock|block,4.,1.)
    def focal(logit,label,mask,weight):
        logit = jnp.where(mask,logit,0.)
        if unweighted:
            bce = jax.nn.softplus(logit) - label * logit
            return jnp.where(mask,bce,0.).sum()/jnp.maximum(mask.sum(),1)
        # Balance each channel over valid cells only. A single observed
        # class keeps weight one; no fabricated negatives or infinities.
        axes=tuple(range(mask.ndim-1))
        positive=(mask & (label>.5)).sum(axes,keepdims=True)
        negative=(mask & (label<=.5)).sum(axes,keepdims=True)
        balanced=(positive>0)&(negative>0)
        count=positive+negative
        alpha=jnp.where(balanced,jnp.where(label>.5,
            count/jnp.maximum(2*positive,1),count/jnp.maximum(2*negative,1)),1.)
        weight=weight*alpha
        pt = jnp.where(label>.5,jax.nn.sigmoid(logit),jax.nn.sigmoid(-logit))
        bce = jax.nn.softplus(logit)-label*logit
        return (jnp.where(mask,(1-pt)**2*bce*weight,0.)).sum()/jnp.maximum(mask.sum(),1)
    up_mask = pair & (old == 0) if transition else pair
    down_mask = pair & (old == 1) if transition else pair
    losses = dict(condition=focal(logits['condition'],y,valid,weight),
        unlock=focal(logits['unlock'],unlock.astype(jnp.float32),up_mask,jnp.where(unlock,4.,1.)),
        block=focal(logits['block'],block.astype(jnp.float32),down_mask,jnp.where(block,4.,1.)))
    metrics = {'nsr/supervised':valid.sum().astype(jnp.float32),
        'nsr/paired':pair.sum().astype(jnp.float32),
        'nsr/unlock_count':unlock.sum().astype(jnp.float32),
        'nsr/block_count':block.sum().astype(jnp.float32)}
    return losses,metrics



def graph_condition_inputs(obs):
    """Routing indices select existing physical graph rows, never ID embeddings."""
    nodes=obs['graphnodes'].reshape((*obs['graphmask'].shape,70))
    def gather(index, valid):
        values=jnp.take_along_axis(nodes,jnp.clip(index,0,nodes.shape[-2]-1)[...,None],-2)
        return jnp.where(valid[...,None],values,0.)
    entity=gather(obs['nsr_context_node'],obs['nsr_context_node_valid'])
    task=gather(obs['nsr_context_task_node'],obs['nsr_context_task_node_valid'])
    robot=gather(obs['nsr_robot_node'],obs['nsr_robot_node']>=0)
    entity=jnp.concatenate((entity,task),-1)*obs['nsr_entity_present'][...,None]
    return entity,robot*obs['nsr_robot_present'][...,None]


def condition_query_inputs(obs):
    """Current delivered conditions only; unknown values carry separate flags.

    Queries stay origin-bound during imagination. These are not next labels,
    entity IDs, candidate positions or predicted execution outcomes.
    """
    appknown=jnp.asarray(obs['nsr_entity_feasibility_applicability_known'],bool)
    applicable=jnp.asarray(obs['nsr_entity_feasibility_applicable'],bool)&appknown
    known=jnp.asarray(obs['nsr_entity_feasibility_known'],bool)&applicable
    values=jnp.where(known,obs['nsr_entity_feasibility'],0.)
    return jnp.concatenate((values,known,applicable,appknown),-1).astype(jnp.float32)


def template_pool(obs):
    from c3_semantic_set import SET_KEYS
    return {key:obs['nsr_template_'+key] for key in SET_KEYS}


def imagined_template_pool(obs, probability):
    pool=template_pool(obs)
    result=DifferentiableFeasibilityReasoner()(
        probability,obs['nsr_entity_feasibility_applicable'],
        obs['nsr_entity_feasibility_applicability_known'],
        jnp.zeros_like(obs['nsr_entity_feasibility_known']),
        obs['nsr_template_entity'],obs['nsr_template_skill'],obs['nsr_template_mapped'],
        obs['nsr_skill_avail'],obs['nsr_skill_avail_known'])
    # Structural support and predicted condition threshold are different masks.
    valid=pool['candidate_valid'] & (result['rule_prob']>=.5)
    hold=obs['nsr_template_hold'] & pool['candidate_valid']
    empty=~jnp.any(valid & ~hold,-1)
    valid=jnp.where(empty[...,None],hold,valid)
    result.update(empty_mask=empty,fallback_hold=empty)
    return dict(pool,candidate_valid=valid),result


def forecast_events(logits, obs, previous):
    """Convert conditional hazards to last-step event probabilities at inference."""
    values, known, _, _ = jnp.split(condition_query_inputs(obs), 4, axis=-1)
    up = jax.nn.sigmoid(logits['unlock'])
    down = jax.nn.sigmoid(logits['block'])
    if previous is None:
        # Unknown starts are excluded by the event label mask. Keep their
        # direct outputs instead of treating an unknown value as a false one.
        return dict(unlock=jnp.where(known > 0, (1 - values) * up, up),
                    block=jnp.where(known > 0, values * down, down))
    unlock = (1 - previous) * up
    block = previous * down
    # Unknown origins use a direct condition readout. Project the two flows
    # onto its feasible interval, preserving their difference as the state delta.
    current = jax.nn.sigmoid(logits['condition'])
    delta = current - previous
    projected = jnp.clip((unlock + block + delta) * .5,
                         jnp.maximum(0., delta), jnp.minimum(1 - previous, current))
    return dict(unlock=jnp.where(known > 0, unlock, projected),
                block=jnp.where(known > 0, block, jnp.maximum(0., projected - delta)))
