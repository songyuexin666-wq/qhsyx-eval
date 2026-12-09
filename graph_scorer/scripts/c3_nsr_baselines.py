"""Approved shared-backbone NSR/BlackBox/No-Feas ablations."""
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
from c3_semantic_set import semantic_descriptor
from c3_feasibility_reasoner import DifferentiableFeasibilityReasoner


class BlackBoxFeasibilityHead(nj.Module):
    units: int = 128
    def __call__(self,belief,pool):
        state=self.sub('state',nn.Linear,self.units)(nn.cast(belief))
        action=self.sub('action',nn.Linear,self.units)(nn.cast(semantic_descriptor(pool)))
        hidden=jax.nn.silu(state[...,None,:]+action)
        hidden=jax.nn.silu(self.sub('hidden',nn.Linear,self.units)(hidden))
        return self.sub('out',nn.Linear,1)(hidden)[...,0].astype(jnp.float32)


def covered_future_target(obs):
    """Only the delivered NSR-covered conjunction, never global joint hard legality."""
    y=obs['nsr_next_labels']
    matched=obs['nsr_next_matched'][...,:,None,None,None]
    known=obs['nsr_next_mask'] & matched
    # N/A is delivered applicability evidence, not a guess from -1 labels.
    applicable=obs['nsr_next_applicable']
    applicability_known=obs['nsr_next_applicability_known'] & matched
    result=DifferentiableFeasibilityReasoner()(jnp.where(known,y,.5),
        applicable,applicability_known,known,
        obs['nsr_candidate_entity'],obs['nsr_candidate_skill'],obs['nsr_candidate_mapped'],
        obs['nsr_next_skill_labels'],obs['nsr_next_skill_mask'])
    mask=result['known'] & obs['candidate_valid'] & ~obs['is_last'][...,None]
    return result['rule_prob'],mask


def parameter_counts(params):
    counts={'backbone':0,'condition_head':0,'blackbox_head':0,'execution_head':0}
    for key,value in params.items():
        # Optimizer moments and slowval copies are not trainable model capacity.
        if key.startswith(('opt/','slowval/','retnorm/','valnorm/','advnorm/')) or not jnp.issubdtype(value.dtype,jnp.inexact): continue
        name=('condition_head' if key.startswith('condition/') else
              'blackbox_head' if key.startswith('blackbox/') else
              'execution_head' if key.startswith('execution_residual/') else 'backbone')
        counts[name]+=value.size
    return counts
