"""Empirical execution model, separate from the hard legality/condition head."""
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
from c3_semantic_set import semantic_descriptor

KB_MODEL_SCHEMA='c3_empirical_execution_v1'
KB_KEYS=('kb_reliability','kb_reliability_valid')
EXEC_KEYS=('nsr_execution_label','nsr_execution_mask')


def candidate_kb(obs,entity,skill,mapped, *, with_weakest=False):
    values=obs['kb_reliability']; valid=obs['kb_reliability_valid']
    e,r=values.shape[-4:-2]; k=entity.shape[-2]; prefix=values.shape[:-4]
    en=entity.reshape((-1,k,r)); sk=skill.reshape((-1,k,r))
    v=values.reshape((-1,e,r,10,7)); mask=valid.reshape((-1,e,r,10))
    b=jnp.arange(v.shape[0])[:,None,None]; rr=jnp.arange(r)[None,None,:]
    selected=v[b,jnp.clip(en,0,e-1),rr,jnp.clip(sk,0,9)].reshape((*prefix,k,r,7))
    has=mask[b,jnp.clip(en,0,e-1),rr,jnp.clip(sk,0,9)].reshape((*prefix,k,r))
    has=has & mapped & (entity>=0)&(entity<e)&(skill>=0)&(skill<10)&(skill!=2)&(skill!=3)
    # Idle teammates and unknown bindings are neutral, never extra priors.
    kappa=jnp.prod(jnp.where(has,selected[...,0],1.),-1)
    reasons=(selected[...,1:]*has[...,None]).sum(-2)/jnp.maximum(has.sum(-1,keepdims=True),1)
    features=jnp.concatenate((kappa[...,None],reasons,has.any(-1)[...,None]),-1)
    if with_weakest:
        return kappa,features,jnp.min(jnp.where(has,selected[...,0],1.),-1)
    return kappa,features


class ExecutionResidualHead(nj.Module):
    units:int=128

    def project_templates(self, pool, kb_features):
        x = semantic_descriptor(pool)
        action = self.sub('action',nn.Linear,self.units)(nn.cast(jnp.sign(x)*jnp.log1p(jnp.abs(x))))
        empirical = self.sub('kb',nn.Linear,self.units)(nn.cast(kb_features))
        return action, empirical

    def __call__(self,latent,pool,kb_features):
        clean=lambda x:nn.cast(jnp.sign(x)*jnp.log1p(jnp.abs(x)))
        state=self.sub('state',nn.Linear,self.units)(clean(latent))
        if '_d1_action' in pool:
            action, empirical = pool['_d1_action'], pool['_d1_empirical']
        else:
            action, empirical = self.project_templates(pool, kb_features)
        hidden=jax.nn.silu(state[...,None,:]+action+empirical)
        # Initial residual is exactly zero; the prior remains interpretable.
        return self.sub('out',nn.Linear,1,outscale=0.)(nn.cast(hidden))[...,0].astype(jnp.float32)


def execution_success_loss(logit_kappa,residual,label,mask,lambda_res):
    logits=logit_kappa+lambda_res*residual
    logits=jnp.where(mask,logits,0.)
    y=jnp.where(mask,label,0.)
    return jnp.where(mask,jax.nn.softplus(logits)-y*logits,0.).sum()/jnp.maximum(mask.sum(),1)


def empirical_training_mask(kappa,delivered_mask):
    """The odds correction cannot learn at immutable reliability endpoints."""
    return delivered_mask & (kappa>0.) & (kappa<1.)


def decision_reliability(kappa, residual, lambda_res, failure_gain=0., weakest=None):
    """Extra caution below even odds. The empirical posterior is never modified.

    A positive residual cannot erase repeated failures when gain is enabled.
    It is the individual observed probability, not the number of interactions,
    that determines whether a control has accumulated negative evidence.
    """
    odds = jnp.exp(jnp.clip(lambda_res * residual, -30., 30.))
    calibrated = kappa * odds / (1. - kappa + kappa * odds)
    if not failure_gain:
        return calibrated
    cap = jnp.minimum(1., 2. * (kappa if weakest is None else weakest)) ** failure_gain
    return jnp.minimum(calibrated, cap)
