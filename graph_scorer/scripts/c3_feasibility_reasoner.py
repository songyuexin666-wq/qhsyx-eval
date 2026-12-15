"""Independent pure JAX rule scores; empirical correction stays explicit."""
import jax.numpy as jnp

class DifferentiableFeasibilityReasoner:
    """Gather complete controls using routing indices, never menu features.

    Unknown applicability remains an uncertain factor; known N/A is neutral.
    A witnessed false conjunct decides known-false even with missing others.
    HOLD/KEEP have no entity conditions; local skill support is still checked.
    """
    def __call__(self, probability, applicable, applicability_known, known,
                 entity, skill, mapped, skill_avail, skill_known,
                 kappa=1., residual=0.):
        e, r = probability.shape[-4:-2]
        prefix = probability.shape[:-4]
        k = entity.shape[-2]
        def gather(array):
            flat=array.reshape((-1,e,r,10,3))
            en=entity.reshape((-1,k,r)); sk=skill.reshape((-1,k,r))
            return flat[jnp.arange(flat.shape[0])[:,None,None],jnp.clip(en,0,e-1),
                        jnp.arange(r)[None,None,:],jnp.clip(sk,0,9)].reshape((*prefix,k,r,3))
        p, app, ak, kn = map(gather,(probability,applicable,applicability_known,known))
        targetless=(skill==2)|(skill==3)
        routed=mapped & (entity>=0) & (entity<e) & (skill>=0) & (skill<10)
        na=ak & ~app
        factors=jnp.where(targetless[...,None]|na,1.,jnp.where(routed[...,None],p,.5))
        ck=targetless[...,None]|(routed[...,None] & (na | (ak & kn)))
        sf=skill_avail.reshape((-1,r,10)); skn=skill_known.reshape((-1,r,10))
        s=skill.reshape((-1,k,r)); b=jnp.arange(sf.shape[0])[:,None,None]; rr=jnp.arange(r)[None,None,:]
        support=sf[b,rr,jnp.clip(s,0,9)].reshape((*prefix,k,r))
        support_known=skn[b,rr,jnp.clip(s,0,9)].reshape((*prefix,k,r)) & (skill>=0)&(skill<10)
        support=jnp.where(support_known,support,.5)
        rule=jnp.prod(factors,(-1,-2))*jnp.prod(support,-1)
        active_ch=~(targetless[...,None]|na)
        ch_count=active_ch.sum((-1,-2))
        any_zero=jnp.any(active_ch & (factors<=0.),(-1,-2))
        safe_factors=jnp.where(active_ch & (factors>0.),factors,1.)
        safe_log=jnp.where(active_ch & (factors>0.),jnp.log(jnp.clip(safe_factors,1e-8,1.)),0.)
        cond_geo=jnp.where(any_zero,0.,jnp.where(
            ch_count>0,jnp.exp(safe_log.sum((-1,-2))/jnp.maximum(ch_count,1)),1.))
        rule_geo=cond_geo*jnp.prod(support,-1)
        known_false=jnp.any(ck & (factors==0),(-1,-2))|jnp.any(support_known & (support==0),-1)
        certain=known_false | (jnp.all(ck,(-1,-2)) & jnp.all(support_known,-1))
        # Odds correction written without logit(kappa) or logit(rule): safe at endpoints.
        base=jnp.clip(jnp.asarray(kappa),0.,1.)
        odds=jnp.exp(jnp.clip(jnp.asarray(residual),-30.,30.))
        success=rule*(base*odds/(1-base+base*odds))
        # Keep eligibility separate from confidence. An unsupported skill or
        # missing target binding must never be rescued by a relative threshold.
        supported = jnp.all((targetless | routed) & (support > 0), -1)
        return dict(rule_prob=rule,rule_prob_geo=rule_geo,known=certain,channel_contribution=jnp.prod(factors,-2),
                    template_supported=supported, weakest_condition=jnp.min(factors,(-1,-2)),
                    success_prob=success)
