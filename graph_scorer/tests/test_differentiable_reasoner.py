"""Pure-rule CPU/JAX parity; unknown is distinct from logical N/A."""
import itertools
import numpy as np
import jax
import jax.numpy as jnp
from c3_feasibility_reasoner import DifferentiableFeasibilityReasoner


def inputs(prob):
    return dict(probability=jnp.asarray(prob).reshape(1, 1, 3, 10, 3),
        applicable=jnp.ones((1,1,3,10,3),bool),
        applicability_known=jnp.ones((1,1,3,10,3),bool),
        known=jnp.ones((1,1,3,10,3),bool),
        entity=jnp.array([[[0,-1,-1]]]), skill=jnp.array([[[6,3,3]]]),
        mapped=jnp.array([[[True,False,False]]]),
        skill_avail=jnp.ones((1,3,10)), skill_known=jnp.ones((1,3,10),bool))


def test_all_binary_states_na_unknown_joint_and_hold():
    run = jax.jit(DifferentiableFeasibilityReasoner())
    for bits in itertools.product((0.,1.), repeat=3):
        args=inputs(np.tile(bits,30))
        out=run(**args)
        assert abs(float(out['rule_prob'][0,0])-np.prod(bits)) < 1e-6
        assert bool(out['known'][0,0])
    args=inputs(np.zeros(90))
    args['applicable']=jnp.zeros_like(args['applicable'])
    assert float(run(**args)['rule_prob'][0,0]) == 1
    args=inputs(np.full(90,.5)); args['known']=jnp.zeros_like(args['known'])
    out=run(**args)
    assert not bool(out['known'][0,0]) and 0 < float(out['rule_prob'][0,0]) < 1
    args['entity']=jnp.full((1,1,3),-1); args['skill']=jnp.full((1,1,3),3)
    args['mapped']=jnp.zeros((1,1,3),bool)
    assert float(run(**args)['rule_prob'][0,0]) == 1
    assert bool(run(**args)['known'][0,0])
    for kappa in (0.,1.,.8):
        out=run(**args,kappa=kappa,residual=0.)
        assert np.isfinite(out['success_prob']).all()
        np.testing.assert_allclose(out['success_prob'],kappa,atol=1e-6)


def test_mixed_controls_gather_by_entity_robot_skill_and_grad_scan():
    args=inputs(np.full(90,.7))
    args['entity']=jnp.array([[[0,0,-1],[0,-1,-1]]])
    args['skill']=jnp.array([[[6,4,3],[6,3,3]]])
    args['mapped']=args['entity']>=0
    run=DifferentiableFeasibilityReasoner()
    out=jax.jit(run)(**args)
    np.testing.assert_allclose(out['rule_prob'],[[.7**6,.7**3]],rtol=1e-6)
    grad=jax.grad(lambda p: run(**dict(args,probability=p))['rule_prob'].sum())(args['probability'])
    assert np.isfinite(grad).all() and float(jnp.abs(grad).sum()) > 0
    _, scores=jax.jit(lambda p: jax.lax.scan(lambda carry,_:(carry,run(**dict(args,probability=carry))['rule_prob']),p,None,length=3))(args['probability'])
    assert scores.shape==(3,1,2)


def test_residual_corrects_reliability_only_not_rule_score():
    args=inputs(np.ones(90))
    args['probability']=args['probability'].at[0,0,0,6,0].set(.2)
    out=DifferentiableFeasibilityReasoner()(**args,kappa=.8,residual=np.log(2))
    np.testing.assert_allclose(out['rule_prob'],.2,atol=1e-7)
    np.testing.assert_allclose(out['success_prob'],.2*(1.6/1.8),atol=1e-7)


def test_mixed_known_false_dominates_unknown_but_na_is_neutral():
    args=inputs(np.tile([0.,.5,.5],30))
    args['known']=jnp.broadcast_to(jnp.array([True,False,False]),args['known'].shape)
    run=jax.jit(DifferentiableFeasibilityReasoner())
    out=run(**args)
    assert float(out['rule_prob'][0,0])==0 and bool(out['known'][0,0])
    args['probability']=args['probability'].at[0,0,0,6,0].set(1.)
    assert not bool(run(**args)['known'][0,0])
    args['applicable']=jnp.zeros_like(args['applicable'])
    args['applicability_known']=jnp.zeros_like(args['applicability_known'])
    assert not bool(run(**args)['known'][0,0])
    args['applicability_known']=jnp.ones_like(args['applicability_known'])
    assert bool(run(**args)['known'][0,0]) and float(run(**args)['rule_prob'][0,0])==1.
