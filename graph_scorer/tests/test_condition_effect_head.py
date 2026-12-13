"""Causal condition forecast, sparse focal supervision and transition events."""
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
from c3_condition_effect import ConditionEffectHead, condition_effect_loss


def test_unknown_padding_na_never_enter_loss_denominator():
    shape = (1, 2, 3, 10, 3)
    logits = jnp.zeros(shape)
    before = jnp.zeros(shape)
    target = before.at[0, 0, 0, 0, 0].set(1)
    mask = jnp.zeros(shape, bool).at[0, 0, 0, 0, 0].set(True)
    losses, metrics = condition_effect_loss(dict(condition=logits, unlock=logits, block=logits),
        before, mask, target, mask)
    assert float(metrics['nsr/supervised']) == 1
    assert float(metrics['nsr/unlock_count']) == 1
    assert float(metrics['nsr/block_count']) == 0
    assert np.isclose(float(losses['condition']), np.log(2))  # gamma2 × weight4
    changed = jnp.where(mask, logits, 1000.)
    other, _ = condition_effect_loss(dict(condition=changed, unlock=changed, block=changed),
        before, mask, jnp.where(mask, target, -2), mask)
    np.testing.assert_allclose(losses['condition'], other['condition'])
    empty, _ = condition_effect_loss(dict(condition=logits, unlock=logits, block=logits),
        before, mask, target, jnp.zeros_like(mask))
    assert all(float(x) == 0 for x in empty.values())
    _, reverse = condition_effect_loss(dict(condition=logits, unlock=logits, block=logits),
        target, mask, before, mask)
    assert float(reverse['nsr/block_count']) == 1
    assert float(reverse['nsr/unlock_count']) == 0


def test_head_entity_permutation_and_finite_nonzero_gradient():
    nn.COMPUTE_DTYPE = jnp.float32
    head = ConditionEffectHead(units=16, name='condition_test')
    latent = jnp.arange(12, dtype=jnp.float32).reshape(1, 12) / 12
    entities = jnp.arange(24, dtype=jnp.float32).reshape(1, 2, 12) / 24
    robots = jnp.arange(18, dtype=jnp.float32).reshape(1, 3, 6) / 18
    fn = lambda state, ent: head(state, ent, robots)
    params = nj.init(fn)({}, latent, entities, seed=3)
    run = jax.jit(nj.pure(fn))
    base = run(params, latent, entities, seed=3)[1]
    moved = run(params, latent, entities[:, ::-1], seed=3)[1]
    assert base['condition'].shape == (1, 2, 3, 10, 3)
    for key in base:
        np.testing.assert_allclose(base[key][:, ::-1], moved[key], atol=1e-6)
    grad = jax.grad(lambda x: sum(v.sum() for v in run(params, x, entities, seed=3)[1].values()))(latent)
    assert np.isfinite(grad).all() and float(jnp.abs(grad).sum()) > 0


def test_class_balance_counts_only_valid_examples_per_channel():
    # 3 negatives and 1 positive: alpha_negative=2/3, alpha_positive=2.
    logits=jnp.array([[-2.],[-1.],[0.],[2.],[1000.]])
    target=jnp.array([[0.],[0.],[0.],[1.],[-2.]])
    mask=jnp.array([[True],[True],[True],[True],[False]])
    losses,_=condition_effect_loss(dict(condition=logits,unlock=logits,block=logits),
        jnp.zeros_like(target),jnp.zeros_like(mask),target,mask)
    clean=np.array([-2.,-1.,0.,2.]); label=np.array([0,0,0,1])
    pt=np.where(label,1/(1+np.exp(-clean)),1/(1+np.exp(clean)))
    expected=((1-pt)**2*(np.logaddexp(0,clean)-label*clean)*[2/3,2/3,2/3,2]).mean()
    np.testing.assert_allclose(losses['condition'],expected,rtol=1e-6)
