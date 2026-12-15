"""Regression tests for Haoxuan NSR imagination & BC root-cause fixes."""
import numpy as np
import jax
import jax.numpy as jnp
from c3_feasibility_reasoner import DifferentiableFeasibilityReasoner
from c3_nsr_policy import threshold_templates
from c3_condition_effect import imagined_template_pool
from c3_semantic_teacher import semantic_bc_policy
from c3_dreamerv3_graph_agent import teacher_behavior_cloning
from test_semantic_candidate_abi import fixture
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame
from graph_scorer.c3.world_model.nsr_delivered import current_templates


def test_rule_prob_geo_avoids_conjunction_collapse_and_preserves_zero():
    run = jax.jit(DifferentiableFeasibilityReasoner())
    args = dict(
        probability=jnp.full((1, 1, 3, 10, 3), 0.52, jnp.float32),
        applicable=jnp.ones((1, 1, 3, 10, 3), bool),
        applicability_known=jnp.ones((1, 1, 3, 10, 3), bool),
        known=jnp.zeros((1, 1, 3, 10, 3), bool),
        entity=jnp.array([[[0, -1, -1]]]),
        skill=jnp.array([[[6, 3, 3]]]),
        mapped=jnp.array([[[True, False, False]]]),
        skill_avail=jnp.ones((1, 3, 10), jnp.float32),
        skill_known=jnp.ones((1, 3, 10), bool),
    )
    out = run(**args)
    np.testing.assert_allclose(out['rule_prob'], 0.52 ** 3, rtol=1e-5)
    np.testing.assert_allclose(out['rule_prob_geo'], 0.52, rtol=1e-5)
    # Zero channel must still strictly block rule_prob_geo to 0.
    args_zero = dict(args, probability=args['probability'].at[0, 0, 0, 6, 0].set(0.0))
    out_zero = run(**args_zero)
    assert float(out_zero['rule_prob_geo'][0, 0]) == 0.0
    grad_zero = jax.grad(lambda p: run(**dict(args_zero, probability=p))['rule_prob_geo'].sum())(args_zero['probability'])
    assert np.isfinite(np.asarray(grad_zero)).all()


def test_imagined_template_pool_geo_and_topk_fallback_permutation_equivariant():
    snapshot, _, mission = fixture()
    current, _ = frame()
    templates = current_templates(snapshot, current, entity_capacity=128, mission=mission)
    batch = tensorize_frame(current, entity_capacity=128, robot_capacity=3)
    obs = {'nsr_' + k: jnp.asarray(v)[None] for k, v in batch.current_inputs().items()}
    obs.update({k: jnp.asarray(v)[None] for k, v in templates.items()})
    obs['nsr_skill_avail'] = jnp.ones((1, 3, 10))
    obs['nsr_skill_avail_known'] = jnp.ones((1, 3, 10), bool)
    obs['nsr_entity_feasibility_applicable'] = jnp.ones((1, 128, 3, 10, 3), bool)
    obs['nsr_entity_feasibility_applicability_known'] = jnp.ones((1, 128, 3, 10, 3), bool)

    # At p=0.52, conjunction collapses to 0.14 < 0.5, while geo stays 0.52 >= 0.5.
    pool_geo, res_geo = imagined_template_pool(
        obs, jnp.full((1, 128, 3, 10, 3), 0.52), tau=0.5, score_mode='geo', fallback_topk=2)
    assert not bool(res_geo['empty_mask'][0])
    assert not bool(res_geo['fallback_hold'][0])
    assert int(pool_geo['candidate_valid'].sum()) == 4

    # At p=0.45 (< 0.5), uncertainty Top-2 rescues 2 non-HOLD + HOLD (total 3), not pure HOLD.
    pool_soft, res_soft = imagined_template_pool(
        obs, jnp.full((1, 128, 3, 10, 3), 0.45), tau=0.5, score_mode='geo', fallback_topk=2)
    assert bool(res_soft['empty_mask'][0])
    assert bool(res_soft['soft_fallback'][0])
    assert not bool(res_soft['fallback_hold'][0])
    assert int(pool_soft['candidate_valid'].sum()) == 3

    # Permutation equivariance of Top-2 uncertainty fallback!
    order = np.arange(385)[::-1]
    moved = {k: (jnp.take(v, order, 1) if k.startswith('nsr_template_') else v) for k, v in obs.items()}
    pool_perm, _ = imagined_template_pool(
        moved, jnp.full((1, 128, 3, 10, 3), 0.45), tau=0.5, score_mode='geo', fallback_topk=2)
    np.testing.assert_array_equal(pool_perm['candidate_valid'], pool_soft['candidate_valid'][:, order])

    # True zero probability still strictly falls back to pure HOLD.
    pool_zero, res_zero = imagined_template_pool(
        obs, jnp.zeros((1, 128, 3, 10, 3)), tau=0.5, score_mode='geo', fallback_topk=2)
    assert bool(res_zero['fallback_hold'][0]) and not bool(res_zero['soft_fallback'][0])
    assert int(pool_zero['candidate_valid'].sum()) == 1


def test_bc_filter_warmup_and_interaction_upweighting():
    skills = np.array([[[0, 3, 3], [5, 3, 3], [5, 3, 3], [3, 3, 3]],
                       [[0, 3, 3], [5, 3, 3], [5, 3, 3], [3, 3, 3]]])
    entity = np.array([[[1, -1, -1], [2, -1, -1], [2, -1, -1], [-1, -1, -1]],
                       [[1, -1, -1], [2, -1, -1], [2, -1, -1], [-1, -1, -1]]])
    obs = dict(
        candidate_valid=jnp.ones((2, 4), bool),
        nsr_candidate_skill=jnp.asarray(skills, jnp.int32),
        nsr_candidate_entity=jnp.asarray(entity, jnp.int32),
        nsr_candidate_mapped=jnp.asarray(entity >= 0, bool),
        is_last=jnp.zeros((2,), bool),
    )
    logits = jnp.array([[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    values = jnp.array([[5.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]])
    target = jnp.array([0, 1], jnp.int32)  # row 0 = nav, row 1 = interaction (low value)
    mask = jnp.ones((2,), bool)

    # During warmup (filter_active=False), row 1 is KEPT despite low untrained value.
    keep_w, dist_w, stats_w = semantic_bc_policy(
        logits, values, obs, target, mask, filter_enabled=True, margin=0.0,
        soft_targets=True, filter_active=jnp.asarray(False))
    assert bool(keep_w[0]) and bool(keep_w[1])
    assert float(stats_w['bc/filter_active']) == 0.0
    assert float(stats_w['bc/interaction_count']) == 1.0
    assert float(stats_w['bc/interaction_kept']) == 1.0
    assert float(stats_w['bc/interaction_soft_count']) == 1.0

    # After warmup (filter_active=True), low-value row 1 is filtered.
    keep_a, _, stats_a = semantic_bc_policy(
        logits, values, obs, target, mask, filter_enabled=True, margin=0.0,
        soft_targets=True, filter_active=jnp.asarray(True))
    assert bool(keep_a[0]) and not bool(keep_a[1])
    assert float(stats_a['bc/filter_active']) == 1.0

    # Interaction row upweighting shifts loss strongly toward interaction row.
    loss_eq, _ = teacher_behavior_cloning(
        logits, obs['candidate_valid'], target, keep_w, obs['is_last'],
        target_distribution=dist_w, row_weights=jnp.array([1.0, 1.0]))
    loss_up, _ = teacher_behavior_cloning(
        logits, obs['candidate_valid'], target, keep_w, obs['is_last'],
        target_distribution=dist_w, row_weights=jnp.array([1.0, 15.0]))
    assert float(loss_up.mean()) > float(loss_eq.mean())
