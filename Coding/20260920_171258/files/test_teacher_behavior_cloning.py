from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'third_party' / 'dreamerv3'
SCRIPTS = ROOT / 'graph_scorer' / 'scripts'
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(SCRIPTS))

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')

from c3_dreamerv3_graph_agent import (
    teacher_behavior_cloning, teacher_plan_distribution)
from c3_dreamerv3_graph_agent import GraphAgent


def test_teacher_bc_uses_only_observed_valid_nonterminal_rows():
    logits = jnp.asarray([[[0., 2., 9., -1.],
                           [3., 1., 0., -2.],
                           [0., 1., 2., 3.],
                           [4., 0., 0., 0.]]])
    observed_valid = jnp.asarray([[[1, 1, 0, 0],
                                   [1, 1, 0, 0],
                                   [1, 1, 1, 1],
                                   [1, 1, 1, 1]]], dtype=bool)
    target = jnp.asarray([[1, 2, 3, 0]])
    teacher = jnp.asarray([[1, 1, 1, 1]], dtype=bool)
    is_last = jnp.asarray([[0, 0, 0, 1]], dtype=bool)

    loss, metrics = teacher_behavior_cloning(
        logits, observed_valid, target, teacher, is_last)
    expected = np.mean([
        -jax.nn.log_softmax(logits[0, 0, :2])[1],
        -jax.nn.log_softmax(logits[0, 2])[3],
    ])
    assert np.isclose(np.asarray(loss).mean(), expected)
    assert np.asarray(metrics['bc/teacher_count']) == 3
    assert np.isclose(np.asarray(metrics['bc/valid_teacher_fraction']), 2 / 3)
    assert np.asarray(metrics['bc/accuracy']) == 1


def test_teacher_bc_without_teacher_rows_is_finite_zero_with_zero_gradient():
    logits = jnp.asarray([[[1., 2., 3.], [3., 2., 1.]]])
    observed_valid = jnp.ones_like(logits, dtype=bool)
    target = jnp.asarray([[2, 0]])
    teacher = jnp.zeros_like(target, dtype=bool)
    is_last = jnp.zeros_like(target, dtype=bool)

    def objective(value):
        return teacher_behavior_cloning(
            value, observed_valid, target, teacher, is_last)[0].mean()

    loss, gradient = jax.value_and_grad(objective)(logits)
    assert np.asarray(loss) == 0
    assert np.isfinite(np.asarray(gradient)).all()
    assert np.count_nonzero(np.asarray(gradient)) == 0
    _, metrics = teacher_behavior_cloning(
        logits, observed_valid, target, teacher, is_last)
    assert all(np.asarray(value) == 0 for value in metrics.values())


def test_teacher_bc_gradient_increases_teacher_action_only_on_usable_row():
    logits = jnp.zeros((1, 2, 3), jnp.float32)
    observed_valid = jnp.asarray([[[1, 1, 0], [1, 1, 1]]], dtype=bool)
    target = jnp.asarray([[1, 2]])
    teacher = jnp.asarray([[1, 0]], dtype=bool)
    is_last = jnp.zeros_like(target, dtype=bool)

    gradient = jax.grad(lambda value: teacher_behavior_cloning(
        value, observed_valid, target, teacher, is_last)[0].mean())(logits)
    gradient = np.asarray(gradient)
    assert gradient[0, 0, 1] < 0
    assert gradient[0, 0, 0] > 0
    assert gradient[0, 0, 2] == 0
    assert np.count_nonzero(gradient[0, 1]) == 0


def test_teacher_plan_distribution_groups_functionally_equivalent_plans():
    plans, robots, width = 4, 3, 12
    candidates = np.zeros((1, 1, plans, robots, width), np.float32)
    candidates[..., 4] = 1.0  # HOLD

    def control(plan, robot, skill, target):
        candidates[0, 0, plan, robot, 4:12] = 0.0
        candidates[0, 0, plan, robot, 4 + skill] = 1.0
        candidates[0, 0, plan, robot, 0] = target
        candidates[0, 0, plan, robot, 1] = 1.0

    # Plans 0 and 1 both open target 10 while another robot explores a
    # different frontier. Plan 2 opens the same target but waits. Plan 3 picks.
    for plan in (0, 1, 2):
        control(plan, 0, 2, 10)  # OPEN
    control(0, 1, 1, 20)         # GOTO left frontier
    control(1, 1, 1, 21)         # GOTO right frontier
    control(3, 0, 5, 30)         # PICK

    valid = jnp.ones((1, 1, plans), bool)
    target = jnp.asarray([[0]], jnp.int32)
    distribution = np.asarray(teacher_plan_distribution(
        jnp.asarray(candidates.reshape(1, 1, -1)), valid, target))[0, 0]
    expected = np.asarray([1.0, 1.0, 0.35, 0.02], np.float32)
    expected /= expected.sum()
    np.testing.assert_allclose(distribution, expected, rtol=1e-6)

    loss, metrics = teacher_behavior_cloning(
        jnp.zeros((1, 1, plans)), valid, target, jnp.ones((1, 1), bool),
        jnp.zeros((1, 1), bool), jnp.asarray(candidates.reshape(1, 1, -1)))
    assert np.isfinite(np.asarray(loss)).all()
    assert np.asarray(metrics['bc/target_entropy']) > 0


def test_teacher_target_uses_current_plan_after_replay_context_slice():
    class Config:
        replay_context = 2

    class Agent:
        config = Config()
        teacher_bc_scale = 1.0

    data = {
        'plan': jnp.asarray([[9, 8, 2, 3, 4]], jnp.int32),
        'teacher_mask': jnp.asarray([[0, 0, 1, 0, 1]], bool),
    }
    obs = {'is_first': jnp.zeros((1, 3), bool)}
    target, mask = GraphAgent._teacher_supervision(Agent(), data, obs)
    np.testing.assert_array_equal(np.asarray(target), [[2, 3, 4]])
    np.testing.assert_array_equal(np.asarray(mask), [[1, 0, 1]])
