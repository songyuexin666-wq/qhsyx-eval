#!/usr/bin/env python3
"""Calibrate teacher BC against Dreamer policy gradients on saved Replay.

This is a read-only checkpoint diagnostic. It compares gradients in the shared
policy parameter space because BC and imagination RL operate on different state
sets, making raw logit-gradient norms incomparable. It also projects each loss
gradient onto the teacher-action logit margin to report whether an optimizer
descent step would raise or lower that margin locally.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np


def gradient_statistics(rl, bc, margin, scale):
    """Return parameter-space norm, alignment, and local margin diagnostics."""
    keys = set(rl)
    if keys != set(bc) or keys != set(margin) or not keys:
        raise ValueError('gradient trees must contain the same nonempty keys')

    def dot(left, right):
        return float(sum(np.vdot(
            np.asarray(left[key], np.float64),
            np.asarray(right[key], np.float64)).real for key in keys))

    rl_sq, bc_sq, margin_sq = dot(rl, rl), dot(bc, bc), dot(margin, margin)
    rl_norm, bc_norm, margin_norm = map(
        lambda value: math.sqrt(max(value, 0.0)),
        (rl_sq, bc_sq, margin_sq))
    denominator = max(rl_norm * bc_norm, 1e-30)
    rl_margin_delta = -dot(margin, rl)
    bc_margin_delta_unit = -dot(margin, bc)
    matched_scale = rl_norm / bc_norm if bc_norm else None
    neutral_scale = (
        max(0.0, -rl_margin_delta / bc_margin_delta_unit)
        if bc_margin_delta_unit > 0 else None)
    return dict(
        rl_norm=rl_norm,
        bc_norm_unscaled=bc_norm,
        bc_norm_scaled=float(scale) * bc_norm,
        bc_to_rl_ratio=(float(scale) * bc_norm / rl_norm
                        if rl_norm else None),
        gradient_cosine=dot(rl, bc) / denominator,
        norm_matched_scale=matched_scale,
        teacher_margin_grad_norm=margin_norm,
        rl_teacher_margin_delta=rl_margin_delta,
        bc_teacher_margin_delta_unit=bc_margin_delta_unit,
        bc_teacher_margin_delta_scaled=float(scale) * bc_margin_delta_unit,
        combined_teacher_margin_delta=(
            rl_margin_delta + float(scale) * bc_margin_delta_unit),
        teacher_margin_neutral_scale=neutral_scale)


def _spaces(manifest, elements):
    observations = {
        key: elements.Space(np.dtype(row['dtype']), tuple(row['shape']))
        for key, row in manifest['observation_spaces'].items()}
    action = manifest['action_space']
    actions = {'plan': elements.Space(
        np.dtype(action['dtype']), tuple(action['shape']),
        int(action['low']), int(action['high']))}
    return observations, actions


def _tree_numpy(tree):
    return {key: _host_numpy(value, np.float32) for key, value in tree.items()}


def _host_numpy(value, dtype=None):
    """Explicitly fetch a JAX value under Dreamer's transfer guard."""
    import jax
    with jax._src.config.explicit_device_get_scope():
        value = jax.device_get(value)
    return np.asarray(value, dtype=dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True,
                        help='prepared BC fork containing checkpoint and Replay')
    parser.add_argument('--dataset', type=Path, required=True,
                        help='teacher dataset used only for observation/action spaces')
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batches', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20260917)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error('--batches must be positive')

    os.environ['JAX_PLATFORMS'] = 'cuda'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    from train_c3_dreamerv3_official import verify_upstream
    upstream = verify_upstream(args.upstream)
    sys.path.insert(0, str(upstream))
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from c3_dreamerv3_graph_agent import GraphAgent, SKILL_STATE_WIDTH, sg
    from dreamerv3.main import make_replay, make_stream

    run = args.run.resolve()
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    obs_space, act_space = _spaces(manifest, elements)
    config = elements.Config.load(str(run / 'config.yaml')).update(
        logdir=str(run), **{'jax.platform': 'cuda', 'jax.prealloc': False})
    scale = float(getattr(config.agent, 'teacher_bc_scale', 0.0))
    if not scale > 0:
        raise ValueError('prepared run must enable agent.teacher_bc_scale')
    agent = GraphAgent(obs_space, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed, jax=config.jax,
        batch_size=config.batch_size, batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length, replica=0, replicas=1))
    # GraphAgent construction follows DreamerV3's factory protocol and returns
    # an embodied.jax.Agent runtime wrapper. Differentiable model methods and
    # Ninjax modules live on its underlying model object.
    model = agent.model
    checkpoint = elements.Checkpoint(elements.Path(str(run / 'ckpt')))
    checkpoint.agent = agent
    if not checkpoint.exists():
        raise FileNotFoundError(run / 'ckpt')
    checkpoint.load(keys=['agent'])
    replay = make_replay(config, 'replay')
    replay.load()
    stream = iter(agent.stream(make_stream(config, replay, 'train')))

    def loss_gradient(kind, carry, data):
        carry, obs, prevact, _ = model._apply_replay_context(carry, data)
        teacher_plan, teacher_mask = model._teacher_supervision(data, obs)

        def objective(carry, obs, prevact, teacher_plan, teacher_mask):
            _, aux = model.loss(
                carry, obs, prevact, training=False,
                teacher_plan=teacher_plan, teacher_mask=teacher_mask)
            return aux[2]['losses'][kind].mean()

        value, _, grads = nj.grad(objective, model.pol)(
            carry, obs, prevact, teacher_plan, teacher_mask)
        return value, grads

    def margin_gradient(carry, data):
        carry, obs, prevact, _ = model._apply_replay_context(carry, data)
        teacher_plan, teacher_mask = model._teacher_supervision(data, obs)

        def objective(carry, obs, prevact, teacher_plan, teacher_mask):
            enc_carry, dyn_carry, _ = carry
            reset = obs['is_first']
            enc_carry, _, tokens = model.enc(
                enc_carry, obs, reset, training=False)
            _, _, _, repfeat, _ = model.dyn.loss(
                dyn_carry, tokens, prevact, reset, training=False)
            policy = model.pol(sg(model.feat2tensor(repfeat)), 2)
            logits = jnp.asarray(policy['plan'].logits, jnp.float32)
            valid = jnp.asarray(obs['candidatevalid'], bool)
            target = jnp.asarray(teacher_plan, jnp.int32)
            mask = jnp.asarray(teacher_mask, bool) & ~obs['is_last']
            plans = logits.shape[-1]
            safe = jnp.clip(target, 0, plans - 1)
            in_range = (target >= 0) & (target < plans)
            target_valid = jnp.take_along_axis(
                valid, safe[..., None], axis=-1)[..., 0]
            usable = mask & in_range & target_valid
            nodes = jnp.asarray(obs['graphnodes'], jnp.float32).reshape(
                (*target.shape, model.enc.nodes, model.enc.node_width))
            controls = jnp.asarray(obs['candidates'], jnp.float32).reshape(
                (*target.shape, plans, 3, model.enc.action_width))
            target_index = controls[..., 0].astype(jnp.int32)
            select_target = jnp.take_along_axis(
                nodes[..., None, None, :,
                      model.enc.node_width - SKILL_STATE_WIDTH + 14],
                target_index[..., None], axis=-1).squeeze(-1)
            select_slot = jnp.any(
                (select_target > .5) & (controls[..., 1] > .5)
                & (controls[..., 8] > .5), axis=-1)
            teacher_select = jnp.take_along_axis(
                select_slot, safe[..., None], axis=-1)[..., 0]
            select_usable = usable & teacher_select
            onehot = jax.nn.one_hot(safe, plans, dtype=bool)
            alternatives = valid & ~onehot
            target_logit = jnp.take_along_axis(
                logits, safe[..., None], axis=-1)[..., 0]
            other_logit = jnp.max(
                jnp.where(alternatives, logits, -1e30), axis=-1)
            denominator = jnp.maximum(usable.astype(jnp.float32).sum(), 1.)
            margin = ((target_logit - other_logit)
                      * usable.astype(jnp.float32)).sum() / denominator
            select_denominator = jnp.maximum(
                select_usable.astype(jnp.float32).sum(), 1.)
            select_margin = ((target_logit - other_logit)
                * select_usable.astype(jnp.float32)).sum() / select_denominator
            masked_logits = jnp.where(valid, logits, -1e30)
            prediction = jnp.argmax(masked_logits, axis=-1)
            accuracy = (((prediction == target) & usable).astype(jnp.float32)
                        .sum() / denominator)
            probability = jax.nn.softmax(masked_logits, axis=-1)
            entropy_rows = -(probability * jax.nn.log_softmax(
                masked_logits, axis=-1)).sum(-1)
            entropy = ((entropy_rows * usable.astype(jnp.float32)).sum()
                       / denominator)
            select_accuracy = (
                ((prediction == target) & select_usable).astype(jnp.float32)
                .sum() / select_denominator)
            select_entropy = (
                (entropy_rows * select_usable.astype(jnp.float32)).sum()
                / select_denominator)
            return select_margin, dict(
                teacher_count=usable.astype(jnp.float32).sum(),
                teacher_margin=margin, teacher_accuracy=accuracy,
                teacher_entropy=entropy,
                select_teacher_count=select_usable.astype(jnp.float32).sum(),
                select_teacher_margin=select_margin,
                select_teacher_accuracy=select_accuracy,
                select_teacher_entropy=select_entropy)

        value, _, grads, metrics = nj.grad(
            objective, model.pol, has_aux=True)(
                carry, obs, prevact, teacher_plan, teacher_mask)
        return value, grads, metrics

    # Match the real learner execution path: tracing the pure Ninjax functions
    # through JIT keeps scalar slice constants inside the compiled program and
    # avoids implicit host transfers under Dreamer's strict transfer guard.
    policy_pure = jax.jit(nj.pure(lambda carry, data: loss_gradient(
        'policy', carry, data)))
    bc_pure = jax.jit(nj.pure(
        lambda carry, data: loss_gradient('bc', carry, data)))
    margin_pure = jax.jit(nj.pure(margin_gradient))
    rows = []
    try:
        for index in range(args.batches):
            data = next(stream)
            carry = agent.init_train(int(config.batch_size))
            # agent.stream() has already placed both the batch and its RNG seed
            # on the train device. Reusing that seed keeps the diagnostic under
            # Dreamer's strict JAX transfer guard.
            seed = data.pop('seed')
            _, (rl_loss, rl_grad) = policy_pure(
                agent.params, carry, data, seed=seed)
            _, (bc_loss, bc_grad) = bc_pure(
                agent.params, carry, data, seed=seed)
            _, (_, margin_grad, margin_metrics) = margin_pure(
                agent.params, carry, data, seed=seed)
            stats = gradient_statistics(
                _tree_numpy(rl_grad), _tree_numpy(bc_grad),
                _tree_numpy(margin_grad), scale)
            row = dict(batch=index, rl_loss=float(_host_numpy(rl_loss)),
                       bc_loss=float(_host_numpy(bc_loss)), **stats,
                       **{key:float(_host_numpy(value))
                          for key,value in margin_metrics.items()})
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        replay.workers.shutdown(wait=True)

    numeric = [key for key, value in rows[0].items()
               if key != 'batch' and isinstance(value, (int, float))
               and all(row[key] is not None for row in rows)]
    aggregate = {key:float(np.mean([row[key] for row in rows]))
                 for key in numeric}
    report = dict(schema='c3_teacher_bc_gradient_calibration_v1',
                  run=str(run), checkpoint=(run / 'ckpt/latest').read_text().strip(),
                  teacher_bc_scale=scale, batches=len(rows), rows=rows,
                  mean=aggregate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['mean'], indent=2), flush=True)


if __name__ == '__main__':
    main()
