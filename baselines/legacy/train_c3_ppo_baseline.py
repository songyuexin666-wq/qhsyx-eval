#!/usr/bin/env python3
"""Model-free Attention+PPO baseline over the delivered joint-plan menu.

External comparison for the C3 DreamerV3 world-model method, in the spirit of
ALIS-WC-style attention policies: the learner is model-free and trains
directly on the observed candidate menu (candidatecontext features plus the
candidatevalid legality mask). No world model, no imagination rollouts, no
privileged simulator state.

Algorithm choice: PPO-clip with a learned value baseline. Same attention
encoder as the REINFORCE counterpart (train_c3_modelfree_baseline.py), but the
objective is the clipped surrogate with multi-epoch reuse of each on-policy
batch, the canonical ALIS-WC-style counterpart. Advantages are computed once
per batch under the behavior parameters (discounted segment return minus the
value estimate, per-batch normalized); the clip keeps multi-epoch updates
conservative. See loss_fn.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np

# The baseline network is tiny; CPU is enough and keeps GPUs free for Habitat.
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import optax

from train_c3_dreamerv3_official import (
    WorkerEnv, file_sha256, same_spaces, worker_specs)

DEFAULT_WORKER_PYTHON = Path('/home/aslam/c3/bin/c3-habitat-python')
DEFAULT_WORKER_SPEC = Path(
    '/home/aslam/c3/data/c3-explore-data-v1/runtime/train_spec_clearance005.json')
DEFAULT_EVAL_SPEC = Path(
    '/home/aslam/c3/data/c3-explore-data-v1/runtime/evaluation_spec.json')
DEFAULT_EVAL_DATASET = Path(
    '/home/aslam/c3/data/c3-explore-data-v1/runtime/frozen_evaluation')
NEG_INF = -1e30  # finite stand-in for -inf so masked softmax stays NaN-free


class FakeWorker:
    """In-process synthetic plan-menu fixture for CPU smoke tests.

    Mirrors the WorkerEnv driver interface (obs_space/act_space/step/close)
    without spawning Habitat. Rewards are planted on a per-menu target slot
    whose context carries a +1 bias in feature 0, so a learning update
    measurably moves the policy. Output is protocol evidence only and NEVER a
    Habitat task result.
    """

    def __init__(self, spec=None, seed=0, plans=64, width=64, episode_length=8):
        import elements
        spec = spec or {}
        self.worker_index = int(spec.get('worker_index', 0))
        self.rng = np.random.default_rng(seed)
        self.plans, self.width = int(plans), int(width)
        self.episode_length = int(episode_length)
        self.episode_index = 0
        self.step_count = 0
        self.closed = False
        self.seed = int(seed)
        self.worker_info = dict(
            scene_assignment=dict(scene_id='fake_smoke_scene', variant_id=None),
            episode_seed=self.seed, seed=self.seed, synthetic_fixture=True)
        self.obs_space = dict(
            candidatecontext=elements.Space(np.dtype('float32'), (plans * width,)),
            candidatevalid=elements.Space(np.dtype('float32'), (plans,)),
            reward=elements.Space(np.dtype('float32'), ()),
            is_first=elements.Space(np.dtype('bool'), ()),
            is_last=elements.Space(np.dtype('bool'), ()),
            is_terminal=elements.Space(np.dtype('bool'), ()))
        self.act_space = dict(
            reset=elements.Space(bool),
            plan=elements.Space(np.int32, (), 0, plans))

    def _menu(self, first, last):
        self.target = int(self.rng.integers(0, self.plans))
        others = self.rng.choice(
            [i for i in range(self.plans) if i != self.target],
            int(self.rng.integers(7, 24)), replace=False)
        valid = np.zeros(self.plans, np.float32)
        valid[self.target] = 1.0
        valid[others] = 1.0
        context = self.rng.normal(0.0, 0.5, (self.plans, self.width)).astype(np.float32)
        context[self.target, 0] += 1.0  # learnable signal for the smoke test
        return dict(candidatevalid=valid,
                    candidatecontext=context.reshape(-1),
                    reward=np.float32(0.0),
                    is_first=np.bool_(first), is_last=np.bool_(last),
                    is_terminal=np.bool_(last))

    def step(self, action):
        if self.closed:
            raise RuntimeError('fake worker stepped after close')
        if bool(np.asarray(action['reset'])):
            self.episode_index += 1
            self.tick = 0
            self.worker_info['episode_seed'] = self.seed + self.episode_index
            self.step_count += 1
            return self._menu(first=True, last=False)
        slot = int(np.asarray(action['plan']))
        reward = 1.0 if slot == self.target else 0.0
        self.tick += 1
        self.step_count += 1
        observation = self._menu(first=False, last=self.tick >= self.episode_length)
        observation['reward'] = np.float32(reward)
        return observation

    def send(self, command):
        # Split-phase twin of WorkerEnv.send so the driver's batched
        # send-then-receive loop works unchanged against the fixture.
        if len(command) != 2 or command[0] != 'step':
            raise ValueError('driver may only send step commands')
        self._pending = command[1]

    def receive(self):
        result = self.step(self._pending)
        self._pending = None
        return result

    def close(self):
        self.closed = True


def init_params(seed, width, hidden):
    """He-initialized two-layer heads; small policy logits, unit value head."""
    rng = np.random.default_rng(seed)

    def dense(fan_in, fan_out, std=None):
        std = math.sqrt(2.0 / fan_in) if std is None else float(std)
        return {'w': jnp.asarray(rng.normal(0.0, std, (fan_in, fan_out)),
                                 jnp.float32),
                'b': jnp.zeros(fan_out, jnp.float32)}

    return {'policy': {'layer1': dense(width, hidden),
                       'layer2': dense(hidden, hidden),
                       'logits': dense(hidden, 1, std=0.01)},
            'value': {'layer1': dense(width, hidden),
                      'layer2': dense(hidden, hidden),
                      'logits': dense(hidden, 1, std=1.0)}}


def init_baseline(seed, width, hidden, method):
    params = init_params(seed, width, hidden)
    if method == 'mappo_bc':
        from semantic_bc import local_views
        local_width = local_views(jnp.zeros((1, 1, width))).shape[-1]
        del params['policy']
        params['robots'] = tuple(init_params(seed + i + 1, local_width, hidden)['policy']
                                 for i in range(3))
    return params


def forward(params, context, valid):
    """Per-slot shared MLP logits plus a masked-mean-pooled value head.

    context: [B, P, W] float32 plan semantics; valid: [B, P] mask in {0, 1}.
    Returns masked log-probabilities [B, P], probabilities [B, P], V [B].
    """
    if 'robots' in params:
        from semantic_bc import robot_policy
        logp, _ = robot_policy(params['robots'], context, valid)
    else:
        policy = params['policy']
        h = jax.nn.relu(context @ policy['layer1']['w'] + policy['layer1']['b'])
        h = jax.nn.relu(h @ policy['layer2']['w'] + policy['layer2']['b'])
        logits = (h @ policy['logits']['w'] + policy['logits']['b'])[..., 0]
        masked = jnp.where(valid > 0.5, logits, NEG_INF)
        logp = masked - jax.scipy.special.logsumexp(masked, axis=-1, keepdims=True)
    probs = jnp.exp(logp)
    count = jnp.maximum(valid.sum(axis=-1, keepdims=True), 1.0)
    pooled = (context * valid[..., None]).sum(axis=1) / count
    value = params['value']
    hv = jax.nn.relu(pooled @ value['layer1']['w'] + value['layer1']['b'])
    hv = jax.nn.relu(hv @ value['layer2']['w'] + value['layer2']['b'])
    estimate = (hv @ value['logits']['w'] + value['logits']['b'])[..., 0]
    return logp, probs, estimate


def loss_fn(params, batch, ent_coef, clip_eps):
    """PPO-clip surrogate + value MSE - entropy bonus.

    batch['logp_old'] and batch['advantage'] are frozen behavior-policy
    quantities recorded at collection/batch-build time; only the live network
    outputs carry gradients.
    """
    logp, probs, estimate = forward(params, batch['context'], batch['valid'])
    act_logp = jnp.take_along_axis(logp, batch['action'][:, None], axis=1)[:, 0]
    advantage = jax.lax.stop_gradient(batch['advantage'])
    if 'robots' in params:
        from semantic_bc import robot_policy
        _, factors = robot_policy(params['robots'], batch['context'], batch['valid'])
        chosen = factors[jnp.arange(len(factors)), batch['action']]
        ratio = jnp.exp(chosen - batch['robot_logp_old'])
        advantage = advantage[:, None]
    else:
        ratio = jnp.exp(act_logp - batch['logp_old'])
    surrogate = jnp.minimum(ratio * advantage,
                            jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                            * advantage)
    policy_loss = -surrogate.mean()
    value_loss = 0.5 * jnp.square(
        estimate - jax.lax.stop_gradient(batch['return'])).mean()
    entropy = -(probs * jnp.where(batch['valid'] > 0.5, logp, 0.0)
                ).sum(axis=-1).mean()
    approx_kl = ((ratio - 1.0) - jnp.log(jnp.maximum(ratio, 1e-8))).mean()
    clip_fraction = (jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32).mean()
    loss = policy_loss + value_loss - ent_coef * entropy
    bc = jnp.asarray(0.)
    if 'teacher' in batch:
        x, mask, target = batch['teacher']
        teacher_logp, _, _ = forward(params, x, mask)
        bc = -teacher_logp[jnp.arange(len(target)), target].mean()
        loss += batch['bc_scale'] * bc
    return loss, (policy_loss, value_loss, entropy, approx_kl, clip_fraction, bc)


def make_update(optimizer, ent_coef, clip_eps):
    @jax.jit
    def update(params, opt_state, batch):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, batch, ent_coef, clip_eps)
        increments, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, increments), opt_state, loss, aux
    return update


@jax.jit
def policy_forward(params, context, valid):
    _, probs, estimate = forward(params, context, valid)
    return probs, estimate


def plan_features(observation, plans, width):
    if 'candidate_valid' in observation:
        from c3_semantic_set import semantic_descriptor_numpy
        context = semantic_descriptor_numpy(observation)
        if context.shape != (plans, width):
            raise ValueError('semantic candidate descriptor does not match checkpoint shape')
        return context, np.asarray(observation['candidate_valid'], np.float32)
    context = np.asarray(observation['candidatecontext'], np.float32).reshape(
        plans, width)
    valid = (np.asarray(observation['candidatevalid']) > .5).astype(np.float32)
    return context, valid


def candidate_dimensions(spaces):
    if 'candidate_valid' in spaces:
        from c3_semantic_set import VALUE_GROUPS
        plans = spaces['candidate_valid'].shape[0]
        width = 1 + sum(3 * math.prod(spaces[value].shape[1:])
                        for value, _, _ in VALUE_GROUPS)
        return plans, width
    plans = spaces['candidatevalid'].shape[0]
    width, remainder = divmod(math.prod(spaces['candidatecontext'].shape), plans)
    if remainder:
        raise ValueError('candidatecontext is not a multiple of the plan count')
    return plans, width


def choose_action(probs, valid, rng, greedy):
    """Sample (train) or argmax (eval) over legal slots; HOLD fallback on 0."""
    choices = np.flatnonzero(valid > 0.5)
    if not len(choices):
        # The environment normally guarantees at least one legal plan. Slot 0
        # is the safe HOLD-style fallback if a degenerate menu ever arrives.
        return 0
    if greedy:
        return int(choices[np.argmax(probs[choices])])
    weights = probs[choices].astype(np.float64)
    total = weights.sum()
    weights = (weights / total) if total > 0 else np.full(len(choices), 1.0 / len(choices))
    return int(rng.choice(choices, p=weights))


def build_update_batch(buffers, params, gamma):
    """Flatten per-worker segments; bootstrap non-terminal tails with V.

    Also freezes the PPO behavior quantities: per-row value estimates (for
    the advantage) come from the behavior parameters, which equal the current
    parameters because updates only happen between collection windows.
    """
    boot_context, boot_valid, owners = [], [], []
    for index, rows in enumerate(buffers):
        if not rows:
            continue
        boot_context.append(rows[-1]['next_context'])
        boot_valid.append(rows[-1]['next_valid'])
        owners.append(index)
    _, boot_values = policy_forward(
        params, jnp.asarray(np.stack(boot_context)),
        jnp.asarray(np.stack(boot_valid)))
    boot_values = dict(zip(owners, np.asarray(boot_values)))
    contexts, valids, actions, logp_old, returns = [], [], [], [], []
    for index, rows in enumerate(buffers):
        if not rows:
            continue
        ret = np.zeros(len(rows), np.float32)
        # The (1 - last) factor on the final row zeroes the bootstrap when the
        # episode actually ended, so R starts from V(s_T) unconditionally.
        accrual = float(boot_values[index])
        for t in reversed(range(len(rows))):
            accrual = rows[t]['reward'] + gamma * (1.0 - float(rows[t]['last'])) * accrual
            ret[t] = accrual
        for t, row in enumerate(rows):
            contexts.append(row['context'])
            valids.append(row['valid'])
            actions.append(row['action'])
            logp_old.append(row['logp_old'])
        returns.append(ret)
    stacked_context = jnp.asarray(np.stack(contexts))
    stacked_valid = jnp.asarray(np.stack(valids))
    stacked_return = jnp.asarray(np.concatenate(returns))
    _, estimates = policy_forward(params, stacked_context, stacked_valid)
    advantage = np.asarray(stacked_return) - np.asarray(estimates)
    # Per-batch advantage normalization; frozen for the multi-epoch update.
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    extra = {}
    if 'robots' in params:
        from semantic_bc import robot_policy
        _, factors = robot_policy(params['robots'], stacked_context, stacked_valid)
        extra['robot_logp_old'] = factors[jnp.arange(len(actions)), jnp.asarray(actions)]
    return dict(context=stacked_context, **extra,
                valid=stacked_valid,
                action=jnp.asarray(np.asarray(actions, np.int32)),
                logp_old=jnp.asarray(np.asarray(logp_old, np.float32)),
                advantage=jnp.asarray(np.asarray(advantage, np.float32)),
                **{'return': stacked_return})


def to_numpy(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def tree_l2_diff(left, right):
    leaves_left = jax.tree_util.tree_leaves(left)
    leaves_right = jax.tree_util.tree_leaves(right)
    return float(np.sqrt(sum(
        float(np.square(np.asarray(a) - np.asarray(b)).sum(dtype=np.float64))
        for a, b in zip(leaves_left, leaves_right))))


def checkpoint_payload(params, opt_state, step, updates, rng, recent_returns, meta):
    return dict(params=to_numpy(params), opt_state=to_numpy(opt_state),
                step=int(step), updates=int(updates),
                rng_state=rng.bit_generator.state,
                recent_returns=list(recent_returns), meta=meta)


def save_checkpoint(logdir, params, opt_state, step, updates, rng,
                    recent_returns, meta):
    directory = logdir / 'ckpt'
    directory.mkdir(parents=True, exist_ok=True)
    name = f'baseline_{int(step):08d}'
    with (directory / f'{name}.pkl').open('wb') as stream:
        pickle.dump(checkpoint_payload(params, opt_state, step, updates, rng,
                                       recent_returns, meta), stream)
    (directory / 'latest').write_text(name + '\n')
    return name


def resolve_checkpoint_path(path):
    path = Path(path)
    if path.is_dir():
        path = path / (path / 'latest').read_text().strip()
    if path.suffix != '.pkl':
        path = path.with_suffix('.pkl')
    if not path.is_file():
        raise FileNotFoundError(f'baseline checkpoint missing: {path}')
    return path


def load_checkpoint(path):
    path = resolve_checkpoint_path(path)
    with path.open('rb') as stream:
        payload = pickle.load(stream)
    restore = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
    payload['params'] = restore(payload['params'])
    payload['opt_state'] = restore(payload['opt_state'])
    return path, payload


def spawn_workers(args, specs):
    if args.fake_workers:
        factories = [(lambda index=index: FakeWorker(
            specs[index], seed=args.seed + 1000 + index))
                     for index in range(len(specs))]
    else:
        factories = [(lambda index=index: WorkerEnv(
            str(args.worker_python), specs[index], timeout=args.worker_timeout,
            threads=args.worker_threads)) for index in range(len(specs))]
    workers = []
    try:
        # Isolated interpreters launch from threads; Habitat never runs inside
        # learner threads. Collect every future for reliable cleanup.
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            futures = [pool.submit(factory) for factory in factories]
            errors = []
            for future in futures:
                try:
                    workers.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
    except BaseException:
        for worker in workers:
            worker.close()
        raise
    return workers


def train(args):
    logdir = Path(args.logdir).resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.worker_spec).read_text())
    if getattr(args, 'environment_seed', None) is not None:
        spec['kwargs']['seed'] = args.environment_seed
    if not args.fake_workers and spec.get('qualification') not in (
            'habitat_observed_exploration', 'contract_test_only'):
        raise ValueError('worker spec must explicitly identify its qualification')
    specs = worker_specs(spec, args.envs, args.worker_gpus,
                         args.worker_gpu_offset,
                         output_root=logdir / 'habitat_workers')
    workers = spawn_workers(args, specs)
    try:
        env = workers[0]
        for worker in workers[1:]:
            if (not same_spaces(worker.obs_space, env.obs_space)
                    or not same_spaces(worker.act_space, env.act_space)):
                raise ValueError('parallel workers must share observation/action spaces')
        plans, width = candidate_dimensions(env.obs_space)
        method = args.baseline
        teacher = None
        teacher_rng = np.random.default_rng([args.seed, 917])
        if method != 'ppo':
            from semantic_bc import load_teacher
            if 'candidate_semantics' not in env.obs_space or env.obs_space['candidate_semantics'].shape[1] != 3:
                raise ValueError('BC requires the three-robot semantic_v2 ABI')
            teacher = load_teacher(args.teacher, args.teacher_pool, spec, env.obs_space)
        algorithm = 'ppo_clip_attention' if method == 'ppo' else method
        meta = dict(algorithm=algorithm, plans=plans,
                    teacher_sha256=file_sha256(args.teacher / 'manifest.json') if teacher else None,
                    bc_scale=args.bc_scale if teacher else 0.,
                    width=width, hidden=args.hidden, seed=args.seed,
                    gamma=args.gamma, ent_coef=args.ent_coef, lr=args.lr,
                    clip_eps=args.clip_eps,
                    batch_steps=args.batch_steps,
                    update_epochs=args.update_epochs)
        optimizer = optax.adam(args.lr)
        rng = np.random.default_rng(args.seed)
        recent_returns = deque(maxlen=32)
        latest = logdir / 'ckpt' / 'latest'
        if latest.is_file():
            _, payload = load_checkpoint(logdir / 'ckpt')
            saved = payload['meta']
            if teacher or saved.get('algorithm') != algorithm:
                raise ValueError('BC runs require a fresh directory and matching algorithm')
            for key in ('plans', 'width', 'hidden'):
                if saved.get(key) != meta[key]:
                    raise ValueError(
                        f'resume network mismatch on {key}: {saved.get(key)} != {meta[key]}')
            params, opt_state = payload['params'], payload['opt_state']
            step, updates = payload['step'], payload['updates']
            rng.bit_generator.state = payload['rng_state']
            recent_returns = deque(payload['recent_returns'], maxlen=32)
            resumed_from = step
        else:
            params = init_baseline(args.seed, width, args.hidden, method)
            opt_state = optimizer.init(params)
            step = updates = 0
            resumed_from = None
        params_at_start = to_numpy(params)
        update = make_update(optimizer, args.ent_coef, args.clip_eps)
        runtime = dict(
            algorithm=algorithm,
            learner='jax_cpu', fake_workers=bool(args.fake_workers),
            config={key: (str(value) if isinstance(value, Path) else value)
                    for key, value in sorted(vars(args).items())},
            network=dict(plans=plans, context_width=width, hidden=args.hidden),
            observation_spaces={key: dict(dtype=value.dtype.str,
                                          shape=list(value.shape))
                                for key, value in env.obs_space.items()
                                if not key.startswith('log/')},
            workers=[worker.worker_info for worker in workers],
            script_sha256=file_sha256(Path(__file__).resolve()),
            python=sys.executable, created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        runtime_path = logdir / 'runtime.json'
        if runtime_path.exists():
            previous = json.loads(runtime_path.read_text())
            for key in ('algorithm', 'network'):
                if previous.get(key) != runtime[key]:
                    raise ValueError(f'resume runtime contract differs on {key}')
        else:
            runtime_path.write_text(json.dumps(runtime, indent=2,
                                               ensure_ascii=False) + '\n')
        metrics_path = logdir / 'training_metrics.jsonl'
        observations = [worker.step({'reset': True, 'plan': np.int32(0)})
                        for worker in workers]
        buffers = [[] for _ in workers]
        episode_return = [0.0] * len(workers)
        started = time.monotonic()
        last_update_step, last_update_time = step, started
        next_save = (step // args.save_every + 1) * args.save_every
        latest_name = None
        teacher_rows = 0
        while step < args.steps:
            contexts, valids = [], []
            for observation in observations:
                context, valid = plan_features(observation, plans, width)
                contexts.append(context)
                valids.append(valid)
            probs, _ = policy_forward(params, jnp.asarray(np.stack(contexts)),
                                      jnp.asarray(np.stack(valids)))
            probs = np.asarray(probs)
            actions = [choose_action(probs[i], valids[i], rng, greedy=False)
                       for i in range(len(workers))]
            # Freeze the behavior log-probability for the PPO ratio.
            logp_old = [float(np.log(max(probs[i][actions[i]], 1e-8)))
                        for i in range(len(workers))]
            # Batched send-then-receive keeps the next Habitat segment in
            # flight for every worker instead of draining per transition.
            for worker, action in zip(workers, actions):
                worker.send(('step', {'reset': False,
                                      'plan': np.int32(action)}))
            rows = [worker.receive() for worker in workers]
            resets = []
            for index, row in enumerate(rows):
                reward = float(np.asarray(row['reward']))
                last = bool(np.asarray(row['is_last']))
                next_context, next_valid = plan_features(row, plans, width)
                buffers[index].append(dict(
                    context=contexts[index], valid=valids[index],
                    action=actions[index], reward=reward, last=last,
                    logp_old=logp_old[index],
                    next_context=next_context, next_valid=next_valid))
                episode_return[index] += reward
                step += 1
                if last:
                    recent_returns.append(episode_return[index])
                    episode_return[index] = 0.0
                    resets.append(index)
                else:
                    observations[index] = row
            for index in resets:
                workers[index].send(('step', {'reset': True,
                                              'plan': np.int32(0)}))
            for index in resets:
                observations[index] = workers[index].receive()
            if step - last_update_step >= args.batch_steps or step == args.steps:
                batch = build_update_batch(buffers, params, args.gamma)
                if teacher:
                    indices = teacher_rng.integers(len(teacher[2]), size=len(batch['action']))
                    batch['teacher'] = tuple(jnp.asarray(x[indices]) for x in teacher)
                    batch['bc_scale'] = args.bc_scale
                    teacher_rows += len(indices)
                for _ in range(args.update_epochs):
                    params, opt_state, loss, aux = update(params, opt_state, batch)
                updates += 1
                (policy_loss, value_loss, entropy, approx_kl,
                 clip_fraction, bc_loss) = (float(np.asarray(value)) for value in aux)
                loss = float(np.asarray(loss))
                for value in (loss, policy_loss, value_loss, entropy):
                    if not math.isfinite(value):
                        raise FloatingPointError('nonfinite baseline training metric')
                now = time.monotonic()
                fps = (step - last_update_step) / max(now - last_update_time, 1e-9)
                with metrics_path.open('a') as stream:
                    stream.write(json.dumps(dict(
                        step=step, updates=updates,
                        ret=(float(np.mean(recent_returns))
                             if recent_returns else None),
                        **{'loss/policy': policy_loss,
                           'loss/value': value_loss, 'loss/bc': bc_loss},
                        teacher_rows=teacher_rows,
                        ent=entropy, approx_kl=approx_kl,
                        clipfrac=clip_fraction, fps=fps)) + '\n')
                buffers = [[] for _ in workers]
                last_update_step, last_update_time = step, now
            if step >= next_save:
                latest_name = save_checkpoint(logdir, params, opt_state, step,
                                              updates, rng, recent_returns, meta)
                next_save = (step // args.save_every + 1) * args.save_every
        latest_name = save_checkpoint(logdir, params, opt_state, step, updates,
                                      rng, recent_returns, meta)
        report = dict(steps=int(step), updates=int(updates),
                      algorithm=algorithm,
                      qualification=('synthetic_smoke_fixture' if args.fake_workers
                                     else spec.get('qualification')),
                      trained=bool(updates), num_envs=args.envs, teacher_rows=teacher_rows,
                      teacher_sha256=meta['teacher_sha256'],
                      worker_steps=[worker.step_count for worker in workers],
                      resumed_from=resumed_from,
                      new_steps=int(step) - int(resumed_from or 0),
                      collection_training_seconds=time.monotonic() - started,
                      recent_episode_return=(float(np.mean(recent_returns))
                                             if recent_returns else None),
                      param_update_l2_since_start=tree_l2_diff(params, params_at_start),
                      checkpoint=latest_name)
        (logdir / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return report
    finally:
        for worker in workers:
            worker.close()


def evaluate(args):
    """Closed-loop frozen-holdout scoring, aligned with evaluate_c3_policy."""
    from evaluate_c3_policy import observation_sha256, verify_episode_start, bind_frozen_ids
    from evaluate_c3_world_model import verify_dataset

    output = args.eval_out.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'evaluation output must be new and empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    _, frozen = verify_dataset(args.eval_dataset)
    if (frozen.get('schema') != 'c3_frozen_observed_openloop'
            or not frozen.get('training_replay_excluded')
            or file_sha256(args.eval_spec) != frozen['worker_spec_sha256']):
        raise ValueError('holdout spec or manifest mismatch')
    if args.checkpoint_sha256 and (frozen.get('independence') or {}).get('status') != 'verified':
        raise ValueError('dataset has no verified independent holdout audit')
    expected = frozen['episodes'][args.start_index:args.start_index + args.eval_episodes]
    if len(expected) != args.eval_episodes:
        raise ValueError('requested more episodes than the fixed holdout contains')
    checkpoint_path = resolve_checkpoint_path(args.ckpt)
    checkpoint_sha = file_sha256(checkpoint_path)
    if args.checkpoint_sha256 and checkpoint_sha != args.checkpoint_sha256:
        raise ValueError('checkpoint digest differs from the declared run')
    _, payload = load_checkpoint(checkpoint_path)
    if file_sha256(checkpoint_path) != checkpoint_sha:
        raise ValueError('checkpoint changed during loading')
    params, meta = payload['params'], payload['meta']
    if meta['algorithm'] != ('ppo_clip_attention' if args.baseline == 'ppo' else args.baseline):
        raise ValueError('checkpoint belongs to another method')
    rng = np.random.default_rng(int(meta.get('seed', 0)) + 99991)
    spec = json.loads(args.eval_spec.read_text())
    # One worker on gpu offset 0, mirroring evaluate_c3_policy.py.
    spec = worker_specs(spec, 1, 1, args.worker_gpu_offset,
                        output_root=output / 'habitat')[0]
    bind_frozen_ids(spec, args.eval_dataset, frozen['episodes'][:args.start_index + args.eval_episodes])
    worker = WorkerEnv(str(args.worker_python), spec,
                       timeout=args.worker_timeout, threads=1)
    try:
        actual_spaces = {
            key: dict(dtype=value.dtype.str, shape=list(value.shape))
            for key, value in worker.obs_space.items()
            if not key.startswith('log/')}
        if actual_spaces != frozen['observation_spaces']:
            raise ValueError('holdout observation spaces differ from the frozen ABI')
        plans, width = candidate_dimensions(worker.obs_space)
        if int(meta.get('plans', plans)) != plans or int(meta.get('width', width)) != width:
            raise ValueError('checkpoint network does not match the holdout ABI')
        # Reset-only skips reproduce the collector's scene/variant/seed schedule.
        for _ in range(args.start_index):
            worker.step({'reset': True, 'plan': np.int32(0)})
        reward_path = output / 'habitat' / 'worker_000' / 'segment_rewards.jsonl'
        reward_rows_seen = 0
        episodes = []
        for index, reference in enumerate(expected, start=args.start_index):
            observation = worker.step({'reset': True, 'plan': np.int32(0)})
            assignment = worker.worker_info.get('scene_assignment') or {}
            actual = (assignment.get('scene_id'), assignment.get('variant_id'),
                      worker.worker_info.get('episode_seed'))
            wanted = (reference['scene_id'], reference.get('variant_id'),
                      reference['episode_seed'])
            if actual != wanted:
                raise ValueError(f'holdout episode {index} changed: {actual} != {wanted}')
            start_hash = observation_sha256(observation, actual_spaces)
            verify_episode_start(args.eval_dataset, reference, actual_spaces, start_hash, observation)
            with (output / 'episode_starts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=index, scene_id=actual[0],
                    episode_seed=actual[2], observation_sha256=start_hash)) + '\n')
            total_reward = 0.0
            discounted_return = 0.0
            steps = 0
            decision_times = []
            for segment in range(args.max_segments):
                started = time.perf_counter()
                context, valid = plan_features(observation, plans, width)
                probs, _ = policy_forward(params, jnp.asarray(context[None]),
                                          jnp.asarray(valid[None]))
                slot = choose_action(np.asarray(probs)[0], valid, rng, greedy=True)
                decision_times.append((time.perf_counter() - started) * 1000)
                if not valid[slot]:
                    raise ValueError(f'policy selected invalid plan {slot}')
                with (output / 'actions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(index=index,
                        decision_step=segment + 1, plan_slot=slot)) + '\n')
                try:
                    observation = worker.step({'reset': False,
                                               'plan': np.int32(slot)})
                except Exception as error:
                    try:
                        worker_return_code = worker.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        worker_return_code = None
                    failure = dict(index=index, scene_id=actual[0],
                                   variant_id=actual[1], episode_seed=actual[2],
                                   decision_step=segment + 1, plan_slot=slot,
                                   action_selection='argmax',
                                   worker_return_code=worker_return_code,
                                   error=repr(error))
                    (output / 'failure.json').write_text(
                        json.dumps(failure, indent=2, ensure_ascii=False) + '\n')
                    raise
                reward = float(observation['reward'])
                total_reward += reward
                discounted_return += args.eval_gamma ** steps * reward
                steps += 1
                if bool(observation['is_last']):
                    break
            reward_rows = [json.loads(line)
                           for line in reward_path.read_text().splitlines()]
            current = reward_rows[reward_rows_seen:]
            reward_rows_seen = len(reward_rows)
            if len(current) != steps or not current:
                raise ValueError('reward ledger does not match policy transitions')
            last = current[-1]
            row = dict(index=index, scene_id=actual[0], variant_id=actual[1],
                       episode_seed=actual[2],
                       initial_observation_sha256=start_hash, steps=steps,
                       terminal=bool(observation['is_terminal']),
                       truncated=bool(observation['is_last'] and not
                                      observation['is_terminal']),
                       task_complete=bool(sum(v['raw']['task_completion']
                                              for v in current)),
                       task_failed=bool(sum(v['raw']['task_failure']
                                            for v in current)),
                       return_=total_reward,
                       discounted_return=discounted_return,
                       gamma=args.eval_gamma,
                       simulated_time_s=sum(v['raw']['time_s'] for v in current),
                       collision_count=sum(v['raw']['collision_count'] for v in current),
                       energy_wh=sum(v['raw']['energy_wh'] for v in current),
                       decision_latency_p95_ms=float(np.percentile(decision_times, 95)),
                       coverage_fraction=last['coverage_fraction'],
                       minimum_floor_coverage_fraction=(
                           last['minimum_floor_coverage_fraction']),
                       task_order_valid=last.get('task_order_valid'),
                       task_completion_order=last.get('task_completion_order'),
                       task_order_rejected=last.get('task_order_rejected'),
                       failure_reason=last['failure_reason'])
            episodes.append(row)
            # A long Habitat run may hit its scheduler limit before all
            # held-out episodes finish. Keep completed outcomes reviewable.
            with (output / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(json.dumps(row, ensure_ascii=False), flush=True)
        report = dict(schema='c3_frozen_closedloop_report',
                      method=args.baseline, discount_gamma=args.eval_gamma,
                      action_selection='argmax',
                      policy_platform='cpu',
                      policy_impl_sha256=file_sha256(Path(__file__).resolve()),
                      checkpoint_id=checkpoint_path.stem,
                      checkpoint_agent_sha256=checkpoint_sha,
                      algorithm=str(meta.get('algorithm',
                                             'ppo_clip_attention')),
                      frozen_sha256=frozen['frozen_sha256'],
                      episode_count=len(episodes),
                      completion_rate=float(np.mean([v['task_complete']
                                                     for v in episodes])),
                      mean_coverage_fraction=float(np.mean([
                          v['coverage_fraction'] for v in episodes])),
                      mean_minimum_floor_coverage_fraction=float(np.mean([
                          v['minimum_floor_coverage_fraction'] for v in episodes])),
                      mean_return=float(np.mean([v['return_'] for v in episodes])),
                      mean_discounted_return=float(np.mean(
                          [v['discounted_return'] for v in episodes])),
                      failure_reasons=dict(Counter(v['failure_reason']
                                                   for v in episodes if v['failure_reason'])),
                      episodes=episodes)
        (output / 'report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return report
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logdir', type=Path)
    parser.add_argument('--steps', type=int, default=20000,
                        help='cumulative environment steps across all workers')
    parser.add_argument('--envs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20260922)
    parser.add_argument('--environment-seed', type=int)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='discount per decision segment')
    parser.add_argument('--ent-coef', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--batch-steps', type=int, default=128,
                        help='environment steps collected per update batch')
    parser.add_argument('--update-epochs', type=int, default=4,
                        help='PPO epochs over each on-policy batch')
    parser.add_argument('--clip-eps', type=float, default=0.2,
                        help='PPO ratio clipping range 1 +/- eps')
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--worker-python', type=Path, default=DEFAULT_WORKER_PYTHON)
    parser.add_argument('--worker-spec', type=Path, default=DEFAULT_WORKER_SPEC)
    parser.add_argument('--worker-timeout', type=int, default=900)
    parser.add_argument('--worker-threads', type=int, default=1)
    parser.add_argument('--worker-gpus', type=int, default=1)
    parser.add_argument('--worker-gpu-offset', type=int, default=0)
    parser.add_argument('--fake-workers', action='store_true',
                        help='synthetic CPU smoke fixture; never a Habitat result')
    parser.add_argument('--baseline', choices=('ppo', 'ppo_bc_same_teacher', 'mappo_bc'), default='ppo')
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--teacher-pool', type=Path)
    parser.add_argument('--bc-scale', type=float, default=.03)
    parser.add_argument('--eval-only', action='store_true',
                        help='closed-loop frozen-holdout scoring instead of training')
    parser.add_argument('--ckpt', type=Path,
                        help='checkpoint pickle or directory holding latest')
    parser.add_argument('--eval-out', type=Path)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--eval-gamma', type=float, default=1 - 1 / 333)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--eval-spec', type=Path, default=DEFAULT_EVAL_SPEC)
    parser.add_argument('--eval-dataset', type=Path, default=DEFAULT_EVAL_DATASET)
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--max-segments', type=int, default=64)
    args = parser.parse_args()
    if args.eval_only:
        if args.ckpt is None or args.eval_out is None:
            parser.error('--eval-only requires --ckpt and --eval-out')
        if min(args.eval_episodes, args.max_segments, args.worker_timeout) < 1:
            parser.error('evaluation episode, segment and timeout counts must be positive')
        if min(args.start_index, args.worker_gpu_offset) < 0 or not 0 < args.eval_gamma <= 1:
            parser.error('invalid start index, worker GPU offset, or evaluation discount')
        evaluate(args)
        return
    if args.logdir is None:
        parser.error('--logdir is required for training')
    if min(args.steps, args.envs, args.hidden, args.batch_steps,
           args.update_epochs, args.save_every, args.worker_timeout,
           args.worker_threads, args.worker_gpus) < 1:
        parser.error('step, batch and worker parameters must be positive')
    if args.worker_gpu_offset < 0:
        parser.error('worker GPU offset must be nonnegative')
    if not 0.0 < args.gamma <= 1.0:
        parser.error('gamma must be in (0, 1]')
    if not 0.0 < args.clip_eps < 1.0:
        parser.error('clip eps must be in (0, 1)')
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        parser.error('learning rate must be finite and positive')
    if not math.isfinite(args.ent_coef) or args.ent_coef < 0.0:
        parser.error('entropy coefficient must be finite and nonnegative')
    if args.steps % args.envs:
        parser.error('training budget must be divisible by worker count')
    if args.baseline != 'ppo' and (not args.teacher or not args.teacher_pool
                                   or not math.isfinite(args.bc_scale) or args.bc_scale <= 0):
        parser.error('BC requires a semantic teacher dataset, pool, and positive scale')
    train(args)


if __name__ == '__main__':
    main()
