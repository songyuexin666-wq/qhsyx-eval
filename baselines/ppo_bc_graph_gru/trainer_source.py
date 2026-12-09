"""LIFT GraphEncoder + GRU + on-policy PPO, with separate teacher BC.

No learned dynamics, decoder, future prediction or imagination. This pilot
shares LIFT's actual JAX GraphEncoder implementation and 256x3 configuration.
It does not claim a completed matched-budget comparison with LIFT.
"""
import argparse
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / 'third_party/dreamerv3'))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import ninjax as nj
import optax
import embodied.jax.nets as nn
from c3_dreamerv3_graph_agent import GraphEncoder, teacher_plan_distribution

KEYS = ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask',
        'candidates', 'candidatevalid', 'candidatecontext', 'frameage')


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


class GraphGRUPolicy(nj.Module):
    def __init__(self, spaces, units=256, hidden=256):
        self.spaces, self.units, self.hidden = spaces, units, hidden
        self.encoder = GraphEncoder(spaces, units=units, layers=3, name='enc')

    def recurrent(self, hidden, token, previous, reward, first):
        hidden = jnp.where(first[..., None], 0., hidden)
        previous = jnp.where(first[..., None], 0., previous)
        reward = jnp.where(first, 0., reward)
        inp = jnp.concatenate([token, symlog(previous), symlog(reward)[..., None]], -1)
        gates = self.sub('gru_input_gates', nn.Linear, 2 * self.hidden)(nn.cast(inp))
        gates += self.sub('gru_hidden_gates', nn.Linear, 2 * self.hidden)(nn.cast(hidden))
        reset, update = jnp.split(jax.nn.sigmoid(gates.astype(jnp.float32)), 2, -1)
        proposed = self.sub('gru_input_state', nn.Linear, self.hidden)(nn.cast(inp))
        proposed += self.sub('gru_hidden_state', nn.Linear, self.hidden)(nn.cast(reset * hidden))
        proposed = jnp.tanh(proposed.astype(jnp.float32))
        return update * hidden + (1. - update) * proposed

    def heads(self, hidden, context, valid):
        memory = jnp.broadcast_to(hidden[..., None, :], (*context.shape[:-1], self.hidden))
        x = jnp.concatenate([memory, symlog(context)], -1)
        x = jax.nn.silu(self.sub('actor_hidden', nn.Linear, self.hidden)(nn.cast(x)))
        logits = self.sub('actor_logits', nn.Linear, 1)(x)[..., 0].astype(jnp.float32)
        logits = jnp.where(valid > .5, logits, -1e30)
        v = jax.nn.silu(self.sub('critic_hidden', nn.Linear, self.hidden)(nn.cast(hidden)))
        value = self.sub('critic_value', nn.Linear, 1)(v)[..., 0].astype(jnp.float32)
        return logits, value

    def step(self, obs, hidden, previous, reward, first):
        _, _, token = self.encoder({}, obs, first, False)
        hidden = self.recurrent(hidden, token.astype(jnp.float32), previous, reward, first)
        context = obs['candidatecontext'].reshape((*first.shape, 64, 64))
        logits, value = self.heads(hidden, context, obs['candidatevalid'])
        return hidden, logits, value

    def sequence(self, batch):
        first = batch['first']
        _, _, tokens = self.encoder({}, batch['obs'], first, True)

        def body(hidden, row):
            token, previous, reward, reset = row
            hidden = self.recurrent(hidden, token.astype(jnp.float32), previous, reward, reset)
            return hidden, hidden

        _, hidden = jax.lax.scan(body, batch['initial_hidden'],
            (tokens, batch['previous'], batch['previous_reward'], first))
        context = batch['obs']['candidatecontext'].reshape((-1, 64, 64))
        return self.heads(hidden, context, batch['obs']['candidatevalid'])


def bc_loss(logits, batch):
    valid = batch['obs']['candidatevalid'] > .5
    logits = jnp.where(valid, logits, -1e30)
    distribution = teacher_plan_distribution(batch['obs']['candidates'], valid, batch['action'])
    nll = -(distribution * jax.nn.log_softmax(logits, -1)).sum(-1)
    mask = batch['mask']
    loss = (nll * mask).sum() / jnp.maximum(mask.sum(), 1.)
    accuracy = ((jnp.argmax(logits, -1) == batch['action']) * mask).sum() / jnp.maximum(mask.sum(), 1.)
    return loss, accuracy


def gae(rewards, values, next_values, terminals, lasts, gamma=.99, lam=.95):
    rewards, values, next_values = map(lambda x: np.asarray(x, np.float32), (rewards, values, next_values))
    advantage = np.zeros_like(rewards)
    carry = 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1. - terminals[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (1. - lasts[t]) * carry
        advantage[t] = carry
    return advantage, advantage + values


def ppo_terms(logits, values, online):
    log_probs = jax.nn.log_softmax(logits, -1)
    logp = jnp.take_along_axis(log_probs, online['action'][:, None], -1)[:, 0]
    ratio = jnp.exp(logp - jax.lax.stop_gradient(online['old_logp']))
    advantage = jax.lax.stop_gradient(online['advantage'])
    mean = lambda value: (value * online['mask']).sum() / jnp.maximum(online['mask'].sum(), 1.)
    policy = -mean(jnp.minimum(ratio * advantage, jnp.clip(ratio, .8, 1.2) * advantage))
    old_value = jax.lax.stop_gradient(online['old_value'])
    target = jax.lax.stop_gradient(online['target'])
    clipped_value = old_value + jnp.clip(values - old_value, -.2, .2)
    value = .5 * mean(jnp.maximum((values - target) ** 2, (clipped_value - target) ** 2))
    entropy = mean(-(jnp.exp(log_probs) * log_probs).sum(-1))
    return dict(policy_loss=policy, value_loss=value, entropy=entropy,
        approx_kl=mean((ratio - 1.) - jnp.log(jnp.maximum(ratio, 1e-8))),
        clip_fraction=mean((jnp.abs(ratio - 1.) > .2).astype(jnp.float32)))


def load_teachers(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    train, validation = [], []
    for row in manifest['files']:
        path = root / row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('teacher hash mismatch')
        with np.load(path) as source:
            data = {k: source[k] for k in source.files}
        (train if row['split'] == 'train' else validation).append(data)
    if not train or not validation:
        raise ValueError('teacher train/validation split is required')
    return manifest, train, validation


def pack(rows, length, initial_hidden):
    count = len(rows)
    if not count or count > length:
        raise ValueError('invalid sequence length')
    result = {'obs': {key: np.stack([x['obs'][key] for x in rows] +
                        [np.zeros_like(rows[0]['obs'][key])] * (length - count)) for key in KEYS}}
    # Padding still has a finite, legal softmax; losses use the independent mask.
    result['obs']['candidatevalid'][count:, 0] = 1.
    for key in ('previous', 'previous_reward', 'first', 'action', 'old_logp', 'old_value', 'advantage', 'target'):
        example = np.asarray(rows[0][key])
        result[key] = np.stack([np.asarray(x[key]) for x in rows] +
                              [np.zeros_like(example)] * (length - count))
    result['mask'] = np.asarray([1.] * count + [0.] * (length - count), np.float32)
    result['initial_hidden'] = np.asarray(initial_hidden, np.float32)
    return jax.tree_util.tree_map(jnp.asarray, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--worker-python', default='/home/aslam/c3/bin/c3-habitat-python')
    p.add_argument('--worker-gpu-offset', type=int, default=1)
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=256)
    p.add_argument('--seed', type=int, default=20261220)
    p.add_argument('--rollout', type=int, default=8)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--bc-warmup', type=int, default=20)
    p.add_argument('--bc-scale', type=float, default=.03)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--units', type=int, default=256)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--synthetic', action='store_true', help='gradient plumbing only; never a Habitat score')
    a = p.parse_args()
    if (min(a.steps, a.rollout, a.epochs, a.units, a.hidden) < 1
            or a.bc_scale <= 0 or min(a.bc_warmup, a.worker_gpu_offset) < 0):
        raise ValueError('invalid training parameters')
    a.output.mkdir(parents=True, exist_ok=False)
    manifest, teachers, validation = load_teachers(a.teacher)
    rng = np.random.default_rng(a.seed)
    example = {k: teachers[0][k][0] for k in KEYS}
    spaces = {k: SimpleNamespace(shape=v.shape) for k, v in example.items()}
    net = GraphGRUPolicy(spaces, units=a.units, hidden=a.hidden, name='policy')
    pure_step = nj.pure(net.step)
    state, _ = pure_step({}, {k: jnp.asarray(v[None]) for k,v in example.items()},
        jnp.zeros((1,a.hidden)), jnp.zeros((1,64)), jnp.zeros(1), jnp.ones(1,bool), seed=a.seed, create=True)
    forward = jax.jit(lambda params, obs, h, pc, pr, first:
        pure_step(params, obs, h, pc, pr, first, seed=0, create=False, modify=False)[1])
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(a.lr))
    opt_state = optimizer.init(state)

    def objective(online, teacher, warm=False):
        teacher_logits, _ = net.sequence(teacher)
        bc, acc = bc_loss(teacher_logits, teacher)
        if warm:
            return bc, dict(bc_loss=bc, bc_accuracy=acc)
        logits, values = net.sequence(online)
        terms = ppo_terms(logits, values, online)
        loss = terms['policy_loss'] + .5 * terms['value_loss'] - .001 * terms['entropy'] + a.bc_scale * bc
        return loss, dict(terms, bc_loss=bc, bc_accuracy=acc)

    def make_update(warm):
        pure_loss = nj.pure(lambda online, teacher: objective(online, teacher, warm))
        def loss(params, online, teacher):
            return pure_loss(params, online, teacher, seed=0, create=False, modify=False)[1]
        @jax.jit
        def update(params, opt, online, teacher):
            (value, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, online, teacher)
            updates, opt = optimizer.update(grads, opt, params)
            params = optax.apply_updates(params, updates)
            return params, opt, dict(metrics, loss=value, gradient_norm=optax.global_norm(grads))
        return update
    warm_update, ppo_update = make_update(True), make_update(False)

    def teacher_batch(params, dataset=None, start=None):
        data = teachers[int(rng.integers(len(teachers)))] if dataset is None else dataset
        total = len(data['action'])
        start = int(rng.integers(total)) if start is None else start
        h = np.zeros((1,a.hidden),np.float32)
        pc = np.zeros(64,np.float32)
        pr = 0.
        rows = []
        # Burn in the true prefix with current parameters; truncate gradients at the chunk boundary.
        for t in range(min(total,start+a.rollout)):
            obs = {k:data[k][t] for k in KEYS}
            if t < start:
                h, _, _ = forward(params, {k:jnp.asarray(v[None]) for k,v in obs.items()},
                    jnp.asarray(h),jnp.asarray(pc[None]),jnp.asarray([pr]),jnp.asarray([t==0]))
                h=np.asarray(h)
            else:
                rows.append(dict(obs=obs,previous=pc.copy(),previous_reward=np.float32(pr),first=np.bool_(t==0),
                    action=data['action'][t],old_logp=np.float32(0),old_value=np.float32(0),
                    advantage=np.float32(0),target=np.float32(0)))
            pc=data['candidatecontext'][t].reshape(64,64)[data['action'][t]]
            pr=float(data['reward'][t])
        return pack(rows,a.rollout,h[0])

    parameters = sum(x.size for x in jax.tree_util.tree_leaves(state))
    config = dict(schema='sunrh_graph_gru_ppo_bc_v1', arguments={k:str(v) if isinstance(v,Path) else v
        for k,v in vars(a).items()}, parameter_count=parameters, encoder='LIFT actual GraphEncoder',
        encoder_layers=3, no_world_model=True, bc_target='LIFT teacher_plan_distribution',
        teacher_manifest_sha256=hashlib.sha256((a.teacher/'manifest.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), devices=[str(d) for d in jax.devices()],
        synthetic=a.synthetic, formal_comparison=False)
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    def log(row):
        row={k:float(v) if isinstance(v,(np.generic,jax.Array)) else v for k,v in row.items()}
        with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    print(json.dumps(dict(event='initialized',parameters=parameters,devices=config['devices'])),flush=True)
    before = teacher_batch(state,validation[0],0)
    pure_validation = nj.pure(lambda batch: bc_loss(net.sequence(batch)[0], batch))
    evaluate_bc = jax.jit(lambda params, batch:
        pure_validation(params, batch, seed=0, create=False, modify=False)[1])
    initial_bc_loss, initial_bc_accuracy = evaluate_bc(state, before)
    log(dict(stage='heldout_initial_chunk', bc_loss=float(initial_bc_loss), bc_accuracy=float(initial_bc_accuracy)))
    for index in range(a.bc_warmup):
        batch=teacher_batch(state)
        state,opt_state,metrics=warm_update(state,opt_state,batch,batch)
        log(dict(stage='bc_warmup',update=index+1,**{k:float(v) for k,v in metrics.items()}))
    heldout_loss, heldout_accuracy = evaluate_bc(state, before)
    log(dict(stage='heldout_after_warmup_chunk', bc_loss=float(heldout_loss), bc_accuracy=float(heldout_accuracy)))
    worker=None
    try:
        if not a.synthetic:
            from train_c3_dreamerv3_official import worker_specs,WorkerEnv
            spec=json.loads(a.spec.read_text())
            spec['kwargs']['seed']=a.seed
            spec['kwargs']['episode_segments']=64
            item=worker_specs(spec,1,1,a.worker_gpu_offset,output_root=a.output/'habitat')[0]
            worker=WorkerEnv(a.worker_python,item,threads=1,timeout=900)
            observation=worker.step(dict(reset=True,plan=np.int32(0)))
        else:observation=dict(example,is_first=np.bool_(True))
        h=np.zeros((1,a.hidden),np.float32);pc=np.zeros(64,np.float32);pr=0.;first=True
        prefix=[];steps=0;updates=0;completed=0;started=time.monotonic()
        while steps<a.steps:
            rows=[];initial=h[0].copy();reward_sum=0.
            for _ in range(min(a.rollout,a.steps-steps)):
                obs={k:np.asarray(observation[k]) for k in KEYS}
                hn,logits,value=forward(state,{k:jnp.asarray(v[None]) for k,v in obs.items()},
                    jnp.asarray(h),jnp.asarray(pc[None]),jnp.asarray([pr]),jnp.asarray([first]))
                logp=np.asarray(jax.nn.log_softmax(logits,-1))[0]
                action=int(rng.choice(64,p=np.asarray(jax.nn.softmax(logits,-1))[0].astype(np.float64)/
                    np.asarray(jax.nn.softmax(logits,-1))[0].sum(dtype=np.float64)))
                if not obs['candidatevalid'][action]:raise ValueError('invalid policy action')
                next_pc=obs['candidatecontext'].reshape(64,64)[action]
                if worker is not None:
                    nxt=worker.step(dict(reset=False,plan=np.int32(action)))
                    reward=float(nxt['reward']);last=bool(nxt['is_last']);terminal=bool(nxt['is_terminal'])
                else:
                    nxt=dict(example);reward=float(action==int(np.flatnonzero(example['candidatevalid'])[0]))
                    last=(steps+1)%8==0;terminal=last
                _,_,nv=forward(state,{k:jnp.asarray(nxt[k][None]) for k in KEYS},hn,
                    jnp.asarray(next_pc[None]),jnp.asarray([reward]),jnp.asarray([False]))
                rows.append(dict(obs=obs,previous=pc.copy(),previous_reward=np.float32(pr),first=np.bool_(first),
                    action=np.int32(action),old_logp=np.float32(logp[action]),old_value=np.float32(value[0]),
                    reward=reward,next_value=float(nv[0]),last=last,terminal=terminal))
                prefix.append((obs,pc.copy(),pr,first));steps+=1;reward_sum+=reward
                observation=nxt;h=np.asarray(hn);pc=next_pc;pr=reward;first=False
                if last:
                    completed+=1;prefix=[];h=np.zeros_like(h);pc=np.zeros_like(pc);pr=0.;first=True
                    observation=worker.step(dict(reset=True,plan=np.int32(0))) if worker else dict(example)
            advantages,targets=gae([x['reward'] for x in rows],[x['old_value'] for x in rows],
                [x['next_value'] for x in rows],[x['terminal'] for x in rows],[x['last'] for x in rows])
            advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
            for row,adv,target in zip(rows,advantages,targets):
                row.update(advantage=np.float32(adv),target=np.float32(target))
            online=pack(rows,a.rollout,initial)
            for _ in range(a.epochs):
                teacher=teacher_batch(state)
                state,opt_state,metrics=ppo_update(state,opt_state,online,teacher)
                updates+=1
            # Refresh live recurrent state after parameter updates using the delivered episode prefix.
            h=np.zeros_like(h)
            for po,pp,rr,ff in prefix:
                h,_,_=forward(state,{k:jnp.asarray(v[None]) for k,v in po.items()},
                    jnp.asarray(h),jnp.asarray(pp[None]),jnp.asarray([rr]),jnp.asarray([ff]))
            h=np.asarray(h)
            metrics={k:float(v) for k,v in metrics.items()}
            if not all(math.isfinite(v) for v in metrics.values()):raise FloatingPointError(metrics)
            log(dict(stage='ppo_bc',steps=steps,updates=updates,episodes=completed,
                rollout_reward=reward_sum,environment_steps_per_second=steps/(time.monotonic()-started),**metrics))
            temporary=a.output/'checkpoint.tmp'
            with temporary.open('wb') as f:pickle.dump(dict(params=jax.device_get(state),optimizer=jax.device_get(opt_state),
                config=config,steps=steps,updates=updates,numpy_rng=rng.bit_generator.state),f)
            os.replace(temporary,a.output/'checkpoint.pkl')
        with (a.output/'checkpoint.pkl').open('rb') as f:restored=pickle.load(f)
        if not all(np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(
            jax.tree_util.tree_leaves(state),jax.tree_util.tree_leaves(restored['params']))):
            raise ValueError('checkpoint restoration mismatch')
        result=dict(completed=True,steps=steps,updates=updates,bc_updates=a.bc_warmup,
            checkpoint_roundtrip=True,synthetic=a.synthetic,formal_comparison=False,
            seconds=time.monotonic()-started)
        (a.output/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    finally:
        if worker is not None:worker.close()


if __name__=='__main__':main()
