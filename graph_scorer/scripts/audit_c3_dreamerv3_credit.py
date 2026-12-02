#!/usr/bin/env python3
"""Audit late value-loss gradient to early observed nodes on a saved model.

This is a differentiability test, not an accuracy or task-success evaluation.
The unit target probes the gradient route and is never added to training replay.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--upstream',
        default=Path(__file__).resolve().parents[2] / 'third_party' / 'dreamerv3')
    p.add_argument('--run',required=True)
    p.add_argument('--length',type=int,default=8)
    args = p.parse_args()
    from train_c3_dreamerv3_official import verify_upstream
    sys.path.insert(0,str(verify_upstream(args.upstream)))
    import elements
    import embodied.jax
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import numpy as np
    from c3_dreamerv3_graph_agent import GraphEncoder
    from dreamerv3.rssm import RSSM
    root = Path(args.run)
    cfg = elements.Config.load(str(root/'config.yaml'))
    embodied.jax.nets.COMPUTE_DTYPE = getattr(jnp, cfg.jax.compute_dtype)
    checkpoint = root/'ckpt'/(root/'ckpt/latest').read_text().strip()/'agent.pkl'
    with checkpoint.open('rb') as stream:
        saved = pickle.load(stream)  # trusted local checkpoint only
    params = {k:jnp.asarray(v) for k,v in saved['params'].items()
              if k.startswith(('enc/','dyn/','val/'))}
    keys = ('graphnodes','graphmask','graphtypes','graphedges','edgemask',
            'candidates','candidatevalid','frameage')
    window = None
    for path in sorted((root/'replay').glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            for start in np.flatnonzero(data['is_first']):
                end = start+args.length
                if end<=len(data['is_first']) and not data['is_first'][start+1:end].any():
                    window = {k:np.array(data[k][None,start:end]) for k in (*keys,'is_first','plan')}
                    break
        if window is not None:
            break
    if window is None:
        raise ValueError('no contiguous episode window of requested length in replay')
    spaces = {k:elements.Space(np.float32,window[k].shape[2:]) for k in keys}
    actions = {'plan':elements.Space(np.int32,(),0,window['candidatevalid'].shape[-1])}
    encoder = GraphEncoder(spaces,units=min(cfg.agent.enc.simple.units,256),layers=3,name='enc')
    dyn = RSSM(actions,**cfg.agent.dyn.rssm,name='dyn')
    value = embodied.jax.MLPHead(elements.Space(np.float32,()),**cfg.agent.value,name='val')
    obs = {k:jnp.asarray(window[k]) for k in keys}
    reset = jnp.asarray(window['is_first'])
    previous = {'plan':jnp.concatenate([jnp.zeros((1,1),jnp.int32),jnp.asarray(window['plan'][:,:-1])],1)}
    def late_loss(first_nodes):
        current = dict(obs,graphnodes=obs['graphnodes'].at[:,0].set(first_nodes))
        _,_,token = encoder({},current,reset,training=False)
        _,_,feature = dyn.observe(dyn.initial(1),token,previous,reset,training=False)
        feature = jnp.concatenate([feature['deter'],feature['stoch'].reshape((1,args.length,-1))],-1)
        return value(feature[:,-1],1).loss(jnp.ones((1,),jnp.float32)).mean()
    pure = nj.pure(late_loss)
    loss, gradient = jax.value_and_grad(lambda x:pure(params,x,seed=0)[1])(obs['graphnodes'][:,0])
    gradient = np.asarray(jax.device_get(gradient)).reshape(1,-1,36)
    active = window['graphmask'][:,0].astype(bool)
    early_norm = float(np.linalg.norm(gradient[active]))
    padding_norm = float(np.linalg.norm(gradient[~active]))
    report = dict(audit='late_value_gradient_not_task_accuracy',length=args.length,
                  loss=float(loss),early_observation_gradient_l2=early_norm,
                  padding_gradient_l2=padding_norm,
                  no_outcome_heads=not any('outcome' in k or 'q8' in k for k in saved['params']),
                  replay_value_gradient_enabled=bool(cfg.agent.repval_grad))
    if not np.isfinite(early_norm) or early_norm<=0 or padding_norm!=0:
        raise AssertionError(report)
    if not report['no_outcome_heads'] or not report['replay_value_gradient_enabled']:
        raise AssertionError(report)
    (root/'credit_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
