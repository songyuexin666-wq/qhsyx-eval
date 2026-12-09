"""Actual delivered E128/R3/K385 construction, prior-pool latency and Replay bytes."""
import argparse
import json
from pathlib import Path
import numpy as np
from c3_evaluation_contract import file_sha256
from profile_c3_latency_and_menu import measure


def construction(args):
    from c3_dreamerv3_habitat_env import make_env
    from graph_scorer.c3.world_model.nsr_delivered import current_templates
    from c3_nsr_evaluation import audit_kb_reset
    source=json.loads(args.spec.read_text());kwargs=dict(source['kwargs'],output=str(args.output/'habitat'))
    env=make_env(**kwargs)
    try:
        obs=env.step({'reset':True,'plan':np.int32(0)})
        frame=env.provider.nsr_frame;snapshot=env.decision.planning_snapshot
        call=lambda:current_templates(snapshot,frame,entity_capacity=128,
            skill_state=env.boundary.metadata.get('skill_state'),mission=env.decision.cycle_result.get('mission'))
        timing=measure(call,repeats=args.repeats,warmup=1)
        assert obs['nsr_template_candidate_valid'].shape==(385,)
        numeric={k:np.asarray(v) for k,v in obs.items() if not k.startswith('log/')}
        np.savez_compressed(args.output/'observation.npz',**numeric)
        reset=audit_kb_reset(env.nsr_directory,obs)
        return dict(schema='c3_nsr_construction_profile_v1',scope='dev_engineering_smoke',
            spec_sha256=file_sha256(args.spec),scene_sha256=file_sha256(kwargs['scene']),
            gpu=kwargs.get('gpu_device_id'),shared_gpu_load=True,execution_segments=0,
            batch=1,entity_capacity=128,robot_capacity=3,template_capacity=385,
            delivered_context_count=len(frame.contexts),current_templates=timing,kb_reset=reset,
            observation_bytes=sum(v.nbytes for v in numeric.values()),
            nsr_observation_bytes=sum(v.nbytes for k,v in numeric.items() if k.startswith(('nsr_','kb_'))),
            fields={k:dict(shape=list(v.shape),dtype=v.dtype.str,bytes=v.nbytes) for k,v in numeric.items()})
    finally: env.close()


def future_pool(args):
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import elements
    import embodied.jax.nets as nn
    from c3_dreamerv3_graph_agent import SemanticSetAgent
    nn.COMPUTE_DTYPE=jnp.float32
    cfg=json.loads(args.model_identity.read_text())['config']
    with np.load(args.observation,allow_pickle=False) as data: obs={k:np.array(data[k])[None] for k in data.files}
    spaces={k:elements.Space(v.dtype,v.shape[1:]) for k,v in obs.items()}
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces,{'plan':elements.Space(np.int32,(),0,obs['candidate_valid'].shape[-1])},elements.Config(cfg))
    with np.load(args.latent,allow_pickle=False) as data: feat={k:jnp.asarray(data[k]) for k in data.files}
    fn=lambda inputs:model._future_pool(feat,inputs)
    params=nj.init(fn)({},obs,seed=args.seed)
    run=jax.jit(nj.pure(fn))
    call=lambda:run(params,obs,seed=args.seed)[1]
    output=call();jax.block_until_ready(output)
    timing=measure(call,repeats=args.repeats,warmup=1)
    with np.load(args.replay_chunk,allow_pickle=False) as data:
        replay_fields={k:dict(shape=list(data[k].shape[1:]),dtype=data[k].dtype.str,
            bytes=int(np.prod(data[k].shape[1:]))*data[k].dtype.itemsize) for k in data.files}
    per_transition=sum(v['bytes'] for v in replay_fields.values())
    return dict(schema='c3_nsr_future_pool_profile_v1',scope='untrained_dev_component_only',
        observation_sha256=file_sha256(args.observation),model_identity_sha256=file_sha256(args.model_identity),
        actual_model_config=cfg,device=[str(d) for d in jax.devices()],batch=1,
        entity_capacity=128,robot_capacity=3,template_capacity=385,compile_excluded=True,
        full_default_training_fit='unmeasured',default_training_dimensions=dict(B=8,T=32,imag_last=8,H=15),
        future_pool=timing,replay_bytes_per_transition=per_transition,
        replay_capacity=args.replay_capacity,replay_raw_array_bytes=per_transition*args.replay_capacity,
        replay_overhead='excluded: Python/index/allocator/chunk metadata',replay_fields=replay_fields,
        source_replay_sha256=file_sha256(args.replay_chunk))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('construction','future-pool'))
    for key in ('spec','observation','model-identity','latent','replay-chunk'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--replay-capacity',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=20261209)
    args=parser.parse_args()
    if args.repeats<1 or args.replay_capacity<1: parser.error('positive counts required')
    args.output.mkdir(parents=True,exist_ok=False)
    report=construction(args) if args.mode=='construction' else future_pool(args)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__': main()
