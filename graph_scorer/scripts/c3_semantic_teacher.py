"""Versioned, observation-only semantic teachers; host identity stays out of Replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA

SEMANTIC_TEACHER_SCHEMA='c3_semantic_teacher_replay_v1'
POOL_SCHEMA='declared_semantic_teacher_train_pool_v1'
OBSERVATION_CONTRACT='delivered_policy_observation_only_v1'


def descriptor_sha256(value):
    value=np.ascontiguousarray(value,dtype='<f4')
    return hashlib.sha256(value.tobytes()).hexdigest()


def validate_train_pool(pool, worker_spec):
    from train_c3_dreamerv3_official import _scene_pool
    if (pool.get('schema')!=POOL_SCHEMA or pool.get('split')!='train'
            or pool.get('observation_contract')!=OBSERVATION_CONTRACT
            or not isinstance(pool.get('source_id'),str) or not pool['source_id']
            or not isinstance(pool.get('scenes'),list) or not pool['scenes']):
        raise ValueError('explicit train-only scene/task/source pool required')
    allowed={}
    for scene in _scene_pool(worker_spec):
        variants=scene.get('task_variants') or [dict(variant_id=None)]
        allowed[scene['scene_id']]={row.get('variant_id') for row in variants}
    seen=set()
    for row in pool['scenes']:
        scene=row.get('scene_id');variants=row.get('variant_ids')
        if (scene in seen or scene not in allowed or not isinstance(variants,list)
                or not variants or len(set(variants))!=len(variants)
                or not set(variants)<=allowed[scene]
                or scene in worker_spec.get('exclude_scene_ids',())
                or any(v in worker_spec.get('exclude_task_variant_ids',()) for v in variants)):
            raise ValueError('teacher scene/task outside declared training pool')
        seen.add(scene)
    return pool


def semantic_teacher_distribution(obs, target_plan):
    import jax
    import jax.numpy as jnp
    valid=jnp.asarray(obs['candidate_valid'],bool)
    plan=jnp.clip(jnp.asarray(target_plan,jnp.int32),0,valid.shape[-1]-1)
    skill=jnp.asarray(obs['nsr_candidate_skill'],jnp.int32)
    entity=jnp.asarray(obs['nsr_candidate_entity'],jnp.int32)
    mapped=jnp.asarray(obs['nsr_candidate_mapped'],bool)
    pick=lambda value:jnp.take_along_axis(value,plan[...,None,None],-2).squeeze(-2)
    selected_skill,selected_entity,selected_mapped=map(pick,(skill,entity,mapped))
    interaction=(skill>=4)&(skill<=8)
    selected_interaction=(selected_skill>=4)&(selected_skill<=8)
    same=jnp.all((interaction==selected_interaction[...,None,:]) &
        (~interaction | ((skill==selected_skill[...,None,:]) & mapped &
         selected_mapped[...,None,:] & (entity==selected_entity[...,None,:]))),-1)
    support=(skill==0).sum(-1)
    selected_support=(selected_skill==0).sum(-1)
    weights=jnp.where(same,jnp.where(support==selected_support[...,None],1.,.35),.02)
    weights=jnp.where(jax.nn.one_hot(plan,valid.shape[-1],dtype=bool),1.,weights)
    weights=jnp.where(valid,weights,0.)
    return weights/jnp.maximum(weights.sum(-1,keepdims=True),1e-8)


def semantic_bc_policy(logits, values, obs, target_plan, teacher_mask,
                       filter_enabled=False, margin=0., soft_targets=False):
    import jax
    import jax.numpy as jnp
    valid=jnp.asarray(obs['candidate_valid'],bool)
    plan=jnp.asarray(target_plan,jnp.int32)
    safe=jnp.clip(plan,0,valid.shape[-1]-1)
    pick=lambda value,index:jnp.take_along_axis(value,index[...,None],-1)[...,0]
    requested=jnp.asarray(teacher_mask,bool) & ~obs['is_last']
    aligned=(plan>=0)&(plan<valid.shape[-1])&pick(valid,safe)
    actor=jnp.argmax(jnp.where(valid,logits,-jnp.inf),-1)
    acceptable=(jnp.isfinite(pick(values,safe)) &
                (pick(values,safe)>=pick(values,actor)-margin))
    keep=requested & aligned & (acceptable if filter_enabled else True)
    distribution=(semantic_teacher_distribution(obs,safe) if soft_targets else
                  jax.nn.one_hot(safe,valid.shape[-1],dtype=jnp.float32))
    return keep,distribution,{
        'bc/requested_count':requested.sum().astype(jnp.float32),
        'bc/aligned_count':(requested & aligned).sum().astype(jnp.float32),
        'bc/filter_kept_count':keep.sum().astype(jnp.float32),
        'bc/filter_denominator':(requested & aligned).sum().astype(jnp.float32),
        'bc/filter_kept_fraction':keep.sum()/jnp.maximum((requested & aligned).sum(),1),
        'bc/soft_targets_enabled':jnp.asarray(float(soft_targets))}


def validate_semantic_bindings(rows, episode, dataset):
    """Exact producer context/action alignment; never infer an old slot mapping."""
    from c3_semantic_set import semantic_descriptor_numpy
    from explain_c3_feasibility import plan_from_dict
    from graph_scorer.c3.planning.feasibility_tensor import read_record
    from graph_scorer.c3.world_model.nsr_delivered import candidate_mapping,teacher_supervision
    from graph_scorer.c3.world_model.symbolic_feasibility_explainer import (
        frame_from_audit,action_identity,frame_identity)
    from train_c3_dreamerv3_official import file_sha256
    from c3_nsr_replay import validate_target_fields
    validate_target_fields(rows)
    dataset=Path(dataset).resolve()
    binding_path=(dataset/episode['bindings_file']).resolve()
    if dataset not in binding_path.parents or file_sha256(binding_path)!=episode['bindings_sha256']:
        raise ValueError('semantic teacher binding file mismatch')
    records=json.loads(binding_path.read_text())
    if len(records)!=len(rows['plan']):
        raise ValueError('semantic teacher context row alignment mismatch')
    descriptors=semantic_descriptor_numpy(rows)
    directories=set()
    for index,record in enumerate(records):
        frame_path=(dataset/record['frame_file']).resolve()
        if dataset not in frame_path.parents or file_sha256(frame_path)!=record['frame_sha256']:
            raise ValueError('semantic teacher frame source mismatch')
        directories.add(frame_path.parent)
        batch=read_record(frame_path);frame=frame_from_audit(batch.audit)
        if (frame.boundary.step!=index or frame.boundary.episode_id!=episode['episode_id']
                or frame_identity(frame)!=record['frame_identity']):
            raise ValueError('semantic teacher boundary/context mismatch')
        for key,value in batch.current_inputs().items():
            if not np.array_equal(rows['nsr_'+key][index],value):
                raise ValueError('semantic teacher numeric context mismatch: '+key)
        if index==len(records)-1:
            if record.get('plan') is not None:
                raise ValueError('terminal teacher row must not invent an action')
            continue
        plan=plan_from_dict(record['plan']);slot=int(rows['plan'][index])
        if (action_identity(plan)!=record['action_id']
                or descriptor_sha256(descriptors[index,slot])!=record['descriptor_sha256']):
            raise ValueError('semantic teacher selected action identity mismatch')
        mapping=candidate_mapping(frame,(plan,),max_plans=1)
        for key,value in mapping.items():
            if not np.array_equal(rows[key][index,slot],value[0]):
                raise ValueError('semantic teacher action/context cannot align')
    if len(directories)!=1:
        raise ValueError('teacher episode mixes context source directories')
    target=teacher_supervision(next(iter(directories)),len(records))
    for key,value in target.items():
        if not np.array_equal(rows[key],value):
            raise ValueError('teacher labels differ from actual delivered frames')
    return dict(actionable_rows=len(records)-1,context_rows=len(records),
                action_identity='full producer controls + selected semantic descriptor hash')


def validate_semantic_dataset(manifest, dataset, worker_spec, train_pool):
    validate_train_pool(train_pool,worker_spec)
    if manifest.get('nsr_target_schema')!=NSR_TARGET_SCHEMA:
        raise ValueError('NSR teacher target schema mismatch; recollect or audited frame reconstruction required')
    if (manifest.get('schema')!=SEMANTIC_TEACHER_SCHEMA
            or manifest.get('source')!='declared_train_scene_task_source_only'
            or manifest.get('observation_contract')!=OBSERVATION_CONTRACT
            or manifest.get('selection_policy')!='all_collected_episodes_no_success_filter'
            or manifest.get('train_pool')!=train_pool
            or manifest.get('source_datasets')!=[]
            or manifest.get('generator',{}).get('kind')!='model_free'
            or not manifest.get('generator',{}).get('actor_source_sha256')):
        raise ValueError('semantic teacher source/information contract mismatch; QA is not a teacher pool')
    declared={r['scene_id']:set(r['variant_ids']) for r in train_pool['scenes']}
    for episode in manifest.get('episodes',()):
        if (episode.get('scene_id') not in declared
                or episode.get('variant_id') not in declared[episode['scene_id']]
                or 'task_complete' in episode):
            raise ValueError('semantic teacher episode outside pool or privileged selection metadata')
    return True
