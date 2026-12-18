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
    # Soften only when the same robots keep the same physical task.
    # Navigation: even two frontier actions of the same skill can have
    # unrelated destinations. Unknown routing never certifies equivalence.
    idle=(skill==2)|(skill==3)
    bound=mapped & selected_mapped[...,None,:] & (entity>=0) & (entity==selected_entity[...,None,:])
    equivalent=jnp.all((skill==selected_skill[...,None,:]) & (idle | bound),-1)
    interaction=(skill>=4)&(skill<=8)
    selected_interaction=(selected_skill>=4)&(selected_skill<=8)
    same_task=jnp.all((interaction==selected_interaction[...,None,:]) &
        (~interaction | ((skill==selected_skill[...,None,:]) & bound)),-1)
    # With an interaction, assistance can vary. Keep total off-target
    # mass bounded independently of the number of eligible completions.
    has_task=jnp.any(selected_interaction,-1,keepdims=True)
    active=jnp.any((selected_skill!=2)&(selected_skill!=3),-1,keepdims=True)
    exact=jax.nn.one_hot(plan,valid.shape[-1],dtype=jnp.float32)
    alternatives=jnp.where(equivalent & active,1.,jnp.where(has_task & same_task,.35,0.))
    # Small interaction-only smoothing across different executors of the
    # same mapped skill/target. Never transfer to another task or pure nav.
    single=(interaction.sum(-1)==1) & (selected_interaction.sum(-1,keepdims=True)==1)
    def task_key(sk,en,ok,inter):
        return jnp.max(jnp.where(inter & ok & (en>=0),en*10+sk,-1),-1)
    key=task_key(skill,entity,mapped,interaction)
    same_object=single & (key>=0) & (key==jnp.take_along_axis(key,plan[...,None],-1))
    alternatives=jnp.where(valid & (exact==0),jnp.maximum(alternatives,.02*same_object),0.)
    mass=alternatives.sum(-1,keepdims=True)
    return exact + .2*(alternatives-mass*exact)/jnp.maximum(mass,1.)


def selected_skills(obs, plan):
    import jax.numpy as jnp
    safe = jnp.clip(plan, 0, obs['candidate_valid'].shape[-1] - 1)
    return jnp.take_along_axis(
        obs['nsr_candidate_skill'], safe[..., None, None], -2).squeeze(-2)


def confirmed_interactions(obs, plan):
    """Training labels only. A successful joint receipt certifies all active controls."""
    import jax.numpy as jnp
    skills = selected_skills(obs, plan)
    interaction = jnp.any((skills >= 4) & (skills <= 8), -1)
    return interaction & obs['nsr_execution_mask'] & (obs['nsr_execution_label'] == 1)


def interaction_group(obs, safe, chosen_skill):
    '''Match the demonstrated executors, skills and mapped entities.
    Other teammates may navigate or wait but cannot add a different interaction.'''
    import jax.numpy as jnp
    valid = obs['candidate_valid']
    sk = obs['nsr_candidate_skill']
    en = obs['nsr_candidate_entity']
    mapped = obs['nsr_candidate_mapped']
    selected = (chosen_skill[...,None,:]>=4) & (chosen_skill[...,None,:]<=8)
    selected_en = jnp.take_along_axis(en,safe[...,None,None],-2)
    bound = mapped & jnp.take_along_axis(mapped,safe[...,None,None],-2)
    same = (sk==chosen_skill[...,None,:]) & bound & (en>=0) & (en==selected_en)
    group = valid & jnp.all(jnp.where(selected,same,~((sk>=4)&(sk<=8))),-1)
    return group


def semantic_bc_policy(logits, values, obs, target_plan, teacher_mask,
                       filter_enabled=False, margin=0., soft_targets=False, *, use_receipts=False, filter_active=True, guard_interactions=False, verified_only=False):
    import jax
    import jax.numpy as jnp
    valid=jnp.asarray(obs['candidate_valid'],bool)
    plan=jnp.asarray(target_plan,jnp.int32)
    safe=jnp.clip(plan,0,valid.shape[-1]-1)
    pick=lambda value,index:jnp.take_along_axis(value,index[...,None],-1)[...,0]
    requested=jnp.asarray(teacher_mask,bool) & ~obs['is_last']
    aligned=(plan>=0)&(plan<valid.shape[-1])&pick(valid,safe)
    # Conservative, permutation-invariant reference when actor logits tie.
    top=jnp.max(jnp.where(valid,logits,-jnp.inf),-1,keepdims=True)
    reference=jnp.max(jnp.where(valid & (logits==top),values,-jnp.inf),-1)
    acceptable=(jnp.isfinite(pick(values,safe)) &
                (jnp.isfinite(reference) & (pick(values,safe)>=reference-margin)))
    use_filter = jnp.asarray(filter_enabled, bool) & jnp.asarray(filter_active, bool)
    keep=requested & aligned & (~use_filter | acceptable)
    before_receipts = keep
    chosen_skill = selected_skills(obs, safe)
    interaction=jnp.any((chosen_skill>=4)&(chosen_skill<=8),-1)
    if use_receipts or guard_interactions:
        # A failed joint action is not a successful demonstration. No receipt:
        # keep the existing gate. Do not infer skill success from missing data.
        failed = obs['nsr_execution_mask'] & (obs['nsr_execution_label'] == 0)
        if guard_interactions:
            # A failed joint interaction is not a verified example. Navigation
            # stays under BC2's value filter, without requiring team success.
            failed &= interaction
        confirmed = confirmed_interactions(obs, safe) & jnp.isfinite(pick(values, safe))
        keep = (keep | (requested & aligned & confirmed)) & ~failed
    if verified_only:
        if not guard_interactions:
            raise ValueError('verified joint BC requires interaction guard')
        # Partial successes use a separate marginal objective. Neither failures
        # nor missing evidence may become a positive whole-plan example.
        verified = obs['nsr_execution_mask'] & (obs['nsr_execution_label'] == 1)
        keep &= verified
    distribution=(semantic_teacher_distribution(obs,safe) if soft_targets else
                  jax.nn.one_hot(safe,valid.shape[-1],dtype=jnp.float32))
    # The row gate alone still rewards low-value alternatives. Return their
    # mass to the demonstrated action, never to an unrelated candidate.
    if filter_enabled and soft_targets:
        passes = valid & jnp.isfinite(values) & (values >= reference[..., None] - margin)
        exact = jax.nn.one_hot(safe, valid.shape[-1], dtype=jnp.float32)
        rejected = jnp.where(use_filter & ~passes & (exact == 0), distribution, 0.)
        distribution = distribution - rejected + exact * rejected.sum(-1, keepdims=True)
    audit = {}
    if guard_interactions:
        # Restrict interaction smoothing to the demonstrated executors, skills
        # and mapped entities. Teammates need not HOLD. Never move mass onto
        # a different executor or an unbound target.
        group = interaction_group(obs, safe, chosen_skill)
        exact = jax.nn.one_hot(safe,valid.shape[-1],dtype=jnp.float32)
        other = jnp.where(group & (exact==0),distribution,0.)
        guarded = other + exact*(1.-other.sum(-1,keepdims=True))
        distribution = jnp.where(interaction[...,None],guarded,distribution)
        measured = keep & interaction & pick(group,safe)
        probs = jax.nn.softmax(jnp.where(valid,logits,-1e30),-1)
        if verified_only:
            nav_row = requested & aligned & ~interaction & jnp.any(
                (chosen_skill==0)|(chosen_skill==1)|(chosen_skill==9),-1)
            audit['bc/failed_navigation_rejected'] = (nav_row & obs['nsr_execution_mask']
                & (obs['nsr_execution_label']==0)).sum().astype(jnp.float32)
            audit['bc/unknown_rejected'] = (requested & aligned & ~obs['nsr_execution_mask']).sum().astype(jnp.float32)
        audit['bc/semantic_rows'] = measured.sum().astype(jnp.float32)
        audit['bc/semantic_mass_sum'] = (probs * group * measured[...,None]).sum()
        audit['bc/unknown_interactions_kept'] = (keep & interaction & ~obs['nsr_execution_mask']).sum().astype(jnp.float32)
        audit['bc/failed_navigation_kept'] = (keep & ~interaction & obs['nsr_execution_mask']
            & (obs['nsr_execution_label']==0) & jnp.any((chosen_skill==0)|(chosen_skill==1)|(chosen_skill==9),-1)).sum().astype(jnp.float32)
    for i, name in enumerate(('press','pick','place','open','close'), 4):
        selected = jnp.any(chosen_skill == i, -1)
        audit['bc/'+name+'_count'] = (requested & aligned & selected).sum().astype(jnp.float32)
        audit['bc/'+name+'_kept'] = (keep & selected).sum().astype(jnp.float32)
        if guard_interactions:
            # Count sampled training rows, not unique demonstrations or robot successes.
            audit['bc/'+name+'_confirmed'] = (keep & selected & confirmed).sum().astype(jnp.float32)
    audit['bc/receipt_rescued'] = (keep & ~before_receipts).sum().astype(jnp.float32)
    audit['bc/receipt_rejected'] = (before_receipts & ~keep).sum().astype(jnp.float32)
    nav=jnp.any((chosen_skill==0)|(chosen_skill==1)|(chosen_skill==9),-1) & ~jnp.any(
        (chosen_skill>=4)&(chosen_skill<=8),-1)
    return keep,distribution,{**audit,
        'bc/nav_soft_count':(keep & nav & (pick(distribution,safe)<1.-1e-6)).sum().astype(jnp.float32),
        'bc/nav_count':(requested & aligned & nav).sum().astype(jnp.float32),
        'bc/nav_kept':(keep & nav).sum().astype(jnp.float32),
        'bc/interaction_soft_count':(keep & interaction & (pick(distribution,safe)<1.-1e-6)).sum().astype(jnp.float32),
        'bc/interaction_count':(requested & aligned & interaction).sum().astype(jnp.float32),
        'bc/interaction_kept':(keep & interaction).sum().astype(jnp.float32),
        'bc/filter_active':use_filter.astype(jnp.float32),
        'bc/target_mass':jnp.where(keep,pick(distribution,safe),0.).sum()/jnp.maximum(keep.sum(),1),
        'bc/requested_count':requested.sum().astype(jnp.float32),
        'bc/aligned_count':(requested & aligned).sum().astype(jnp.float32),
        'bc/filter_kept_count':keep.sum().astype(jnp.float32),
        'bc/filter_denominator':(requested & aligned).sum().astype(jnp.float32),
        'bc/filter_kept_fraction':keep.sum()/jnp.maximum((requested & aligned).sum(),1),
        'bc/soft_targets_enabled':jnp.asarray(float(soft_targets))}


def validate_receipt(rows, index, episode_id, plan_id, directory):
    """Bind the BC success override to the executed plan at this boundary."""
    from graph_scorer.c3.planning.feasibility_contract import require_sha256
    path = (directory / f'execution_{index:06d}.json').resolve()
    if path.parent != directory:
        raise ValueError('teacher execution path escapes episode')
    target = json.loads(path.read_text())
    expected = dict(schema='delivered_execution_target_v1', episode_id=episode_id,
                    plan_id=plan_id, requested_slot=int(rows['plan'][index]),
                    before_step=index, delivered_step=index+1, invalid_proposal=False,
                    mask=bool(rows['nsr_execution_mask'][index]),
                    label=float(rows['nsr_execution_label'][index]))
    if (any(target.get(k) != v for k,v in expected.items())
            or (expected['mask'] and not target.get('receipt_sha256'))):
        raise ValueError('teacher execution receipt does not match the replay action')
    for digest in target['receipt_sha256']:
        require_sha256(digest)
    return target


def native_index(dataset):
    # Store only hash-bound metadata. Never feed native evidence to the policy.
    from graph_scorer.c3.planning.canonical import sha256_hex
    records = {}
    for path in (Path(dataset)/'habitat').rglob('nsr_native_receipts.jsonl'):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                digest = row.pop('receipt_sha256')
                if sha256_hex(row) != digest:
                    raise ValueError('corrupt native teacher receipt')
                row.pop('native_receipt', None)
                records[digest] = row
    return records


def local_successes(target, plan, robot_ids, receipts):
    # An incomplete or failed joint action is never turned into a success.
    success = np.zeros(len(robot_ids),bool)
    controls = {c.robot_id:c for c in plan.controls}
    seen = set()
    for digest in target['receipt_sha256']:
        if digest not in receipts:
            raise ValueError('missing hash-bound native teacher receipt')
        row = receipts[digest]
        if row['robot_id'] in seen or row['robot_id'] not in controls:
            raise ValueError('duplicate or unknown native teacher robot')
        seen.add(row['robot_id'])
        control = controls[row['robot_id']]
        if (any(row[k] != target[k] for k in ('episode_id','plan_id','before_step',
                                             'delivered_step','observation_sha256'))
                or row['skill'] != control.arm.value or row['binding_id'] != control.binding_id
                or row['target_id'] != control.target_id):
            raise ValueError('misaligned native teacher receipt')
        if (row['status']=='completed' and row['collision_count']==0 and
                not row['failure_reason'] and row['skill'] not in ('HOLD','KEEP')):
            success[robot_ids.index(row['robot_id'])] = True
    return success


def partial_bc_loss(logits, obs, teacher_plan, teacher_mask, *, protect_interactions=False):
    # Optimize marginal mass on observed successful controls. A failed teammate
    # may only HOLD. Do not label any alternative joint action as executed.
    import jax
    import jax.numpy as jnp
    valid = obs['candidate_valid']
    safe = jnp.clip(teacher_plan,0,valid.shape[-1]-1)
    chosen = lambda x: jnp.take_along_axis(x,safe[...,None,None],-2)
    skill, entity = obs['nsr_candidate_skill'], obs['nsr_candidate_entity']
    mapped = obs['nsr_candidate_mapped']
    same = (skill==chosen(skill)) & mapped & chosen(mapped) & (entity>=0) & (entity==chosen(entity))
    ok = obs['bc_local_success'][...,None,:]
    matches = (same & ok).any(-1) & ((same & ok) | (skill==3)).all(-1)
    matches &= valid & (jnp.arange(valid.shape[-1])!=safe[...,None])
    if protect_interactions:
        # A successful navigation by a teammate is not evidence against
        # every available manipulation. On mixed menus, only transfer an
        # actual verified interaction, never a navigation-only substitute.
        interactive = ((skill >= 4) & (skill <= 8)).any(-1) & valid
        matches &= ~interactive.any(-1, keepdims=True) | interactive
    usable = (teacher_mask & ~obs['is_last'] & (teacher_plan==safe) &
              jnp.take_along_axis(valid,safe[...,None],-1)[...,0] &
              obs['nsr_execution_mask'] & (obs['nsr_execution_label']==0) & matches.any(-1))
    logmass = lambda m: jax.scipy.special.logsumexp(jnp.where(m,logits,-1e30),axis=-1)
    penalty = jnp.where(usable,logmass(valid)-logmass(matches),0.)
    count = usable.sum().astype(jnp.float32)
    return penalty * (usable.size/jnp.maximum(count,1.)), count


def validate_semantic_bindings(rows, episode, dataset, *, receipts=None):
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
        if 'nsr_execution_label' in rows:
            target = validate_receipt(rows, index, episode['episode_id'], plan.plan_id, frame_path.parent)
            if receipts is not None and target['mask']:
                local = local_successes(target, plan, frame.robot_ids, receipts)
                if target['label']==0:
                    rows['bc_local_success'][index] = local
                else:
                    active = sum(c.arm.value not in ('HOLD','KEEP') for c in plan.controls)
                    if not active or local.sum()!=active:
                        raise ValueError('joint success lacks matching native teacher evidence')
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
