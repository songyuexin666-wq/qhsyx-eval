#!/usr/bin/env python3
"""Collect a separate declared train-only semantic teacher pool from policy obs.

No TaskIR completion-state queries, simulator state or success-based selection.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import numpy as np
from c3_semantic_teacher import (SEMANTIC_TEACHER_SCHEMA,OBSERVATION_CONTRACT,
    descriptor_sha256,validate_train_pool)
from c3_semantic_set import semantic_descriptor_numpy
from c3_training_provenance import freeze_worker_spec,actual_reset
from evaluate_c3_world_model import choose_observed_plan
from train_c3_dreamerv3_official import WorkerEnv,worker_specs,file_sha256
from graph_scorer.c3.planning.feasibility_tensor import read_record
from graph_scorer.c3.world_model.nsr_delivered import teacher_supervision
from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA
from graph_scorer.c3.world_model.symbolic_feasibility_explainer import (
    frame_from_audit,frame_identity,action_identity)
from explain_c3_feasibility import plan_from_dict


def choose_interaction_plan(obs, step, seed):
    """Rank delivered legal plans only. Never edit a joint plan or inspect outcomes."""
    from graph_scorer.c3.planning.candidate_semantics import SKILLS, SEMANTIC_FIELDS, ROUTE_FIELDS
    valid = np.flatnonzero(obs['candidate_valid'])
    if not len(valid):
        raise ValueError('interaction teacher received an empty menu')
    tensor = np.asarray(obs['candidate_semantics'])[valid]
    one_hot = tensor[..., :len(SKILLS)]
    present = one_hot.sum(-1) > .5
    skills = one_hot.argmax(-1)
    bound = (tensor[..., SEMANTIC_FIELDS.index('task_bound')] > .5) & present
    active = present & ~np.isin(skills, [SKILLS.index('HOLD'), SKILLS.index('KEEP')])
    manipulation = np.isin(skills, [SKILLS.index('PICK'), SKILLS.index('PLACE')])
    interaction = active & (manipulation | np.isin(skills, [SKILLS.index('OPEN'),
                            SKILLS.index('PRESS'), SKILLS.index('CLOSE')]))
    # Do not undo an opened route just to generate CLOSE examples.
    unrequested_close = interaction & (skills == SKILLS.index('CLOSE')) & ~bound
    useful = interaction & ~unrequested_close
    if useful.any():
        # Compare routes only using delivered evidence, never simulator poses.
        route = np.asarray(obs['candidate_route_summary'])[valid]
        known = np.asarray(obs['candidate_route_known'])[valid]
        flags = [ROUTE_FIELDS.index(k) for k in ('stalled','deadlock_cycle','quarantine')]
        blocked = (known[..., flags] & (route[..., flags] > .5)).any(-1) & useful
        distance = ROUTE_FIELDS.index('distance_m')
        cost = np.where(useful, np.where(known[..., distance], route[..., distance], np.inf), 0.)
        # Compare alternative bindings using only previously delivered failures.
        failed = np.zeros_like(useful)
        if 'kb_reliability' in obs:
            kb = np.asarray(obs['kb_reliability'])
            entity = np.asarray(obs['nsr_candidate_entity'])[valid]
            mapped = np.asarray(obs['nsr_candidate_mapped'])[valid]
            index = (np.clip(entity,0,len(kb)-1), np.arange(skills.shape[-1]), skills)
            has = (mapped & (entity>=0) & (entity<len(kb)) &
                   np.asarray(obs['kb_reliability_valid'])[index])
            failed = useful & has & (kb[index][...,1:] > 0).any(-1)
        # Prefer a task interaction, then fewer concurrent controls which
        # could fail independently. Coalition members remain part of the plan.
        # If every interaction is stalled, prefer a productive reposition
        # over repeatedly issuing the same stalled command.
        progress = (active & ~interaction).any(-1) & ~useful.any(-1)
        rank = np.stack([~unrequested_close.any(-1),
                         (useful.any(-1) & ~blocked.any(-1)) | progress,
                         useful.any(-1), ~failed.any(-1), (useful & bound & manipulation).any(-1),
                         (useful & bound).any(-1), -active.sum(-1), -cost.max(-1)], axis=-1)
    else:
        rank = np.stack([~unrequested_close.any(-1), bound.sum(-1),
                         (present & (skills != SKILLS.index('HOLD'))).sum(-1)], axis=-1)
    best = np.arange(len(valid))
    for column in rank.T:
        best = best[column[best] == column[best].max()]
    return int(np.random.default_rng([int(seed), int(step)]).choice(valid[best]))


def variant_coverage_budget(scenes):
    """Smallest prefix covering every declared variant under round-robin resets."""
    return max(i + 1 + len(scenes) * (max(1, len(row.get('task_variants') or ())) - 1)
               for i, row in enumerate(scenes))


def interaction_schedule(schedule, extra_rounds):
    """Declare every reset before any outcome is observed."""
    if not 0 <= extra_rounds <= 10:
        raise ValueError('expected 0..10 extra interaction rounds')
    base, targeted = [], []
    for scene in schedule:
        for variant in scene.get('task_variants') or ({},):
            row = dict(deepcopy(scene), **deepcopy(variant))
            row['task_variants'] = ()
            base.append(row)
            task = row.get('taskir') or {}
            ops = {(t.get('semantic_goal') or {}).get('operation')
                   for t in task.get('subtasks', ())} if isinstance(task,dict) else set()
            kinds = {t.get('kind') for t in row.get('skill_targets') or ()}
            variant_id = row.get('variant_id') or ''
            if (variant_id.endswith(':pick_place_cup') or 'all_floors' in variant_id
                    or ops.intersection({'open','press','pick','place'})
                    or kinds.intersection({'door','elevator','elevator_button'})):
                targeted.append(row)
    return base + [deepcopy(row) for _ in range(extra_rounds) for row in targeted]


def collect(args):
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('semantic teacher output must be new and empty')
    spec=json.loads(args.worker_spec.read_text())
    pool=validate_train_pool(json.loads(args.train_pool.read_text()),spec)
    declared={r['scene_id']:r['variant_ids'] for r in pool['scenes']}
    from train_c3_dreamerv3_official import _scene_pool
    scenes=[]
    for scene in _scene_pool(spec):
        if scene['scene_id'] not in declared:continue
        scene=deepcopy(scene)
        if scene.get('task_variants'):
            scene['task_variants']=[v for v in scene['task_variants'] if v['variant_id'] in declared[scene['scene_id']]]
        scenes.append(scene)
    if spec.get('qualification')!='habitat_observed_exploration':
        raise ValueError('semantic teacher collector requires observed Habitat source')
    focused = getattr(args, 'interaction_focused', False)
    if focused and not spec.get('kwargs', {}).get('kb_enabled'):
        raise ValueError('interaction-focused collection requires KB execution receipts')
    output.mkdir(parents=True,exist_ok=True)
    spec=deepcopy(spec)
    spec['kwargs']=dict(spec.get('kwargs',{}),candidate_abi='semantic_v2',nsr_enabled=True,
                        seed=args.seed,nsr_entity_capacity=128)
    spec=freeze_worker_spec(args.worker_spec,output,resolved=spec)
    # The existing freezer applies and validates every original exclusion first.
    # Select only a subset of that resolved allowed pool; never alter exclusions.
    allowed={row['scene_id'] for row in _scene_pool(spec)}
    if not {row['scene_id'] for row in scenes}<=allowed:
        raise ValueError('teacher selection outside resolved allowed training pool')
    selected=deepcopy(spec)
    selected.pop('scene_manifest',None)
    selected['worker_scenes']=scenes
    budget = args.episodes
    cover = getattr(args, 'cover_declared_variants', False)
    if cover:
        if selected['kwargs'].get('schedule_semantics') == 'benchmark_per_scene_v1':
            raise ValueError('variant expansion is only for the training round-robin schedule')
        budget = max(budget, variant_coverage_budget(scenes))

    resolved=worker_specs(selected,1,1,args.worker_gpu_offset,output_root=output/'habitat')[0]
    rounds = getattr(args,'interaction_rounds',0)
    if rounds and not (focused and cover):
        raise ValueError('extra rounds require focused variant coverage')
    if focused and cover:
        schedule = interaction_schedule(resolved['kwargs']['scene_schedule'], rounds)
        resolved['kwargs']['scene_schedule'] = schedule
        resolved['scene_schedule_ids'] = [r['scene_id'] for r in schedule]
        resolved['scene_assignment'] = schedule[0]
        budget = max(args.episodes,len(schedule))
    print(f'Train-only teacher collection: {budget} episodes', flush=True)
    (output/'collector_selected_worker.json').write_text(json.dumps(resolved,indent=2)+'\n')
    worker=WorkerEnv(str(args.worker_python),resolved,timeout=args.worker_timeout,threads=1)
    episodes=[]
    from collections import Counter
    from graph_scorer.c3.planning.feasibility_contract import INTERACTION_SKILLS, SKILLS
    confirmed = Counter()
    try:
        obs_space={k:v for k,v in worker.obs_space.items() if not k.startswith('log/')}
        for episode in range(budget):
            obs=worker.step(dict(reset=True,plan=np.int32(0)))
            collected={k:[] for k in obs_space};actions=[];bindings=[]
            for step in range(args.max_segments+1):
                for key in collected:collected[key].append(np.asarray(obs[key]).copy())
                directory=Path(worker.worker_info['nsr_directory'])
                frame_path=directory/f'frame_{step:06d}.npz'
                frame=frame_from_audit(read_record(frame_path).audit)
                terminal=bool(obs['is_last']) or step==args.max_segments
                if terminal:
                    slot = 0
                elif focused:
                    slot = choose_interaction_plan(obs, step, args.seed + episode)
                else:
                    slot = choose_observed_plan(obs,step,1,args.seed+episode)
                actions.append(slot)
                record=dict(frame_file=f'context_{episode:03d}/'+frame_path.name,
                    frame_sha256=file_sha256(frame_path),frame_identity=frame_identity(frame),plan=None)
                if not terminal:
                    menu=json.loads((directory/f'menu_{step:06d}.json').read_text())
                    plan=plan_from_dict(menu[slot])
                    record.update(plan=menu[slot],action_id=action_identity(plan),
                        descriptor_sha256=descriptor_sha256(semantic_descriptor_numpy(obs)[slot]))
                bindings.append(record)
                if terminal:break
                obs=worker.step(dict(reset=False,plan=np.int32(slot)))
            arrays={'obs__'+k:np.stack(v) for k,v in collected.items()}
            # A collector cutoff is an explicit truncated boundary, never an
            # extra teacher action; labels at that boundary stay unsupervised.
            arrays['obs__is_last'][-1]=True
            arrays['plan']=np.asarray(actions,np.int32)
            arrays.update({'extra__'+k:v for k,v in teacher_supervision(directory,len(actions)).items()})
            if 'kb_reliability' in obs_space:
                labels=[];masks=[]
                for step in range(len(actions)-1):
                    target=json.loads((directory/f'execution_{step:06d}.json').read_text())
                    labels.append(target['label']);masks.append(target['mask'])
                arrays['extra__nsr_execution_label']=np.asarray(labels+[0.],np.float32)
                arrays['extra__nsr_execution_mask']=np.asarray(masks+[False],bool)
            filename=f'episode_{episode:03d}.npz';np.savez_compressed(output/filename,**arrays)
            shutil.copytree(directory,output/f'context_{episode:03d}')
            binding_file=f'bindings_{episode:03d}.json'
            (output/binding_file).write_text(json.dumps(bindings,ensure_ascii=False)+'\n')
            assignment=worker.worker_info.get('scene_assignment') or {}
            row=dict(file=filename,sha256=file_sha256(output/filename),
                scene_id=assignment.get('scene_id',worker.current_scene),variant_id=assignment.get('variant_id'),
                episode_id=frame.boundary.episode_id,observations=len(actions),transitions=len(actions)-1,
                bindings_file=binding_file,bindings_sha256=file_sha256(output/binding_file))
            row.update(actual_reset(dict(worker.worker_info,scene_id=row['scene_id'],variant_id=row['variant_id'])))
            episodes.append(row)
            manifest=dict(schema=SEMANTIC_TEACHER_SCHEMA,nsr_target_schema=NSR_TARGET_SCHEMA,source='declared_train_scene_task_source_only',
                train_pool=pool,train_pool_sha256=file_sha256(args.train_pool),
                observation_contract=OBSERVATION_CONTRACT,
                selection_policy='all_collected_episodes_no_success_filter',
                generator=dict(kind='model_free',actor='choose_interaction_plan' if focused else 'choose_observed_plan',
                    actor_source_sha256=file_sha256(Path(__file__) if focused else Path(__file__).with_name('evaluate_c3_world_model.py')),
                    collector_source_sha256=file_sha256(__file__),seed=args.seed),source_datasets=[],
                worker_spec_sha256=file_sha256(output/'worker_spec.json'),
                selected_worker_sha256=file_sha256(output/'collector_selected_worker.json'),
                episodes=episodes)
            (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
            if focused:
                successful = arrays['extra__nsr_execution_mask'] & (arrays['extra__nsr_execution_label']==1)
                skills = arrays['obs__nsr_candidate_skill'][np.arange(len(actions)), arrays['plan']]
                for name in INTERACTION_SKILLS:
                    confirmed[name] += int((successful & (skills==SKILLS.index(name)).any(-1)).sum())
                print('Cumulative joint successes',dict(confirmed),flush=True)
            print(f"Collected {episode+1}/{budget} scene={row['scene_id']} "
                  f"variant={row['variant_id']} transitions={row['transitions']}", flush=True)
        if cover:
            missing = {(k, v) for k, variants in declared.items() for v in variants} - {
                (row['scene_id'], row['variant_id']) for row in episodes}
            if missing:
                raise ValueError(f'expected training variants missing: {missing}')
        return dict(episodes=len(episodes),output=str(output),schema=SEMANTIC_TEACHER_SCHEMA)
    finally:worker.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker-spec',type=Path,required=True)
    p.add_argument('--train-pool',type=Path,required=True)
    p.add_argument('--worker-python',type=Path,required=True)
    p.add_argument('--worker-gpu-offset',type=int,required=True)
    p.add_argument('--worker-timeout',type=int,default=900)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cover-declared-variants',action='store_true',
        help='Expand the training-only episode budget to visit every declared task variant')
    p.add_argument('--interaction-focused', action='store_true',
        help='Prefer task interactions with fewer concurrent actions in the delivered menu')
    p.add_argument('--interaction-rounds',type=int,default=0)
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--max-segments',type=int,default=8)
    p.add_argument('--seed',type=int,default=3)
    args=p.parse_args()
    if min(args.episodes,args.max_segments)<1 or args.worker_gpu_offset<0:p.error('invalid collection bounds')
    print(json.dumps(collect(args)))


if __name__=='__main__':main()
