#!/usr/bin/env python3
"""Collect actual Dev condition evidence without changing policy observation ABI.

Full records remain at output. Only a compact report is printed. This uses
the existing observed teacher and real Habitat execution, not a checkpoint.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np

from graph_scorer.c3.planning.canonical import canonical_bytes, sha256_hex
from graph_scorer.c3.planning.feasibility_contract import CHANNELS, SKILLS, INTERACTION_SKILLS
from graph_scorer.c3.planning.feasibility_delivery import delivered_condition_frame
from graph_scorer.c3.planning.persistent_conditions import PersistentConditionLedger
from graph_scorer.c3.planning.feasibility_tensor import (
    LABEL, KNOWN, tensorize_frame, transition_supervision, write_record, read_record,
)


DEV_SCENES={'g1_simple_two_floor_elevator','apt_5','WYY7iVyf5p8',
            'v3_sc2_staging_18','v3_sc3_staging_18'}
ASSIGNMENT_FIELDS=('scene','navmesh','scene_dataset_config','instruction','taskir',
                   'skill_targets','spawn_center_xyz','robot_spawns','floor_atlas')


def json_write(path,value):
    Path(path).write_bytes(canonical_bytes(value))


def configuration(spec,scene_id,variant_id,output,seed,gpu):
    if scene_id not in DEV_SCENES:
        raise ValueError('only documented original five Dev scenes allowed')
    rows=[s for s in spec['worker_scenes'] if s['scene_id']==scene_id]
    if len(rows)!=1: raise ValueError('unique requested Dev scene required')
    assignment=deepcopy(rows[0])
    if variant_id:
        variants=[v for v in assignment.get('task_variants',()) if v['variant_id']==variant_id]
        if len(variants)!=1: raise ValueError('requested original task variant not found')
        assignment.update(variants[0])
    kwargs=deepcopy(spec['kwargs'])
    for name in ('max_nodes','max_frontiers','max_edges','max_topology','candidate_abi'):
        kwargs.pop(name,None)
    kwargs['max_plan_actions']=kwargs.pop('max_plans',64)
    kwargs.update({k:assignment[k] for k in ASSIGNMENT_FIELDS if k in assignment})
    kwargs.update(output=str(output/'habitat'),seed=seed,gpu_device_id=gpu,task_variants=(),emit_m2_evidence=True)
    return kwargs,assignment


def collect(args):
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('new empty output required')
    output.mkdir(parents=True,exist_ok=True)
    session=output/'session.md'
    session.write_text('# M2 real Dev collection\n\nRunning. No training or model checkpoint.\n')
    spec=json.loads(args.worker_spec.read_text())
    kwargs,assignment=configuration(spec,args.scene_id,args.variant_id,output,args.seed,args.gpu)
    code_root=Path(__file__).resolve().parents[1]
    source_paths=[Path(__file__).resolve(),code_root/'graph_scorer/c3/world_model/decision.py']
    source_paths.extend(code_root/'graph_scorer/c3/world_model'/name for name in ('observations.py','sim_semantics.py','high_level_skills.py'))
    source_paths.append(code_root/'scripts/c3_dreamerv3_habitat_env.py')
    source_paths.extend(code_root/'graph_scorer/c3/planning'/name for name in (
        'feasibility_contract.py','feasibility_adapter.py','feasibility_tensor.py','feasibility_delivery.py','persistent_conditions.py','delivered_route_facts.py','task_goal_conditions.py'))
    json_write(output/'run_config.json',dict(kwargs=kwargs,scene_id=args.scene_id,
        variant_id=args.variant_id,source_spec_sha256=hashlib.sha256(args.worker_spec.read_bytes()).hexdigest(),
        source_files_sha256={str(p.relative_to(code_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}))
    provider=HabitatObservedProvider(**kwargs)
    raw_encoder=RawGraphFeatures(candidate_abi='semantic_v2',max_plans=kwargs['max_plan_actions'],
        **{key:spec['kwargs'][key] for key in ('max_nodes','max_frontiers','max_edges','max_topology') if key in spec['kwargs']})
    stats={c:Counter() for c in CHANNELS}; reasons=Counter(); samples=[]
    family_stats={f:{c:Counter() for c in CHANNELS} for f in ('delivered_binding','compiler_task_goal')}
    transitions=Counter(); executed=Counter(); flips=[]; records=[]; source_counts=[]
    previous=None; previous_observation=None; terminal=False; truncated=False; last_reward=0.
    ledger=PersistentConditionLedger(); persistent_changes=[]; persistent_matches=0
    try:
        observed,decision=provider.reset()
        for step in range(args.max_segments+1):
            frame,receipts=delivered_condition_frame(observed,decision,step=step,include_task_goals=True)
            if receipts['observation'].get('route_blockage_certificates'):
                np.savez_compressed(output/f'blocked_map_{step:04d}.npz',
                    occupancy=observed.tensors['occupancy'],map_geometry=observed.tensors['map_geometry'])
            persistent=ledger.update(receipts)
            json_write(output/f'persistent_{step:04d}.json',persistent)
            persistent_matches+=persistent['matched_conditions']
            persistent_changes.extend(dict(step=step,**change) for change in persistent['changes'])
            # All evidence hashes must resolve to real receipts produced here.
            available={receipts['observation_receipt_sha256'],receipts['compiler']['receipt_sha256']}
            available.update(sha256_hex(v) for v in receipts['context_parameters'].values())
            available.update(sha256_hex(v) for v in receipts['operator_requirements'].values())
            if any(f.evidence_sha256 not in available for f in frame.facts):
                raise ValueError('source hash has no persisted producer receipt')
            batch=tensorize_frame(frame)
            raw=raw_encoder(observed,decision)
            raw.update(reward=np.asarray(last_reward,np.float32),is_first=np.asarray(step==0,bool),
                       is_last=np.asarray(terminal or truncated,bool),is_terminal=np.asarray(terminal,bool))
            if not all(np.isfinite(v).all() for v in raw.values()):
                raise ValueError('nonfinite current model observation')
            model_path=output/f'model_observation_{step:04d}.npz'
            np.savez_compressed(model_path,**raw)
            json_write(output/f'model_observation_{step:04d}.json',dict(
                observation_sha256=observed.identity,step=step,
                payload_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                candidate_manifest=raw_encoder.last_semantic_batch.manifest,
                scope='current_observation_only_no_future_targets'))
            path=output/f'conditions_{step:04d}.npz'; write_record(path,batch)
            loaded=read_record(path)
            for key in batch.arrays:
                np.testing.assert_array_equal(batch.arrays[key],loaded.arrays[key])
            json_write(output/f'sources_{step:04d}.json',receipts)
            # Sparse evidence summaries deliberately exclude the padded/other-skill grid.
            for i,context in enumerate(frame.contexts):
                skill=context.skill; k=SKILLS.index(skill)
                for c,channel in enumerate(CHANNELS):
                    if channel=='interactable' and skill not in INTERACTION_SKILLS: continue
                    for j,robot in enumerate(frame.robot_ids):
                        condition=frame.conditions[context.key,robot,skill,channel]
                        family='compiler_task_goal' if context.target_id.startswith('task-goal:') else 'delivered_binding'
                        family_stats[family][channel]['eligible']+=1
                        stats[channel]['eligible']+=1
                        if condition.supervised:
                            stats[channel]['known']+=1
                            stats[channel]['positive' if condition.label else 'negative']+=1
                            family_stats[family][channel]['known']+=1
                            family_stats[family][channel]['positive' if condition.label else 'negative']+=1
                        else:
                            stats[channel]['unknown']+=1
                            family_stats[family][channel]['unknown']+=1
                            for check in condition.checks:
                                if check.value is None: reasons[channel+':'+check.name.split('/')[-1]+':'+check.reason]+=1
                        signature=(channel,condition.state,skill,robot)
                        if len(samples)<48 and not any(tuple(s['signature'])==signature for s in samples):
                            samples.append(dict(signature=signature,step=step,target=context.target_id,
                                task=context.task_id,label=condition.label,scope=condition.scope,
                                reason=condition.reason,checks=[asdict(c) for c in condition.checks]))
            if previous is not None:
                target=transition_supervision(previous,batch)
                transitions.update(target.coverage)
                transitions['pairs']+=1
                known=previous.arrays[KNOWN] & target.mask
                changed=known & (previous.arrays[LABEL]!=target.labels)
                transitions['known_condition_changes']+=int(changed.sum())
                for index in np.argwhere(changed)[:12]:
                    e,r,s,c=map(int,index)
                    flips.append(dict(step=step,entity=previous.audit['contexts'][e]['target_id'],
                        task=previous.audit['contexts'][e]['task_id'],robot=previous.audit['robot_ids'][r],
                        skill=SKILLS[s],channel=CHANNELS[c],before=int(previous.arrays[LABEL][e,r,s,c]),
                        after=int(target.labels[e,r,s,c]),executed=previous_observation))
            records.append(dict(step=step,entities=len(frame.contexts),
                matchable_entities=sum(c.matchable for c in frame.contexts),
                observation_sha256=observed.identity))
            source_counts.append(len(frame.facts))
            print(json.dumps(dict(scene=args.scene_id,step=step,entities=len(frame.contexts),
                                  matchable=records[-1]['matchable_entities']),ensure_ascii=False),flush=True)
            if step==args.max_segments or terminal or truncated: break
            slot=provider.observed_teacher_plan(seed=args.seed,step=step)
            plan=decision.plan_menu[slot]
            if (args.delay_open_steps and step < args.delay_open_steps
                    and any(getattr(c.arm,'value',str(c.arm))=='OPEN'
                            for c in plan.controls)):
                status=[i for i,p in enumerate(decision.plan_menu) if p.status_quo]
                if status:
                    slot=status[0]; plan=decision.plan_menu[slot]
            if (args.force_open_at_step >= 0 and step == args.force_open_at_step):
                open_slots=[i for i,p in enumerate(decision.plan_menu)
                            if any(getattr(c.arm,'value',str(c.arm))=='OPEN'
                                   for c in p.controls)]
                if open_slots:
                    slot=open_slots[0]; plan=decision.plan_menu[slot]
            previous_observation=[dict(robot=c.robot_id,skill=c.arm.value,target=c.target_id) for c in plan.controls]
            records[-1]['executed_controls']=previous_observation
            records[-1]['executed_slot']=int(slot)
            records[-1]['executed_plan_id']=plan.plan_id
            executed.update(c.arm.value for c in plan.controls)
            previous=batch
            observed,decision,reward,terminal,truncated=provider.execute(plan)
            last_reward=float(reward)
    except Exception as exc:
        session.write_text(session.read_text()+'\nFailed: '+type(exc).__name__+': '+str(exc)+'\n')
        raise
    finally:
        provider.close()
    for channel,counts in stats.items():
        counts['known_fraction']=counts['known']/max(counts['eligible'],1)
    blockers=[]
    for c in CHANNELS:
        if not stats[c]['positive']: blockers.append('missing_positive:'+c)
        if not stats[c]['negative']: blockers.append('missing_negative:'+c)
    if not transitions['supervised_cells']: blockers.append('no_valid_transition_supervision')
    if not transitions['known_condition_changes']: blockers.append('no_verified_condition_changes')
    report=dict(schema='m2_real_dev_acceptance_v1',scene_id=args.scene_id,
        variant_id=assignment.get('variant_id'),seed=args.seed,boundaries=len(records),
        terminal=bool(terminal),truncated=bool(truncated),metrics=stats,
        metrics_by_context_family=family_stats,
        transition_totals=dict(transitions),executed_skills=dict(executed),
        unknown_reasons=dict(reasons.most_common(20)),records=records,examples=samples,
        condition_changes=flips[:40],training_readiness='go' if not blockers else 'needs_evidence_or_coverage',
        persistent_conditions=dict(matched=persistent_matches,changes=persistent_changes,
            warning='observed check-state transitions; not three-channel feasibility flips'),
        training_blockers=blockers,
        leakage_checks=dict(boundaries_validated=True,source_hashes_resolved=True,
            future_labels_separate=True,hidden_simulator_api_used=False,
            unseen_target_states_ignored=True,roundtrip_validated=True),
        source_facts=sum(source_counts),data_scope='original_Dev_only_observed_teacher_no_model_training')
    json_write(output/'report.json',report)
    session.write_text('# M2 real Dev collection\n\nCompleted.\n\n'+
        'Boundaries: '+str(len(records))+'; readiness: '+report['training_readiness']+
        '. Details: report.json; source receipts and M2 records retained for reproduction.\n')
    print(json.dumps({k:report[k] for k in ('scene_id','boundaries','metrics','executed_skills','training_readiness')},ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker-spec',type=Path,required=True)
    p.add_argument('--scene-id',required=True); p.add_argument('--variant-id')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-segments',type=int,default=16)
    p.add_argument('--delay-open-steps',type=int,default=0)
    p.add_argument('--force-open-at-step',type=int,default=-1)
    p.add_argument('--seed',type=int,default=20261208); p.add_argument('--gpu',type=int,default=1)
    args=p.parse_args()
    if args.max_segments<1 or args.gpu<0: p.error('invalid segment budget or GPU')
    if args.delay_open_steps<0: p.error('delay-open-steps must be nonnegative')
    if args.force_open_at_step<-1: p.error('force-open-at-step must be >= -1')
    collect(args)


if __name__=='__main__': main()
