"""Fixed-reset physical action-pair microexperiment; no predicted labels."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from c3_evaluation_contract import observation_sha256,file_sha256
from c3_nsr_diagnostics import action_identity
from explain_c3_feasibility import plan_from_dict
from graph_scorer.c3.planning.feasibility_tensor import read_record
from graph_scorer.c3.planning.canonical import sha256_hex
from evaluate_c3_world_model import choose_observed_plan
from train_c3_dreamerv3_official import WorkerEnv,worker_specs


def select_identity(directory,step,identity):
    menu=[plan_from_dict(p) for p in json.loads((Path(directory)/f'menu_{step:06d}.json').read_text())]
    slots=[i for i,p in enumerate(menu) if action_identity(p)==identity]
    if len(slots)!=1: raise ValueError('paired prescribed action is not uniquely present in actual legal menu')
    return slots[0]


def control_signature(directory,step,slot):
    from dataclasses import asdict
    menu=json.loads((Path(directory)/f'menu_{step:06d}.json').read_text())
    return {c.robot_id:asdict(c) for c in plan_from_dict(menu[slot]).controls}


def condition_rows(record,actor):
    from graph_scorer.c3.planning.feasibility_contract import CHANNELS,SKILLS
    result={}
    for e,c in enumerate(record.audit['contexts']):
        if not c['matchable']: continue
        skill=SKILLS.index(c['skill'])
        for r,robot in enumerate(record.audit['robot_ids']):
            if robot==actor: continue
            for ch,channel in enumerate(CHANNELS):
                if all(record.arrays[k][e,r,skill,ch] for k in (
                        'entity_feasibility_known','entity_feasibility_applicable',
                        'entity_feasibility_applicability_known')):
                    result[f'{robot}/{c["key"]}/{c["skill"]}/{channel}']=int(record.arrays['entity_feasibility'][e,r,skill,ch])
    return result


def run_pair(config,output,worker_factory=WorkerEnv):
    required={'schema','protocol_id','scope','worker_spec','worker_python','worker_timeout',
              'prefix_actions','actions','window','followup_seed','actor_robot'}
    if 'suite_c' in config:
        required.add('suite_c')
        if config['suite_c'] not in ('split_floor','tool_return'):
            raise ValueError('unknown counterfactual case')
    if set(config)!=required or config['schema']!='c3_nsr_pair_protocol_v1':
        raise ValueError('complete explicit paired protocol required')
    if config['scope'] not in ('dev_engineering_smoke','formal_independent') or not config['protocol_id'].startswith('nsr-pair-'):
        raise ValueError('independent paired protocol id/scope required')
    if type(config['window']) is not int or config['window']<1: raise ValueError('positive paired window required')
    if set(config['actions'])!={'baseline','intervention'} or len(set(config['actions'].values()))!=2:
        raise ValueError('two different physical action identities required')
    spec_sha=file_sha256(config['worker_spec'])
    spec=json.loads(Path(config['worker_spec']).read_text())
    if spec.get('worker_scenes') or spec.get('scene_manifest') or spec['kwargs'].get('scene_schedule') or spec['kwargs'].get('task_variants'):
        raise ValueError('paired trial requires a single fixed physical scene/task/reset')
    scene=spec['kwargs'].get('scene')
    if not scene: raise ValueError('paired trial requires explicit fixed scene asset')
    scene_sha=file_sha256(scene)
    if not spec['kwargs'].get('nsr_enabled') or spec['kwargs'].get('nsr_stress_protocol'):
        raise ValueError('pair protocol requires delivered NSR and no synthetic stress faults')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);arms={}
    for arm,identity in config['actions'].items():
        arm_dir=output/arm;arm_dir.mkdir()
        worker_spec=worker_specs(deepcopy(spec),1,1,int(spec['kwargs'].get('gpu_device_id',0)),output_root=arm_dir/'habitat')[0]
        worker=worker_factory(config['worker_python'],worker_spec,timeout=config['worker_timeout'],threads=1)
        try:
            obs=worker.step(dict(reset=True,plan=np.int32(0)))
            spaces={k:dict(dtype=v.dtype.str,shape=list(v.shape)) for k,v in worker.obs_space.items() if not k.startswith('log/')}
            start=observation_sha256(obs,spaces)
            for step,prescribed in enumerate(config['prefix_actions']):
                slot=select_identity(worker.worker_info['nsr_directory'],step,prescribed)
                obs=worker.step(dict(reset=False,plan=np.int32(slot)))
                if bool(obs['is_last']): raise ValueError('paired episode ended before intervention')
            origin=len(config['prefix_actions']);origin_hash=observation_sha256(obs,spaces)
            origin_record=read_record(Path(worker.worker_info['nsr_directory'])/f'frame_{origin:06d}.npz')
            if config.get('suite_c'):
                # Both physical choices must exist at the fork in BOTH workers.
                for action_id in config['actions'].values():
                    select_identity(worker.worker_info['nsr_directory'],origin,action_id)
            trajectory=[];rewards=[]
            for offset in range(config['window']):
                step=origin+offset
                slot=(select_identity(worker.worker_info['nsr_directory'],step,identity) if offset==0 else
                      choose_observed_plan(obs,offset,0,config['followup_seed']))
                if offset==0: intervention_controls=control_signature(worker.worker_info['nsr_directory'],step,slot)
                obs=worker.step(dict(reset=False,plan=np.int32(slot)))
                record=read_record(Path(worker.worker_info['nsr_directory'])/f'frame_{step+1:06d}.npz')
                trajectory.append(condition_rows(record,config['actor_robot']))
                rewards.append(float(obs['reward']))
                if bool(obs['is_last']): break
            ledger_path=arm_dir/'habitat/worker_000/segment_rewards.jsonl'
            ledger=[json.loads(line) for line in ledger_path.read_text().splitlines()][origin:origin+len(rewards)]
            if len(ledger)!=len(rewards): raise ValueError('paired reward ledger mismatch')
            arms[arm]=dict(physical_execution=True,reset_sha256=start,origin_sha256=origin_hash,
                episode_seed=worker.worker_info['episode_seed'],action_id=identity,controls=intervention_controls,
                origin_teammate_conditions=condition_rows(origin_record,config['actor_robot']),
                teammate_trajectory=trajectory,steps=len(rewards),rewards=rewards,
                task_complete=int(any(r['raw']['task_completion'] for r in ledger)),
                ledger_sha256=file_sha256(ledger_path))
            (arm_dir/'report.json').write_text(json.dumps(arms[arm],indent=2)+'\n')
        finally: worker.close()
    if file_sha256(config['worker_spec'])!=spec_sha or file_sha256(scene)!=scene_sha:
        raise ValueError('paired worker spec/scene source changed during trials')
    a,b=arms['baseline'],arms['intervention']
    for key in ('reset_sha256','origin_sha256','episode_seed','origin_teammate_conditions'):
        if a[key]!=b[key]: raise ValueError('paired trial reset/origin differs: '+key)
    actor=config['actor_robot']
    if set(a['controls'])!=set(b['controls']) or actor not in a['controls']:
        raise ValueError('paired intervention robot roster mismatch')
    if a['controls'][actor]==b['controls'][actor] or any(a['controls'][r]!=b['controls'][r] for r in a['controls'] if r!=actor):
        raise ValueError('paired intervention must change only declared actor command')
    matched=[]
    for step,(left,right) in enumerate(zip(a['teammate_trajectory'],b['teammate_trajectory']),1):
        origin_keys=set(a['origin_teammate_conditions'])
        shared=origin_keys & set(left) & set(right)
        unlocked=[k for k in sorted(shared) if a['origin_teammate_conditions'][k]==0
                  and left[k]==0 and right[k]==1]
        reversed_unlocks=[k for k in sorted(shared) if a['origin_teammate_conditions'][k]==0
                          and left[k]==1 and right[k]==0]
        matched.append(dict(step=step,matched_count=len(shared),unlocks=unlocked,
                            lost_unlocks=reversed_unlocks,deltas={k:right[k]-left[k] for k in sorted(shared)}))
    report=dict(schema='c3_nsr_physical_pair_report_v1',protocol=config,protocol_sha256=sha256_hex(config),
        worker_spec_sha256=spec_sha,scene_sha256=scene_sha,arms=arms,matched=matched,
        status='available' if any(r['matched_count'] for r in matched) else 'unavailable_no_matched_teammate_conditions',
        return_delta=sum(b['rewards'])-sum(a['rewards']),
        distinct_unlocks=len({k for row in matched for k in row['unlocks']}),
        distinct_lost_unlocks=len({k for row in matched for k in row['lost_unlocks']}),
        task_delta=b['task_complete']-a['task_complete'],requested_window=config['window'],
        unmatched_or_terminated_steps=config['window']-len(matched),
        causal_scope='fixed observed action intervention; common observation-only continuation')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def run_suite_c(config, output, worker_factory=WorkerEnv):
    """Run predeclared physical forks, retaining missing comparisons explicitly."""
    from graph_scorer.c3.planning.feasibility_contract import require_sha256
    if (set(config)!={'schema','scope','cases'} or config['schema']!='c3_suite_c_v1'
            or config['scope'] not in ('dev_engineering_smoke','formal_independent')
            or {c['kind'] for c in config['cases']}!={'split_floor','tool_return'}):
        raise ValueError('Suite-C requires both task families and explicit scope')
    seen=set()
    for case in config['cases']:
        pair=case['pair']
        if (pair['scope']!=config['scope'] or pair['protocol_id'] in seen
                or pair.get('suite_c')!=case['kind']):
            raise ValueError('Suite-C pair identity mismatch')
        seen.add(pair['protocol_id'])
        for identity in [*pair['prefix_actions'],*pair['actions'].values()]:
            require_sha256(identity)
        spec=json.loads(Path(pair['worker_spec']).read_text())
        args=spec['kwargs']
        if (file_sha256(pair['worker_spec'])!=case['worker_sha256']
                or file_sha256(args['scene'])!=case['scene_sha256']
                or not args.get('taskir') or sha256_hex(args['taskir'])!=case['task_sha256']
                or type(args.get('seed')) is not int or args['seed']<0):
            raise ValueError('Suite-C needs fixed worker/scene/task hashes and reset seed')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    results=[]
    for index,case in enumerate(config['cases']):
        directory=output/f'pair_{index:04d}'
        result=run_pair(case['pair'],directory,worker_factory)
        if (result['scene_sha256']!=case['scene_sha256']
                or result['worker_spec_sha256']!=case['worker_sha256']):
            raise ValueError('Suite-C input changed')
        results.append(dict(kind=case['kind'],protocol_id=case['pair']['protocol_id'],
            report=str(directory/'report.json'),sha256=file_sha256(directory/'report.json'),
            **{k:result[k] for k in ('status','distinct_unlocks','distinct_lost_unlocks',
                                     'unmatched_or_terminated_steps','return_delta','task_delta')}))
    summary={}
    for kind in ('split_floor','tool_return'):
        rows=[r for r in results if r['kind']==kind]
        eligible=[r for r in rows if r['status']=='available']
        summary[kind]=dict(total=len(rows),matched=len(eligible),
            with_unlock=sum(r['distinct_unlocks']>0 for r in eligible),
            mean_task_delta=float(np.mean([r['task_delta'] for r in rows])),
            mean_return_delta=float(np.mean([r['return_delta'] for r in rows])))
    report=dict(schema='c3_suite_c_report_v1',config_sha256=sha256_hex(config),
                scope=config['scope'],summary=summary,cases=results)
    (output/'report.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    (run_suite_c if cfg['schema']=='c3_suite_c_v1' else run_pair)(cfg,args.output)
