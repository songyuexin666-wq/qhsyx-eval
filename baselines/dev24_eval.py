"""Dev24 H3 Top-6. Dev10 records can be read by cpu_probe only, never written."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import sys
import numpy as np
from dev24_tasks import ROOT, SOURCE, HOME, load, write_new
from dev24_pin import pin
from v23_protocol import read, check_dev, SEED
from v23_follow import DEV
from c3_evaluation_contract import observation_sha256, verify_checkpoint, episode_metrics_v2
from c3_d1_repair import WORKER_OPTIONS
from train_c3_dreamerv3_official import WorkerEnv,worker_specs
from evaluate_c3_policy import make_agent,physical_tie,correct_previous_action,rerank_trace,interaction_stages
from c3_nsr_evaluation import audit_kb_reset
from d1_inference import PackedPolicy
from v23_unlock_audit import hold_control


def rank_effect(row):
    """Local change on the identical shortlist, not a closed-loop performance estimate."""
    audit = row['candidate_audit']
    choices = audit.get('rerank', [])
    if not choices or 'fallback' in audit['interaction_stages'] or row.get('physical_tie'):
        return 'not_comparable'
    if any('unlock_credit' not in x for x in choices):
        return 'not_logged'
    if not any(x['unlock_credit'] > 0 for x in choices):
        return 'zero_credit'
    def winner(key):
        top = max(key(x) for x in choices)
        slots = {x['slot'] for x in choices if np.isclose(key(x),top,rtol=1e-6,atol=1e-6)}
        return slots.pop() if len(slots)==1 else None
    orig = winner(lambda x:x['value'])
    alt = winner(lambda x:x['value']-x['unlock_credit'])
    if orig != row['plan_slot'] or alt is None:
        return 'not_comparable'
    return 'changed' if alt != orig else 'same'


def spec(task,out):
    source=read(SOURCE)
    source['worker_scenes']=[task['scene']]
    source['kwargs'].update(WORKER_OPTIONS,reward_v4_clean=True,seed=task['seed'])
    worker=worker_specs(source,1,output_root=out)[0]
    worker['frozen_reset_ids']=[task['reset']]
    return worker


def room():
    if shutil.disk_usage(ROOT).free < 120*2**30:
        raise RuntimeError('reserve 120 GiB for existing training')


def start(task,out):
    room()
    worker=WorkerEnv(str(HOME/'c3/bin/c3-habitat-python'),spec(task,out),timeout=900)
    try:
        obs=worker.step(dict(reset=True,plan=np.int32(0)))
        ns=Path(worker.worker_info['nsr_directory']).resolve()
        if out.resolve() not in ns.parents or not obs['is_first'] or obs['is_last']:
            raise ValueError('wrong reset or directory')
        audit_kb_reset(ns,obs)
        uid=read(ns/'frame_000000.json')['audit']['boundary']['episode_id']
        if uid!=task['reset'] or not obs['candidate_valid'].any():
            raise ValueError('unbound reset or no candidates')
        return worker,obs,ns
    except Exception:
        worker.close()
        raise


def agent_for(worker,arm,record,path,platform):
    agent,keys,_=make_agent(Path(record['source_run']),path,worker,'greedy',platform,pinned=record)
    if agent.config.seed!=SEED:
        raise ValueError('different policy seed')
    return agent,keys,PackedPolicy(agent)


def audit(obs,log,slot,tie):
    valid=obs['candidate_valid']
    if (not 0<=slot<len(valid) or not valid[slot] or log['log/nsr_rerank_slots'].shape!=(1,6)
            or int(log['log/nsr_plan_horizon'][0])!=3 or np.any(log.get('log/empty_candidates',False))
            or np.any(log.get('log/invalid_execution_probability',False))):
        raise ValueError('invalid H3 policy decision')
    skills=obs['nsr_candidate_skill']
    rows=rerank_trace(log,skills)
    stages=interaction_stages(log,skills,valid,slot)
    item=dict(candidate_audit=dict(rerank=rows,interaction_stages=stages),plan_slot=slot,physical_tie=tie)
    effects={'remove':rank_effect(item)}
    item['rank']=effects
    return item


def episode(worker,obs,ns,policy,task,arm,record,out,index,*,reference=None):
    if arm == 'ppo':
        keys = [k for k in worker.obs_space if not k.startswith('log/')]
    else:
        agent,keys,fast=policy
        with agent.n_actions.lock:
            agent.n_actions.value=(1<<30)+64*(index-18 if task['family']=='control' else index)
        carry=agent.init_policy(1)
    state=observation_sha256(obs,keys)
    nav=load()['nav'][index]
    if nav['seed']!=worker.worker_info['episode_seed'] or any(
            not np.allclose(worker.worker_info['robot_spawns_xyz'][r],point,atol=1e-3)
            for r,point in zip(('g1','go2','wheeled'),nav['positions'])):
        raise ValueError('actual reset differs from geometry preflight')
    if arm!='lift':
        if reference is None:
            reference=read(ROOT/'lift'/task['name']/'result.json')
        if reference['task']!=task['name'] or state!=reference['reset_sha256']:
            raise ValueError('different paired initial observation')
    actions=[]
    rewards=[]
    opportunities=Counter()
    selected=Counter()
    saved=[]
    for t in range(64):
        if arm == 'ppo':
            slot=policy.choose(obs)
            item=dict(plan_slot=slot,rank={})
        else:
            batch={k:np.asarray(obs[k])[None] for k in keys}
            if arm=='lift':
                saved.append({k:v.copy() for k,v in obs.items() if k in keys})
            carry,act,log=fast(carry,batch)
            slot=int(act['plan'][0])
            tie=None
            if np.any(log.get('log/unresolved_semantic_tie',False)):
                slot,tie=physical_tie(worker,obs,log)
                carry=correct_previous_action(carry,slot,batch,agent.model)
            item=audit(obs,log,slot,tie)
        menu=read(ns/f'menu_{t:06d}.json')
        actor,alt=hold_control(menu,slot)
        if actor and alt is not None:
            item.update(actor=actor,hold=alt)
        opportunities.update({c['arm'] for j,p in enumerate(menu) if obs['candidate_valid'][j] for c in p['controls']})
        selected.update({c['arm'] for c in menu[slot]['controls']})
        actions.append(item)
        obs=worker.step(dict(reset=False,plan=np.int32(slot)))
        rewards.append(float(obs['reward']))
        if obs['is_last']:
            break
    ledger=[json.loads(l) for l in (out/'worker_000/segment_rewards.jsonl').read_text().splitlines()]
    if not obs['is_last'] or any(x['reward_version']!='skill_clean_v4_no_route_farming'
            or x['weights']['route_progress']!=0 or x['weights']['revisit_penalty']!=-.35 for x in ledger):
        raise ValueError('truncated or changed reward protocol')
    metrics=episode_metrics_v2(rewards,ledger)
    write_new(out/'actions.json',actions)
    if arm=='lift':
        saved.append(obs)
        np.savez_compressed(out/'trajectory.npz',plan=np.asarray([x['plan_slot'] for x in actions]+[0]),
                            **{k:np.stack([x[k] for x in saved]) for k in keys})
    last=ledger[-1]
    result=dict(**metrics,task=task['name'],family=task['family'],arm=arm,steps=len(actions),
        ns=str(ns),reset_sha256=state,checkpoint=record['agent_sha256'],
        spawn=worker.worker_info['robot_spawns_xyz'],seed=worker.worker_info['episode_seed'],
        coverage=last['coverage_fraction'],task_order=last.get('task_completion_order'),
        success=any(x['raw']['task_completion'] for x in ledger),failure=last.get('failure_reason'),
        available=opportunities,selected=selected,physical_pairs=sum('hold' in a for a in actions),
        rank={k:Counter(a['rank'][k] for a in actions if k in a['rank']) for k in ('remove',)})
    if arm == 'ppo':
        policy.verify()
    else:
        verify_checkpoint(record)
    write_new(out/'result.json',result)
    print(task['name'],arm,result['success'],len(actions),flush=True)
    return result


def run(arm):
    manifest=load()
    record=pin(arm)
    path=ROOT/arm
    path.mkdir(exist_ok=True)
    policy=None
    results=[]
    for index,task in enumerate(manifest['tasks']):
        out=path/task['name']
        if (out/'result.json').exists():
            result=read(out/'result.json')
            if result['checkpoint']!=record['agent_sha256'] or result['task']!=task['name']:
                raise ValueError('unverified prior result')
        else:
            out.mkdir()
            worker,obs,ns=start(task,out)
            try:
                if policy is None:
                    policy=agent_for(worker,arm,record,path,'cuda')
                result=episode(worker,obs,ns,policy,task,arm,record,out,index)
            finally:
                worker.close()
        results.append(result)
    verify_checkpoint(record)
    summarize(manifest,record,path,results)


def summarize(manifest,record,path,results):
    summary={}
    for key in ['all',*manifest['task_counts']]:
        group=[r for r in results if key=='all' or r['family']==key]
        summary[key]=dict(n=len(group),completed=sum(r['success'] for r in group),
            mean_return=sum(r['return_'] for r in group)/len(group),
            collisions=sum(r['physical_totals']['collision_count'] for r in group),
            energy_wh=sum(r['physical_totals']['energy_wh'] for r in group),
            steps=sum(r['steps'] for r in group),physical_pairs=sum(r['physical_pairs'] for r in group))
    write_new(path/'summary.json',dict(scope=manifest['scope'],budget=manifest['budget'],agent=record['agent_sha256'],groups=summary))


if __name__=='__main__':
    if sys.argv[1]=='eval' and os.environ.get('DEV24_LANE')=='1':
        run(sys.argv[2])
    else:
        raise ValueError('use the dedicated queue')
