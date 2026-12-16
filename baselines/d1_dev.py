"""Step D1. Dev-only long runs. Never resolve an independent suite or select the best arm."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from bc2_dev import FROZEN
from bc2_review import identities
from c2_ready import check_dev, final_agent, paired_report, summarize, learning_health
from formal_protocol import file_sha256, verified_file
from policy_adapter import ExperimentRequest, build_plan, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run, verify_run_preconditions
from study import read, write_once

MAIN = '6540293e08a201bfd24027dec768739a6be1a12c'
GRAPH = 'dreamerv3_graph'
FULL = 'lift_nsr'


def schedule(steps):
    if type(steps) is not int or not 10000 <= steps <= 20000 or steps % 2:
        raise ValueError('D1 仅接受 10000–20000 偶数环境步')
    # Driver increments step before the callback. Replay must also be ready.
    updates = (steps-1024+1)*8//(8*32)
    return dict(steps=steps, expected_updates=updates, opt_warmup=round(updates*.08),
                anneal_updates=(updates+1)//2,filter_warmup=round(updates*.25),
                bc_scale=.4, interaction_weight=12.)


def config_for(root, budget):
    cfg = read(root/'baselines/c2_dev_bc2_guarded.json')
    cfg.update({k:budget[k] for k in ('opt_warmup','anneal_updates','filter_warmup','interaction_weight')})
    return dict(cfg, policy_transition=True)


def train_plan(req, root, budget):
    plan=build_plan(req,root)
    cmd=list(plan.command)
    if req.method==FULL:
        cmd[cmd.index('--teacher-bc-scale')+1]=str(budget['bc_scale'])
    elif req.method==GRAPH:
        # Historical M1 requires a C5 independent holdout. D1 has a separately
        # pinned unsealed Dev set; no evaluation data are given to either trainer.
        k=cmd.index('--frozen-holdout')
        del cmd[k:k+2]
        cmd.remove('--holdout-audit-only')
        cmd.extend(['--compute-dtype','float32','--opt-warmup',str(budget['opt_warmup']),
                    '--no-teacher-sampling-enabled','--teacher-bc-scale','0'])
    else:
        raise ValueError('unknown D1 model')
    from train_c3_dreamerv3_official import argument_parser
    a=argument_parser().parse_args(cmd[3:])
    if (a.steps,a.batch_size,a.batch_length,a.train_ratio,a.prefill_steps,a.compute_dtype,a.opt_warmup)!=(
            budget['steps'],8,32,8,1024,'float32',budget['opt_warmup']):
        raise ValueError('训练预算或精度不匹配')
    if req.method==FULL and not (a.nsr_policy_transition and a.nsr_kb_enabled and a.nsr_critic_summary
            and a.nsr_rerank_enabled and a.nsr_plan_horizon==3 and a.plan_score_mode=='geo'
            and a.imag_fallback_topk==8 and a.teacher_bc_guarded and a.teacher_bc_filter_enabled
            and a.teacher_bc_scale==budget['bc_scale'] and a.teacher_bc_interaction_weight==budget['interaction_weight']
            and a.teacher_bc_filter_warmup_updates==budget['filter_warmup']
            and a.teacher_bc_anneal_updates==budget['anneal_updates'] and a.teacher_bc_final_scale==0):
        raise ValueError('D1 完整模型开关不符')
    return replace(plan,command=tuple(cmd))


def inputs(ref, train, data, spec, cups):
    pinned={}
    for line in (ref/'validated.sha256').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        pinned[Path(name).resolve()]=digest
    for path in (ref/'pool.json',ref/'teacher/manifest.json',train,spec):
        verified_file(path,pinned[path.resolve()])
    if check_dev(data,spec,cups)!=FROZEN:
        raise ValueError('需要原版 637f31b Dev 数据')
    rows=read(data/'manifest.json')['episodes'][:10]
    scenes={r['scene_id'] for r in rows}
    if len(scenes)!=5 or len({r['episode_seed'] for r in rows})!=10 or sum(r.get('variant_id')==cups for r in rows)!=1:
        raise ValueError('Dev 场景、种子或抓放回合数不符')
    from train_c3_dreamerv3_official import _scene_pool
    workers=read(train)
    pool={r['scene_id'] for r in _scene_pool(workers)}
    teacher={r['scene_id'] for r in read(ref/'teacher/manifest.json')['episodes']}
    if not pool or not teacher or scenes & (pool|teacher):
        raise ValueError('Dev 与训练池或教师存在交集，或来源为空')
    return [(r['scene_id'],r.get('variant_id'),r['episode_seed']) for r in rows]


def health(path,window=20):
    log=path/'training_metrics.jsonl'
    if not log.exists():
        return {'status':'waiting'}
    rows=[]
    with log.open() as stream:
        for line in stream:
            if not line.endswith('\n'): break
            r=json.loads(line)
            if not all(math.isfinite(v) for v in r.values() if isinstance(v,(float,int))):
                raise ValueError('训练指标包含 NaN 或 Inf')
            if 'loss/policy' in r: rows.append(r)
    if not rows: return {'status':'waiting'}
    tail=rows[-window:]
    def mean(part,key):
        values=[r[key] for r in part if key in r]
        return sum(values)/len(values) if values else None
    active=[r for r in rows if r.get('bc/effective_scale',0)>0]
    counts=sum(r.get('bc/teacher_count',0) for r in active)
    stats=dict(step=rows[-1]['step'],updates=rows[-1]['updates'],window=len(tail),
        entropy=mean(tail,'ent/plan'),fallback=mean(tail,'imag/nsr_fallback_hold'),
        policy_abs=sum(abs(r['loss/policy']) for r in tail)/len(tail),
        policy_zero=sum(r['loss/policy']==0 for r in tail),
        active_bc_accuracy=(sum(r['bc/accuracy']*r['bc/teacher_count'] for r in active)/counts
                            if counts and all('bc/accuracy' in r for r in active) else None),
        active_interaction_fraction=sum(r.get('bc/interaction_kept',0) for r in active)/counts if counts else None,
        confirmed=sum(r.get('bc/confirmed_interactions',0) for r in active),
        bc_scale=rows[-1].get('bc/effective_scale'))
    warnings=[]
    if stats['entropy'] is None or stats['entropy']<=1: warnings.append('entropy_missing_or_low')
    if stats['fallback'] is None or stats['fallback']>.01: warnings.append('fallback_missing_or_above_1pct')
    if stats['policy_zero']: warnings.append('zero_policy_update')
    if stats['active_bc_accuracy'] is None: warnings.append('missing_bc_accuracy')
    if not stats['confirmed']: warnings.append('no_confirmed_interactions')
    if any(r.get('imag/invalid_action_rate',0)>0 for r in rows): warnings.append('invalid_action')
    return dict(stats,status='review' if warnings else 'observed',warnings=warnings)


def future_audit(path, expected_steps=None):
    counts={1:Counter(),2:Counter()}
    decisions=0
    seen=set()
    fallback=0
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            audit=row['candidate_audit']
            if expected_steps is not None:
                key=(row['index'],row['decision_step'])
                if key in seen: raise ValueError('重复的 H3 决策')
                seen.add(key)
            if audit['interaction_stages'].get('fallback'):
                fallback+=1
                continue
            chosen=[r for r in audit.get('rerank',[]) if r['slot']==row['plan_slot']]
            if len(chosen)!=1 or [f['step'] for f in chosen[0].get('future',[])]!=[1,2]:
                raise ValueError('所选分支缺失 H3 后续动作证据')
            decisions+=1
            for f in chosen[0]['future']:
                c=counts[f['step']]
                c['nonhold']+=int(not f['hold'])
                c['nonhold_available']+=int(f['nonhold_available'])
                c['prior_reversal_to_hold']+=int(f['hold'] and f['before_prior_prefers_nonhold'])
    if expected_steps is not None and seen!=expected_steps:
        raise ValueError('H3 决策记录与评估回合步数不符')
    return dict(selected_rollouts=decisions,fallback=fallback,counts={str(i):dict(c) for i,c in counts.items()})


def comparison(full,other):
    if (len(full['pairs'])!=10 or identities(full['pairs'])!=identities(other['pairs'])
            or any(full[k]!=other[k] for k in ('seed','steps','frozen_sha256','cups_id','protocol'))):
        raise ValueError('跨模型评估配置、任务或初态不匹配')
    def delta(k):
        return {n:full[k][n]-other[k][n] for n in
                ('task_complete','return_','coverage_fraction','collision_count','collisions_per_decision','steps')}
    return dict(overall=delta('overall'),cups=delta('cups'),
        gains=[i for i,(a,b) in enumerate(zip(full['pairs'],other['pairs']),1) if a['task_complete'] and not b['task_complete']],
        losses=[i for i,(a,b) in enumerate(zip(full['pairs'],other['pairs']),1) if b['task_complete'] and not a['task_complete']])


def historical_v1(directory,expected_sha,cups):
    # Ingest only an independently identified v1 run; never rename M1 or no_feas.
    ev=read(directory/'run_manifest.json')
    if (ev['suite'],ev['phase'],ev['method'],ev['request']['stage'])!=('dev','smoke','lift_v1','eval'):
        raise ValueError('需要标明 lift_v1 的 Dev 评估来源')
    receipt=read(directory/'evaluation_receipt.json')
    verified_file(directory/'run_manifest.json',receipt['manifest_sha256'])
    verified_file(directory/'evaluation/report.json',receipt['report_sha256'])
    report=read(directory/'evaluation/report.json')
    path=Path(ev['request']['checkpoint'])
    verified_file(path,expected_sha)
    training=read(path.parents[2]/'run_manifest.json')
    actual=read(path.parents[2]/'result.json')
    if (training['method']!='lift_v1' or training['suite']!='dev' or training['request']['stage']!='train'
            or training['request']['seed']!=ev['request']['seed'] or not actual['trained']
            or actual['steps']!=training['request']['steps'] or actual['qualification']!='habitat_observed_exploration'
            or report['checkpoint_agent_sha256']!=expected_sha or report['action_selection']!='greedy'
            or report.get('independence') or report['frozen_sha256']!=FROZEN):
        raise ValueError('旧版模型、预算或 Dev 协议不符')
    return dict(method='lift_v1',steps=actual['steps'],seed=training['request']['seed'],
        frozen_sha256=FROZEN,cups_id=cups,checkpoint_agent_sha256=expected_sha,
        protocol=[report['evaluation_config'],report['policy_platform'],report['discount_gamma']],
        pairs=report['episodes'],**summarize(report,cups))


def emit(value):
    print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),flush=True)


def trained(plan,directory,budget):
    from train_c3_dreamerv3_official import validate_training_progress
    manifest=read(directory/'run_manifest.json')
    expected=list(plan.command)
    expected[expected.index('--logdir')+1]=str(directory)
    if manifest['git_sha']!=plan.git_sha or manifest['command']!=expected or manifest['request']!=plan.manifest()['request']:
        raise ValueError('训练输入或版本变化，拒绝复用')
    result=read(directory/'result.json')
    validate_training_progress(result,20)
    if not result['trained'] or result['steps']!=budget['steps'] or result['new_steps']!=result['steps']:
        raise ValueError('D1 训练未完成')
    if plan.request.method==FULL:
        return final_agent(directory,budget['steps'])
    latest=(directory/'ckpt/latest').read_text().strip()
    if not latest or Path(latest).name!=latest or latest in ('.','..'):
        raise ValueError('检查点名称无效')
    agent=directory/'ckpt'/latest/'agent.pkl'
    if not agent.is_file() or not (agent.parent/'done').is_file():
        raise ValueError('检查点未写完')
    return agent


def evaluate(plan,agent,spec,cups,expected,h,work):
    req=replace(plan.request,stage='eval',eval_spec=spec,teacher=None,teacher_pool=None,
        full_config=None,dev_decoder_units=None,dev_bc_arm=None,dev_horizon=h,
        checkpoint=agent,checkpoint_sha256=file_sha256(agent))
    ev=build_plan(req,plan.repo_root)
    if ev.git_sha!=plan.git_sha:
        raise ValueError('训练与评估代码不同')
    pointer=work/('graph.eval' if h is None else f'h{h}.eval')
    if not pointer.exists():
        print('Evaluation',ev.run_dir,flush=True)
        if run(ev): raise SystemExit('评估中止，重新 run 仅补做未完成阶段')
        write_once(pointer,str(ev.run_dir))
    directory=Path(read(pointer))
    receipt=read(directory/'evaluation_receipt.json')
    verified_file(directory/'evaluation/report.json',receipt['report_sha256'])
    verified_file(directory/'run_manifest.json',receipt['manifest_sha256'])
    report=read(directory/'evaluation/report.json')
    cfg=dict(report['evaluation_config'])
    dev=cfg.pop('dev_settings',None)
    if (report['code_commit']!=plan.git_sha or report['frozen_sha256']!=FROZEN
            or identities(report['episodes'],3)!=expected or report['checkpoint_agent_sha256']!=req.checkpoint_sha256
            or report['action_selection']!='greedy' or cfg['max_segments']!=64
            or dev!=(None if h is None else dict(plan_horizon=h,rerank_enabled=h>0,plan_tau=.5))):
        raise ValueError('D1 模型、评估配置或回合不一致')
    train=agent.parents[2]
    stats=summarize(report,cups)
    p95=stats['policy_p95_ms']
    summary=dict(scope='dev_smoke',method=req.method,seed=req.seed,steps=req.steps,cups_id=cups,
        train=str(train),evaluation=str(directory),train_sha=plan.git_sha,eval_sha=ev.git_sha,
        eval_horizon=h,frozen_sha256=FROZEN,checkpoint_agent_sha256=req.checkpoint_sha256,
        report_sha256=receipt['report_sha256'],latency_under_20ms=(p95<20 if p95 is not None
            and report['policy_platform']=='cuda' and stats['timed_decisions']>=20 else None),
        protocol=[cfg,report['policy_platform'],report['discount_gamma']],
        pairs=[{k:r[k] for k in ('scene_id','variant_id','episode_seed','initial_observation_sha256','task_complete')}
               for r in report['episodes']],**stats)
    if h==3:
        steps={(r['index'],i+1) for r in report['episodes'] for i in range(r['steps'])}
        summary['future']=future_audit(directory/'evaluation/actions.jsonl',steps)
    return summary,report


def execute(method,work,env,budget,check):
    root=repo_root()
    ref=Path(env['C2_ROOT'])/'fusion_637f31be/first'
    train,data,spec=[Path(env[k]).resolve() for k in ('DEV_TRAIN_SPEC','DEV_DATA','DEV_EVAL_SPEC')]
    cups=env['CUPS_ID'].strip()
    expected=inputs(ref,train,data,spec,cups)
    work.mkdir(parents=True,exist_ok=True)
    req=ExperimentRequest(method=method,steps=budget['steps'],seed=int(env.get('D1_SEED','20261208')),
        learner_python=Path(sys.executable),worker_python=Path(env.get('WORKER_PYTHON',DEFAULT_WORKER_PYTHON)),
        worker_spec=train,holdout=data)
    if method==GRAPH:
        # Strip only training-side feature switches. The observed scene pool,
        # rewards and the full evaluation worker remain shared.
        source=read(train)
        kwargs=source.setdefault('kwargs',{})
        if kwargs.get('nsr_enabled') or kwargs.get('kb_enabled'):
            kwargs.update(nsr_enabled=False,kb_enabled=False)
            view=work/'graph_worker.json'
            if not view.exists(): write_once(view,source)
            if read(view)!=source: raise ValueError('图基线训练配置漂移')
            req=replace(req,worker_spec=view)
    if method==FULL:
        cfg=work/'config.json'
        content=config_for(root,budget)
        if not cfg.exists(): write_once(cfg,content)
        if read(cfg)!=content: raise ValueError('D1 配置被修改')
        req=replace(req,teacher=ref/'teacher',teacher_pool=ref/'pool.json',full_config=cfg,
                    dev_decoder_units=128,dev_bc_arm='annealed')
    plan=train_plan(req,root,budget)
    if check:
        verify_run_preconditions(plan)
        print('D1 Dev 预检通过',method,plan.shell_command(),flush=True)
        return
    pointer=work/'training.path'
    if not pointer.exists():
        verify_run_preconditions(plan)
        pointer.write_text(str(plan.run_dir)+'\n')
        print('Training',plan.run_dir,flush=True)
        if run(plan): raise SystemExit('训练失败，请查看 console.log')
    directory=Path(pointer.read_text().strip())
    if not (directory/'result.json').exists():
        raise SystemExit(f'训练仍在运行或未完成 {directory}，保留原目录，另起训练可设置 D1_TAG')
    agent=trained(plan,directory,budget)
    actual=read(directory/'result.json')['updates']
    if method==FULL:
        emit(dict(actual_updates=actual,expected_updates=budget['expected_updates'],
                  training_health=health(directory)))
        h3=evaluate(plan,agent,spec,cups,expected,3,work)
        h0=evaluate(plan,agent,spec,cups,expected,0,work)
        pair=paired_report({3:h3,0:h0})
        summary=h3[0]
        summary.update(learning_health=learning_health(directory),monitor=health(directory))
        if not (work/'paired.json').exists(): write_once(work/'paired.json',pair)
    else:
        summary,_=evaluate(plan,agent,spec,cups,expected,None,work)
    summary.update(updates=actual,update_schedule=budget,update_drift=actual-budget['expected_updates'])
    if not (work/'summary.json').exists(): write_once(work/'summary.json',summary)
    emit(summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','check','run','monitor','bounded'])
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--method',choices=['both',FULL,GRAPH],default='both')
    a=p.parse_args()
    budget=schedule(a.steps)
    emit(budget)
    if a.action=='plan': return
    root=repo_root()
    subprocess.run(['git','-C',str(root),'merge-base','--is-ancestor',MAIN,'HEAD'],check=True)
    dest=Path(os.environ['D1_DIR'])
    if a.action=='bounded':
        from bc2_review import risk
        return risk(dest/FULL/'paired.json',dest/FULL/'risk.json')
    methods=(FULL,GRAPH) if a.method=='both' else (a.method,)
    results={}
    for method in methods:
        work=dest/method
        if a.action=='monitor':
            pointer=work/'training.path'
            print(method)
            if not pointer.exists(): print('尚未启动'); continue
            path=Path(pointer.read_text().strip())
            print(path)
            emit(health(path) if method==FULL else read(path/'checkpoint_status.json')
                 if (path/'checkpoint_status.json').exists() else '尚无检查点')
            continue
        results[method]=execute(method,work,os.environ,budget,a.action=='check')
    if a.action=='run' and len(results)==2:
        result=dict(scope='dev_only',full_minus_graph=comparison(results[FULL],results[GRAPH]),
            lift_v1='missing_verified_historical_run',freeze='pending_review')
        full=results[FULL]
        result.update(above_2k_reference=full['overall']['task_complete']>.4,
            cups_success=full['cups']['task_complete'],p95_under_20ms=full['latency_under_20ms'],
            future=full['future'],training_health=full['monitor'],full_report=full['report_sha256'],
            graph_report=results[GRAPH]['report_sha256'])
        if os.environ.get('D1_V1_EVAL'):
            v1=historical_v1(Path(os.environ['D1_V1_EVAL']),os.environ['D1_V1_SHA256'],full['cups_id'])
            result.update(lift_v1=v1['checkpoint_agent_sha256'],full_minus_v1=comparison(full,v1))
        name='comparison_with_v1.json' if 'full_minus_v1' in result else 'comparison.json'
        if not (dest/name).exists(): write_once(dest/name,result)
        elif read(dest/name)!=result: raise ValueError('同一输出目录已有不同的对照结果')
        emit(result)


if __name__=='__main__':
    main()
