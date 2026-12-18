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
import tempfile

from bc2_dev import FROZEN
from bc2_review import identities
from c2_ready import check_dev, final_agent, paired_report, summarize, learning_health
from formal_protocol import EVALUATION_GAMMA, file_sha256, verified_file
from policy_adapter import ExperimentRequest, build_plan, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run, verify_run_preconditions
from study import read, write_once

MAIN = '8c7969faaf688e6b71c0e031e55b934db6e7e1c5'
GRAPH = 'dreamerv3_graph'
FULL = 'lift_nsr'


def short_schedule():
    return dict(steps=2000,expected_updates=30,opt_warmup=2,anneal_updates=24,
                filter_warmup=8,bc_scale=.4,interaction_weight=12.)


def schedule(steps):
    if type(steps) is not int or not 10000 <= steps <= 20000 or steps % 2:
        raise ValueError('D1 仅接受 10000–20000 偶数环境步')
    # Driver increments step before the callback. Replay must also be ready.
    updates = (steps-1024+1)*8//(8*32)
    return dict(steps=steps, expected_updates=updates, opt_warmup=round(updates*.08),
                anneal_updates=(updates+1)//2,filter_warmup=round(updates*.25),
                bc_scale=.4, interaction_weight=12.)


def final_schedule():
    return dict(schedule(10000), d1_final=True)


def config_for(root, budget):
    cfg = read(root/'baselines/c2_dev_bc2_guarded.json')
    cfg.update({k:budget[k] for k in ('opt_warmup','anneal_updates','filter_warmup','interaction_weight')})
    if budget['steps']==2000 or budget.get('d1_final'):
        cfg.update(partial_bc=True)
    return dict(cfg, policy_transition=True)


def train_plan(req, root, budget):
    plan=build_plan(req,root)
    cmd=list(plan.command)
    if req.method==FULL:
        cmd[cmd.index('--teacher-bc-scale')+1]=str(budget['bc_scale'])
        if budget['steps']==2000 or budget.get('d1_final'):
            cmd.append('--dev-d1-repair')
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
    if budget.get('d1_final'):
        if req.suite!='dev' or req.phase!='smoke' or req.steps!=10000:
            raise ValueError('D1-Final 仅限 10k Dev')
        cmd.append('--dev-d1-final')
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
    if a.dev_d1_final:
        from train_c3_dreamerv3_official import apply_d1_worker_profile
        apply_d1_worker_profile(a, {'kwargs': {}})
    if a.dev_d1_repair and not a.teacher_bc_partial:
        raise ValueError('D1 缺少分机器人监督')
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


def checked_output(path, value):
    """Publish a complete file exactly once, or require identical cached evidence."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf8') as f:
        f.write(text+'\n')
    try:
        os.link(f.name, path)
    except FileExistsError:
        if read(path) != json.loads(text):
            raise ValueError(f'已有不一致的记录 {path}')
    finally:
        Path(f.name).unlink()


def verify_plan(plan, directory):
    # Only the run timestamp and derived paths may differ on a retry.
    if directory.parent != plan.run_dir.parent:
        raise ValueError('运行目录不属于当前实验')
    cmd = tuple(x.replace(str(plan.run_dir), str(directory)) for x in plan.command)
    expected = replace(plan,run_id=directory.name,run_dir=directory,command=cmd)
    manifest = read(directory/'run_manifest.json')
    for key in ('created_at','session_dir'):
        manifest.pop(key,None)
    if (manifest.pop('manifest_sha256',None)!=expected.manifest_sha256()
            or manifest!=expected.manifest()):
        raise ValueError('运行清单与请求、命令或版本不匹配')


def health(path,window=20,*,completed=None):
    log=path/'training_metrics.jsonl'
    if not log.exists():
        if completed is not None: raise ValueError('训练指标文件缺失')
        return {'status':'waiting'}
    rows=[]
    with log.open() as stream:
        for index,line in enumerate(stream,1):
            if not line.endswith('\n'):
                if completed is not None: raise ValueError('最终训练指标截断')
                break
            r=json.loads(line)
            if completed is not None and (r['updates']!=index or r['step']!=completed['steps']
                    - completed['eligible_env_steps'] + index*32 or
                    ((index>1 or completed.get('d1_final_metrics_aligned')) and 'loss/policy' not in r)):
                raise ValueError('训练更新记录缺失、重复或步数不符')
            if not all(math.isfinite(v) for v in r.values() if isinstance(v,(float,int))):
                raise ValueError('训练指标包含 NaN 或 Inf')
            if 'loss/policy' in r: rows.append(r)
    if completed is not None and (not rows or rows[-1]['updates']!=completed['updates']):
        raise ValueError('最终更新次数与训练指标不符')
    if not rows: return {'status':'waiting'}
    tail=rows[-window:]
    def mean(part,key):
        values=[r[key] for r in part if key in r]
        return sum(values)/len(values) if values and len(values)==len(part) else None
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
    skills=('press','pick','place','open','close')
    stats['confirmed_by_skill']={k:sum(r.get(f'bc/{k}_confirmed',0) for r in active) for k in skills}
    stats['active_interaction_accuracy']=None
    kept=sum(r.get('bc/interaction_kept',0) for r in active)
    if kept and all('bc/interaction_accuracy' in r and 'bc/interaction_kept' in r for r in active):
        stats['active_interaction_accuracy']=sum(r['bc/interaction_accuracy']*r['bc/interaction_kept']
                                                 for r in active)/kept
    fallbacks=[r['imag/nsr_fallback_hold'] for r in rows if 'imag/nsr_fallback_hold' in r]
    if any(not 0 <= f <= 1 for f in fallbacks):
        raise ValueError('HOLD 回退率越界')
    stats['fallback_full_run']=dict(measured=len(fallbacks), expected=len(rows),
        mean=mean(rows,'imag/nsr_fallback_hold'), peak=max(fallbacks,default=None),
        nonzero_updates=sum(x>0 for x in fallbacks))
    warnings=[]
    if active and 'bc/group_count' in active[0]:
        total = sum(r['bc/group_count'] for r in active)
        hits = sum(r['bc/group_hits'] for r in active)
        stats['interaction_group'] = dict(hits=hits, rows=total, accuracy=hits/total if total else None)
        if not hits: warnings.append('no_semantic_teacher_match')
        if 'bc/rank_rows' in active[0]:
            n = sum(r['bc/rank_rows'] for r in active)
            stats['interaction_rank'] = dict(rows=n,
                hits=sum(r['bc/rank_hits'] for r in active),
                mean_gap=sum(r['bc/rank_gap_sum'] for r in active)/n if n else None,
                mean_hinge=sum(r['bc/rank_loss_sum'] for r in active)/n if n else None)
            if not n: warnings.append('no_competing_teacher_choices')
    if active and 'bc/failed_navigation_rejected' in active[0]:
        keys=('failed_navigation_rejected','failed_navigation_kept','unknown_rejected','partial_rows')
        stats['verified_bc']={k:sum(r['bc/'+k] for r in active) for k in keys}
        if stats['verified_bc']['failed_navigation_kept']:
            raise ValueError('已失败导航仍进入联合模仿监督')
    if any('imag/invalid_action_rate' not in r for r in rows): warnings.append('missing_invalid_rate')
    if any(not stats['confirmed_by_skill'][k] for k in skills[:4]): warnings.append('missing_confirmed_skill')
    if stats['active_interaction_accuracy'] is None: warnings.append('missing_interaction_accuracy')
    if completed is not None and stats['bc_scale']!=0: warnings.append('incomplete_bc_annealing')
    if stats['entropy'] is None or stats['entropy']<=1: warnings.append('entropy_missing_or_low')
    if stats['fallback'] is None or stats['fallback']>.01: warnings.append('fallback_missing_or_above_1pct')
    if stats['policy_zero']: warnings.append('zero_policy_update')
    if stats['active_bc_accuracy'] is None: warnings.append('missing_bc_accuracy')
    if not stats['confirmed']: warnings.append('no_confirmed_interactions')
    if any(r.get('imag/invalid_action_rate',0)!=0 for r in rows): warnings.append('invalid_action')
    return dict(stats,status='review' if warnings else 'observed',warnings=warnings)


def interaction_ranking(candidates, chosen, counts):
    """One decision, one vote. A tie with navigation is not a strict reversal."""
    from graph_scorer.c3.planning.feasibility_contract import INTERACTION_SKILLS
    if len({c['slot'] for c in candidates})!=len(candidates):
        raise ValueError('重复的重排槽位')
    groups={True:[],False:[]}
    for c in candidates:
        p=c.get('decision_probability')
        if (p is None or not 0<=p<=1 or not all(math.isfinite(c[k]) for k in ('forecast','value'))):
            raise ValueError('重排分数或执行概率无效')
        groups[bool(set(c['skills']).intersection(INTERACTION_SKILLS))].append(c)
    if chosen['value']!=max(c['value'] for c in candidates):
        raise ValueError('所选动作与 H3 重排结果不符')
    if not groups[True] or not groups[False]:
        counts['only_interaction' if groups[True] else 'no_interaction']+=1
        return
    counts['mixed']+=1
    def gap(key):
        return max(c[key] for c in groups[True])-max(c[key] for c in groups[False])
    before,after=gap('forecast'),gap('value')
    counts['forecast_strict_interaction']+=int(before>0)
    counts['forecast_tied']+=int(before==0)
    counts['final_tied']+=int(after==0)
    counts['final_strict_interaction']+=int(after>0)
    counts['interaction_selected']+=int(chosen in groups[True])
    if before>0 and after<0:
        counts['strict_reversal_to_noninteraction']+=1
        best=max(c['forecast'] for c in groups[True])
        if all(c['decision_probability']==0 for c in groups[True] if c['forecast']==best):
            counts['reversal_with_zero_probability']+=1


def future_audit(path, expected_steps=None):
    counts={1:Counter(),2:Counter()}
    decisions=0
    ranking=Counter(strict_reversal_to_noninteraction=0,reversal_with_zero_probability=0)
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
            if expected_steps is not None:
                interaction_ranking(audit['rerank'],chosen[0],ranking)
            decisions+=1
            for f in chosen[0]['future']:
                if not all(type(f[k]) is bool for k in ('hold','nonhold_available','before_prior_prefers_nonhold')):
                    raise ValueError('想象动作标记无效')
                c=counts[f['step']]
                c['nonhold']+=int(not f['hold'])
                c['nonhold_available']+=int(f['nonhold_available'])
                c['prior_reversal_to_hold']+=int(f['hold'] and f['before_prior_prefers_nonhold'])
    if expected_steps is not None and seen!=expected_steps:
        raise ValueError('H3 决策记录与评估回合步数不符')
    return dict(selected_rollouts=decisions,fallback=fallback,ranking=dict(ranking),counts={str(i):dict(c) for i,c in counts.items()})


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
    verify_plan(plan,directory)
    result=read(directory/'result.json')
    validate_training_progress(result,20)
    n=result['updates']
    steps=budget['steps']
    eligible=result['eligible_env_steps']
    full=plan.request.method==FULL
    if (not result['trained'] or result['steps']!=steps or result['new_steps']!=steps
            or result['new_updates']!=n or not 0<eligible<=steps-1023
            or result['batch_steps']!=256 or result['train_ratio']!=8 or n!=eligible//32
            or result['num_envs']!=2 or result['worker_steps']!=[steps//2]*2
            or result['qualification']!='habitat_observed_exploration'
            or not result['learner_devices'] or any(d['platform']!='gpu' for d in result['learner_devices'])
            or not math.isfinite(result['gnn_parameter_update_l2'])
            or result['max_imag_invalid_action_rate']!=0
            or result['teacher_bc']['enabled']!=full or result['teacher_bc']['sampling_enabled']!=full
            or result['teacher_bc']['scale']!=(budget['bc_scale'] if full else 0)):
        raise ValueError('D1 步数、训练更新、设备或教师配置不符')
    status=read(directory/'checkpoint_status.json')
    latest=(directory/'ckpt/latest').read_text().strip()
    if (not latest or Path(latest).name!=latest or latest in ('.','..')
            or (status['reason'],status['step'],status['updates'],status['checkpoint'])!=('final',steps,n,latest)):
        raise ValueError('最新检查点与最终训练记录不一致')
    agent=directory/'ckpt'/latest/'agent.pkl'
    if not agent.is_file() or not agent.stat().st_size or not (agent.parent/'done').is_file():
        raise ValueError('检查点未写完')
    if budget.get('d1_final'):
        from c3_d1_repair import WORKER_OPTIONS
        integration=read(directory/'integration.json')
        kwargs=integration['worker_spec']['kwargs']
        if (result.get('d1_final_metrics_aligned') is not True or result.get('final_parameters_finite') is not True
                or integration['action_proposal'].get('dev_worker_overrides')!=WORKER_OPTIONS
                or any(kwargs.get(k)!=v for k,v in WORKER_OPTIONS.items())
                or any(bool(kwargs.get(k))!=full for k in ('nsr_enabled','kb_enabled'))):
            raise ValueError('D1-Final 训练的执行器或观测配置不符')
    if full:
        final_agent(directory,steps)
    health(directory,completed=result)
    return agent


def training_receipt(directory,agent):
    files=['run_manifest.json','result.json','checkpoint_status.json','config.yaml','integration.json',
           'training_metrics.jsonl','ckpt/latest',str(agent.relative_to(directory))]
    return dict(directory=str(directory),files={name:file_sha256(directory/name) for name in files})


def evaluate(plan,agent,spec,cups,expected,h,work):
    req=replace(plan.request,stage='eval',eval_spec=spec,teacher=None,teacher_pool=None,
        full_config=None,dev_decoder_units=None,dev_bc_arm=None,dev_horizon=h,
        checkpoint=agent,checkpoint_sha256=file_sha256(agent))
    ev=build_plan(req,plan.repo_root)
    repair = '--dev-d1-repair' in plan.command
    if repair:
        ev=replace(ev,command=(*ev.command,'--dev-d1-repair'))
    final = '--dev-d1-final' in plan.command
    if final:
        ev=replace(ev,command=(*ev.command,'--dev-d1-final','--checkpoint-sha256',req.checkpoint_sha256))
    from c3_nsr_evaluation import D1_TRAIN
    reuse=plan.git_sha==D1_TRAIN and req.method==FULL and req.steps==10000 and h in (0,3)
    if ev.git_sha!=plan.git_sha and not reuse:
        raise ValueError('训练与评估代码不同')
    pointer=work/('graph.eval' if h is None else f'h{h}.eval')
    if pointer.exists():
        cached=read(pointer)
        directory=Path(cached['directory'])
        verified_file(directory/'evaluation_receipt.json',cached['receipt_sha256'])
    else:
        directory=ev.run_dir
        print('Evaluation',directory,flush=True)
        if run(ev): raise SystemExit('评估中止，重新 run 仅补做未完成阶段')
    verify_plan(ev,directory)
    receipt=read(directory/'evaluation_receipt.json')
    verified_file(directory/'evaluation/report.json',receipt['report_sha256'])
    verified_file(directory/'run_manifest.json',receipt['manifest_sha256'])
    report=read(directory/'evaluation/report.json')
    cfg=dict(report['evaluation_config'])
    dev=cfg.pop('dev_settings',None)
    if repair or final:
        from c3_d1_repair import WORKER_OPTIONS
        if cfg.get('dev_worker_overrides')!=WORKER_OPTIONS:
            raise ValueError('D1 评估执行器不一致')
    if reuse and ev.git_sha!=plan.git_sha and not (report.get('nsr_audit') or {}).get('dev_migration'):
        raise ValueError('旧权重复评缺少源码兼容审计')
    if (report['code_commit']!=ev.git_sha or report['frozen_sha256']!=FROZEN
            or identities(report['episodes'],3)!=expected or report['checkpoint_agent_sha256']!=req.checkpoint_sha256
            or report.get('independence') or report['policy_platform']!='cuda'
            or report['discount_gamma']!=EVALUATION_GAMMA or report['checkpoint_id']!=agent.parent.name
            or len({r['index'] for r in report['episodes']})!=10
            or any(not 1<=r['steps']<=64 or not r['initial_observation_sha256'] for r in report['episodes'])
            or report['action_selection']!='greedy' or cfg['max_segments']!=64
            or cfg['method']!='actor' or cfg['action_selection']!='greedy'
            or cfg['worker_spec_sha256']!=file_sha256(spec)
            or dev!=(None if h is None else dict(plan_horizon=h,rerank_enabled=h>0,plan_tau=.5))):
        raise ValueError('D1 模型、评估配置或回合不一致')
    train=agent.parents[2]
    stats=summarize(report,cups)
    p95=stats['policy_p95_ms']
    summary=dict(scope='dev_smoke',method=req.method,seed=req.seed,steps=req.steps,cups_id=cups,
        train=str(train),evaluation=str(directory),train_sha=plan.git_sha,eval_sha=ev.git_sha,
        physical_tie_count=report.get('physical_tie_count',0),
        shortlist_boundary_ties=sum(r.get('interaction_stages',{}).get('shortlist_boundary_tie',{}).get('decisions',0)
                                    for r in report['episodes']),
        legacy_reset_checks=sum(r.get('verified_frozen_start_sha256',r['initial_observation_sha256'])
                                !=r['initial_observation_sha256'] for r in report['episodes']),
        eval_horizon=h,frozen_sha256=FROZEN,checkpoint_agent_sha256=req.checkpoint_sha256,
        report_sha256=receipt['report_sha256'],latency_under_20ms=(p95<20 if p95 is not None
            and report['policy_platform']=='cuda' and stats['timed_decisions']>=20 else None),
        protocol=[cfg,report['policy_platform'],report['discount_gamma']],
        pairs=[{k:r[k] for k in ('scene_id','variant_id','episode_seed','initial_observation_sha256','task_complete')}
               for r in report['episodes']],**stats)
    if final:
        from d1_final import skill_evidence, verify_episodes
        verify_episodes(report, req.seed)
        summary['skills']=skill_evidence(directory/'evaluation', report['episodes'])
    if repair or final:
        from c3_d1_repair import AGENT_OPTIONS
        summary.update(dev_worker_overrides=WORKER_OPTIONS,dev_agent_options=AGENT_OPTIONS if repair else {},
            diagnostics=[dict(episode=r['index']+1,scene=r['scene_id'],success=r['task_complete'],
                              decisions=r['steps'],energy_wh=r['energy_wh'],
                              **r['d1_diagnostics']) for r in report['episodes']])
    if h==3:
        steps={(r['index'],i+1) for r in report['episodes'] for i in range(r['steps'])}
        trace=directory/'evaluation/actions.jsonl'
        verified_file(trace,receipt.get('actions_sha256'))
        summary['future']=future_audit(trace,steps)
        if repair:
            future = summary['future']
            ranking = future['ranking']
            warnings = []
            if any(x.get('nonhold_available',0) and not x.get('nonhold',0)
                   for x in future['counts'].values()):
                warnings.append('all_available_continuations_chose_hold')
            if ranking.get('mixed',0) and not ranking.get('interaction_selected',0):
                warnings.append('no_interaction_selected')
            if not summary['latency_under_20ms']:
                warnings.append('latency_target_not_verified')
            if summary['overall']['task_complete'] < 1:
                warnings.append('unfinished_dev_episodes')
            summary['dev_review'] = warnings
    json.dumps(summary,allow_nan=False)
    checked_output(pointer,dict(directory=str(directory),receipt_sha256=file_sha256(directory/'evaluation_receipt.json')))
    return summary,report


def old_training(env,budget,method,work):
    from c3_nsr_evaluation import D1_TRAIN
    if method!=FULL or budget['steps']!=10000:
        return None
    seed=int(env.get('D1_SEED','20261208'))
    candidate=Path(env['C2_ROOT'])/f'd1_{D1_TRAIN[:8]}_s{seed}_b10000'/work.parent.name/FULL
    if candidate==work or ((work/'training.path').exists() and not (work/'reuse.json').exists()):
        return None
    if not (candidate/'training.path').is_file() and not (work/'reuse.json').exists():
        return None
    if not (candidate/'training.complete.json').is_file():
        raise ValueError('旧训练无完成回执，拒绝自动重训')
    return candidate


def execute(method,work,env,budget,check,*,eval_only=False):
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
            checked_output(view,source)
            req=replace(req,worker_spec=view)
    old=old_training(env,budget,method,work) if eval_only and not budget.get('d1_final') else None
    if budget.get('d1_final') and (work/'reuse.json').exists():
        raise ValueError('D1-Final 禁止使用历史训练结果')
    if eval_only and not old and not (work/'training.complete.json').is_file():
        raise ValueError('未找到已完成的 D1 训练，复评模式不会启动训练')
    if method==FULL:
        cfg=(old or work)/'config.json'
        content=config_for(root,budget)
        if old:
            if read(cfg)!=content: raise ValueError('旧权重的训练配置不匹配')
        else:
            checked_output(cfg,content)
        req=replace(req,teacher=ref/'teacher',teacher_pool=ref/'pool.json',full_config=cfg,
                    dev_decoder_units=128,dev_bc_arm='annealed')
    plan=train_plan(req,root,budget)
    if old:
        from c3_nsr_evaluation import D1_TRAIN
        plan=replace(plan,git_sha=D1_TRAIN)
        source=Path((old/'training.path').read_text().strip())
        agent=trained(plan,source,budget)
        receipt=training_receipt(source,agent)
        if read(old/'training.complete.json')!=receipt:
            raise ValueError('旧模型与原始训练证据不一致')
        print('复用已验证的 10k Dev 权重',agent,flush=True)
        if check: return
        checked_output(work/'reuse.json',dict(path=str(old),sha256=file_sha256(old/'training.complete.json')))
        checked_output(work/'training.complete.json',receipt)
        if not (work/'training.path').exists():
            with (work/'training.path').open('x') as f:
                f.write(str(source)+'\n')
    if check:
        verify_run_preconditions(plan)
        print('D1 Dev 预检通过',method,plan.shell_command(),flush=True)
        return
    pointer=work/'training.path'
    completed=work/'training.complete.json'
    if not pointer.exists():
        if eval_only: raise ValueError('复评缺少训练路径')
        if completed.exists() or any(work.glob('*.eval')) or (work/'summary.json').exists():
            raise ValueError('训练路径丢失，已有结果目录拒绝再次训练')
        print('Training',plan.run_dir,flush=True)
        def started(directory):
            with pointer.open('x') as stream:
                stream.write(str(directory)+'\n')
        if run(plan,on_created=started): raise SystemExit('训练失败，请查看 console.log')
        agent=trained(plan,plan.run_dir,budget)
        checked_output(completed,training_receipt(plan.run_dir,agent))
    directory=Path(pointer.read_text().strip())
    if not completed.exists():
        raise SystemExit(f'训练仍在运行或未完成 {directory}，保留原目录，另起训练可设置 D1_TAG')
    agent=trained(plan,directory,budget)
    checked_output(completed,training_receipt(directory,agent))
    training=read(directory/'result.json')
    actual=training['updates']
    progress=dict(updates=actual,update_schedule=budget,update_drift=actual-budget['expected_updates'],
                  training_receipt_sha256=file_sha256(completed))
    if budget.get('d1_final'):
        # trained() already validated every scalar and the asynchronous tail.
        progress['training_audit']=dict(measured_updates=actual,
            final_parameters_finite=training['final_parameters_finite'],
            max_imag_invalid_action_rate=training['max_imag_invalid_action_rate'],
            learner_devices=training['learner_devices'])
    if method==FULL:
        emit(dict(actual_updates=actual,expected_updates=budget['expected_updates'],
                  training_health=health(directory)))
        h3=evaluate(plan,agent,spec,cups,expected,3,work)
        h0=evaluate(plan,agent,spec,cups,expected,0,work)
        summary=h3[0]
        summary.update(learning_health=learning_health(directory),monitor=health(directory),**progress)
        h0[0].update(progress)
        checked_output(completed,training_receipt(directory,agent))
        checked_output(work/'paired.json',paired_report({3:h3,0:h0}))
    else:
        summary,_=evaluate(plan,agent,spec,cups,expected,None,work)
        summary.update(progress)
        checked_output(completed,training_receipt(directory,agent))
    checked_output(work/'summary.json',summary)
    emit(summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','check','run','monitor','bounded','recheck','short','check-short'])
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--method',choices=['both',FULL,GRAPH],default='both')
    a=p.parse_args()
    if a.action in ('short','check-short','recheck'):
        a.method=FULL
        if a.steps!=(2000 if a.action in ('short','check-short') else 10000):
            raise ValueError('short 仅支持 2000 步，recheck 仅支持 10000 步')
    budget=short_schedule() if a.steps==2000 and a.action in ('short','check-short','monitor') else schedule(a.steps)
    if a.steps==10000 and a.action in ('check','run','plan','monitor'):
        budget=final_schedule()
    emit(budget)
    if a.action=='plan': return
    root=repo_root()
    subprocess.run(['git','-C',str(root),'merge-base','--is-ancestor',MAIN,'HEAD'],check=True)
    if budget.get('d1_final'):
        from d1_final import verify_baseline
        verify_baseline(root, MAIN)
    dest=Path(os.environ['D1_DIR'])
    if a.action=='bounded':
        from bc2_review import risk
        work=dest/FULL
        h3=read(work/'paired.json')['h3']
        if h3!=read(work/'summary.json') or h3['steps']!=budget['steps']:
            raise ValueError('风险复评与已验证的 H3 或预算不一致')
        receipt=work/'training.complete.json'
        verified_file(receipt,h3['training_receipt_sha256'])
        train=Path(h3['train'])
        agent=final_agent(train,budget['steps'])
        checked_output(receipt,training_receipt(train,agent))
        return risk(work/'paired.json',work/'risk.json')
    methods=(FULL,GRAPH) if a.method=='both' else (a.method,)
    results={}
    if budget.get('d1_final') and a.action=='run' and len(methods)==2:
        # Do not spend 10k steps before discovering an invalid second arm.
        for method in methods:
            if not (dest/method/'training.path').exists():
                execute(method,dest/method,os.environ,budget,True)
    for method in methods:
        work=dest/method
        if a.action=='monitor':
            pointer=work/'training.path'
            print(method)
            if not pointer.exists(): print('尚未启动'); continue
            print('训练已通过校验' if (work/'training.complete.json').exists() else '尚无训练完成回执',
                  '已有评估摘要' if (work/'summary.json').exists() else '尚无评估摘要')
            path=Path(pointer.read_text().strip())
            print(path)
            emit(health(path) if method==FULL else read(path/'checkpoint_status.json')
                 if (path/'checkpoint_status.json').exists() else '尚无检查点')
            continue
        results[method]=execute(method,work,os.environ,budget,a.action in ('check','check-short'),eval_only=a.action=='recheck')
    if a.action=='run' and len(results)==2:
        result=dict(scope='dev_only',full_minus_graph=comparison(results[FULL],results[GRAPH]),
            lift_v1='missing_verified_historical_run',freeze='pending_review')
        full=results[FULL]
        result.update(cups_success=full['cups']['task_complete'],p95_under_20ms=full['latency_under_20ms'],
            future=full['future'],training_health=full['monitor'],full_report=full['report_sha256'],
            graph_report=results[GRAPH]['report_sha256'],
            updates={m:r['updates'] for m,r in results.items()},
            matched_update_budget=all(r['update_drift']==0 for r in results.values()))
        if os.environ.get('D1_V1_EVAL'):
            v1=historical_v1(Path(os.environ['D1_V1_EVAL']),os.environ['D1_V1_SHA256'],full['cups_id'])
            result.update(lift_v1=v1['checkpoint_agent_sha256'],
                          historical_v1={k:v1[k] for k in ('seed','steps','overall','policy_p95_ms')})
            if (all(v1[k]==full[k] for k in ('seed','steps','protocol'))
                    and identities(full['pairs'])==identities(v1['pairs'])):
                result['full_minus_v1']=comparison(full,v1)
            else:
                result['v1_comparability']='historical_only_protocol_or_initial_state_differs'
        if budget.get('d1_final'):
            from d1_final import review
            result['d1_final']=review(MAIN, read(dest/FULL/'paired.json'), results[GRAPH])
        name='comparison_with_v1.json' if 'historical_v1' in result else 'comparison.json'
        checked_output(dest/name,result)
        emit(result)


if __name__=='__main__':
    main()
