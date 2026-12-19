"""D1 freeze candidate. Only re-evaluate completed Dev checkpoints. No training or unlock."""
from dataclasses import replace
import os
from pathlib import Path
import re
import subprocess
import sys

import d1_dev as d
import d1_fixed as fixed
from d1_final import arm_summary, paired_effect, verify_episodes, skill_evidence
from inference_profiles import PROFILES, verify_training_source


def schedule(repeats, sampled):
    if not 1 <= repeats <= 10:
        raise ValueError('D1_REPEATS 需要 1–10 次独立复评')
    jobs = [('search', 1), ('graph_sample', 1)]
    for i in range(1, repeats+1):
        pair = ('search_packed', 'packed')
        jobs.extend((key, i) for key in (pair if i % 2 else reversed(pair)))
    if sampled:
        jobs.append(('h0_sample', 1))
    return jobs


def training_evidence(plan, revision):
    req = plan.request
    run = req.checkpoint.parents[2]
    manifest = d.read(run/'run_manifest.json')
    result = d.read(run/'result.json')
    train = manifest['request']
    command = manifest['command']
    if ((manifest['git_sha'], manifest['method'], manifest['suite'], manifest['phase'],
         train['stage'], train['steps'], train['seed']) !=
            (revision, req.method, 'dev', 'smoke', 'train', 10000, req.seed)
            or '--dev-d1-final' not in command or '--compute-dtype' not in command
            or command[command.index('--compute-dtype')+1] != 'float32'
            or result['steps'] != 10000 or not result['trained']
            or result['updates'] != result['new_updates'] or result['new_steps'] != 10000
            or result.get('d1_final_metrics_aligned') is not True
            or result.get('final_parameters_finite') is not True
            or result['max_imag_invalid_action_rate'] != 0
            or not result['learner_devices'] or any(x['platform'] != 'gpu' for x in result['learner_devices'])
            or result['teacher_bc']['enabled'] != (req.method == d.FULL)):
        raise ValueError('训练来源、精度、参数或预算不匹配')
    health = d.health(run, completed=result)
    return dict(train=str(run), train_sha=revision, checkpoint_sha256=req.checkpoint_sha256,
                compute_dtype='float32', updates=result['updates'], final_parameters_finite=True,
                scheduled=d.final_schedule()['expected_updates'], learner_devices=result['learner_devices'],
                max_imag_invalid_action_rate=result['max_imag_invalid_action_rate'],
                training_receipt=d.training_receipt(run,req.checkpoint), monitor=health)


def validate_report(name, revision, plan, old, new):
    expected = PROFILES[name]
    verify_episodes(new, plan.request.seed)
    expected_dev = None if expected.horizon is None else dict(plan_horizon=expected.horizon,
        rerank_enabled=bool(expected.horizon),plan_tau=.5)
    if (new['evaluation_config'].get('dev_settings') != expected_dev
            or new['code_commit'] != plan.git_sha or new['method'] != 'actor' or new.get('independence')
            or new['action_selection'] != expected.selection or new.get('nsr_stress')
            or d.identities(old['episodes']) != d.identities(new['episodes'])):
        raise ValueError('评估代码、初态或决策方式不一致')
    for k in ('checkpoint_agent_sha256','checkpoint_id','discount_gamma','frozen_sha256','policy_platform'):
        if new[k] != old[k]:
            raise ValueError('复评身份改变 '+k)
    for k in ('config_sha256','source_run'):
        if new['checkpoint'][k] != old['checkpoint'][k]:
            raise ValueError('模型来源改变 '+k)
    cfg = dict(new['evaluation_config'])
    profile = cfg.pop('inference_profile')
    if (profile != dict(name=name, source=revision,
                        module_sha256=d.file_sha256(Path(__file__).with_name('d1_inference.py')))
            or cfg != dict(old['evaluation_config'], action_selection=expected.selection)):
        raise ValueError('评估配置或推理实现改变')
    if old['discount_gamma'] != d.EVALUATION_GAMMA or cfg['max_segments'] != 64:
        raise ValueError('折扣或回合上限不符')


def evidence(directory, report, rows, cups, horizon):
    episodes = report['episodes']
    stats = fixed.diagnostics(report,rows,cups)
    diagnostics = [dict(episode=r['index']+1, scene=r['scene_id'], success=r['task_complete'],
                        decisions=r['steps'], energy_wh=r['energy_wh'], **r['d1_diagnostics']) for r in episodes]
    skills = skill_evidence(directory/'evaluation',episodes)
    summary = arm_summary(dict(**stats, pairs=episodes, diagnostics=diagnostics, skills=skills,
        latency_under_20ms=stats['timed_decisions'] >= 20 and stats['policy_p95_ms'] < 20, cups_id=cups))
    summary.update(stats)
    summary['per_scene_costs'] = {}
    for r,detail in zip(episodes,summary['per_episode'],strict=True):
        execution = r['d1_diagnostics']['execution']
        detail.update(scene=r['scene_id'], contacts=r['collision_count'], energy_wh=r['energy_wh'],
                      pending_queries=len(r.get('pending_queries') or []),
                      physical={k:execution.get(k,0) for k in ('progress_stops','blocked','stalled_idle_ticks',
                                                               'replanned','replanned_completed','boarding_contacts')})
        scene = summary['per_scene_costs'].setdefault(r['scene_id'],
            dict(episodes=0, decisions=0, contacts=0, energy_wh=0., hold=0))
        scene['episodes'] += 1
        scene['decisions'] += r['steps']
        scene['contacts'] += r['collision_count']
        scene['energy_wh'] += r['energy_wh']
        scene['hold'] += stats['per_episode'][r['index']]['hold']
    if horizon == 3:
        summary['future'] = d.future_audit(directory/'evaluation/actions.jsonl',
            {(r['index'],i+1) for r in episodes for i in range(r['steps'])})
    return summary


def evaluate(dest, name, number, job, revision, cups, *, read_only=False):
    plan, old, original = job
    key = f'{name}_{number:02d}'
    pointer = dest/(key+'.eval')
    # A fresh process and output directory for every repetition. Resume only the
    # exact indexed job. A second pointer to one run is rejected in aggregate().
    if pointer.exists():
        cached = d.read(pointer)
        directory = Path(cached['directory'])
        d.verified_file(directory/'evaluation_receipt.json',cached['receipt_sha256'])
    else:
        if read_only:
            raise ValueError('缺少已完成阶段 '+key)
        if plan.request.stage != 'eval' or plan.request.suite != 'dev' or plan.formal_binding:
            raise ValueError('复评禁止训练或访问正式数据')
        print('Dev', key, plan.run_dir, flush=True)
        if d.run(plan):
            raise SystemExit('复评中止，使用相同标签重跑可续接已完成的阶段')
        directory = plan.run_dir
    d.verify_plan(plan,directory)
    receipt = d.read(directory/'evaluation_receipt.json')
    d.verified_file(directory/'run_manifest.json', receipt['manifest_sha256'])
    d.verified_file(directory/'evaluation/report.json', receipt['report_sha256'])
    report = d.read(directory/'evaluation/report.json')
    validate_report(name,revision,plan,old,report)
    rows = fixed.actions(directory,report['episodes'])
    summary = evidence(directory,report,rows,cups,PROFILES[name].horizon)
    summary.update(evaluation=str(directory),report_sha256=receipt['report_sha256'],
                   receipt_sha256=d.file_sha256(directory/'evaluation_receipt.json'),
                   profile=name, repetition=number)
    if name == 'packed':
        fixed.compare_trace('packed',old,report,original,rows)
    d.checked_output(dest/(key+'.json'),summary)
    d.checked_output(pointer,dict(directory=str(directory),receipt_sha256=summary['receipt_sha256']))
    print(key, summary['overall'], 'P95',summary['policy_p95_ms'],flush=True)
    return summary, report, rows


def aggregate(results, jobs, training):
    if list(results) != jobs:
        raise ValueError('缺少预注册复评或顺序改变')
    paths = [Path(s['evaluation']).resolve() for s,_,_ in results.values()]
    if len(set(paths)) != len(paths):
        raise ValueError('计时重复使用同一评估目录')
    arms = {k: r[0] for (k,i),r in results.items() if i == 1}
    common = d.identities(results['search',1][1]['episodes'])
    timings = {}
    for (name,number),(summary,report,rows) in results.items():
        if d.identities(report['episodes']) != common:
            raise ValueError('不同方法的初态不同')
        if name in ('search_packed','packed'):
            control = 'search' if name == 'search_packed' else 'packed'
            before, ref, actions = results[control,1]
            fixed.compare_trace(name,ref,report,actions,rows)
            if before['timed_decisions'] != summary['timed_decisions']:
                raise ValueError('配对计时数量改变')
        timings.setdefault(name,[]).append(dict(trial=number, p95_ms=summary['policy_p95_ms'],
            timed=summary['timed_decisions'],evaluation=summary['evaluation'],
            report_sha256=summary['report_sha256'],receipt_sha256=summary['receipt_sha256']))
    h3 = arms['search_packed']
    fallback = training[d.FULL]['monitor']['fallback_full_run']
    checks = {k:h3[k] for k in ('elevator_complete_with_transition','successful_episode_with_open',
                                'cups_complete_in_order')}
    checks.update(more_completions=h3['overall']['task_complete'] > arms['graph_sample']['overall']['task_complete'],
                  all_dev_complete=h3['overall']['task_complete']==1,
                  updates_on_schedule=all(t['updates']==t['scheduled'] for t in training.values()),
                  fallback_measured_zero=fallback['measured']==fallback['expected']==training[d.FULL]['updates']
                      and fallback['peak']==0, online_no_fallback=not h3['future']['fallback'])
    for k in ('search_packed','packed'):
        checks[k+'_p95_under_20ms'] = all(r['timed'] >= 20 and r['p95_ms'] < 20 for r in timings[k])
        checks[k+'_three_repeats'] = len(timings[k]) >= 3
    return dict(arms=arms, checks=checks, review_items=[k for k,v in checks.items() if not v],
        timings=timings, actions_identical_to_search=True, h0_identical_to_original=True,
        h3_minus_graph=paired_effect(h3,arms['graph_sample']),
        h3_minus_h0=paired_effect(h3,arms['packed']),
        latency_vs_search=fixed.latency_comparison(arms['search'],h3))


def historical(cups, env):
    directory, digest = env.get('D1_V1_EVAL'), env.get('D1_V1_SHA256')
    if bool(directory) != bool(digest):
        raise ValueError('历史 LIFT v1 必须同时提供评估路径和权重摘要')
    if not directory:
        return dict(status='missing_verified_historical_run')
    result = d.historical_v1(Path(directory),digest,cups)
    return dict(status='historical_only',directory=directory,**{k:result[k] for k in
        ('seed','steps','overall','policy_p95_ms','checkpoint_agent_sha256')})


def find_v1():
    # Do not recurse into any formal/holdout tree. Only list explicitly named Dev runs.
    from policy_adapter import DEFAULT_OUTPUT_ROOT
    found = []
    for path in Path(DEFAULT_OUTPUT_ROOT).joinpath('smoke').glob('*lift_v1*dev*/run_manifest.json'):
        if path.is_symlink() or path.parent.is_symlink():
            continue
        r = d.read(path)
        if (r.get('method'),r.get('phase'),r.get('suite'),r.get('request',{}).get('stage')) == (
                'lift_v1','smoke','dev','eval'):
            found.append(dict(directory=str(path.parent), checkpoint=r['request'].get('checkpoint'),
                              declared_sha256=r['request'].get('checkpoint_sha256')))
    d.emit(dict(unverified_v1_candidates=found))


def markdown(report):
    lines = ['# D1 冻结候选复评', '', '仅限 Dev，待负责人审核。首轮报告任务结果，所有计时轮次均列出。',
        '', f"训练 `{report['training_sha']}`，评估 `{report['eval_sha']}`。", '',
        '| 方法 | 完成 | 平均覆盖 | 平均回报 | 平均碰撞 | 平均能耗 Wh | 平均决策 | 各轮 P95 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for k,arm in {**report['original'],**report['arms']}.items():
        a = arm['overall']
        times = report['timings'].get(k,[dict(p95_ms=arm['policy_p95_ms'])])
        t = ' / '.join(f"{x['p95_ms']:.2f}" for x in times)
        lines.append(f"| {k} | {a['task_complete']:.0%} | {a['coverage_fraction']:.2%} | "
                     f"{a['return_']:.3f} | {a['collision_count']:.1f} | {a['energy_wh']:.3f} | {a['steps']:.1f} | {t} |")
    lines.extend(['','H3 与 H0 的差异包含搜索收益。打包加速只与相同搜索策略比较。重复计时不增加独立样本量。',
                  '', '## 检查结果',''])
    lines.extend(f"- {k} {'通过' if v else '待复核'}" for k,v in report['checks'].items())
    lines.extend(['','## H3 分场景成本','','| 场景 | 回合 | 总决策 | 总碰撞 | 总能耗 Wh | 全员等待 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for scene, costs in report['arms']['search_packed']['per_scene_costs'].items():
        lines.append(f"| {scene} | {costs['episodes']} | {costs['decisions']} | "
                     f"{costs['contacts']} | {costs['energy_wh']:.3f} | {costs['hold']} |")
    lines.extend(['','## 训练和技能回执',''])
    for name,t in report['training'].items():
        lines.append(f"- {name} 使用 {t['compute_dtype']}，记录 {t['updates']} 次更新，"
                     f"计划 {t['scheduled']} 次，最大非法想象动作率 {t['max_imag_invalid_action_rate']:.4f}。")
    h3 = report['arms']['search_packed']
    lines.append(f"- H3 已完成交互 {h3['verified_skill_completions']}，搜索改选 {h3['reranked_steps']} 次。")
    for key in ('h3_minus_h0','h3_minus_graph'):
        pair = report[key]
        lines.append(f"- {key} 配对胜、负、平分别为 {pair['wins']}、{pair['losses']}、{pair['ties']}。")
    lines.extend(['', '历史 LIFT v1 记录为 '+report['lift_v1']['status']+'。',
                  '', '请人工复核碰撞、能耗、基线协议和训练与评估版本差异。此报告不签发冻结标签。'])
    if report['lift_v1']['status']=='historical_only':
        v1 = report['lift_v1']
        lines.append(f"旧版仅作历史参考，训练 {v1['steps']} 步，成功率 {v1['overall']['task_complete']:.1%}，"
                     f"平均回报 {v1['overall']['return_']:.3f}。")
    return '\n'.join(lines)+'\n'


def main(mode):
    if mode == 'find-v1':
        return find_v1()
    env = os.environ
    root, revision = d.repo_root(), env.get('D1_SOURCE_SHA',fixed.SOURCE)
    head = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    verify_training_source(root,revision,head)
    seed = int(env['D1_SEED'])
    source_tag = env.get('D1_SOURCE_TAG','final')
    if not re.fullmatch('[a-zA-Z0-9_-]+',source_tag):
        raise ValueError('训练标签不合法')
    source = Path(env['C2_ROOT'])/f'd1_{revision[:8]}_s{seed}_b10000'/source_tag
    dest = Path(env['D1_DIR'])/'candidate'
    data,spec = [Path(env[k]).resolve() for k in ('DEV_DATA','DEV_EVAL_SPEC')]
    cups = env['CUPS_ID'].strip()
    if d.check_dev(data,spec,cups) != d.FROZEN:
        raise ValueError('只允许原始 Dev')
    if env.get('D1_H0_SAMPLE','0') not in ('0','1'):
        raise ValueError('D1_H0_SAMPLE 仅接受 0 或 1')
    jobs = schedule(int(env.get('D1_REPEATS','3')),env.get('D1_H0_SAMPLE','0')=='1')
    history = historical(cups,env)
    training, original, plans = {}, {}, {}
    for name in dict.fromkeys(n for n,_ in jobs):
        plan, old, rows = fixed.prepare(name,source,seed,data,spec,cups,training_sha=revision)
        if plan.git_sha != head:
            raise ValueError('评估提交变化')
        plans[name] = plan,old,rows
        if plan.request.method not in training:
            training[plan.request.method] = training_evidence(plan,revision)
        elif plan.request.checkpoint_sha256 != training[plan.request.method]['checkpoint_sha256']:
            raise ValueError('H0/H3 的权重不同')
        if name in ('search','packed','graph_sample'):
            key = {'search':'h3_original','packed':'h0_original','graph_sample':'graph_greedy'}[name]
            base = source/plan.request.method
            ref = (d.read(base/'summary.json') if name=='graph_sample'
                   else d.read(base/'paired.json')[f'h{plan.request.dev_horizon}'])
            original[key] = dict(**fixed.diagnostics(old,rows,cups),
                                 report_sha256=ref['report_sha256'], evaluation=ref['evaluation'])
        if mode == 'candidate-check':
            d.verify_run_preconditions(plan)
    setup = dict(scope='dev_freeze_candidate',freeze='pending_review',training_sha=revision,
        eval_sha=head,seed=seed,steps=10000,source=str(source),frozen_sha256=d.FROZEN,
        jobs=jobs,training=training,original=original)
    dest.mkdir(parents=True,exist_ok=True)
    d.checked_output(dest/'plan.json',setup)
    # The draft has no release hashes or suite paths. Never create a signed
    # protocol, select a seed or consume a claim as part of a Dev evaluation.
    from study import D1_PROFILES, study_methods, matrix
    draft = dict(inference_profiles=D1_PROFILES, training_seeds=['seed_1','seed_2','seed_3'],
                 budgets=[2000,5000,10000])
    d.checked_output(dest/'study_draft.json',dict(**draft, scope='unapproved_design_only',
        proposed_training=list(matrix(draft,study_methods(draft))),
        proposed_main=['priority','ppo','mappo_bc','dreamerv3_graph','lift_nsr'],
        proposed_ablation=['nsr','m2_blackbox','no_feas'],
        pending=['confirm three seeds and final budget','verify historical LIFT v1 separately',
                 'confirm MAPPO vs MAPPO+BC','sign executor, teacher and protocol','freeze and opening approval'],
        full_config_10k=d.config_for(root,d.final_schedule()),bc_scale_10k=d.final_schedule()['bc_scale']))
    if mode == 'candidate-check':
        d.emit(dict(jobs=jobs, train_sha=revision, eval_sha=head, historical=history, output=str(dest)))
        return
    results = {}
    for name,number in jobs:
        # Build fresh timestamped output paths, including --output and NSR binding.
        base,old,rows = plans[name]
        run_id = base.run_id+f'_{name}_{number:02d}'
        directory = base.run_dir.with_name(run_id)
        if directory.exists() and not (dest/f'{name}_{number:02d}.eval').exists():
            raise ValueError('该秒的运行目录已占用，请稍后续跑')
        plan = replace(base,run_id=run_id,run_dir=directory,
                       command=tuple(x.replace(str(base.run_dir),str(directory)) for x in base.command))
        results[name,number] = evaluate(dest,name,number,(plan,old,rows),revision,cups,
                                        read_only=mode=='candidate-report')
    result = dict(**setup,**aggregate(results,jobs,training),lift_v1=history)
    if history['status']=='missing_verified_historical_run':
        result['review_items'].append('missing_verified_historical_run')
    stem = 'review_with_v1' if 'directory' in history else 'review'
    d.checked_output(dest/(stem+'.json'), result)
    path = dest/(stem+'.md')
    body = markdown(result)
    if not path.exists():
        with path.open('x',encoding='utf-8') as stream:
            stream.write(body)
    elif path.read_text(encoding='utf-8') != body:
        raise ValueError('已存在不同的汇总文件')
    d.emit(dict(report=str(path), checks=result['checks'],review_items=result['review_items'],
                freeze=result['freeze']))


if __name__ == '__main__':
    if sys.argv[1] not in ('candidate-check','candidate','candidate-report','find-v1'):
        raise SystemExit('unknown D1 candidate action')
    main(sys.argv[1])
