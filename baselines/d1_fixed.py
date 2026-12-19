"""Evaluate frozen D1 policies only. Never train, select checkpoints or overwrite D1."""
from dataclasses import replace
from pathlib import Path
import json
import os
import sys

import d1_dev as d
from d1_final import verify_baseline, verify_episodes, skill_evidence
from d1_inference import SOURCE

SEARCH_REV = '060db3fac735794d304df43ca5171c790b20414c'
ARMS = {'graph_marginal': (d.GRAPH, None), 'search': (d.FULL, 3), 'packed': (d.FULL, 0),
        'graph_sample': (d.GRAPH, None), 'search_packed': (d.FULL, 3)}


def actions(directory, episodes):
    receipt = d.read(directory/'evaluation_receipt.json')
    path = directory/'evaluation/actions.jsonl'
    d.verified_file(path, receipt['actions_sha256'])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [(a['index'], a['decision_step']) for a in rows] != [
            (r['index'], i+1) for r in episodes for i in range(r['steps'])]:
        raise ValueError('动作记录与回合不一致')
    return rows


def diagnostics(report, rows, cups):
    out = d.summarize(report, cups)
    audits = [a['candidate_audit'] for a in rows]
    out['all_hold'] = sum(a['selected_skills'] == ['HOLD']*3 for a in audits)
    out['only_hold_menu'] = sum(r['d1_diagnostics']['execution']['only_hold_steps']
                                for r in report['episodes'])
    out['selected_keep'] = sum('KEEP' in a['selected_skills'] for a in audits)
    out['failures'] = [{k:r.get(k) for k in ('index','variant_id','steps','failure_reason',
        'coverage_fraction','pending_queries','pending_coverage','task_order_rejected')}
        for r in report['episodes'] if not r['task_complete']]
    choices = [a['choice'] for a in audits if 'choice' in a]
    if choices:
        out['hold_mass_mean'] = sum(a['hold_mass'] for a in choices) / len(choices)
        out['hold_top_with_alternative'] = sum(a['top_is_hold'] and a['has_alternative'] for a in choices)
    out['marginal_changes'] = sum(bool((a.get('marginal') or {}).get('changed')) for a in audits)
    out['novelty_positive_steps'] = sum(bool((a.get('search') or {}).get('positive_gains')) for a in audits)
    out['reranked_steps'] = sum(bool((a.get('search') or {}).get('changed')) for a in audits)
    out['per_episode'] = []
    for episode in report['episodes']:
        steps = [a['candidate_audit'] for a in rows if a['index'] == episode['index']]
        searches = [a.get('search') or {} for a in steps]
        out['per_episode'].append(dict(index=episode['index'],variant=episode['variant_id'],
            success=episode['task_complete'], steps=len(steps),
            hold=sum(a['selected_skills'] == ['HOLD']*3 for a in steps),
            only_hold=episode['d1_diagnostics']['execution']['only_hold_steps'],
            search_offered=sum(bool(m.get('offered')) for m in searches),
            search_matched=sum(bool(m.get('matched')) for m in searches),
            search_selected=sum(bool(m.get('selected')) for m in searches),
            search_changed=sum(bool(m.get('changed')) for m in searches)))
    return out


def compare(name, old, new, original, current):
    ids = ('scene_id','variant_id','episode_seed','initial_observation_sha256')
    for a,b in zip(old['episodes'], new['episodes'], strict=True):
        if any(a[k] != b[k] for k in ids):
            raise ValueError('回合或初态改变')
    for key in ('checkpoint_agent_sha256','checkpoint_id','discount_gamma','frozen_sha256','policy_platform'):
        if old[key] != new[key]:
            raise ValueError('复评身份改变 ' + key)
    cfg = dict(new['evaluation_config'])
    probe = cfg.pop('fixed_probe')
    baseline_cfg = dict(old['evaluation_config'])
    if name == 'search_packed':
        # The unmodified 16d3af4 H3 lacks search and cannot be a latency control.
        reference = baseline_cfg.pop('fixed_probe', None)
        if (not reference or reference.get('name') != 'search'
                or reference.get('source') != SOURCE or not reference.get('module_sha256')
                or probe != dict(reference, name=name)):
            raise ValueError('H3 加速必须对照相同推理模块的原始 H3-Search')
    if probe['name'] != name:
        raise ValueError('复评模式不匹配')
    if name == 'graph_sample':
        if cfg['action_selection'] != 'sampled':
            raise ValueError('缺少 Graph 采样标记')
        cfg['action_selection'] = 'greedy'
    if cfg != baseline_cfg:
        raise ValueError('其他评估条件改变')
    return compare_trace(name, old, new, original, current)


def compare_trace(name, old, new, original, current):
    signature = lambda rows: [(a['index'], a['decision_step'], a['plan_slot'],
                              a['candidate_audit']['selected_skills']) for a in rows]
    identical = signature(original) == signature(current)
    if name == 'search_packed':
        for a,b in zip(original,current,strict=True):
            # Check the model choice *before* search and the location of every
            # search override. A coincidentally identical final outcome is insufficient.
            left, right = (r['candidate_audit']['search'] for r in (a,b))
            keys = ('original','changed','fallback','offered','matched','selected','ambiguous')
            if (not left or not right or any(left.get(k)!=right.get(k) for k in keys)
                    or set(left.get('positive_gains',{})) != set(right.get('positive_gains',{}))):
                raise ValueError(f"H3 搜索改选不一致，回合 {a['index']+1} 第 {a['decision_step']} 步")
    if name in ('packed', 'search_packed'):
        metrics = ('steps','task_complete','coverage_fraction','minimum_floor_coverage_fraction',
                   'return_','discounted_return','energy_wh','collision_count','failure_reason')
        if not identical or any(a[k] != b[k] for a,b in zip(old['episodes'],new['episodes'])
                                 for k in metrics):
            raise ValueError(f'{name} 加速前后动作或任务指标变化，不接受延迟对比')
    return dict(actions_identical=identical, changed_outcomes=[
        dict(index=a['index'],before=a['task_complete'],after=b['task_complete'])
        for a,b in zip(old['episodes'],new['episodes']) if a['task_complete']!=b['task_complete']])


def search_reference(source, seed, old, original):
    """Read the completed H3-Search result with its original report and action hashes."""
    fixed = source.parents[1]/f'd1_{SEARCH_REV[:8]}_s{seed}_b10000'/source.name/'fixed'
    pointer = d.read(fixed/'search.eval')
    directory = Path(pointer['directory'])
    receipt_path = directory/'evaluation_receipt.json'
    d.verified_file(receipt_path, pointer['receipt_sha256'])
    receipt = d.read(receipt_path)
    path = directory/'evaluation/report.json'
    d.verified_file(path, receipt['report_sha256'])
    report = d.read(path)
    verify_episodes(report, seed)
    if (report['code_commit'] != SEARCH_REV
            or report['checkpoint']['config_sha256'] != old['checkpoint']['config_sha256']
            or report['checkpoint']['source_run'] != old['checkpoint']['source_run']
            or report['evaluation_config'].get('dev_settings',{}).get('plan_horizon') != 3):
        raise ValueError('H3-Search 参照版本、配置或权重来源不一致')
    ref = report['evaluation_config']['fixed_probe']
    if ref['source'] != SOURCE:
        raise ValueError('H3-Search 参照训练版本不一致')
    d.verified_file(Path(__file__).with_name('d1_inference.py'), ref['module_sha256'])
    rows = actions(directory, report['episodes'])
    compare('search',old,report,original,rows)
    return report,rows,dict(eval_sha=SEARCH_REV, evaluation=str(directory),
                            report_sha256=receipt['report_sha256'])


def latency_comparison(before, after):
    n = before['timed_decisions']
    if n < 20 or n != after['timed_decisions']:
        raise ValueError('配对计时样本不足或数量不一致')
    a,b = before['policy_p95_ms'],after['policy_p95_ms']
    return dict(timed_decisions=n, before_p95_ms=a, after_p95_ms=b, saved_ms=a-b,
                reduction_pct=100*(a-b)/a, under_20ms=b<20)


def prepare(name, source, seed, data, spec, cups, *, training_sha=None):
    if training_sha:
        from inference_profiles import PROFILES
        method,h = PROFILES[name].method, PROFILES[name].horizon
    else:
        method,h = ARMS[name]
    revision = training_sha or SOURCE
    base = source/method
    ref = d.read(base/'summary.json') if h is None else d.read(base/'paired.json')[f'h{h}']
    if (ref['train_sha'],ref['eval_sha'],ref['method'],ref['seed'],ref['steps'],ref['eval_horizon'],
            ref['frozen_sha256'],ref['cups_id']) != (revision,revision,method,seed,10000,h,d.FROZEN,cups):
        raise ValueError('原始记录不属于指定 D1 实验')
    train, directory = Path(ref['train']), Path(ref['evaluation'])
    receipt = base/'training.complete.json'
    d.verified_file(receipt, ref['training_receipt_sha256'])
    d.verified_file(directory/'evaluation/report.json', ref['report_sha256'])
    old = d.read(directory/'evaluation/report.json')
    verify_episodes(old, seed)
    if (old['frozen_sha256'] != d.FROZEN or old['policy_platform'] != 'cuda'
            or old['evaluation_config'].get('worker_spec_sha256') != d.file_sha256(spec)
            or old['code_commit'] != revision or old['action_selection'] != 'greedy'
            or old['checkpoint_agent_sha256'] != ref['checkpoint_agent_sha256']
            or old['checkpoint']['source_run'] != str(train)):
        raise ValueError('原始评估与训练路径不匹配')
    if Path(old['checkpoint_id']).name != old['checkpoint_id'] or old['checkpoint_id'] in ('', '.', '..'):
        raise ValueError('无效的检查点名称')
    ckpt = train/'ckpt'/old['checkpoint_id']/'agent.pkl'
    if (not (ckpt.parent/'done').is_file() or ckpt.parent.name != (train/'ckpt/latest').read_text().strip()
            or d.training_receipt(train,ckpt) != d.read(receipt)):
        raise ValueError('原训练或模型已更改')
    config = d.verified_file(train/'config.yaml',old['checkpoint']['config_sha256'])
    digest = d.verified_file(ckpt,ref['checkpoint_agent_sha256'])
    req = d.ExperimentRequest(method=method,stage='eval',seed=seed,steps=10000,
        worker_spec=Path(os.environ['DEV_TRAIN_SPEC']),eval_spec=spec,holdout=data,
        worker_python=Path(os.environ.get('WORKER_PYTHON',d.DEFAULT_WORKER_PYTHON)),
        learner_python=Path(sys.executable),checkpoint=ckpt,checkpoint_sha256=digest,dev_horizon=h)
    plan = d.build_plan(req,d.repo_root())
    cmd = list(plan.command)
    if name in ('graph_sample','h0_sample'):
        cmd[cmd.index('--action-selection')+1] = 'sampled'
    if h is not None:
        cmd.append('--dev-d1-repair')
    if training_sha:
        cmd.extend(['--dev-d1-final','--policy-profile',name])
    else:
        cmd.extend(['--dev-fixed-policy',name])
    cmd.extend(['--checkpoint-sha256',digest,'--config-sha256',config])
    return replace(plan,command=tuple(cmd)),old,actions(directory,old['episodes'])


def main():
    root = d.repo_root()
    verify_baseline(root,SOURCE)
    env = os.environ
    seed = int(env['D1_SEED'])
    source = Path(env['C2_ROOT'])/f'd1_{SOURCE[:8]}_s{seed}_b10000'/env.get('D1_TAG','final')
    dest = Path(env['D1_DIR'])/'fixed'
    data,spec = (Path(env[k]).resolve() for k in ('DEV_DATA','DEV_EVAL_SPEC'))
    cups = env['CUPS_ID'].strip()
    if d.check_dev(data,spec,cups) != d.FROZEN:
        raise ValueError('只接受原始 Dev 数据')
    wanted = env.get('D1_PROBE','all')
    if wanted not in (*ARMS, 'all') or sys.argv[1] not in ('audit', 'probe'):
        raise ValueError('无效的固定权重复评请求')
    names = ('graph_marginal','search','packed') if wanted == 'all' else (wanted,)
    for name in names:
        plan,old,original = prepare(name,source,seed,data,spec,cups)
        if name == 'search_packed':
            old,original,reference = search_reference(source,seed,old,original)
        before = diagnostics(old,original,cups)
        d.emit(dict(probe=name,before=before))
        if sys.argv[1] == 'audit':
            continue
        dest.mkdir(parents=True,exist_ok=True)
        pointer = dest/(name+'.eval')
        if pointer.exists():
            ref = d.read(pointer)
            directory = Path(ref['directory'])
            d.verified_file(directory/'evaluation_receipt.json', ref['receipt_sha256'])
        else:
            directory = plan.run_dir
            if d.run(plan):
                raise SystemExit('复评失败，保留原训练和已完成评估')
        d.verify_plan(plan,directory)
        receipt = d.read(directory/'evaluation_receipt.json')
        d.verified_file(directory/'run_manifest.json', receipt['manifest_sha256'])
        d.verified_file(directory/'evaluation/report.json',receipt['report_sha256'])
        new = d.read(directory/'evaluation/report.json')
        if new['code_commit'] != plan.git_sha:
            raise ValueError('评估代码不匹配')
        verify_episodes(new,seed)
        skill_evidence(directory/'evaluation',new['episodes'])
        current = actions(directory,new['episodes'])
        paired = compare(name,old,new,original,current)
        after = diagnostics(new,current,cups)
        if name in ('search','search_packed'):
            after['future'] = d.future_audit(directory/'evaluation/actions.jsonl',
                {(r['index'],i+1) for r in new['episodes'] for i in range(r['steps'])})
        result = dict(scope='dev_fixed_probe',probe=name,source=SOURCE,eval_sha=plan.git_sha,
                      before=before,after=after,paired=paired,report_sha256=receipt['report_sha256'],
                      evaluation=str(directory))
        if name == 'search_packed':
            result.update(reference=reference, latency=latency_comparison(before,after))
        d.checked_output(dest/(name+'.json'),result)
        d.checked_output(pointer,dict(directory=str(directory),
                                     receipt_sha256=d.file_sha256(directory/'evaluation_receipt.json')))
        d.emit(result)


if __name__ == '__main__':
    main()
