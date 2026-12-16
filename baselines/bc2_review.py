"""Read old Dev reports or isolate the last H3 risk term on a fixed checkpoint."""
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from bc2_dev import FROZEN
from c2_ready import check_dev, decision_budget, final_agent, summarize
from formal_protocol import file_sha256, verified_file
from policy_adapter import ExperimentRequest, build_plan, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run
from study import read, write_once

KEYS = ('scene_id','variant_id','episode_seed','initial_observation_sha256')


def identities(rows, n=4):
    return [tuple(r[k] for k in KEYS[:n]) for r in rows]


def audit(root):
    reference = read(root/'fusion_637f31be/first/paired.json')
    for path in sorted(root.glob('*/*/paired.json')):
        pair = read(path)
        if 'pairs' not in pair or 'h3' not in pair:
            continue
        print(path, '与融合版逐回合初态一致',identities(pair['pairs'])==identities(reference['pairs']))
        for arm in ('h0','h3'):
            summary = pair[arm]
            budget = summary.get('decision_budget')
            report_path = Path(summary['evaluation'])/'evaluation/report.json'
            if not budget and report_path.is_file():
                budget = decision_budget(read(report_path)['episodes'])
            print(arm,summary['overall'],budget,pair['interaction_stages'][arm[-1]])
    directory = Path(os.environ.get('M1_DIR',root.parent/'eval/m1_paired_sampled_20261210_160036'))
    found = 0
    for path in sorted(directory.rglob('report.json')):
        report = read(path)
        if report.get('schema')!='c3_frozen_closedloop_report' or report.get('action_selection')!='sampled':
            continue
        rows = report['episodes']
        if not rows:
            continue
        found += 1
        steps = sum(r['steps'] for r in rows)
        collisions = sum(r['collision_count'] for r in rows)
        print(path,decision_budget(rows),dict(episodes=len(rows),success=sum(r['task_complete'] for r in rows)/len(rows),
            steps=steps/len(rows),collisions=collisions/len(rows),collisions_per_decision=collisions/max(steps,1),
            frozen_match=report['frozen_sha256']==reference['h3']['frozen_sha256']))
        for n,label in enumerate(('场景','场景和任务','含种子','含初态哈希'),1):
            print(label,'逐条同序一致',identities(rows,n)==identities(reference['pairs'],n),
                  '忽略顺序一致',Counter(identities(rows,n))==Counter(identities(reference['pairs'],n)))
        for row in rows:
            print(row['scene_id'],row['variant_id'],row['episode_seed'],row['steps'],row['collision_count'])
    if not found:
        print('未找到 M1 sampled 原始 report.json，不能推断任务相同。可用 M1_DIR 指定原报告目录。')


def validate_arm(report, pair, mode):
    expected = pair['h3']
    settings = dict(plan_horizon=3,rerank_enabled=True,plan_tau=.5)
    dev = dict(report['evaluation_config']['dev_settings'])
    if (dev.pop('final_risk_mode','log')!=mode or dev!=settings
            or report['checkpoint_agent_sha256']!=expected['checkpoint_agent_sha256']
            or report['frozen_sha256']!=FROZEN or report['action_selection']!='greedy'
            or len(report['episodes'])!=10 or identities(report['episodes'])!=identities(pair['pairs'])):
        raise ValueError('风险复评配置、检查点、任务或初态变化')
    cfg = dict(report['evaluation_config'],dev_settings=settings)
    return (cfg,report['policy_platform'],report['discount_gamma'],report['code_commit'],
            report['policy_impl_sha256'])


def risk(source, output):
    cached = read(output) if output.exists() else None
    source_digest = file_sha256(source)
    if cached is not None and cached.get('source_sha256')!=source_digest:
        raise ValueError('现有风险复评与输入配对报告不符')
    pair = read(source)
    h3 = pair['h3']
    spec = Path(os.environ['DEV_EVAL_SPEC']).resolve()
    data = Path(os.environ['DEV_DATA']).resolve()
    cups = os.environ['CUPS_ID'].strip()
    if (pair['scope']!='dev_smoke' or h3['eval_horizon']!=3 or h3['seed']!=int(os.environ.get('D1_SEED','20261208'))
            or h3['cups_id']!=cups or h3['frozen_sha256']!=FROZEN or check_dev(data,spec,cups)!=FROZEN):
        raise ValueError('需要原始 Dev 配对结果和相同冻结数据')
    train = Path(h3['train'])
    steps = h3.get('steps',2000)
    if steps!=2000 and not 10000<=steps<=20000:
        raise ValueError('未知复评预算')
    checkpoint = final_agent(train,steps)
    if file_sha256(checkpoint)!=h3['checkpoint_agent_sha256']:
        raise ValueError('训练目录中的检查点已经变化')
    req = ExperimentRequest(method='lift_nsr', stage='eval',dev_horizon=3,seed=h3['seed'],steps=steps,
        worker_spec=Path(os.environ['DEV_TRAIN_SPEC']),learner_python=Path(sys.executable),
        worker_python=Path(os.environ.get('WORKER_PYTHON',DEFAULT_WORKER_PYTHON)),
        eval_spec=spec,holdout=data,checkpoint=checkpoint,checkpoint_sha256=h3['checkpoint_agent_sha256'])
    result = dict(source=str(source),source_sha256=source_digest,
                  checkpoint_agent_sha256=req.checkpoint_sha256,scope='dev_smoke')
    arms = {}
    for mode in ('log','bounded'):
        plan = build_plan(req,repo_root())
        if cached is not None:
            directory = Path(cached[mode]['evaluation'])
        elif mode=='log' and h3['eval_sha']==plan.git_sha:
            directory = Path(h3['evaluation'])
        else:
            if mode=='bounded':
                plan = replace(plan,command=(*plan.command,'--dev-final-risk',mode))
            directory = plan.run_dir
            print('仅评估 H3',mode,directory,flush=True)
            if run(plan):
                raise SystemExit('风险复评失败')
        receipt = read(directory/'evaluation_receipt.json')
        verified_file(directory/'run_manifest.json',receipt['manifest_sha256'])
        digest = verified_file(directory/'evaluation/report.json',receipt['report_sha256'])
        if mode=='log' and h3['eval_sha']==plan.git_sha and digest!=h3.get('report_sha256',digest):
            raise ValueError('H3 原始报告已改变')
        report = read(directory/'evaluation/report.json')
        if report['code_commit']!=plan.git_sha:
            raise ValueError('风险复评代码版本不符')
        protocol = validate_arm(report,pair,mode)
        if mode=='log':
            baseline = protocol
        elif baseline!=protocol:
            raise ValueError('复评代码或其他配置变化')
        arms[mode] = report['episodes']
        counts = {}
        for row in arms[mode]:
            for stage,items in row['interaction_stages'].items():
                counts.setdefault(stage,Counter()).update(items)
        result[mode] = dict(evaluation=str(directory),report_sha256=digest,interactions=counts,**summarize(report,cups))
    result['changes'] = [dict(index=i,scene=a['scene_id'],task=a['variant_id'],
        before=a['task_complete'],after=b['task_complete'],collision_delta=b['collision_count']-a['collision_count'],
        return_delta=b['return_']-a['return_']) for i,(a,b) in enumerate(zip(arms['log'],arms['bounded']),1)]
    if cached is None:
        write_once(output,result)
    elif cached!=result:
        raise ValueError('已有风险复评与重新计算的结果不符')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    if sys.argv[1]=='audit':
        audit(Path(os.environ['C2_ROOT']))
    elif sys.argv[1]=='bounded':
        risk(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('expected audit or bounded')
