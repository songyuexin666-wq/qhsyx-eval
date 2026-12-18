"""One H3 evaluation only. Compare to the original verified e0fe616 H3 report."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from c2_ready import check_dev, final_agent, summarize
from c3_nsr_evaluation import D1_DATA, LIFT_TRAIN, LIFT_AGENT
from formal_protocol import verified_file, file_sha256
from policy_adapter import ExperimentRequest, build_plan, DEFAULT_OUTPUT_ROOT, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run
from study import read, write_once

CONTROL = '3d900d88b688704c3d21047a1ebec9713821548b82f04fbaf2d2916c4f47ecd4'
PREFIX = 'yuexin_smoke_lift_nsr_dev_s20261208_b2000_e0fe616_20261218_'
CUPS = 'WYY7iVyf5p8:pick_place_cup'


def compare(a,b):
    for key in ('checkpoint_id','checkpoint_agent_sha256','frozen_sha256','policy_impl_sha256',
                'action_selection','policy_platform','evaluation_config','discount_gamma'):
        if a[key] != b[key]:
            raise ValueError('两次评估条件不同 '+key)
    if a['checkpoint']['config_sha256'] != b['checkpoint']['config_sha256']:
        raise ValueError('模型配置改变')
    if b['nsr_audit']['dev_migration']['reason']!='elevator_executor_only':
        raise ValueError('缺少独立执行器审计')
    before,after = [summarize(report,CUPS) for report in (a,b)]
    pairs=[]
    for x,y in zip(a['episodes'],b['episodes'],strict=True):
        for key in ('index','scene_id','variant_id','episode_seed','initial_observation_sha256'):
            if x[key]!=y[key]:
                raise ValueError('初态或任务不同 '+key)
        pair=dict(episode=x['index']+1,scene=x['scene_id'],variant=x['variant_id'],
                  success=[x['task_complete'],y['task_complete']],
                  contacts=[x['collision_count'],y['collision_count']],
                  energy_wh=[x['energy_wh'],y['energy_wh']],steps=[x['steps'],y['steps']])
        if 'elevator' in x['scene_id']:
            pair.update(diagnostics=y['d1_diagnostics'],failure=y['failure_reason'])
        pairs.append(pair)
    return dict(scope='dev_fixed_h3_executor_only',before=before,after=after,
                delta={k:v-before['overall'][k] for k,v in after['overall'].items() if k!='episodes'},
                pairs=pairs)


def main():
    directory=DEFAULT_OUTPUT_ROOT/'smoke'
    train=directory/(PREFIX+'012214_bc_annealed')
    control=directory/(PREFIX+'042025_h3_eval')/'evaluation/report.json'
    verified_file(control,CONTROL)
    old=read(control)
    agent=final_agent(train,2000)
    verified_file(agent,LIFT_AGENT)
    verified_file(train/'config.yaml',old['checkpoint']['config_sha256'])
    spec=Path(os.environ['DEV_EVAL_SPEC']).resolve()
    data=Path(os.environ['DEV_DATA']).resolve()
    if (old['code_commit']!=LIFT_TRAIN or old['checkpoint_id']!=agent.parent.name
            or check_dev(data,spec,CUPS)!=D1_DATA or old['checkpoint_agent_sha256']!=LIFT_AGENT
            or old['evaluation_config']['dev_settings']['plan_horizon']!=3):
        raise ValueError('需要原版 e0fe616 H3 权重及十回合 Dev')
    req=ExperimentRequest(method='lift_nsr',stage='eval',seed=20261208,steps=2000,
        worker_python=Path(os.getenv('WORKER_PYTHON',DEFAULT_WORKER_PYTHON)),
        learner_python=Path(sys.executable),worker_spec=Path(os.environ['DEV_TRAIN_SPEC']).resolve(),
        eval_spec=spec,holdout=data,checkpoint=agent,checkpoint_sha256=LIFT_AGENT,dev_horizon=3)
    plan=build_plan(req,repo_root())
    if Path(plan.command[2]).name!='evaluate_c3_policy.py':
        raise ValueError('仅允许闭环评估')
    plan=replace(plan,command=(*plan.command,'--dev-d1-repair','--checkpoint-sha256',LIFT_AGENT,
                               '--config-sha256',old['checkpoint']['config_sha256']))
    print('仅评估 H3',plan.run_dir,flush=True)
    if run(plan):
        raise SystemExit('评估中止，未启动训练')
    report=plan.run_dir/'evaluation/report.json'
    verified_file(report,read(plan.run_dir/'evaluation_receipt.json')['report_sha256'])
    verified_file(agent,LIFT_AGENT)
    new=read(report)
    if new['code_commit']!=plan.git_sha:
        raise ValueError('执行器版本不一致')
    result=dict(compare(old,new),train_sha=LIFT_TRAIN,eval_sha=plan.git_sha,
                checkpoint_sha256=LIFT_AGENT,control=str(control),control_sha256=CONTROL,
                report=str(report),report_sha256=file_sha256(report))
    out=plan.run_dir/'executor_pair.json'
    write_once(out,result)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print('配对结果',out)


if __name__=='__main__':
    main()
