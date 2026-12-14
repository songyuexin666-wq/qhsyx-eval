"""One Dev training run followed by one checkpoint-bound closed-loop evaluation."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from policy_adapter import ExperimentRequest, build_plan, DEFAULT_WORKER_PYTHON
from run_yuexin_experiment import repo_root, run, verify_run_preconditions
from formal_protocol import file_sha256
from study import read, write_once


def check_dev(directory, spec, cups):
    manifest = read(directory/'manifest.json')
    if (manifest.get('independence') or manifest.get('nsr_derivation')
            or manifest.get('schema') != 'c3_frozen_observed_openloop'
            or manifest.get('training_replay_excluded') is not True
            or manifest.get('worker_spec_sha256') != file_sha256(spec)):
        raise ValueError('需要独立准备的非正式 Dev 数据和匹配的 worker 配置')
    fields = manifest['observation_spaces']
    if not {'candidate_valid', 'nsr_candidate_skill', 'kb_reliability', 'kb_reliability_valid'} <= set(fields):
        raise ValueError('请使用 semantic_v2 + NSR + KB 的 Dev 数据')
    rows = manifest['episodes'][:10]
    if len(rows) != 10 or not any(r.get('variant_id') == cups for r in rows):
        raise ValueError('默认前十回合需要包含指定 cups 任务')
    from evaluate_c3_world_model import verify_dataset
    _, verified = verify_dataset(directory)
    if verified != manifest:
        raise ValueError('Dev 数据在检查期间发生改变')
    return manifest['frozen_sha256']


def final_agent(directory, steps):
    result = read(directory/'result.json')
    audit = result['teacher_bc']['semantic_audit']
    if (not result['trained'] or result['new_steps'] != steps or result['new_updates'] < 20
            or audit['active_teacher_rows'] <= 0 or audit['last_effective_scale'] != 0):
        raise ValueError('教师未有效参与、退火未结束或训练预算不完整')
    latest = (directory/'ckpt/latest').read_text().strip()
    if not latest or Path(latest).name != latest or latest in ('.', '..'):
        raise ValueError('无效的检查点')
    path = directory/'ckpt'/latest/'agent.pkl'
    if not path.is_file() or not (path.parent/'done').is_file():
        raise ValueError('检查点未完成')
    return path


def summarize(report, cups):
    rows = report['episodes']
    def metrics(part):
        if not part:
            raise ValueError('缺少指定任务结果')
        return dict(episodes=len(part), **{k:sum(r[k] for r in part)/len(part)
                    for k in ('task_complete','collision_count','return_','coverage_fraction')})
    if len(rows) != 10 or report['episode_count'] != 10:
        raise ValueError('Dev 闭环回合不完整')
    import numpy as np
    latencies = [stage['policy_ms'] for r in rows for stage in r.get('stage_latency', [])
                 if not stage['includes_lazy_compile']]
    return dict(policy_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
                timed_decisions=len(latencies), overall=metrics(rows), cups=metrics([r for r in rows if r.get('variant_id') == cups]),
                scenes=len({r['scene_id'] for r in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check','run'])
    parser.add_argument('--trained-run', type=Path, help='resume at evaluation only')
    args = parser.parse_args()
    env = os.environ
    required = ('CUPS_ID', 'DEV_EVAL_SPEC', 'DEV_DATA', 'DEV_TRAIN_SPEC', 'DEV_KB_TEACHER', 'TRAIN_POOL')
    missing = [key for key in required if not env.get(key, '').strip()]
    if missing:
        parser.error('请设置 ' + ', '.join(missing))
    cups = env['CUPS_ID'].strip()
    spec = Path(env['DEV_EVAL_SPEC']).resolve()
    data = Path(env['DEV_DATA']).resolve()
    frozen = check_dev(data, spec, cups)
    root = repo_root()
    req = ExperimentRequest(method='lift_nsr', learner_python=Path(sys.executable),
        worker_python=Path(env.get('WORKER_PYTHON', DEFAULT_WORKER_PYTHON)),
        worker_spec=Path(env['DEV_TRAIN_SPEC']), seed=int(env.get('SEED','20261208')),
        teacher=Path(env['DEV_KB_TEACHER']), teacher_pool=Path(env['TRAIN_POOL']),
        full_config=root/'baselines/c2_dev.json', dev_decoder_units=128, dev_bc_arm='annealed')
    train = build_plan(req, root)
    directory = train.run_dir
    if args.trained_run:
        directory = args.trained_run.resolve()
        old = read(directory/'run_manifest.json')
        if old['git_sha'] != train.git_sha or old['request'] != train.manifest()['request']:
            raise ValueError('训练提交或参数不一致')
    else:
        if args.action == 'check':
            verify_run_preconditions(train)
            print('Dev 预检通过，未训练，未评估')
            return
        print('Training', directory, flush=True)
        if run(train):
            raise SystemExit('训练失败，停止评估')
    agent = final_agent(directory, req.steps)
    evaluation = build_plan(replace(req, stage='eval', eval_spec=spec, holdout=data,
        teacher=None, teacher_pool=None, full_config=None, dev_decoder_units=None, dev_bc_arm=None,
        checkpoint=agent, checkpoint_sha256=file_sha256(agent), dev_horizon=3), root)
    if evaluation.git_sha != train.git_sha:
        raise ValueError('训练与评估之间代码发生变化')
    if args.action == 'check':
        verify_run_preconditions(evaluation)
        print('Dev 评估预检通过')
        return
    if run(evaluation):
        raise SystemExit('评估失败，可使用 --trained-run 指定之前的训练目录')
    report = read(evaluation.run_dir/'evaluation/report.json')
    if report['frozen_sha256'] != frozen or report['checkpoint_agent_sha256'] != evaluation.request.checkpoint_sha256:
        raise ValueError('评估数据或检查点发生变化')
    summary = dict(scope='dev_smoke', train=str(directory), evaluation=str(evaluation.run_dir),
                   seed=req.seed, cups_id=cups, capacity=read(directory/'capacity.json'),
                   teacher=read(directory/'result.json')['teacher_bc']['semantic_audit'],
                   **summarize(report,cups))
    write_once(evaluation.run_dir/'dev_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
