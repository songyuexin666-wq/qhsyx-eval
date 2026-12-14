"""Compare two C2 Dev runs without changing same-commit formal evaluation rules."""
import argparse
import json
from pathlib import Path
import numpy as np

from formal_protocol import file_sha256, verified_file
from study import read, write_once


def load_run(directory):
    directory = directory.resolve()
    evaluation = read(directory/'run_manifest.json')
    if (evaluation['phase'], evaluation['suite'], evaluation['method'],
            evaluation['request']['stage']) != ('smoke','dev','lift_nsr','eval'):
        raise ValueError('只接受 LIFT-NSR Dev 闭环目录')
    receipt = read(directory/'evaluation_receipt.json')
    verified_file(directory/'run_manifest.json', receipt['manifest_sha256'])
    verified_file(directory/'evaluation/report.json', receipt['report_sha256'])
    report = read(directory/'evaluation/report.json')
    if report.get('independence') or report.get('nsr_stress') or report['action_selection'] != 'greedy':
        raise ValueError('只接受普通 Dev 贪心评估')
    agent = Path(evaluation['request']['checkpoint'])
    train = agent.parents[2]
    manifest = read(train/'run_manifest.json')
    if (manifest['phase'], manifest['suite'], manifest['method'],
            manifest['request']['stage']) != ('smoke','dev','lift_nsr','train'):
        raise ValueError('训练来源不符')
    if not (manifest['git_sha'] == evaluation['git_sha'] == report['code_commit']):
        raise ValueError('同一组训练与评估应使用相同提交')
    if (agent.parent.name != (train/'ckpt/latest').read_text().strip()
            or not (agent.parent/'done').is_file()):
        raise ValueError('需要完成训练的最终检查点')
    verified_file(agent, report['checkpoint_agent_sha256'])
    result = read(train/'result.json')
    if (not result['trained'] or result['qualification'] != 'habitat_observed_exploration'
            or not result['steps'] == result['new_steps'] == manifest['request']['steps']
            or not result['updates'] == result['new_updates'] > 0
            or evaluation['request']['seed'] != manifest['request']['seed']):
        raise ValueError('训练步数、种子或来源不符')
    rows = report['episodes']
    if not rows or len(rows) != report['episode_count']:
        raise ValueError('缺少回合结果')
    ids = [(r['scene_id'],r.get('variant_id'),r['episode_seed'],r['initial_observation_sha256']) for r in rows]
    if len(set(ids)) != len(ids) or any(not i[-1] for i in ids):
        raise ValueError('重复或缺失回合身份')
    args = list(manifest['command'][3:])
    for flag in ('--logdir','--worker-spec','--teacher-dataset','--semantic-teacher-train-pool'):
        if flag in args:
            idx = args.index(flag)
            args[idx+1] = '<bound-input>'
    teachers = [r['manifest_sha256'] for r in read(train/'lineage.json')['source_datasets']]
    binding = dict(seed=manifest['request']['seed'],steps=result['steps'],updates=result['updates'],
        training_args=args, worker=file_sha256(train/'worker_spec.json'),teachers=teachers,
        devices=result['learner_devices'], config=report['evaluation_config'], gamma=report['discount_gamma'],
        platform=report['policy_platform'],frozen=report['frozen_sha256'],episodes=ids)
    source = dict(commit=manifest['git_sha'],checkpoint=report['checkpoint_agent_sha256'],
        report=receipt['report_sha256'],training_manifest=file_sha256(train/'run_manifest.json'),
        result=file_sha256(train/'result.json'),directory=str(directory))
    return binding, source, rows


def compare(base, candidate, cups):
    left, right = load_run(base), load_run(candidate)
    drift = [k for k in left[0] if left[0][k] != right[0][k]]
    if drift:
        raise ValueError('跨版本实验条件不一致 ' + ', '.join(drift))
    if left[1]['commit'] == right[1]['commit']:
        raise ValueError('需要两个独立提交')
    def summary(rows):
        group = [r for r in rows if r.get('variant_id') == cups]
        times = [s['policy_ms'] for r in rows for s in r['stage_latency'] if not s['includes_lazy_compile']]
        if not group or not times or not np.isfinite(times).all() or min(times) < 0:
            raise ValueError('缺少 cups 或有效延迟样本')
        return dict(completion=float(np.mean([r['task_complete'] for r in rows])),
            cups_completion=float(np.mean([r['task_complete'] for r in group])),
            collisions=float(np.mean([r['collision_count'] for r in rows])),
            mean_return=float(np.mean([r['return_'] for r in rows])),
            policy_p95_ms=float(np.percentile(times,95)))
    a, b = summary(left[2]), summary(right[2])
    return dict(scope='dev_only',episodes=len(left[2]),cups_id=cups,
        cups_episodes=sum(r.get('variant_id')==cups for r in left[2]),
        baseline=dict(left[1],metrics=a),candidate=dict(right[1],metrics=b),
        candidate_minus_baseline={k:b[k]-a[k] for k in a})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--cups-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = compare(args.base,args.candidate,args.cups_id)
    write_once(args.output,output)
    print(json.dumps(output,ensure_ascii=False,indent=2))
