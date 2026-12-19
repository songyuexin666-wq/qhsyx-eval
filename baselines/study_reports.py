"""Seal training receipts, then reduce a complete paired evaluation matrix."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import sys
from pathlib import Path

import numpy as np

from formal_protocol import file_sha256, verified_file
from study import (WORLD, ARMS, BASELINES, MAIN, ROOT, SUITES, study_methods, freeze_commit, full_options,
                   key, matrix, read, study_config, verify_receipts, write_once)

METRICS = ('task_complete', 'coverage_fraction', 'minimum_floor_coverage_fraction', 'return_',
           'discounted_return', 'steps', 'collision_count', 'energy_wh', 'simulated_time_s')


def seal(args, protocol):
    stage = args.stage
    methods = BASELINES if stage == 'E' else study_methods(protocol)
    full_options(args.full_config)
    lock = dict(stage=stage, schema='yuexin_experiment_manifest_v2', runs={},
                protocol_sha256=args.protocol_sha256, frozen_commit=freeze_commit(ROOT, 'HEAD'),
                full_config_sha256=file_sha256(args.full_config))
    if stage == 'F':
        verified_file(args.release, args.release_sha256)
        prior = read(args.release)
        if any(prior[k] != lock[k] for k in ('protocol_sha256', 'frozen_commit', 'full_config_sha256')
               ) or prior['stage'] != 'E':
            raise ValueError('Step E 签收清单不匹配')
        verify_receipts(prior, protocol, args.protocol_sha256, BASELINES)
        lock['runs'].update(prior['runs'])
        lock['step_e_sha256'] = args.release_sha256
    for directory in args.run:
        run = directory.resolve()
        path = run / 'training_receipt.json'
        item = read(path)
        identity = key(item['method'], item['seed'], item['steps'])
        if identity in lock['runs']:
            raise ValueError('重复训练凭据 ' + identity)
        if stage == 'F' and read(run/'run_manifest.json')['request']['release_sha256'] != args.release_sha256:
            raise ValueError('Step F 训练使用了其他 Step E 清单')
        lock['runs'][identity] = dict(run=str(run), receipt_sha256=file_sha256(path))
    verify_receipts(lock, protocol, args.protocol_sha256, methods)
    if stage == 'F':
        from c3_nsr_experiments import verify_fair_runs
        lock['fair_audits'] = {}
        for seed in protocol['training_seeds']:
            for steps in protocol['budgets']:
                lock['fair_audits'][f'{seed}/{steps}'] = verify_fair_runs({mode: lock['runs'][key(method,seed,steps)]['run']
                                  for method, mode in ARMS.items()})
    write_once(args.output, lock)
    print(args.output, file_sha256(args.output))


def episode_values(report, expected):
    if report['episode_count'] != len(expected) or len(report['episodes']) != len(expected):
        raise ValueError('回合数量不完整')
    rows = []
    for r, ref in zip(report['episodes'], expected):
        if [r.get(k) for k in ('scene_id','variant_id','episode_seed','initial_observation_sha256')] != ref:
            raise ValueError('场景、变体、种子或初始观测不一致')
        if r.get('discount_gamma', r.get('gamma')) != .997 or type(r['task_complete']) is not bool:
            raise ValueError('评测指标协议不一致')
        rows.append([float(r[k]) for k in METRICS])
    values = np.asarray(rows)
    if not np.isfinite(values).all():
        raise ValueError('非有限评估指标')
    return values


def paired_ci(delta, scenes, rng, n=5000):
    """Crossed resampling of training seeds and whole scene clusters, paired across methods."""
    groups = list(dict.fromkeys(scenes))
    totals = np.stack([delta[:, np.array(scenes)==s].sum(1) for s in groups], axis=1)
    sizes = np.array([scenes.count(s) for s in groups])
    sw = rng.multinomial(len(delta), np.ones(len(delta))/len(delta), size=n)
    cw = rng.multinomial(len(groups), np.ones(len(groups))/len(groups), size=n)
    estimates = np.einsum('bi,bj,ijm->bm', sw, cw, totals) / (len(delta)*(cw @ sizes)[:,None])
    return np.quantile(estimates, [.025,.975], axis=0)


def read_result(args, lock, suite, stage, method, seed, steps, provenance):
    claims = args.protocol.parent / 'evaluation_claims' / args.protocol_sha256
    claim = read(claims / f'{stage}_{suite}_{method}_{seed}_{steps}.json')
    run = Path(claim['path'])
    receipt = read(run / 'evaluation_receipt.json')
    for name, field in [('run_manifest.json','manifest_sha256'), ('console.log','log_sha256'),
                        ('evaluation/report.json','report_sha256')]:
        verified_file(run / name, receipt[field])
    manifest = read(run / 'run_manifest.json')
    verified_file(run / 'suite_binding.json', receipt['suite_binding_sha256'])
    req, binding = manifest['request'], read(run / 'suite_binding.json')
    if any(binding.get(k) != v for k,v in manifest['formal_binding'].items()):
        raise ValueError('评估数据绑定偏离预注册计划')
    from study import opening_approval
    if binding.get('opening_sha256') != opening_approval(args.protocol.parent/'opening.json',
                                                         args.protocol_sha256, args.release_sha256):
        raise ValueError('开封记录不一致')
    if (claim['release_sha256'] != args.release_sha256 or manifest['run_id'] != claim['run_id']
            or binding['release_sha256'] != args.release_sha256
            or binding['protocol_sha256'] != args.protocol_sha256 or req['phase'] != 'formal'
            or (req['suite'],req['stage'],req['method'],req['seed'],req['steps']) !=
               (suite,stage,method,seed,steps)):
        raise ValueError('评估来源与封存记录不一致')
    report = read(run / 'evaluation/report.json')
    if report['frozen_sha256'] != binding['frozen_sha256']:
        raise ValueError('评估数据身份不一致')
    checkpoint = None
    if method != 'priority':
        train = Path(lock['runs'][key(method,seed,steps)]['run'])
        checkpoint = read(train / 'training_receipt.json')['checkpoint_sha256']
        if checkpoint != binding['checkpoint_sha256']:
            raise ValueError('评估模型与封存模型不一致')
    actual = (report['checkpoint']['agent_sha256'] if stage == 'openloop'
              else report['checkpoint_agent_sha256'])
    if actual != checkpoint:
        raise ValueError('评估报告 checkpoint 摘要不一致')
    provenance.append(dict(method=method, seed=seed, steps=steps, stage=stage, suite=suite,
                           checkpoint_sha256=checkpoint, git_sha=manifest['git_sha'], path=str(run),
                           data_sha256=binding['frozen_sha256'], **receipt))
    if stage == 'openloop':
        if set(report['metrics']['horizons']) != {'1','5','10','20'}:
            raise ValueError('开环预测时域不完整')
        return report['metrics']['horizons']
    profile = read(args.protocol).get('inference_profiles',{}).get(method)
    if profile and (binding.get('inference_profile') != profile or
            report['evaluation_config'].get('inference_profile',{}).get('name') != profile):
        raise ValueError('评估未使用预注册的策略')
    if report['action_selection'] != ('sampled' if profile=='graph_sample' else
                                     'priority' if method == 'priority' else
                                     'greedy' if method in set(ARMS)|{'lift_nsr'} else 'argmax'):
        raise ValueError('评估选动作方式不一致')
    return episode_values(report, binding['episode_keys']), binding['paired_keys']


def tables(args, p):
    verified_file(args.release, args.release_sha256)
    lock = read(args.release)
    if lock['stage'] != 'F' or lock['protocol_sha256'] != args.protocol_sha256:
        raise ValueError('需完整的 Step F 清单')
    verify_receipts(lock, p, args.protocol_sha256, study_methods(p))
    rng = np.random.default_rng(20261214)
    main_methods = MAIN
    if 'inference_profiles' in p:
        main_methods = (MAIN - {'m2_blackbox','no_feas'}) | {'dreamerv3_graph'}
    outputs = defaultdict(list)
    sources, horizons = [], []
    for suite in SUITES:
        groups = defaultdict(list)
        reference = None
        for method, seed, steps in matrix(p, study_methods(p) | {'priority'}):
            values, ids = read_result(args, lock, suite, 'eval', method, seed, steps, sources)
            if reference is None:
                reference = ids
            if ids != reference or len(reference) != p['suites'][suite]['episodes']:
                raise ValueError('回合身份无法配对')
            groups[method,steps].append(values)
            if method in {'lift_nsr','nsr'}:
                metrics = read_result(args, lock, suite, 'openloop', method, seed, steps, sources)
                horizons.append(dict(suite=suite,method=method,seed=seed,steps=steps,horizons=metrics))
        scenes = [row[0] for row in reference]
        for (method, steps), rows in groups.items():
            data = np.stack(rows)
            header = dict(suite=suite, method=method, budget=steps, seeds=len(data), episodes=len(scenes))
            summary = dict(header, **dict(zip(METRICS, data.mean((0,1)))))
            if method in main_methods and steps == p['budgets'][-1]:
                outputs['main'].append(summary)
            if method in WORLD:
                outputs['sample_efficiency'].append(summary)
            for scene in sorted(set(scenes)):
                part = data[:,np.asarray(scenes)==scene,:]
                outputs['per_scene'].append(dict(header,scene=scene,episodes=part.shape[1],
                                                 **dict(zip(METRICS,part.mean((0,1))))))
            targets = []
            if method in main_methods - {'lift_nsr'} and steps == p['budgets'][-1]:
                targets.append('lift_nsr')
            if method in {'m2_blackbox','no_feas'} and (steps != p['budgets'][-1] or method not in main_methods):
                targets.append('lift_nsr')
            if method in {'m2_blackbox','no_feas'}:
                targets.append('nsr')
            for target in targets:
                diff = np.stack(groups[target,steps]) - data
                low, high = paired_ci(diff, scenes, rng)
                for metric, mean, lo, hi in zip(METRICS, diff.mean((0,1)), low, high):
                    outputs['paired_ci'].append(dict(header,target=target,metric=metric,
                                                    target_minus_method=mean,low=lo,high=hi))
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in outputs.items():
        with (dest/(name+'.csv')).open('x', newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    write_once(dest/'openloop.json', horizons)
    write_once(dest/'table_provenance.json', dict(protocol_sha256=args.protocol_sha256,
               experiment_manifest_sha256=args.release_sha256, bootstrap='paired seed x scene, percentile 95%',
               replicates=5000, bootstrap_seed=20261214, sources=sources,
               outputs={f.name:file_sha256(f) for f in dest.iterdir()}))


def print_matrix(protocol):
    writer = csv.writer(sys.stdout)
    writer.writerow(['step', 'stage', 'suite', 'method', 'seed', 'steps'])
    for phase, methods in [('E', BASELINES), ('F', study_methods(protocol) - BASELINES)]:
        for row in matrix(protocol, methods):
            writer.writerow([phase, 'train', 'suite_ab', *row])
    for suite in SUITES:
        for row in matrix(protocol, study_methods(protocol) | {'priority'}):
            writer.writerow(['F', 'eval', suite, *row])
            if row[0] in {'nsr', 'lift_nsr'}:
                writer.writerow(['F', 'openloop', suite, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['matrix','seal','tables'])
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--release', type=Path)
    parser.add_argument('--release-sha256')
    parser.add_argument('--stage', choices=['E','F'])
    parser.add_argument('--full-config', type=Path)
    parser.add_argument('--run', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'matrix':
        return print_matrix(study_config(args.protocol, args.protocol_sha256))
    if not args.output:
        parser.error('provide --output')
    if args.command == 'seal' and (not args.stage or not args.full_config):
        parser.error('seal requires --stage and --full-config')
    if args.stage == 'F' or args.command == 'tables':
        if not args.release or not args.release_sha256:
            parser.error('provide --release and --release-sha256')
    freeze_commit(ROOT,'HEAD')
    p = study_config(args.protocol, args.protocol_sha256)
    from study import require_long_study
    require_long_study(p)
    (seal if args.command=='seal' else tables)(args, p)


if __name__ == '__main__':
    main()
