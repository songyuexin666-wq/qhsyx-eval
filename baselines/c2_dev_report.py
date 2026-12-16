"""Read paired Dev outputs; never launch or tune against a formal suite."""
import argparse
import math
import json
from pathlib import Path

import numpy as np

from formal_protocol import file_sha256
from study import read, write_once


def evaluation(directory):
    run=read(directory/'run_manifest.json')
    if run['phase']!='smoke' or run['suite']!='dev':
        raise ValueError('only Dev smoke directories are permitted')
    report=read(directory/'evaluation/report.json')
    if report.get('independence') or not report['episodes'] or report['episode_count']!=len(report['episodes']):
        raise ValueError('expected complete Dev episodes')
    report['training_seed']=run['request']['seed']
    return report


def paired(reports):
    def identity(report):
        return (report['training_seed'],report['code_commit'],report['frozen_sha256'], report['action_selection'], report['discount_gamma'],
                report['evaluation_config']['max_segments'],
                [(r['scene_id'],r.get('variant_id'),r['episode_seed'],r['initial_observation_sha256'])
                 for r in report['episodes']])
    if any(identity(r)!=identity(reports[0]) for r in reports[1:]):
        raise ValueError('mismatched Dev episode or evaluation protocol')


def pareto(reports):
    paired(reports)
    result={}
    common=None
    for report in reports:
        config=dict(report['evaluation_config']['dev_settings'])
        h=config.pop('plan_horizon')
        if h in result or config.pop('rerank_enabled')!=(h>0):
            raise ValueError('duplicate or inconsistent H')
        binding=(config,report['checkpoint_agent_sha256'],report['policy_platform'],report['code_commit'])
        if common is not None and common!=binding:
            raise ValueError('sweep changed checkpoint, code, platform or non-horizon settings')
        common=binding
        rows=report['episodes']
        latency=[v['policy_ms'] for r in rows for v in r['stage_latency'] if not v['includes_lazy_compile']]
        if not latency or not np.isfinite(latency).all() or min(latency)<0:
            raise ValueError('missing or invalid warm latency')
        result[h]=dict(steps=len(latency),p95_ms=float(np.percentile(latency,95)),
                       completion=float(np.mean([r['task_complete'] for r in rows])),
                       mean_return=float(np.mean([r['return_'] for r in rows])),
                       collisions=float(np.mean([r['collision_count'] for r in rows])))
    if set(result)!={0,1,3,5}:
        raise ValueError('need all four H values')
    for h,row in result.items():
        row['delta_p95_ms']=row['p95_ms']-result[0]['p95_ms']
        row['delta_return']=row['mean_return']-result[0]['mean_return']
        row['absolute_p95_under_20ms'] = (row['p95_ms']<20 if common[2]=='cuda' and row['steps']>=20 else None)
        row['below_20ms']=(row['delta_p95_ms']<20 if h and common[2]=='cuda' and
                           min(row['steps'],result[0]['steps'])>=20 else None)
    return dict(horizons=result,settings=common[0],checkpoint=common[1],platform=common[2],
                measurement='difference of synchronized warm policy p95, independent closed-loop paths')


def decoder(directories):
    rows=[]
    common=None
    for path in directories:
        run=read(path/'run_manifest.json')
        if run['phase']!='smoke' or run['suite']!='dev':
            raise ValueError('only Dev training allowed')
        outcome=read(path/'result.json')
        capacity=read(path/'capacity.json')
        cmd=run['command'][3:]
        for flag in ('--logdir','--graph-decoder-rank','--lightweight-decoder-units'):
            if flag in cmd:
                i=cmd.index(flag)
                del cmd[i:i+2]
        binding=(run['git_sha'],cmd,outcome['steps'],outcome['updates'],outcome['learner_devices'])
        if common is not None and binding!=common:
            raise ValueError('timing requires identical training settings except decoder')
        common=binding
        if (not outcome['trained'] or not outcome['learner_devices'] or
                any(d['platform']!='gpu' for d in outcome['learner_devices'])):
            raise ValueError('GPU speedup requires actual GPU training')
        data=[json.loads(line)['profile/update_ms'] for line in (path/'training_metrics.jsonl').read_text().splitlines()]
        if len(data)!=outcome['updates'] or len(data)<21 or min(data)<=0 or not np.isfinite(data).all():
            raise ValueError('need complete synchronized samples including warmup')
        rows.append(dict(**capacity,warm_median_ms=float(np.median(data[1:])),
                         wall_seconds=outcome['collection_training_seconds']))
    if len(rows)!=2 or rows[1]['decoder']>=rows[0]['decoder']:
        raise ValueError('provide reference then smaller decoder')
    if any(not math.isfinite(r['wall_seconds']) or r['wall_seconds']<=0 for r in rows):
        raise ValueError('invalid wall time')
    update=rows[0]['warm_median_ms']/rows[1]['warm_median_ms']
    total=rows[0]['wall_seconds']/rows[1]['wall_seconds']
    return dict(runs=rows,update_speedup=update,end_to_end_speedup=total,
                update_throughput_gain_at_least_40pct=update>=1.4,
                end_to_end_throughput_gain_at_least_40pct=total>=1.4,
                wall_time_reduction=1.-1./total)


def cups(reports,variants):
    paired(reports)
    if len(reports)!=2 or not variants:
        raise ValueError('need two BC arms and explicit cups variant IDs')
    totals=[]
    for report in reports:
        rows=[r for r in report['episodes'] if r.get('variant_id') in variants]
        if set(variants)!={r['variant_id'] for r in rows}:
            raise ValueError('missing cups variant')
        totals.append(dict(episodes=len(rows),completion=float(np.mean([r['task_complete'] for r in rows])),
                           mean_return=float(np.mean([r['return_'] for r in rows])),
                           collisions=float(np.mean([r['collision_count'] for r in rows]))))
    return dict(arms=totals,delta_completion=totals[1]['completion']-totals[0]['completion'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison',choices=['decoder','pareto','cups'])
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--cups-variant',action='append')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.comparison=='decoder':
        report=decoder(args.runs)
        files=['run_manifest.json','result.json','capacity.json','training_metrics.jsonl']
    else:
        reports=[evaluation(p) for p in args.runs]
        report=pareto(reports) if args.comparison=='pareto' else cups(reports,args.cups_variant)
        files=['run_manifest.json','evaluation/report.json']
    write_once(args.output,dict(comparison=args.comparison,result=report,
               sources={str(p/name):file_sha256(p/name) for p in args.runs for name in files}))
