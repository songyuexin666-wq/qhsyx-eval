"""Reproducible shared-backbone and independent stress experiment entry points.

Configuration supplies all budgets/seeds. Preparing commands does not execute them.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from c3_evaluation_contract import file_sha256
from graph_scorer.c3.planning.canonical import sha256_hex

MODES=('nsr','blackbox','no_feas')


def fair_commands(config, output):
    if config.get('schema')!='c3_nsr_fair_experiment_v1' or config.get('scope') not in ('dev_engineering_smoke','formal_independent'):
        raise ValueError('explicit fair experiment schema/scope required')
    common=config['common_args']
    if not isinstance(common,list) or not all(isinstance(v,str) for v in common):
        raise ValueError('common_args must be an argv list')
    prohibited={'--feasibility-mode','--logdir','--actor-type','--action-input','--slot-id-ablation',
                '--nsr-enabled','--nsr-kb-enabled','--nsr-critic-summary','--nsr-rerank-enabled'}
    if any(v.split('=')[0] in prohibited for v in common):
        raise ValueError('common args override fixed architecture or add unequal feasibility mechanisms')
    required={'--worker-spec','--steps','--seed','--batch-size','--batch-length','--imag-length','--imag-last',
              '--replay-size','--teacher-bc-scale','--lightweight-decoder-units',}
    if not {'--teacher-sampling-enabled','--no-teacher-sampling-enabled'} & set(common):
        raise ValueError('explicit independent teacher sampling on/off required')
    if not required<=set(common): raise ValueError('explicit budget/decoder/teacher controls required: '+str(sorted(required-set(common))))
    # Use the actual trainer parser as the authority for names/types, without starting workers.
    commands={mode:[config['learner_python'],str(Path(__file__).with_name('train_c3_dreamerv3_official.py')),
        *common,'--actor-type','semantic_set','--action-input','semantic_action_v2','--nsr-enabled',
        '--feasibility-mode',mode,'--logdir',str(Path(output)/mode)] for mode in MODES}
    from train_c3_dreamerv3_official import argument_parser
    for command in commands.values():
        parsed=argument_parser().parse_args(command[2:])
        if parsed.replay_size!=100000 or parsed.replay_compression!='zlib1':
            raise ValueError('fair NSR runs require replay-size100000 and replay-compression zlib1')
    spec=json.loads(Path(common[common.index('--worker-spec')+1]).read_text())
    if spec.get('kwargs',{}).get('kb_enabled') or spec.get('kwargs',{}).get('nsr_stress_protocol'):
        raise ValueError('fair comparison requires a common KB-off, non-stress worker spec')
    sources={}
    for flag in ('--worker-spec','--teacher-dataset','--semantic-teacher-train-pool','--frozen-holdout'):
        for i,value in enumerate(common):
            if value==flag:
                path=Path(common[i+1]).resolve()
                if path.is_dir():
                    sources[str(path)]={str(p.relative_to(path)):file_sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
                else: sources[str(path)]=file_sha256(path)
    return dict(schema='c3_nsr_fair_commands_v1',scope=config['scope'],config_sha256=sha256_hex(config),
        common_args=common,sources=sources,commands=commands,
        capacity='fixed encoder/RSSM/decoder/policy backbone; separately counted prediction heads',
        feasibility_scope='delivered NSR-covered candidate conjunction, not complete joint hard legality',
        actual_execution_gate='unchanged')


def verify_fair_runs(runs):
    import elements
    reference=None;integration_reference=None;counts={};sources={}
    for mode in MODES:
        run=Path(runs[mode])
        cfg=dict(elements.Config.load(str(run/'config.yaml')))
        cfg['agent']=dict(cfg['agent'])
        actual=cfg['agent'].pop('feasibility_mode','nsr')
        if actual!=mode: raise ValueError('wrong actual baseline mode')
        for key in ('logdir',): cfg.pop(key,None)
        if reference is None: reference=cfg
        elif cfg!=reference: raise ValueError('actual training backbone/decoder/BC/budget configs differ')
        integration=json.loads((run/'integration.json').read_text())
        for storage,key in ((cfg.get('replay'),'size'),(integration.get('replay_storage'),'capacity')):
            if not isinstance(storage,dict) or storage.get(key)!=100000 or storage.get('compression')!='zlib1':
                raise ValueError(f'{mode} requires replay capacity 100000 and zlib1 in config and integration')
        # These bind environment budgets/source/teacher/C6 independently of model capacity.
        normalized=deepcopy(integration)
        normalized.pop('nsr_evaluation_binding',None)
        normalized.get('nsr',{}).pop('feasibility_mode',None)
        def normalize(value):
            if isinstance(value,dict): return {k:normalize(v) for k,v in value.items()}
            if isinstance(value,list): return [normalize(v) for v in value]
            if isinstance(value,str) and (value==str(run) or value.startswith(str(run)+'/')):
                return '<run>'+value[len(str(run)):]
            return value
        normalized=normalize(normalized)
        if integration_reference is None: integration_reference=normalized
        elif normalized!=integration_reference:
            raise ValueError('actual environment/teacher source/C6/budget integration differs')
        # Parameter counts come from actual registered trainable model leaves.
        sources[mode]=dict(integration_sha256=file_sha256(run/'integration.json'),
            config_sha256=file_sha256(run/'config.yaml'))
        counts[mode]=json.loads((run/'nsr_parameter_counts.json').read_text())
    if len({row['backbone'] for row in counts.values()})!=1:
        raise ValueError('actual trainable backbone parameter counts differ')
    return dict(schema='c3_nsr_fair_run_audit_v1',parameter_counts=counts,sources=sources)


def fair_evaluation_commands(config,output):
    if config.get('schema')!='c3_nsr_fair_evaluation_v1': raise ValueError('fair evaluation schema required')
    audit=verify_fair_runs(config['runs'])
    common=config['evaluation_args']
    forbidden={'--run','--output','--nsr-experiment','--method','--nsr-stress-arm','--checkpoint-id'}
    if any(x.split('=')[0] in forbidden for x in common): raise ValueError('evaluation overrides matched arm')
    required={'--dataset','--worker-spec','--worker-python','--upstream','--episodes','--max-segments','--action-selection','--policy-platform'}
    if not required<=set(common): raise ValueError('explicit common evaluation source/budget/selection required')
    return dict(schema='c3_nsr_fair_evaluation_commands_v1',training_audit=audit,
        commands={mode:[config['learner_python'],str(Path(__file__).with_name('evaluate_c3_policy.py')),
            *common,'--run',config['runs'][mode],'--nsr-experiment',config['experiment_manifests'][mode],
            '--method','actor','--output',str(Path(output)/mode)] for mode in MODES})


def fair_summary(directory):
    directory=Path(directory);arms={};reference=None
    for mode in MODES:
        report=json.loads((directory/mode/'report.json').read_text())
        identities=[(r['scene_id'],r['episode_seed'],r['initial_observation_sha256']) for r in report['episodes']]
        common=(report['frozen_sha256'],report['episode_count'],report['action_selection'],report['evaluation_config'],identities)
        if reference is None: reference=common
        elif reference!=common: raise ValueError('fair evaluation frozen resets/quota/selection differ')
        if report['nsr_audit']['binding']['agent'].get('feasibility_mode','nsr')!=mode:
            raise ValueError('evaluated checkpoint baseline mode mismatch')
        arms[mode]=dict(completion_rate=report['completion_rate'],episode_denominator=report['episode_count'],
            steps=sum(r['steps'] for r in report['episodes']),
            collisions=sum(r['physical_totals']['collision_count'] for r in report['episodes']),
            checkpoint_agent_sha256=report['checkpoint_agent_sha256'],source_sha256=file_sha256(directory/mode/'report.json'))
    return dict(schema='c3_nsr_fair_outcomes_v1',arms=arms,
        scientific_claim='per-config observations only; sample-efficiency/multiseed inference requires approved study')


def stress_commands(config, output):
    from c3_nsr_stress import validate_protocol
    protocol=validate_protocol(config['protocol'])
    if config.get('schema')!='c3_nsr_stress_experiment_v1': raise ValueError('stress experiment schema required')
    output=Path(output);spec=json.loads(Path(config['worker_spec']).read_text())
    spec['kwargs']=dict(spec['kwargs'],nsr_stress_protocol=protocol)
    if not spec['kwargs'].get('nsr_enabled') or not spec['kwargs'].get('kb_enabled'):
        raise ValueError('common NSR+KB worker required')
    worker=output/'stress-worker.json';worker.write_text(json.dumps(spec,indent=2)+'\n')
    common=config['evaluation_args']
    if any(x.split('=')[0] in {'--output','--worker-spec','--nsr-stress-arm'} for x in common):
        raise ValueError('stress args override arm/spec/output')
    for key in ('--run','--dataset','--nsr-experiment','--episodes','--max-segments','--worker-python','--upstream'):
        if key not in common: raise ValueError('explicit stress evaluator option required: '+key)
    if int(common[common.index('--max-segments')+1])!=protocol['window']:
        raise ValueError('stress evaluation budget must equal declared measurement window')
    return dict(schema='c3_nsr_stress_commands_v1',protocol=protocol,protocol_sha256=sha256_hex(protocol),
        worker_spec_sha256=file_sha256(worker),commands={arm:[config['learner_python'],
            str(Path(__file__).with_name('evaluate_c3_policy.py')),*common,'--worker-spec',str(worker),
            '--nsr-stress-arm',arm,'--output',str(output/arm)] for arm in protocol['arms']},
        prerequisite='collect separate frozen dataset with this exact stress-worker.json; never reuse sealed A/B hash')


def stress_summary(directory):
    directory=Path(directory); prepared=json.loads((directory/'commands.json').read_text())
    from c3_nsr_stress import validate_protocol, RULE_CLAUSES
    protocol=validate_protocol(prepared['protocol']);arms={}
    common=None
    for arm in protocol['arms']:
        report=json.loads((directory/arm/'report.json').read_text())
        if report.get('nsr_stress')!={'protocol':protocol,'arm':arm}:
            raise ValueError('stress report protocol/arm mismatch')
        if not report['episodes'] or len(report['episodes'])!=report['episode_count']:
            raise ValueError('incomplete stress report')
        resets=[(r.get('scene_id'),r.get('variant_id'),r.get('episode_seed'),r.get('initial_observation_sha256'))
                for r in report['episodes']]
        binding=(resets,report['checkpoint_agent_sha256'],report['frozen_sha256'],report['episode_count'],report.get('evaluation_config'))
        if common is None: common=binding
        elif common!=binding: raise ValueError('stress arms differ in checkpoint/frozen episodes/quota')
        rows=report['episodes']
        evidence=[r['nsr_stress'] for r in rows]
        arms[arm]=dict(episode_denominator=len(rows),completion_rate=report['completion_rate'],
            steps=sum(r['steps'] for r in rows),
            attempted=sum(r['attempted'] for r in evidence),
            post_admission_feedback=sum(r['post_admission_feedback'] for r in evidence),
            cases_without_feedback=sum(not r['post_admission_feedback'] for r in evidence),
            cases_without_alternatives=sum(not r['alternatives_available'] for r in evidence),
            all_cases_retained=True,source_sha256=file_sha256(directory/arm/'report.json'))
        for r in evidence:
            if 'recovery' in r:
                from c3_nsr_stress import recovery
                if (r['protocol_sha256']!=sha256_hex(protocol)
                        or r['recovery']!=recovery(protocol,r['decisions'],r['faults'])):
                    raise ValueError('stress recovery disagrees with recorded decisions')
        arms[arm]['recovery']={}
        for n in ('2','3'):
            cases=[r.get('recovery',{}).get(n,{}) for r in evidence]
            eligible=sum(bool(c.get('eligible')) for c in cases)
            successes=sum(bool(c.get('avoided')) for c in cases)
            arms[arm]['recovery'][n]=dict(eligible=eligible,avoided=successes,
                unavailable=len(rows)-eligible,rate=successes/eligible if eligible else None,
                all_episode_rate=successes/len(rows) if all(cases) else None)
    gates={}
    for n in ('2','3'):
        static,dynamic=[arms[a]['recovery'][n]['all_episode_rate'] for a in ('static_rules','kb_residual')]
        gates[n]=None if static is None or dynamic is None else dynamic>=.9 and dynamic>static
    return dict(schema='c3_nsr_stress_comparison_v1',protocol=protocol,arms=arms,
                avoidance_gate_by_failures=gates,
                removed_rule_fraction=(len(protocol['rule_mask'])/len(RULE_CLAUSES)
                    if any('.' in v for v in protocol['rule_mask']) else None),
                scope='synthetic post-admission faults with unchanged actual hard gate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('fair-train','fair-evaluate','fair-summary','fair-audit','stress','stress-summary'))
    p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.command in ('stress-summary','fair-summary'): result=(stress_summary(args.output) if args.command=='stress-summary' else fair_summary(args.output))
    else:
        config=json.loads(args.config.read_text());args.output.mkdir(parents=True,exist_ok=False)
        if args.command=='fair-audit': result=verify_fair_runs(config['runs'])
        else:
            result=({'fair-train':fair_commands,'fair-evaluate':fair_evaluation_commands,'stress':stress_commands}[args.command])(config,args.output)
            (args.output/'commands.json').write_text(json.dumps(result,indent=2)+'\n')
            if args.execute:
                for arm,command in result['commands'].items():
                    with (args.output/f'{arm}.log').open('w') as stream:
                        subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
                result['result']=(verify_fair_runs({m:str(args.output/m) for m in MODES})
                    if args.command=='fair-train' else fair_summary(args.output) if args.command=='fair-evaluate' else stress_summary(args.output))
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__': main()
