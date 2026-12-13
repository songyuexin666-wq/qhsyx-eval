"""Explicit NSR benchmark preparation and evidence audit entry points."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from graph_scorer.c3.planning.canonical import sha256_hex
from c3_evaluation_contract import file_sha256


def collect_illegal(directories, target=500):
    """Enumerate delivered single-control counterproposals, deduplicating semantic checks."""
    from graph_scorer.c3.planning.contracts import PlanAction,PlanControl,RequestArm
    from graph_scorer.c3.planning.feasibility_contract import CHANNELS
    from graph_scorer.c3.planning.feasibility_tensor import read_record
    from graph_scorer.c3.world_model.symbolic_feasibility_explainer import frame_from_audit,SymbolicFeasibilityExplainer
    seen=set();samples=[];strata={};scanned=0
    for directory in directories:
        for path in sorted(Path(directory).glob('frame_*.npz')):
            frame=frame_from_audit(read_record(path).audit)
            for context in frame.contexts:
                for robot in frame.robot_ids:
                    controls=tuple(PlanControl(r,RequestArm(context.skill),context.binding_id,context.target_id)
                        if r==robot else PlanControl(r,RequestArm.HOLD) for r in frame.robot_ids)
                    plan=PlanAction('counterproposal',(),(),False,controls)
                    expected=[('skill_support',frame.skills[robot,context.skill])]
                    expected += [(c,frame.conditions[context.key,robot,context.skill,c]) for c in CHANNELS]
                    if not any(c.state=='known_false' for _,c in expected): continue
                    scanned+=1
                    # Boundary/receipt hashes must not inflate identical physical failure cases.
                    semantic=[dict(channel=k,state=c.state,reason=c.reason,
                        checks=[dict(name=x.name,value=x.value,reason=x.reason) for x in c.checks]) for k,c in expected]
                    digest=sha256_hex(dict(robot=robot,target=context.target_id,skill=context.skill,conditions=semantic))
                    if digest in seen: continue
                    seen.add(digest)
                    result=SymbolicFeasibilityExplainer().explain(frame,plan)
                    actual=next(c['conditions'] for c in result['controls'] if c['robot_id']==robot)
                    matching=all(a['state']==c.state and a['reason']==c.reason and
                        [{k:x[k] for k in ('name','value','reason')} for x in a['checks']]==
                        [dict(name=x.name,value=x.value,reason=x.reason) for x in c.checks]
                        for a,(_,c) in zip(actual,expected)) and result['rule_truth'] is False
                    for channel,condition in expected:
                        if condition.state!='known_false': continue
                        key=f'{robot}/{context.skill}/{channel}/{condition.reason}'
                        row=strata.setdefault(key,Counter());row['denominator']+=1;row['consistent']+=matching
                    samples.append(dict(id=digest,frame=str(path),frame_sha256=file_sha256(path),
                        robot=robot,target=context.target_id,skill=context.skill,consistent=matching,explanation=result))
    return dict(schema='c3_nsr_illegal_attribution_v1',target=target,scanned_illegal=scanned,
        deduplicated_count=len(samples),required_shortfall=max(0,target-len(samples)),
        status='complete' if len(samples)>=target else 'insufficient_unique_candidates',
        consistency=(sum(x['consistent'] for x in samples)/len(samples) if samples else None),
        denominator=len(samples),strata={k:dict(v,rate=v['consistent']/v['denominator']) for k,v in strata.items()},
        samples=samples,scope='delivered known-false conditions; not execution failure prediction')


def bind_experiment(run,dataset,output,scope,checkpoint_id=None,independence_scope='scene_disjoint'):
    from c3_evaluation_contract import pin_checkpoint
    from c3_nsr_evaluation import validate_binding
    from evaluate_c3_world_model import verify_dataset
    import elements
    run=Path(run);output=Path(output)
    _,manifest=verify_dataset(dataset)
    pin=pin_checkpoint(run,output.with_suffix('.checkpoint'),checkpoint_id)
    integration=json.loads((run/'integration.json').read_text())
    result=dict(schema='c3_nsr_experiment_v1',scope=scope,independence_scope=independence_scope,
        checkpoint_agent_sha256=pin['agent_sha256'],config_sha256=pin['config_sha256'],
        integration_sha256=file_sha256(run/'integration.json'),
        binding_sha256=sha256_hex(integration['nsr_evaluation_binding']),frozen_sha256=manifest['frozen_sha256'],
        abi_sha256={name:file_sha256(run/name) for name in
            ('nsr_schema.json','worker_spec.json','lineage.json','action_input_schema.json')})
    if output.exists(): raise FileExistsError('experiment binding must be new')
    output.write_text(json.dumps(result,indent=2)+'\n')
    try:
        validate_binding(run,pin,output,manifest,dict(elements.Config.load(pin['config_path']).agent))
    except Exception:
        output.unlink()
        raise
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    derive=sub.add_parser('derive')
    for key in ('parent-directory','extended-directory','parent-spec','extended-spec'):
        derive.add_argument('--'+key,type=Path,required=True)
    bind=sub.add_parser('bind')
    bind.add_argument('--run',type=Path,required=True);bind.add_argument('--dataset',type=Path,required=True)
    bind.add_argument('--scope',choices=('dev_engineering_smoke','formal_independent'),required=True)
    bind.add_argument('--checkpoint-id');bind.add_argument('--independence-scope',default='scene_disjoint',choices=('scene_disjoint','task_disjoint'))
    illegal=sub.add_parser('explain-illegal');illegal.add_argument('--directory',type=Path,action='append',required=True)
    illegal.add_argument('--target',type=int,default=500)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.command=='bind':
        result=bind_experiment(args.run,args.dataset,args.output,args.scope,args.checkpoint_id,args.independence_scope)
    elif args.command=='derive':
        from c3_nsr_evaluation import derive_dataset
        result=derive_dataset(args.parent_directory,args.extended_directory,args.parent_spec,args.extended_spec)
    elif args.command=='explain-illegal':
        if args.target<1: parser.error('positive target required')
        result=collect_illegal(args.directory,args.target)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__': main()
