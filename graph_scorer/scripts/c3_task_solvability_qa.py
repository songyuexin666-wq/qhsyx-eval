#!/usr/bin/env python3
"""Fixed-reference, fixed-denominator default-condition solvability evidence.

This is an evidence producer, never a release qualification or model score.
Run each run-episode invocation in its own externally bounded subprocess.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback
import uuid

from c3_benchmark_suites import (condition_spec, digest, file_hash,
    observation_hash, validate_actual_resets, verify_protocol, verify_seal)

SCHEMA = 'c3_default_task_solvability_qa_v3'
REFERENCE_VERSION = 'ready_goal_history_v3'
PRIORITY_RULE = 'semantic_goal_first_stable_public_order'
MAX_SEGMENTS = 64
SOURCE_ROOT = Path(__file__).resolve().parents[2]
RESET_KEYS = ('protocol_episode_id','scene_id','variant_id','episode_seed',
    'semantic_seed','interaction_failure_seed','condition_id','profile',
    'spawn_center_xyz','robot_spawns_xyz','initial_observation_sha256')


def reference_identity(tie_seed):
    if type(tie_seed) is not int or tie_seed<0:
        raise ValueError('tie seed must be a nonnegative integer')
    return dict(method='c3_task_solvability_reference.select_plan',
        boundary='task_completion_aware_QA',tie_seed=tie_seed,
        version=REFERENCE_VERSION,priority_rule=PRIORITY_RULE,
        search_rule='frontier_failure_visit_tiebreak_v1',frontier_cell_m=0.2)


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def assignments(specs):
    """Keep full A60/B120 worker offsets, filtering B only after scheduling."""
    result=[]
    for suite, quota in [('A',60),('B',120)]:
        spec=specs[suite]
        if (spec['kwargs'].get('episode_segments') != MAX_SEGMENTS or
                spec['kwargs'].get('schedule_semantics') != 'benchmark_per_scene_v1'):
            raise ValueError('requires original 64-segment benchmark schedule')
        if suite == 'B':
            condition_spec(spec,'default')  # Native condition cardinality checks.
        scenes=spec['worker_scenes']
        count=quota//len(scenes)
        if len(scenes)!=(10 if suite=='A' else 5) or any(
                len(row['task_variants'])!=count for row in scenes):
            raise ValueError('requires original A60/B120 assignments')
        for offset in range(quota):
            scene=scenes[offset%len(scenes)]
            variant=scene['task_variants'][offset//len(scenes)]
            coverage=[task for task in variant['taskir']['subtasks'] if task['type']=='coverage']
            if not coverage or any(task.get('coverage_target_pct')!=95 for task in coverage):
                raise ValueError('requires original 95 percent coverage')
            if variant['condition_id']!='default':
                if suite=='A': raise ValueError('non-default A assignment')
                continue
            result.append(dict(suite=suite,offset=offset,scene_id=scene['scene_id'],
                protocol_episode_id=variant['protocol_episode_id'],variant=deepcopy(variant)))
    if len(result)!=90 or len({r['protocol_episode_id'] for r in result})!=90:
        raise ValueError('duplicate or missing default episode identities')
    return result


def compare_reset(expected, actual):
    if expected != actual:
        raise ValueError('actual reset differs from sealed reference: '+', '.join(
            key for key in set(expected)|set(actual) if expected.get(key)!=actual.get(key)))


def outcome(reward_row, taskir, *, last, terminal, segments):
    """Validate native task-completion event plus its underlying evidence.

    Reward magnitude is irrelevant. The native completion event requires all
    compiled semantic queries, per-floor coverage and TaskOrderTracker validity.
    """
    if not 1<=segments<=MAX_SEGMENTS or not last:
        raise ValueError('missing original terminal boundary or invalid segment count')
    raw=reward_row['raw']
    if raw['task_completion']==1:
        order=reward_row['task_completion_order']
        required={t['id'] for t in taskir['subtasks']
                  if t['type']=='coverage' or 'semantic_goal' in t}
        floors=reward_row['floor_coverage_fraction']
        if (not terminal or raw['task_failure']!=0 or
                reward_row['failure_reason'] or not reward_row['task_order_valid'] or
                reward_row['task_order_rejected'] or not required <= set(order) or
                any(a not in order or b not in order or order[a]>=order[b]
                    for a,b in taskir['precedence']) or not floors or
                min(floors.values())<.95 or reward_row['minimum_floor_coverage_fraction']<.95):
            raise ValueError('native completion lacks full task/order/floor evidence')
        return dict(status='witness_success',terminal_reason='task_complete')
    reason=reward_row['failure_reason']
    if (raw['task_completion']!=0 or raw['task_failure']!=1 or
            reason not in ('episode_horizon','battery_depleted','no_executable_plan') or
            (reason=='episode_horizon' and (segments!=64 or terminal)) or
            (reason!='episode_horizon' and not terminal)):
        raise ValueError('native terminal reason inconsistent with task outcome')
    return dict(status='unresolved',terminal_reason=reason)


def inventory(directory):
    directory=Path(directory)
    result={}
    for path in sorted(directory.rglob('*')):
        if path.is_symlink(): raise ValueError('symlink artifact is not permitted')
        if path.is_file(): result[str(path.relative_to(directory))]=file_hash(path)
    return result


def validate_inventory(directory, files):
    directory=Path(directory).resolve()
    for name, expected in files.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or not rel.parts:
            raise ValueError('unsafe artifact path')
        path=directory/rel
        if any(p.is_symlink() for p in [path,*path.parents] if p!=directory.parent):
            raise ValueError('symlink artifact is not permitted')
        if not path.is_file() or file_hash(path)!=expected:
            raise ValueError('artifact hash mismatch: '+name)


def source_identity(commit=None, tree=None):
    if (commit is None)!=(tree is None): raise ValueError('commit and tree are paired')
    if commit is None:
        # Never let git search parent repositories when running an archive.
        if not (SOURCE_ROOT/'.git').exists():
            raise ValueError('source archive requires explicit --source-commit and --source-tree')
        def git(*args):
            return subprocess.check_output(['git','-C',str(SOURCE_ROOT),*args],text=True).strip()
        commit,tree=git('rev-parse','HEAD'),git('rev-parse','HEAD^{tree}')
        if git('status','--porcelain','--','graph_scorer','third_party'):
            raise ValueError('commit source changes before freezing reference')
    if any(re.fullmatch('[0-9a-f]{40}',str(v)) is None for v in (commit,tree)):
        raise ValueError('source commit/tree must be immutable SHA-1 identities')
    files={}
    for base in ('graph_scorer','third_party'):
        for path in sorted((SOURCE_ROOT/base).rglob('*')):
            if path.is_symlink(): raise ValueError('source symlink not permitted')
            if path.is_file() and path.suffix in ('.py','.json','.yaml','.yml','.toml'):
                files[str(path.relative_to(SOURCE_ROOT))]=file_hash(path)
    return dict(commit=commit,tree=tree,files=files)


def load_contract(protocol, seal):
    protocol=Path(protocol).resolve(); seal=Path(seal).resolve()
    manifest=verify_protocol(protocol); physical=verify_seal(seal)
    if (Path(physical['protocol_path']).resolve()!=protocol or
            physical['protocol_sha256']!=manifest['protocol_sha256'] or
            manifest['maximum_segments']!=64):
        raise ValueError('seal/protocol mismatch')
    specs={s:read(protocol/f'suite_{s}.json') for s in ('A','B')}
    rows=assignments(specs)
    resets={}
    # Locate captures through the sealed files, never an unbound caller path.
    for suite in ('A','B'):
        captures=[]
        for name in physical['files']:
            path=Path(name)
            if path.name!='summary.json': continue
            summary=read(path)
            if summary.get('suite')==suite and summary.get('kind')=='initial_reset_capture':
                record_path=path.parent/'resets.json'
                if str(record_path) not in physical['files'] or summary[
                        'reset_records_sha256']!=file_hash(record_path):
                    raise ValueError('reset capture is not bound to seal')
                records=read(record_path);validate_actual_resets(specs[suite],records)
                captures.append(records)
        if len(captures)!=1: raise ValueError('requires one sealed reset capture per suite')
        for record in captures[0]:
            resets[record['protocol_episode_id']]={key:record[key] for key in RESET_KEYS}
    for row in rows: row['expected_reset']=resets[row['protocol_episode_id']]
    identity=dict(protocol_path=str(protocol),protocol_sha256=manifest['protocol_sha256'],
        protocol_file_sha256=file_hash(protocol/'protocol.json'),seal_path=str(seal),
        seal_sha256=physical['seal_sha256'],seal_file_sha256=file_hash(seal))
    return identity,specs,rows


def prepare(protocol, seal, output, tie_seed, source_commit=None, source_tree=None):
    output=Path(output).resolve()
    identity,_,rows=load_contract(protocol,seal)
    physical=read(seal)
    protected=[Path(protocol).resolve(),Path(seal).resolve(),
               *(Path(p).resolve() for p in physical['files'])]
    workspace=Path(protocol).resolve().parent.parent
    if workspace not in output.parents:
        raise ValueError('batch output must remain inside protocol workspace')
    if output.exists() or any(p==output or output in p.parents or p in output.parents for p in protected):
        raise ValueError('batch output must be new and outside sealed artifacts')
    reference=reference_identity(tie_seed)
    source=source_identity(source_commit,source_tree)
    batch=dict(schema=SCHEMA,contract=identity,source=source,expected=rows,
        reference=reference,
        maximum_segments=64,minimum_floor_coverage=.95,formal_ready=False)
    batch['batch_sha256']=digest(batch)
    output.mkdir(parents=True)
    write_new(output/'batch.json',batch)
    return batch


def load_batch(directory):
    directory=Path(directory)
    if any(p.is_symlink() for p in [directory,*directory.parents]) or (directory/'batch.json').is_symlink():
        raise ValueError('symlink batch is not permitted')
    batch=read(directory/'batch.json'); body=deepcopy(batch)
    if digest({k:v for k,v in body.items() if k!='batch_sha256'})!=batch['batch_sha256']:
        raise ValueError('batch hash mismatch')
    contract,specs,expected=load_contract(batch['contract']['protocol_path'],batch['contract']['seal_path'])
    if (contract!=batch['contract'] or expected!=batch['expected'] or
            source_identity(batch['source']['commit'],batch['source']['tree'])!=batch['source'] or
            batch['schema']!=SCHEMA or batch['maximum_segments']!=64 or
            batch['minimum_floor_coverage']!=.95 or batch['formal_ready'] is not False or
            batch['reference']!=reference_identity(batch['reference'].get('tie_seed'))):
        raise ValueError('source/protocol/reference identity changed')
    return batch,specs


def count_results(expected, results, require_full=False):
    ids=[r['protocol_episode_id'] for r in results]
    wanted=[r['protocol_episode_id'] for r in expected]
    if len(ids)!=len(set(ids)) or set(ids)-set(wanted):
        raise ValueError('duplicate or foreign episode artifacts')
    missing=[key for key in wanted if key not in ids]
    if require_full and missing: raise ValueError('missing expected episode artifacts')
    counts=dict(witness_success=0,unresolved=0,operational_error=0,missing=len(missing))
    for row in results:
        if row['status'] not in counts or row['status']=='missing':
            raise ValueError('invalid outcome status')
        counts[row['status']]+=1
    return dict(expected_episodes=len(wanted),counts=counts,missing=missing,
        complete_identity_coverage=not missing,formal_ready=False,
        interpretation='successful trajectories are witnesses; other cases remain unresolved')


def episode_directory(batch_dir, batch, episode_id):
    ids=[r['protocol_episode_id'] for r in batch['expected']]
    if episode_id not in ids: raise ValueError('foreign episode ID')
    return Path(batch_dir)/'episodes'/f'{ids.index(episode_id):03d}'


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def validate_episode(directory, batch, assignment):
    directory=Path(directory)
    if directory.is_symlink() or (directory/'summary.json').is_symlink():
        raise ValueError('symlink episode')
    summary=read(directory/'summary.json');body=deepcopy(summary)
    claimed=body.pop('summary_sha256')
    if (digest(body)!=claimed or summary['batch_sha256']!=batch['batch_sha256'] or summary[
            'assignment']!=assignment or summary['complete'] is not True or
            any(summary.get(k)!=batch[k] for k in ('source','contract','reference')) or
            summary.get('formal_ready') is not False):
        raise ValueError('episode summary identity mismatch')
    validate_inventory(directory,summary['files'])
    actual=inventory(directory);actual.pop('summary.json',None)
    if actual!=summary['files']: raise ValueError('unbound or missing episode artifacts')
    if summary['status']!='operational_error':
        compare_reset(assignment['expected_reset'],summary['actual_reset'])
        if set(summary['native'])!={'rewards','transitions','actions','execution_receipts','observations'}:
            raise ValueError('incomplete native ledger references')
        for key,name in summary['native'].items():
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts or not rel.parts or (
                    key!='observations' and name not in summary['files']):
                raise ValueError('unsafe or unbound native ledger reference')
        rewards=json_lines(directory/summary['native']['rewards'])
        transitions=json_lines(directory/summary['native']['transitions'])
        actions=json_lines(directory/summary['native']['actions'])
        decisions=json_lines(directory/'decisions.jsonl')
        receipts=json_lines(directory/summary['native']['execution_receipts'])
        n=summary['segments']
        if not len(rewards)==len(transitions)==len(actions)==len(decisions)==n or len(receipts)!=3*n:
            raise ValueError('incomplete native evidence chain')
        for i,(transition,action,decision) in enumerate(zip(transitions,actions,decisions)):
            before=read(directory/summary['native']['observations']/f'observe_{i:06d}'/'observation.json')
            after=read(directory/summary['native']['observations']/f'observe_{i+1:06d}'/'observation.json')
            if (before['observation_sha256']!=transition['before_observation'] or
                    after['observation_sha256']!=transition['after_observation'] or
                    before['plan_menu'][decision['selected_slot']]!=decision['selected_plan']):
                raise ValueError('native persisted observation/menu mismatch')
            if any(receipt['plan_id']!=transition['plan']['plan_id'] or
                   receipt['episode_id']!=transition['episode_id'] for receipt in receipts[3*i:3*i+3]):
                raise ValueError('native execution receipt identity mismatch')
            if (transition['segment']!=i or action['segment']!=i or decision['step']!=i or
                    action['requested_slot']!=decision['selected_slot'] or action['invalid_proposal'] or
                    action['executed_plan_id']!=decision['selected_plan']['plan_id'] or
                    transition['plan']!=decision['selected_plan'] or
                    transition['before_observation']!=decision['boundary_sha256'] or
                    action['observation_sha256']!=decision['boundary_sha256'] or
                    (i and transitions[i-1]['after_observation']!=transition['before_observation']) or
                    (i<n-1 and (transition['terminated'] or transition['truncated']))):
                raise ValueError('native action/observation chain mismatch')
        end=transitions[-1]
        verified=outcome(rewards[-1],assignment['variant']['taskir'],
            last=end['terminated'] or end['truncated'],terminal=end['terminated'],segments=n)
        if any(summary[k]!=v for k,v in verified.items()):
            raise ValueError('outcome attribution changed')
    elif not summary.get('error'):
        raise ValueError('operational error must retain diagnostic')
    return summary


def summarize(directory, require_full=False):
    directory=Path(directory);batch,_=load_batch(directory);results=[]
    root=directory/'episodes'
    allowed={f'{i:03d}':row for i,row in enumerate(batch['expected'])}
    if root.exists():
        if root.is_symlink(): raise ValueError('symlink episodes directory')
        for path in sorted(root.iterdir()):
            if path.is_symlink(): raise ValueError('symlink episode')
            if path.name not in allowed or not path.is_dir():
                raise ValueError('foreign episode artifact')
            if not (path/'summary.json').is_file():
                # Interrupted process remains visible as operational failure.
                results.append(dict(protocol_episode_id=allowed[path.name]['protocol_episode_id'],
                    status='operational_error',terminal_reason='incomplete_attempt',
                    artifacts=inventory(path),attempt_path=str(path)))
            else:
                row=validate_episode(path,batch,allowed[path.name])
                results.append(dict(protocol_episode_id=row['assignment']['protocol_episode_id'],
                    status=row['status'],terminal_reason=row['terminal_reason'],
                    summary_sha256=row['summary_sha256'],summary_file_sha256=file_hash(path/'summary.json'),
                    files=row['files'],attempt_path=str(path)))
    result=dict(batch_sha256=batch['batch_sha256'],attempts=results,
                **count_results(batch['expected'],results,require_full))
    result['inventory_sha256']=digest(result)
    write_new(directory/f'inventory_{uuid.uuid4().hex}.json',result)
    return result


def reference_view(metadata, taskir, completed):
    """Only delivered menu/graph, public TaskIR and user-approved completion.

    Completed coverage remains bound in the native menu, so the explicit QA
    completion extension is necessary; this is not an equal-observation model
    baseline. The facade cannot access simulator positions, maps or outcomes.
    """
    from types import SimpleNamespace as NS
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.planning.hetero_graph import BINDING_FEATURE_LAYOUT
    tasks=[t['id'] for t in taskir['subtasks']]
    # QA-only stable partition; never mutate public TaskIR or delivered plans.
    # Include goal-specific inspection/navigation, not only interaction arms.
    priority=[t['id'] for t in taskir['subtasks'] if 'semantic_goal' in t]
    priority += [t['id'] for t in taskir['subtasks'] if 'semantic_goal' not in t]
    completed=set(completed)
    if len(tasks)!=len(set(tasks)) or not completed<=set(tasks):
        raise ValueError('unknown or duplicate public task identity')
    predecessors={task:set() for task in tasks}
    for a,b in taskir['precedence']:
        if a not in predecessors or b not in predecessors:
            raise ValueError('unknown public precedence identity')
        predecessors[b].add(a)
    ready={task:predecessors[task]<=completed for task in tasks}
    bindings={}
    for row in metadata['hetero_graph']['binding_contexts']:
        key,task=row['binding_id'],row['source_task_id']
        if key in bindings or (task and task not in ready):
            raise ValueError('duplicate binding or unknown source task')
        if task and bool(row['x'][BINDING_FEATURE_LAYOUT.index('precedence_ready')])!=ready[task]:
            raise ValueError('delivered binding readiness differs from public task state')
        bindings[key]=NS(binding_id=key,source_task_id=task)
    plans=[]
    ids=set()
    for plan in metadata['plan_menu']:
        if plan['plan_id'] in ids: raise ValueError('duplicate delivered plan identity')
        ids.add(plan['plan_id']); controls=[]
        for control in plan['controls']:
            if control.get('binding_id') and control['binding_id'] not in bindings:
                raise ValueError('menu references foreign delivered binding')
            controls.append(NS(arm=RequestArm(control['arm']),
                               binding_id=control.get('binding_id')))
        plans.append(NS(plan_id=plan['plan_id'],controls=tuple(controls)))
    if not plans: raise ValueError('empty delivered menu')
    view=NS(decision=NS(plan_menu=tuple(plans),planning_snapshot=NS(bindings=tuple(bindings.values()))),
        runtime=NS(parse_result=NS(mission=NS(subtasks=tuple(NS(task_id=t) for t in priority)))),
        task_order=NS(completed_task_ids=frozenset(completed),ready=lambda task:ready[task]))
    audit=dict(public_task_order=tasks,reference_priority_order=priority,
        reference_version=REFERENCE_VERSION,priority_rule=PRIORITY_RULE,
        completed_task_ids=sorted(completed),ready=ready,
        read_fields=['boundary.plan_menu','boundary.hetero_graph.binding_contexts',
                     'public_taskir.subtasks','public_taskir.precedence',
                     'QA_extension.task_order.completed_task_ids'],
        reference_scope='task_completion_aware_QA')
    return view,audit


def select_reference(metadata, taskir, completed, *, seed, step, memory=None):
    from c3_task_solvability_reference import select_plan
    view,audit=reference_view(metadata,taskir,completed)
    slot,exploration=select_plan(metadata,view,seed=seed,step=step,memory=memory)
    audit['exploration']=exploration
    audit['read_fields'] += ['boundary.hetero_graph.node_sets',
        'boundary.hetero_graph.edge_sets','reference.own_selected_frontier_actions']
    return int(slot),audit


def actual_reset(env, spec, observation):
    from c3_dreamerv3_worker import worker_metadata
    meta=worker_metadata(env,spec); assignment=meta['scene_assignment']
    row={key:meta[key] for key in ('episode_seed','semantic_seed','interaction_failure_seed',
                                  'spawn_center_xyz','robot_spawns_xyz')}
    row.update({key:assignment[key] for key in
                ('protocol_episode_id','scene_id','variant_id','condition_id')})
    row['profile']={**{'semantic_'+k:v for k,v in meta['semantic_noise'].items()},
                    'interaction_failure_probability':meta['interaction_failure_probability']}
    row['initial_observation_sha256']=observation_hash(observation)
    return row


def run_episode(batch_dir, episode_id):
    """Exactly one attempt; caller must supply process timeout/resource limits."""
    batch_dir=Path(batch_dir);batch,specs=load_batch(batch_dir)
    batch_dir=batch_dir.resolve()
    directory=episode_directory(batch_dir,batch,episode_id)
    assignment=next(row for row in batch['expected'] if row['protocol_episode_id']==episode_id)
    if directory.exists():
        return dict(resumed=True,**validate_episode(directory,batch,assignment))
    directory.parent.mkdir(exist_ok=True)
    if directory.parent.is_symlink(): raise ValueError('symlink episode root')
    directory.mkdir()
    write_new(directory/'attempt.json',dict(batch_sha256=batch['batch_sha256'],assignment=assignment))
    env=None; summary=dict(batch_sha256=batch['batch_sha256'],assignment=assignment,
        source=batch['source'],contract=batch['contract'],reference=batch['reference'],
        complete=True,segments=0,actual_reset=None,native={},formal_ready=False)
    try:
        import numpy as np
        from c3_dreamerv3_habitat_env import make_env
        from train_c3_dreamerv3_official import worker_specs
        spec=worker_specs(specs[assignment['suite']],1,output_root=directory/'runtime')[0]
        spec['kwargs']['episode_index_offset']=assignment['offset']
        write_new(directory/'worker_spec.json',spec)
        env=make_env(**spec['kwargs'])
        obs=env.reset()
        summary['actual_reset']=actual_reset(env,spec,obs)
        compare_reset(assignment['expected_reset'],summary['actual_reset'])
        reference_memory={}
        for step in range(MAX_SEGMENTS):
            if bool(obs['is_last']): raise ValueError('unexpected initial terminal boundary')
            env.boundary.validate()
            slot,audit=select_reference(env.boundary.metadata,assignment['variant']['taskir'],
                env.provider.task_order.completed_task_ids,
                seed=batch['reference']['tie_seed'],step=step,memory=reference_memory)
            selected=env.boundary.metadata['plan_menu'][slot]
            record=dict(step=step,selected_slot=slot,selected_plan=selected,
                observation_sha256=observation_hash(obs),boundary_sha256=env.boundary.identity,
                task_state=audit,delivered_graph=env.boundary.metadata['hetero_graph'],
                delivered_skill_state=env.boundary.metadata['skill_state'],
                # Coverage outcome is evidence only, never passed to selector.
                previous_reward_ledger_segments=step)
            with (directory/'decisions.jsonl').open('a') as stream:
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            obs=env.step(dict(reset=np.asarray(False),plan=np.asarray(slot,np.int32)))
            summary['segments']=step+1
            if bool(obs['is_last']): break
        runtime=Path(spec['kwargs']['output'])
        native=dict(rewards=runtime/'segment_rewards.jsonl',
                    transitions=env.writer.directory/'transitions.jsonl',
                    actions=env.writer.directory/'policy_actions.jsonl',
                    execution_receipts=runtime/'execution_receipts.jsonl',
                    observations=env.writer.directory)
        summary['native']={k:str(v.relative_to(directory)) for k,v in native.items()}
        rewards=json_lines(native['rewards'])
        summary.update(outcome(rewards[-1],assignment['variant']['taskir'],
            last=bool(obs['is_last']),terminal=bool(obs['is_terminal']),segments=summary['segments']))
    except Exception:
        summary.update(status='operational_error',terminal_reason='exception',error=traceback.format_exc())
    finally:
        if env is not None:
            try: env.close()
            except Exception:
                summary.update(status='operational_error',terminal_reason='close_error',
                    error=summary.get('error','')+'\n'+traceback.format_exc())
    summary['files']=inventory(directory)
    summary['summary_sha256']=digest(summary)
    write_new(directory/'summary.json',summary)
    return validate_episode(directory,batch,assignment)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare')
    for name in ('protocol','seal','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--tie-seed',type=int,required=True)
    p.add_argument('--source-commit');p.add_argument('--source-tree')
    p=commands.add_parser('run-episode')
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--episode-id',required=True)
    p=commands.add_parser('summarize')
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--require-full',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':
        value=prepare(args.protocol,args.seal,args.output,args.tie_seed,args.source_commit,args.source_tree)
        result=dict(batch_sha256=value['batch_sha256'],expected_episodes=len(value['expected']))
    elif args.command=='run-episode':
        value=run_episode(args.batch,args.episode_id)
        result={k:value[k] for k in ('status','terminal_reason','segments','summary_sha256')}
        if value.get('resumed'):result['resumed']=True
    else:
        value=summarize(args.batch,args.require_full)
        result={k:value[k] for k in ('expected_episodes','counts','complete_identity_coverage','inventory_sha256')}
    print(json.dumps(result,ensure_ascii=False))
    if args.command=='run-episode' and value['status']=='operational_error': return 2
    return 0


if __name__=='__main__':
    sys.exit(main())
