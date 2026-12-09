#!/usr/bin/env python3
"""Prospective B1 protocol preparation and real-reset capture (never model scores)."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time

SCHEMA = 'c3_b1_suite_protocol_v1'
SCHEDULE = 'benchmark_per_scene_v1'
A_SELECTION_SEED = 20261208
DEFAULT = dict(semantic_miss_probability=.15, semantic_position_std_m=.08,
    semantic_confidence_mean=.85, semantic_confidence_std=.08,
    semantic_max_delay_segments=2, semantic_stale_after_segments=8,
    interaction_failure_probability=0.)
PROFILES = dict(default=DEFAULT, miss={**DEFAULT,'semantic_miss_probability':.35},
    delay={**DEFAULT,'semantic_max_delay_segments':5},
    interaction_failure={**DEFAULT,'interaction_failure_probability':.10})
B_SCENES = ('apt_0','apt_2','apt_3','apt_4','g1_simple_two_floor_elevator')

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(canonical([SCHEMA,*parts])).digest()[:4],'big')

def scheduled_variants(suite, scene_id, programs):
    if suite not in ('A','B') or len(programs)!=2:
        raise ValueError('suite requires exactly two task programs')
    rows=[]
    for task,program in enumerate(programs):
        for reset in range(3):
            reset_seed=seed_for(suite,scene_id,task,reset,'physical_reset')
            for condition in (PROFILES if suite=='B' else ('default',)):
                identity=f'{suite}:{scene_id}:t{task}:r{reset}:{condition}'
                row=deepcopy(program)
                row.update(PROFILES[condition])
                row.update(protocol_episode_id=identity,task_index=task,reset_index=reset,
                    condition_id=condition,reset_seed=reset_seed,
                    semantic_seed=seed_for(identity,'semantic_noise'),
                    interaction_failure_seed=seed_for(identity,'interaction_failure'))
                # Search from a seed-selected distinct body-safe location in A.
                # B retains the established facility anchor; team placement is seeded.
                if suite=='A':
                    row['spawn_center_xyz']=None
                rows.append(row)
    return rows

def door_programs(scene_id):
    from c3_dreamerv3_scene_pool import _replicacad_door_task
    original=_replicacad_door_task(scene_id)
    programs=[]
    for reopen in (False,True):
        row=deepcopy(original); task=row['taskir']
        close=dict(id='close_shared_door',type='manipulate',priority=3,
                   semantic_goal=dict(target_kind='structure_class',operation='close',
                                      quantifier='any',label='房间门'))
        task['subtasks'].append(close)
        task['precedence'].append(['inspect_behind_door','close_shared_door'])
        if reopen:
            last=deepcopy(close); last['id']='reopen_shared_door'
            last['semantic_goal']['operation']='open'
            task['subtasks'].append(last)
            task['precedence'].append(['close_shared_door','reopen_shared_door'])
        row['variant_id']=f'{scene_id}:b1:open_inspect_close'+('_open' if reopen else '')
        row['instruction']=('对房间门依次执行打开、巡检后关闭'+('、再次打开' if reopen else '')+
            '；巡检需让轮式车到达门后巡检标记；探索全部可达区域且覆盖率达到95%，保持团队通信连接')
        programs.append(row)
    return programs

def elevator_programs(root, scene_id='g1_simple_two_floor_elevator'):
    from c3_dreamerv3_scene_pool import _elevator_task_variants
    base=_elevator_task_variants(Path(root),scene_id)[1]
    targets=[deepcopy(t) for t in base['skill_targets'] if t['kind']=='button']
    # Physical CALL panels (one per floor) and direction buttons are reused.
    programs=[]
    for order in ((1,0,1),(1,0,1,0)):
        row=deepcopy(base)
        row['skill_targets']=deepcopy(targets)
        task=row['taskir']
        task['subtasks']=[deepcopy(t) for t in task['subtasks']
                          if t['type'] in ('coverage','comm_relay')]
        task['precedence']=[]
        previous=None; current=0
        for leg,destination in enumerate(order):
            for action in ('call','select'):
                target=next(t for t in targets if t['facility']['action']==action
                            and t['facility']['served_floor']==current)
                subtask=dict(id=f'{action}_leg{leg}',type='manipulate',priority=3,
                    floor=current,semantic_goal=dict(target_kind='structure_class',
                    operation='press',quantifier='any',label=target['label']))
                task['subtasks'].append(subtask)
                if previous:
                    task['precedence'].append([previous,subtask['id']])
                previous=subtask['id']
            current=destination
        row['variant_id']=f'{scene_id}:b1:0_'+'_'.join(map(str,order))
        # Each label occurs once; the sequence references floors, not aliases.
        row['instruction']=('探索全部楼层且每层覆盖率达到95%；可用按钮为'+
            '、'.join(t['label'] for t in targets)+'；依次按所在楼层呼叫和相应方向按钮，'+
            '按楼层编号完成0→'+'→'.join(map(str,order))+'；保持团队通信连接')
        programs.append(row)
    return programs

def candidate_order(rows):
    return sorted(rows,key=lambda r:(digest([SCHEMA,A_SELECTION_SEED,
                  'A_candidate_order',r['scene_id']]),r['scene_id']))

def select_candidates(rows, count=10):
    qualified=[r for r in candidate_order(rows) if r.get('qualified')]
    if len({r['scene_id'] for r in qualified})!=len(qualified):
        raise ValueError('duplicate candidate scene')
    if len(qualified)<count:
        raise ValueError(f'need {count} physics-qualified scenes, found {len(qualified)}')
    return qualified[:count]

def validate_novelty(rows, sources, *, scope):
    from c3_holdout_audit import _task_identity
    def identities(row):
        return [_task_identity({**row,**v}) for v in row.get('task_variants',[{}])]
    if scope=='scene_disjoint':
        ids={r['scene_id'] for r in sources}
        hashes={r['scene_sha256'] for r in sources if r.get('scene_sha256')}
        geometry={r['geometry_sha256'] for r in sources if r.get('geometry_sha256')}
        paths={str(Path(r['scene']).resolve()) for r in sources if r.get('scene')}
        if any(r['scene_id'] in ids or r.get('scene_sha256') in hashes or r.get('geometry_sha256') in geometry or
               (r.get('scene') and str(Path(r['scene']).resolve()) in paths) for r in rows):
            raise ValueError('scene identity overlap')
    elif scope=='task_disjoint':
        known={v for r in sources for v in identities(r)}
        if any(v in known for r in rows for v in identities(r)):
            raise ValueError('normalized task identity overlap')
    else:
        raise ValueError('unknown novelty scope')
    return [dict(scene_id=r['scene_id'],task_signatures=sorted(set(identities(r)))) for r in rows]

def prepare(workspace, training_spec, output):
    from c3_dreamerv3_scene_pool import load_scene_pool, _mp3d_task_variants
    from c3_holdout_audit import _scene_identity
    from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
    from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_ABI
    workspace,output=Path(workspace).resolve(),Path(output).resolve()
    if workspace not in output.parents or output.exists():
        raise ValueError('output must be a new directory under workspace')
    source=json.loads(Path(training_spec).read_text())
    # Include declared train and Dev inventories; unused legacy teacher ancestry
    # is deliberately not asserted to be consumed by prospective scratch runs.
    pool=load_scene_pool(source['scene_manifest'])
    root=Path(source['scene_manifest']).parent
    for row in pool:
        row['scene_sha256']=file_hash(row['scene'])
        identity=_scene_identity(row)
        row['geometry_sha256']=identity[2]
        row['asset_dependencies_sha256']=identity[3]
    result_root=workspace/'results'
    evidence={name:result_root/path for name,path in dict(
        route='mp3d_pair_route_precheck.json',render='candidate_render_qa/summary.json',
        assets='mp3d_ycb_asset_inventory.json',
        navmesh='mp3d_candidate_navmesh_inventory.json').items()}
    route,render,assets,navmesh=[json.loads(evidence[k].read_text())
                                for k in ('route','render','assets','navmesh')]
    candidate_ids={r['scene_id'] for r in route['rows']}
    if (len(route['rows'])!=22 or len(candidate_ids)!=22 or
            candidate_ids!={r['scene_id'] for r in render['rows']} or
            candidate_ids!={r['scene_id'] for r in navmesh['rows']}):
        raise ValueError('physical QA requires the complete 22-candidate inventory')
    rendered={r['scene_id']:r for r in render['rows']}
    inventoried={r['scene_id']:r for r in assets['rows']}
    geometry={r['scene_id']:r for r in navmesh['rows']}
    screening=dict(schema='c3_mp3d_body_reachable_pairs_v1',
                   episode_dataset_sha256=route['episode_dataset_sha256'],scenes={})
    qa=[]
    for r in sorted(route['rows'],key=lambda r:r['scene_id']):
        sid=r['scene_id']; reasons=[]
        rr=rendered[sid]
        render_result=json.loads(Path(rr['result']).read_text())
        if rr['returncode']!=0 or render_result['status']!='loaded_rendered':
            reasons.append('render_or_navmesh_failed')
        if not r.get('pair'):
            reasons.append('no_G1_body_clear_endpoint_and_route_pair')
        else:
            inv=inventoried.get(sid)
            if not inv or not inv['all_files_exist']:
                reasons.append('missing_YCB_asset_inventory')
            else:
                checks=[(inv['config_path'],inv['config_sha256'])]+[
                    (a['path'],a['sha256']) for a in inv['assets']]
                if any(file_hash(p)!=h for p,h in checks):
                    raise ValueError(f'asset inventory changed: {sid}')
        geo=geometry[sid]
        if not Path(geo['scene']).is_file() or not Path(geo['navmesh']).is_file():
            raise FileNotFoundError(f'candidate assets missing: {sid}')
        scene_hash=file_hash(geo['scene'])
        if scene_hash!=render_result['scene_sha256']:
            raise ValueError(f'render geometry changed: {sid}')
        qa.append(dict(scene_id=sid,qualified=not reasons,reasons=reasons,
            scene=geo['scene'],navmesh=geo['navmesh'],scene_sha256=scene_hash,
            navmesh_sha256=file_hash(geo['navmesh']),
            render_evidence=dict(path=rr['result'],sha256=file_hash(rr['result'])),
            pair=r.get('pair')))
        if r.get('pair'):
            screening['scenes'][sid]=r['pair']
    selected=select_candidates(qa)
    output.mkdir(parents=True)
    write_json(output/'screening.json',screening)
    a=[]
    for candidate in selected:
        sid=candidate['scene_id']
        programs=_mp3d_task_variants(root,sid,screening_path=output/'screening.json')
        a.append(dict(scene_id=sid,scene=candidate['scene'],navmesh=candidate['navmesh'],
            scene_sha256=candidate['scene_sha256'],
            geometry_sha256=_scene_identity(candidate)[2],
            task_variants=scheduled_variants('A',sid,programs)))
    b=[]
    for sid in B_SCENES:
        row=deepcopy(next(r for r in pool if r['scene_id']==sid))
        programs=elevator_programs(root) if sid==B_SCENES[-1] else door_programs(sid)
        row['task_variants']=scheduled_variants('B',sid,programs)
        b.append(row)
    novelty=dict(A=validate_novelty(a,pool,scope='scene_disjoint'),
                 B=validate_novelty(b,pool,scope='task_disjoint'))
    for row in a+b:
        for variant in row['task_variants']:
            TaskIRPipeline().compile_taskir(variant['taskir'],variant['instruction'])
    for suite,rows in (('A',a),('B',b)):
        kwargs=deepcopy(source['kwargs'])
        kwargs.update(episode_segments=64,candidate_abi=SEMANTIC_ABI,
            schedule_semantics=SCHEDULE,output=str(workspace/'results'/f'suite_{suite}_runtime'))
        spec=dict(qualification=source['qualification'],factory=source['factory'],
                  worker_scenes=rows,kwargs=kwargs)
        write_json(output/f'suite_{suite}.json',spec)
    write_json(output/'declared_train_dev.json',dict(worker_scenes=pool,
        training_spec=dict(path=str(training_spec),sha256=file_hash(training_spec)),
        excluded_dev_scene_ids=source.get('exclude_scene_ids',[])))
    write_json(output/'candidate_qa.json',dict(rows=qa,selected=[r['scene_id'] for r in selected],
        selection_rule='registered SHA256 order, filter physics-qualified; no learned scores',
        selection_seed=A_SELECTION_SEED,
        ordering_algorithm='SHA256(canonical([schema,seed,A_candidate_order,scene_id])), scene_id tie-break',
        candidate_order=[r['scene_id'] for r in candidate_order(qa)],
        scope='Existing RGBD/NavMesh+sampled G1 body-route+YCB file inventory; high-level PICK/PLACE'))
    manifest=dict(schema=SCHEMA,status='prospective_protocol',
        formal_independence='pending_actual_new_run_and_teacher_ancestry',
        suites=dict(A=dict(episodes=60,scope='scene_disjoint'),
                    B=dict(episodes=120,scope='known_scene_task_and_perturbation_disjoint')),
        gamma=.997,maximum_segments=64,profiles=PROFILES,
        candidate_selection_seed=A_SELECTION_SEED,
        training_contract=dict(initialization='scratch',teachers='new_auditable_only',
            legacy_5k_consumed=False,formal_training_owner='玥鑫',forecast_owner='瑞鸿'),
        novelty=novelty,evidence={k:dict(path=str(p),sha256=file_hash(p))
                                 for k,p in evidence.items()},
        files={p.name:file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    manifest['protocol_sha256']=digest(manifest)
    write_json(output/'protocol.json',manifest)
    return manifest

def verify_protocol(path):
    path=Path(path); manifest=json.loads((path/'protocol.json').read_text())
    body=deepcopy(manifest); expected=body.pop('protocol_sha256')
    if digest(body)!=expected:
        raise ValueError('protocol hash mismatch')
    for name,h in manifest['files'].items():
        if file_hash(path/name)!=h:
            raise ValueError(f'sealed file hash mismatch: {name}')
    return manifest

def validate_actual_resets(spec, records):
    expected={v['protocol_episode_id']:(r,v) for r in spec['worker_scenes']
              for v in r['task_variants']}
    if len(records)!=len(expected) or {r['protocol_episode_id'] for r in records}!=set(expected):
        raise ValueError('actual reset exact quota mismatch')
    pairs={}
    for record in records:
        scene,variant=expected[record['protocol_episode_id']]
        if record['scene_id']!=scene['scene_id'] or record['episode_seed']!=variant['reset_seed']:
            raise ValueError('actual reset assignment mismatch')
        for key in ('semantic_seed','interaction_failure_seed','condition_id'):
            if record[key]!=variant[key]:
                raise ValueError(f'actual {key} mismatch')
        if record['profile']!={k:variant[k] for k in DEFAULT}:
            raise ValueError('actual profile mismatch')
        if not record.get('initial_observation_sha256') or not record.get('robot_spawns_xyz'):
            raise ValueError('missing actual reset evidence')
        key=(scene['scene_id'],variant['task_index'],variant['reset_index'])
        physical={k:record[k] for k in ('episode_seed','spawn_center_xyz','robot_spawns_xyz')}
        if key in pairs and pairs[key]!=physical:
            raise ValueError('conditions have unpaired actual poses')
        pairs[key]=physical
    return dict(episodes=len(records),physical_pairs=len(pairs),exact_quota=True)

def observation_hash(observation):
    from c3_evaluation_contract import observation_sha256
    return observation_sha256(observation, [k for k in observation if not k.startswith('log/')])


def capture(protocol, suite, output, *, smoke=False):
    import numpy as np
    from c3_dreamerv3_habitat_env import make_env
    from train_c3_dreamerv3_official import worker_specs
    from c3_dreamerv3_worker import worker_metadata
    from evaluate_c3_world_model import choose_observed_plan
    protocol=Path(protocol); manifest=verify_protocol(protocol)
    output=Path(output).resolve()
    if output.exists() or protocol.resolve()==output or protocol.resolve() in output.parents:
        raise ValueError('capture output must be new and outside sealed protocol')
    output.mkdir(parents=True)
    spec=json.loads((protocol/f'suite_{suite}.json').read_text())
    kwargs=worker_specs(spec,1,output_root=output/'runtime')[0]['kwargs']
    env=make_env(**kwargs); records=[]; started=time.monotonic()
    try:
        total=3 if smoke else manifest['suites'][suite]['episodes']
        for i in range(total):
            obs=env.reset()
            meta=worker_metadata(env,spec); assignment=meta['scene_assignment']
            row={k:meta[k] for k in ('episode_seed','spawn_center_xyz','robot_spawns_xyz')}
            row.update(protocol_episode_id=assignment['protocol_episode_id'],
                scene_id=assignment['scene_id'],variant_id=assignment['variant_id'],
                semantic_seed=env.provider.semantic_seed,
                interaction_failure_seed=env.provider.interaction_failure_seed,
                condition_id=assignment['condition_id'],
                profile={**{'semantic_'+k:v for k,v in env.provider.semantic_noise.canonical().items()},
                         'interaction_failure_probability':env.provider.interaction_failure_probability},
                initial_observation_sha256=observation_hash(obs),segments=0)
            if smoke:
                rewards=[]
                while not bool(obs['is_last']):
                    slot=choose_observed_plan(obs,len(rewards),0,assignment['reset_seed'])
                    obs=env.step(dict(reset=np.asarray(False),plan=np.asarray(slot,np.int32)))
                    rewards.append(float(obs['reward']))
                row.update(segments=len(rewards),discounted_return=sum(
                    .997**j*r for j,r in enumerate(rewards)),
                    terminal=bool(obs['is_terminal']),truncated=not bool(obs['is_terminal']))
            records.append(row)
            write_json(output/'resets.json',records)
        result=dict(schema='c3_b1_actual_resets_v1',protocol_sha256=manifest['protocol_sha256'],
            suite=suite,kind='observed_priority_smoke' if smoke else 'initial_reset_capture',
            elapsed_seconds=time.monotonic()-started,episodes=len(records),
            scored_model_rollouts=False,reset_records_sha256=file_hash(output/'resets.json'))
        if not smoke:
            result['validation']=validate_actual_resets(spec,records)
        write_json(output/'summary.json',result)
        return result
    finally:
        env.close()

def audit_view(dataset, output, protocol):
    """Copy episode bytes, then finalize ONLY this per-run view with Task1 API."""
    from prepare_c3_independent_holdout import _load_manifest, _episode_rows
    dataset,output=Path(dataset).resolve(),Path(output).resolve()
    seal=verify_protocol(protocol)
    if output.exists() or dataset==output or dataset in output.parents:
        raise ValueError('audit view must be a new independent directory')
    manifest=_load_manifest(dataset)
    projection=manifest
    if manifest.get('nsr_derivation'):
        from evaluate_c3_world_model import verify_dataset
        from c3_nsr_evaluation import verify_derivation
        _,manifest=verify_dataset(dataset)
        projection=verify_derivation(dataset,manifest)
    rows,_=_episode_rows(dataset,manifest)
    protocol=Path(protocol).resolve()
    if not {'suite_A.json','suite_B.json'} <= seal['files'].keys():
        raise ValueError('protocol suite specs are not bound')
    a_spec=json.loads((protocol/'suite_A.json').read_text())
    b_spec=json.loads((protocol/'suite_B.json').read_text())
    candidates=[('A','default',a_spec,file_hash(protocol/'suite_A.json'),60)]
    shards={c:condition_spec(b_spec,c) for c in PROFILES}
    validate_condition_shards(b_spec,shards)
    for condition,spec in shards.items():
        # Match the exact bytes emitted by export_conditions/write_json.
        spec_hash=hashlib.sha256((json.dumps(spec,indent=2,ensure_ascii=False)+'\n').encode()).hexdigest()
        candidates.append(('B',condition,spec,spec_hash,30))
    matches=[item for item in candidates if item[3]==projection.get('worker_spec_sha256')]
    if len(matches)!=1:
        raise ValueError('dataset worker spec is not a protocol A or B condition spec')
    suite,condition,spec,spec_hash,quota=matches[0]
    assignments=[(scene,v) for scene in spec['worker_scenes'] for v in scene['task_variants']]
    expected={v['protocol_episode_id']:(scene,v) for scene,v in assignments}
    identities=[row.get('protocol_episode_id') for row in rows]
    if (len(assignments)!=quota or len(expected)!=quota or len(rows)!=quota
            or len(set(identities))!=quota or set(identities)!=set(expected)):
        raise ValueError('dataset protocol episode set/quota mismatch')
    for row in rows:
        scene,v=expected[row['protocol_episode_id']]
        wanted=dict(scene_id=scene['scene_id'],variant_id=v['variant_id'],
            episode_seed=v['reset_seed'],condition_id=v['condition_id'],
            semantic_seed=v['semantic_seed'],interaction_failure_seed=v['interaction_failure_seed'])
        if any(row.get(key)!=value for key,value in wanted.items()):
            raise ValueError('dataset protocol episode assignment mismatch')
    output.mkdir(parents=True)
    for row in rows:
        target=output/row['file']; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(dataset/row['file'],target)
        if row.get('nsr_sidecars'):
            from c3_nsr_evaluation import verify_sidecars
            verify_sidecars(dataset,row)
            for relative in row['nsr_sidecars']:
                dest=output/relative;dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(dataset/relative,dest)
    shutil.copy2(dataset/'manifest.json',output/'manifest.json')
    write_json(output/'common_identity.json',dict(protocol_sha256=seal['protocol_sha256'],
        common_manifest_sha256=file_hash(dataset/'manifest.json'),
        common_dataset=str(dataset),episode_files={r['file']:r['sha256'] for r in rows},
        suite=suite,condition=condition,worker_spec_sha256=manifest['worker_spec_sha256'],
        parent_worker_spec_sha256=spec_hash,nsr_derivation=manifest.get('nsr_derivation'),episode_count=quota,
        status='pending_per_run_finalize'))
    return dict(dataset=str(output),status='pending_per_run_finalize')

def condition_spec(spec, condition):
    if condition not in PROFILES:
        raise ValueError('unknown B condition')
    result=deepcopy(spec)
    for row in result['worker_scenes']:
        row['task_variants']=[v for v in row['task_variants'] if v['condition_id']==condition]
        if len(row['task_variants'])!=6:
            raise ValueError('each B condition must retain two tasks times three resets')
    return result

def validate_condition_shards(spec, shards):
    expected={v['protocol_episode_id']:v for r in spec['worker_scenes']
              for v in r['task_variants']}
    actual={}
    for condition,shard in shards.items():
        if shard!=condition_spec(spec,condition):
            raise ValueError('condition shard changed common assignments or seeds')
        for row in shard['worker_scenes']:
            for variant in row['task_variants']:
                key=variant['protocol_episode_id']
                if key in actual:
                    raise ValueError('duplicate episode across condition shards')
                actual[key]=variant
    if actual!=expected or len(actual)!=120:
        raise ValueError('condition shards must cover all B120 episodes exactly')
    return dict(episodes=120,condition_counts={k:30 for k in shards},exact_union=True)

def export_conditions(protocol, output):
    protocol,output=Path(protocol),Path(output)
    manifest=verify_protocol(protocol)
    if output.exists() or protocol.resolve() in output.resolve().parents:
        raise ValueError('condition output must be new and outside protocol')
    spec=json.loads((protocol/'suite_B.json').read_text())
    shards={condition:condition_spec(spec,condition) for condition in PROFILES}
    validation=validate_condition_shards(spec,shards)
    output.mkdir(parents=True)
    for condition,shard in shards.items():
        write_json(output/f'B_{condition}.json',shard)
    result=dict(protocol_sha256=manifest['protocol_sha256'],validation=validation,
        files={p.name:file_hash(p) for p in sorted(output.iterdir())})
    write_json(output/'index.json',result)
    return result

def check_shard_reset(protocol, output):
    # The miss condition is global episode 5 in B120, episode 0 in its B30
    # shard. Compare actual delivered arrays as well as physical poses.
    from c3_dreamerv3_habitat_env import make_env
    from train_c3_dreamerv3_official import worker_specs
    protocol,output=Path(protocol),Path(output)
    manifest=verify_protocol(protocol)
    if output.exists():
        raise ValueError('shard check output must be new')
    output.mkdir(parents=True)
    full=json.loads((protocol/'suite_B.json').read_text())
    records=[]
    for label,spec,offset in [('B120',full,5),
                             ('B30_miss',condition_spec(full,'miss'),0)]:
        kwargs=worker_specs(spec,1,output_root=output/label)[0]['kwargs']
        kwargs['episode_index_offset']=offset
        env=make_env(**kwargs)
        try:
            obs=env.reset(); provider=env.provider
            records.append(dict(protocol_episode_id=
                provider.current_scene_assignment['protocol_episode_id'],
                initial_observation_sha256=observation_hash(obs),
                episode_seed=provider.episode_seed,semantic_seed=provider.semantic_seed,
                spawn_center_xyz=provider.actual_spawn_center_xyz,
                robot_spawns_xyz=provider.robot_spawns_xyz))
        finally:
            env.close()
    result=dict(protocol_sha256=manifest['protocol_sha256'],records=records,
                actual_initial_observation_equal=records[0]==records[1])
    write_json(output/'summary.json',result)
    if records[0]!=records[1]:
        raise ValueError('condition export changed actual initial observations')
    return result

def check_worker_resets(protocol, reference, worker_python, output):
    """Check recycled worker and condition-shard starts against actual B120 capture."""
    import numpy as np
    from train_c3_dreamerv3_official import WorkerEnv, worker_specs
    protocol,output=Path(protocol),Path(output)
    manifest=verify_protocol(protocol)
    expected={r['protocol_episode_id']:r for r in json.loads(Path(reference).read_text())}
    if output.exists():
        raise ValueError('worker check output must be new')
    output.mkdir(parents=True)
    full=json.loads((protocol/'suite_B.json').read_text())
    records=[]
    for label,spec,offset in [('B120',full,5),
                             ('B30_miss',condition_spec(full,'miss'),0)]:
        configured=worker_specs(spec,1,output_root=output/label)[0]
        configured['kwargs']['episode_index_offset']=offset
        worker=WorkerEnv(str(worker_python),configured,timeout=900,threads=1)
        try:
            for ordinal in range(2):
                obs=worker.step(dict(reset=np.asarray(True),plan=np.asarray(0,np.int32)))
                meta=worker.worker_info; assignment=meta['scene_assignment']
                row={key:meta[key] for key in ('episode_seed','semantic_seed',
                     'interaction_failure_seed','spawn_center_xyz','robot_spawns_xyz')}
                row.update(protocol_episode_id=assignment['protocol_episode_id'],
                           initial_observation_sha256=observation_hash(obs))
                wanted={key:expected[row['protocol_episode_id']][key] for key in row}
                records.append(dict(worker=label,ordinal=ordinal,actual=row,
                                    reference=wanted,matched=row==wanted))
                write_json(output/'records.json',records)
                if row!=wanted:
                    raise ValueError('recycled worker actual reset differs from common capture')
        finally:
            worker.close()
    result=dict(protocol_sha256=manifest['protocol_sha256'],resets=len(records),
                actual_initial_observations_equal=True,records_sha256=file_hash(output/'records.json'))
    write_json(output/'summary.json',result)
    return result

def seal(protocol, initial_a, initial_b, smoke, source_tree, output, evidence=()):
    """Bind completed physical evidence without rewriting the common protocol."""
    import re
    protocol,output=Path(protocol).resolve(),Path(output).resolve()
    manifest=verify_protocol(protocol)
    if output.exists() or protocol in output.parents:
        raise ValueError('seal must be new and outside common protocol')
    if re.fullmatch('[0-9a-f]{40}',source_tree) is None:
        raise ValueError('source tree must be an immutable Git tree identity')
    files={str(protocol/'protocol.json'):file_hash(protocol/'protocol.json')}
    validation={}
    for suite,directory in (('A',initial_a),('B',initial_b)):
        directory=Path(directory).resolve()
        summary=json.loads((directory/'summary.json').read_text())
        records=json.loads((directory/'resets.json').read_text())
        if (summary['protocol_sha256']!=manifest['protocol_sha256'] or
                summary['kind']!='initial_reset_capture' or summary['suite']!=suite or
                summary['reset_records_sha256']!=file_hash(directory/'resets.json')):
            raise ValueError('capture does not match common protocol or actual reset bytes')
        spec=json.loads((protocol/f'suite_{suite}.json').read_text())
        validation[suite]=validate_actual_resets(spec,records)
        if validation[suite]['episodes'] != (60 if suite=='A' else 120):
            raise ValueError('seal requires exactly A60 and B120 actual resets')
        for name in ('summary.json','resets.json'):
            files[str(directory/name)]=file_hash(directory/name)
    smoke=Path(smoke).resolve()
    summary=json.loads((smoke/'summary.json').read_text())
    records=json.loads((smoke/'resets.json').read_text())
    if (summary['protocol_sha256']!=manifest['protocol_sha256'] or
            summary['kind']!='observed_priority_smoke' or len(records)!=3 or
            summary['reset_records_sha256']!=file_hash(smoke/'resets.json') or
            any(not 1<=row['segments']<=64 for row in records)):
        raise ValueError('three real semantic smoke episodes required')
    for name in ('summary.json','resets.json'):
        files[str(smoke/name)]=file_hash(smoke/name)
    for path in evidence:
        path=Path(path).resolve()
        files[str(path)]=file_hash(path)
    result=dict(schema='c3_b1_prospective_seal_v1',
        status='prospective_protocol_with_actual_physical_evidence',
        protocol_sha256=manifest['protocol_sha256'],protocol_path=str(protocol),source_tree=source_tree,
        actual_reset_validation=validation,smoke_episodes=3,
        formal_independence='pending_actual_new_run_and_teacher_ancestry',
        formal_model_scores=None,files=files)
    result['seal_sha256']=digest(result)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,result)
    return result

def verify_seal(path):
    result=json.loads(Path(path).read_text())
    verify_protocol(Path(result['protocol_path']))
    body=deepcopy(result); expected=body.pop('seal_sha256')
    if digest(body)!=expected or any(file_hash(p)!=h for p,h in result['files'].items()):
        raise ValueError('seal or bound evidence changed')
    return result


def _pending_release_record(protocol, seal_path):
    protocol,seal_path=Path(protocol).resolve(),Path(seal_path).resolve()
    manifest=verify_protocol(protocol)
    physical=verify_seal(seal_path)
    if (physical.get('schema')!='c3_b1_prospective_seal_v1'
            or physical.get('protocol_sha256')!=manifest['protocol_sha256']
            or Path(physical['protocol_path']).resolve()!=protocol):
        raise ValueError('release seal does not belong to protocol')
    return dict(schema='c3_b1_release_qualification_v1',
        protocol_path=str(protocol),protocol_sha256=manifest['protocol_sha256'],
        protocol_file_sha256=file_hash(protocol/'protocol.json'),
        seal_path=str(seal_path),seal_sha256=physical['seal_sha256'],
        seal_file_sha256=file_hash(seal_path),task_solvability='pending',formal_ready=False,
        acceptance_method=None,solvability_evidence=None)


def create_release_qualification(protocol, seal_path, output):
    """v1 only records pending acceptance; it cannot authorize formal release."""
    output=Path(output).resolve()
    if output.exists() or Path(protocol).resolve() in output.parents:
        raise ValueError('qualification output must be new and outside protocol')
    result=_pending_release_record(protocol,seal_path)
    result['qualification_sha256']=digest(result)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,result)
    return result


def verify_release_qualification(path, protocol, seal_path, *, require_formal=False):
    result=json.loads(Path(path).read_text())
    body=deepcopy(result);expected=body.pop('qualification_sha256',None)
    if digest(body)!=expected:
        raise ValueError('release qualification hash mismatch')
    # Exact v1 contract deliberately has no accepted/true shortcut. A future
    # approved acceptance method needs its evidence-backed, versioned contract.
    if body!=_pending_release_record(protocol,seal_path):
        raise ValueError('release qualification v1 must remain pending and bound to protocol/seal')
    if require_formal:
        raise ValueError('task solvability acceptance pending; formal release is blocked')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    q=commands.add_parser('prepare')
    q.add_argument('--workspace',type=Path,required=True)
    q.add_argument('--training-spec',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True)
    q=commands.add_parser('verify');q.add_argument('--protocol',type=Path,required=True)
    for name in ('capture-resets','smoke'):
        q=commands.add_parser(name);q.add_argument('--protocol',type=Path,required=True)
        q.add_argument('--suite',choices=('A','B'),required=True)
        q.add_argument('--output',type=Path,required=True)
    q=commands.add_parser('check-worker-resets')
    for name in ('protocol','reference','worker-python','output'):
        q.add_argument('--'+name,type=Path,required=True)
    q=commands.add_parser('seal')
    for name in ('protocol','initial-a','initial-b','smoke','output'):
        q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--source-tree',required=True)
    q.add_argument('--evidence',type=Path,action='append',default=[])
    q=commands.add_parser('verify-seal')
    q.add_argument('--seal',type=Path,required=True)
    q=commands.add_parser('check-shard-reset')
    q.add_argument('--protocol',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True)
    q=commands.add_parser('export-conditions')
    q.add_argument('--protocol',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True)
    q=commands.add_parser('create-release-qualification')
    for name in ('protocol','seal','output'):
        q.add_argument('--'+name,type=Path,required=True)
    for name in ('verify-release-qualification','check-release'):
        q=commands.add_parser(name)
        for field in ('qualification','protocol','seal'):
            q.add_argument('--'+field,type=Path,required=True)
    q=commands.add_parser('audit-view')
    for name in ('dataset','output','protocol'):
        q.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare':
        result=prepare(a.workspace,a.training_spec,a.output)
    elif a.command=='verify':
        result=verify_protocol(a.protocol)
    elif a.command=='check-worker-resets':
        result=check_worker_resets(a.protocol,a.reference,a.worker_python,a.output)
    elif a.command=='seal':
        result=seal(a.protocol,a.initial_a,a.initial_b,a.smoke,a.source_tree,a.output,a.evidence)
    elif a.command=='verify-seal':
        result=verify_seal(a.seal)
    elif a.command=='check-shard-reset':
        result=check_shard_reset(a.protocol,a.output)
    elif a.command=='export-conditions':
        result=export_conditions(a.protocol,a.output)
    elif a.command=='create-release-qualification':
        result=create_release_qualification(a.protocol,a.seal,a.output)
    elif a.command in ('verify-release-qualification','check-release'):
        result=verify_release_qualification(a.qualification,a.protocol,a.seal,
                                           require_formal=a.command=='check-release')
    elif a.command=='audit-view':
        result=audit_view(a.dataset,a.output,a.protocol)
    else:
        result=capture(a.protocol,a.suite,a.output,smoke=a.command=='smoke')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
