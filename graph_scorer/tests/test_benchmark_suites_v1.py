"""Suite identities and real provider integration, independent of model scores."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

def program():
    return dict(variant_id='locate', instruction='找到杯子', taskir={
        'schema_version':'taskir_v3','preference':{'profile':'success_first'},
        'risk_attitude':'mean','subtasks':[{'id':'find','type':'semantic_search',
        'priority':3,'semantic_goal':{'target_kind':'object_instance',
        'operation':'locate','quantifier':'any','label':'杯子'}}], 'precedence':[]})

def test_namespaced_seeds_and_exact_pairing():
    from c3_benchmark_suites import scheduled_variants, PROFILES
    programs = [program(), {**program(), 'variant_id':'other'}]
    a = scheduled_variants('A', 'house', programs)
    b = scheduled_variants('B', 'house', programs)
    assert len(a) == 6 and len(b) == 24
    assert b == scheduled_variants('B', 'house', programs)
    assert len({r['protocol_episode_id'] for r in b}) == 24
    for task in range(2):
        for reset in range(3):
            rows = [r for r in b if r['task_index']==task and r['reset_index']==reset]
            assert {r['condition_id'] for r in rows} == set(PROFILES)
            assert len({r['reset_seed'] for r in rows}) == 1
            assert len({r['semantic_seed'] for r in rows}) == 4
            assert len({r['interaction_failure_seed'] for r in rows}) == 4
            assert len({r[k] for r in rows for k in
                        ('reset_seed','semantic_seed','interaction_failure_seed')}) == 9
    assert {r['reset_seed'] for r in a}.isdisjoint({r['reset_seed'] for r in b})

def test_no_task_or_scene_rename_novelty():
    from c3_benchmark_suites import validate_novelty
    p=program(); renamed=deepcopy(p)
    renamed['variant_id']='new_name'; renamed['taskir']['subtasks'][0]['id']='new_task'
    with pytest.raises(ValueError, match='task.*overlap'):
        validate_novelty([{'scene_id':'known','task_variants':[renamed]}],
                         [{'scene_id':'known','task_variants':[p]}], scope='task_disjoint')
    with pytest.raises(ValueError, match='scene.*overlap'):
        validate_novelty([{'scene_id':'new','scene_sha256':'abc','task_variants':[p]}],
                         [{'scene_id':'old','scene_sha256':'abc','task_variants':[p]}],
                         scope='scene_disjoint')

def test_all_noise_profiles_preserve_other_defaults():
    from c3_benchmark_suites import PROFILES
    default=PROFILES['default']
    for name,key,value in [('miss','semantic_miss_probability',.35),
                           ('delay','semantic_max_delay_segments',5),
                           ('interaction_failure','interaction_failure_probability',.1)]:
        assert PROFILES[name] == {**default,key:value}

def test_door_repeats_share_physical_target_and_unique_queries():
    pytest.importorskip("yaml", reason="TaskIR compiler requires Habitat PyYAML")
    from c3_benchmark_suites import door_programs
    from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
    for p in door_programs('apt_0'):
        parsed=TaskIRPipeline().compile_taskir(p['taskir'],p['instruction'])
        queries=parsed.requirement.semantic_queries
        assert len({q.query_id for q in queries}) == len(queries)
        assert len({q.source_task_id for q in queries}) == len(queries)
        doors=[t for t in p['skill_targets'] if t['kind']=='door']
        assert len(doors)==1
        for label in {t['semantic_goal']['label'] for t in p['taskir']['subtasks'] if 'semantic_goal' in t}:
            assert p['instruction'].count(label)==1
        assert max(t['priority'] for t in p['taskir']['subtasks'])<=3

def test_selection_does_not_silently_shrink():
    from c3_benchmark_suites import select_candidates
    rows=[dict(scene_id=str(i), qualified=True) for i in range(9)]
    with pytest.raises(ValueError,match='10'):
        select_candidates(rows)
    rows.append(dict(scene_id='9',qualified=True))
    assert select_candidates(rows)==select_candidates(list(reversed(rows)))

def test_actual_assignment_exact_quota_and_profiles(tmp_path):
    pytest.importorskip('torch')
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.world_model.sim_semantics import SemanticNoiseConfig
    p=HabitatObservedProvider.__new__(HabitatObservedProvider)
    asset=tmp_path/'asset'; asset.write_bytes(b'actual file')
    p.base_assignment=dict(scene=str(asset),navmesh=str(asset),scene_dataset_config=None,
        instruction='',taskir=None,skill_targets=(),spawn_center_xyz=None)
    p.scene_schedule=tuple(dict(p.base_assignment,scene_id=str(i), task_variants=[
        dict(variant_id=str(j),reset_seed=123+j,semantic_seed=456+j,
             interaction_failure_seed=789+j,semantic_miss_probability=.35,
             interaction_failure_probability=.1) for j in range(6)]) for i in range(10))
    p.episode_index_offset=0
    p.schedule_semantics='benchmark_per_scene_v1'
    p.base_semantic_noise=SemanticNoiseConfig()
    p.base_interaction_failure_probability=0.
    visits={str(i):[] for i in range(10)}
    for i in range(60):
        p._activate_scene(i)
        row=p.current_scene_assignment
        visits[row['scene_id']].append(row['variant_id'])
        assert p.semantic_noise.miss_probability==.35
        assert p.interaction_failure_probability==.1
    assert all(v==list(map(str,range(6))) for v in visits.values())
    with pytest.raises(ValueError, match='exhausted'):
        p._activate_scene(60)

def test_legacy_schedule_is_unchanged(tmp_path):
    pytest.importorskip('torch')
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.world_model.sim_semantics import SemanticNoiseConfig
    p=HabitatObservedProvider.__new__(HabitatObservedProvider)
    asset=tmp_path/'scene'; asset.write_bytes(b'x')
    p.base_assignment=dict(scene=str(asset),navmesh=str(asset),scene_dataset_config=None,
        instruction='',taskir=None,skill_targets=(),spawn_center_xyz=None)
    p.scene_schedule=tuple(dict(p.base_assignment,scene_id=str(i),
        task_variants=[dict(variant_id=str(j)) for j in range(6)]) for i in range(10))
    p.episode_index_offset=0; p.schedule_semantics='legacy_global_v1'
    p.base_semantic_noise=SemanticNoiseConfig(); p.base_interaction_failure_probability=0.
    seen=[]
    for i in range(60):
        p._activate_scene(i)
        if p.current_scene_assignment['scene_id']=='0':
            seen.append(p.current_scene_assignment['variant_id'])
    assert seen==['0','4','2','0','4','2']

def test_elevator_repeated_legs_share_button_and_facility_state(tmp_path):
    pytest.importorskip("yaml", reason="TaskIR compiler requires Habitat PyYAML")
    from c3_benchmark_suites import elevator_programs
    from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.task_ir.order import TaskOrderTracker
    directory=tmp_path/'elevator/g1_simple_two_floor_elevator'
    directory.mkdir(parents=True)
    (directory/'elevator_navmesh_exclusion.json').write_text(json.dumps(
        dict(floors=[dict(floor_y_m=0.),dict(floor_y_m=4.1)])))
    for program in elevator_programs(tmp_path):
        parsed=TaskIRPipeline().compile_taskir(program['taskir'],program['instruction'])
        order=TaskOrderTracker(parsed.mission,parsed.requirement)
        skills=HighLevelSkillExecutor(program['skill_targets'])
        for target in skills.targets.values():
            target['observed']=True
        current=0; trace=[]
        query_by_task={q.source_task_id:q for q in parsed.requirement.semantic_queries}
        for subtask in program['taskir']['subtasks']:
            if subtask['type']!='manipulate':
                continue
            assert order.ready(subtask['id'])
            target=next(t for t in program['skill_targets']
                        if t['label']==subtask['semantic_goal']['label'])
            runtime=skills.internal_target(target['target_id'])
            team={r:[0.,current*4.1,1.02] for r in ('g1','go2','wheeled')}
            skills.robot_floors={r:current for r in team}
            receipt=skills.execute('g1','g1',RequestArm.PRESS,target['target_id'],
                                  runtime['position_xyz'],team_robot_positions=team)
            query=query_by_task[subtask['id']]
            order.admit_query(query.query_id,{query.query_id:'DONE'})
            if receipt['effect']=='shared_elevator_floor_transition':
                current=receipt['arrival_floor']; trace.append(current)
        expected=[1,0,1,0] if program['variant_id'].endswith('_0') else [1,0,1]
        assert trace==expected
        assert len(skills.targets)==4 and len(skills.facilities)==1
        assert order.order_valid()

def test_door_state_trace_with_logical_readiness():
    pytest.importorskip("yaml", reason="TaskIR compiler requires Habitat PyYAML")
    from c3_benchmark_suites import door_programs
    from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.task_ir.order import TaskOrderTracker
    p=door_programs('apt_0')[1]
    parsed=TaskIRPipeline().compile_taskir(p['taskir'],p['instruction'])
    order=TaskOrderTracker(parsed.mission,parsed.requirement)
    skills=HighLevelSkillExecutor(p['skill_targets'])
    door=p['skill_targets'][0]; tid=door['target_id']
    skills.targets[tid]['observed']=True
    queries={q.source_task_id:q for q in parsed.requirement.semantic_queries}
    trace=[]
    for task,arm in [('open_shared_door',RequestArm.OPEN),
                     ('inspect_behind_door',None),
                     ('close_shared_door',RequestArm.CLOSE),
                     ('reopen_shared_door',RequestArm.OPEN)]:
        assert order.ready(task)
        if arm is not None:
            receipt=skills.execute('g1','g1',arm,tid,door['position_xyz'])
            assert receipt['target_id']==tid and receipt['effect']
            trace.append(skills.targets[tid]['opened'])
        q=queries[task]
        order.admit_query(q.query_id,{q.query_id:'DONE'})
    assert trace==[True,False,True] and order.order_valid()

def test_real_provider_failure_and_zero_parity(tmp_path):
    import os
    pytest.importorskip('torch')
    path=os.environ.get('C3_BENCHMARK_PROTOCOL')
    if not path:
        pytest.skip('real Habitat assets require C3_BENCHMARK_PROTOCOL')
    from c3_dreamerv3_habitat_env import make_env
    from graph_scorer.c3.planning.contracts import RequestArm
    spec=json.loads((Path(path)/'suite_B.json').read_text())
    base=deepcopy(spec['worker_scenes'][0])
    base['task_variants']=[deepcopy(base['task_variants'][0])]
    base['task_variants'][0].update(semantic_miss_probability=0.,
                                   semantic_max_delay_segments=0)
    outcomes=[]
    for fail in (1.,0.,0.):
        scene=deepcopy(base)
        if len(outcomes)<2:
            scene['task_variants'][0]['interaction_failure_probability']=fail
        else:
            scene['task_variants'][0].pop('interaction_failure_probability')
        kwargs=deepcopy(spec['kwargs'])
        kwargs.update(scene=scene['scene'],navmesh=scene['navmesh'],
            scene_schedule=[scene],output=str(tmp_path/str(len(outcomes))))
        env=make_env(**kwargs)
        try:
            obs=env.reset(); provider=env.provider
            from c3_benchmark_suites import observation_hash
            from evaluate_c3_policy import observation_sha256
            assert observation_hash(obs)==observation_sha256(
                obs,[k for k in obs if not k.startswith('log/')])
            from evaluate_c3_world_model import choose_observed_plan
            for step in range(24):
                slots=[i for i,p in enumerate(env.decision.plan_menu)
                       if any(c.robot_id=='g1' and c.arm==RequestArm.OPEN for c in p.controls)]
                if slots:
                    break
                slot=choose_observed_plan(obs,step,0,123)
                obs=env.step(dict(reset=np.asarray(False),plan=np.asarray(slot,np.int32)))
                if bool(obs['is_last']):
                    break
            assert slots, 'real observed route must deliver an executable OPEN'
            target_id=next(c.target_id for c in env.decision.plan_menu[slots[0]].controls
                           if c.robot_id=='g1')
            before=deepcopy(provider.skills.targets[target_id])
            objects=provider.sim.get_articulated_object_manager().get_objects_by_handle_substring('door2')
            joint_before={k:np.asarray(v.joint_positions).copy() for k,v in objects.items()}
            rng_before=deepcopy(provider.interaction_failure_rng.bit_generator.state)
            tick=provider.tick; energy=provider.battery_wh['g1']
            obs=env.step(dict(reset=np.asarray(False),plan=np.asarray(slots[0],np.int32)))
            receipts=[json.loads(s) for s in
                      (Path(kwargs['output'])/'skill_receipts.jsonl').read_text().splitlines()]
            receipt=receipts[-1]['receipts']['g1']
            assert provider.tick>tick and provider.battery_wh['g1']<energy
            if fail:
                assert receipt['status']=='failed'
                assert receipt['failure_reason']=='injected_interaction_failure'
                assert not receipt['effect']
                assert provider.skills.targets[target_id]['opened']==before['opened']
                for k,v in objects.items():
                    np.testing.assert_array_equal(v.joint_positions,joint_before[k])
                assert 'open_shared_door' not in provider.task_order.completed_task_ids
            else:
                assert provider.interaction_failure_rng.bit_generator.state==rng_before
                assert provider.skills.targets[target_id]['opened']
                assert receipt['effect']=='shared_door_route_enabled'
            outcomes.append((receipt,float(obs['reward']),provider.robot_spawns_xyz))
        finally:
            env.close()
    assert outcomes[1]==outcomes[2]

def test_audit_view_finalize_keeps_common_bytes(tmp_path):
    from c3_benchmark_suites import audit_view, digest, write_json, file_hash
    from prepare_c3_independent_holdout import finalize
    from test_holdout_audit_v2 import HoldoutAuditV2Tests
    case=HoldoutAuditV2Tests()
    try:
        root,dataset,replay,run,ts,hs,_=case.fixture()
        from test_benchmark_release_review import protocol_dataset
        original_episode=(dataset/'episode.npz').read_bytes()
        protocol,dataset,hs=protocol_dataset(tmp_path)
        held=json.loads((protocol/'suite_A.json').read_text())
        for scene in held['worker_scenes']:
            scene['scene']=str(root/'hold.glb')
        write_json(protocol/'suite_A.json',held)
        hs=protocol/'suite_A.json'
        protocol_doc=json.loads((protocol/'protocol.json').read_text())
        protocol_doc.pop('protocol_sha256')
        protocol_doc['files']['suite_A.json']=file_hash(hs)
        protocol_doc['protocol_sha256']=digest(protocol_doc)
        write_json(protocol/'protocol.json',protocol_doc)
        common=json.loads((dataset/'manifest.json').read_text())
        common.pop('frozen_sha256')
        common['worker_spec_sha256']=file_hash(hs)
        for episode in common['episodes']:
            (dataset/episode['file']).write_bytes(original_episode)
            episode['sha256']=file_hash(dataset/episode['file'])
        common['frozen_sha256']=digest(common)
        write_json(dataset/'manifest.json',common)
        before={p.name:file_hash(p) for p in dataset.iterdir()}
        view=tmp_path/'run_view'
        audit_view(dataset,view,protocol)
        result=finalize(view,ts,1,[replay],holdout_spec=hs,
                        source_runs=[run],teacher_datasets=[])
        assert result['independence']['status']=='verified'
        assert {p.name:file_hash(p) for p in dataset.iterdir()}==before
        assert file_hash(view/'manifest.json')!=before['manifest.json']
        assert file_hash(view/'episode_0.npz')==before['episode_0.npz']
        (view/'episode_0.npz').write_bytes(b'tampered view')
        assert file_hash(dataset/'episode_0.npz')==before['episode_0.npz']
    finally:
        case.doCleanups()

def test_actual_reset_validator_rejects_missing_quota_pose_and_profile():
    from c3_benchmark_suites import scheduled_variants, validate_actual_resets, DEFAULT
    variants=scheduled_variants('B','house',[program(),{**program(),'variant_id':'second'}])
    spec=dict(worker_scenes=[dict(scene_id='house',task_variants=variants)])
    records=[dict(protocol_episode_id=v['protocol_episode_id'],scene_id='house',
        episode_seed=v['reset_seed'],semantic_seed=v['semantic_seed'],
        interaction_failure_seed=v['interaction_failure_seed'],condition_id=v['condition_id'],
        profile={k:v[k] for k in DEFAULT},spawn_center_xyz=[0.,0.,0.],
        robot_spawns_xyz={'g1':[0.,0.,0.]},initial_observation_sha256='a'*64)
        for v in variants]
    assert validate_actual_resets(spec,records)['physical_pairs']==6
    with pytest.raises(ValueError,match='quota'):
        validate_actual_resets(spec,records[:-1])
    bad=deepcopy(records);bad[1]['robot_spawns_xyz']['g1'][0]=1.
    with pytest.raises(ValueError,match='unpaired'):
        validate_actual_resets(spec,bad)
    bad=deepcopy(records);bad[1]['profile']['semantic_miss_probability']=.15
    with pytest.raises(ValueError,match='profile'):
        validate_actual_resets(spec,bad)

def test_b_condition_shards_exact_union_without_reseeding():
    from c3_benchmark_suites import (scheduled_variants, condition_spec,
                                    validate_condition_shards, PROFILES)
    spec=dict(worker_scenes=[dict(scene_id=str(i),task_variants=
        scheduled_variants('B',str(i),[program(),{**program(),'variant_id':'second'}]))
        for i in range(5)])
    shards={c:condition_spec(spec,c) for c in PROFILES}
    assert validate_condition_shards(spec,shards)['exact_union']
    bad=deepcopy(shards)
    bad['miss']['worker_scenes'][0]['task_variants'][0]['reset_seed']+=1
    with pytest.raises(ValueError,match='assignments or seeds'):
        validate_condition_shards(spec,bad)
    with pytest.raises(ValueError,match='B120'):
        validate_condition_shards(spec,{'default':shards['default']})

def test_worker_reports_actual_rng_not_requested_spec():
    from types import SimpleNamespace
    from c3_dreamerv3_worker import worker_metadata
    from graph_scorer.c3.world_model.sim_semantics import SemanticNoiseConfig
    provider=SimpleNamespace(current_scene_assignment={'semantic_seed':1},
        semantic_seed=23,interaction_failure_seed=45,episode_seed=67,
        interaction_failure_probability=.1,semantic_noise=SemanticNoiseConfig())
    metadata=worker_metadata(SimpleNamespace(provider=provider),{'kwargs':{'output':'unused'}})
    assert metadata['semantic_seed']==23 and metadata['interaction_failure_seed']==45
    assert metadata['interaction_failure_probability']==.1

def test_candidate_order_is_registered_seed_order():
    from c3_benchmark_suites import candidate_order, A_SELECTION_SEED, digest, SCHEMA
    rows=[dict(scene_id=str(i),qualified=i%2==0) for i in range(22)]
    ordered=candidate_order(rows)
    expected=sorted(rows,key=lambda r:(digest([SCHEMA,A_SELECTION_SEED,
                      'A_candidate_order',r['scene_id']]),r['scene_id']))
    assert ordered==expected
    assert [r['scene_id'] for r in ordered]!=sorted(r['scene_id'] for r in rows)

def test_initial_hash_matches_existing_evaluator_fields():
    from c3_benchmark_suites import observation_hash
    from evaluate_c3_policy import observation_sha256
    obs=dict(graph=np.arange(12,dtype=np.float32).reshape(3,4),
             is_first=np.asarray(True),reward=np.asarray(0.,np.float32))
    obs['log/invalid_proposal']=np.asarray(0.,np.float32)
    keys={k for k in obs if not k.startswith('log/')}
    assert observation_hash(obs)==observation_sha256(obs,keys)
    obs['log/invalid_proposal']=np.asarray(5.,np.float32)
    assert observation_hash(obs)==observation_sha256(obs,keys)

def test_missing_scene_asset_fails_provider_activation(tmp_path):
    pytest.importorskip('torch')
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.world_model.sim_semantics import SemanticNoiseConfig
    p=HabitatObservedProvider.__new__(HabitatObservedProvider)
    p.base_assignment=dict(scene=str(tmp_path/'missing'),navmesh=str(tmp_path/'missing'),
        scene_dataset_config=None,instruction='',taskir=None,skill_targets=(),spawn_center_xyz=None)
    p.scene_schedule=();p.episode_index_offset=0;p.schedule_semantics='legacy_global_v1'
    p.base_semantic_noise=SemanticNoiseConfig();p.base_interaction_failure_probability=0.
    with pytest.raises(FileNotFoundError,match='actual Habitat'):
        p._activate_scene(0)

def test_final_seal_binds_actual_records_and_does_not_mutate_protocol(tmp_path):
    from c3_benchmark_suites import (scheduled_variants, DEFAULT, digest, write_json,
        file_hash, seal, verify_seal, observation_hash)
    protocol=tmp_path/'protocol';protocol.mkdir()
    results={}
    for suite,count in [('A',10),('B',5)]:
        rows=[dict(scene_id=str(i),task_variants=scheduled_variants(
            suite,str(i),[program(),{**program(),'variant_id':'second'}])) for i in range(count)]
        write_json(protocol/f'suite_{suite}.json',dict(worker_scenes=rows))
        records=[]
        for scene in rows:
            for v in scene['task_variants']:
                records.append(dict(protocol_episode_id=v['protocol_episode_id'],scene_id=scene['scene_id'],
                    episode_seed=v['reset_seed'],semantic_seed=v['semantic_seed'],
                    interaction_failure_seed=v['interaction_failure_seed'],condition_id=v['condition_id'],
                    profile={k:v[k] for k in DEFAULT},spawn_center_xyz=[0.,0.,0.],
                    robot_spawns_xyz={'g1':[0.,0.,0.]},initial_observation_sha256=
                    observation_hash({'x':np.arange(4)})))
        results[suite]=(tmp_path/suite,records)
    manifest=dict(schema='c3_b1_suite_protocol_v1',
                  files={p.name:file_hash(p) for p in protocol.iterdir()})
    manifest['protocol_sha256']=digest(manifest)
    write_json(protocol/'protocol.json',manifest)
    before={p.name:file_hash(p) for p in protocol.iterdir()}
    for suite,(directory,records) in results.items():
        directory.mkdir();write_json(directory/'resets.json',records)
        write_json(directory/'summary.json',dict(protocol_sha256=manifest['protocol_sha256'],
            suite=suite,kind='initial_reset_capture',reset_records_sha256=file_hash(directory/'resets.json')))
    smoke=tmp_path/'smoke';smoke.mkdir()
    write_json(smoke/'resets.json',[dict(segments=64) for _ in range(3)])
    write_json(smoke/'summary.json',dict(protocol_sha256=manifest['protocol_sha256'],
        kind='observed_priority_smoke',reset_records_sha256=file_hash(smoke/'resets.json')))
    out=tmp_path/'seal.json'
    seal(protocol,results['A'][0],results['B'][0],smoke,'a'*40,out)
    assert verify_seal(out)['actual_reset_validation']['B']['episodes']==120
    assert {p.name:file_hash(p) for p in protocol.iterdir()}==before
    (results['A'][0]/'resets.json').write_text('[]')
    with pytest.raises(ValueError,match='evidence changed'):
        verify_seal(out)

def test_recycled_worker_preserves_benchmark_provider_schedule(tmp_path):
    pytest.importorskip('torch')
    from c3_benchmark_suites import scheduled_variants
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from train_c3_dreamerv3_official import episode_worker_spec
    asset=tmp_path/'asset';asset.write_bytes(b'file for activation')
    scenes=[dict(scene_id=str(i),scene=str(asset),navmesh=str(asset),
        task_variants=scheduled_variants('A',str(i),
                        [program(),{**program(),'variant_id':'second'}])) for i in range(10)]
    spec=dict(kwargs=dict(scene=str(asset),navmesh=str(asset),output=str(tmp_path/'out'),
        scene_schedule=scenes,schedule_semantics='benchmark_per_scene_v1'))
    seen=[]
    for index in range(60):
        item=episode_worker_spec(spec,index)
        provider=HabitatObservedProvider(**item['kwargs'])
        seen.append(provider.current_scene_assignment['protocol_episode_id'])
        assert provider.current_scene_assignment['reset_seed']==scenes[index%10]['task_variants'][index//10]['reset_seed']
    assert len(set(seen))==60
    with pytest.raises(ValueError,match='exhausted'):
        HabitatObservedProvider(**episode_worker_spec(spec,60)['kwargs'])

@pytest.mark.parametrize('payload_size', [0, 256*1024])
def test_worker_large_spec_reaches_real_child_factory(tmp_path, payload_size):
    pytest.importorskip('elements')
    import sys
    from train_c3_dreamerv3_official import WorkerEnv
    spec=dict(factory='missing_large_spec_factory:x',
              kwargs=dict(output=str(tmp_path),payload='x'*payload_size))
    # A real subprocess must receive the complete spec, then report its real
    # import failure over the existing error channel instead of OS E2BIG.
    with pytest.raises(RuntimeError,match='ModuleNotFoundError'):
        WorkerEnv(sys.executable,spec,timeout=30)

@pytest.mark.parametrize('launcher', [
    'early_exit', 'never_reads', 'fork_reader', 'fork_ignores_term'])
def test_large_worker_startup_failure_is_bounded_and_cleaned(tmp_path, launcher):
    pytest.importorskip('elements')
    import os
    import signal
    import subprocess
    import sys
    import textwrap
    executable = '/bin/false'
    ownership = tmp_path/'launcher.json'
    descendant = tmp_path/'descendant.pid'
    if launcher != 'early_exit':
        script = tmp_path/'unread_worker'
        code = ('#!'+sys.executable+'\n'
            'import json,os,signal,time\nfrom pathlib import Path\n'
            + 'Path('+repr(str(ownership))+').write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp())))\n')
        if launcher.startswith('fork'):
            code += ('child=os.fork()\nif child==0:\n'
                + ('    signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                   if launcher=='fork_ignores_term' else '')
                + '    Path('+repr(str(descendant))+').write_text(str(os.getpid()))\n')
        code += 'time.sleep(60)\n'
        script.write_text(code)
        script.chmod(0o700)
        executable = str(script)
    # Reap orphaned fork children inside the isolated probe, never the pytest
    # process. This also lets the regression assert actual descendant exit.
    code = textwrap.dedent("""
        import ctypes,json,os,signal,sys,threading,time
        from pathlib import Path
        from train_c3_dreamerv3_official import WorkerEnv
        assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
        worker = WorkerEnv.__new__(WorkerEnv)
        before = set(threading.enumerate())
        start = time.monotonic()
        try:
            worker.__init__(sys.argv[1], dict(factory='unused:x',
                kwargs=dict(output=sys.argv[2],payload='x'*(256*1024))), timeout=.2)
        except (OSError, TimeoutError, RuntimeError) as error:
            assert time.monotonic()-start < 1.5
            assert worker.process is None and worker.conn is None
            assert set(threading.enumerate()) == before
            childfile=Path(sys.argv[2])/'descendant.pid'
            if sys.argv[3].startswith('fork'):
                child=int(childfile.read_text())
                reaped,status=os.waitpid(child,0)
                assert reaped==child and os.WIFSIGNALED(status)
                if sys.argv[3]=='fork_ignores_term':
                    assert os.WTERMSIG(status)==signal.SIGKILL
            print(json.dumps(dict(error=type(error).__name__,
                                  elapsed=time.monotonic()-start,cleaned=True)))
        else:
            raise AssertionError('failed launcher unexpectedly started')
    """)
    probe = subprocess.Popen([sys.executable,'-c',code,executable,str(tmp_path),launcher],
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             text=True,start_new_session=True)
    def cleanup_owned_groups():
        groups={probe.pid}
        if ownership.exists():
            owned=json.loads(ownership.read_text())
            # Old implementation shares the probe group; new implementation
            # creates a worker group whose PGID is exactly its launcher PID.
            assert owned['pgid'] in (probe.pid,owned['pid'])
            groups.add(owned['pgid'])
        for group in groups:
            try:
                os.killpg(group,signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        stdout,stderr = probe.communicate(timeout=4)
    except subprocess.TimeoutExpired:
        cleanup_owned_groups()
        stdout,stderr = probe.communicate(timeout=2)
        pytest.fail('worker startup exceeded outer deadline: '+stdout+stderr)
    finally:
        cleanup_owned_groups()
    assert probe.returncode == 0, stdout+stderr
    result=json.loads(stdout)
    assert result['cleaned']
    if launcher != 'early_exit':
        assert result['error']=='TimeoutError'

@pytest.mark.parametrize('payload_size', [0, 256*1024])
def test_worker_pipe_success_and_recycle_on_cpu(tmp_path, payload_size):
    pytest.importorskip('elements')
    import sys
    from train_c3_dreamerv3_official import WorkerEnv
    # The supported factory interface supplies a tiny CPU environment; the
    # real production worker still handles transport, description and steps.
    (tmp_path/'cpu_worker_fixture.py').write_text("""
import numpy as np
from types import SimpleNamespace
class Environment:
    encoder = SimpleNamespace(max_plans=1)
    def reset(self):
        return dict(reward=np.asarray(0., np.float32),
                    is_first=np.asarray(True),is_last=np.asarray(False),
                    is_terminal=np.asarray(False))
    def step(self, action):
        return dict(self.reset(),reward=np.asarray(1.,np.float32),
                    is_first=np.asarray(False))
    def close(self):
        pass
def make_env(output, payload):
    return Environment()
""")
    launcher=tmp_path/'cpu_worker_launcher'
    launcher.write_text('#!'+sys.executable+'\nimport runpy,sys\n'
        +'sys.path.insert(0,'+repr(str(tmp_path))+')\n'
        +"worker=sys.argv.pop(1)\nrunpy.run_path(worker,run_name='__main__')\n")
    launcher.chmod(0o700)
    worker=WorkerEnv(str(launcher),dict(factory='cpu_worker_fixture:make_env',
        kwargs=dict(output=str(tmp_path),payload='x'*payload_size)),timeout=2)
    processes=[]
    try:
        processes.append(worker.process)
        first=worker.step(dict(reset=np.asarray(True),plan=np.asarray(0,np.int32)))
        assert bool(first['is_first'])
        step=worker.step(dict(reset=np.asarray(False),plan=np.asarray(0,np.int32)))
        assert float(step['reward'])==1.
        reset=worker.step(dict(reset=np.asarray(True),plan=np.asarray(0,np.int32)))
        processes.append(worker.process)
        assert bool(reset['is_first'])
        assert processes[0].pid!=processes[1].pid
        assert processes[0].poll() is not None
    finally:
        worker.close()
    assert all(p.poll() is not None for p in processes)
    assert worker.process is None and worker.conn is None
