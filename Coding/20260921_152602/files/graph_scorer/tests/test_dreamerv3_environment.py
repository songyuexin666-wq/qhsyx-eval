import json
import sys
import subprocess
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from c3_dreamerv3_contract_fixture import make_env


def test_crossfloor_collector_counts_only_adjacent_directions():
    from graph_scorer.c3.world_model.crossfloor_data import (
        directional_targets_reached, floor_transitions)

    rows = [{'episode_id': 'target', 'receipts': {
        'g1': {'effect': 'shared_elevator_floor_transition',
               'departure_floor': 0, 'arrival_floor': 1}}},
            {'episode_id': 'other', 'receipts': {
                'g1': {'effect': 'shared_elevator_floor_transition',
                       'departure_floor': 1, 'arrival_floor': 2}}},
            {'episode_id': 'target', 'receipts': {
                'g1': {'effect': 'shared_elevator_floor_transition',
                       'departure_floor': 1, 'arrival_floor': 0}}}]
    transitions = floor_transitions(rows, 'target')
    assert [row['direction'] for row in transitions] == ['up', 'down']
    episodes = [dict(task_complete=True, crossings=2,
                     up_crossings=1, down_crossings=1)]
    assert directional_targets_reached(episodes, total=2, up=1, down=1)
    assert not directional_targets_reached(episodes, total=2, up=2, down=1)
    rows[0]['receipts']['g1']['arrival_floor'] = 2
    with pytest.raises(ValueError, match='non-adjacent'):
        floor_transitions(rows, 'target')


def test_independent_holdout_finalize_records_audit_and_new_hash(tmp_path):
    from prepare_c3_independent_holdout import finalize
    import hashlib

    dataset = tmp_path / 'holdout'
    replay = tmp_path / 'replay'
    dataset.mkdir()
    replay.mkdir()
    episode = dataset / 'episode_000.npz'
    episode.write_bytes(b'holdout episode bytes')
    row = dict(file=episode.name, sha256=hashlib.sha256(
        episode.read_bytes()).hexdigest(), observations=21, transitions=20,
               scene_id='heldout_scene', variant_id='heldout_variant',
               episode_seed=9001)
    manifest = dict(schema='c3_frozen_observed_openloop', seed=7001,
                    max_horizon=20, episodes=[row], training_replay_excluded=True)
    manifest['frozen_sha256'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    training_spec = tmp_path / 'training.json'
    training_spec.write_text(json.dumps({
        'exclude_scene_ids': ['heldout_scene'],
        'exclude_task_variant_ids': []}))
    result = finalize(dataset, training_spec, 7000, [replay])
    assert result['independence']['status'] == 'verified'
    locked = json.loads((dataset / 'manifest.json').read_text())
    assert locked['independence']['episode_hash_overlap_count'] == 0
    assert locked['frozen_sha256'] != manifest['frozen_sha256']


def test_independent_holdout_rejects_training_replay_hash_overlap(tmp_path):
    from prepare_c3_independent_holdout import finalize
    import hashlib

    dataset = tmp_path / 'holdout'
    replay = tmp_path / 'replay'
    dataset.mkdir()
    replay.mkdir()
    payload = b'episode bytes shared with training'
    episode = dataset / 'episode_000.npz'
    episode.write_bytes(payload)
    (replay / 'same.npz').write_bytes(payload)
    row = dict(file=episode.name, sha256=hashlib.sha256(payload).hexdigest(),
               observations=21, transitions=20, scene_id='heldout_scene',
               variant_id='heldout_variant', episode_seed=9001)
    manifest = dict(schema='c3_frozen_observed_openloop', seed=7001,
                    max_horizon=20, episodes=[row])
    manifest['frozen_sha256'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    training_spec = tmp_path / 'training.json'
    training_spec.write_text(json.dumps({'exclude_scene_ids': ['heldout_scene']}))
    with pytest.raises(ValueError, match='occur in training replay'):
        finalize(dataset, training_spec, 7000, [replay])


def test_policy_candidate_audit_uses_current_skill_state_width():
    from evaluate_c3_policy import (
        SKILL_STATE_WIDTH as AUDIT_SKILL_STATE_WIDTH,
        observed_candidate_audit)
    from graph_scorer.c3.world_model.raw_graph import (
        SKILL_STATE_WIDTH as PRODUCER_SKILL_STATE_WIDTH)

    assert AUDIT_SKILL_STATE_WIDTH == PRODUCER_SKILL_STATE_WIDTH
    node_width = PRODUCER_SKILL_STATE_WIDTH + 4
    nodes = np.zeros((2, node_width), np.float32)
    nodes[0, 4 + 13] = 1.  # CALL
    nodes[1, 4 + 14] = 1.  # SELECT
    candidates = np.zeros((2, 3, 12), np.float32)
    candidates[:, 0, 0] = (0, 1)
    candidates[:, 0, 1] = 1.
    candidates[:, 0, 8] = 1.  # PRESS_BUTTON
    observation = {
        'candidatevalid': np.ones(2, np.float32),
        'candidates': candidates.reshape(-1),
        'graphmask': np.ones(2, np.float32),
        'graphnodes': nodes.reshape(-1),
        'graphtypes': np.full(2, 6, np.int32),
    }
    assert observed_candidate_audit(observation) == {
        'valid_plan_count': 2, 'press_slots': [0, 1],
        'call_slots': [0], 'select_slots': [1]}


def test_episode_horizon_must_fit_one_replay_sequence():
    from train_c3_dreamerv3_official import validate_episode_horizon
    spec={'qualification':'habitat_observed_exploration',
          'kwargs':{'episode_segments':2}}
    with pytest.raises(ValueError,match='only 3 replay rows'):
        validate_episode_horizon(spec,batch_length=8,replay_context=0)
    spec['kwargs']['episode_segments']=7
    validate_episode_horizon(spec,batch_length=8,replay_context=0)


def test_training_progress_gate_rejects_collection_only_run():
    from train_c3_dreamerv3_official import validate_training_progress
    with pytest.raises(RuntimeError,match='0 new updates'):
        validate_training_progress({'new_updates':0,'gnn_parameter_update_l2':0.0},1)
    with pytest.raises(RuntimeError,match='observation encoder'):
        validate_training_progress({'new_updates':2,'gnn_parameter_update_l2':0.0},1)
    validate_training_progress({'new_updates':2,'gnn_parameter_update_l2':1e-6},1)


def test_training_metric_gate_rejects_actor_mask_instability():
    from train_c3_dreamerv3_official import validate_training_metrics
    validate_training_metrics({
        'loss/policy': 0.01, 'imag/invalid_action_rate': 0.0})
    with pytest.raises(FloatingPointError, match='stability limit'):
        validate_training_metrics({'loss/policy': 1e20})
    with pytest.raises(FloatingPointError, match='sampling mask'):
        validate_training_metrics({'imag/invalid_action_rate': 0.01})
    with pytest.raises(FloatingPointError, match='nonfinite'):
        validate_training_metrics({'loss/policy': float('nan')})


def test_training_budget_reaches_replay_warmup_gate():
    from train_c3_dreamerv3_official import validate_replay_budget
    with pytest.raises(ValueError,match='at most 16 replay items'):
        validate_replay_budget(steps=48,envs=4,batch_size=2,
                               replay_length=9,prefill_steps=8)
    assert validate_replay_budget(steps=52,envs=4,batch_size=2,
                                  replay_length=9,prefill_steps=8)==18
    with pytest.raises(ValueError,match='cannot reach prefill'):
        validate_replay_budget(steps=52,envs=4,batch_size=2,
                               replay_length=9,prefill_steps=64)


def test_same_floor_spawn_does_not_depend_on_random_near_sampling():
    from c3_dreamerv3_habitat_env import _same_floor_spawn

    class Pathfinder:
        def snap_point(self, point):
            point = np.asarray(point,dtype=float).copy()
            point[1] = 1.25
            return point

        def get_random_navigable_point(self):
            raise AssertionError('deterministic rings should resolve this floor')

    start = np.asarray([0.,1.25,0.])
    occupied = [start]
    second = _same_floor_spawn(Pathfinder(),start,1.25,occupied,1,20260910)
    occupied.append(second)
    third = _same_floor_spawn(Pathfinder(),start,1.25,occupied,2,20260910)
    distances = (np.linalg.norm(second-start),np.linalg.norm(third-start),
                 np.linalg.norm(third-second))
    assert min(distances) >= .5
    assert second[1] == third[1] == start[1]


def test_same_floor_spawn_retries_rare_valid_floor_samples():
    from c3_dreamerv3_habitat_env import _same_floor_spawn

    class Pathfinder:
        draws = 0

        def snap_point(self, point):
            # Local rings snap to the large floor instead of the target floor.
            return np.asarray([point[0], 2., point[2]])

        def get_random_navigable_point(self):
            self.draws += 1
            return np.asarray([1., 1., 0.] if self.draws > 600
                              else [1., 2., 0.])

        def get_island(self, point):
            return 0

        def distance_to_closest_obstacle(self, point, radius):
            return radius

    pathfinder = Pathfinder()
    start = np.asarray([0., 1., 0.])
    point = _same_floor_spawn(pathfinder, start, 1., [start], 1, 11,
                              required_clearance_m=.08, required_island=0)
    np.testing.assert_allclose(point, [1., 1., 0.])
    assert pathfinder.draws > 600


def test_building_coverage_requires_every_floor_even_when_average_passes():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    p=object.__new__(HabitatObservedProvider)
    p.coverage_floor_denominators_m2={0:1000.,1:100.}
    task=NS(task_type='coverage',floor=None,coverage_target_pct=95.)
    # Area-weighted coverage is 96.36%, but floor 1 has only 60%.
    assert not p._coverage_task_done(task,{0:1000.,1:60.})
    assert not p._coverage_task_done(task,{0:1000.})
    assert p._coverage_task_done(task,{0:950.,1:95.})
    task.floor=1
    assert not p._coverage_task_done(task,{0:1000.,1:94.})
    assert p._coverage_task_done(task,{1:95.})


def test_long_term_reward_keeps_task_success_above_bounded_exploration():
    from c3_dreamerv3_habitat_env import (
        _communication_disconnect_ratio, _coverage_utility,
        _navmesh_floor_areas, _reward_weights)
    weights = _reward_weights('success_first',True)
    assert weights['task_completion'] > weights['coverage_m2']
    assert weights['task_completion'] > (
        weights['task_progress'] + weights['coverage_m2'])
    assert _coverage_utility(0.,100.) == 0.
    assert _coverage_utility(25.,100.) == pytest.approx(.5)
    assert _coverage_utility(200.,100.) == 1.
    positions={'g1':(0.,0.,0.),'go2':(7.,0.,0.),'wheeled':(14.,0.,0.)}
    # Go2 is a valid relay even though G1 and the wheeled base are 14m apart.
    assert _communication_disconnect_ratio(positions,8.) == 0.
    positions['go2']=(20.,0.,0.)
    assert _communication_disconnect_ratio(positions,8.) == pytest.approx(2/3)
    positions['wheeled']=(40.,0.,0.)
    assert _communication_disconnect_ratio(positions,8.) == 1.
    explore = _reward_weights('balanced',False)
    assert explore['task_completion'] == explore['task_failure'] == 0.
    assert explore['task_progress'] == 0.
    assert explore['coverage_m2'] == 6.
    assert weights['decision_step'] < 0.
    assert weights['communication_disconnect_ratio'] < 0.
    assert weights['route_progress'] > 0.
    assert weights['manipulation_success'] > weights['skill_success']
    assert weights['manipulation_failure'] < weights['skill_failure']
    class Pathfinder:
        def get_bounds(self):
            return np.asarray([0.,0.,0.]),np.asarray([1.5,4.,1.])
        def get_topdown_view(self, resolution, height):
            return ([[1,0,1],[0,0,0]] if height == 0.
                    else [[1,1,1],[1,1,1]])
    assert _navmesh_floor_areas(Pathfinder(),(0.,4.),.5,(0.,0.)) == {0:.25,1:1.5}


def test_frozen_behavior_prefers_observed_task_binding_over_free_frontier():
    from evaluate_c3_world_model import choose_observed_plan
    candidates=np.zeros((4,3,12),np.float32)
    # Slot 0 sends all robots to unbound exploration frontiers.
    candidates[0,:,4+1]=1.
    # Slot 1 contains one GOTO whose observed target is bound to a TaskIR node.
    candidates[1,0,1]=1.
    candidates[1,0,3]=1.
    candidates[1,0,4+1]=1.
    observation=dict(candidatevalid=np.asarray([1,1,0,0],np.float32),
                     candidates=candidates.reshape(-1))
    assert choose_observed_plan(observation,8,8,17)==1


def test_parallel_workers_have_isolated_outputs_and_seeds():
    from train_c3_dreamerv3_official import worker_specs
    original = {'kwargs': {'output': '/tmp/observations', 'seed': 17}}
    specs = worker_specs(original, 3)
    assert len({s['kwargs']['seed'] for s in specs}) == 3
    assert specs == worker_specs(original, 3)
    assert len({s['kwargs']['output'] for s in specs}) == 3
    assert original == {'kwargs': {'output': '/tmp/observations', 'seed': 17}}


def test_parallel_workers_can_pin_receipts_to_run_directory(tmp_path):
    from train_c3_dreamerv3_official import worker_specs
    original = {'kwargs': {'output': '/shared/release/output', 'seed': 17}}
    output_root = tmp_path / 'habitat_workers'
    specs = worker_specs(original, 2, output_root=output_root)
    assert [s['kwargs']['output'] for s in specs] == [
        str((output_root / 'worker_000').resolve()),
        str((output_root / 'worker_001').resolve()),
    ]
    assert original['kwargs']['output'] == '/shared/release/output'


def test_resume_manifest_accepts_json_round_trip_but_rejects_changed_contract(tmp_path):
    from train_c3_dreamerv3_official import write_or_verify_manifest
    path = tmp_path / 'integration.json'
    manifest = {'workers': [{'scene_schedule': ({'task_variants': (),
                                                  'skill_targets': ()},)}]}
    write_or_verify_manifest(path, manifest)
    assert json.loads(path.read_text())['workers'][0]['scene_schedule'] == [
        {'task_variants': [], 'skill_targets': []}]
    write_or_verify_manifest(path, manifest)
    changed = {'workers': [{'scene_schedule': ({'task_variants': (),
                                                 'skill_targets': ('cup',)},)}]}
    with pytest.raises(ValueError, match='resume experiment contract differs'):
        write_or_verify_manifest(path, changed)


def test_habitat_workers_are_distributed_across_allocated_gpus():
    from train_c3_dreamerv3_official import worker_specs
    scenes=[dict(scene=f'/tmp/{index}.glb',navmesh=f'/tmp/{index}.navmesh')
            for index in range(8)]
    spec={'qualification':'habitat_observed_exploration',
          'kwargs':{'output':'/tmp/observations','seed':17},'worker_scenes':scenes}
    workers=worker_specs(spec,8,gpu_count=4)
    assert [row['kwargs']['gpu_device_id'] for row in workers]==[0,1,2,3,0,1,2,3]
    with pytest.raises(ValueError,match='GPU count'):
        worker_specs(spec,8,gpu_count=0)


def test_habitat_worker_gpu_offset_reserves_the_learner_device():
    from train_c3_dreamerv3_official import worker_specs
    scenes=[dict(scene=f'/tmp/{index}.glb',navmesh=f'/tmp/{index}.navmesh')
            for index in range(8)]
    spec={'qualification':'habitat_observed_exploration',
          'kwargs':{'output':'/tmp/observations','seed':17},'worker_scenes':scenes}
    workers=worker_specs(spec,8,gpu_count=2,gpu_offset=1)
    assert [row['kwargs']['gpu_device_id'] for row in workers]==[1,2,1,2,1,2,1,2]
    with pytest.raises(ValueError,match='offset'):
        worker_specs(spec,8,gpu_count=2,gpu_offset=-1)


def test_habitat_workers_require_unique_scene_assignments():
    from train_c3_dreamerv3_official import worker_specs
    base = {'qualification':'habitat_observed_exploration',
            'kwargs':{'output':'/tmp/observations','seed':17}}
    with pytest.raises(ValueError, match='distinct scene'):
        worker_specs(base, 2)
    duplicated = dict(base, worker_scenes=[
        {'scene':'/tmp/a.glb','navmesh':'/tmp/a.navmesh'},
        {'scene':'/tmp/a.glb','navmesh':'/tmp/b.navmesh'}])
    with pytest.raises(ValueError, match='duplicate'):
        worker_specs(duplicated, 2)
    distinct = dict(base, worker_scenes=[
        {'scene':'/tmp/a.glb','navmesh':'/tmp/a.navmesh','scene_id':'a'},
        {'scene':'/tmp/b.glb','navmesh':'/tmp/b.navmesh','scene_id':'b'}])
    specs = worker_specs(distinct, 2)
    assert [s['kwargs']['scene'] for s in specs] == ['/tmp/a.glb','/tmp/b.glb']
    assert [s['scene_assignment']['scene_id'] for s in specs] == ['a','b']
    assert [s['scene_schedule_ids'] for s in specs] == [['a'],['b']]
    assert all('worker_scenes' not in s for s in specs)


def test_scene_curriculum_is_sharded_without_dropping_later_scenes():
    from train_c3_dreamerv3_official import worker_specs
    scenes = [dict(scene=f'/tmp/{index}.glb',navmesh=f'/tmp/{index}.navmesh',
                   scene_id=str(index)) for index in range(5)]
    scenes[0].update(instruction='拿杯子',taskir={'schema_version':'taskir_v3'},
                     skill_targets=[{'target_id':'cup'}])
    spec = {'qualification':'habitat_observed_exploration',
            'kwargs':{'output':'/tmp/observations','seed':17},'worker_scenes':scenes}
    workers = worker_specs(spec,2)
    assert [row['scene_schedule_ids'] for row in workers] == [['0','3','4'],['1','2']]
    assert {scene_id for row in workers for scene_id in row['scene_schedule_ids']} == {
        str(index) for index in range(5)}
    assert workers[0]['kwargs']['scene_schedule'][0]['taskir'] is not None
    assert workers[0]['kwargs']['scene_schedule'][1]['taskir'] is None
    assert workers[0]['kwargs']['scene_schedule'][1]['skill_targets'] == ()


def test_scene_curriculum_rotates_categories_across_workers():
    from train_c3_dreamerv3_official import worker_specs
    scenes=[]
    for batch in range(3):
        for category in ('elevator','door','cup','general'):
            identity=f'{category}-{batch}'
            scenes.append(dict(scene=f'/tmp/{identity}.glb',
                navmesh=f'/tmp/{identity}.navmesh',scene_id=identity,
                scene_category=category))
    spec={'qualification':'habitat_observed_exploration',
          'kwargs':{'output':'/tmp/observations','seed':17},'worker_scenes':scenes}
    workers=worker_specs(spec,4)
    assert all(len({row['scene_category'] for row in worker['kwargs']['scene_schedule']})==3
               for worker in workers)


def test_each_rotated_episode_is_pinned_to_a_fresh_habitat_process():
    from train_c3_dreamerv3_official import episode_worker_spec,worker_specs
    scenes=[dict(scene=f'/tmp/{i}.glb',navmesh=f'/tmp/{i}.navmesh',scene_id=str(i))
            for i in range(4)]
    scenes[0]['task_variants']=[
        {'variant_id':'floor-1','instruction':'一层'},
        {'variant_id':'floor-2','instruction':'二层'}]
    base={'qualification':'habitat_observed_exploration','factory':'unused:factory',
          'kwargs':{'output':'/tmp/observations','seed':31},'worker_scenes':scenes}
    worker=worker_specs(base,2)[0]
    first=episode_worker_spec(worker,0)
    second=episode_worker_spec(worker,1)
    third=episode_worker_spec(worker,2)
    assert first['scene_assignment']['scene_id']=='0'
    assert second['scene_assignment']['scene_id']=='3'
    assert 'scene_schedule' not in first['kwargs']
    assert first['kwargs']['seed']==second['kwargs']['seed']==worker['kwargs']['seed']
    assert (first['kwargs']['episode_index_offset'],second['kwargs']['episode_index_offset'])==(0,1)
    assert first['scene_assignment']['variant_id']=='floor-1'
    assert third['scene_assignment']['variant_id']=='floor-2'
    assert second['kwargs']['task_variants']==()
    assert third['kwargs']['task_variants']==()


def test_worker_metadata_preserves_scene_and_variant_identity():
    from types import SimpleNamespace
    from c3_dreamerv3_worker import worker_metadata
    provider=SimpleNamespace(
        current_scene_assignment={'instruction':'active task'},
        episode_seed=99,spawn_resolution_distance_m=1.25,
        scene='/tmp/active.scene')
    env=SimpleNamespace(provider=provider)
    spec={'worker_index':3,
          'scene_assignment':{'scene_id':'floor-scene','variant_id':'floor-2'},
          'kwargs':{'seed':17,'output':'/tmp/out','scene':'/tmp/base.scene'}}
    row=worker_metadata(env,spec)
    assert row['scene_assignment']=={
        'scene_id':'floor-scene','variant_id':'floor-2','instruction':'active task'}
    assert row['episode_seed']==99
    assert row['spawn_resolution_distance_m']==1.25
    assert row['scene']=='/tmp/active.scene'


def test_observed_teacher_prioritizes_ready_task_with_stable_ties():
    from types import SimpleNamespace
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import PlanAction, PlanControl, RequestArm

    provider = HabitatObservedProvider.__new__(HabitatObservedProvider)
    provider.runtime = SimpleNamespace(parse_result=SimpleNamespace(
        mission=SimpleNamespace(subtasks=(
            SimpleNamespace(task_id='cover'),
            SimpleNamespace(task_id='call'),
            SimpleNamespace(task_id='select')))))
    provider.task_order = SimpleNamespace(
        completed_task_ids=frozenset({'cover'}), ready=lambda task: task == 'call')
    bindings = (
        SimpleNamespace(binding_id='frontier', source_task_id=''),
        SimpleNamespace(binding_id='call-binding', source_task_id='call'),
        SimpleNamespace(binding_id='select-binding', source_task_id='select'))
    plans = (
        PlanAction('explore', (), (), controls=(
            PlanControl('g1', RequestArm.ASSIGN_FRONTIER, 'frontier', 'f1'),)),
        PlanAction('call-a', (), (), controls=(
            PlanControl('g1', RequestArm.PRESS, 'call-binding', 'button'),)),
        PlanAction('call-b', (), (), controls=(
            PlanControl('g1', RequestArm.PRESS, 'call-binding', 'button'),
            PlanControl('go2', RequestArm.ASSIGN_FRONTIER, 'frontier', 'f1'))),
        PlanAction('blocked-select', (), (), controls=(
            PlanControl('g1', RequestArm.PRESS, 'select-binding', 'button'),)))
    provider.decision = SimpleNamespace(
        planning_snapshot=SimpleNamespace(bindings=bindings), plan_menu=plans)

    first = provider.observed_teacher_plan(seed=7, step=3)
    second = provider.observed_teacher_plan(seed=7, step=3)
    assert first == second == 2


def test_simple_elevator_uses_two_floor_geometry_metadata(tmp_path):
    from c3_dreamerv3_scene_pool import _elevator_task_variants
    directory=tmp_path/'elevator/g1_simple_two_floor_elevator'
    directory.mkdir(parents=True)
    (directory/'elevator_navmesh_exclusion.json').write_text(json.dumps({
        'floors':[{'floor_y_m':0.},{'floor_y_m':4.1}]}))
    variants=_elevator_task_variants(tmp_path,'g1_simple_two_floor_elevator')
    assert len(variants)==2
    task=variants[0]
    assert task['variant_id']=='g1_simple_two_floor_elevator:team:all_floors_1'
    assert task['spawn_center_xyz']==[1.37,0.,1.55]
    select=task['skill_targets'][1]
    assert select['facility']['required_occupants']==['g1','go2','wheeled']
    assert select['facility']['floor_levels_m']==[0.,4.1]
    assert select['facility']['floor_step']==1
    assert select['position_xyz']==[0.,0.,1.02]
    inspect=next(row for row in task['taskir']['subtasks']
                 if row['id']=='inspect_floor1')
    assert inspect['semantic_goal']['target_kind']=='object_instance'
    coverage=[row for row in task['taskir']['subtasks']
              if row['type']=='coverage']
    assert [(row['floor'],row['coverage_target_pct']) for row in coverage]==[(0,95),(1,95)]
    assert select['facility']['minimum_departure_coverage_pct']==95.
    return_task=variants[1]
    assert return_task['variant_id']=='g1_simple_two_floor_elevator:team:all_floors_1_0'
    assert {'inspect_floor1','call_floor1_leg1','select_down_leg1',
            'inspect_floor0'}.issubset({
                row['id'] for row in return_task['taskir']['subtasks']})
    assert ['inspect_floor1','call_floor1_leg1'] in return_task['taskir']['precedence']
    assert ['call_floor1_leg1','select_down_leg1'] in return_task['taskir']['precedence']
    assert ['select_down_leg1','inspect_floor0'] in return_task['taskir']['precedence']
    return_select=next(row for row in return_task['skill_targets']
                       if row['target_id'].endswith('select:1:down'))
    assert return_select['facility']['served_floor']==1
    assert return_select['facility']['floor_step']==-1


def test_three_floor_elevator_visits_adjacent_floors_and_returns(tmp_path):
    from c3_dreamerv3_scene_pool import _elevator_task_variants
    from graph_scorer.c3.task_ir.schema import parse_taskir_v3
    from graph_scorer.c3.task_ir.canonicalizer import build_query_set
    directory=tmp_path/'elevator/habitat_three_floor_asset'
    directory.mkdir(parents=True)
    (directory/'navmesh_metadata.json').write_text(json.dumps({
        'metadata':{'floor_levels_m':[0.,3.,6.]},
        'elevator':{'cabin_xz':[0.,0.],'portal_xz':[0.,1.]}}))
    variants=_elevator_task_variants(tmp_path,'habitat_three_floor_asset')
    assert [row['variant_id'].split('all_floors_')[-1] for row in variants] == [
        '1_2','1_2_1_0']
    for variant in variants:
        mission=parse_taskir_v3(variant['taskir'])
        queries,unresolved=build_query_set(mission,variant['instruction'])
        assert not unresolved
        assert len(queries.queries)==len([
            row for row in variant['taskir']['subtasks'] if 'semantic_goal' in row])
    return_task=variants[1]
    selects=[row for row in return_task['skill_targets']
             if row.get('facility',{}).get('action')=='select']
    assert [row['facility']['floor_step'] for row in selects]==[1,1,-1,-1]
    assert [row['facility']['served_floor'] for row in selects]==[0,1,2,1]
    assert len({row['label'] for row in selects})==4
    edges=return_task['taskir']['precedence']
    assert ['inspect_floor2','call_floor2_leg2'] in edges
    assert ['select_down_leg2','call_floor1_leg3'] in edges
    assert ['call_floor1_leg3','select_down_leg3'] in edges


def test_pick_place_uses_same_floor_receptacle_and_truthful_label(tmp_path):
    import gzip
    import hashlib
    from c3_dreamerv3_scene_pool import _mp3d_pick_place
    root=tmp_path
    directory=root/'interactive_objects_mp3d_ycb'
    directory.mkdir()
    matrix=lambda x,y,z:[[1,0,0,x],[0,1,0,y],[0,0,1,z],[0,0,0,1]]
    payload={'episodes':[dict(episode_id='3',scene_id='data/mp3d/scene-a/scene-a.glb',
        rigid_objs=[['065-a_cups.object_config.json',matrix(1.,2.,3.)]],
        goal_receptacles=[
            ['frl_apartment_table_01_:0000',matrix(4.,8.,5.),[4.,8.,5.]],
            ['frl_apartment_wall_cabinet_01_:0000',matrix(6.,2.2,7.),[6.,2.2,7.]]]),
        dict(episode_id='4',scene_id='data/mp3d/scene-a/scene-a.glb',
            rigid_objs=[['065-b_cups.object_config.json',matrix(1.,2.,3.)]],
            goal_receptacles=[
                ['frl_apartment_wall_cabinet_01_:0001',
                 matrix(1.5,2.1,3.5),[1.5,2.1,3.5]]]) ]}
    with gzip.open(directory/'mp3d_episodes.json.gz','wt') as stream:
        json.dump(payload,stream)
    screening_path=tmp_path/'screening.json'
    screening=dict(schema='c3_mp3d_body_reachable_pairs_v1',
                   episode_dataset_sha256=hashlib.sha256(
                       (directory/'mp3d_episodes.json.gz').read_bytes()).hexdigest(),
                   scenes={'scene-a':dict(episode_id=4,
                       cup_handle='065-b_cups.object_config.json',
                       receptacle_handle='frl_apartment_wall_cabinet_01_:0001')})
    screening_path.write_text(json.dumps(screening))
    task=_mp3d_pick_place(root,'scene-a',screening_path=screening_path)
    assert task['source_episode_id']==4
    assert task['source_receptacle_handle'].startswith('frl_apartment_wall_cabinet')
    assert task['source_receptacle_planar_distance_m']==pytest.approx(2**-.5)
    assert task['source_receptacle_vertical_delta_m']==pytest.approx(.1)
    assert task['skill_targets'][1]['detection_radius_m']==3.
    assert task['skill_targets'][1]['label']=='柜子'
    assert task['taskir']['subtasks'][2]['semantic_goal']['label']=='柜子'
    assert '把杯子放进柜子' in task['instruction']
    assert task['taskir']['subtasks'][0]['coverage_target_pct']==95
    from c3_dreamerv3_scene_pool import _mp3d_task_variants
    locate,manipulate=_mp3d_task_variants(
        root,'scene-a',screening_path=screening_path)
    assert locate['variant_id']=='scene-a:explore_and_find_cup'
    assert locate['spawn_center_xyz'] is None
    assert [row['type'] for row in locate['taskir']['subtasks']] == [
        'coverage','semantic_search','comm_relay']
    assert len(locate['skill_targets']) == 1
    assert manipulate['variant_id']=='scene-a:pick_place_cup'
    screening['scenes']['scene-a']=None
    screening_path.write_text(json.dumps(screening))
    locate_only=_mp3d_task_variants(root,'scene-a',screening_path=screening_path)
    assert len(locate_only)==1
    assert locate_only[0]['variant_id']=='scene-a:explore_and_find_cup'


def test_simulator_semantics_are_noisy_causal_and_reproducible():
    from graph_scorer.c3.world_model.sim_semantics import (
        NoisySimulatorSemanticSensor, SemanticNoiseConfig)
    config = SemanticNoiseConfig(miss_probability=0.,position_std_m=.1,
        confidence_mean=.8,confidence_std=0.,max_delay_segments=0,
        stale_after_segments=2)
    target = {'track:cup':dict(target_id='track:cup',kind='object',label='杯子',
        position_xyz=[2.,0.,3.],detection_radius_m=1.,held_by=None)}
    positions = {'g1':(2.5,0.,3.)}
    first = NoisySimulatorSemanticSensor(config); first.reset(42)
    second = NoisySimulatorSemanticSensor(config); second.reset(42)
    assert first.observe(target,{'g1':(20.,0.,30.)},segment=0,capture_time=0.) == ((),())
    rows,admitted = first.observe(target,positions,segment=1,capture_time=1.)
    repeated = second.observe(target,positions,segment=1,capture_time=1.)
    assert (rows,admitted) == repeated
    assert admitted == (('track:cup',('g1',)),)
    assert rows[0]['confidence'] == .8
    assert rows[0]['pose_xy'] != (2.,3.)
    stale,_ = first.observe(target,{'g1':(20.,0.,30.)},segment=4,capture_time=4.)
    assert stale[0]['status'] == 'LOST'


def test_train_ratio_is_independent_of_worker_batching():
    from train_c3_dreamerv3_official import TrainRatioScheduler, resolve_train_ratio
    ratio, source = resolve_train_ratio(None, 4, 8, 32)
    assert ratio == 64 and source == 'legacy_train_every'
    assert resolve_train_ratio(None, None, 8, 32) == (64., 'train_ratio')
    with pytest.raises(ValueError, match='not both'):
        resolve_train_ratio(64, 4, 8, 32)
    counts = []
    for workers in (1, 2, 4, 8):
        scheduler = TrainRatioScheduler(64, 8 * 32)
        updates = 0
        for _ in range(256 // workers):
            for _ in range(workers):
                updates += scheduler.step()
        counts.append(updates)
    assert counts == [64,64,64,64]


def test_global_skill_ids_and_embodiment_masks_are_fixed():
    from graph_scorer.c3.world_model.agentic_skills import (
        AgentSkill, GLOBAL_SKILL_ORDER, capability_mask, skill_for_request_arm)
    from graph_scorer.c3.planning.contracts import RequestArm
    assert [value.value for value in GLOBAL_SKILL_ORDER] == [
        'HOLD','GOTO','OPEN','CLOSE','PRESS_BUTTON','PICK','PLACE','CLIMB_STAIRS']
    assert capability_mask('g1').tolist() == [1.]*8
    assert capability_mask('go2').tolist() == [1.,1.,0.,0.,0.,0.,0.,1.]
    assert capability_mask('wheeled').tolist() == [1.,1.,0.,0.,0.,0.,0.,0.]
    assert skill_for_request_arm(RequestArm.ASSIGN_FRONTIER) is AgentSkill.GOTO
    assert skill_for_request_arm(RequestArm.PRESS) is AgentSkill.PRESS_BUTTON
    assert skill_for_request_arm(RequestArm.TRAVERSE_STAIR) is AgentSkill.CLIMB_STAIRS


def test_atomic_pick_place_skill_has_observation_and_inventory_gates():
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    skills = HighLevelSkillExecutor([
        dict(target_id='track:cup',kind='object',label='杯子',position_xyz=[0,0,0],
             detection_radius_m=1.),
        dict(target_id='track:table',kind='receptacle',label='桌子',position_xyz=[2,0,0],
             detection_radius_m=1.)])
    assert not skills.admissible('g1',RequestArm.PICK,'track:cup')
    skills.update_observed({'g1':(.5,0,0),'go2':(8,0,0),'wheeled':(8,0,0)})
    assert skills.admissible('g1',RequestArm.PICK,'track:cup')
    assert not skills.admissible('go2',RequestArm.PICK,'track:cup')
    assert not skills.admissible('g1',RequestArm.PLACE,'track:table')
    picked = skills.execute('g1','g1',RequestArm.PICK,'track:cup',(.5,0,0))
    assert picked['effect'] == 'held_relation_added'
    assert skills.policy_state()['held_by'] == {'g1':'track:cup'}
    skills.update_observed({'g1':(2,0,0)})
    placed = skills.execute('g1','g1',RequestArm.PLACE,'track:table',(2,0,0))
    assert placed['effect'] == 'support_relation_added'
    state = skills.policy_state()
    assert state['held_by'] == {}
    assert state['targets']['track:cup']['placed_on'] == 'track:table'


def test_cross_robot_completion_gate_stays_execution_internal():
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    skills = HighLevelSkillExecutor([dict(
        target_id='track:goal',kind='receptacle',position_xyz=[0,0,0],
        completion_robot_id='wheeled',completion_radius_m=.8)])
    internal = skills.internal_target('track:goal')
    assert internal['completion_robot_id'] == 'wheeled'
    assert internal['completion_radius_m'] == pytest.approx(.8)
    assert 'completion_robot_id' not in skills.policy_state()['targets']['track:goal']
    assert skills.admissible('wheeled',RequestArm.ASSIGN_STATIC,'track:goal')
    assert not skills.admissible('go2',RequestArm.ASSIGN_STATIC,'track:goal')


def test_static_navigation_tolerance_is_not_wheeled_arm_reach():
    import inspect
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.world_model.agentic_skills import ROBOT_PROFILES
    assert ROBOT_PROFILES['wheeled']['continuous_capability'][4] == 0.
    assert HabitatObservedProvider.navigation_goal_tolerance_m == pytest.approx(.8)
    assert inspect.signature(HabitatObservedProvider.__init__).parameters[
        'frontier_min_cluster_size'].default == 2
    assert inspect.signature(HabitatObservedProvider.__init__).parameters[
        'rgbd_pixel_stride'].default == 4


def test_frontier_endpoint_faces_last_nonzero_route_segment():
    from c3_dreamerv3_habitat_env import _frontier_endpoint_heading
    assert _frontier_endpoint_heading(((0.,0.),(1.,0.),(1.,0.))) == pytest.approx(
        -np.pi/2.)
    assert _frontier_endpoint_heading(((1.,1.),)) is None


def test_data_guard_distinguishes_actor_hold_from_menu_deadlock():
    from train_c3_dreamerv3_official import DecisionDataGuard
    candidates=np.zeros((2,3,12),np.float32)
    candidates[:,:,4]=1.
    row=dict(is_first=False,is_last=False,candidatevalid=np.ones(2),
             candidates=candidates.reshape(-1),plan=0)
    guard=DecisionDataGuard(limit=3)
    guard.check(row,0)
    guard.check(row,1)  # Different workers cannot share a streak.
    guard.check(row,0)
    candidates[1,0,4:6]=[0.,1.]
    guard.check(row,0)  # Actor may choose HOLD while GOTO is available.
    assert guard.streaks[0]==0
    candidates[1,0,4:6]=[1.,0.]
    guard.check(row,0)
    guard.check(row,0)
    with pytest.raises(RuntimeError,match='only HOLD for 3'):
        guard.check(row,0)
    row['is_first']=True
    guard.check(row,0)
    assert guard.streaks[0]==0


def test_navmesh_clearance_subtracts_baked_radius_once():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import _navmesh_extra_clearance
    pf=NS(nav_mesh_settings=NS(agent_radius=.1))
    assert _navmesh_extra_clearance(pf,.36)==pytest.approx(.26)
    assert _navmesh_extra_clearance(pf,.38)==pytest.approx(.28)
    assert _navmesh_extra_clearance(pf,.30)==pytest.approx(.20)
    pf.nav_mesh_settings.agent_radius=.4
    assert _navmesh_extra_clearance(pf,.36)==0.


def test_exploration_spawn_excludes_tiny_island_and_unsafe_body():
    from c3_dreamerv3_habitat_env import _exploration_spawn
    class Pathfinder:
        num_islands=2
        def __init__(self):
            self.points=iter([[1.,0.,0.],[0.,0.,0.],[0.,0.,1.]])
        def island_area(self,index):
            return [29.,1.9][index]
        def get_island(self,point):
            return int(point[0])
        def get_random_navigable_point(self):
            return next(self.points)
        def distance_to_closest_obstacle(self,point,radius):
            return radius if point[2] else 0.
    point,_=_exploration_spawn(Pathfinder())
    np.testing.assert_allclose(point,[0.,0.,1.])


def test_search_spawn_rejects_wrong_floor_island_obstacles_and_target():
    from c3_dreamerv3_habitat_env import _task_search_spawn, _same_floor_spawn
    class Pathfinder:
        def __init__(self):
            self.index = 0
        def snap_point(self, point):
            return np.asarray(point)
        def get_island(self, point):
            return int(point[0] < 0)
        def distance_to_closest_obstacle(self, point, radius):
            return 0. if point[0] == 3 else radius
        def get_random_navigable_point(self):
            options = [[4.,-5.,0.],[-4.,1.,0.],[3.,1.,0.],[0.,1.,0.],[4.,1.,0.]]
            point = options[self.index % len(options)]
            self.index += 1
            return point
    target = [dict(position_xyz=[0.,1.,0.])]
    point,_ = _task_search_spawn(Pathfinder(),target,123)
    np.testing.assert_allclose(point,[4.,1.,0.])
    pf = Pathfinder()
    point = _same_floor_spawn(pf,np.asarray([0.,1.,0.]),1.,[],0,200,
                             required_clearance_m=.36,required_island=0)
    assert pf.get_island(point) == 0
    class WrongFloor(Pathfinder):
        def snap_point(self, point):
            return np.asarray([0.,-5.,0.])
    with pytest.raises(ValueError,match='same-floor approach'):
        _task_search_spawn(WrongFloor(),target,123)


def test_spawn_and_macro_endpoint_enforce_body_clearance():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider, _same_floor_spawn
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl

    class Pathfinder:
        def snap_point(self, point):
            return np.asarray(point)
        def distance_to_closest_obstacle(self, point, radius):
            return 0. if point[0] >= 2. or point[0] < .1 else radius
        def try_step(self, start, end):
            return np.asarray(end)
    pf = Pathfinder()
    spawn = _same_floor_spawn(pf,np.zeros(3),0.,[],0,1,required_clearance_m=.36)
    assert pf.distance_to_closest_obstacle(spawn,.36) == .36
    state = NS(position=np.asarray([.5,0.,.5]))
    agent = NS(get_state=lambda:state,set_state=lambda updated:None)
    p = object.__new__(HabitatObservedProvider)
    p.agents = {'g1':agent}
    p.sim = NS(pathfinder=pf)
    p.robot_floor_y = {'g1':0.}
    p.skills = NS(sync_carried=lambda *args:None)
    p._closed_door_blocks = lambda *args:False
    p.capture = lambda:None
    plan = NS(controls=(PlanControl('g1',RequestArm.ASSIGN_STATIC,'binding','target'),))
    traces = {'g1':[]}
    failures = p._commit_high_level_route_endpoints(plan,{'g1':[(.5,.5),(1.5,.5),(2.5,.5)]},traces)
    assert failures == {'g1':'physical_route_endpoint_blocked'}
    # try_step accepts 2.5, but the body would collide there; stop at 1.5.
    np.testing.assert_allclose(state.position,[1.5,0.,.5])
    # The physical prefix already reached x=1.5; the macro may not revisit
    # x=.5 when its remaining endpoint is blocked.
    seen=[]
    def forward_only(start,end):
        seen.append(float(end[0]))
        return np.asarray(end)
    pf.try_step=forward_only
    p._commit_high_level_route_endpoints(plan,{'g1':[(.5,.5),(1.5,.5),(2.5,.5)]},
                                         traces,progress_indices={'g1':2})
    assert seen==[2.5]
    np.testing.assert_allclose(state.position,[1.5,0.,.5])


@pytest.mark.parametrize('detour_available', (True,False))
def test_interaction_contact_detour_uses_delivered_cells_or_reports_block(detour_available):
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl

    class Pathfinder:
        nav_mesh_settings = NS(agent_radius=0.)
        def try_step(self, start, end):
            return np.asarray(end)
        def distance_to_closest_obstacle(self, point, radius):
            return 0. if np.linalg.norm(np.asarray(point)[[0,2]]-[2.5,1.5]) < .05 else radius
        def find_path(self, path):
            raise AssertionError('physical NavMesh path must not supply a policy detour')

    grid = (np.zeros((7,7),np.int8) if detour_available
            else np.full((7,7),-1,np.int8))
    if not detour_available:
        grid[1,1:5] = 0
    state = NS(position=np.asarray([1.5,0.,1.5]))
    agent = NS(get_state=lambda:state,set_state=lambda updated:None)
    provider = object.__new__(HabitatObservedProvider)
    provider.agents = {'g1':agent}
    provider.sim = NS(pathfinder=Pathfinder())
    provider.producer = NS(grid=grid,origin_xy=(0.,0.),resolution_m=1.,map_revision=1)
    provider.robot_floor_y = {'g1':0.}
    provider.robot_floor_id = {'g1':0}
    provider.skills = NS(sync_carried=lambda *args:None,
                         internal_target=lambda target_id:{'position_xyz':[4.5,0.,1.5]})
    provider._closed_door_blocks = lambda *args:False
    provider.quat_from_angle_axis = lambda *args:None
    provider.capture = lambda:None
    plan = NS(controls=(PlanControl('g1',RequestArm.PLACE,'binding','target'),))
    failures = provider._commit_high_level_route_endpoints(
        plan,{'g1':[(1.5,1.5),(2.5,1.5),(3.5,1.5),(4.5,1.5)]},
        {'g1':[[1.5,0.,1.5]]},progress_indices={'g1':1})

    details = provider.route_execution_details['g1']
    if detour_available:
        assert failures == {}
        assert details['contact_detours'] >= 1
        assert details['target_distance_m'] <= 1.3
        assert not np.allclose(state.position, [1.5,0.,1.5])
    else:
        assert failures == {'g1':'physical_interaction_route_body_clearance'}
        assert details['last_block_reason'] == 'body_clearance'
        np.testing.assert_allclose(state.position,[1.5,0.,1.5])


def test_contact_detour_accepts_another_observed_approach_endpoint():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl

    class Pathfinder:
        nav_mesh_settings = NS(agent_radius=0.)
        def try_step(self, start, end):
            return np.asarray(end)
        def distance_to_closest_obstacle(self, point, radius):
            return (0. if np.linalg.norm(
                np.asarray(point)[[0,2]]-[2.5,1.5]) < .05 else radius)

    grid=np.zeros((7,7),np.int8)
    grid[1,4]=1  # the original endpoint is unavailable after contact
    state=NS(position=np.asarray([1.5,0.,1.5]),rotation=None)
    provider=object.__new__(HabitatObservedProvider)
    provider.agents={'g1':NS(get_state=lambda:state,set_state=lambda updated:None)}
    provider.sim=NS(pathfinder=Pathfinder())
    provider.producer=NS(grid=grid,origin_xy=(0.,0.),resolution_m=1.,map_revision=1)
    provider.robot_floor_y={'g1':0.}
    provider.robot_floor_id={'g1':0}
    provider.delivered_track_xy={'target':(4.5,1.5)}
    provider.skills=NS(sync_carried=lambda *args:None,
                       internal_target=lambda target_id:{'position_xyz':[4.5,0.,1.5]})
    provider._closed_door_blocks=lambda *args:False
    provider.quat_from_angle_axis=lambda *args:None
    provider.capture=lambda:None
    plan=NS(controls=(PlanControl('g1',RequestArm.PLACE,'binding','target'),))
    failures=provider._commit_high_level_route_endpoints(
        plan,{'g1':[(1.5,1.5),(2.5,1.5),(3.5,1.5),(4.5,1.5)]},
        {'g1':[[1.5,0.,1.5]]},progress_indices={'g1':1})
    assert not failures
    assert provider.route_execution_details['g1']['contact_detours'] > 0
    assert provider.route_execution_details['g1']['target_distance_m'] <= 1.3


def test_contact_detour_prefers_close_observed_approach_when_available():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider

    provider=object.__new__(HabitatObservedProvider)
    provider.producer=NS(grid=np.zeros((7,7),np.int8),origin_xy=(0.,0.),
                         resolution_m=1.,map_revision=1)
    provider.robot_floor_id={'g1':0}
    route=provider._delivered_interaction_detour(
        'g1',np.asarray([3.5,0.,1.5]),(4.5,1.5),
        np.asarray([2.5,1.5]),set(),'binding',1.15)
    assert route
    assert np.linalg.norm(np.asarray(route[-1])-[4.5,1.5]) <= .7
    assert not np.allclose(route[-1],[3.5,1.5])


def test_interaction_commit_checks_clearance_between_waypoints():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl

    class Pathfinder:
        nav_mesh_settings = NS(agent_radius=0.)
        def try_step(self, start, end):
            return np.asarray(end)
        def distance_to_closest_obstacle(self, point, radius):
            return 0. if abs(float(point[0])-2.25) < .025 else radius

    grid=np.full((7,7),-1,np.int8)
    grid[1,1:5]=0
    state=NS(position=np.asarray([1.5,0.,1.5]),rotation=None)
    provider=object.__new__(HabitatObservedProvider)
    provider.agents={'g1':NS(get_state=lambda:state,set_state=lambda updated:None)}
    provider.sim=NS(pathfinder=Pathfinder())
    provider.producer=NS(grid=grid,origin_xy=(0.,0.),resolution_m=1.,map_revision=1)
    provider.robot_floor_y={'g1':0.}
    provider.robot_floor_id={'g1':0}
    provider.skills=NS(sync_carried=lambda *args:None,
                       internal_target=lambda target_id:{'position_xyz':[4.5,0.,1.5]})
    provider._closed_door_blocks=lambda *args:False
    provider.quat_from_angle_axis=lambda *args:None
    provider.capture=lambda:None
    plan=NS(controls=(PlanControl('g1',RequestArm.PICK,'binding','target'),))
    failures=provider._commit_high_level_route_endpoints(
        plan,{'g1':[(1.5,1.5),(2.5,1.5),(3.5,1.5),(4.5,1.5)]},
        {'g1':[[1.5,0.,1.5]]},progress_indices={'g1':1})
    assert failures['g1']=='physical_interaction_route_body_clearance'
    blocked=provider.route_execution_details['g1']['last_blocked_waypoint_xyz']
    assert blocked[0]==pytest.approx(2.25,abs=.025)
    assert state.position[0]==pytest.approx(1.5)


@pytest.mark.parametrize('robot', ('g1', 'go2', 'wheeled'))
def test_planar_navigation_rejects_cross_floor_navmesh_snap(robot):
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl

    # The apt_2 failure snapped a wheeled GOTO from a 0.12 m floor to 0.81 m.
    # A planar route may not silently become a stair or elevator transition.
    state = NS(position=np.asarray([.5, .12, .5]))
    agent = NS(get_state=lambda: state, set_state=lambda updated: None)
    pathfinder = NS(
        try_step=lambda start, end: np.asarray([end[0], .81, end[2]]),
        distance_to_closest_obstacle=lambda point, radius: radius,
    )
    provider = object.__new__(HabitatObservedProvider)
    provider.agents = {robot: agent}
    provider.sim = NS(pathfinder=pathfinder)
    provider.robot_floor_y = {robot: .12}
    provider.skills = NS(sync_carried=lambda *args: None)
    provider._closed_door_blocks = lambda *args: False
    provider.capture = lambda: None
    plan = NS(controls=(PlanControl(robot, RequestArm.ASSIGN_STATIC,
                                    'binding', 'target'),))
    failures = provider._commit_high_level_route_endpoints(
        plan, {robot: ((1.5, .5),)}, {robot: []})

    assert failures == {robot: 'physical_route_endpoint_blocked'}
    np.testing.assert_allclose(state.position, [.5, .12, .5])


def test_rgbd_capture_rejects_off_floor_pose_before_map_fusion():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider

    provider = object.__new__(HabitatObservedProvider)
    provider.tick = 0
    provider.dt = 1.
    provider.agents = {'wheeled': NS(get_state=lambda: NS(
        position=np.asarray([2.93, .81, -2.09])))}
    provider.robot_floor_y = {'wheeled': .12}
    provider.sim = NS(get_sensor_observations=lambda index: pytest.fail(
        'off-floor RGB-D must not be fused into the declared floor'))

    with pytest.raises(ValueError, match='portal skill'):
        provider.capture()


def test_unfinished_all_hold_episode_ends_before_training_data_guard():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import PlanControl, RequestArm

    provider = object.__new__(HabitatObservedProvider)
    provider.only_hold_streak = 0
    hold = NS(plan_menu=(NS(controls=(PlanControl('g1', RequestArm.HOLD),)),))
    goto = NS(plan_menu=(NS(controls=(PlanControl('g1', RequestArm.ASSIGN_FRONTIER,
                                               'binding', 'frontier'),)),))

    for _ in range(7):
        assert not provider._only_hold_dead_end(hold, task_done=False)
    assert provider._only_hold_dead_end(hold, task_done=False)
    assert provider.only_hold_streak == 8
    assert not provider._only_hold_dead_end(goto, task_done=False)
    assert provider.only_hold_streak == 0
    assert not provider._only_hold_dead_end(hold, task_done=True)


def test_frontier_observation_renders_four_views_and_charges_team_time():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm, PlanControl
    p = object.__new__(HabitatObservedProvider)
    states = {r:NS(position=np.zeros(3),rotation=1.+0.j) for r in p.robots}
    p.agents = {r:NS(get_state=lambda r=r:states[r],set_state=lambda s:None) for r in p.robots}
    p.sim = NS(step_physics=lambda dt:None)
    p.dt,p.tick = .1,10
    p.quat_from_angle_axis = lambda angle,axis:np.exp(1j*angle)
    captures=[]
    p.capture = lambda:captures.append((p.tick,states['g1'].rotation,states['go2'].rotation))
    energy={r:0. for r in p.robots}; traces={r:[] for r in p.robots}
    plan=NS(controls=(PlanControl('g1',RequestArm.ASSIGN_FRONTIER,'b','f'),
                      PlanControl('go2',RequestArm.HOLD),PlanControl('wheeled',RequestArm.HOLD)))
    p._observe_frontier_arrivals(plan,traces,energy)
    assert len(captures)==4 and p.tick==46
    assert len({round(x[1].real,5)+round(x[1].imag,5)*1j for x in captures})==4
    assert all(x[2]==1.+0.j for x in captures)
    assert energy['g1']==pytest.approx(35.*3.6/3600.)
    assert energy['go2']==pytest.approx(5.*3.6/3600.)
    p._observe_frontier_arrivals(NS(controls=(PlanControl('g1',RequestArm.HOLD),)),traces,energy)
    assert len(captures)==4 and p.tick==46


def test_frontier_route_uses_safe_end_of_same_patch_when_centroid_is_blocked():
    from types import SimpleNamespace as NS
    from dataclasses import replace
    from graph_scorer.c3.world_state.types import FrontierPatch
    from graph_scorer.c3.planning.delivered_route_facts import DeliveredOccupancyRouteFactsBuilder
    grid=np.full((50,50),-1,np.int8)
    grid[10:25,10:25]=0
    grid[10,25:45]=0       # Observed narrow ray beyond a wide room.
    grid[11,25:45]=1
    patch=FrontierPatch('p','l',(8.1,2.1),21,100,
        cells_xy=tuple((x,10) for x in range(24,45)))
    builder=DeliveredOccupancyRouteFactsBuilder(
        required_clearance_m_by_robot={'g1':.36,'go2':.38,'wheeled':.30},
        frontier_goal_tolerance_m=.6)
    cycle=dict(map_evidence=NS(grid=grid,origin_xy=(0.,0.),resolution_m=.2,
                               map_evidence_id='observed',revision=1),
        robot_snapshot=NS(robots=tuple((r,r,3.,3.,100.,True)
            for r in ('g1','go2','wheeled'))),
        bindings=(NS(binding_id='b',patch_id='p',static_goal_ref=None,stair_portal_ref=None),),
        frontier_patches=(replace(patch,cells_xy=()),))
    assert all(not r.world_waypoints_xy for r in builder(cycle).values())
    cycle['frontier_patches']=(patch,)
    routes=builder(cycle)
    for (robot,_),route in routes.items():
        assert route.world_waypoints_xy
        assert route.clearance_m>=builder.required_clearance_m_by_robot[robot]
        assert all(grid[row,col]==0 for row,col in route.path_cells)
        assert route.world_waypoints_xy[-1][0]<5.
    # Another observed boundary exists in the room, but is not a member of
    # this patch. A narrow-only patch must remain unavailable.
    cycle['frontier_patches']=(replace(patch,cells_xy=tuple((x,10) for x in range(35,45))),)
    assert all(not r.world_waypoints_xy for r in builder(cycle).values())


def test_frontier_patch_preserves_observed_cells_in_frozen_identity():
    from dataclasses import replace
    from graph_scorer.c3.world_state.belief import materialize_map_evidence,extract_frontier_patches
    from graph_scorer.c3.canonical import canonical_sha256
    grid=np.full((30,30),-1,np.int8);grid[10:20,10:20]=0
    evidence=materialize_map_evidence(grid,.2,(0.,0.),1)
    patches,_=extract_frontier_patches(evidence,min_cluster_size=1)
    assert patches
    for patch in patches:
        assert len(patch.cells_xy)==patch.cell_count
        assert all(grid[y,x]==0 for x,y in patch.cells_xy)
        assert canonical_sha256(patch.canonical()) != canonical_sha256(
            replace(patch,cells_xy=()).canonical())


def test_frontier_approach_keeps_clearance_and_rejects_occluded_goal():
    from graph_scorer.c3.planning.delivered_route_facts import build_delivered_astar_route
    grid=np.zeros((15,15),np.int8);grid[2,:]=1
    kwargs=dict(start_xy=(1.5,2.1),goal_xy=(1.5,.7),origin_xy=(0.,0.),
        resolution_m=.2,required_clearance_m=.36,map_evidence_id='m',map_revision=1,
        robot_id='g1',binding_id='f')
    assert not build_delivered_astar_route(grid,**kwargs).world_waypoints_xy
    route=build_delivered_astar_route(grid,**kwargs,goal_tolerance_m=.6,frontier_approach=True)
    assert route.world_waypoints_xy and route.clearance_m>=.36
    assert route.world_waypoints_xy[-1][1]>.7
    # A nearby but occluded frontier cannot be observed from across a wall.
    kwargs['goal_xy']=(1.5,.3)
    assert not build_delivered_astar_route(grid,**kwargs,
        goal_tolerance_m=.8,frontier_approach=True).world_waypoints_xy


def test_coverage_counts_only_the_denominator_support_with_shifted_belief():
    from types import SimpleNamespace as NS
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    p = object.__new__(HabitatObservedProvider)
    p.robot_floor_id = {'g1':0,'go2':0,'wheeled':0}
    p.resolution = .2
    p.coverage_grid_origin = np.asarray([0.,0.])
    p.coverage_floor_support = {0:frozenset({(0,0),(0,1),(1,0),(1,1)})}
    # Many visible free cells belong to other islands and must not inflate
    # coverage. A shifted belief is registered onto the denominator lattice.
    p.producer = NS(grid=np.zeros((8,8),np.int8),origin_xy=(.02,.03))
    cells=p._current_coverage_cells()
    assert cells == {(0,0,0),(0,0,1),(0,1,0),(0,1,1)}
    p.producer.grid[0,0] = -1
    assert len(p._current_coverage_cells()) == 3


def test_frozen_observation_abi_rejects_changed_frontier_capacity(tmp_path):
    from types import SimpleNamespace as NS
    from train_c3_dreamerv3_official import validate_frozen_observation_spaces
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'observation_spaces':{
        'graphmask':{'dtype':'<f4','shape':[484]}}}))
    frozen={'path':str(tmp_path)}
    with pytest.raises(ValueError,match='observation ABI differs'):
        validate_frozen_observation_spaces(frozen,{
            'graphmask':NS(dtype=np.dtype('float32'),shape=(516,))})
    validate_frozen_observation_spaces(frozen,{
        'graphmask':NS(dtype=np.dtype('float32'),shape=(484,))})


def test_elevator_press_moves_required_team_without_granting_wheel_skills():
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    facility = dict(facility_id='lift',type='elevator',floor_levels_m=[0.,3.2],
        cabin_xz=[0.,0.],portal_xz=[0.,1.],boarding_radius_m=2.,capacity=3,
        required_occupants=['g1','go2','wheeled'])
    skills = HighLevelSkillExecutor([
        dict(target_id='call',kind='button',position_xyz=[0.,1.,1.],observed=True,
             facility=dict(**facility,action='call',served_floor=0)),
        dict(target_id='select',kind='button',position_xyz=[0.,1.,0.],observed=True,
             facility=dict(**facility,action='select',served_floor=0,
                           floor_step=1))])
    team={'g1':(0.,0.,1.),'go2':(.2,0.,1.),'wheeled':(-.2,0.,1.)}
    skills.update_robot_state(team)
    assert not skills.admissible('wheeled',RequestArm.PRESS,'call',
                                 robot_xyz=team['wheeled'])
    skills.execute('g1','g1',RequestArm.PRESS,'call',team['g1'],
                   team_robot_positions=team)
    receipt=skills.execute('g1','g1',RequestArm.PRESS,'select',(0.,0.,0.),
                           team_robot_positions=team)
    assert set(receipt['moved_robots']) == {'g1','go2','wheeled'}
    assert skills.policy_state()['robot_floors'] == {
        'g1':1,'go2':1,'wheeled':1}


def test_select_direction_is_explicit_in_observation_and_action_context():
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    from graph_scorer.c3.world_model.raw_graph import (
        RAW_NODE_WIDTH, _candidate_action_context)
    facility = dict(facility_id='lift', type='elevator',
                    floor_levels_m=[0.,3.,6.], cabin_xz=[0.,0.],
                    portal_xz=[0.,1.], required_occupants=['g1'], capacity=3)
    targets = [dict(target_id=f'select:{name}',kind='button',
                    position_xyz=[0.,3.,1.],observed=True,
                    facility=dict(**facility,action='select',served_floor=1,
                                  floor_step=step))
               for name,step in (('up',1),('down',-1))]
    skills = HighLevelSkillExecutor(targets)
    states = skills.policy_state()['targets']
    assert [states[f'select:{name}']['destination_floor'] for name in ('up','down')] == [-1,-1]
    assert [states[f'select:{name}']['select_floor_step'] for name in ('up','down')] == [1,-1]
    nodes = np.zeros((5,RAW_NODE_WIDTH),np.float32)
    types = np.zeros(5,np.float32)
    types[3:] = 6
    nodes[3,-2] = 1.  # up
    nodes[4,-1] = 1.  # down
    candidates = np.zeros((2,3,12),np.float32)
    candidates[:,0,1] = 1.  # real target node
    candidates[0,0,0],candidates[1,0,0] = 3.,4.
    contexts = _candidate_action_context(nodes,types,candidates,np.ones(2,np.float32))
    assert contexts.shape == (2,64)
    assert not np.array_equal(contexts[0],contexts[1])


def test_select_press_moves_exactly_one_floor_per_action():
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    facility=dict(facility_id='lift',type='elevator',floor_levels_m=[0.,3.,6.],
        cabin_xz=[0.,0.],portal_xz=[0.,1.],boarding_radius_m=2.,capacity=3,
        required_occupants=['g1'])
    legs=((0,1),(1,1),(2,-1),(1,-1))
    targets=[]
    for leg,(floor,step) in enumerate(legs):
        targets.extend([
            dict(target_id=f'call:{leg}',kind='button',observed=True,
                 position_xyz=[0.,floor*3.,1.],
                 facility=dict(**facility,action='call',served_floor=floor)),
            dict(target_id=f'select:{leg}',kind='button',observed=True,
                 position_xyz=[0.,floor*3.,1.],
                 facility=dict(**facility,action='select',served_floor=floor,
                               floor_step=step))])
    skills=HighLevelSkillExecutor(targets)
    arrivals=[]
    for leg,(floor,step) in enumerate(legs):
        team={'g1':(0.,float(floor*3),1.)}
        skills.execute('g1','g1',RequestArm.PRESS,f'call:{leg}',team['g1'],
                       team_robot_positions=team)
        receipt=skills.execute('g1','g1',RequestArm.PRESS,f'select:{leg}',team['g1'],
                               team_robot_positions=team)
        arrivals.append(receipt['arrival_floor'])
        assert receipt['arrival_floor']-receipt['departure_floor']==step
    assert arrivals==[1,2,1,0]
    assert skills.policy_state()['robot_floors']['g1']==0
    with pytest.raises(ValueError,match='floor_step'):
        HighLevelSkillExecutor([dict(target_id='old',kind='button',
            position_xyz=[0.,0.,1.],facility=dict(
                **facility,action='select',served_floor=0,destination_floor=2))])


def test_interaction_route_stops_at_observed_free_cell_inside_reach():
    from graph_scorer.c3.planning.delivered_route_facts import build_delivered_astar_route
    grid = np.zeros((8,8),np.int8)
    grid[5,5] = 1  # an object/receptacle cell itself is not a navigation goal
    route = build_delivered_astar_route(grid,start_xy=(.5,.5),goal_xy=(5.5,5.5),
        origin_xy=(0,0),resolution_m=1.,required_clearance_m=.1,
        map_evidence_id='map',map_revision=1,robot_id='g1',binding_id='pick',
        goal_tolerance_m=1.5)
    assert route.world_waypoints_xy
    assert np.linalg.norm(np.asarray(route.world_waypoints_xy[-1])-[5.5,5.5]) <= 1.5
    exact = build_delivered_astar_route(grid,start_xy=(.5,.5),goal_xy=(5.5,5.5),
        origin_xy=(0,0),resolution_m=1.,required_clearance_m=.1,
        map_evidence_id='map',map_revision=1,robot_id='g1',binding_id='pick')
    assert not exact.world_waypoints_xy
    unknown = np.full((4,4),-1,np.int8)
    witnessed = build_delivered_astar_route(
        unknown,start_xy=(1.5,1.5),goal_xy=(1.9,1.5),origin_xy=(0,0),
        resolution_m=1.,required_clearance_m=.3,map_evidence_id='map',
        map_revision=2,robot_id='g1',binding_id='open',goal_tolerance_m=.8)
    assert witnessed.world_waypoints_xy == ((1.5,1.5),)
    assert witnessed.clearance_m == pytest.approx(.3)


def test_delivered_astar_searches_longer_clearance_safe_route():
    from graph_scorer.c3.planning.delivered_route_facts import build_delivered_astar_route
    grid = np.zeros((9,9),np.int8)
    grid[4,4] = 1
    route = build_delivered_astar_route(
        grid,start_xy=(1.5,4.5),goal_xy=(7.5,4.5),origin_xy=(0.,0.),
        resolution_m=1.,required_clearance_m=1.5,map_evidence_id='map',
        map_revision=1,robot_id='wheeled',binding_id='wide-detour')
    assert route.world_waypoints_xy
    assert route.clearance_m >= 1.5
    assert route.distance_m > 6.8


def test_frozen_holdout_gate_verifies_episode_bytes(tmp_path):
    import hashlib
    from train_c3_dreamerv3_official import verify_frozen_holdout
    frozen = tmp_path/'frozen'
    frozen.mkdir()
    episode = frozen/'episode_000.npz'
    episode.write_bytes(b'fixed-evaluation-bytes')
    manifest = dict(
        schema='c3_frozen_observed_openloop',seed=22,max_horizon=20,
        training_replay_excluded=True,
        episodes=[dict(file=episode.name,sha256=hashlib.sha256(
            episode.read_bytes()).hexdigest(),scene_id='heldout',variant_id=None,
            episode_seed=33)])
    payload=json.dumps(manifest,sort_keys=True,separators=(',',':'),
                       ensure_ascii=False).encode()
    manifest['frozen_sha256']=hashlib.sha256(payload).hexdigest()
    (frozen/'manifest.json').write_text(json.dumps(manifest))
    result=verify_frozen_holdout(
        frozen,training_seed=11,logdir=tmp_path/'run',
        training_spec={'exclude_scene_ids':['heldout']})
    assert result['files_verified']==1
    episode.write_bytes(b'mutated')
    with pytest.raises(ValueError,match='episode hash mismatch'):
        verify_frozen_holdout(
            frozen,training_seed=11,logdir=tmp_path/'run',
            training_spec={'exclude_scene_ids':['heldout']})


def test_trajectory_audit_rejects_same_first_segments(tmp_path):
    from train_c3_dreamerv3_official import audit_trajectory_diversity
    specs = []
    for worker in range(2):
        output = tmp_path / f'worker_{worker:03d}'
        output.mkdir()
        specs.append({'kwargs':{'output':str(output)}})
        with (output/'execution_receipts.jsonl').open('w') as stream:
            for robot in ('g1','go2','wheeled'):
                stream.write(json.dumps(dict(episode_id=f'e{worker}',physics_tick_begin=0,
                    robot_id=robot,points_xyz=[[0,0,0],[1,0,0]]))+'\n')
    with pytest.raises(RuntimeError, match='duplicate worker trajectories'):
        audit_trajectory_diversity(specs)
    path = Path(specs[1]['kwargs']['output'])/'execution_receipts.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row['points_xyz'][1][0] += 1
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    audit = audit_trajectory_diversity(specs)
    assert audit['passed']
    assert audit['comparisons'] == 1


def test_trajectory_audit_compares_different_physics_sample_counts(tmp_path):
    from train_c3_dreamerv3_official import audit_trajectory_diversity
    specs = []
    for worker, points in enumerate((
            [[0, 0, 0], [1, 0, 0]],
            [[0, 0, 0], [.5, 0, 0], [2, 0, 0]])):
        output = tmp_path / f'worker_{worker:03d}'
        output.mkdir()
        specs.append({'kwargs': {'output': str(output)}})
        with (output / 'execution_receipts.jsonl').open('w') as stream:
            for robot in ('g1', 'go2', 'wheeled'):
                stream.write(json.dumps(dict(episode_id=f'e{worker}',
                    physics_tick_begin=0, robot_id=robot,
                    points_xyz=points)) + '\n')
    audit = audit_trajectory_diversity(specs)
    assert audit['passed']
    assert audit['comparisons'] == 1


def test_parallel_space_validation_checks_dimensions_and_bounds():
    from train_c3_dreamerv3_official import same_spaces
    from types import SimpleNamespace
    def space(shape=(3,), high=64):
        return SimpleNamespace(dtype=np.dtype('int32'),shape=shape,
                               low=np.array(0),high=np.array(high))
    assert same_spaces({'plan':space()}, {'plan':space()})
    assert not same_spaces({'plan':space()}, {'plan':space((4,))})
    assert not same_spaces({'plan':space()}, {'plan':space(high=32)})
    assert not same_spaces({'plan':space()}, {'other':space()})


def test_long_term_environment_does_not_import_short_term_scorer(tmp_path):
    # A fresh process catches imports hidden by pytest's module cache.
    script = '''
import importlib.abc
import sys
class RejectScorer(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {
            'graph_scorer.c3.planning.hetero_neural',
            'graph_scorer.c3.planning.neural',
            'graph_scorer.c3.planning.stch',
            'graph_scorer.c3.planning.probe_checkpoint',
            'graph_scorer.c3.planning.online',
        }:
            raise AssertionError('long-term chain imported scorer: '+fullname)
sys.meta_path.insert(0, RejectScorer())
from c3_dreamerv3_contract_fixture import make_env
env = make_env(sys.argv[1])
try:
    obs = env.reset()
    slot = int(obs['candidatevalid'].nonzero()[0][0])
    env.step({'reset': False, 'plan': slot})
finally:
    env.close()
'''
    import os
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, '-c', script, str(tmp_path)],
                   env=environment, check=True, capture_output=True, text=True, timeout=90)


def test_contextual_action_and_invalid_padding_replay(tmp_path):
    env = make_env(str(tmp_path))
    try:
        obs = env.reset()
        assert obs['graphmask'][:3].tolist() == [1.,1.,1.]
        assert obs['candidatevalid'].sum() > 0
        n = len(env.decision.plan_menu)
        contexts = obs['candidatecontext'].reshape(64, -1)
        assert contexts.shape == (64, 64)
        assert np.isfinite(contexts).all()
        assert np.all(contexts[n:] == 0)
        if n > 1:
            assert np.unique(contexts[:n], axis=0).shape[0] > 1
        from graph_scorer.c3.world_model.agentic_skills import capability_mask
        nodes = obs['graphnodes'].reshape(len(obs['graphmask']),-1)
        assert nodes[0,36:44].tolist() == capability_mask('g1').tolist()
        assert nodes[1,36:44].tolist() == capability_mask('go2').tolist()
        assert nodes[2,36:44].tolist() == capability_mask('wheeled').tolist()
        assert obs['is_first'] and not obs['is_terminal']
        assert n < 64
        after = env.step({'reset': False, 'plan': np.int32(n)})
        assert after['reward'] == pytest.approx(-1.01)
        assert after['log/invalid_proposal'] == 1
        actions = [json.loads(s) for s in (env.writer.directory/'policy_actions.jsonl').read_text().splitlines()]
        physical = [json.loads(s) for s in (env.writer.directory/'transitions.jsonl').read_text().splitlines()]
        assert actions[0]['requested_slot'] == n
        assert actions[0]['executed_plan_id'] == physical[0]['plan']['plan_id']
        assert all(c['arm'] == 'HOLD' for c in physical[0]['plan']['controls'])
        assert physical[0]['reward'] == -.01
        assert not hasattr(env.encoder,'model')
        assert not hasattr(env.provider.runtime,'model')
        assert set(obs) == set(after)
        assert all(obs[k].shape == after[k].shape for k in obs)
    finally:
        env.close()


def test_no_silent_menu_truncation(tmp_path):
    env = make_env(str(tmp_path), max_plans=1)
    try:
        with pytest.raises(ValueError, match='capacity exceeded'):
            env.reset()
    finally:
        env.close()


def test_time_limit_does_not_become_terminal(tmp_path):
    env = make_env(str(tmp_path))
    env.provider.length = 1
    try:
        env.reset()
        obs = env.step({'reset':False, 'plan':np.int32(0)})
        assert obs['is_last'] and not obs['is_terminal']
        episode = env.boundary.metadata['episode_id']
        obs = env.step({'reset':True, 'plan':np.int32(0)})
        assert obs['is_first'] and obs['reward'] == 0
        assert env.boundary.metadata['episode_id'] != episode
    finally:
        env.close()
