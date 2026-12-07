from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from graph_scorer.c3.planning.habitat_rgbd_belief import DeliveredRgbdBeliefProducer,DeliveredRgbdBeliefError
from graph_scorer.c3.world_model.observations import build_observed_boundary,ObservedEpisodeWriter
from graph_scorer.c3.world_model.decision import ObservedDecisionBuilder
from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures,NODE_WIDTH
from graph_scorer.c3.planning.bridge import PerceptionCapability
from graph_scorer.c3.planning.hetero_graph import NODE_FEATURE_DIMS,EDGE_FEATURE_DIMS
from graph_scorer.c3.planning.delivered_route_facts import DeliveredOccupancyRouteFactsBuilder


def ingest(producer,tick):
    for i,robot in enumerate(('g1','go2','wheeled')):
        rgb=np.full((24,32,3),i*40,np.uint8)
        depth=np.full((24,32),2.,np.float32)
        transform=np.eye(4);transform[1,3]=1.;transform[0,3]=i*.2
        producer.ingest(robot_id=robot,frame_id=f'{robot}:{tick}',rgb=rgb,depth=depth,
                        world_from_camera=transform,floor_y_m=0.,capture_time=tick,
                        arrival_time=tick,ready_time=tick,delivery_time=tick,information_cutoff=tick)


def test_frontier_capacity_expands_only_the_frontier_block():
    base=RawGraphFeatures(max_nodes=32,max_frontiers=32)
    expanded=RawGraphFeatures(max_nodes=32,max_frontiers=256)
    assert base.capacities['task']==expanded.capacities['task']==32
    assert base.capacities['frontier']==32
    assert expanded.capacities['frontier']==256
    assert expanded.count-base.count==224


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    producer=DeliveredRgbdBeliefProducer(origin_xy=(-4,-4),shape=(40,40),resolution_m=.2,pixel_stride=1)
    model=RawGraphFeatures()
    caps={r:PerceptionCapability(True,False,False) for r in ('g1','go2','wheeled')}
    runtime=ObservedDecisionBuilder('探索整栋建筑',caps)
    def boundary(tick,route_watermarks=None):
        ingest(producer,tick)
        policy=producer.policy_input(information_cutoff=tick,
            robot_rows=[(r,r,i*.2,0.,100.,True) for i,r in enumerate(caps)])
        from graph_scorer.c3.planning.contracts import PlanControl,RequestArm
        policy['incumbent_controls']=tuple(PlanControl(r,RequestArm.HOLD) for r in caps)
        if route_watermarks is not None:policy['delivered_watermarks']=route_watermarks
        kw={k:v for k,v in policy.items() if k not in ('schema_version','provenance','route_facts_by_binding')}
        decision=runtime.decide(**kw,route_facts_builder=DeliveredOccupancyRouteFactsBuilder(
            required_clearance_m_by_robot={r:.05 for r in caps}))
        result=build_observed_boundary(policy,decision,producer.delivered_rgbd(information_cutoff=tick),episode_id='scene:episode')
        return result,policy,decision
    boundary.runtime=runtime
    return producer,model,boundary


def test_actual_rgbd_producer_to_existing_gnn_and_frontiers(setup):
    producer,model,make=setup
    boundary,_,decision=make(1.)
    assert np.any(boundary.tensors['occupancy']==-1)
    assert np.any(boundary.tensors['occupancy']==0)
    assert len(decision.cycle_result['frontier_patches'])>0
    assert 'predicted_outcomes' not in boundary.metadata
    encoded=model(boundary,decision)
    assert boundary.metadata['robot_ids']==['g1','go2','wheeled']
    assert encoded['graphmask'][:3].tolist()==[1.,1.,1.]
    team=encoded['graphnodes'].reshape(len(encoded['graphmask']),-1)[model.offsets['team']]
    assert team[NODE_WIDTH:NODE_WIDTH+4].tolist()==[.5,.5,.5,.5]
    assert not hasattr(decision,'predicted_outcomes')
    assert not hasattr(make.runtime,'model')
    assert encoded['candidatevalid'].sum()==len(decision.plan_menu)


def test_world_model_menu_bounds_atomic_frontier_proposals(setup):
    from graph_scorer.c3.planning.action_space import build_plan_menu,validate_plan_action
    _,_,make=setup
    _,_,decision=make(1.)
    menu=build_plan_menu(decision.planning_snapshot,max_plan_actions=64,
                         max_atoms_per_robot=1)
    assigned={(member.robot_id,member.binding_id)
              for plan in menu for member in plan.members}
    assert all(sum(robot_id==robot for robot_id,_ in assigned)<=1
               for robot in ('g1','go2','wheeled'))
    assert len(menu)<=8  # status quo plus all subsets of three bounded atoms
    for plan in menu:
        validate_plan_action(decision.planning_snapshot,plan)


def test_bounded_menu_retains_atomic_interaction_before_joint_combinations():
    from graph_scorer.c3.planning.action_space import build_plan_menu
    from graph_scorer.c3.planning.contracts import (
        BindingKind, PlanningSnapshot, RequestArm, RobotCapability, RouteFacts,
        SpatialBindingV3)

    route = RouteFacts('route', clearance_m=1., required_clearance_m=.1)
    bindings = [SpatialBindingV3(
        binding_id=f'frontier-{index}', kind=BindingKind.FRONTIER,
        target_id=f'frontier-{index}', conflict_key=f'frontier-{index}',
        request_arm=RequestArm.ASSIGN_FRONTIER, route=route)
        for index in range(10)]
    bindings.append(SpatialBindingV3(
        binding_id='select-down', kind=BindingKind.STATIC,
        target_id='select-down', conflict_key='elevator',
        request_arm=RequestArm.PRESS, route=route))
    snapshot = PlanningSnapshot(
        snapshot_id='snapshot', revision=1,
        robots=(
            RobotCapability('g1', skill_profile=frozenset({'button_press'})),
            RobotCapability('go2'), RobotCapability('wheeled')),
        bindings=tuple(bindings))

    menu = build_plan_menu(snapshot, max_plan_actions=64, max_atoms_per_robot=8)
    singles = [plan for plan in menu if len(plan.members) == 1]
    assert len(menu) == 64
    assert menu[0].status_quo
    assert all(len(plan.members) == 1 for plan in menu[1:25])
    assert len(singles) == 24
    assert any(plan.members[0].request_arm is RequestArm.PRESS for plan in singles)


def test_late_frames_and_truth_injection_are_rejected(setup):
    producer,_,make=setup
    boundary,policy,decision=make(1.)
    raw=producer.delivered_rgbd(information_cutoff=1.)
    bad=deepcopy(policy);bad['facility_truth']={'door_open':True}
    with pytest.raises(ValueError,match='non-observation'):
        build_observed_boundary(bad,decision,raw,episode_id='scene:episode')
    raw['g1']['evidence']['delivery_time']=2.
    with pytest.raises(ValueError,match='unavailable'):
        build_observed_boundary(policy,decision,raw,episode_id='scene:episode')
    ingest(producer,2.)
    with pytest.raises(DeliveredRgbdBeliefError,match='after requested cutoff'):
        producer.delivered_rgbd(information_cutoff=1.)
    # Already captured boundary is independent of subsequent producer mutations.
    boundary.validate()


def test_noisy_semantic_teacher_provenance_never_exposes_exact_target_pose(setup):
    producer,_,make=setup
    _,policy,decision=make(1.)
    policy['provenance'].update(
        semantic_evidence_source='c3_noisy_simulator_semantics_v1',
        semantic_training_teacher=True,
        semantic_direct_annotation_pose_exposed=False,
        semantic_noise=dict(miss_probability=.15,position_std_m=.08,
            confidence_mean=.85,confidence_std=.08,max_delay_segments=2,
            stale_after_segments=8))
    skill_state={'held_by':{},'robot_floors':{'g1':0},
        'targets':{'track:cup':dict(observed=True,held_by=None,placed_on=None,
            opened=False,pressed=False,facility_type='NONE',facility_state='NONE',
            facility_action='NONE',current_floor=-1,destination_floor=-1,
            select_floor_step=0,
            served_floor=-1,door_open=False,occupants=[],capacity=0,
            route_enabled=True)}}
    boundary=build_observed_boundary(policy,decision,
        producer.delivered_rgbd(information_cutoff=1.),episode_id='scene:episode',
        skill_state=skill_state)
    assert boundary.metadata['skill_state']==skill_state
    assert 'position_xyz' not in boundary.metadata['skill_state']['targets']['track:cup']
    assert boundary.metadata['provenance']['semantic_direct_annotation_pose_exposed'] is False
    leaked=deepcopy(skill_state)
    leaked['targets']['track:cup']['position_xyz']=[1.,0.,2.]
    with pytest.raises(ValueError,match='only discrete observed effects'):
        build_observed_boundary(policy,decision,
            producer.delivered_rgbd(information_cutoff=1.),episode_id='scene:episode',
            skill_state=leaked)


def test_model_input_hash_and_map_revision_are_bound(setup):
    producer,model,make=setup
    boundary,policy,decision=make(1.)
    policy['grid']=policy['grid'].copy();policy['grid'][0,0]=0
    with pytest.raises(ValueError,match='map/cutoff'):
        build_observed_boundary(policy,decision,producer.delivered_rgbd(information_cutoff=1.),episode_id='scene:episode')
    boundary.tensors['rgb_0'][0,0,0]=99
    with pytest.raises(ValueError,match='modified'):
        model(boundary,decision)


def test_actual_observation_episode_alignment_and_terminal(setup,tmp_path):
    _,_,make=setup
    before,_,_=make(1.);after,_,_=make(2.)
    writer=ObservedEpisodeWriter(tmp_path/'episode','scene:episode');writer.start(before)
    plan=before.metadata['plan_menu'][0]['plan_id']
    with pytest.raises(ValueError,match='non-contiguous'):
        writer.append(before=after,after=before,plan_id=plan,reward=0.,terminated=False)
    writer.append(before=before,after=after,plan_id=plan,reward=.2,terminated=True)
    with pytest.raises(ValueError,match='not active'):
        writer.append(before=after,after=after,plan_id=plan,reward=0.,terminated=False)
    rows=[json.loads(x) for x in (tmp_path/'episode/transitions.jsonl').read_text().splitlines()]
    assert len(rows)==1 and rows[0]['plan']['plan_id']==plan


def test_gnn_observation_retains_executed_history_and_topology(setup):
    from test_traversed_topology import _append
    # Build a valid observation graph with history using the existing runtime
    # ledger, not by inventing an encoded history vector.
    producer,model,make=setup
    runtime=make.runtime
    for robot in ('g1','go2','wheeled'):
        _append(runtime.cycle.ledger_for(robot),tick=1)
    boundary,_,decision=make(2.,{r:1 for r in ('g1','go2','wheeled')})
    encoded=model(boundary,decision)
    active=encoded['graphmask']>0
    assert (encoded['graphtypes'][active]==7).sum()==3
    assert (encoded['graphtypes'][active]==8).sum()>0


@pytest.mark.parametrize('history', [False, True])
@pytest.mark.parametrize('topology', [False, True])
def test_memory_switches_remove_summaries_without_changing_menu(setup, history, topology):
    from test_traversed_topology import _append
    from graph_scorer.c3.planning.hetero_graph import ROBOT_FEATURE_LAYOUT
    _, base, make = setup
    for robot in ('g1', 'go2', 'wheeled'):
        _append(make.runtime.cycle.ledger_for(robot), tick=1)
    boundary, _, decision = make(2., {r:1 for r in ('g1', 'go2', 'wheeled')})
    frozen = deepcopy(boundary.metadata)
    shared_history = deepcopy(decision.cycle_result['route_memory'])
    from graph_scorer.c3.planning.canonical import canonical_bytes
    physical_menu = [canonical_bytes(plan) for plan in decision.plan_menu]
    menu = decision.action_table_sha256
    original = base(boundary, decision)
    encoder = RawGraphFeatures(include_history=history, include_topology=topology)
    obs = encoder(boundary, decision)
    assert {k:v.shape for k,v in obs.items()} == {k:v.shape for k,v in original.items()}
    active = obs['graphmask'] > 0
    assert bool((obs['graphtypes'][active] == 7).any()) is history
    assert bool((obs['graphtypes'][active] == 8).any()) is topology
    if not history:
        nodes = obs['graphnodes'].reshape(len(active), -1)
        for i, name in enumerate(ROBOT_FEATURE_LAYOUT):
            if name.startswith('history_'):
                assert not nodes[:3, i].any(), name
        assert nodes[encoder.offsets['team'], 7] == 0
    assert boundary.metadata == frozen
    assert decision.action_table_sha256 == menu
    assert decision.cycle_result['route_memory'] == shared_history
    assert [canonical_bytes(plan) for plan in decision.plan_menu] == physical_menu
    np.testing.assert_array_equal(obs['candidatevalid'], original['candidatevalid'])


def test_memory_restore_keeps_encoder_controls(setup):
    from test_traversed_topology import _append
    _, _, make = setup
    _append(make.runtime.cycle.ledger_for('g1'), tick=1)
    state = make.runtime.cycle.snapshot_policy_state()
    encoder = RawGraphFeatures(include_history=False, include_topology=True, adaptive_history_enabled=False)
    make.runtime.cycle.restore_policy_state(state)
    boundary, _, decision = make(2., {'g1':1})
    obs = encoder(boundary, decision)
    assert not (obs['graphtypes'][obs['graphmask'] > 0] == 7).any()
    assert (obs['graphtypes'][obs['graphmask'] > 0] == 8).any()
