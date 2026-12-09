"""Delivered producer wiring: identity, causal facts, masks, and policy ABI."""
from dataclasses import replace
import numpy as np
import pytest
from graph_scorer.c3.planning.contracts import RequestArm
from graph_scorer.c3.planning.feasibility_contract import Boundary
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame, transition_supervision
from graph_scorer.c3.world_model.nsr_delivered import delivered_frame, candidate_mapping
from test_semantic_candidate_abi import fixture


def frame(step=0, *, target='door', generation=0, identity=True, future=False):
    snapshot, plans, mission = fixture()
    binding = replace(snapshot.bindings[0], target_id=target)
    snapshot = replace(snapshot, snapshot_id=f'snapshot-{step}', revision=step,
                       bindings=(binding,))
    boundary = Boundary('episode', step, snapshot.snapshot_id, snapshot.revision)
    receipt = dict(boundary=boundary, mission=mission, completed_task_ids=[])
    tracks = ([dict(global_track_id=target, persistent_identity='sensor-instance',
                    identity_generation=generation, last_capture_time=step+int(future),
                    kind='door')] if identity else [])
    return delivered_frame(snapshot, boundary, robot_ids=('a','b','c'),
        telemetry={r.robot_id:dict(alive=r.alive) for r in snapshot.robots},
        robot_manifest={}, compiler_receipt=receipt, delivered_tracks=tracks,
        skill_state={'targets':{target:dict(observed=True,opened=False)},'held_by':{}},
        information_cutoff=step), plans


def test_routing_rename_preserves_persistent_instance_pairing():
    before,_ = frame()
    after,_ = frame(1,target='renamed-route-target')
    sup = transition_supervision(tensorize_frame(before),tensorize_frame(after))
    assert sup.matched_entities.tolist() == [True]
    assert sup.mask[...,2].any()


def test_generation_change_never_pairs():
    before,_ = frame()
    after,_ = frame(1,generation=1)
    sup = transition_supervision(tensorize_frame(before),tensorize_frame(after))
    assert not sup.matched_entities.any()
    assert not sup.mask.any()


def test_future_semantic_receipt_is_not_current_evidence():
    current,_ = frame(future=True)
    assert not current.contexts[0].matchable
    assert not any(f.scope == 'target_identity' for f in current.facts)


def test_unpairable_supervision_is_masked_and_missing_manifest_unknown():
    before,_ = frame(identity=False)
    after,_ = frame(1,identity=False)
    sup = transition_supervision(tensorize_frame(before),tensorize_frame(after))
    assert not sup.mask.any()
    known = tensorize_frame(before).arrays['skill_avail_known']
    hold = tuple(a.value for a in RequestArm).index('HOLD')
    assert not np.delete(known,hold,axis=1).any()


def test_candidate_mapping_is_explicit_and_targetless_is_not_an_entity():
    current,plans = frame()
    mapping = candidate_mapping(current,plans,max_plans=5)
    assert mapping['nsr_candidate_entity'][0].tolist() == [0,-1,-1]
    assert mapping['nsr_candidate_skill'][0,0] == tuple(a.value for a in RequestArm).index('OPEN')
    assert not mapping['nsr_candidate_mapped'][2:].any()


def test_current_inputs_have_no_future_labels_or_audit_references():
    current,_ = frame()
    batch = tensorize_frame(current,entity_capacity=4,robot_capacity=3)
    inputs = batch.current_inputs()
    assert inputs['entity_feasibility'].shape == (4,3,10,3)
    assert np.isfinite(inputs['entity_feasibility']).all()
    assert not any('identity' in key or 'next' in key for key in inputs)
    with pytest.raises(ValueError,match='capacity'):
        tensorize_frame(current,entity_capacity=0)


def test_wrong_boundary_compiler_receipt_does_not_certify_readiness():
    snapshot,_,mission = fixture()
    boundary = Boundary('episode',0,snapshot.snapshot_id,snapshot.revision)
    current = delivered_frame(snapshot,boundary,robot_ids=('a','b','c'),
        telemetry={},robot_manifest={},delivered_tracks=[],skill_state={},
        information_cutoff=0,compiler_receipt=dict(
            boundary=replace(boundary,step=1),mission=mission,completed_task_ids=[]))
    assert not tensorize_frame(current).arrays['entity_feasibility_known'][...,2].any()


def test_route_receipt_mismatch_rejected_and_default_reservations_not_attested():
    snapshot,_,mission = fixture()
    boundary = Boundary('episode',0,snapshot.snapshot_id,snapshot.revision)
    kwargs=dict(robot_ids=('a','b','c'),telemetry={},robot_manifest={},
        delivered_tracks=[],skill_state={},information_cutoff=0,compiler_receipt=None)
    receipt=dict(boundary=boundary,contract_version=snapshot.route_contract_version,
        routes=(),map_evidence_id='',map_revision=-1)
    with pytest.raises(ValueError,match='route receipt disagrees'):
        delivered_frame(snapshot,boundary,route_receipt=receipt,**kwargs)
    current=delivered_frame(snapshot,boundary,**kwargs)
    assert not any(f.path==('snapshot','reservations') for f in current.facts)
    assert not tensorize_frame(current).arrays['entity_feasibility_known'][...,0].any()


def test_incomplete_robot_declaration_cannot_become_support_truth():
    snapshot,_,mission = fixture()
    boundary=Boundary('episode',0,snapshot.snapshot_id,snapshot.revision)
    with pytest.raises(ValueError,match='disagrees with snapshot'):
        delivered_frame(snapshot,boundary,robot_ids=('a','b','c'),
            telemetry={},robot_manifest={'a':{'skill_profile':['invented']}},
            delivered_tracks=[],skill_state={},information_cutoff=0,compiler_receipt=None)


def test_teacher_artifact_aligns_next_labels_and_masks_final_row(tmp_path):
    from graph_scorer.c3.planning.feasibility_tensor import write_record
    from graph_scorer.c3.world_model.nsr_delivered import teacher_supervision
    before,_=frame()
    after,_=frame(1)
    write_record(tmp_path/'frame_000000.npz',tensorize_frame(before,entity_capacity=4))
    write_record(tmp_path/'frame_000001.npz',tensorize_frame(after,entity_capacity=4))
    arrays=teacher_supervision(tmp_path,2)
    assert arrays['nsr_next_matched'][0,0]
    assert arrays['nsr_next_mask'][0].any()
    assert not arrays['nsr_next_mask'][-1].any()
    assert arrays['nsr_next_applicability_known'][0].any()
    assert not arrays['nsr_next_applicability_known'][-1].any()
    assert not arrays['nsr_next_applicable'][-1].any()
    with pytest.raises(ValueError,match='frame count'):
        teacher_supervision(tmp_path,3)


def test_real_semantic_proxy_refresh_keeps_lifecycle_identity():
    from graph_scorer.c3.world_model.sim_semantics import (
        NoisySimulatorSemanticSensor,SemanticNoiseConfig)
    sensor=NoisySimulatorSemanticSensor(SemanticNoiseConfig(
        miss_probability=0.,max_delay_segments=0))
    targets={'door':dict(target_id='door',label='door',kind='door',
                        position_xyz=[0,0,0],detection_radius_m=2)}
    first,_=sensor.observe(targets,{'a':[0,0,0]},segment=0,capture_time=1.)
    second,_=sensor.observe(targets,{'a':[0,0,0]},segment=1,capture_time=2.)
    assert first[0]['persistent_identity']==second[0]['persistent_identity']
    assert first[0]['identity_generation']==second[0]['identity_generation']==0
    assert first[0]['last_capture_time']<second[0]['last_capture_time']
    assert second[0]['kind']=='door'


def test_future_applicability_is_identity_matched_delivered_evidence():
    from graph_scorer.c3.planning.feasibility_tensor import APPLICABLE, APPKNOWN, LABEL, KNOWN
    before,_=frame()
    after,_=frame(1,target='renamed-routing-id')
    b=tensorize_frame(before,entity_capacity=4)
    n=tensorize_frame(after,entity_capacity=4)
    sup=transition_supervision(b,n)
    assert sup.matched_entities[0]
    np.testing.assert_array_equal(sup.applicable[0],n.arrays[APPLICABLE][0])
    np.testing.assert_array_equal(sup.applicability_known[0],n.arrays[APPKNOWN][0])
    na=(~n.arrays[APPLICABLE][0]) & n.arrays[APPKNOWN][0]
    assert na.any()
    assert np.all(sup.labels[0][na]==-1) and not sup.mask[0][na].any()
    unknown=(~n.arrays[APPKNOWN][0]) & (n.arrays[LABEL][0]==-1)
    assert unknown.any() and not sup.applicability_known[0][unknown].any()
    assert not sup.applicability_known[1:].any()  # padding is not N/A
    changed,_=frame(1,generation=1)
    missing=transition_supervision(b,tensorize_frame(changed,entity_capacity=4))
    assert not missing.applicability_known.any() and not missing.applicable.any()
