"""Versioned single-path contract and delivered future template vocabulary."""
from dataclasses import replace
import copy
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from test_semantic_candidate_abi import fixture
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.contracts import CorridorReservation
from graph_scorer.c3.planning.feasibility_contract import Boundary,schema_manifest
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame,validate_batch,TensorBatch
from graph_scorer.c3.world_model.nsr_delivered import delivered_frame,current_templates
from graph_scorer.c3.planning.action_space import build_plan_from_members
from c3_condition_effect import imagined_template_pool


def test_path_positive_without_reservations_and_joint_gate_still_rejects():
    snapshot,plans,_=fixture()
    rows=tuple(replace(row,route=replace(row.route,map_evidence_id='delivered-map',map_revision=1,direction=1))
               for row in snapshot.robot_binding_routes)
    snapshot=replace(snapshot,route_contract_version='c3_delivered_occupancy_astar_route_facts_v9',robot_binding_routes=rows,
        reservations=(CorridorReservation('hall','other-plan',-1,1),))
    boundary=Boundary('ep',0,snapshot.snapshot_id,snapshot.revision)
    current=delivered_frame(snapshot,boundary,robot_ids=('a','b','c'),telemetry={},robot_manifest={},
        delivered_tracks=[],skill_state={},information_cutoff=0,compiler_receipt=None,
        route_receipt=dict(boundary=boundary,contract_version=snapshot.route_contract_version,
            routes=rows,map_evidence_id='delivered-map',map_revision=1))
    batch=tensorize_frame(current)
    assert batch.arrays['entity_feasibility_known'][0,:,7,0].all()
    assert (batch.arrays['entity_feasibility'][0,:,7,0]==1).all()
    assert not any(f.path==('snapshot','reservations') for f in current.facts)
    with pytest.raises(ValueError):
        build_plan_from_members(snapshot,plans[0].members)
    old=copy.deepcopy(batch.manifest)
    old['contract']['schema_version']='entity_skill_feasibility_v2'
    with pytest.raises(ValueError,match='legacy'):
        validate_batch(TensorBatch(batch.arrays,old,batch.audit))
    assert schema_manifest()['joint_resource_authority']=='original_hard_execution_gate'


def test_templates_independent_of_menu_and_prediction_can_unlock_block_or_hold():
    snapshot,_,mission=fixture(); current,_=frame()
    # Binding readiness false must not erase a structurally declared template.
    snapshot=replace(snapshot,bindings=tuple(replace(b,hard_ready=False) for b in snapshot.bindings))
    templates=current_templates(snapshot,current,entity_capacity=128,mission=mission)
    assert templates['nsr_template_candidate_valid'].sum()==4
    assert templates['nsr_template_hold'].sum()==1
    assert not templates['nsr_template_candidate_route_known'][4:].any()
    batch=tensorize_frame(current,entity_capacity=128,robot_capacity=3)
    obs={'nsr_'+k:jnp.asarray(v)[None] for k,v in batch.current_inputs().items()}
    obs.update({k:jnp.asarray(v)[None] for k,v in templates.items()})
    obs['nsr_skill_avail']=jnp.ones((1,3,10));obs['nsr_skill_avail_known']=jnp.ones((1,3,10),bool)
    obs['nsr_entity_feasibility_applicable']=jnp.ones((1,128,3,10,3),bool)
    obs['nsr_entity_feasibility_applicability_known']=jnp.ones((1,128,3,10,3),bool)
    run=jax.jit(imagined_template_pool)
    unlocked,unlock_result=run(obs,jnp.ones((1,128,3,10,3)))
    blocked,block_result=run(obs,jnp.zeros((1,128,3,10,3)))
    assert int(unlocked['candidate_valid'].sum())==4
    assert bool(block_result['empty_mask'][0]) and bool(block_result['fallback_hold'][0])
    assert not bool(unlock_result['empty_mask'][0])
    assert int(blocked['candidate_valid'].sum())==1
    assert bool(blocked['candidate_valid'][0,0])
    # HOLD is identified by semantic mapping, not by arbitrary first slot.
    order=np.arange(385)[::-1]
    moved={k:(jnp.take(v,order,1) if k.startswith('nsr_template_') else v) for k,v in obs.items()}
    other,_=run(moved,jnp.zeros((1,128,3,10,3)))
    np.testing.assert_array_equal(other['candidate_valid'],blocked['candidate_valid'][:,order])
    # All-empty predicted masks including unsupported HOLD recover the marked semantic HOLD.
    moved['nsr_skill_avail']=jnp.zeros((1,3,10))
    fallback,_=run(moved,jnp.zeros((1,128,3,10,3)))
    assert bool(fallback['candidate_valid'][0,-1]) and int(fallback['candidate_valid'].sum())==1


def test_single_path_scope_preserves_stair_geometry_requirement():
    from graph_scorer.c3.planning.contracts import RequestArm
    snapshot,_,_=fixture()
    rows=tuple(replace(row,route=replace(row.route,map_evidence_id='delivered-map',map_revision=1))
               for row in snapshot.robot_binding_routes)
    binding=replace(snapshot.bindings[0],request_arm=RequestArm.TRAVERSE_STAIR,stair_portal=None)
    snapshot=replace(snapshot,bindings=(binding,),robot_binding_routes=rows,
        route_contract_version='c3_delivered_occupancy_astar_route_facts_v9')
    boundary=Boundary('ep',0,snapshot.snapshot_id,snapshot.revision)
    current=delivered_frame(snapshot,boundary,robot_ids=('a','b','c'),telemetry={},robot_manifest={},
        delivered_tracks=[],skill_state={},information_cutoff=0,compiler_receipt=None,
        route_receipt=dict(boundary=boundary,contract_version=snapshot.route_contract_version,
            routes=rows,map_evidence_id='delivered-map',map_revision=1))
    batch=tensorize_frame(current)
    assert not batch.arrays['entity_feasibility_known'][0,:,9,0].any()
    assert (batch.arrays['entity_feasibility'][0,:,9,0]==-1).all()
