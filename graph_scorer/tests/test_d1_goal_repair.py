"""Reproduce the shared-waypoint collision, without using a real Dev episode."""
from dataclasses import replace
from types import SimpleNamespace as NS
import json

import numpy as np
import pytest
from c3_dreamerv3_worker import physical_targets, legacy_start_fields
from c3_evaluation_contract import observation_sha256
from c3_semantic_set import semantic_descriptor_numpy, semantic_argmax
from c3_nsr_policy import legal_shortlist
from evaluate_c3_policy import physical_tie,verify_dev_start
from graph_scorer.c3.planning.candidate_semantics import (
    delivered_goal_offsets, tensorize_semantic_candidates, SEMANTIC_FIELDS)
from graph_scorer.c3.planning.contracts import (
    AtomicAssignment, BindingKind, PlanAction, PlanControl, RequestArm, RobotBindingRoute)
from test_semantic_candidate_abi import fixture


def scene():
    snap,plans,_=fixture()
    arm=RequestArm.ASSIGN_FRONTIER
    robots=('a','b','c')
    bindings=tuple(replace(snap.bindings[0],binding_id=k,target_id=k,conflict_key=k,
        kind=BindingKind.FRONTIER,request_arm=arm,source_task_id='') for k in ('left','right'))
    snap=replace(snap,bindings=bindings,robot_binding_routes=tuple(
        RobotBindingRoute(r,b.binding_id,b.route) for r in robots for b in bindings))
    def pair(order):
        members=tuple(AtomicAssignment(r,k,k,arm) for r,k in zip(robots,order))
        controls=tuple(PlanControl(r,arm,k,k) for r,k in zip(robots,order))
        return PlanAction(order[0],members,tuple(order),controls=controls+(PlanControl('c',RequestArm.HOLD),))
    menu=(plans[2],)*62+(pair(['left','right']),pair(['right','left']))
    graph=NS(binding_contexts={k:NS(target_id=k,target_type='frontier') for k in ('left','right')},
             id_to_index={'frontier':{'left':0,'right':1}},
             assignment_route_features={(r,k):np.array([x-j,0.,4.],np.float32)
                for j,r in enumerate(robots) for k,x in [('left',3.125),('right',3.25)]})
    env=NS(robot_ids=robots,decision=NS(plan_menu=menu,planning_snapshot=snap,cycle_result={}),
           encoder=NS(last_goal_offsets=delivered_goal_offsets(graph),max_plans=64),
           boundary=NS(metadata={}),writer=NS(count=0),nsr_enabled=False)
    def encode(offsets):
        return tensorize_semantic_candidates(snap,menu,robot_ids=robots,max_plans=64,
                                               goal_offsets=offsets).learning_inputs()
    return env,encode(None),encode(env.encoder.last_goal_offsets)


def test_swapped_frontiers_62_63_change_semantics_not_abi():
    env,old,new=scene()
    assert set(old)==set(new)
    for k in old:
        assert (old[k].shape,old[k].dtype)==(new[k].shape,new[k].dtype)
    a,b=map(semantic_descriptor_numpy,(old,new))
    assert np.array_equal(a[62],a[63]) and not np.array_equal(b[62],b[63])
    scores=np.zeros((1,64),np.float32)
    scores[:,62:]=1.26192653
    for obs,ambiguous in ((old,True),(new,False)):
        batch={k:v[None] for k,v in obs.items()}
        assert bool(semantic_argmax(scores,batch)[1][0])==ambiguous
        # Only the two tied frontiers are eligible here. The other 62
        # synthetic rows are padding for the shortlist check.
        batch['candidate_valid']=np.arange(64)[None]>=62
        slots,mask,boundary=legal_shortlist(scores,batch)
        assert not boundary[0] and set(np.asarray(slots)[np.asarray(mask)])=={62,63}
    xy=SEMANTIC_FIELDS.index('relative_goal_x')
    np.testing.assert_array_equal(new['candidate_semantics'][62,:2,xy],[3.125,2.25])


def test_physical_host_tie_is_order_independent_and_rejects_empty():
    env,old,_=scene()
    worker=NS(decision_evidence=lambda command,slots:physical_targets(env,slots))
    scores=np.zeros((1,64),np.float32)
    scores[:,62:]=1.
    out={'log/policy_logits':scores}
    slot,audit=physical_tie(worker,old,out)
    menu=env.decision.plan_menu
    env.decision.plan_menu=menu[:62]+menu[62:][::-1]
    moved,other=physical_tie(worker,old,out)
    assert slot!=moved and audit==other
    env.decision.plan_menu=menu[:62]+(menu[62],)*2
    with pytest.raises(ValueError,match='indistinguishable'):
        physical_tie(worker,old,out)
    with pytest.raises(ValueError,match='empty'):
        physical_tie(worker,dict(old,candidate_valid=np.zeros(64,bool)),out)


def test_reset_reconstructed_from_live_delivered_snapshot_only(tmp_path):
    env,old,new=scene()
    worker=NS(decision_evidence=lambda command:legacy_start_fields(env))
    np.savez(tmp_path/'obs.npz',**{'obs__'+k:v[None] for k,v in old.items()})
    def check():
        return verify_dev_start(worker,tmp_path,dict(file='obs.npz'),list(new),new)
    assert check()==observation_sha256(old,old)!=observation_sha256(new,new)
    new['candidate_route_summary'][62,0,0]+=1
    with pytest.raises(ValueError,match='initial observation'):
        check()


def test_template_uses_same_delivered_offset():
    from test_nsr_delivered_integration import frame
    from graph_scorer.c3.world_model.nsr_delivered import current_templates
    snap,_,_=fixture()
    entries=current_templates(snap,frame()[0],entity_capacity=128,goal_offsets={('a','binding'):(7.5,1.)})
    assert entries['nsr_template_candidate_semantics'][1,0,SEMANTIC_FIELDS.index('relative_goal_x')]==7.5


def test_source_migration_is_narrow(tmp_path):
    import c3_nsr_evaluation as ev
    saved=ev.runtime_binding({'nsr_recover_uncertain':True},{'nsr':{}})
    current=ev.runtime_binding({'nsr_recover_uncertain':True},{'nsr':{}})
    for path in ev.GOAL_SOURCES:
        del saved['sources'][path]
    for path,(old,new) in ev.D1_PATCH.items():
        assert current['sources'][path]==new
        saved['sources'][path]=old
    (tmp_path/'run_manifest.json').write_text(json.dumps(dict(git_sha=ev.D1_TRAIN,
        phase='smoke',method='lift_nsr',suite='dev',request=dict(steps=10000,stage='train'))))
    def check(scope='dev_engineering_smoke',data=ev.D1_DATA):
        return ev.dev_migration(tmp_path,dict(scope=scope),dict(frozen_sha256=data),saved,current)
    assert check() and not check(scope='formal_independent') and not check(data='other')
    current['sources']['scripts/c3_empirical.py']='changed'
    assert not check()
