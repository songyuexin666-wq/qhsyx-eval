"""D1 short-run regressions with no private Habitat assets or evaluation labels."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from c3_d1_repair import (frontier_lineages, restore_task_atoms, task_audit,
                          summarize_execution, WORKER_OPTIONS, AGENT_OPTIONS)
from c3_dreamerv3_habitat_env import HabitatObservedProvider
from c3_semantic_teacher import semantic_bc_policy, partial_bc_loss
from graph_scorer.c3.planning.contracts import RequestArm, PlanControl, BindingKind
from test_semantic_candidate_abi import fixture


def test_verified_joint_bc_and_partial_gradient():
    skill=jnp.array([[[0,0,3],[0,3,3],[5,3,3],[3,3,3]]]*4)
    entity=jnp.array([[[1,2,-1],[1,-1,-1],[3,-1,-1],[-1,-1,-1]]]*4)
    obs=dict(nsr_candidate_skill=skill, nsr_candidate_entity=entity,
        nsr_candidate_mapped=entity>=0, candidate_valid=jnp.ones((4,4),bool),
        is_last=jnp.zeros(4,bool), nsr_execution_mask=jnp.array([True,False,True,True]),
        nsr_execution_label=jnp.array([0.,0.,1.,1.]),
        bc_local_success=jnp.array([[True,False,False]]*4))
    targets=jnp.array([0,0,0,2])
    teacher=jnp.ones(4,bool)
    logits=jnp.zeros((4,4))
    # No value filter during warm-up. Verification must still apply.
    keep,dist,metrics=semantic_bc_policy(logits,logits,obs,targets,teacher,True,
        soft_targets=True,filter_active=False,guard_interactions=True,verified_only=True)
    assert keep.tolist()==[False,False,True,True]
    assert metrics['bc/failed_navigation_rejected']==1
    assert metrics['bc/failed_navigation_kept']==0 and metrics['bc/unknown_rejected']==1
    np.testing.assert_allclose(dist.sum(-1),1.)
    grad=jax.grad(lambda x:partial_bc_loss(x,obs,targets,teacher)[0].sum())(logits)
    assert grad[0,0]>0 and grad[0,1]<0 and not grad[1:].any()
    legacy,_,_=semantic_bc_policy(logits,logits,obs,targets,teacher,guard_interactions=True)
    assert legacy[0]


def test_missing_static_candidate_beneficiary_and_no_illegal_recovery():
    snap,plans,_=fixture()
    b=replace(snap.bindings[0],kind=BindingKind.STATIC,request_arm=RequestArm.ASSIGN_STATIC,
              source_task_id='inspect')
    snap=replace(snap,bindings=(b,))
    original=[plans[-1]]
    def permit(plan):
        return plan.members[0].robot_id=='c'
    menu,restored=restore_task_atoms(snap,original,original.copy(),2,permit)
    assert len(menu)==2 and len(restored)==1 and menu[0]==original[0]
    assert len(menu[1].members)==1 and menu[1].members[0].robot_id=='c'
    evidence=[dict(admitted=False,controls=[dict(robot_id='c',binding_id=b.binding_id)],
                   checks=[dict(passed=False,robot_id='a',rule='other_robot'),
                           dict(passed=False,rule='own',facts=dict(requester='c'))])]
    audit=task_audit(snap,menu,evidence,restored,{'inspect','other'},menu[1])
    assert audit['pending']['inspect']['rejected']==['own']
    assert audit['pending']['inspect']['selected']==['c']
    assert audit['pending']['other']['bindings']==0
    for blocked in (replace(snap,bindings=(replace(b,precedence_ready=False),)),
                    replace(snap,robot_binding_routes=tuple(
                        replace(r,route=replace(r.route,quarantine=True))
                        for r in snap.robot_binding_routes))):
        assert restore_task_atoms(blocked,original,original.copy(),2,permit)==(original,[])
    assert restore_task_atoms(snap,original,original.copy(),1,permit)==(original,[])
    assert restore_task_atoms(snap,original,original.copy(),2,lambda p:False)==(original,[])


def test_frontier_history_and_contact_expiry():
    decision=NS(cycle_result={'frontier_patches':[NS(patch_id='p',lineage_id='area')]})
    ctrl=PlanControl('g1',RequestArm.ASSIGN_FRONTIER,'binding','p')
    assert frontier_lineages(decision,ctrl)==['area']
    assert not frontier_lineages(decision,replace(ctrl,target_id='other'))
    assert not frontier_lineages(decision,replace(ctrl,arm=RequestArm.ASSIGN_STATIC))
    p=object.__new__(HabitatObservedProvider)
    p.segment=4
    p.robot_floor_id={'g1':0}
    p.producer=NS(grid=np.zeros((9,9),np.int8),resolution_m=1.,origin_xy=(0.,0.),map_revision=1)
    p.agents={'g1':NS(get_state=lambda:NS(position=[1.5,0.,4.5]))}
    path=[(x+.5,4.5) for x in range(1,8)]
    p._nav_contacts={('g1',0):{(4.5,4.5):1}}
    alt=p._navigation_retry(ctrl,path)
    assert alt and (4.5,4.5) not in alt and tuple(alt[-1])==path[-1]
    assert not p.producer.grid.any()
    p.robot_floor_id['g1']=1
    assert not p._navigation_retry(ctrl,path)
    p.robot_floor_id['g1']=0
    p.segment=10
    assert not p._navigation_retry(ctrl,path)


def test_execution_audit_reconciles_contacts(tmp_path):
    task=dict(episode_id='e',step=1,only_hold=False,restored_count=1,pending={
        'select_up':dict(bindings=1,routes=['g1'],candidates=[],selected=[],
                         rejected=['passenger_boarding_routes'])})
    (tmp_path/'d1_tasks.jsonl').write_text(json.dumps(task)+'\n')
    rows=[dict(episode_id='e',before_step=0,robot_id=r,collision_count=2,
               failure_reason='physical_route_endpoint_blocked',
               native_receipt={'route_execution':{'stalled_idle_ticks':5}}) for r in 'abc']
    (tmp_path/'nsr_native_receipts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    ledger=[dict(episode_id='e',segment=1,raw=dict(collision_count=6))]
    summary=summarize_execution(tmp_path,ledger)
    assert summary['tasks']['select_up']['rejected_passenger_boarding_routes']==1
    assert summary['execution']['stalled_idle_ticks']==15 and summary['execution']['contacts']==6
    ledger[0]['raw']['collision_count']=4
    with pytest.raises(ValueError,match='inconsistent'):
        summarize_execution(tmp_path,ledger)


def test_short_repair_profile_only(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'baselines'))
    import d1_dev as d
    from train_c3_dreamerv3_official import argument_parser
    for budget in [d.short_schedule(),d.schedule(10000)]:
        cfg=tmp_path/str(budget['steps'])
        d.write_once(cfg,d.config_for(d.repo_root(),budget))
        req=d.ExperimentRequest(method=d.FULL,steps=budget['steps'],teacher=tmp_path,
            teacher_pool=tmp_path,full_config=cfg,dev_decoder_units=128,dev_bc_arm='annealed')
        plan=d.train_plan(req,d.repo_root(),budget)
        args=argument_parser().parse_args(plan.command[3:])
        assert args.dev_d1_repair==args.teacher_bc_partial==(budget['steps']==2000)
        assert args.teacher_bc_guarded and not args.teacher_bc_receipts
        assert AGENT_OPTIONS['actor_risk_weight'] < args.plan_risk_weight
        assert WORKER_OPTIONS['record_route_progress'] and WORKER_OPTIONS['stop_stalled_forward']


def test_actor_penalty_caps_positive_risk_only():
    from c3_dreamerv3_graph_agent import actor_risk_penalty
    from c3_nsr_policy import risk_adjusted_return
    probs=jnp.array([[.01,.5,1.,0.]])
    actor=actor_risk_penalty(probs,AGENT_OPTIONS['actor_risk_weight'],AGENT_OPTIONS['actor_risk_mode'])
    final=risk_adjusted_return(jnp.zeros_like(probs),jnp.arange(4)[None],
                               {'execution_probability':probs},.25,AGENT_OPTIONS['final_risk_mode'])
    np.testing.assert_allclose(actor[0,:3],[-.099,-.05,0.])
    np.testing.assert_allclose(final[0,:3],[-.2475,-.125,0.])
    assert actor[0,-1]==final[0,-1] and actor[0,-1]<-18
    np.testing.assert_allclose(actor_risk_penalty(probs,.25,'log')[0,:3],.25*jnp.log(probs[0,:3]))


def test_contact_retries_do_not_leak_into_another_floor_or_reset():
    p=object.__new__(HabitatObservedProvider)
    p.d1_repair=True
    p.stop_stalled_forward=True
    p.segment=1
    p._nav_goals={}
    p._nav_contacts={}
    p.robot_floor_y={'g1':0.}
    p.robot_floor_id={'g1':0}
    p._closed_door_blocks=lambda *args:False
    p.interaction_clearance_m=.05
    p.sim=NS(pathfinder=NS(try_step=lambda start,end:start))
    p.agents={'g1':NS(get_state=lambda:NS(position=np.array([.5,0.,.5])))}
    p.skills=NS(sync_carried=lambda *args:None)
    ctrl=PlanControl('g1',RequestArm.ASSIGN_STATIC,'binding','target')
    failed=p._commit_high_level_route_endpoints(NS(controls=(ctrl,)),
        {'g1':[(1.5,.5),(2.5,.5)]},{'g1':[]})
    assert failed=={'g1':'physical_route_endpoint_blocked'}
    assert p._nav_contacts=={('g1',0):{(1.5,.5):1}}
    assert p.route_execution_details['g1']['last_block_reason']=='navmesh_step_shortfall'
