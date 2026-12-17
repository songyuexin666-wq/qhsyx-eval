"""D1 decision and execution invariants. No Habitat dataset required."""
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_semantic_set_actor import observations
from c3_d1_scoring import calibrated_scores, fast_shortlist, ready_controls
from c3_nsr_policy import legal_shortlist
from c3_semantic_teacher import interaction_group
from c3_dreamerv3_graph_agent import teacher_behavior_cloning, kb_failure_evidence
from c3_dreamerv3_habitat_env import HabitatObservedProvider
from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS, ROUTE_FIELDS
from graph_scorer.c3.planning.contracts import PlanControl, RequestArm


def test_future_active_and_voluntary_hold():
    # Active beats HOLD before the prior. Neutral uncertainty must not
    # reverse it. Genuine failures can reverse it, and waiting remains legal.
    x = jnp.array([[.51,.5],[.49,.5],[.51,.5],[.51,.5]])
    valid = jnp.ones_like(x,bool).at[3,0].set(False)
    hold = jnp.array([[False,True]]*4)
    p = jnp.array([[.2,1.]]*4)
    e = jnp.zeros_like(x)
    result = calibrated_scores(x, valid, p, e, .1, hold=hold)
    assert result.argmax(-1).tolist()==[0,1,0,1]
    bad = calibrated_scores(x, valid, p.at[2,0].set(0.), e,.1,hold=hold)
    assert bad[2].argmax()==1
    assert kb_failure_evidence(jnp.array([.8,1.,.4])).tolist()==[0.,0.,.5]


def test_return_scale_and_negative_evidence():
    x=jnp.array([[.031,.03,.028,1000.]])
    v=jnp.array([[True,True,True,False]])
    p=jnp.array([[.35,.98,1.,1.]])
    ready=jnp.array([[True,False,False,True]])
    scores=lambda x,e:calibrated_scores(x,v,p,e,.25,ready=ready,return_parts=True)
    z=jnp.zeros_like(x)
    a,parts=scores(x,z)
    assert int(a.argmax())==0 and a[0,-1]<-1e10
    np.testing.assert_allclose(a[v],(x+parts['task_credit']-parts['risk_cost'])[v],rtol=1e-5)
    b,_=scores(x*100+4,z)
    np.testing.assert_allclose(b[v],a[v]*100+4,rtol=1e-5)
    c,f=scores(x,z.at[0,0].set(.95))
    assert int(c.argmax())==1 and f['task_credit'][0,0]==0
    assert jnp.isfinite(calibrated_scores(x,~v,p,z,.25)).all()


def test_task_priority_requires_known_ready_and_clear_route():
    obs=observations((1,),5)
    for key in ('candidate_semantics','candidate_route_summary'):
        obs[key][:]=0
    for key in ('candidate_semantic_known','candidate_semantic_applicable','candidate_route_known'):
        obs[key][:]=True
    for name in ('task_bound','precedence_ready','hard_ready'):
        obs['candidate_semantics'][:,:,0,SEMANTIC_FIELDS.index(name)] = 1
    obs['candidate_semantic_known'][0,1,0,SEMANTIC_FIELDS.index('precedence_ready')]=False
    obs['candidate_route_summary'][0,2,0,ROUTE_FIELDS.index('stalled')]=1.
    assert ready_controls(obs).tolist()==[[True,False,False,False,False]]


def test_shortlist_permutations_padding_and_ambiguous_boundary():
    obs=observations((16,),64)
    rng=np.random.default_rng(42)
    obs['candidate_valid'][:]=rng.random((16,64))<.7
    obs['candidate_valid'][0,:]=np.arange(64)<3
    obs['candidate_semantics'][...,4:9]=0.
    obs['candidate_semantics'][...,0,4]=rng.random((16,64))<.18
    scores=rng.integers(-2,3,(16,64)).astype(np.float32)
    for x in obs.values():
        x[-1]=x[-1,0]
    obs['candidate_valid'][-1]=True
    scores[-1]=0.
    old=legal_shortlist(scores,obs)
    new=jax.jit(fast_shortlist)(scores,obs)
    np.testing.assert_array_equal(old[1],new[1])
    np.testing.assert_array_equal(old[2],new[2])
    assert new[2][-1]
    np.testing.assert_array_equal(old[0][old[1]],new[0][new[1]])
    perm=rng.permutation(64)
    other=fast_shortlist(scores[:,perm],{k:v[:,perm] for k,v in obs.items()})
    mask=np.asarray(new[1]) & ~np.asarray(new[2])[:,None]
    np.testing.assert_array_equal(perm[np.asarray(other[0])[mask]],np.asarray(new[0])[mask])


@pytest.mark.parametrize("skill",[4,5,6,7])
def test_group_teaches_correct_robot_skill_and_target(skill):
    sk=jnp.array([[[skill,0,3],[skill,3,3],[skill,3,3],[3,skill,3],[3,3,3]]])
    en=jnp.array([[[1,2,-1],[1,-1,-1],[2,-1,-1],[-1,1,-1],[-1,-1,-1]]])
    v=jnp.ones((1,5),bool)
    obs=dict(nsr_candidate_skill=sk,nsr_candidate_entity=en,nsr_candidate_mapped=en>=0,candidate_valid=v)
    plan=jnp.array([0])
    group=interaction_group(obs,plan,sk[:,0])
    assert group.tolist()==[[True,True,False,False,False]]
    def loss(logits,kept=True):
        return teacher_behavior_cloning(logits,v,plan,jnp.array([kept]),jnp.array([False]),semantic_group=group)
    x=jnp.array([[0.,.1,0.,0.,0.]])
    grad=jax.grad(lambda x:loss(x)[0].sum())(x)
    assert (grad[0,:2]<0).all() and (grad[0,2:]>0).all()
    assert loss(x)[1]['bc/group_hits']==1 and loss(x)[1]['bc/accuracy']==0
    assert not jax.grad(lambda x:loss(x,False)[0].sum())(x).any()


def route_fixture():
    p=object.__new__(HabitatObservedProvider)
    p.segment=1
    p.d1_repair=True
    p.stop_stalled_forward=True
    p._nav_goals={}
    p._nav_contacts={}
    p.robot_floor_y={'g1':0.}
    p.robot_floor_id={'g1':0}
    p._closed_door_blocks=lambda *args:False
    p.interaction_clearance_m=.05
    p.producer=NS(grid=np.zeros((9,9),np.int8),resolution_m=1.,origin_xy=(0.,0.),map_revision=1)
    state=NS(position=np.array([1.5,0.,4.5]))
    p.agents={'g1':NS(get_state=lambda:state,set_state=lambda x:None)}
    p.skills=NS(sync_carried=lambda *args:None)
    p.sim=NS(pathfinder=NS(try_step=lambda a,b:a if tuple(b[[0,2]])==(4.5,4.5) else b,
                           nav_mesh_settings=NS(agent_radius=1.)))
    p.capture=lambda:None
    return p


def test_immediate_contact_replan_commits_only_verified_detour():
    p=route_fixture()
    c=PlanControl('g1',RequestArm.ASSIGN_STATIC,'binding','target')
    path=[(x+.5,4.5) for x in range(1,8)]
    trace={'g1':[]}
    failures=p._commit_high_level_route_endpoints(NS(controls=(c,)),{'g1':path},trace)
    assert not failures and p.route_execution_details['g1']['immediate_detours']==1
    assert p.route_execution_details['g1']['endpoint_completed']
    assert trace['g1'][-1]==[7.5,0.,4.5] and [4.5,0.,4.5] not in trace['g1']
    assert not p.producer.grid.any()


def test_failed_elevator_boarding_does_not_teleport():
    p=route_fixture()
    p.sim.pathfinder.try_step=lambda a,b:a
    c=PlanControl('g1',RequestArm.HOLD,None,None)
    failures=p._commit_high_level_route_endpoints(NS(controls=(c,)),{'g1':[(3.5,4.5)]},
        {'g1':[]},atomic_endpoint_robots={'g1'})
    assert failures['g1']=='physical_route_endpoint_blocked'
    np.testing.assert_array_equal(p.agents['g1'].get_state().position,[1.5,0.,4.5])


def test_task_navigation_keeps_one_place_after_interactions():
    obs=observations((1,),64)
    obs['candidate_valid'][:]=True
    obs['candidate_semantics'][...,4:9]=0.
    obs['candidate_semantics'][:,55:60,0,4]=1.
    ready=np.zeros((1,64),bool)
    ready[0,61]=True
    slots,valid,split=fast_shortlist(-jnp.arange(64,dtype=jnp.float32)[None],obs,ready)
    assert slots.tolist()==[[55,56,57,58,61,0,1,2]]
    assert valid.all() and not split.any()


@pytest.mark.parametrize('tau',[.1,.9])
def test_lazy_rescue_matches_reference(tau):
    from test_nsr_learner import nsr_observations
    from c3_condition_effect import imagined_template_pool
    from c3_d1_scoring import lazy_template_pool
    source,_=nsr_observations()
    obs={k:jnp.asarray(v[:,0]) for k,v in source.items()}
    p=jnp.full_like(obs['nsr_entity_feasibility'],.55)
    ref=imagined_template_pool(obs,p,tau,recover=True,score_mode='geo',fallback_topk=8)
    new=jax.jit(lambda o,x:lazy_template_pool(o,x,tau,'geo',8))(obs,p)
    for a,b in zip(ref,new):
        assert a.keys()==b.keys()
        for key in a:
            np.testing.assert_allclose(a[key],b[key],rtol=1e-5)


@pytest.mark.parametrize("reason",["door","floor","invalid"])
def test_second_passenger_blocked_stages_nobody(reason):
    p=route_fixture()
    p.skills.facilities={'lift':dict(current_floor=0, floor_levels_m=[0.,3.],
        portal_xz=[4.,4.], required_occupants=['g1','go2'])}
    p.agents['go2']=NS(get_state=lambda:NS(position=np.array([2.,0.,4.])))
    p._closed_door_blocks=lambda start,end,r:reason=='door' and end[0]>4.
    def snap(x):
        if x[0]>4. and reason!='door':
            return x + [0.,3. if reason=='floor' else np.nan,0.]
        return x
    p.sim.pathfinder.snap_point=snap
    traces={'g1':[],'go2':[]}
    assert p._stage_elevator_passengers({'facility_id':'lift'},traces) is False
    assert traces=={'g1':[],'go2':[]}
    np.testing.assert_array_equal(p.agents['g1'].get_state().position,[1.5,0.,4.5])


def test_team_boarding_and_return_restore_floor_local_belief():
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    p=route_fixture()
    robots=['g1','go2','wheeled']
    facility=dict(facility_id='lift', type='elevator',floor_levels_m=[0.,3.2],
        cabin_xz=[0.,0.],portal_xz=[0.,1.],boarding_radius_m=2.,capacity=3,
        required_occupants=robots)
    p.skills=HighLevelSkillExecutor([
        dict(target_id=name,kind='button',position_xyz=[0.,3.2*floor,1.],observed=True,
             facility=dict(**facility,action=action,served_floor=floor,
                           **({'floor_step':step} if action=='select' else {})))
        for name,action,floor,step in [('call','call',0,1),('up','select',0,1),
                                      ('down','select',1,-1)]])
    states={r:NS(position=np.array([0.,0.,1.])) for r in robots}
    p.agents={r:NS(get_state=lambda r=r:states[r],set_state=lambda st:None) for r in robots}
    p.robot_floor_y=dict.fromkeys(robots,0.)
    p.robot_floor_id=dict.fromkeys(robots,0)
    p.sim.pathfinder.snap_point=lambda x:x
    p.floor_producers={0:p.producer,1:NS(map_revision=0)}
    p.skills.update_robot_state(p._team_positions())
    traces={r:[] for r in robots}
    def press(name):
        return p.skills.execute('g1','g1',RequestArm.PRESS,name,
                                states['g1'].position,team_robot_positions=p._team_positions())
    assert not p.skills.admissible('g1',RequestArm.PRESS,'up',robot_xyz=states['g1'].position)
    press('call')
    for name,floor in [('up',1),('down',0)]:
        assert p._stage_elevator_passengers(p.skills.internal_target(name),traces)
        p._apply_elevator_transition(press(name),traces)
        assert set(p.robot_floor_id.values())=={floor}
        assert p.producer is p.floor_producers[floor]
        assert all(traces[r][-1][1]==3.2*floor for r in robots)


def test_invalid_forecast_never_becomes_a_valid_finite_score():
    from c3_dreamerv3_graph_agent import SemanticSetAgent
    obs=observations((1,),64)
    obs['candidate_valid'][:]=True
    obs['candidate_semantics'][...,4:9]=0.
    logits=-jnp.arange(64,dtype=jnp.float32)[None]
    scores=dict(logits=logits, ready=jnp.zeros_like(logits,bool),
                execution_probability=jnp.ones_like(logits),failure_evidence=jnp.zeros_like(logits))
    forecast=jnp.array([jnp.nan,1.,2.,3.,4.,5.,6.,7.])
    model=NS(d1_calibrated=True, plan_horizon=3,plan_risk_weight=.25,
             forecast_conditions=lambda *args:dict(reward=forecast,discount=0.,
                 state=None,condition=jnp.ones((8,1)),matched=jnp.ones(8,bool)),
             valnorm=NS(stats=lambda:(0.,1.)), _value_input=lambda *args:0.,
             slowval=lambda *args:NS(pred=lambda:0.))
    ranked,meta=SemanticSetAgent._rerank_policy(model,dict(deter=logits,stoch=logits),obs,scores)
    assert meta['valid'].tolist()==[[False]+[True]*7]
    assert int(ranked.argmax())==7
