"""D1 Dev invariants for ranking, conditional rescue and shared rollout inputs."""
from types import SimpleNamespace as NS
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from c3_d1_repair import WaypointProgress
from c3_d1_scoring import distinct_rescue
from c3_dreamerv3_graph_agent import teacher_behavior_cloning
from c3_semantic_teacher import partial_bc_loss


def test_no_progress_accumulates_across_turns_but_not_waypoints():
    watch = WaypointProgress()
    for i in range(5):
        assert not watch.blocked(4, .9-.001*i, .899-.001*i, True)
    assert watch.blocked(4, .895,.894,True)
    assert not watch.blocked(5, .895,.894,True)
    for i in range(8):
        assert not watch.blocked(6, 2.-i*.1, 1.9-i*.1, True)
    for i in range(6):
        stalled = watch.blocked(7,.45,.45,False)
    assert stalled and not watch.blocked(7,.15,.14,True)


def test_hard_negative_hinge_and_permutation():
    x = jnp.array([[.05,.1,.18,-1.,999.]])
    v = jnp.array([[True,True,True,True,False]])
    group = jnp.array([[True,True,False,False,False]])
    def step(scores, v, group, teacher, active=True):
        return teacher_behavior_cloning(scores,v,teacher,jnp.array([active]),
            jnp.array([False]),semantic_group=group)
    y = jnp.array([0])
    (_,m), g = jax.value_and_grad(lambda z: (lambda t:(t[0].sum(),t[1]))(step(z,v,group,y)),
                                  has_aux=True)(x)
    assert float(m['bc/rank_gap_sum']) == pytest.approx(-.08)
    assert float(m['bc/rank_loss_sum']) == pytest.approx(.28)
    assert g[0,1] < g[0,0] < 0 and g[0,2] > g[0,3] > 0 and g[0,4] == 0
    assert not jax.grad(lambda z:step(z,v,group,y,False)[0].sum())(x).any()
    perm = np.array([2,1,4,0,3])
    g2 = jax.grad(lambda z:step(z,v[:,perm],group[:,perm],jnp.array([3]))[0].sum())(x[:,perm])
    np.testing.assert_allclose(g[:,perm],g2,atol=1e-6)
    assert step(x,v,v,y)[1]['bc/rank_rows']==0


def test_mixed_menu_partial_success_keeps_only_verified_interaction():
    sk=jnp.array([[[0,0,3],[0,3,3],[7,3,3]],[[7,0,3],[7,3,3],[0,3,3]],
                  [[0,0,3],[0,3,3],[3,3,3]]])
    en=jnp.array([[[0,1,-1],[0,-1,-1],[0,-1,-1]]]*3)
    obs=dict(candidate_valid=jnp.ones((3,3),bool), nsr_candidate_skill=sk,
             nsr_candidate_entity=en,nsr_candidate_mapped=en>=0,
             bc_local_success=jnp.array([[True,False,False]]*3),
             is_last=jnp.zeros(3,bool),nsr_execution_mask=jnp.ones(3,bool),
             nsr_execution_label=jnp.zeros(3))
    loss,rows=partial_bc_loss(jnp.zeros((3,3)),obs,jnp.zeros(3,jnp.int32),
                            jnp.ones(3,bool),protect_interactions=True)
    assert rows==2 and loss[0]==0 and loss[1]>0 and loss[2]>0


def test_rescue_sort_matches_repeated_mask_including_tied_classes():
    from c3_nsr_policy import _select_topk_mask
    from c3_semantic_set import descriptor_tiebreak
    from test_semantic_set_actor import observations
    obs=observations((4,),64)
    obs['candidate_valid'][:]=True
    for value in obs.values():
        value[:,1]=value[:,0]
        value[2]=value[2,0]
    gen=np.random.default_rng(131219)
    scores=gen.integers(0,4,size=(4,64)).astype(np.float32)
    scores[:,:2]=5.
    mask=gen.random((4,64))>.25
    mask[:,:2]=True
    mask[1]=False
    keys=descriptor_tiebreak(obs)
    old=_select_topk_mask(scores,mask,obs,8)
    new=jax.jit(lambda x,v:distinct_rescue(x,v,keys,8))(scores,mask)
    np.testing.assert_array_equal(new,old)
    assert not new[:,:2].any() and not new[1].any()


def test_template_cache_forecast_matches_independent_branches():
    from test_nsr_kb_learner import (observations, config, KB_MODEL_SCHEMA, elements, spaces,
                                    SemanticSetAgent, nn, nj)
    from c3_d1_repair import AGENT_OPTIONS
    nn.COMPUTE_DTYPE=jnp.float32
    cfg=dict(config(), **AGENT_OPTIONS, kb_schema=KB_MODEL_SCHEMA, lambda_res=.5,
             teacher_bc_scale=.4,teacher_bc_guarded=True,teacher_bc_partial=True,
             nsr_transition=True, nsr_policy_transition=True,nsr_recover_uncertain=True,
             imag_fallback_topk=8,plan_score_mode='geo',dev_trace_future=True)
    source,_=observations()
    obs={k:v[:,0] for k,v in source.items()}
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,1),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
    def run(data, cache):
        if cache:
            data=dict(data,**model._project_rollout_templates(data))
        shared={k:jnp.repeat(v,2,axis=0) for k,v in data.items()}
        feat=dict(deter=jnp.ones((2,64)),stoch=jnp.ones((2,4,4))/4)
        return model.forecast_conditions(feat,shared,jnp.array([0,1]),3)
    base=lambda data:run(data,False)
    params=nj.init(base)({},obs,seed=17)
    direct=jax.jit(nj.pure(base))(params,obs,seed=11)[1]
    cached=jax.jit(nj.pure(lambda data:run(data,True)))(params,obs,seed=11)[1]
    assert direct['matched'].any()
    for key in ['reward','discount','matched','condition','future_trace']:
        np.testing.assert_allclose(direct[key],cached[key],rtol=1e-5,atol=1e-6)


def test_boarding_prefix_and_atomic_return_without_repositioning():
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm
    from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
    p=object.__new__(HabitatObservedProvider)
    p.d1_repair=True
    robots=['g1','go2','wheeled']
    facility=dict(facility_id='lift',type='elevator',floor_levels_m=[0.,3.2],
                  cabin_xz=[0.,0.],portal_xz=[0.,1.],boarding_radius_m=2.,capacity=3,
                  required_occupants=robots)
    targets=[]
    for key,level,step in [('call',0,0),('up',0,1),('down',1,-1)]:
        spec=dict(facility,action='select' if step else 'call',served_floor=level)
        if step:
            spec['floor_step']=step
        targets.append(dict(target_id=key,kind='button',position_xyz=[0.,3.2*level,1.],
                            observed=True,facility=spec))
    p.skills=HighLevelSkillExecutor(targets)
    states={r:NS(position=np.array([3.,0.,1.])) for r in robots}
    p.agents={r:NS(get_state=lambda r=r:states[r],set_state=lambda st:None) for r in robots}
    p.robot_floor_id=dict.fromkeys(robots,0)
    p.robot_floor_y=dict.fromkeys(robots,0.)
    p.sim=NS(pathfinder=NS(snap_point=lambda x:x))
    p.floor_producers={0:NS(map_revision=1),1:NS(map_revision=0)}
    p.producer=p.floor_producers[0]
    p.capture=lambda:None
    p._closed_door_blocks=lambda *args:False
    p.delivered_track_xy={'up':(0.,1.)}
    ctrl=NS(robot_id='g1',target_id='up')
    path=[(3.,1.),(2.,1.),(1.4,1.),(.9,1.),(.5,1.)]
    assert p._boarding_path(ctrl,ctrl,path,facility)==path[:4]
    assert p._boarding_path(ctrl,NS(robot_id='go2'),path,facility)==path[:3]
    states['g1'].position[0]=.9
    detour=[(.9,1.),(2.,1.),(1.,1.),(.6,1.)]
    assert p._boarding_path(ctrl,ctrl,detour,facility)==detour[:3]
    p.delivered_track_xy={}
    assert p._boarding_path(ctrl,ctrl,path,facility)==path
    def press(name):
        return p.skills.execute('g1','g1',RequestArm.PRESS,name,
            states['g1'].position,team_robot_positions=p._team_positions())
    states['g1'].position[0]=.9
    states['go2'].position[0]=-1.4
    p.skills.update_robot_state(p._team_positions())
    press('call')
    up=p.skills.internal_target('up')
    assert p._boarding_failure(up,'g1')==('wheeled','outside_boarding_region')
    assert states['wheeled'].position[0]==3.
    states['wheeled'].position[0]=1.4
    p._closed_door_blocks=lambda xyz,*args:xyz[0]<0
    assert p._boarding_failure(up,'g1')==('go2','boarding_door_blocked')
    p._closed_door_blocks=lambda *args:False
    states['g1'].position[0]=1.9
    assert p._boarding_failure(up,'g1')==('g1','boarding_operator_precondition')
    states['g1'].position[0]=.9
    traces={r:[] for r in robots}
    for name,level in [('up',1),('down',0)]:
        before=p._team_positions()
        assert not p._boarding_failure(p.skills.internal_target(name),'g1')
        assert p._team_positions()==before
        p._apply_elevator_transition(press(name),traces)
        assert set(p.robot_floor_id.values())=={level}
        assert p.producer is p.floor_producers[level]


def test_boarding_ledger_by_robot(tmp_path):
    import json
    from c3_d1_repair import summarize_execution
    snapshot=dict(episode_id='e',step=1,only_hold=False,restored_count=0,pending={})
    (tmp_path/'d1_tasks.jsonl').write_text(json.dumps(snapshot)+'\n')
    records=[]
    for i,r in enumerate(('g1','go2','wheeled')):
        route=dict(boarding_passenger=True,segment_energy_wh=.25,progress_stop=i==1)
        if i==0:
            route.update(boarding_attempt=True,boarding_blockers=['go2'])
        records.append(dict(episode_id='e',before_step=0,robot_id=r,collision_count=i,
            failure_reason='passenger_route_blocked' if not i else '',
            native_receipt={'route_execution':route}))
    (tmp_path/'nsr_native_receipts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    result=summarize_execution(tmp_path,[dict(episode_id='e',segment=1,raw=dict(collision_count=3))])
    assert result['execution']['boarding_contacts']==3 and result['execution']['boarding_wh']==.75
    assert result['robot_contacts']['wheeled']==2 and result['execution']['progress_stops']==1
    assert result['execution']['boarding_energy_fraction']==1
    assert result['execution']['boarding_contact_fraction']==1
    assert result['boarding']==[dict(step=1,operator='g1',transition=False,
                                     blockers=['go2'],failure='passenger_route_blocked')]


def test_direct_score_zero_start_then_equivariant_with_nonzero_gradients():
    from test_semantic_set_actor import observations, nn, nj
    from c3_semantic_set import SemanticSetPolicy
    nn.COMPUTE_DTYPE=jnp.float32
    obs=observations()
    belief=jnp.ones((2,16))
    original=SemanticSetPolicy(units=16,name='scorer_test')
    actor=SemanticSetPolicy(units=16,name='scorer_test',direct_score=True)
    params=nj.init(actor)({},belief,obs,seed=7)
    key='scorer_test/semantic_score/kernel'
    assert not np.any(params[key])
    score=lambda p,o:nj.pure(actor)(p,belief,o,seed=7)[1]['logits']
    old=nj.pure(original)(params,belief,obs,seed=7)[1]['logits']
    np.testing.assert_array_equal(old,score(params,obs))
    grad=jax.grad(lambda p:(score(p,obs)[:,1]-score(p,obs)[:,0]).sum())(params)
    assert jnp.linalg.norm(grad[key])>0
    new={**params,key:params[key]-.01*grad[key]}
    order=np.array([3,0,4,2,1])
    shuffled={k:v[:,order] for k,v in obs.items()}
    actual=score(new,obs)
    np.testing.assert_allclose(score(new,shuffled),actual[:,order],atol=1e-6)
    assert (actual[:,3:] < -1e20).all()
