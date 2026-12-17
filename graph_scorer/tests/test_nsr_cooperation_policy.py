"""Legal bounded reranking, masked summaries and causal multi-step forecasts."""
import tempfile
import pytest
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
import elements
import embodied.jax.nets as nn
from test_nsr_learner import nsr_observations,config
from test_semantic_set_agent import spaces
from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_nsr_policy import condition_summary,legal_shortlist,COOPERATION_SCHEMA
from c3_semantic_set import SET_KEYS


def test_summary_masks_and_legal_shortlist_padding_permutation():
    obs,_=nsr_observations();obs={k:v[:,0] for k,v in obs.items()}
    summary=condition_summary(obs)
    assert summary.shape==(1,33) and np.isfinite(summary).all()
    poisoned=dict(obs,nsr_entity_feasibility=np.where(obs['nsr_entity_feasibility_known'],
        obs['nsr_entity_feasibility'],np.nan))
    np.testing.assert_array_equal(condition_summary(poisoned),summary)
    logits=jnp.array([[2.,1.,0.,100.,99.]])
    slots,valid,ambiguous=legal_shortlist(logits,obs)
    assert slots.shape==valid.shape==(1,8)
    assert int(valid.sum())==int(obs['candidate_valid'].sum())
    assert np.asarray(obs['candidate_valid'])[0,np.asarray(slots)[0,np.asarray(valid)[0]]].all()
    order=np.array([4,1,3,0,2])
    moved={k:(v[:,order] if k in SET_KEYS else v) for k,v in obs.items()}
    alternate,mask,_=legal_shortlist(logits[:,order],moved)
    np.testing.assert_array_equal(order[np.asarray(alternate)[np.asarray(mask)]],
                                  np.asarray(slots)[np.asarray(valid)])


def raw_model(cfg=None):
    nn.COMPUTE_DTYPE=jnp.float32
    obs,_=nsr_observations();obs={k:v[:,0] for k,v in obs.items()}
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,1),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg or config()))
    origin=dict(deter=jnp.ones((1,64)),stoch=jnp.ones((1,4,4))/4)
    return model,origin,obs


def test_forecast_sequence_is_origin_bound_and_unmatched_never_becomes_hold():
    model,origin,obs=raw_model()
    template=np.flatnonzero(np.asarray(obs['nsr_template_candidate_valid'])[0])
    sequence=np.full((1,2),template[0],np.int32)
    validity=np.ones((1,2),bool)
    fn=lambda current,plan,seq,mask:model.forecast_conditions(origin,current,plan,3,seq,mask)
    params=nj.init(fn)({},obs,np.array([0],np.int32),sequence,validity,seed=7)
    run=jax.jit(nj.pure(fn))
    result=run(params,obs,np.array([0],np.int32),sequence,validity,seed=7)[1]
    assert result['condition'].shape==(1,128,3,10,3)
    assert bool(result['matched'][0]) and int(result['rollout_mode'])==1
    future=dict(obs,nsr_next_labels=np.ones((1,128,3,10,3),np.int8))
    np.testing.assert_array_equal(result['condition'],run(params,future,np.array([0],np.int32),sequence,validity,seed=7)[1]['condition'])
    changed=run(params,obs,np.array([1],np.int32),sequence,validity,seed=7)[1]
    assert float(jnp.nanmax(jnp.abs(result['condition']-changed['condition'])))>1e-7
    invalid=run(params,obs,np.array([0],np.int32),sequence,np.zeros_like(validity),seed=7)[1]
    assert not bool(invalid['matched'][0]) and np.isnan(invalid['condition']).all()
    padded=run(params,obs,np.array([0],np.int32),np.full_like(sequence,384),validity,seed=7)[1]
    assert not bool(padded['matched'][0])


def test_wrapped_critic_optimizer_and_actual_rerank_horizons():
    obs,targets=nsr_observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),cooperation_schema=COOPERATION_SCHEMA,rerank_enabled=True,
            plan_horizon=1,logdir=directory,seed=3,batch_size=1,batch_length=3,
            report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,
                precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),
                  stepid=np.zeros((1,3,20),np.uint8))
        stream=iter(agent.stream(iter(lambda:dict(data),None)))
        carry,_,_=agent.train(agent.init_train(1),next(stream))
        _,_,metrics=agent.train(carry,next(stream))
        assert np.isfinite([float(x) for x in metrics.values()]).all()
        current={k:v[:,0] for k,v in obs.items()}
        _,action,out=agent.policy(agent.init_policy(1),current,mode='eval')
        assert bool(current['candidate_valid'][0,int(np.asarray(action['plan'])[0])])
        assert out['log/nsr_rerank_valid'].shape==(1,8)
        assert out['log/nsr_critic_summary'].shape==(1,33)
        assert float(metrics['imag/invalid_action_rate'])==0
        assert any(k.startswith('condition/') for k in agent.policy_keys)
        assert any(k.startswith('slowval/') for k in agent.policy_keys)


@pytest.mark.parametrize('horizon',[0,3,5])
def test_remaining_rerank_horizons_use_only_legal_slots(horizon):
    model,origin,obs=raw_model(dict(config(),plan_horizon=horizon))
    def evaluate(current):
        _,scores=model._set_policy(origin,current)
        # SlowModel requires source parameters even for an inference-only call.
        model.val(model._value_input(origin,current),1)
        return model._rerank_policy(origin,current,scores)
    params=nj.init(evaluate)({},obs,seed=19)
    logits,audit=jax.jit(nj.pure(evaluate))(params,obs,seed=19)[1]
    assert audit['valid'].shape==(1,8)
    assert np.isfinite(logits).all()
    winner=int(np.asarray(jnp.argmax(logits,-1))[0])
    assert obs['candidate_valid'][0,winner]
    if horizon==0:assert np.isnan(audit['condition']).all()


@pytest.mark.parametrize('contdisc',[False,True])
def test_forecast_discount_matches_upstream_continuation_contract(contdisc):
    from types import SimpleNamespace
    model,origin,obs=raw_model(dict(config(),contdisc=contdisc))
    model.con=lambda *args:SimpleNamespace(prob=lambda value:jnp.full((1,),.5))
    fn=lambda:model.forecast_conditions(origin,obs,jnp.array([0],jnp.int32),1)
    params=nj.init(fn)({},seed=17)
    result=nj.pure(fn)(params,seed=17)[1]
    expected=.5*(1 if contdisc else 1-1/model.config.horizon)
    np.testing.assert_allclose(result['discount'],expected,rtol=1e-6)


@pytest.mark.parametrize('options',[
    dict(cooperation_schema='wrong-summary-version'),
    dict(cooperation_schema='robot_condition_critic_summary_v1'),
    dict(rerank_enabled=True,plan_horizon=2),dict(lightweight_decoder_units=-1),
    dict(teacher_bc_anneal_updates=-1),dict(teacher_bc_scale=.1,teacher_bc_final_scale=.2)])
def test_new_model_options_fail_closed(options):
    with pytest.raises(ValueError):raw_model(dict(config(),**options))


def test_shortlist_only_rejects_ties_split_by_capacity():
    obs,_=nsr_observations();obs={k:v[:,0] for k,v in obs.items()}
    duplicate=dict(obs)
    for key in SET_KEYS:
        value=obs[key].copy()
        if key not in ('candidate_valid','candidate_unknown'):
            value[:,:3]=value[:,:1]
        else:value[:,:3]=value[:,:1]
        duplicate[key]=value
    _,valid,ambiguous=legal_shortlist(jnp.zeros((1,5)),duplicate)
    assert not bool(ambiguous[0]) and int(valid.sum())==3
    group={k:np.repeat(duplicate[k][:,:1],10,axis=1) for k in SET_KEYS}
    for count in (8,9):
        group['candidate_valid'][:]=np.arange(10)<count
        slots,valid,ambiguous=legal_shortlist(jnp.zeros((1,10)),group)
        assert len(set(map(int,slots[0])))==int(valid.sum())==8
        assert bool(ambiguous[0])==(count>8)



def test_interaction_summary_respects_robot_skill_support_and_unknown():
    obs,_=nsr_observations();obs={k:v[:,0].copy() for k,v in obs.items()}
    applicable=np.zeros_like(obs['nsr_entity_feasibility_applicable'])
    applicable[:,0,:,7,:]=True
    obs.update(nsr_entity_feasibility_applicable=applicable,
        nsr_entity_feasibility_applicability_known=applicable,
        nsr_entity_feasibility_known=applicable,
        nsr_entity_feasibility=applicable.astype(np.float32))
    obs['nsr_skill_avail_known'][:]=False
    obs['nsr_skill_avail'][:]=0
    obs['nsr_skill_avail_known'][0,:2,7]=True
    obs['nsr_skill_avail'][0,0,7]=1.
    summary=np.asarray(condition_summary(obs)).reshape(1,3,11)
    np.testing.assert_array_equal(summary[0,:,9],[1.,0.,0.])
    np.testing.assert_array_equal(summary[0,:,10],[1.,1.,0.])


@pytest.mark.parametrize('predicted',[False,True])
def test_unknown_applicability_is_not_na_or_padding_in_actual_critic_input(predicted):
    model,origin,obs=raw_model(dict(config(),cooperation_schema=COOPERATION_SCHEMA))
    obs={k:np.asarray(v).copy() for k,v in obs.items()}
    # One present entity/robot: OPEN channel0 known true, other two have the
    # contract's legitimate unknown_applicability encoding (app=True/known=False).
    obs['nsr_entity_present'][:]=False;obs['nsr_entity_present'][0,0]=True
    obs['nsr_robot_present'][:]=False;obs['nsr_robot_present'][0,0]=True
    obs['nsr_context_skill'][:]=-1;obs['nsr_context_skill'][0,0]=7
    for key in ('nsr_entity_feasibility_known','nsr_entity_feasibility_applicability_known',
                'nsr_entity_feasibility_applicable'):
        obs[key][:]=False
    obs['nsr_entity_feasibility'][:]=0.
    obs['nsr_entity_feasibility_applicable'][0,0,0,7,:]=True
    obs['nsr_entity_feasibility_applicability_known'][0,0,0,7,0]=True
    obs['nsr_entity_feasibility_known'][0,0,0,7,0]=True
    obs['nsr_entity_feasibility'][0,0,0,7,0]=1.
    obs['nsr_skill_avail_known'][:]=False;obs['nsr_skill_avail'][:]=0.
    obs['nsr_skill_avail_known'][0,0,7]=True;obs['nsr_skill_avail'][0,0,7]=1.
    probability=np.ones_like(obs['nsr_entity_feasibility']) if predicted else None
    actual=np.asarray(condition_summary(obs,probability)).reshape(1,3,11)
    np.testing.assert_array_equal(actual[0,0,6:9],[0.,1.,1.])
    np.testing.assert_array_equal(actual[0,0,9:11],[0.,0.])
    np.testing.assert_array_equal(actual[0,1:],0.)
    inp=np.asarray(model._value_input(origin,obs,probability))
    np.testing.assert_array_equal(inp[...,-33:].reshape(1,3,11),actual)
    na={k:v.copy() for k,v in obs.items()}
    na['nsr_entity_feasibility_applicable'][0,0,0,7,1:]=False
    na['nsr_entity_feasibility_applicability_known'][0,0,0,7,1:]=True
    neutral=np.asarray(condition_summary(na,probability)).reshape(1,3,11)
    np.testing.assert_array_equal(neutral[0,0,6:9],0.)
    np.testing.assert_array_equal(neutral[0,0,9:11],[1.,1.])
    # Padding can contain arbitrary finite values/masks and never count.
    padded={k:v.copy() for k,v in obs.items()}
    for key in ('nsr_entity_feasibility','nsr_entity_feasibility_known',
                'nsr_entity_feasibility_applicable','nsr_entity_feasibility_applicability_known'):
        padded[key][:,1:]=1
    np.testing.assert_array_equal(condition_summary(padded,probability),actual.reshape(1,33))


def test_declared_skill_scope_and_known_blocker_survive_unknown_applicability():
    obs,_=nsr_observations();obs={k:v[:,0].copy() for k,v in obs.items()}
    obs['nsr_entity_present'][:]=False;obs['nsr_entity_present'][0,0]=True
    obs['nsr_robot_present'][:]=False;obs['nsr_robot_present'][0,0]=True
    obs['nsr_context_skill'][:]=-1;obs['nsr_context_skill'][0,0]=7
    for key in ('nsr_entity_feasibility_applicable','nsr_entity_feasibility_applicability_known',
                'nsr_entity_feasibility_known'):
        obs[key][:]=False
    obs['nsr_entity_feasibility'][:]=0.
    obs['nsr_entity_feasibility_applicable'][0,0,0,7,:]=True
    obs['nsr_entity_feasibility_applicability_known'][0,0,0,7,0]=True
    obs['nsr_entity_feasibility_known'][0,0,0,7,0]=True
    # A known false required check resolves the conjunction despite other
    # applicability remaining unknown; it cannot turn into executable=true.
    summary=np.asarray(condition_summary(obs)).reshape(1,3,11)
    np.testing.assert_array_equal(summary[0,0,3:6],[1.,0.,0.])
    np.testing.assert_array_equal(summary[0,0,6:9],[0.,1.,1.])
    np.testing.assert_array_equal(summary[0,0,9:11],[0.,1.])
    # Other skill variants are not declared entity contexts and do not add
    # unknowns or change per-channel denominators.
    obs['nsr_entity_feasibility_applicable'][0,0,0,:7,:]=True
    np.testing.assert_array_equal(condition_summary(obs).reshape(1,3,11),summary)
