"""NSR actual SemanticSetAgent optimizer, causal prior and online importer."""
import tempfile
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
import elements
import embodied.jax.nets as nn
from test_semantic_set_agent import state_observations, spaces, small_config
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame, transition_supervision, write_record
from graph_scorer.c3.world_model.nsr_delivered import current_templates, candidate_mapping
from test_semantic_candidate_abi import fixture
from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_condition_effect import NSR_MODEL_SCHEMA, NEXT_KEYS
from c3_nsr_replay import online_nsr_callback


def nsr_observations():
    obs=state_observations()
    current,plans=frame()
    snapshot,_,mission=fixture()
    batch=tensorize_frame(current,entity_capacity=128,robot_capacity=3)
    numeric={'nsr_'+k:v for k,v in batch.current_inputs().items()}
    numeric.update(candidate_mapping(current,plans,max_plans=5))
    numeric.update(current_templates(snapshot,current,entity_capacity=128,mission=mission))
    numeric.update(nsr_context_node=np.full(128,-1,np.int32),nsr_context_node_valid=np.zeros(128,bool),
        nsr_context_task_node=np.full(128,-1,np.int32),nsr_context_task_node_valid=np.zeros(128,bool),
        nsr_context_skill=np.full(128,-1,np.int32),nsr_robot_node=np.arange(3,dtype=np.int32))
    numeric['nsr_context_node'][0]=3; numeric['nsr_context_node_valid'][0]=True
    numeric['nsr_context_skill'][0]=7
    obs.update({k:np.broadcast_to(v,(1,3,*v.shape)).copy() for k,v in numeric.items()})
    after,_=frame(1)
    sup=transition_supervision(batch,tensorize_frame(after,entity_capacity=128,robot_capacity=3))
    targets=dict(nsr_next_labels=sup.labels,nsr_next_mask=sup.mask,nsr_next_matched=sup.matched_entities,
        nsr_next_applicable=sup.applicable,nsr_next_applicability_known=sup.applicability_known,
        nsr_next_skill_labels=sup.skill_labels,nsr_next_skill_mask=sup.skill_mask)
    targets={k:np.broadcast_to(v,(1,3,*v.shape)).copy() for k,v in targets.items()}
    targets['nsr_next_applicable'][:,-1]=False
    targets['nsr_next_applicability_known'][:,-1]=False
    targets['nsr_next_mask'][:,-1]=False
    targets['nsr_next_skill_mask'][:,-1]=False
    return obs,targets


def config():
    return dict(small_config(),action_input='semantic_action_v2',semantic_action_units=16,nsr_schema=NSR_MODEL_SCHEMA)


def test_wrapped_nsr_optimizer_report_policy_and_gradient_registration():
    obs,targets=nsr_observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),logdir=directory,seed=3,batch_size=1,batch_length=3,
            report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,
                     precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        assert set(NEXT_KEYS)<=set(agent.spaces)
        key=next(k for k in agent.params if k.startswith('condition/') and k.endswith('/kernel'))
        dynkey=next(k for k in agent.params if k.startswith('dyn/semantic_action') and k.endswith('/kernel'))
        before=np.asarray(jax.device_get(agent.params[key])).copy()
        dynbefore=np.asarray(jax.device_get(agent.params[dynkey])).copy()
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),
            stepid=np.zeros((1,3,20),np.uint8))
        carry=agent.init_train(1)
        stream=iter(agent.stream(iter(lambda:dict(data),None)))
        for _ in range(2):
            carry,_,metrics=agent.train(carry,next(stream))
        assert np.isfinite([float(x) for x in metrics.values()]).all()
        assert float(metrics['nsr/supervised'])>0
        assert float(metrics['imag/frozen_current_pool'])==0
        assert float(metrics['imag/invalid_action_rate'])==0
        assert np.max(np.abs(np.asarray(agent.params[key])-before))>0
        assert np.max(np.abs(np.asarray(agent.params[dynkey])-dynbefore))>0
        _,report=agent.report(agent.init_report(1),next(stream))
        assert 'loss/nsr_condition' in report
        current={k:v[:,0] for k,v in obs.items()}
        _,_,out=agent.policy(agent.init_policy(1),current,mode='eval')
        assert 'log/nsr_current_rule_known' in out


def test_causal_prior_forecast_action_sensitive_and_no_next_observation_leakage():
    nn.COMPUTE_DTYPE=jnp.float32
    obs,targets=nsr_observations()
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(config()))
    origin=dict(deter=jnp.ones((1,3,64)),stoch=jnp.ones((1,3,4,4))/4)
    values=dict(obs,**targets,_action_plan=np.zeros((1,3),np.int32))
    def forecast(value):
        return model._causal_condition_logits(origin,value,False)['condition']
    params=nj.init(forecast)({},values,seed=8)
    run=jax.jit(nj.pure(forecast))
    first=run(params,values,seed=8)[1]
    changed=dict(values,_action_plan=np.array([[1,0,0]],np.int32))
    second=run(params,changed,seed=8)[1]
    assert float(jnp.abs(first[:,0]-second[:,0]).max())>1e-6
    # Reindex every current menu and preserve selected physical actions.
    order=np.array([4,2,0,1,3])
    moved={k:(np.take(v,order,2) if k.startswith('candidate_') else v) for k,v in values.items()}
    moved['_action_plan']=np.argsort(order)[values['_action_plan']].astype(np.int32)
    np.testing.assert_array_equal(run(params,moved,seed=8)[1],first)
    # Target labels and the next-frame observation cannot enter forecast(t).
    future=dict(values,nsr_next_labels=np.ones_like(targets['nsr_next_labels']),
                graphnodes=values['graphnodes'].copy())
    future['graphnodes'][:,1]*=100
    after=run(params,future,seed=8)[1]
    np.testing.assert_array_equal(after[:,0],first[:,0])
    assert float(jnp.abs(after[:,1]-first[:,1]).max())>1e-6
    def gradient(value):
        return nj.grad(lambda x: jnp.square(forecast(x)).mean(),[model.condition,model.dyn])(value)
    _,(_,_,grads)=jax.jit(nj.pure(gradient))(params,values,seed=8)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))
    for name in ('condition/','dyn/'):
        assert sum(float(jnp.square(g).sum()) for k,g in grads.items() if k.startswith(name))>0


def test_online_callback_delays_matches_generation_and_flushes_terminal(tmp_path):
    from types import SimpleNamespace
    for i in range(3):
        current,_=frame(i,generation=int(i==2))
        write_record(tmp_path/f'frame_{i:06d}.npz',tensorize_frame(current,entity_capacity=128,robot_capacity=3))
    rows=[]
    callback=online_nsr_callback(lambda row,worker:rows.append(row),[SimpleNamespace(worker_info={'nsr_directory':str(tmp_path)})])
    callback(dict(is_first=True,is_last=False),0)
    assert not rows
    callback(dict(is_first=False,is_last=False),0)
    assert len(rows)==1 and rows[0]['nsr_next_mask'].any()
    callback(dict(is_first=False,is_last=True),0)
    assert len(rows)==3 and not rows[1]['nsr_next_mask'].any() and not rows[2]['nsr_next_mask'].any()


def test_nsr_optin_rejects_old_missing_fields_and_wrong_mapping_dtype():
    import pytest
    obs,_=nsr_observations()
    model=object.__new__(SemanticSetAgent)
    with pytest.raises(ValueError,match='schema mismatch'):
        model.__init__(spaces(state_observations(),2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(config()))
    wrong=spaces(obs,2)
    wrong['nsr_template_entity']=elements.Space(np.float32,(385,3))
    with pytest.raises(ValueError,match='mapping shape/dtype'):
        model.__init__(wrong,{'plan':elements.Space(np.int32,(),0,5)},elements.Config(config()))


def test_nsr_next_targets_remain_aligned_after_production_replay_context_cut():
    nn.COMPUTE_DTYPE=jnp.float32
    obs,targets=nsr_observations()
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},
        elements.Config(dict(config(),replay_context=1)))
    data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),
        stepid=np.zeros((1,3,20),np.uint8),
        **{'dyn/deter':np.zeros((1,3,64),np.float32),'dyn/stoch':np.zeros((1,3,4,4),np.float32)})
    data['nsr_next_labels'][:,1]=1
    def cut(value):
        _,aligned,previous,_=model._apply_replay_context(model.init_train(1),value)
        return {key:aligned[key] for key in NEXT_KEYS},previous['_semantic']
    _,(aligned,previous)=jax.jit(nj.pure(cut))({},data,seed=3)
    for key in NEXT_KEYS:
        np.testing.assert_array_equal(aligned[key],data[key][:,1:])
    np.testing.assert_array_equal(previous,model._action_context(obs)[:,:-1,0])


def test_old_replay_targets_rejected_by_agent_and_resume_audit():
    import pytest
    from types import SimpleNamespace
    from c3_nsr_replay import validate_target_replay
    nn.COMPUTE_DTYPE=jnp.float32
    obs,targets=nsr_observations()
    old=dict(targets);old.pop('nsr_next_applicability_known')
    from embodied.core.chunk import Chunk
    for compression in ('none', 'zlib1'):
        chunk = Chunk(1, compression=compression)
        chunk.append({key: value[0, 0] for key, value in old.items()})
        with pytest.raises(ValueError,match='target schema v2'):
            validate_target_replay(SimpleNamespace(chunks={0:chunk}))
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(config()))
    data=dict(obs,**old,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),
        stepid=np.zeros((1,3,20),np.uint8))
    def apply(data):
        return model._apply_replay_context(model.init_train(1),data)
    with pytest.raises(ValueError,match='target schema v2'):
        nj.pure(apply)({},data,seed=3)
