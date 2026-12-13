import tempfile
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
import elements
import embodied.jax.nets as nn
import pytest
from test_nsr_learner import nsr_observations, config
from test_semantic_set_agent import spaces
from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_empirical import KB_MODEL_SCHEMA,candidate_kb


def observations():
    obs,targets=nsr_observations()
    obs['kb_reliability']=np.zeros((1,3,128,3,10,7),np.float32)
    obs['kb_reliability_valid']=np.zeros((1,3,128,3,10),bool)
    obs['kb_reliability'][:,:,0,:,7,0]=.8
    obs['kb_reliability_valid'][:,:,0,:,7]=True
    targets.update(nsr_execution_label=np.zeros((1,3),np.float32),nsr_execution_mask=np.array([[True,True,False]]))
    return obs,targets


def test_kb_wrapped_optimizer_registration_separate_loss_report_and_policy():
    obs,targets=observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),kb_schema=KB_MODEL_SCHEMA,lambda_res=1.,logdir=directory,seed=3,
            batch_size=1,batch_length=3,report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        key='execution_residual/out/kernel'
        assert key in agent.params
        before=np.asarray(agent.params[key]).copy();assert not before.any()
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),stepid=np.zeros((1,3,20),np.uint8))
        stream=iter(agent.stream(iter(lambda:dict(data),None)));carry=agent.init_train(1)
        for _ in range(2): carry,_,metrics=agent.train(carry,next(stream))
        assert np.isfinite([float(v) for v in metrics.values()]).all()
        assert float(metrics['nsr/execution_supervised'])==2
        assert 'loss/nsr_execution' in metrics and 'loss/nsr_condition' in metrics
        assert np.max(np.abs(np.asarray(agent.params[key])-before))>0
        _,report=agent.report(agent.init_report(1),next(stream));assert 'loss/nsr_execution' in report
        current={k:v[:,0] for k,v in obs.items()}
        _,_,out=agent.policy(agent.init_policy(1),current,mode='eval')
        assert 'log/nsr_success_prob' in out and 'log/nsr_current_rule_prob' in out
        assert np.all(np.asarray(out['log/nsr_success_prob'])<=np.asarray(out['log/nsr_current_rule_prob'])+1e-7)


def test_old_replay_cannot_silently_use_kb_schema_and_pre_action_inputs_only():
    nn.COMPUTE_DTYPE=jnp.float32
    obs,targets=observations();cfg=elements.Config(dict(config(),kb_schema=KB_MODEL_SCHEMA))
    model=object.__new__(SemanticSetAgent)
    old={k:v for k,v in obs.items() if not k.startswith('kb_')}
    with pytest.raises(ValueError,match='schema mismatch'):model.__init__(spaces(old,2),{'plan':elements.Space(np.int32,(),0,5)},cfg)
    model=object.__new__(SemanticSetAgent);model.__init__(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},cfg)
    latent=jnp.ones((1,3,80))
    def predict(value):
        kappa,features=candidate_kb(value,value['nsr_candidate_entity'],value['nsr_candidate_skill'],value['nsr_candidate_mapped'])
        return kappa,model.execution_residual(latent,value,features)
    params=nj.init(predict)({},obs,seed=3);run=jax.jit(nj.pure(predict))
    first=run(params,obs,seed=3)[1]
    np.testing.assert_allclose(first[0][:,:,0],.8,atol=1e-7)
    np.testing.assert_array_equal(first[1],np.zeros((1,3,5)))
    changed=dict(obs,**targets);changed['kb_reliability']=obs['kb_reliability'].copy();changed['kb_reliability'][:,1:]*=.1
    second=run(params,changed,seed=3)[1]
    np.testing.assert_array_equal(second[0][:,0],first[0][:,0])
    np.testing.assert_array_equal(second[1][:,0],first[1][:,0])


def test_immutable_unknown_kappa_endpoint_is_not_falsely_trained_by_logit_clipping():
    from c3_empirical import empirical_training_mask,execution_success_loss
    base=jnp.array([1.,0.,.8,.8]);delivered=jnp.array([True,True,True,False])
    np.testing.assert_array_equal(empirical_training_mask(base,delivered),[False,False,True,False])
    mask=empirical_training_mask(base[:2],delivered[:2])
    assert float(execution_success_loss(jnp.zeros(2),jnp.zeros(2),jnp.zeros(2),mask,1.))==0.
