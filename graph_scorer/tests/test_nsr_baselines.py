import json
import tempfile
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
import elements
import embodied.jax.nets as nn
import pytest
from test_nsr_learner import nsr_observations,config
from test_semantic_set_agent import spaces
from c3_dreamerv3_graph_agent import SemanticSetAgent
from c3_nsr_baselines import covered_future_target,parameter_counts


@pytest.mark.parametrize('mode',['blackbox','no_feas'])
def test_shared_backbone_real_optimizer_and_imagination(mode):
    obs,targets=nsr_observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),feasibility_mode=mode,logdir=directory,seed=3,
            batch_size=1,batch_length=3,report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,
                     precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        counts=parameter_counts(agent.params)
        assert counts['condition_head']==0
        assert (counts['blackbox_head']>0)==(mode=='blackbox')
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),
                  consec=np.zeros((1,3),np.int32),stepid=np.zeros((1,3,20),np.uint8))
        batch=next(iter(agent.stream(iter(lambda:dict(data),None))))
        before={k:np.array(v) for k,v in agent.params.items() if k.startswith('blackbox/')}
        carry=agent.init_train(1)
        for _ in range(2): carry,_,_=agent.train(carry,dict(batch))
        _,metrics=agent.report(agent.init_report(1),dict(batch))
        print(json.dumps(dict(mode=mode,parameter_counts=counts,metrics={k:float(v) for k,v in metrics.items() if k in ('loss/blackbox','blackbox/covered_supervised','imag/invalid_action_rate')})))
        assert not any('loss/nsr_' in k for k in metrics)
        assert ('loss/blackbox' in metrics)==(mode=='blackbox')
        assert float(metrics['imag/invalid_action_rate'])==0
        if mode=='blackbox':
            assert float(metrics['blackbox/covered_supervised'])>0
            assert any(np.any(np.array(agent.params[k])!=v) for k,v in before.items())


def test_blackbox_unknown_labels_cannot_become_false():
    obs,targets=nsr_observations()
    values=dict(obs,**targets)
    values['nsr_next_mask']=np.zeros_like(targets['nsr_next_mask'])
    values['nsr_next_skill_mask']=np.zeros_like(targets['nsr_next_skill_mask'])
    _,mask=covered_future_target(values)
    assert not np.asarray(mask).any()


def test_no_feas_pool_ignores_condition_values_and_keeps_structural_candidates():
    nn.COMPUTE_DTYPE=jnp.float32
    obs,_=nsr_observations();current={k:jnp.asarray(v[:,0]) for k,v in obs.items()}
    model=object.__new__(SemanticSetAgent)
    model.__init__(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},
                   elements.Config(dict(config(),feasibility_mode='no_feas')))
    feat=dict(deter=jnp.ones((1,64)),stoch=jnp.ones((1,4,4))/4)
    output=model._future_pool(feat,current)
    np.testing.assert_array_equal(output['candidate_valid'],current['nsr_template_candidate_valid'])
    assert np.asarray(output['_nsr_success_prob']).min()==1


def test_parameter_counts_exclude_integer_training_counter():
    counts=parameter_counts({'updates':np.array(2,np.int32),'pol/kernel':np.ones((2,3),np.float32)})
    assert counts['backbone']==6


@pytest.mark.parametrize('state,expected_label,expected_known',[
    ('positive',1.,True),('negative',0.,True),('unknown',None,False),
    ('unknown_applicability',None,False),('unmatched',None,False),('padding',None,False)])
def test_future_navigation_target_preserves_delivered_applicability(state,expected_label,expected_known):
    # Actual contract: N/A and unknown both encode -1; padding=-2.
    y=np.ones((1,1,3,10,3),np.int8);known=np.ones_like(y,bool)
    app=np.ones_like(y,bool);ak=np.ones_like(y,bool)
    y[0,0,0,0,1]=-1;known[0,0,0,0,1]=False;app[0,0,0,0,1]=False
    matched=np.ones((1,1),bool)
    if state=='negative':y[0,0,0,0,0]=0
    if state=='unknown':y[0,0,0,0,0]=-1;known[0,0,0,0,0]=False
    if state=='unknown_applicability':ak[0,0,0,0,1]=False
    if state=='unmatched':matched[:]=False
    if state=='padding':
        y[0,0,0,0,1]=-2;app[0,0,0,0,1]=False;ak[0,0,0,0,1]=False
    obs=dict(nsr_next_labels=y,nsr_next_mask=known,nsr_next_matched=matched,
        nsr_next_applicable=app,nsr_next_applicability_known=ak,
        nsr_candidate_entity=np.array([[[0,-1,-1]]]),nsr_candidate_skill=np.array([[[0,2,2]]]),
        nsr_candidate_mapped=np.array([[[True,False,False]]]),
        nsr_next_skill_labels=np.ones((1,3,10)),nsr_next_skill_mask=np.ones((1,3,10),bool),
        candidate_valid=np.ones((1,1),bool),is_last=np.zeros(1,bool))
    probability,mask=covered_future_target(obs)
    assert bool(np.asarray(mask)[0,0]) is expected_known
    if expected_known:assert float(np.asarray(probability)[0,0])==expected_label
