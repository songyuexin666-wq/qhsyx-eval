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
