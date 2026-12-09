"""Semantic BC controls and teacher source/action trust boundaries."""
import json
import tempfile
from pathlib import Path
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import elements
from test_nsr_learner import nsr_observations,config
from test_semantic_set_agent import spaces
from c3_dreamerv3_graph_agent import SemanticSetAgent,teacher_behavior_cloning
from c3_semantic_teacher import (semantic_bc_policy,SEMANTIC_TEACHER_SCHEMA,
    validate_train_pool,validate_semantic_dataset,POOL_SCHEMA,OBSERVATION_CONTRACT)
from train_c3_dreamerv3_official import resolve_teacher_controls


def test_semantic_controls_remain_independent_and_require_importer_contract():
    for sample in (False,True):
        for scale in (0.,.1):
            if sample or scale:
                with pytest.raises(ValueError):
                    resolve_teacher_controls(sample,scale,int(scale>0),actor_type='semantic_set')
            actual=resolve_teacher_controls(sample,scale,int(scale>0),actor_type='semantic_set',
                semantic_teacher_schema=SEMANTIC_TEACHER_SCHEMA)
            assert actual['sampling_enabled']==sample and actual['bc_enabled']==bool(scale)


def test_soft_targets_filter_counts_and_invalid_rows():
    obs,_=nsr_observations()
    valid=np.asarray(obs['candidate_valid'])
    logits=jnp.zeros_like(valid,dtype=jnp.float32)
    values=jnp.broadcast_to(jnp.array([0.,-3.,0.,0.,0.]),valid.shape)
    plan=jnp.ones(valid.shape[:-1],jnp.int32)
    mask=jnp.ones_like(plan,bool)
    keep,soft,metrics=semantic_bc_policy(logits,values,obs,plan,mask,True,0.,True)
    assert not np.asarray(keep).any()
    assert float(metrics['bc/filter_denominator'])==3
    assert float(metrics['bc/filter_kept_count'])==0
    np.testing.assert_allclose(np.asarray(soft).sum(-1),1.)
    assert not np.asarray(soft)[~valid].any()
    keep,soft,metrics=semantic_bc_policy(logits,values,obs,plan,mask,False,0.,True)
    assert np.asarray(keep).all()
    loss,audit=teacher_behavior_cloning(logits,valid,plan,keep,obs['is_last'],target_distribution=soft)
    assert float(audit['bc/usable_count'])==3 and np.isfinite(loss).all()
    assert float(audit['bc/target_entropy'])>0


def test_qa_or_undeclared_sources_cannot_be_semantic_teacher():
    pool=dict(schema=POOL_SCHEMA,split='train',source_id='test-only',
        observation_contract=OBSERVATION_CONTRACT,scenes=[dict(scene_id='scene',variant_ids=[None])])
    spec=dict(worker_scenes=[dict(scene_id='scene',scene='scene.glb',navmesh='scene.navmesh')])
    validate_train_pool(pool,spec)
    with pytest.raises(ValueError):validate_train_pool(dict(pool,split='Dev'),spec)
    manifest=dict(schema=SEMANTIC_TEACHER_SCHEMA,nsr_target_schema='c3_nsr_transition_targets_v2',source='declared_train_scene_task_source_only',
        observation_contract=OBSERVATION_CONTRACT,selection_policy='all_collected_episodes_no_success_filter',
        train_pool=pool,source_datasets=[],generator=dict(kind='model_free',actor_source_sha256='a'*64),
        episodes=[dict(scene_id='scene',variant_id=None)])
    validate_semantic_dataset(manifest,'.',spec,pool)
    with pytest.raises(ValueError):validate_semantic_dataset(dict(manifest,source='solvability_qa'),'.',spec,pool)
    with pytest.raises(ValueError):validate_semantic_dataset(dict(manifest,episodes=[dict(scene_id='scene',variant_id=None,task_complete=True)]),'.',spec,pool)


def test_bc_anneal_optimizer_is_independent_from_decoder():
    obs,targets=nsr_observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),teacher_bc_scale=.1,teacher_bc_anneal_updates=2,
            teacher_bc_final_scale=0.,teacher_bc_soft_targets=True,
            logdir=directory,seed=3,batch_size=1,batch_length=3,report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,
                precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        assert agent.model.lightweight_decoder_units==0
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),teacher_mask=np.ones((1,3),bool),
            consec=np.zeros((1,3),np.int32),stepid=np.zeros((1,3,20),np.uint8))
        stream=iter(agent.stream(iter(lambda:dict(data),None)));carry=agent.init_train(1)
        scales=[]
        for _ in range(4):
            carry,_,metrics=agent.train(carry,next(stream))
            if metrics:scales.append(float(metrics['bc/effective_scale']))
        assert scales[0]>scales[1]>scales[2] and scales[2]==0
        assert float(metrics['bc/usable_count'])==3
        _,report=agent.report(agent.init_report(1),next(stream))
        assert 'bc/filter_denominator' in report


def test_lightweight_decoder_switch_preserves_outputs_without_bc():
    obs,targets=nsr_observations()
    with tempfile.TemporaryDirectory() as directory:
        cfg=dict(config(),lightweight_decoder_units=8,logdir=directory,seed=4,
            batch_size=1,batch_length=3,report_length=3,replica=0,replicas=1,
            jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,
                precompile=True,profiler=False,transfer_guard=False))
        agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
        assert agent.model.teacher_bc_scale==0 and not agent.model.cooperation_schema
        assert agent.params['dec/graphnodes_pred/kernel'].shape[-2]==8
        data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),consec=np.zeros((1,3),np.int32),
                  stepid=np.zeros((1,3,20),np.uint8))
        stream=iter(agent.stream(iter(lambda:dict(data),None)))
        carry,_,_=agent.train(agent.init_train(1),next(stream))
        _,_,metrics=agent.train(carry,next(stream))
        assert np.isfinite([float(v) for v in metrics.values()]).all()
        assert 'loss/graphnodes' in metrics and 'loss/bc' not in metrics
