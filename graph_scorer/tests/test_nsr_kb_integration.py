import numpy as np
from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB, frame_kb_inputs
from test_nsr_delivered_integration import frame


def test_frame_alignment_worker_isolation_reordering_unknown_identity():
    current,_=frame(); kb=DynamicSemanticKB(); kb.reset('episode')
    bodies={'a':'body-A','b':'body-B','c':'body-C'}
    numeric=frame_kb_inputs(kb,current,bodies,entity_capacity=128)
    assert numeric['kb_reliability'].shape==(128,3,10,7)
    assert numeric['kb_reliability'].dtype==np.float32
    assert numeric['kb_reliability_valid'].dtype==bool
    assert numeric['kb_reliability_valid'].sum()==3
    assert np.all(numeric['kb_reliability'][numeric['kb_reliability_valid'],0]==.8)
    other=DynamicSemanticKB();other.reset('episode')
    from dataclasses import replace
    moved=replace(current,robot_ids=('c','a','b'))
    np.testing.assert_array_equal(frame_kb_inputs(other,moved,bodies,entity_capacity=128)['kb_reliability'],
        numeric['kb_reliability'][:,[2,0,1]])
    unknown,_=frame(identity=False)
    assert not frame_kb_inputs(kb,unknown,bodies,entity_capacity=128)['kb_reliability_valid'].any()


def test_native_receipt_matching_dedup_and_pre_action_generation():
    from types import SimpleNamespace
    from dataclasses import replace
    import pytest
    from graph_scorer.c3.planning.canonical import sha256_hex
    from graph_scorer.c3.world_model.dynamic_semantic_kb import execution_events
    current,plans=frame(); after,_=frame(1,generation=1)
    before=SimpleNamespace(identity='a'*64,metadata=dict(information_cutoff=0.,robot_embodiments={'a':'body-A'}))
    boundary=SimpleNamespace(metadata=dict(information_cutoff=1.))
    raw=dict(episode_id='episode',robot_id='a',plan_id=plans[0].plan_id,
        binding_id='binding',target_id='door',skill='OPEN',observation_sha256=before.identity,
        before_step=0,delivered_step=1,receipt_id='native:1:a',capture_time=1.,
        status='failed',collision_count=0,failure_reason='clearance')
    receipt=dict(raw,receipt_sha256=sha256_hex(raw))
    events=execution_events(current,plans[0],before,boundary,after.boundary,{'a':receipt})
    assert events[0].key.generation==0 and events[0].key.embodiment=='body-A'
    kb=DynamicSemanticKB();kb.reset('episode');kb.update(events[0],after.boundary)
    assert kb.state_dict()['observed_updates']==1
    assert kb.reliability(events[0].key)[0]<.8
    same,_=frame(1)
    bodies={'a':'body-A','b':'body-B','c':'body-C'}
    later=frame_kb_inputs(kb,same,bodies,entity_capacity=128)
    assert later['kb_reliability'][0,0,7,0]<np.float32(.8)
    separate=DynamicSemanticKB();separate.reset('episode')
    assert frame_kb_inputs(separate,same,bodies,entity_capacity=128)['kb_reliability'][0,0,7,0]==np.float32(.8)
    from graph_scorer.c3.planning.feasibility_contract import Fact
    original=next(f for f in current.facts if f.path==('binding','binding','entity_identity'))
    second=replace(current.contexts[0],key='second',binding_id='binding2')
    fact=Fact.create(current.boundary,('binding','binding2','entity_identity'),
        dict(target_id='door2',identity='other-instance',generation=0),original.source,original.scope,'c'*64)
    two=replace(same,contexts=(same.contexts[0],second),facts=(*same.facts,replace(fact,boundary=same.boundary)))
    first=frame_kb_inputs(kb,two,bodies,entity_capacity=128)
    moved=replace(two,contexts=two.contexts[::-1])
    result=frame_kb_inputs(kb,moved,bodies,entity_capacity=128)
    np.testing.assert_array_equal(result['kb_reliability'][:2],first['kb_reliability'][:2][::-1])
    assert DynamicSemanticKB().state_dict()['observed_updates']==0
    # A generation born AFTER execution cannot inherit the old entity's failure.
    values=frame_kb_inputs(kb,after,{'a':'body-A','b':'body-B','c':'body-C'},entity_capacity=128)
    assert values['kb_reliability'][0,0,7,0]==np.float32(.8)
    raw['plan_id']='wrong';wrong=dict(raw,receipt_sha256=sha256_hex(raw))
    with pytest.raises(ValueError,match='dispatched'): execution_events(current,plans[0],before,boundary,after.boundary,{'a':wrong})
    wrong=dict(receipt,status='completed')
    with pytest.raises(ValueError,match='hash'): execution_events(current,plans[0],before,boundary,after.boundary,{'a':wrong})


def test_kappa_aggregation_neutral_holds_and_equivariance():
    import jax
    import jax.numpy as jnp
    from c3_empirical import candidate_kb
    values=np.zeros((1,2,3,10,7),np.float32); valid=np.zeros(values.shape[:-1],bool)
    values[:,0,0,7,0]=.8;valid[:,0,0,7]=True
    values[:,1,1,7,0]=.5;valid[:,1,1,7]=True
    obs=dict(kb_reliability=jnp.asarray(values),kb_reliability_valid=jnp.asarray(valid))
    entity=jnp.array([[[0,-1,-1],[-1,1,-1],[-1,-1,-1],[0,1,-1]]])
    skill=jnp.array([[[7,3,3],[3,7,3],[3,3,3],[7,7,3]]]);mapped=entity>=0
    kappa,_=jax.jit(candidate_kb)(obs,entity,skill,mapped)
    np.testing.assert_allclose(kappa,[[.8,.5,1.,.4]],atol=1e-7)
    order=np.array([2,0,3,1])
    np.testing.assert_array_equal(candidate_kb(obs,entity[:,order],skill[:,order],mapped[:,order])[0],kappa[:,order])


def test_delayed_execution_target_attaches_before_kb_and_terminal_is_empty(tmp_path):
    import json
    from types import SimpleNamespace
    import pytest
    from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame,write_record
    from c3_nsr_replay import online_nsr_callback
    current,_=frame();after,_=frame(1)
    for i,f in enumerate((current,after)):write_record(tmp_path/f'frame_{i:06d}.npz',tensorize_frame(f,entity_capacity=128,robot_capacity=3))
    target=dict(schema='delivered_execution_target_v1',episode_id='episode',before_step=0,delivered_step=1,
        requested_slot=0,label=0.,mask=True,receipt_sha256=['b'*64])
    (tmp_path/'execution_000000.json').write_text(json.dumps(target))
    rows=[];workers=[SimpleNamespace(worker_info={'nsr_directory':str(tmp_path)})]
    callback=online_nsr_callback(lambda row,worker:rows.append(row),workers)
    before=dict(is_first=True,is_last=False,plan=np.int32(0),kb_reliability=np.full((128,3,10,7),.8,np.float32),kb_reliability_valid=np.ones((128,3,10),bool))
    callback(before,0);assert not rows
    posterior=dict(before,is_first=False,is_last=True,kb_reliability=before['kb_reliability']*.5)
    callback(posterior,0)
    assert len(rows)==2 and rows[0]['nsr_execution_mask'] and not rows[1]['nsr_execution_mask']
    assert rows[0]['nsr_execution_label']==0
    np.testing.assert_array_equal(rows[0]['kb_reliability'],before['kb_reliability'])
    # The next row's AFTER-updated KB must never replace the old outcome input.
    assert not np.array_equal(rows[0]['kb_reliability'],posterior['kb_reliability'])
    target['requested_slot']=1;(tmp_path/'execution_000000.json').write_text(json.dumps(target))
    bad=online_nsr_callback(lambda row,worker:None,workers);bad(before,0)
    with pytest.raises(ValueError,match='Replay row'):bad(posterior,0)


def test_execution_supervision_does_not_require_persistent_kb_identity():
    from types import SimpleNamespace
    from graph_scorer.c3.planning.canonical import sha256_hex
    from graph_scorer.c3.world_model.dynamic_semantic_kb import execution_events,execution_target
    current,plans=frame(identity=False);after,_=frame(1,identity=False)
    before=SimpleNamespace(identity='a'*64,metadata=dict(information_cutoff=0.,robot_embodiments={'a':'body-A'}))
    boundary=SimpleNamespace(metadata=dict(information_cutoff=1.))
    raw=dict(episode_id='episode',robot_id='a',plan_id=plans[0].plan_id,
        binding_id='binding',target_id='door',skill='OPEN',observation_sha256=before.identity,
        before_step=0,delivered_step=1,receipt_id='native:1:a',capture_time=1.,
        status='failed',collision_count=0,failure_reason='clearance')
    def target(invalid=False):
        receipt=dict(raw,receipt_sha256=sha256_hex(raw))
        assert not execution_events(current,plans[0],before,boundary,after.boundary,{'a':receipt})
        return execution_target(current,plans[0],before,boundary,after.boundary,{'a':receipt},requested_slot=0,invalid_proposal=invalid)
    assert target()['mask'] and target()['label']==0
    assert not target(True)['mask']
    raw.update(status='completed',failure_reason='')
    assert target()['mask'] and target()['label']==1
    raw['collision_count']=1
    assert not target()['mask']
