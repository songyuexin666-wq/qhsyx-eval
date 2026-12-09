from dataclasses import replace
import numpy as np
import pytest
from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB, ExecutionEvent, KBKey
from graph_scorer.c3.planning.feasibility_contract import Boundary, Forecast


def event(step=0, status='failed', reason='clearance', collisions=0):
    return ExecutionEvent(before=Boundary('ep',step,f's{step}',step),
        delivered=Boundary('ep',step+1,f's{step+1}',step+1), plan_id='p',robot_id='r',
        key=KBKey('instance',0,'declared-body','OPEN'), receipt_id=f'receipt-{step}',
        observation_sha256='a'*64, source_sha256='b'*64, status=status,
        collision_count=collisions,failure_reason=reason,capture_time=step+1.)


def test_exact_prior_failures_success_reset_and_duplicates():
    kb=DynamicSemanticKB(); kb.reset('ep'); key=event().key
    values=[kb.reliability(key)[0]]
    for step in range(3):
        e=event(step); assert kb.update(e,e.delivered)
        assert not kb.update(e,e.delivered)
        values.append(kb.reliability(key)[0])
    assert values[0]==.8 and all(a>b for a,b in zip(values,values[1:]))
    e=event(3,'completed',''); kb.update(e,e.delivered)
    assert kb.reliability(key)[0]>values[-1]
    np.testing.assert_allclose(values[1],2/(2+.5+1.5))
    assert kb.state_dict()['observed_updates']==4
    duplicate=event(3,'completed','')
    assert not kb.update(duplicate,duplicate.delivered)
    with pytest.raises(ValueError,match='dispatched control'):
        kb.update(replace(duplicate,receipt_id='changed-id'),duplicate.delivered)
    kb.reset('ep2'); assert kb.reliability(key)[0]==.8


def test_wrong_episode_future_unknown_collision_and_forecast_rejected():
    kb=DynamicSemanticKB(); kb.reset('ep')
    e=event()
    with pytest.raises(ValueError): kb.update(e,replace(e.delivered,episode_id='other'))
    with pytest.raises(ValueError): kb.update(e,e.before)
    with pytest.raises(ValueError): kb.update(Forecast(e.before,1,.9),e.delivered)
    for step,status,reason,count in ((0,'unknown','',0),(1,'completed','',1)):
        e=event(step,status,reason,count); assert not kb.update(e,e.delivered)
    assert kb.state_dict()['observed_updates']==0
    assert kb.reliability(e.key)[0]==.8
    e=event(2,'failed','unclassified_native_reason',1); kb.update(e,e.delivered)
    assert not kb.reliability(e.key)[1:].any()
    assert kb.state_dict()['unclassified_failures']==1


def test_prototype_requires_training_provenance_and_empirical_cannot_be_hard_fact():
    from graph_scorer.c3.planning.feasibility_contract import Fact,FactSource
    from graph_scorer.c3.planning.feasibility_adapter import EvidenceBook
    with pytest.raises(ValueError): DynamicSemanticKB(prototype=[])
    assert FactSource.EMPIRICAL_KB.value=='empirical_kb'
    e=event(); f=Fact.create(e.before,('robot','r','alive'),True,FactSource.EMPIRICAL_KB,'robot_state','c'*64)
    assert EvidenceBook(e.before,[f]).check(('robot','r','alive'),bool,scope='robot_state').value is None


def test_empirical_fact_rejected_by_hard_replay_schema():
    from copy import deepcopy
    from test_nsr_delivered_integration import frame
    from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame,validate_batch,TensorBatch
    current,_=frame();batch=tensorize_frame(current)
    audit=deepcopy(batch.audit);audit['facts'][0]['source']='empirical_kb'
    with pytest.raises(ValueError,match='empirical KB'):
        validate_batch(TensorBatch(batch.arrays,batch.manifest,audit))
