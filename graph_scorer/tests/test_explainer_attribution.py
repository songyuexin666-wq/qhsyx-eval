"""Attribution must preserve delivered uncertainty and causal forecast bindings."""
from dataclasses import replace
import pytest
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.feasibility_contract import Check, Condition, Forecast
from graph_scorer.c3.world_model.symbolic_feasibility_explainer import (
    BoundForecast, SymbolicFeasibilityExplainer, action_identity, frame_identity,
    context_generation)


def forecast(current, plan, probability, *, robot='b', horizon=1):
    context=current.contexts[0]
    return BoundForecast(Forecast(current.boundary,horizon,probability),
        context.key,context_generation(current,context),context.target_id,
        robot,context.skill,'interactable',action_identity(plan),'test-untrained-v1',
        frame_identity(current),'untrained','b'*64)


def test_multiple_blockers_missing_evidence_and_absent_forecasts():
    current,plans=frame()
    key=(current.contexts[0].key,'a','OPEN','interactable')
    digest=current.facts[0].evidence_sha256
    checks=(Check('door_closed',False,(digest,),'explicit_blocker'),
            Check('tool_available',False,(digest,),'explicit_blocker'),
            Check('reach',None,(),'missing_reach_evidence'))
    current=replace(current,conditions=dict(current.conditions))
    current.conditions[key]=Condition('known_false','test_scope',checks,'explicit_blocker')
    result=SymbolicFeasibilityExplainer().explain(current,plans[0])
    condition=next(c for c in result['controls'][0]['conditions'] if c['channel']=='interactable')
    assert [c['name'] for c in condition['blockers']]==['door_closed','tool_available']
    assert condition['unknown_reasons']==[dict(name='reach',reason='missing_reach_evidence')]
    assert all(c['probability'] is None for c in condition['checks'])
    assert result['rule_prob'] is result['empirical_prob'] is result['combined_score'] is None
    assert not result['counterfactual_gain_available'] and not condition['future_probability_available']
    assert all(s['gain'] is None and s['status']=='unverified_rule_dependency'
               for s in result['unverified_suggestions'])


def test_conflicting_evidence_does_not_claim_known_blocker():
    current,plans=frame()
    key=(current.contexts[0].key,'a','OPEN','interactable')
    digest=current.facts[0].evidence_sha256
    checks=(Check('blocked',False,(digest,),'explicit_blocker'),
            Check('inventory',None,(digest,),'conflicting_evidence'))
    current=replace(current,conditions=dict(current.conditions))
    current.conditions[key]=Condition('unknown_value','test_scope',checks,'conflicting_evidence')
    result=SymbolicFeasibilityExplainer().explain(current,plans[0])
    condition=next(c for c in result['controls'][0]['conditions'] if c['channel']=='interactable')
    assert not condition['blockers'] and condition['state']=='unknown_value'
    assert condition['contradictory_checks'][0]['name']=='inventory'
    assert len(condition['checks'])==2


def test_paired_teammate_forecasts_require_matching_targets_and_interventions():
    current,plans=frame()
    active=forecast(current,plans[0],.8)
    hold=forecast(current,plans[2],.2)
    result=SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=[active,hold])
    pair=result['paired_counterfactuals'][0]
    assert pair['robot_id']=='b' and pair['gain']==pytest.approx(.6)
    assert pair['training_state']=='untrained'
    with pytest.raises(ValueError,match='horizon'):
        SymbolicFeasibilityExplainer().explain(current,plans[0],
            forecasts=[active,replace(hold,forecast=Forecast(current.boundary,3,.2))])
    for bad in (replace(active,frame_sha256='f'*64),replace(active,generation=9),
                replace(active,target_id='other'),replace(active,robot_id='other'),
                replace(active,skill='PICK'),replace(active,context_key='f'*64),
                replace(active,forecast=Forecast(replace(current.boundary,step=1),1,.8))):
        with pytest.raises(ValueError,match='mismatch'):
            SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=[bad])
    with pytest.raises(ValueError,match='mixed'):
        SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=[active,replace(hold,model_version='other')])


def test_channel_forecast_never_becomes_check_probability():
    current,plans=frame()
    predicted=forecast(current,plans[0],.7,robot='a')
    result=SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=[predicted])
    condition=next(c for c in result['controls'][0]['conditions'] if c['channel']=='interactable')
    assert condition['forecasts'][0]['forecast']['probability']==.7
    assert all(c['probability'] is None for c in condition['checks'])



def test_forecast_json_schema_fails_closed():
    current,plans=frame()
    row=forecast(current,plans[0],.5).to_dict()
    assert BoundForecast.from_dict(row)==forecast(current,plans[0],.5)
    row['schema']='old-unbound-forecast'
    with pytest.raises(ValueError,match='schema'):
        BoundForecast.from_dict(row)
