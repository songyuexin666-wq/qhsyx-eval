"""Real CLI round-trip and host identity binding are outside neural observations."""
from dataclasses import asdict,replace
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame,write_record
from graph_scorer.c3.world_model.symbolic_feasibility_explainer import SymbolicFeasibilityExplainer
from c3_nsr_diagnostics import (bind_numeric_forecasts,model_snapshot_identity,numeric_tree_sha256)


def test_cli_explains_validated_frame_and_persists_unavailable_predictions(tmp_path):
    current,plans=frame();record=tmp_path/'frame.npz'
    write_record(record,tensorize_frame(current,entity_capacity=128,robot_capacity=3))
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(asdict(plans[0])))
    output=tmp_path/'explanation.json'
    script=Path(__file__).resolve().parents[1]/'scripts/explain_c3_feasibility.py'
    result=subprocess.run([sys.executable,str(script),'--frame',str(record),
        '--plan',str(plan),'--output',str(output)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    saved=json.loads(output.read_text())
    assert saved['counterfactual_gain'] is None and not saved['target_forecasts']
    assert not saved['score_availability']['empirical_prob']
    assert saved['origin']['episode_id']=='episode'


def test_actual_parameter_snapshot_and_initial_belief_are_bound(tmp_path):
    source=tmp_path/'model.py';source.write_text('source version 1\n')
    one=model_snapshot_identity({'condition/kernel':np.ones((2,2),np.float32)},
        {'units':2},training_state='untrained',source_files=[source])
    two=model_snapshot_identity({'condition/kernel':np.zeros((2,2),np.float32)},
        {'units':2},training_state='untrained',source_files=[source])
    assert one['model_version']!=two['model_version']
    current,plans=frame()
    probabilities=np.full((2,128,3,10,3),.5,np.float32)
    probabilities[0]=.8;probabilities[1]=.2
    bound=bind_numeric_forecasts(current,plans,np.array([0,2]),np.ones(2,bool),
        probabilities,horizon=1,model_version=one['model_version'],
        origin_state_sha256=numeric_tree_sha256({'deter':np.zeros((2,))}),training_state='untrained')
    explained=SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=bound)
    assert explained['paired_counterfactuals'] and explained['target_forecasts']
    assert all(p['gain']==pytest.approx(.6) for p in explained['paired_counterfactuals'])
    with pytest.raises(ValueError,match='mixed'):
        SymbolicFeasibilityExplainer().explain(current,plans[0],forecasts=[bound[0],replace(bound[-1],origin_state_sha256='f'*64)])


def test_future_action_identity_mapping_never_uses_future_conditions():
    from test_nsr_learner import nsr_observations
    from c3_nsr_diagnostics import map_origin_template_actions
    origin,plans=frame();future,_=frame(1)
    obs,_=nsr_observations();obs={k:v[0,0] for k,v in obs.items()}
    actual=map_origin_template_actions(origin,obs,[(future,plans[0]),(future,plans[2])])
    assert actual['valid'].tolist()==[True,True]
    poisoned=replace(future,conditions=None,skills=None,facts=None)
    repeated=map_origin_template_actions(origin,obs,[(poisoned,plans[0])])
    assert repeated['valid'][0] and repeated['actions'][0]==actual['actions'][0]
    wrong,_=frame(1,generation=1)
    unmatched=map_origin_template_actions(origin,obs,[(wrong,plans[0])])
    assert not unmatched['valid'][0] and unmatched['actions'][0]==-1


def test_evaluator_exporter_joins_only_bound_origin_menu(tmp_path):
    from c3_nsr_diagnostics import export_policy_explanation
    current,plans=frame()
    write_record(tmp_path/'frame_000000.npz',tensorize_frame(current,entity_capacity=128,robot_capacity=3))
    (tmp_path/'menu_000000.json').write_text(json.dumps([asdict(p) for p in plans]))
    identity=dict(model_version='c'*64,training_state='untrained',config={})
    probability=np.full((1,8,128,3,10,3),np.nan,np.float32)
    probability[:,0]=.8;probability[:,1]=.2
    output={'log/belief_deter':np.ones((1,4)), 'log/belief_stoch':np.ones((1,2,2)),
        'log/nsr_plan_horizon':np.array([1]),
        'log/nsr_rerank_slots':np.array([[0,2,0,0,0,0,0,0]]),
        'log/nsr_rerank_valid':np.array([[True,True,False,False,False,False,False,False]]),
        'log/nsr_rerank_condition':probability,
        'log/nsr_current_rule_prob':np.ones((1,3))}
    destination=tmp_path/'joined.json'
    result=export_policy_explanation(tmp_path,0,0,output,destination,model_identity=identity)
    assert result['paired_counterfactuals'] and destination.is_file()
    assert result['model_identity']['training_state']=='untrained'
    assert result['empirical_prob'] is None
    output['log/nsr_plan_horizon']=np.array([0])
    no_future=export_policy_explanation(tmp_path,0,0,output,destination,model_identity=identity)
    assert not no_future['target_forecasts'] and no_future['counterfactual_gain'] is None
