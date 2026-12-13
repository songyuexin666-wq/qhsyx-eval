import json
from pathlib import Path
import numpy as np
import pytest
from c3_nsr_stress import PostAdmissionFault,policy_inputs,summarize
from c3_nsr_experiments import fair_commands,stress_summary


def protocol():
    return dict(schema='c3_nsr_stress_v1',protocol_id='nsr-stress-unit',scope='dev_engineering_smoke',
        scene_sha256='a'*64,target_id='door',skill='OPEN',robot_id='g1',seed=3,
        failure_probability=1.,window=1,alternatives=[],rule_mask=['reachable'],
        arms=['static_rules','dynamic_kb','kb_residual'])


def test_post_admission_fault_window_reset_and_unmatched_rng():
    p=protocol();f=PostAdmissionFault(p)
    assert not f.decide('other','OPEN','door',0)
    assert f.decide('g1','OPEN','door',0)
    assert not f.decide('g1','OPEN','door',1)
    assert len(f.rows)==2 and f.rows[0]['eligible_invocation']==0
    before=f.rows[0];f.reset();assert f.decide('g1','OPEN','door',0)
    assert before==f.rows[0]
    r=summarize(p,[],attempted=7,alternatives_available=0)
    assert r['attempted']==7 and r['post_admission_feedback']==0 and r['retained_in_denominator']
    assert r['status']=='no_post_admission_feedback'


def test_stress_mask_never_mutates_delivered_observation():
    from graph_scorer.c3.planning.feasibility_contract import CHANNELS
    p=protocol();p['rule_mask']=[CHANNELS[0]]
    obs={k:np.zeros((2,3),dtype=d) for k,d in
        [('nsr_entity_feasibility',np.float32),('nsr_entity_feasibility_known',bool),
         ('nsr_entity_feasibility_applicable',bool),('nsr_entity_feasibility_applicability_known',bool)]}
    obs['kb_reliability']=np.full((2,7),.8,np.float32)
    got=policy_inputs(obs,p,'static_rules')
    assert not obs['nsr_entity_feasibility'].any()
    assert got['nsr_entity_feasibility'][...,0].all()
    assert np.all(obs['kb_reliability']==.8) and np.all(got['kb_reliability'][...,0]==1)


def fair_config(tmp_path):
    worker=tmp_path/'worker.json';worker.write_text('{}')
    return dict(schema='c3_nsr_fair_experiment_v1',scope='dev_engineering_smoke',learner_python='python',
        common_args=['--worker-python','/fake/habitat','--worker-spec',str(worker),'--steps','2','--seed','1','--batch-size','1',
            '--batch-length','3','--imag-length','2','--imag-last','1','--replay-size','100000',
            '--teacher-bc-scale','0','--no-teacher-sampling-enabled','--lightweight-decoder-units','16'])


def test_fair_commands_reach_real_trainer_parser_and_lock_capacity(tmp_path):
    config=fair_config(tmp_path)
    commands=fair_commands(config,tmp_path/'run')['commands']
    assert set(commands)=={'nsr','blackbox','no_feas'}
    from train_c3_dreamerv3_official import argument_parser
    parsed={k:argument_parser().parse_args(v[2:]) for k,v in commands.items()}
    assert {v.replay_size for v in parsed.values()}=={100000}
    assert {v.feasibility_mode for v in parsed.values()}==set(commands)
    config['common_args']+=['--nsr-kb-enabled']
    with pytest.raises(ValueError,match='unequal'): fair_commands(config,tmp_path/'other')


def test_stress_summary_retains_unresolved_cases(tmp_path):
    p=protocol();(tmp_path/'commands.json').write_text(json.dumps({'protocol':p}))
    for arm in p['arms']:
        d=tmp_path/arm;d.mkdir()
        report=dict(nsr_stress={'protocol':p,'arm':arm},checkpoint_agent_sha256='c',frozen_sha256='d',
            episode_count=1,completion_rate=0.,episodes=[dict(steps=1,nsr_stress=summarize(p,[],attempted=1,alternatives_available=0))])
        (d/'report.json').write_text(json.dumps(report))
    result=stress_summary(tmp_path)
    assert all(r['episode_denominator']==r['cases_without_feedback']==r['cases_without_alternatives']==1 for r in result['arms'].values())


def test_pair_runner_uses_two_actual_workers_and_retains_unmatched(tmp_path,monkeypatch):
    import run_c3_nsr_pair as module
    from types import SimpleNamespace
    from test_nsr_delivered_integration import frame
    from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame
    scene=tmp_path/'scene.glb';scene.write_bytes(b'unit fake scene')
    spec=tmp_path/'spec.json';spec.write_text(json.dumps({'kwargs':{'nsr_enabled':True,'gpu_device_id':1,'scene':str(scene)}}))
    config=dict(schema='c3_nsr_pair_protocol_v1',protocol_id='nsr-pair-unit',scope='dev_engineering_smoke',
        worker_spec=str(spec),worker_python='fake',worker_timeout=10,prefix_actions=[],
        actions={'baseline':'a'*64,'intervention':'b'*64},window=1,followup_seed=2,actor_robot='g1')
    calls=[]
    class Worker:
        def __init__(self,python,spec,**kwargs):
            self.output=Path(spec['kwargs']['output']);self.output.mkdir(parents=True)
            self.obs_space={'reward':SimpleNamespace(dtype=np.dtype('f4'),shape=()),'is_last':SimpleNamespace(dtype=np.dtype('bool'),shape=())}
            self.worker_info={'nsr_directory':str(self.output),'episode_seed':7};calls.append(self)
        def step(self,action):
            if not action['reset']:
                (self.output/'segment_rewards.jsonl').write_text(json.dumps({'raw':{'task_completion':False}})+'\n')
            return {'reward':np.float32(0),'is_last':np.bool_(False)}
        def close(self): self.closed=True
    monkeypatch.setattr(module,'select_identity',lambda *args:0)
    monkeypatch.setattr(module,'control_signature',lambda directory,*args:{'g1':str(directory),'go2':'HOLD'})
    monkeypatch.setattr(module,'read_record',lambda *args:tensorize_frame(frame()[0],entity_capacity=128,robot_capacity=3))
    # No fabricated matchable teammate evidence: keep case with unavailable result.
    monkeypatch.setattr(module,'condition_rows',lambda *args:{})
    result=module.run_pair(config,tmp_path/'result',worker_factory=Worker)
    assert len(calls)==2 and all(w.closed for w in calls)
    assert result['status']=='unavailable_no_matched_teammate_conditions'
    assert all(r['physical_execution'] and r['steps']==1 for r in result['arms'].values())


def test_fair_evaluation_dispatches_real_policy_entry_and_shared_budget(tmp_path,monkeypatch):
    import c3_nsr_experiments as module
    monkeypatch.setattr(module,'verify_fair_runs',lambda runs:{'parameter_counts':{}})
    config=dict(schema='c3_nsr_fair_evaluation_v1',learner_python='python',runs={m:m for m in module.MODES},
        experiment_manifests={m:m+'.json' for m in module.MODES},evaluation_args=[
            '--dataset','same','--worker-spec','same.json','--worker-python','habitat','--upstream','dreamer',
            '--episodes','2','--max-segments','64','--action-selection','greedy','--policy-platform','cpu'])
    result=module.fair_evaluation_commands(config,tmp_path)
    for mode,command in result['commands'].items():
        assert command[1].endswith('evaluate_c3_policy.py')
        assert command[command.index('--run')+1]==mode
        assert command[command.index('--max-segments')+1]=='64'
    config['evaluation_args']+=['--method','priority']
    with pytest.raises(ValueError,match='overrides'):module.fair_evaluation_commands(config,tmp_path)
