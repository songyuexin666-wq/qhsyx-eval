from dataclasses import replace
from pathlib import Path
import sys
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from c2_dev_report import pareto, cups, decoder
from policy_adapter import build_plan, ExperimentRequest
from study import write_once


def test_c2_dev_cli_reaches_trainer_and_eval(tmp_path):
    from train_c3_dreamerv3_official import argument_parser
    config=tmp_path/'dev.json'
    write_once(config,dict(kb=True,critic=True,filter_bc=True,soft_targets=True,anneal_updates=20,
                           graph_rank=32,tau=.35,lambda_res=.4,failure_gain=2.,risk_weight=.5,horizon=3))
    req=ExperimentRequest(method='lift_nsr',full_config=config,teacher=tmp_path,teacher_pool=config,
                          dev_profile=True,dev_decoder_units=128)
    run=build_plan(req,BASE.parent,git_sha='test')
    args=argument_parser().parse_args(run.command[3:])
    assert args.teacher_bc_soft_targets and args.teacher_bc_filter_enabled
    assert args.plan_tau==.35 and args.graph_decoder_rank==32 and args.nsr_lambda_res==.4
    assert args.failure_gain==2 and args.plan_risk_weight==.5 and args.profile_updates
    with pytest.raises(ValueError):
        build_plan(replace(req,phase='formal'),BASE.parent,git_sha='test')
    req=ExperimentRequest(method='lift_nsr',stage='eval',eval_spec=config,
                          checkpoint=tmp_path/'ckpt/id/agent.pkl',dev_horizon=0)
    cmd=build_plan(req,BASE.parent,git_sha='test').command
    assert cmd[cmd.index('--dev-plan-horizon')+1]=='0'


def test_matched_latency_excludes_compilation_and_rejects_drift():
    def example(h):
        return dict(training_seed=1,frozen_sha256='dev',action_selection='greedy',discount_gamma=.997,
            evaluation_config=dict(max_segments=32,dev_settings=dict(plan_horizon=h,rerank_enabled=h>0)),
            checkpoint_agent_sha256='one',policy_platform='cuda',code_commit='test',
            episodes=[dict(scene_id='s',variant_id='cups',episode_seed=1,initial_observation_sha256='same',
                task_complete=h>0,return_=h,collision_count=1,stage_latency=[
                    dict(policy_ms=1000 if i==0 else 2+5*h,includes_lazy_compile=i==0) for i in range(21)])])
    reports=[example(h) for h in (0,1,3,5)]
    result=pareto(reports)['horizons']
    assert result[3]['delta_p95_ms']==15 and result[3]['below_20ms']
    assert not result[5]['below_20ms']
    assert cups(reports[:2],['cups'])['delta_completion']==1
    reports[1]['episodes'][0]['episode_seed']=2
    with pytest.raises(ValueError):
        pareto(reports)


def test_decoder_rejects_fake_speedup(tmp_path):
    write_once(tmp_path/'run_manifest.json',dict(phase='smoke',suite='dev',git_sha='test',command=[]))
    write_once(tmp_path/'result.json',dict(trained=True,updates=22,steps=2000,learner_devices=[dict(platform='cpu')]))
    write_once(tmp_path/'capacity.json',dict(decoder=42))
    with pytest.raises(ValueError,match='GPU'):
        decoder([tmp_path,tmp_path])
