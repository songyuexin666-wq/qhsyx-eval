"""Check the experiment contract against the actual launcher and CLI parser."""
from dataclasses import replace
from pathlib import Path
import sys

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from bc2_dev import FROZEN, REFERENCE, compare, verify_reference
from formal_protocol import file_sha256
from policy_adapter import ExperimentRequest, build_plan
from study import read, write_once


def test_bc2_reference_and_train_cli(tmp_path):
    from train_c3_dreamerv3_official import argument_parser
    teacher = tmp_path/'teacher'
    teacher.mkdir()
    spec, pool, ev = [tmp_path/name for name in ('train.json','pool.json','eval.json')]
    paths = [spec,pool,ev,teacher/'manifest.json']
    for path in paths:
        write_once(path,{})
    (tmp_path/'validated.sha256').write_text(''.join(f'{file_sha256(p)}  {p}\n' for p in paths))
    req = ExperimentRequest(method='lift_nsr', teacher=teacher, teacher_pool=pool,worker_spec=spec,
                            full_config=BASE/'c2_dev.json',dev_decoder_units=128,dev_bc_arm='annealed')
    old = build_plan(req,BASE.parent,git_sha=REFERENCE)
    write_once(tmp_path/'run_manifest.json',old.manifest())
    h3 = dict(train=str(tmp_path),train_sha=REFERENCE,eval_sha=REFERENCE,seed=req.seed,
              frozen_sha256=FROZEN,cups_id='cup',checkpoint_agent_sha256='model',eval_horizon=3)
    write_once(tmp_path/'paired.json',dict(scope='dev_smoke',h3=h3,h0=dict(h3,eval_horizon=0)))
    req = replace(req,full_config=BASE/'c2_dev_bc2.json')
    assert read(req.full_config)==dict(read(BASE/'c2_dev.json'),partial_bc=False,receipt_bc=False)
    train = build_plan(req,BASE.parent,git_sha='new')
    verify_reference(tmp_path,train,FROZEN,ev,'cup')
    args = argument_parser().parse_args(train.command[3:])
    assert not args.teacher_bc_receipts and not args.teacher_bc_partial and not args.teacher_bc_guarded
    guarded = build_plan(replace(req,full_config=BASE/'c2_dev_bc2_guarded.json'),BASE.parent,git_sha='new')
    verify_reference(tmp_path,guarded,FROZEN,ev,'cup')
    assert argument_parser().parse_args(guarded.command[3:]).teacher_bc_guarded
    assert args.teacher_bc_filter_enabled and args.teacher_bc_soft_targets
    assert args.teacher_bc_filter_warmup_updates==args.opt_warmup==5
    assert args.teacher_bc_interaction_weight==4 and args.teacher_bc_anneal_updates==20
    assert args.nsr_kb_enabled and args.plan_risk_weight==.25 and args.steps==2000
    changed = replace(train,command=train.command+('--plan-risk-weight','1'))
    with pytest.raises(ValueError,match='训练命令'):
        verify_reference(tmp_path,changed,FROZEN,ev,'cup')
    pool.write_text('changed')
    with pytest.raises(ValueError,match='输入'):
        verify_reference(tmp_path,train,FROZEN,ev,'cup')


def test_bc2_per_episode_comparison():
    def experiment(label, wins):
        info = dict(train=label,seed=1,cups_id='cup',frozen_sha256=FROZEN,
                    overall=dict(task_complete=len(wins)/10), teacher={},policy_p95_ms=22,
                    learning_health=dict(active_teacher={}))
        return dict(h3=dict(info,eval_horizon=3),h0=dict(info,eval_horizon=0),
                    interaction_stages={'0':{},'3':{}},
                    pairs=[dict(scene_id='s',variant_id=None,episode_seed=i,
                                initial_observation_sha256=str(i),h3=i in wins,h0=i in wins)
                           for i in range(10)])
    old,new = experiment('old',{0}),experiment('new',{1,2})
    row = compare(old,new)['h3']
    assert row['gained']==[2,3] and row['lost']==[1] and row['delta']['task_complete']==.1
    new['pairs'][2]['initial_observation_sha256']='other'
    with pytest.raises(ValueError,match='初态'):
        compare(old,new)


def test_success_steps_and_timeout_share():
    from c2_ready import decision_budget
    wins=[dict(steps=4,task_complete=True)]*4
    failed=[dict(steps=64,task_complete=False,failure_reason='episode_horizon')]*6
    stats=decision_budget(wins+failed)
    assert stats['timeout_episodes']==6 and stats['success']['mean_steps']==4
    assert stats['failure']['decision_share']==.96
    assert decision_budget(failed)['success']['mean_steps'] is None


def test_fixed_risk_recheck_rejects_unpaired_starts(tmp_path,monkeypatch):
    import bc2_review as review
    train=tmp_path/'train'
    agent=train/'ckpt'/'id'/'agent.pkl'
    agent.parent.mkdir(parents=True)
    agent.write_bytes(b'model')
    digest=file_sha256(agent)
    for key in ('DEV_EVAL_SPEC','DEV_DATA','DEV_TRAIN_SPEC'):
        monkeypatch.setenv(key,str(tmp_path))
    monkeypatch.setenv('CUPS_ID','cup')
    monkeypatch.setattr(review,'check_dev',lambda *a:FROZEN)
    monkeypatch.setattr(review,'final_agent',lambda *a:agent)
    monkeypatch.setattr(review,'build_plan',lambda req,repo:build_plan(
        replace(req,output_root=tmp_path),repo,git_sha='new'))
    rows=[dict(scene_id='room',variant_id='cup',episode_seed=i,initial_observation_sha256=str(i),
               task_complete=False,steps=64,collision_count=10,return_=-1,coverage_fraction=.9,
               interaction_stages=dict(selected={})) for i in range(10)]
    pair=dict(scope='dev_smoke',pairs=rows,h3=dict(train=str(train),evaluation=str(tmp_path),
              eval_sha='new',seed=20261208,cups_id='cup',frozen_sha256=FROZEN,
              eval_horizon=3,checkpoint_agent_sha256=digest))
    report=dict(frozen_sha256=FROZEN,checkpoint_agent_sha256=digest,policy_platform='cuda',
                discount_gamma=.99,code_commit='new',policy_impl_sha256='test',episodes=rows,
                episode_count=10,action_selection='greedy',evaluation_config=dict(
                    dev_settings=dict(plan_horizon=3,rerank_enabled=True,plan_tau=.5)))
    source=tmp_path/'paired.json'
    write_once(source,pair)
    (tmp_path/'evaluation').mkdir()
    write_once(tmp_path/'evaluation/report.json',report)
    def receipt(directory):
        write_once(directory/'run_manifest.json',dict(method='lift_nsr'))
        write_once(directory/'evaluation_receipt.json',dict(
            manifest_sha256=file_sha256(directory/'run_manifest.json'),
            report_sha256=file_sha256(directory/'evaluation/report.json')))
    receipt(tmp_path)
    def run(plan):
        assert plan.command[-2:]==('--dev-final-risk','bounded')
        assert plan.request.stage=='eval' and plan.request.checkpoint==agent
        report['evaluation_config']['dev_settings']['final_risk_mode']='bounded'
        (plan.run_dir/'evaluation').mkdir(parents=True)
        write_once(plan.run_dir/'evaluation/report.json',report)
        receipt(plan.run_dir)
        return 0
    monkeypatch.setattr(review,'run',run)
    review.risk(source,tmp_path/'result.json')
    assert len(read(tmp_path/'result.json')['changes'])==10
    review.risk(source,tmp_path/'result.json')
    source.write_text(source.read_text()+' ')
    with pytest.raises(ValueError,match='输入配对'):
        review.risk(source,tmp_path/'result.json')
    report['episodes'][0]['episode_seed']=42
    with pytest.raises(ValueError,match='初态'):
        review.validate_arm(report,read(source),'bounded')
