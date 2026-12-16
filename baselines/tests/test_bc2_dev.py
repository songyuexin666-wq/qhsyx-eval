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
    assert not args.teacher_bc_receipts and not args.teacher_bc_partial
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
