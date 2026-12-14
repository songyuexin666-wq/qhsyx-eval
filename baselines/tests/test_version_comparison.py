from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_dev_versions import compare
from run_yuexin_experiment import check_teacher_arrays
from study import write_once
from formal_protocol import file_sha256


def fixture(root, commit, won, seed=3, teacher='one'):
    train, evaluation = root/'train', root/'eval'
    agent = train/'ckpt'/'id'/'agent.pkl'
    agent.parent.mkdir(parents=True)
    (agent.parent/'done').touch()
    (train/'ckpt/latest').write_text('id')
    agent.write_text(commit)
    (evaluation/'evaluation').mkdir(parents=True)
    common = dict(phase='smoke',suite='dev',method='lift_nsr',git_sha=commit)
    write_once(train/'run_manifest.json',dict(common,command=['python','-u','train.py','--logdir',str(train)],
        request=dict(stage='train',seed=seed,steps=2000)))
    write_once(train/'lineage.json',dict(source_datasets=[dict(manifest_sha256=teacher)]))
    write_once(train/'worker_spec.json',dict(scene='same'))
    write_once(train/'result.json',dict(steps=2000,new_steps=2000,updates=30,new_updates=30,trained=True,
               qualification='habitat_observed_exploration',learner_devices=['gpu']))
    write_once(evaluation/'run_manifest.json',dict(common,request=dict(stage='eval',checkpoint=str(agent),seed=seed)))
    report=evaluation/'evaluation/report.json'
    row=dict(scene_id='s',variant_id='cups',episode_seed=7,initial_observation_sha256='same',
             task_complete=won,collision_count=1,return_=2,stage_latency=[
                 dict(includes_lazy_compile=True,policy_ms=999),dict(includes_lazy_compile=False,policy_ms=3)])
    write_once(report,dict(action_selection='greedy',code_commit=commit,checkpoint_agent_sha256=file_sha256(agent),
        episodes=[row],episode_count=1,policy_platform='cuda',discount_gamma=.997,frozen_sha256='dev',evaluation_config={}))
    write_once(evaluation/'evaluation_receipt.json',dict(manifest_sha256=file_sha256(evaluation/'run_manifest.json'),
                                                        report_sha256=file_sha256(report)))
    return evaluation


def test_dev_cross_commit_diff_and_drift(tmp_path):
    base=fixture(tmp_path/'a','a',False)
    candidate=fixture(tmp_path/'b','b',True)
    result=compare(base,candidate,'cups')
    assert result['candidate_minus_baseline']['cups_completion']==1
    assert result['candidate']['metrics']['policy_p95_ms']==3
    for field,kwargs in [('seed',dict(seed=5)),('teachers',dict(teacher='other'))]:
        with pytest.raises(ValueError,match=field):
            compare(base,fixture(tmp_path/field,'c',True,**kwargs),'cups')
    (candidate/'evaluation/report.json').write_text('{}')
    with pytest.raises(ValueError,match='SHA-256'):
        compare(base,candidate,'cups')


@pytest.mark.parametrize('plan,valid,last', [(-1,True,False),(1,True,False),(0,False,False),(0,True,True)])
def test_teacher_preflight_rejects_invalid_targets(tmp_path,plan,valid,last):
    path=tmp_path/'test.npz'
    np.savez(path,plan=np.array([plan,0],np.int32),obs__candidate_valid=[[valid],[False]],obs__is_last=[last,True])
    with pytest.raises(ValueError,match='槽位'):
        check_teacher_arrays(tmp_path,dict(episodes=[dict(file=path.name,sha256=file_sha256(path))]),False)
