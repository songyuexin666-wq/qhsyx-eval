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


@pytest.mark.parametrize("arm", ["none", "sample", "hard", "soft", "filtered", "annealed"])
def test_teacher_matrix_passes_actual_runner_controls(tmp_path, arm):
    from train_c3_dreamerv3_official import argument_parser, resolve_teacher_controls
    from c3_semantic_teacher import SEMANTIC_TEACHER_SCHEMA
    teacher = {} if arm == "none" else dict(teacher=tmp_path, teacher_pool=tmp_path/"pool.json")
    req = ExperimentRequest(method="lift_nsr", full_config=BASE/"c2_dev.json",
                            dev_bc_arm=arm, **teacher)
    plan = build_plan(req, BASE.parent, git_sha="test")
    args = argument_parser().parse_args(plan.command[3:])
    controls = resolve_teacher_controls(args.teacher_sampling_enabled, args.teacher_bc_scale,
        args.min_teacher_rows_per_update, args.teacher_sample_fraction, actor_type=args.actor_type,
        semantic_teacher_schema=SEMANTIC_TEACHER_SCHEMA if args.semantic_teacher_train_pool else "")
    assert controls["sampling_enabled"] == (arm != "none")
    assert controls["bc_enabled"] == (arm not in ("none", "sample"))
    assert args.teacher_bc_soft_targets == (arm in ("soft", "filtered", "annealed"))
    assert args.teacher_bc_filter_enabled == (arm in ("filtered", "annealed"))
    assert args.teacher_bc_anneal_updates == (20 if arm == "annealed" else 0)
    assert args.replay_compression == "zlib1" and args.replay_size == 100000
    assert args.nsr_kb_enabled and args.nsr_plan_horizon == 3
    assert args.nsr_recover_uncertain and args.teacher_bc_receipts == (arm in ("filtered","annealed"))
    with pytest.raises(ValueError):
        build_plan(replace(req, phase="formal"), BASE.parent, git_sha="test")


def test_teacher_check_rejects_missing_kb_or_changed_file(tmp_path):
    import numpy as np
    from run_yuexin_experiment import check_teacher_arrays, file_sha256
    path = tmp_path/"ep.npz"
    np.savez(path, plan=np.array([0,0],np.int32), obs__candidate_valid=[[True],[False]],
             obs__is_last=[False,True])
    manifest = dict(episodes=[dict(file=path.name, sha256=file_sha256(path))])
    check_teacher_arrays(tmp_path, manifest, False)
    with pytest.raises(ValueError, match="KB"):
        check_teacher_arrays(tmp_path, manifest, True)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验"):
        check_teacher_arrays(tmp_path, manifest, False)


def test_single_train_eval_bound_to_final_agent(tmp_path):
    from c2_ready import final_agent, summarize, check_dev
    import json
    path = tmp_path/'ckpt'/'a'
    path.mkdir(parents=True)
    (path.parent/'latest').write_text('a')
    (path/'agent.pkl').touch()
    audit = dict(active_teacher_rows=5, last_effective_scale=0)
    result = dict(trained=True,new_steps=2000,new_updates=30,teacher_bc=dict(semantic_audit=audit))
    write_once(tmp_path/'result.json',result)
    with pytest.raises(ValueError):
        final_agent(tmp_path,2000)
    (path/'done').touch()
    assert final_agent(tmp_path,2000) == path/'agent.pkl'
    audit['active_teacher_rows']=0
    (tmp_path/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):
        final_agent(tmp_path,2000)
    rows = [dict(scene_id=str(i%5),variant_id='cups' if i<2 else 'other',task_complete=i==0,
                 collision_count=0,return_=1,coverage_fraction=.9) for i in range(10)]
    metrics = summarize(dict(episodes=rows,episode_count=10),'cups')
    assert metrics['scenes']==5 and metrics['cups']['task_complete']==.5
    write_once(tmp_path/'manifest.json',dict(nsr_derivation={'parent':'sealed'}))
    with pytest.raises(ValueError):
        check_dev(tmp_path,tmp_path/'unused','cups')


def test_one_dev_run_reuses_checkpoint_without_retraining(tmp_path, monkeypatch):
    import c2_ready as ready
    from dataclasses import replace
    from formal_protocol import file_sha256
    for name in ('DEV_TRAIN_SPEC','DEV_EVAL_SPEC','DEV_DATA','DEV_KB_TEACHER','TRAIN_POOL'):
        monkeypatch.setenv(name,str(tmp_path/name))
    monkeypatch.setenv('CUPS_ID','cups')
    monkeypatch.setattr(ready,'check_dev',lambda *args:'dev')
    original = ready.build_plan
    def plan(req, root):
        actual = original(replace(req, output_root=tmp_path),root)
        return replace(actual,run_dir=tmp_path/(req.stage+str(len(calls))))
    calls = []
    monkeypatch.setattr(ready,'build_plan',plan)
    def simulate(plan):
        calls.append(plan.request.stage)
        directory = plan.run_dir
        directory.mkdir()
        write_once(directory/'run_manifest.json', plan.manifest())
        if plan.request.stage == 'train':
            assert plan.request.dev_bc_arm == 'annealed'
            path = directory/'ckpt'/'id'
            path.mkdir(parents=True)
            (path/'agent.pkl').write_bytes(b'agent')
            (path/'done').touch()
            (path.parent/'latest').write_text('id')
            write_once(directory/'capacity.json',dict(decoder=100))
            write_once(directory/'result.json',dict(trained=True,new_steps=2000,new_updates=30,
                teacher_bc=dict(semantic_audit=dict(active_teacher_rows=4,last_effective_scale=0))))
        else:
            assert plan.request.dev_horizon == 3 and plan.request.teacher is None
            (directory/'evaluation').mkdir()
            row = dict(scene_id='a',variant_id='cups',task_complete=True,collision_count=0,return_=1,
                coverage_fraction=.9,stage_latency=[dict(includes_lazy_compile=True,policy_ms=999),
                                                    dict(includes_lazy_compile=False,policy_ms=5)])
            write_once(directory/'evaluation/report.json',dict(episodes=[row]*10,episode_count=10,
                frozen_sha256='dev',checkpoint_agent_sha256=file_sha256(plan.request.checkpoint)))
        return 0
    monkeypatch.setattr(ready,'run',simulate)
    monkeypatch.setattr(sys,'argv',['c2_ready','run'])
    ready.main()
    assert ready.read(tmp_path/'eval1/dev_summary.json')['policy_p95_ms']==5
    monkeypatch.setattr(sys,'argv',['c2_ready','run','--trained-run',str(tmp_path/'train0')])
    ready.main()
    assert calls == ['train','eval','eval']


def test_health_detects_degenerate_training_and_preserves_missing(tmp_path):
    import json
    from c2_ready import learning_health
    path=tmp_path/'training_metrics.jsonl'
    path.write_text('{}\n')
    assert learning_health(tmp_path)['status']=='unavailable'
    old={'loss/policy':0, 'imag/nsr_fallback_hold':1, 'bc/effective_scale':.03, 'bc/accuracy':0.}
    path.write_text('{}\n'+json.dumps(old)+'\n')
    audit=learning_health(tmp_path)
    assert audit['measured_updates']==1
    assert {'all_hold','zero_policy_signal','incomplete_diagnostics'}<=set(audit['warnings'])
    old.update({'imag/nsr_abs_policy':.02,'imag/nsr_fallback_hold':0.,'imag/nsr_strict_empty':1.,
                'bc/confirmed_interactions':1})
    path.write_text(json.dumps(old))
    health=learning_health(tmp_path)
    assert 'zero_policy_signal' not in health['warnings']
    assert 'no_nonhold_passed_absolute_threshold' in health['warnings']


def test_receipt_coverage_counts_selected_skills_only(tmp_path):
    import numpy as np
    from run_yuexin_experiment import check_teacher_arrays, file_sha256
    path=tmp_path/'ep.npz'
    np.savez(path,plan=np.array([0,1,0],np.int32),obs__candidate_valid=np.ones((3,2),bool),
        obs__is_last=[False,False,True],obs__kb_reliability=[0],obs__kb_reliability_valid=[True],
        obs__nsr_candidate_skill=np.array([[[7,3,3],[5,3,3]]]*3),
        extra__nsr_execution_mask=[True,True,False],extra__nsr_execution_label=np.array([1,0,0],np.float32))
    audit=check_teacher_arrays(tmp_path,dict(episodes=[dict(file=path.name,sha256=file_sha256(path))]),True)
    assert audit['OPEN']==dict(available=2,selected=1,joint_success=1,joint_failure=0,joint_unknown=0)
    assert audit['PICK']==dict(available=2,selected=1,joint_success=0,joint_failure=1,joint_unknown=0)


def test_teacher_excludes_padding_terminal_and_unknown(tmp_path):
    import numpy as np
    from run_yuexin_experiment import check_teacher_arrays, file_sha256
    path=tmp_path/'ep.npz'
    np.savez(path,plan=np.array([0,0],np.int32),obs__candidate_valid=np.array([[1,0],[1,1]],bool),
        obs__is_last=[False,True],obs__kb_reliability=[0],obs__kb_reliability_valid=[True],
        obs__nsr_candidate_skill=np.array([[[5,5,3],[6,3,3]],[[6,3,3],[6,3,3]]]),
        extra__nsr_execution_mask=[False,False],extra__nsr_execution_label=np.array([1,0],np.float32))
    audit=check_teacher_arrays(tmp_path,dict(episodes=[dict(file=path.name,sha256=file_sha256(path))]),True)
    assert audit['PICK']==dict(available=1,selected=1,joint_success=0,joint_failure=0,joint_unknown=1)
    assert not any(audit['PLACE'].values())


def test_interaction_teacher_uses_delivered_menu_only():
    import numpy as np
    from collect_c3_semantic_teacher import choose_interaction_plan
    from graph_scorer.c3.planning.candidate_semantics import SKILLS, SEMANTIC_FIELDS, ROUTE_FIELDS
    rows = [('OPEN','ASSIGN_FRONTIER'), ('OPEN','HOLD'), ('PICK','HOLD'),
            ('CLOSE','HOLD'), ('ASSIGN_FRONTIER','HOLD')]
    tensor = np.zeros((len(rows),3,len(SEMANTIC_FIELDS)),np.float32)
    for i, row in enumerate(rows):
        for r, name in enumerate((*row,'HOLD')):
            tensor[i,r,SKILLS.index(name)] = 1
    tensor[2,0,SEMANTIC_FIELDS.index('task_bound')] = 1
    valid = np.ones(len(rows),bool)
    routes = np.zeros((len(rows),3,len(ROUTE_FIELDS)), np.float32)
    known = np.zeros_like(routes, bool)
    obs = dict(candidate_semantics=tensor, candidate_valid=valid,
               candidate_route_summary=routes, candidate_route_known=known)
    routes[2,0,ROUTE_FIELDS.index('stalled')] = 1
    assert choose_interaction_plan(obs, 1, 42) == 2
    known[2,0,ROUTE_FIELDS.index('stalled')] = True
    assert choose_interaction_plan(obs, 1, 42) == 1
    valid[2] = False
    assert choose_interaction_plan(obs, 1, 42) == 1
    valid[:2] = False
    assert choose_interaction_plan(obs, 1, 42) == 4
    valid[:] = False
    with pytest.raises(ValueError,match='empty menu'):
        choose_interaction_plan(obs, 1, 42)


def test_teacher_receipt_audit_keeps_teammate_failure(tmp_path):
    import json
    from c2_ready import interaction_receipts
    from graph_scorer.c3.planning.canonical import sha256_hex
    path=tmp_path/'habitat/worker/nsr_native_receipts.jsonl'
    path.parent.mkdir(parents=True)
    rows=[]
    for robot,skill,reason in [('G1','OPEN',''),('R2','ASSIGN_STATIC','stalled')]:
        row=dict(episode_id='a',before_step=4,plan_id='b',robot_id=robot,skill=skill,
                 status='failed' if reason else 'completed',failure_reason=reason,collision_count=0)
        rows.append(json.dumps(dict(row,receipt_sha256=sha256_hex(row))))
    path.write_text('\n'.join(rows))
    result=interaction_receipts(tmp_path,[dict(episode_id='a')])
    assert len(result)==1 and [r['status'] for r in result[0]['controls']]==['completed','failed']
    path.write_text(rows[0].replace('completed','failed'))
    with pytest.raises(ValueError,match='摘要'):
        interaction_receipts(tmp_path,[dict(episode_id='a')])


def test_training_teacher_variant_coverage_uses_round_robin():
    from collect_c3_semantic_teacher import variant_coverage_budget
    scenes=[{},dict(task_variants=[1,2,3]),{}]
    assert variant_coverage_budget(scenes)==8


def test_collection_respects_train_declarations_and_dev_exclusions(tmp_path,monkeypatch):
    from argparse import Namespace
    import c2_ready
    import c3_semantic_teacher as teacher
    import collect_c3_semantic_teacher as collector
    scene='s'
    find, grab='s:explore_and_find_cup','s:pick_place_cup'
    variants=[dict(variant_id=k) for k in (find,grab)]
    spec=tmp_path/'spec.json'
    write_once(spec,dict(worker_scenes=[dict(scene_id=scene,task_variants=variants)]))
    env=dict(DEV_TRAIN_SPEC=str(spec),DEV_DATA=str(tmp_path))
    dev=tmp_path/'manifest.json'
    write_once(dev,dict(episodes=[dict(scene_id='dev')]))
    args=Namespace(action='teacher-collect',output=tmp_path/'new')
    for index, ids in enumerate(([find],[find,grab])):
        pool=tmp_path/f'pool{index}.json'
        write_once(pool,dict(schema=teacher.POOL_SCHEMA,split='train',source_id='test',
            observation_contract=teacher.OBSERVATION_CONTRACT, scenes=[dict(scene_id=scene,variant_ids=ids)]))
        env['TRAIN_POOL']=str(pool)
        if not index:
            with pytest.raises(ValueError,match='无已声明'):
                c2_ready.teacher_data(args,env)
    def capture(config):
        assert config.cover_declared_variants and config.interaction_focused
        assert config.max_segments==64 and config.output==args.output
        raise RuntimeError('collector reached')
    monkeypatch.setattr(collector,'collect',capture)
    with pytest.raises(RuntimeError,match='collector reached'):
        c2_ready.teacher_data(args,env)
    dev.write_text('{"episodes":[{"scene_id":"s"}]}')
    with pytest.raises(ValueError,match='场景重叠'):
        c2_ready.teacher_data(args,env)
