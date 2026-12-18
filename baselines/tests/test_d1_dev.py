import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import d1_dev as d


@pytest.mark.parametrize('steps,updates,opt,anneal,gate',[(10000,280,22,140,70),(20000,593,47,297,148)])
def test_d1_real_parser_and_schedule(tmp_path,steps,updates,opt,anneal,gate):
    from train_c3_dreamerv3_official import TrainRatioScheduler,argument_parser
    scheduler=TrainRatioScheduler(8,256)
    assert sum(scheduler.step() for _ in range(1024,steps+1))==updates
    budget=d.schedule(steps)
    root=d.repo_root()
    cfg=tmp_path/'config.json'
    d.write_once(cfg,d.config_for(root,budget))
    for name in (d.FULL,d.GRAPH):
        req=d.ExperimentRequest(method=name,steps=steps,**(dict(teacher=tmp_path,teacher_pool=tmp_path,
            full_config=cfg,dev_decoder_units=128,dev_bc_arm='annealed') if name==d.FULL else {}))
        cmd=d.train_plan(req,root,budget).command
        assert '--frozen-holdout' not in cmd
        a=argument_parser().parse_args(cmd[3:])
        assert a.compute_dtype=='float32' and a.opt_warmup==opt
        if name==d.FULL:
            assert a.nsr_policy_transition and a.teacher_bc_guarded and a.nsr_plan_horizon==3
            assert (a.teacher_bc_anneal_updates,a.teacher_bc_filter_warmup_updates)==(anneal,gate)
            assert (a.teacher_bc_interaction_weight,a.teacher_bc_scale)==(12,.4)
        else:
            assert not a.nsr_enabled and not a.teacher_sampling_enabled
    with pytest.raises(ValueError): d.schedule(10001)


def test_d1_health_and_future(tmp_path):
    metrics=tmp_path/'training_metrics.jsonl'
    row={'step':1055,'updates':1,'loss/policy':.002,'ent/plan':1.3,'imag/nsr_fallback_hold':0,
         'bc/effective_scale':.4,'bc/teacher_count':10,'bc/confirmed_interactions':1,'bc/interaction_kept':2}
    metrics.write_text(json.dumps(row)+'\n{"partial":')
    assert d.health(tmp_path)['active_interaction_fraction']==.2
    row['loss/policy']=0
    metrics.write_text(json.dumps(row)+'\n')
    assert 'zero_policy_update' in d.health(tmp_path)['warnings']
    row['loss/policy']=float('nan')
    metrics.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError): d.health(tmp_path)
    path=tmp_path/'actions.jsonl'
    future=[dict(step=i,hold=i==1,nonhold_available=True,before_prior_prefers_nonhold=True) for i in (1,2)]
    record=dict(plan_slot=4,candidate_audit=dict(interaction_stages={},rerank=[dict(slot=2),dict(slot=4,future=future)]))
    path.write_text(json.dumps(record)+'\n')
    result=d.future_audit(path)
    assert result['counts']['1']['prior_reversal_to_hold']==result['counts']['2']['nonhold']==1
    record['plan_slot']=2
    path.write_text(json.dumps(record)+'\n')
    with pytest.raises(ValueError): d.future_audit(path)


def test_d1_eval_resume_and_compare(tmp_path,monkeypatch):
    root=d.repo_root()
    steps=10000
    budget=d.schedule(steps)
    cfg=tmp_path/'config.json'
    d.write_once(cfg,d.config_for(root,budget))
    agent=tmp_path/'train/ckpt/id/agent.pkl'
    agent.parent.mkdir(parents=True)
    agent.write_bytes(b'checkpoint')
    (tmp_path/'spec').write_text('{}')
    expected=[(str(i%5),'cup' if i==0 else None,i) for i in range(10)]
    calls=[]
    def fake(ev):
        req=ev.request
        directory=ev.run_dir
        (directory/'evaluation').mkdir(parents=True)
        h=req.dev_horizon
        calls.append(h)
        config=dict(max_segments=64,method='actor',action_selection='greedy',
                    worker_spec_sha256=d.file_sha256(tmp_path/'spec'))
        if h is not None: config.update(dev_settings=dict(plan_horizon=h,rerank_enabled=bool(h),plan_tau=.5))
        rows=[dict(index=i,scene_id=s,variant_id=v,episode_seed=i,initial_observation_sha256=str(i),
                   task_complete=bool(h),return_=1.,collision_count=2,steps=1,coverage_fraction=.9,
                   stage_latency=[dict(policy_ms=15,includes_lazy_compile=False)]) for s,v,i in expected]
        report=dict(evaluation_config=config,episodes=rows,episode_count=10,policy_platform='cuda',
                    action_selection='greedy',discount_gamma=.997,frozen_sha256=d.FROZEN,
                    checkpoint_agent_sha256=d.file_sha256(agent),code_commit=ev.git_sha,checkpoint_id='id')
        path=directory/'evaluation/report.json'
        d.write_once(path,report)
        d.write_once(directory/'run_manifest.json',dict(ev.manifest(),manifest_sha256=ev.manifest_sha256()))
        receipt=dict(report_sha256=d.file_sha256(path),manifest_sha256=d.file_sha256(directory/'run_manifest.json'))
        if h==3:
            trace=dict(plan_slot=1,candidate_audit=dict(interaction_stages=dict(fallback=['decisions'])))
            (directory/'evaluation/actions.jsonl').write_text(''.join(json.dumps(dict(trace,index=i,decision_step=1))+'\n' for i in range(10)))
            receipt['actions_sha256']=d.file_sha256(directory/'evaluation/actions.jsonl')
        d.write_once(directory/'evaluation_receipt.json',receipt)
        return 0
    monkeypatch.setattr(d,'run',fake)
    results={}
    for name in (d.FULL,d.GRAPH):
        req=d.ExperimentRequest(method=name,steps=steps,output_root=tmp_path/name,
            **(dict(teacher=tmp_path,teacher_pool=tmp_path,full_config=cfg,
                dev_decoder_units=128,dev_bc_arm='annealed') if name==d.FULL else {}))
        plan=d.train_plan(req,root,budget)
        for h in ([3,0,3] if name==d.FULL else [None]):
            results[h]=d.evaluate(plan,agent,tmp_path/'spec','cup',expected,h,tmp_path)
        if name==d.FULL:
            path=Path(results[3][0]['evaluation'])/'evaluation/actions.jsonl'
            path.write_text(path.read_text()+' ')
            with pytest.raises(ValueError,match='SHA-256'):
                d.evaluate(plan,agent,tmp_path/'spec','cup',expected,3,tmp_path)
    assert calls==[3,0,None]
    pair=d.paired_report({h:results[h] for h in [3,0]})
    assert pair['h3_only']==10
    assert d.comparison(pair['h3'],results[None][0])['overall']['task_complete']==1
    results[None][0]['pairs'][0]['episode_seed']=99
    with pytest.raises(ValueError): d.comparison(pair['h3'],results[None][0])


def test_stress_clauses_nested_and_inference_only():
    import numpy as np
    from c3_nsr_stress import missing_rules,policy_inputs,RULE_CLAUSES
    assert len(RULE_CLAUSES)==24
    assert missing_rules(7,12)[:8]==missing_rules(7,8)
    p=dict(schema='c3_nsr_stress_v1',protocol_id='nsr-stress-unit',scope='dev_engineering_smoke',
        scene_sha256='a'*64,target_id='door',skill='OPEN',robot_id='g1',seed=7,
        failure_probability=1.,window=1,alternatives=[],rule_mask=missing_rules(7,8),
        arms=['static_rules','dynamic_kb','kb_residual'])
    x={'nsr_entity_feasibility'+k:np.ones((1,3,10,3),bool)
       for k in ('','_known','_applicable','_applicability_known')}
    a='nsr_entity_feasibility_applicable'
    new=policy_inputs(x,p,'dynamic_kb')
    assert x[a].all() and (~new[a]).sum()==3*8
    assert new[a][:,:,2:4].all()
    with pytest.raises(ValueError):
        policy_inputs(x,dict(p,rule_mask=p['rule_mask'][::-1]),'dynamic_kb')


def test_freeze_before_training_or_dataset_access(monkeypatch):
    from types import SimpleNamespace
    from study import require_long_study
    import study
    require_long_study({'budgets':[2000,5000,10000]})
    with pytest.raises(ValueError): require_long_study({'budgets':[2000,4000]})
    def locked(*args):
        raise ValueError('freeze required')
    monkeypatch.setattr(study,'freeze_commit',locked)
    for phase in ('baseline','formal'):
        plan=SimpleNamespace(request=SimpleNamespace(phase=phase),repo_root=d.repo_root(),git_sha='test')
        with pytest.raises(ValueError,match='freeze required'):
            d.verify_run_preconditions(plan)


def test_legacy_requires_explicit_source_and_digest(tmp_path):
    ev=tmp_path/'eval'
    ev.mkdir()
    agent=tmp_path/'train/ckpt/id/agent.pkl'
    agent.parent.mkdir(parents=True)
    agent.write_bytes(b'v1')
    sha=d.file_sha256(agent)
    d.write_once(agent.parents[2]/'run_manifest.json',dict(method='lift_v1',suite='dev',
        request=dict(stage='train',steps=10000,seed=3)))
    d.write_once(agent.parents[2]/'result.json',dict(trained=True,steps=10000,
        qualification='habitat_observed_exploration'))
    manifest=dict(method=d.GRAPH,phase='smoke',suite='dev',request=dict(checkpoint=str(agent),stage='eval',seed=3))
    (ev/'run_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='lift_v1'): d.historical_v1(ev,sha,'cup')
    (ev/'run_manifest.json').write_text(json.dumps(dict(manifest,method='lift_v1')))
    (ev/'evaluation').mkdir()
    d.write_once(ev/'evaluation/report.json',dict(episodes=[
        dict(scene_id=str(i%5),variant_id='cup' if i==0 else None,task_complete=True,steps=4,collision_count=0)
        for i in range(10)],episode_count=10,checkpoint_agent_sha256=sha,action_selection='greedy',
        frozen_sha256=d.FROZEN,evaluation_config={},policy_platform='cuda',discount_gamma=.997))
    d.write_once(ev/'evaluation_receipt.json',dict(manifest_sha256=d.file_sha256(ev/'run_manifest.json'),
        report_sha256=d.file_sha256(ev/'evaluation/report.json')))
    with pytest.raises(ValueError,match='SHA-256'): d.historical_v1(ev,'a'*64,'cup')
    assert d.historical_v1(ev,sha,'cup')['method']=='lift_v1'


def test_m4_speed_thresholds(tmp_path):
    from c2_dev_report import decoder
    dirs=[]
    for i,ms in enumerate((14.,10.)):
        path=tmp_path/str(i)
        path.mkdir()
        dirs.append(path)
        d.write_once(path/'run_manifest.json',dict(phase='smoke',suite='dev',git_sha='abc',command=[]))
        d.write_once(path/'result.json',dict(trained=True,updates=21,steps=2000,
            learner_devices=[dict(platform='gpu')],collection_training_seconds=ms))
        d.write_once(path/'capacity.json',dict(decoder=20-i))
        (path/'training_metrics.jsonl').write_text((json.dumps({'profile/update_ms':ms})+'\n')*21)
    result=decoder(dirs)
    assert result['update_throughput_gain_at_least_40pct'] and result['end_to_end_throughput_gain_at_least_40pct']
    assert result['wall_time_reduction']==pytest.approx(4/14)


def test_d1_training_integrity_and_async_first_row(tmp_path):
    budget=d.schedule(10000)
    req=d.ExperimentRequest(method=d.GRAPH,steps=10000,output_root=tmp_path)
    plan=d.train_plan(req,d.repo_root(),budget)
    root=plan.run_dir
    agent=root/'ckpt/id/agent.pkl'
    agent.parent.mkdir(parents=True)
    agent.write_bytes(b'weights')
    (agent.parent/'done').touch()
    (root/'ckpt/latest').write_text('id')
    for name in ('config.yaml','integration.json'):
        (root/name).write_text('{}')
    d.write_once(root/'run_manifest.json',dict(plan.manifest(),manifest_sha256=plan.manifest_sha256()))
    result=dict(trained=True,steps=10000,new_steps=10000,updates=280,new_updates=280,eligible_env_steps=8977,
        train_ratio=8,batch_steps=256,num_envs=2,worker_steps=[5000]*2,learner_devices=[dict(platform='gpu')],
        qualification='habitat_observed_exploration',gnn_parameter_update_l2=.03,max_imag_invalid_action_rate=0,
        teacher_bc=dict(enabled=False,sampling_enabled=False,scale=0))
    d.write_once(root/'result.json',result)
    status=dict(reason='final',step=10000,updates=280,checkpoint='id')
    d.write_once(root/'checkpoint_status.json',status)
    metrics=root/'training_metrics.jsonl'
    metrics.write_text(''.join(json.dumps(dict(step=1023+i*32,updates=i,
        **({'loss/policy':.01,'imag/invalid_action_rate':0} if i>1 else {})))+'\n' for i in range(1,281)))
    retry=d.replace(plan,run_dir=root.with_name('retry'),run_id='retry',
        command=tuple(x.replace(str(root),str(root.with_name('retry'))) for x in plan.command))
    assert d.trained(retry,root,budget)==agent
    seal=tmp_path/'training.complete.json'
    d.checked_output(seal,d.training_receipt(root,agent))
    agent.write_bytes(b'different')
    with pytest.raises(ValueError,match='不一致'):
        d.checked_output(seal,d.training_receipt(root,agent))
    (root/'checkpoint_status.json').write_text(json.dumps(dict(status,reason='periodic')))
    with pytest.raises(ValueError,match='检查点'):
        d.trained(plan,root,budget)
    (root/'checkpoint_status.json').write_text(json.dumps(status))
    metrics.write_text(metrics.read_text()+'{')
    with pytest.raises(ValueError,match='截断'):
        d.trained(plan,root,budget)
    (root/'result.json').write_text(json.dumps(dict(result,updates=20,new_updates=20)))
    with pytest.raises(ValueError,match='训练更新'):
        d.trained(plan,root,budget)


def test_ranking_reversal_ties_and_missing_probability():
    nav=dict(slot=0,skills=['HOLD'],forecast=1.,value=1.,decision_probability=1.)
    inter=dict(slot=1,skills=['OPEN','PICK'],forecast=1.1,value=.8,decision_probability=.3)
    counts=d.Counter()
    d.interaction_ranking([nav,inter],nav,counts)
    d.interaction_ranking([nav,dict(inter,forecast=1.)],nav,counts)
    d.interaction_ranking([nav,dict(inter,value=1.)],nav,counts)
    assert counts['mixed']==3 and counts['strict_reversal_to_noninteraction']==1
    assert counts['forecast_tied']==counts['final_tied']==1
    with pytest.raises(ValueError,match='概率'):
        d.interaction_ranking([nav,dict(inter,decision_probability=None)],nav,counts)
    with pytest.raises(ValueError,match='重排结果'):
        d.interaction_ranking([nav,inter],inter,counts)


def test_confirmed_coverage_before_annealing_only(tmp_path):
    row={'loss/policy':.1,'bc/effective_scale':.4,'ent/plan':1.1,'imag/nsr_fallback_hold':0,
        'bc/teacher_count':10,'bc/accuracy':.5,'bc/interaction_kept':2,'bc/interaction_accuracy':1,
        'bc/confirmed_interactions':2,'bc/press_confirmed':1,'bc/open_confirmed':1}
    rows=[row,dict(row,**{'bc/interaction_kept':6,'bc/interaction_accuracy':0}),
          dict(row,**{'bc/effective_scale':0,'bc/pick_confirmed':1})]
    (tmp_path/'training_metrics.jsonl').write_text(''.join(json.dumps(dict(r,step=i,updates=i))+'\n'
        for i,r in enumerate(rows,1)))
    stats=d.health(tmp_path)
    assert stats['confirmed_by_skill']['pick']==0 and stats['active_interaction_accuracy']==.25
    assert {'missing_confirmed_skill','missing_invalid_rate'}<=set(stats['warnings'])


def test_d1_short_budget_and_read_only_recheck(tmp_path,monkeypatch):
    from c3_nsr_evaluation import D1_TRAIN
    root=d.repo_root()
    env=dict(C2_ROOT=str(tmp_path),DEV_TRAIN_SPEC=str(tmp_path/'train'),
        DEV_EVAL_SPEC=str(tmp_path/'spec'),DEV_DATA=str(tmp_path/'data'),CUPS_ID='cup')
    monkeypatch.setattr(d,'inputs',lambda *args:[])
    monkeypatch.setattr(d,'run',lambda *a,**kw:pytest.fail('unexpected training'))
    work=tmp_path/'new/first'/d.FULL
    budget=d.schedule(10000)
    with pytest.raises(ValueError,match='未找到'):
        d.execute(d.FULL,work,env,budget,False,eval_only=True)
    short=d.short_schedule()
    cfg=tmp_path/'short.json'
    d.write_once(cfg,d.config_for(root,short))
    req=d.ExperimentRequest(method=d.FULL,steps=2000,teacher=tmp_path,teacher_pool=tmp_path,
        full_config=cfg,dev_decoder_units=128,dev_bc_arm='annealed')
    cmd=d.train_plan(req,root,short).command
    assert cmd[cmd.index('--steps')+1]=='2000' and short['expected_updates']==30
    old=tmp_path/f'd1_{D1_TRAIN[:8]}_s20261208_b10000/first'/d.FULL
    old.mkdir(parents=True)
    (old/'training.path').write_text(str(tmp_path/'model'))
    with pytest.raises(ValueError,match='完成回执'):
        d.old_training(env,budget,d.FULL,work)
    d.write_once(old/'training.complete.json',{'test':True})
    d.write_once(old/'config.json',d.config_for(root,budget))
    assert d.old_training(env,budget,d.FULL,work)==old
    assert d.old_training(env,budget,d.GRAPH,work) is None
    assert d.old_training(env,short,d.FULL,work) is None
    monkeypatch.setattr(d,'trained',lambda plan,directory,budget:directory/'ckpt/id/agent.pkl')
    monkeypatch.setattr(d,'training_receipt',lambda *args:dict(test=False))
    with pytest.raises(ValueError,match='原始训练证据'):
        d.execute(d.FULL,work,env,budget,False,eval_only=True)
    assert not (work/'training.path').exists()
    monkeypatch.setattr(d,'training_receipt',lambda *args:dict(test=True))
    (tmp_path/'model').mkdir()
    d.write_once(tmp_path/'model/result.json',dict(updates=280))
    def evaluate(plan,agent,spec,cups,expected,h,work):
        assert plan.git_sha==D1_TRAIN and plan.request.full_config==old/'config.json'
        return dict(train_sha=plan.git_sha,eval_sha='new',eval_horizon=h),{}
    monkeypatch.setattr(d,'evaluate',evaluate)
    monkeypatch.setattr(d,'paired_report',lambda arms:{'h3':arms[3][0],'h0':arms[0][0]})
    for _ in range(2):
        result=d.execute(d.FULL,work,env,budget,False,eval_only=True)
        assert result['updates']==280 and result['eval_sha']=='new'
    assert d.read(work/'paired.json')['h0']['eval_horizon']==0
    assert not (old/'paired.json').exists()


@pytest.mark.parametrize('method',[d.FULL,d.GRAPH])
def test_final_profile_train_and_eval_share_executor(tmp_path,method):
    from types import SimpleNamespace
    from train_c3_dreamerv3_official import argument_parser, apply_d1_worker_profile
    from evaluate_c3_policy import final_dev_protocol
    from c3_d1_repair import WORKER_OPTIONS
    from c3_nsr_evaluation import D1_DATA
    budget=d.final_schedule()
    cfg=tmp_path/'config.json'
    d.write_once(cfg,d.config_for(d.repo_root(),budget))
    full=method==d.FULL
    req=d.ExperimentRequest(method=method,steps=10000,**(dict(teacher=tmp_path,teacher_pool=tmp_path,
        full_config=cfg,dev_decoder_units=128,dev_bc_arm='annealed') if full else {}))
    plan=d.train_plan(req,d.repo_root(),budget)
    a=argument_parser().parse_args(plan.command[3:])
    assert a.dev_d1_final and a.compute_dtype=='float32'
    assert a.dev_d1_repair==a.teacher_bc_partial==a.nsr_enabled==full
    spec={'kwargs':{}}
    apply_d1_worker_profile(a,spec)
    assert spec['kwargs']==WORKER_OPTIONS
    if full:
        assert (a.teacher_bc_anneal_updates,a.teacher_bc_filter_warmup_updates)==(140,70)
    else:
        with pytest.raises(ValueError):
            apply_d1_worker_profile(a,{'kwargs':{'kb_enabled':True}})
    a.compute_dtype='bfloat16'
    with pytest.raises(ValueError):
        apply_d1_worker_profile(a,spec)
    d.write_once(tmp_path/'run_manifest.json',plan.manifest())
    d.write_once(tmp_path/'integration.json',{'action_proposal':dict(dev_worker_overrides=WORKER_OPTIONS)})
    args=SimpleNamespace(dev_d1_repair=full,require_independent=False,nsr_stress_arm=None,
                         method='actor',action_selection='greedy',policy_platform='cuda',
                         start_index=0,episodes=10,max_segments=64,dev_plan_horizon=3 if full else None,
                         nsr_experiment=full)
    assert final_dev_protocol(args,tmp_path,dict(frozen_sha256=D1_DATA),plan.git_sha)['seed']==req.seed
    with pytest.raises(ValueError):
        final_dev_protocol(args,tmp_path,dict(frozen_sha256='other'),plan.git_sha)


def test_final_rng_time_and_missed_first_metric(tmp_path):
    from types import SimpleNamespace
    from threading import Lock
    from evaluate_c3_policy import reset_dev_policy_counter,D1_COUNTER_BASE
    from d1_final import verify_episodes
    agent=SimpleNamespace(config=SimpleNamespace(seed=42),n_actions=SimpleNamespace(lock=Lock(),value=0))
    start=reset_dev_policy_counter(agent,3,42)
    agent.n_actions.value+=35
    assert reset_dev_policy_counter(agent,3,42)==start
    with pytest.raises(ValueError):
        reset_dev_policy_counter(agent,3,41)
    rows=[]
    for i in range(10):
        offset=reset_dev_policy_counter(agent,i,42)
        rows.append(dict(index=i,steps=1,policy_counter_start=offset,policy_counter_end=offset+1,
            stage_latency=[dict(step=0,policy_ms=16.,includes_lazy_compile=i==0)],coverage_fraction=.8,
            minimum_floor_coverage_fraction=.6,return_=2.,discounted_return=1.,collision_count=0,energy_wh=1.))
    report=dict(evaluation_config=dict(policy_rng=dict(seed=42,base=D1_COUNTER_BASE,stride=64)),episodes=rows)
    verify_episodes(report,42)
    rows[2]['policy_counter_end']+=1
    with pytest.raises(ValueError): verify_episodes(report,42)
    rows[2]['policy_counter_end']-=1
    rows[3]['stage_latency'][0]['includes_lazy_compile']=True
    with pytest.raises(ValueError): verify_episodes(report,42)
    (tmp_path/'training_metrics.jsonl').write_text('{"step":1055,"updates":1}\n')
    with pytest.raises(ValueError):
        d.health(tmp_path,completed=dict(steps=1055,eligible_env_steps=32,updates=1,d1_final_metrics_aligned=True))


def test_final_raw_receipts_and_paired_evidence(tmp_path):
    from d1_final import skill_evidence,review
    from graph_scorer.c3.planning.canonical import sha256_hex
    raw=tmp_path/'habitat'
    raw.mkdir()
    ledger=raw/'nsr_native_receipts.jsonl'
    rows=[dict(execution_episode_id=str(i),steps=2,decisions_with_skill_selected={}) for i in range(10)]
    with ledger.open('w') as stream:
        for i,k,t in [(2,'OPEN',0),(7,'PICK',0),(7,'PLACE',1)]:
            r=dict(skill=k,before_step=t,episode_id=str(i),status='completed',
                   robot_id='g1',collision_count=0,plan_id='plan',failure_reason='')
            stream.write(json.dumps(dict(r,receipt_sha256=sha256_hex(r)))+'\n')
            rows[i]['decisions_with_skill_selected'][k]=1
    events=skill_evidence(tmp_path,rows)
    arm=dict(train_sha='abc',eval_sha='abc',steps=10000,policy_p95_ms=20,latency_under_20ms=False,
             timed_decisions=100,skills=events,cups_id='cup',update_drift=0,
             updates=280,training_audit=dict(measured_updates=280,final_parameters_finite=True,
                 max_imag_invalid_action_rate=0),
             monitor=dict(fallback_full_run=dict(mean=0)),overall=dict(task_complete=1.,steps=2,
             collision_count=2,collisions_per_decision=1,energy_wh=2.,return_=3.),
             pairs=[dict(variant_id='cup' if i==7 else None) for i in range(10)],
             diagnostics=[dict(episode=i+1,scene='elevator' if i in (0,5) else 'other',success=True,
                 decisions=2,energy_wh=2.,execution=dict(contacts=2),boarding=[dict(transition=True)]) for i in range(10)])
    graph=dict(arm,diagnostics=[dict(x,success=False) for x in arm['diagnostics']],
               overall=dict(arm['overall'],task_complete=0))
    result=review(d.MAIN,dict(h3=arm,h0=arm),graph)
    assert result['checks']['cups_complete_in_order'] and result['checks']['successful_episode_with_open']
    assert result['h3_minus_graph']['wins']==10 and result['h3_minus_h0']['ties']==10
    assert result['h3_minus_graph']['exploratory_mcnemar_exact_two_sided']==2/1024
    assert 'h3_latency' in result['review_items']
    events[7][0]['status']='failed'
    assert not review(d.MAIN,dict(h3=arm,h0=arm),graph)['checks']['cups_complete_in_order']
    ledger.write_text(ledger.read_text().replace('completed','failed'))
    with pytest.raises(ValueError): skill_evidence(tmp_path,rows)


def test_final_preflight_does_not_reuse_old_weights(tmp_path,monkeypatch):
    env=dict(C2_ROOT=str(tmp_path),DEV_TRAIN_SPEC=str(tmp_path/'train'),
        DEV_EVAL_SPEC=str(tmp_path/'spec'),DEV_DATA=str(tmp_path/'data'),CUPS_ID='cup')
    monkeypatch.setattr(d,'inputs',lambda *args:[])
    monkeypatch.setattr(d,'old_training',lambda *a:pytest.fail('unexpected legacy model lookup'))
    monkeypatch.setattr(d,'run',lambda *a,**kw:pytest.fail('unexpected training'))
    calls=[]
    monkeypatch.setattr(d,'verify_run_preconditions',lambda p:calls.append(p.command))
    d.execute(d.FULL,tmp_path/'new/first'/d.FULL,env,d.final_schedule(),True)
    assert len(calls)==1 and '--dev-d1-final' in calls[0]
