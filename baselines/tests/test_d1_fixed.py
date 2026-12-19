import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/p) for p in ('baselines','graph_scorer/scripts','graph_scorer','graph_scorer/tests',
                                       'third_party/dreamerv3')]
from d1_inference import (ViewpointMemory, marginal_selection, audit_choice, search_selection,
                          PackedPolicy, SEMANTIC_FIELDS, ROUTE_FIELDS, SKILLS, SOURCE)
from d1_fixed import compare


def menu():
    sem = np.zeros((4,3,len(SEMANTIC_FIELDS)),np.float32)
    sem[:,:,SKILLS.index('HOLD')] = 1
    sem[1:,0,SKILLS.index('HOLD')] = 0
    sem[1:,0,SKILLS.index('ASSIGN_FRONTIER')] = 1
    for key in ('precedence_ready','hard_ready','task_type:semantic_search'):
        sem[1:,0,SEMANTIC_FIELDS.index(key)] = 1
    sem[1:,0,SEMANTIC_FIELDS.index('relative_goal_x')] = [1,6,10]
    route = np.zeros((4,3,len(ROUTE_FIELDS)),np.float32)
    route[...,ROUTE_FIELDS.index('delivered')] = 1
    return dict(candidate_valid=np.array([True,True,True,False]),candidate_semantics=sem,
        candidate_semantic_known=np.ones_like(sem,bool),candidate_semantic_applicable=np.ones_like(sem,bool),
        candidate_route_summary=route,candidate_route_known=np.ones_like(route,bool),
        candidate_route_applicable=np.ones_like(route,bool),graphnodes=np.zeros(3*70,np.float32),
        graphtypes=np.zeros(3),graphmask=np.ones(3))


def test_graph_joint_mass_preserves_wait_and_never_uses_padding():
    obs = menu()
    logits = np.log([.4,.35,.25,100.])
    assert marginal_selection(obs,logits,0)[0] == 1
    assert audit_choice(obs,logits,1)['hold_mass'] == pytest.approx(.4)
    assert marginal_selection(obs,np.log([.9,.08,.02,100.]),0)[0] == 0
    order = np.array([2,3,0,1])
    moved = {k:v[order] if k.startswith('candidate') else v for k,v in obs.items()}
    assert order[marginal_selection(moved,logits[order],2)[0]] == 1
    obs['candidate_valid'][1:] = False
    assert marginal_selection(obs,logits,0)[0] == 0


def test_search_only_rewards_delivered_fresh_feasible_goals_and_resets():
    obs = menu()
    scores = np.array([0.,1.,.99,-1e30],np.float32)
    prob = np.ones_like(scores)
    memory = ViewpointMemory()
    gains = memory.score(obs,scores,prob)
    assert gains[2] > gains[1] > 0 and gains[0] == gains[3] == 0
    obs['graphnodes'][70] = 6
    assert memory.score(obs,scores,prob)[2] == 0
    obs['graphnodes'][70] = 0
    assert memory.score(obs,scores,prob)[2] == 0
    assert ViewpointMemory().score(obs,scores,prob)[2] > 0
    obs['candidate_route_summary'][2,0,ROUTE_FIELDS.index('stalled')] = 1
    obs['candidate_semantic_known'][1,0,SEMANTIC_FIELDS.index('relative_goal_x')] = False
    assert not ViewpointMemory().score(obs,scores,prob).any()


def test_search_never_revives_excluded_or_unmatched_candidates():
    obs = menu()
    logs = {'log/policy_logits':np.array([[0.,1.,.995,-1e30]],np.float32),
            'log/nsr_decision_probability':np.ones((1,4),np.float32),
            'log/nsr_rerank_slots':np.arange(4)[None],
            'log/nsr_rerank_valid':obs['candidate_valid'][None].copy(),
            'log/nsr_rerank_fallback':np.array([False])}
    def select():
        return search_selection(ViewpointMemory(),obs,logs,1)[0]
    assert select() == 2
    logs['log/nsr_rerank_valid'][0,2] = False
    assert select() == 1
    logs['log/nsr_rerank_valid'][0,2] = True
    logs['log/nsr_decision_probability'][0,2] = 0
    assert select() == 1
    logs['log/nsr_decision_probability'][0,2] = 1
    obs['candidate_semantics'][:,:,SEMANTIC_FIELDS.index('task_type:semantic_search')] = 0
    assert select() == 1


def test_fixed_protocol_separates_training_from_inference(tmp_path):
    from d1_dev import write_once
    from c3_d1_repair import WORKER_OPTIONS
    from c3_nsr_evaluation import D1_DATA
    from evaluate_c3_policy import final_dev_protocol
    write_once(tmp_path/'run_manifest.json',dict(method='dreamerv3_graph',git_sha=SOURCE,
        suite='dev',phase='smoke',request=dict(stage='train',steps=10000,seed=11),command=['--dev-d1-final']))
    write_once(tmp_path/'integration.json',dict(action_proposal=dict(dev_worker_overrides=WORKER_OPTIONS)))
    args=SimpleNamespace(dev_d1_repair=False,dev_d1_final=False,dev_fixed_policy='graph_marginal',
        require_independent=False,nsr_stress_arm=None,method='actor',action_selection='greedy',
        policy_platform='cuda',start_index=0,episodes=10,max_segments=64,dev_plan_horizon=None,
        nsr_experiment=None,nsr_explanations=False,checkpoint_sha256='a',config_sha256='b',checkpoint_id='id')
    def check():
        return final_dev_protocol(args,tmp_path,dict(frozen_sha256=D1_DATA),'new')
    assert check()['seed']==11
    args.require_independent=True
    with pytest.raises(ValueError): check()
    args.require_independent=False
    args.dev_fixed_policy=None
    with pytest.raises(ValueError): check()


def test_packed_h0_action_drift_is_a_failure():
    episode=dict(scene_id='x',variant_id='q',episode_seed=1,initial_observation_sha256='h',
        task_complete=False,steps=1,coverage_fraction=0,minimum_floor_coverage_fraction=0,
        return_=0,discounted_return=0,energy_wh=0,collision_count=0,failure_reason='timeout')
    orig=dict(episodes=[episode],checkpoint_agent_sha256='a',checkpoint_id='b',discount_gamma=.997,
              frozen_sha256='d',policy_platform='cuda',evaluation_config={})
    new=dict(orig,evaluation_config=dict(fixed_probe=dict(name='packed')))
    a=dict(index=0,decision_step=1,plan_slot=0,candidate_audit=dict(selected_skills=['HOLD']*3))
    assert compare('packed',orig,new,[a],[a])['actions_identical']
    with pytest.raises(ValueError): compare('packed',orig,new,[a],[dict(a,plan_slot=1)])


@pytest.mark.parametrize('horizon',[0,3])
def test_real_packed_preserves_recurrent_state_and_logits(tmp_path,horizon):
    import jax
    import elements
    from test_nsr_kb_learner import observations,config,spaces,KB_MODEL_SCHEMA,SemanticSetAgent
    from c3_d1_repair import AGENT_OPTIONS
    obs,_=observations()
    cfg=dict(config(),kb_schema=KB_MODEL_SCHEMA,lambda_res=.5,logdir=str(tmp_path),seed=3,
        batch_size=1,batch_length=3,report_length=3,replica=0,replicas=1,
        jax=dict(platform='cpu',compute_dtype='float32',prealloc=False,precompile=False,
                 profiler=False,transfer_guard=False))
    from c3_nsr_policy import COOPERATION_SCHEMA
    slots = 64 if horizon else 5
    if horizon:
        for key, value in obs.items():
            if key.startswith(('candidate_', 'nsr_candidate_')) and value.shape[2]==5:
                obs[key]=np.take(value,np.arange(slots)%5,axis=2)
        obs['candidate_valid'][:,:,5:]=False
    cfg.update(AGENT_OPTIONS,plan_horizon=horizon,rerank_enabled=bool(horizon),dev_trace_future=bool(horizon),
        nsr_recover_uncertain=True,
        nsr_transition=True,nsr_policy_transition=True,nsr_task_carry='hold_move',
        nsr_spatial_carry='all_hold',plan_score_mode='geo',plan_risk_weight=.25,imag_fallback_topk=8,
        teacher_bc_scale=.4, teacher_bc_anneal_updates=140,teacher_bc_soft_targets=True,
        teacher_bc_filter_enabled=True,teacher_bc_filter_warmup_updates=70,teacher_bc_interaction_weight=12.,
        teacher_bc_guarded=True,teacher_bc_partial=True,cooperation_schema=COOPERATION_SCHEMA)
    agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,slots)},elements.Config(cfg))
    fast=PackedPolicy(agent)
    memories = ViewpointMemory(), ViewpointMemory()
    a=b=agent.init_policy(1)
    for i in range(3):
        batch={k:v[:,i] for k,v in obs.items()}
        counter=agent.n_actions.value
        a,act,logs=agent.policy(a,batch,mode='eval')
        agent.n_actions.value=counter
        b,out,got=fast(b,batch)
        assert agent.n_actions.value==counter+1
        np.testing.assert_array_equal(out['plan'],act['plan'])
        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
            np.testing.assert_allclose(np.asarray(x),np.asarray(y),atol=1e-6)
        for k,v in got.items():
            np.testing.assert_allclose(logs[k],v,atol=1e-6)
        if horizon:
            from evaluate_c3_policy import rerank_trace,interaction_stages
            observation = {k:v[0] for k,v in batch.items()}
            slot = int(act['plan'][0])
            skills = observation['nsr_candidate_skill']
            assert 'log/nsr_rerank_condition' not in got
            assert got['log/nsr_rerank_future_trace'].shape == (1,8,2,3)
            assert rerank_trace(got,skills) == rerank_trace(logs,skills)
            assert interaction_stages(got,skills,observation['candidate_valid'],slot) == (
                interaction_stages(logs,skills,observation['candidate_valid'],slot))
            assert search_selection(memories[0],observation,logs,slot) == (
                search_selection(memories[1],observation,got,slot))
    batch['reward']=np.array([np.nan],np.float32)
    with pytest.raises(FloatingPointError): fast(b,batch)


@pytest.mark.parametrize('name',['graph_marginal','search','packed','graph_sample','search_packed'])
def test_prepare_reuses_bound_source_without_training(tmp_path,monkeypatch,name):
    import d1_fixed as f
    from evaluate_c3_policy import D1_COUNTER_BASE
    d = f.d
    method,h=f.ARMS[name]
    base=tmp_path/method
    root=tmp_path/'original'
    ckpt=root/'ckpt'/'saved'/'agent.pkl'
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b'frozen')
    (ckpt.parent/'done').touch()
    (root/'ckpt/latest').write_text('saved')
    for fn in ('run_manifest.json','result.json','checkpoint_status.json','config.yaml',
               'integration.json','training_metrics.jsonl'):
        (root/fn).write_text('{}')
    base.mkdir()
    d.write_once(base/'training.complete.json',d.training_receipt(root,ckpt))
    spec=tmp_path/'spec.json'
    spec.write_text('{}')
    monkeypatch.setenv('DEV_TRAIN_SPEC',str(spec))
    directory=tmp_path/'old_eval'
    ev=directory/'evaluation'
    ev.mkdir(parents=True)
    rows=[]
    records=[]
    for i in range(10):
        start=D1_COUNTER_BASE+64*i
        rows.append(dict(index=i,steps=1,policy_counter_start=start,policy_counter_end=start+1,
            stage_latency=[dict(step=0,includes_lazy_compile=i==0,policy_ms=1.)],
            return_=1.,discounted_return=1.,coverage_fraction=1.,minimum_floor_coverage_fraction=1.,
            energy_wh=1.,collision_count=0))
        records.append(json.dumps(dict(index=i,decision_step=1)))
    (ev/'actions.jsonl').write_text('\n'.join(records))
    d.write_once(directory/'evaluation_receipt.json',dict(actions_sha256=d.file_sha256(ev/'actions.jsonl')))
    d.write_once(ev/'report.json',dict(code_commit=SOURCE,checkpoint_id='saved',frozen_sha256=d.FROZEN,
        action_selection='greedy',policy_platform='cuda',checkpoint_agent_sha256=d.file_sha256(ckpt),
        checkpoint=dict(source_run=str(root),config_sha256=d.file_sha256(root/'config.yaml')),
        evaluation_config=dict(policy_rng=dict(seed=42,base=D1_COUNTER_BASE,stride=64),
                               worker_spec_sha256=d.file_sha256(spec)),episodes=rows))
    ref=dict(train_sha=SOURCE,eval_sha=SOURCE,seed=42,steps=10000,method=method,eval_horizon=h,
             frozen_sha256=d.FROZEN,cups_id='test',train=str(root),evaluation=str(directory),
             training_receipt_sha256=d.file_sha256(base/'training.complete.json'),
             report_sha256=d.file_sha256(ev/'report.json'),checkpoint_agent_sha256=d.file_sha256(ckpt))
    if h is None:
        d.write_once(base/'summary.json',ref)
    else:
        d.write_once(base/'paired.json',{f'h{h}':ref})
    plan,_,actions=f.prepare(name,tmp_path,42,tmp_path,spec,'test')
    assert len(actions)==10 and plan.request.stage=='eval' and plan.request.checkpoint==ckpt
    assert plan.command[2].endswith('evaluate_c3_policy.py')
    assert ('--dev-d1-repair' in plan.command)==(h is not None)
    assert plan.command[plan.command.index('--dev-fixed-policy')+1]==name
    assert ('sampled' in plan.command)==(name=='graph_sample')
    ckpt.write_bytes(b'changed')
    with pytest.raises(ValueError): f.prepare(name,tmp_path,42,tmp_path,spec,'test')


def test_search_packed_requires_exact_search_control_and_override_locations(tmp_path):
    import d1_fixed as f
    from evaluate_c3_policy import D1_COUNTER_BASE
    d=f.d
    seed=42
    source=tmp_path/f'd1_{SOURCE[:8]}_s42_b10000'/'final'
    fixed=tmp_path/f'd1_{f.SEARCH_REV[:8]}_s42_b10000'/'final'/'fixed'
    fixed.mkdir(parents=True)
    directory=tmp_path/'search_run'
    ev=directory/'evaluation'
    ev.mkdir(parents=True)
    cfg=dict(dev_settings=dict(plan_horizon=3),policy_rng=dict(seed=seed,base=D1_COUNTER_BASE,stride=64))
    probe=dict(name='search',source=SOURCE,module_sha256=d.file_sha256(ROOT/'baselines/d1_inference.py'))
    episodes, actions = [], []
    for i in range(10):
        start=D1_COUNTER_BASE+i*64
        episodes.append(dict(scene_id='scene',variant_id='goal',episode_seed=i,initial_observation_sha256=str(i),
            index=i,steps=1,policy_counter_start=start,policy_counter_end=start+1,
            stage_latency=[dict(step=0,includes_lazy_compile=i==0,policy_ms=25.)],
            task_complete=True,failure_reason=None,return_=1.,discounted_return=1.,
            coverage_fraction=1.,minimum_floor_coverage_fraction=1.,energy_wh=1.,collision_count=0))
        actions.append(dict(index=i,decision_step=1,plan_slot=1,candidate_audit=dict(
            search=dict(changed=i==2,original=0 if i==2 else 1,offered=1,selected=True,matched=1),
            selected_skills=['ASSIGN_FRONTIER','HOLD','HOLD'])))
    base=dict(episodes=episodes,checkpoint_agent_sha256='a',checkpoint_id='b',discount_gamma=.997,
              frozen_sha256='d',policy_platform='cuda',evaluation_config=cfg,
              checkpoint=dict(source_run='train',config_sha256='config'))
    ref=dict(base,code_commit=f.SEARCH_REV,evaluation_config=dict(cfg,fixed_probe=probe))
    d.write_once(ev/'report.json',ref)
    (ev/'actions.jsonl').write_text('\n'.join(map(json.dumps,actions)))
    receipt=directory/'evaluation_receipt.json'
    d.write_once(receipt,dict(report_sha256=d.file_sha256(ev/'report.json'),
                              actions_sha256=d.file_sha256(ev/'actions.jsonl')))
    d.write_once(fixed/'search.eval',dict(directory=str(directory),receipt_sha256=d.file_sha256(receipt)))
    old, rows, meta=f.search_reference(source,seed,base,actions)
    assert meta['eval_sha']==f.SEARCH_REV
    name='search_packed'
    new=dict(base,evaluation_config=dict(cfg,fixed_probe=dict(probe,name=name)))
    assert compare(name,old,new,rows,actions)['actions_identical']
    with pytest.raises(ValueError): compare(name,base,new,rows,actions)
    actions[2]['candidate_audit']['search']['changed']=False
    with pytest.raises(ValueError,match='改选'): compare(name,old,new,rows,actions)
    (ev/'actions.jsonl').write_text('')
    with pytest.raises(ValueError): f.search_reference(source,seed,base,actions)


def test_latency_target_uses_all_warm_decisions():
    from d1_fixed import latency_comparison
    old = dict(policy_p95_ms=25.,timed_decisions=153)
    assert not latency_comparison(old,dict(old,policy_p95_ms=20.))['under_20ms']
    assert latency_comparison(old,dict(old,policy_p95_ms=15.))['reduction_pct']==40.
    with pytest.raises(ValueError): latency_comparison(old,dict(old,timed_decisions=152))


def test_candidate_profiles_and_sealed_boundary(tmp_path):
    from inference_profiles import PROFILES,validate_profile,verify_training_source
    import subprocess
    head = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    verify_training_source(ROOT,SOURCE,head)
    with pytest.raises(ValueError):
        verify_training_source(ROOT,'HEAD',head)
    for name, p in PROFILES.items():
        train = dict(method=p.method, suite='dev',phase='smoke',git_sha=SOURCE,
                     request=dict(stage='train'))
        args = SimpleNamespace(dev_d1_repair=p.horizon is not None, dev_d1_final=True,
            require_independent=False,nsr_stress_arm=None,method='actor',action_selection=p.selection,
            policy_platform='cuda',dev_plan_horizon=p.horizon,nsr_explanations=False,
            checkpoint_sha256='a',config_sha256='b',checkpoint_id='id')
        assert validate_profile(name,args,train,head) == p
        args.require_independent=True
        with pytest.raises(ValueError): validate_profile(name,args,train,head)
        args.dev_d1_final=args.dev_d1_repair=False
        args.dev_plan_horizon=None
        with pytest.raises(ValueError): validate_profile(name,args,train,head)
        registered=dict(train,suite='suite_ab',phase='formal',git_sha=head,
                        formal_binding=dict(inference_profile=name))
        if name in ('search_packed','graph_sample'):
            assert validate_profile(name,args,registered,head)==p
            with pytest.raises(ValueError):
                validate_profile(name,args,dict(registered,git_sha=SOURCE),head)
        else:
            with pytest.raises(ValueError): validate_profile(name,args,registered,head)


def test_candidate_end_to_end_no_training(tmp_path,monkeypatch):
    """Use real manifests, hashes, counter checks, resume and aggregation. Stub the GPU worker."""
    import copy
    import d1_candidate as c
    from d1_dev import FROZEN
    from evaluate_c3_policy import D1_COUNTER_BASE
    from c3_d1_repair import WORKER_OPTIONS
    d=c.d
    seed=42
    source=tmp_path/f'd1_{SOURCE[:8]}_s42_b10000'/'final'
    dest=tmp_path/'current'
    spec=tmp_path/'spec.json'
    spec.write_text('{}')
    for key,value in dict(DEV_DATA=tmp_path,DEV_TRAIN_SPEC=spec,DEV_EVAL_SPEC=spec,
            C2_ROOT=tmp_path,D1_DIR=dest,D1_SEED=seed,CUPS_ID='cups',D1_H0_SAMPLE=1,
            D1_REPEATS=3,D1_SOURCE_TAG='final',D1_SOURCE_SHA=SOURCE).items():
        monkeypatch.setenv(key,str(value))
    for field in ('D1_V1_SHA256','D1_V1_EVAL'):
        monkeypatch.delenv(field,raising=False)
    monkeypatch.setattr(d,'check_dev',lambda *args:FROZEN)
    monkeypatch.setattr(d,'verify_run_preconditions', lambda p: None)
    originals={}
    def save(directory,report,search=False):
        ev=directory/'evaluation'
        ev.mkdir(parents=True)
        d.write_once(ev/'report.json', report)
        action_rows=[]
        for r in report['episodes']:
            for i in range(1,4):
                a=dict(selected_skills=['ASSIGN_FRONTIER']*3,interaction_stages={},
                       rerank=[dict(slot=1,skills=['ASSIGN_FRONTIER'],forecast=1.,value=1.,
                            decision_probability=1.,future=[dict(step=j,hold=False,nonhold_available=True,
                                                before_prior_prefers_nonhold=True) for j in (1,2)])])
                if search:
                    a['search']=dict(original=1,changed=False,offered=1,fallback=False)
                action_rows.append(json.dumps(dict(index=r['index'],decision_step=i,plan_slot=1,candidate_audit=a)))
        (ev/'actions.jsonl').write_text('\n'.join(action_rows))
        d.write_once(directory/'evaluation_receipt.json',
           dict(actions_sha256=d.file_sha256(ev/'actions.jsonl'),report_sha256=d.file_sha256(ev/'report.json'),
                manifest_sha256=d.file_sha256(directory/'run_manifest.json')))
    for method in (d.GRAPH,d.FULL):
        run=tmp_path/method
        base=source/method
        base.mkdir(parents=True)
        ckpt=run/'ckpt/saved/agent.pkl'
        ckpt.parent.mkdir(parents=True)
        (ckpt.parent/'done').touch()
        (run/'ckpt/latest').write_text('saved')
        ckpt.write_bytes(method.encode())
        for fn in ('checkpoint_status.json','config.yaml','integration.json'):
            (run/fn).write_text('{}')
        d.write_once(run/'run_manifest.json',dict(git_sha=SOURCE,method=method,suite='dev',phase='smoke',
            request=dict(stage='train',steps=10000,seed=seed),command=['--dev-d1-final','--compute-dtype','float32']))
        d.write_once(run/'result.json',dict(updates=280,new_updates=280,new_steps=10000,steps=10000,
            d1_final_metrics_aligned=True,final_parameters_finite=True,trained=True,eligible_env_steps=8977,
            teacher_bc=dict(enabled=method==d.FULL),max_imag_invalid_action_rate=0,learner_devices=[dict(platform='gpu')]))
        (run/'training_metrics.jsonl').write_text(''.join(json.dumps(dict(updates=i,step=1023+i*32,
            **{'loss/policy':1.,'imag/nsr_fallback_hold':0.}))+'\n' for i in range(1,281)))
        d.write_once(base/'training.complete.json',d.training_receipt(run,ckpt))
        refs={}
        for h in ([None] if method==d.GRAPH else [0,3]):
            cfg=dict(policy_rng=dict(seed=seed,base=D1_COUNTER_BASE,stride=64),dev_worker_overrides=WORKER_OPTIONS,
                method='actor',max_segments=64,action_selection='greedy',worker_spec_sha256=d.file_sha256(spec))
            if h is not None:
                cfg.update(dev_settings=dict(plan_horizon=h,rerank_enabled=h>0,plan_tau=.5))
            episodes=[]
            for i in range(10):
                start=D1_COUNTER_BASE+64*i
                episodes.append(dict(index=i,episode_seed=i,scene_id='elevator' if i<2 else 'room',
                    execution_episode_id=str(i),decisions_with_skill_selected={},variant_id='cups' if i==7 else None,
                    initial_observation_sha256=str(i),steps=3,policy_counter_start=start,policy_counter_end=start+3,
                    stage_latency=[dict(step=j,includes_lazy_compile=i==j==0,policy_ms=18.) for j in range(3)],
                    task_complete=True,return_=1.,discounted_return=1.,collision_count=0,energy_wh=1.,
                    coverage_fraction=1.,minimum_floor_coverage_fraction=1.,failure_reason=None,
                    d1_diagnostics=dict(execution=dict(contacts=0,only_hold_steps=0),boarding=[])))
            report=dict(code_commit=SOURCE,method='actor',policy_platform='cuda',action_selection='greedy',
                frozen_sha256=FROZEN,discount_gamma=d.EVALUATION_GAMMA,episode_count=10,episodes=episodes,
                checkpoint_agent_sha256=d.file_sha256(ckpt),checkpoint_id='saved',evaluation_config=cfg,
                checkpoint=dict(source_run=str(run),config_sha256=d.file_sha256(run/'config.yaml')))
            originals[h]=report
            directory=run/str(h)
            directory.mkdir()
            d.write_once(directory/'run_manifest.json',{})
            save(directory, report)
            refs[f'h{h}']=dict(train_sha=SOURCE,eval_sha=SOURCE,method=method,seed=seed,steps=10000,
                eval_horizon=h,frozen_sha256=FROZEN,cups_id='cups',train=str(run),evaluation=str(directory),
                training_receipt_sha256=d.file_sha256(base/'training.complete.json'),
                checkpoint_agent_sha256=d.file_sha256(ckpt),report_sha256=d.file_sha256(directory/'evaluation/report.json'))
        if method==d.GRAPH: d.write_once(base/'summary.json',refs['hNone'])
        else: d.write_once(base/'paired.json',refs)
    real_plan=d.build_plan
    monkeypatch.setattr(d,'build_plan',lambda req,root:real_plan(c.replace(req,output_root=tmp_path/'smoke'),root))
    calls=[]
    def simulate(plan):
        assert plan.request.stage=='eval' and '--dev-d1-final' in plan.command
        assert '--dev-fixed-policy' not in plan.command
        name=plan.command[plan.command.index('--policy-profile')+1]
        profile=c.PROFILES[name]
        calls.append(name)
        if len(calls)==3: return 1
        new=copy.deepcopy(originals[profile.horizon])
        new.update(code_commit=plan.git_sha, action_selection=profile.selection)
        new['evaluation_config'].update(action_selection=profile.selection,
            inference_profile=dict(name=name,source=SOURCE,module_sha256=d.file_sha256(ROOT/'baselines/d1_inference.py')))
        assert plan.command[plan.command.index('--action-selection')+1]==profile.selection
        plan.run_dir.mkdir(parents=True)
        d.write_once(plan.run_dir/'run_manifest.json',dict(**plan.manifest(),manifest_sha256=plan.manifest_sha256()))
        save(plan.run_dir,new,profile.search)
        return 0
    monkeypatch.setattr(d,'run',simulate)
    c.main('candidate-check')
    assert calls==[]
    with pytest.raises(SystemExit): c.main('candidate')
    c.main('candidate')
    path=dest/'candidate'
    review=d.read(path/'review.json')
    assert len(calls)==10 and calls.count('graph_sample')==1
    assert len(review['timings']['search_packed'])==3 and review['actions_identical_to_search']
    assert review['checks']['packed_p95_under_20ms'] and not review['checks']['more_completions']
    assert 'missing_verified_historical_run' in review['review_items'] and review['freeze']=='pending_review'
    assert review['arms']['search_packed']['future']['selected_rollouts']==30
    c.main('candidate-report')
    c.main('candidate')
    assert len(calls)==10
    saved=Path(review['timings']['packed'][0]['evaluation'])
    (saved/'evaluation/actions.jsonl').write_text('')
    with pytest.raises(ValueError,match='SHA-256'): c.main('candidate-report')
