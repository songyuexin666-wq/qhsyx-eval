"""Dev-only checks for M4, M3, failure recovery and paired forks."""
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import ninjax as nj
from c3_semantic_teacher import semantic_teacher_distribution, semantic_bc_policy
from c3_empirical import decision_reliability
from c3_nsr_policy import risk_adjusted_return, threshold_templates
from c3_nsr_stress import PostAdmissionFault, recovery
from test_dynamic_kb_updates import event, DynamicSemanticKB
from test_nsr_experiments import protocol
from test_nsr_cooperation_policy import raw_model, config


def nav():
    skills=np.array([[[0,3,3],[0,3,3],[0,3,3],[3,0,3],[5,3,3],[3,3,3],[0,3,3]]])
    entity=np.array([[[1,-1,-1],[2,-1,-1],[1,-1,-1],[-1,1,-1],[1,-1,-1],[-1,-1,-1],[1,-1,-1]]])
    return dict(candidate_valid=np.array([[1,1,1,1,1,1,0]],bool),nsr_candidate_skill=skills,
                nsr_candidate_entity=entity,nsr_candidate_mapped=entity>=0,is_last=np.array([False]))


@pytest.mark.parametrize('change',['destination','robot','interaction','hold','padded','unknown'])
def test_pure_navigation_does_not_reward_other_goals(change):
    obs=nav()
    if change=='unknown':
        obs['nsr_candidate_mapped'][0,2,0]=False
    weights=np.asarray(semantic_teacher_distribution(obs,jnp.array([0])))[0]
    assert weights[dict(destination=1,robot=3,interaction=4,hold=5,padded=6,unknown=2)[change]]==0
    assert weights[0]>=.8 and np.isclose(weights.sum(),1.)
    if change!='unknown':
        assert weights[2]>0


def test_filter_is_permutation_invariant_on_actor_tie():
    obs=nav()
    logits=jnp.array([[3.,3.,1.,0.,0.,0.,0.]])
    values=jnp.array([[1.,2.,0.,0.,0.,0.,0.]])
    for order in (np.arange(7),np.array([1,0,2,4,5,6,3])):
        moved={k:(v[:,order] if v.ndim>1 else v) for k,v in obs.items()}
        keep,_,stats=semantic_bc_policy(logits[:,order],values[:,order],moved,
            jnp.array([np.argmin(order)]),jnp.array([True]),True,0.,True)
        assert not keep[0] and stats['bc/nav_count']==1 and stats['bc/nav_kept']==0


def test_low_rank_gradient_and_output_contract():
    def evaluate(rank):
        model,origin,obs=raw_model(dict(config(),lightweight_decoder_units=16,graph_decoder_rank=rank))
        def loss(x):
            _,_,heads=model.dec({},x,obs['is_first'],False,single=True)
            assert set(heads)=={'graphmask','graphnodes','frameage'}
            return heads['graphnodes'].loss(obs['graphnodes']).mean()
        params=nj.init(loss)({},origin,seed=5)
        grads=jax.grad(lambda p:nj.pure(loss)(p,origin,seed=5)[1])(params)
        if rank:
            assert np.linalg.norm(grads['dec/nodeprojection/kernel'])>0
        return sum(v.size for v in params.values())
    assert evaluate(2)<evaluate(0)


def test_repeated_receipts_can_change_first_action_ranking():
    kb=DynamicSemanticKB()
    kb.reset('ep')
    winners=[]
    for step in range(4):
        if step:
            e=event(step-1)
            kb.update(e,e.delivered)
        raw=kb.reliability(event().key)[0]
        kappa=jnp.array([[raw,.8]])
        # The residual alone is overconfident in this deliberately adverse example.
        p=decision_reliability(kappa,jnp.array([[5.,0.]]),1.,2.,kappa)
        scores=risk_adjusted_return(jnp.array([[.1,0.]]),jnp.array([[0,1]]),
                                    dict(execution_probability=p),1.)
        winners.append(int(jnp.argmax(scores)))
    assert winners==[0,0,1,1]
    assert decision_reliability(.8**4,0.,1.,3.,.8)==pytest.approx(.8**4)


def test_tau_reopens_only_structurally_valid_templates():
    obs=dict(nsr_template_candidate_valid=jnp.array([[True,True,False]]),
             nsr_template_hold=jnp.array([[True,False,False]]))
    for tau,expected in [(.3,[True,True,False]),(.7,[True,False,False])]:
        pool,result=threshold_templates({},dict(rule_prob=jnp.array([[1.,.4,1.]])),obs,tau)
        np.testing.assert_array_equal(pool['candidate_valid'][0],expected)
        assert bool(result['fallback_hold'][0])== (tau>.4)


def test_faults_require_a_real_alternative_after_failure():
    p=dict(protocol(),window=6,alternatives=['f'*64])
    fault=PostAdmissionFault(p)
    for t in (0,1,3):
        assert fault.decide('g1','OPEN','door',t)
    decisions=[dict(attempt=t in (0,1,3),target_available=True,
                    alternative_available=t!=2,alternative_chosen=t==4) for t in range(5)]
    result=recovery(p,decisions,fault.rows)
    assert result['2']['status']=='not_avoided' and result['3']['avoided']
    assert not recovery(p,decisions[:4],fault.rows)['3']['eligible']
    assert not recovery(p,decisions,[])['2']['avoided']


def test_suite_c_requires_both_cases_and_pinned_tasks(tmp_path,monkeypatch):
    import run_c3_nsr_pair as pair
    cfg=dict(schema='c3_suite_c_v1',scope='dev_engineering_smoke',cases=[])
    with pytest.raises(ValueError):
        pair.run_suite_c(cfg,tmp_path/'invalid')
    def run(trial,directory,worker_factory):
        directory.mkdir()
        (directory/'report.json').write_text('{}')
        return dict(scene_sha256=pair.file_sha256(scene),worker_spec_sha256=pair.file_sha256(trial['worker_spec']),
                    status='available',distinct_unlocks=1,distinct_lost_unlocks=0,
                    unmatched_or_terminated_steps=0,task_delta=1,return_delta=1.)
    monkeypatch.setattr(pair,'run_pair',run)
    scene=tmp_path/'scene'
    scene.write_bytes(b'fixture')
    for kind in ('split_floor','tool_return'):
        spec=tmp_path/kind
        task=dict(name=kind)
        spec.write_text(json.dumps(dict(kwargs=dict(scene=str(scene),taskir=task,seed=4))))
        cfg['cases'].append(dict(kind=kind,worker_sha256=pair.file_sha256(spec),
            scene_sha256=pair.file_sha256(scene),task_sha256=pair.sha256_hex(task),
            pair=dict(scope=cfg['scope'],protocol_id='nsr-pair-'+kind,suite_c=kind,
                      worker_spec=str(spec),prefix_actions=[],actions=dict(baseline='a'*64,intervention='b'*64))))
    assert pair.run_suite_c(cfg,tmp_path/'out')['summary']['split_floor']['with_unlock']==1
    spec.write_text(spec.read_text()+' ')
    with pytest.raises(ValueError,match='fixed worker'):
        pair.run_suite_c(cfg,tmp_path/'changed')


def test_imagination_threshold_flip_preserves_sampling_support():
    from c3_dreamerv3_graph_agent import align_imagined_support
    from train_c3_dreamerv3_official import validate_training_metrics
    from embodied.jax.outs import Categorical
    # The Dev shape includes 15 imagined actions plus the bootstrap state.
    shape=(8*4,16,3)
    structural=jnp.broadcast_to(jnp.array([True,True,False]),shape)
    obs=dict(nsr_template_candidate_valid=structural,
             nsr_template_hold=jnp.broadcast_to(jnp.array([True,False,False]),shape))
    def support(weak):
        result=dict(rule_prob=jnp.broadcast_to(jnp.array([1.,.2,0.]),shape),
                    weakest_condition=weak,template_supported=structural)
        return threshold_templates({},result,obs,.5,recover=True)[0]
    weak=jnp.full(shape,.25)
    sampled=support(weak)['candidate_valid']
    # Only the rescore crosses the recovery boundary for two steps.
    rescored=support(weak.at[0,:2,1].set(.24999997))
    action=dict(plan=jnp.ones(shape[:-1],jnp.int32),_candidatevalid=sampled)
    pool,metrics=jax.jit(align_imagined_support)(rescored,action,structural)
    np.testing.assert_array_equal(pool['candidate_valid'],sampled)
    assert metrics['imag/recomputed_rejection_rate']==2/512
    assert metrics['imag/mask_disagreement_rate']==2/512
    assert metrics['imag/invalid_action_rate']==0
    validate_training_metrics(metrics)
    def loss(x):
        dist=Categorical(jnp.where(pool['candidate_valid'],x,-1e30))
        return -dist.logp(action['plan']).mean()
    value,grad=jax.value_and_grad(loss)(jnp.zeros(shape))
    assert np.isclose(value,np.log(2)) and grad[0,0,1]<0 and grad[0,0,2]==0


@pytest.mark.parametrize('slot,sampled',[(1,[True,False,False]),(0,[False]*3),
                                        (2,[True]*3),(-1,[True]*3),(3,[True]*3)])
def test_imagination_true_mask_violation_still_fails(slot,sampled):
    from c3_dreamerv3_graph_agent import align_imagined_support
    from train_c3_dreamerv3_official import validate_training_metrics
    structural=jnp.array([[[True,True,False]]])
    action=dict(plan=jnp.array([[slot]]),_candidatevalid=jnp.array([[sampled]]))
    _,metrics=align_imagined_support(dict(candidate_valid=structural),action,structural)
    assert metrics['imag/invalid_action_rate']==1
    with pytest.raises(FloatingPointError,match='escaped its sampling mask'):
        validate_training_metrics(metrics)


@pytest.mark.parametrize('recovery,receipts,guarded', [(True,True,False),(False,True,False),(True,False,False),(True,False,True)])
def test_c2_joint_update_and_policy(tmp_path, recovery, receipts, guarded):
    import elements
    from test_nsr_kb_learner import observations, KB_MODEL_SCHEMA
    from test_semantic_set_agent import spaces
    from c3_nsr_policy import COOPERATION_SCHEMA
    from c3_dreamerv3_graph_agent import SemanticSetAgent
    obs,targets=observations()
    obs['nsr_skill_avail'][..., 7] = 1.
    obs['nsr_skill_avail_known'][..., 7] = True
    targets['nsr_execution_label'][:, 0] = 1.
    cfg=dict(config(),nsr_recover_uncertain=recovery,teacher_bc_receipts=receipts,teacher_bc_scale=.03,teacher_bc_soft_targets=True,teacher_bc_filter_enabled=True,
             teacher_bc_anneal_updates=2,teacher_bc_final_scale=0.,kb_schema=KB_MODEL_SCHEMA,
             lambda_res=.5,failure_gain=2.,plan_tau=.5,plan_risk_weight=1.,plan_horizon=3,
             rerank_enabled=True,cooperation_schema=COOPERATION_SCHEMA,graph_decoder_rank=2,
             lightweight_decoder_units=16,logdir=str(tmp_path),seed=3,batch_size=1,batch_length=3,
             report_length=3,replica=0,replicas=1,jax=dict(platform='cpu',compute_dtype='float32',
                 prealloc=False,precompile=True,profiler=False,transfer_guard=False))
    if recovery:
        cfg.update(teacher_bc_partial=receipts,teacher_bc_filter_warmup_updates=1,
                   teacher_bc_interaction_weight=4.,plan_score_mode='geo',imag_fallback_topk=8)
    cfg.update(teacher_bc_guarded=guarded,final_risk_mode='bounded' if guarded else 'log')
    if guarded:
        cfg.update(nsr_policy_transition=True,nsr_transition=True,nsr_task_carry='hold_move',
                   nsr_spatial_carry='all_hold',dev_trace_future=True)
    agent=SemanticSetAgent(spaces(obs,2),{'plan':elements.Space(np.int32,(),0,5)},elements.Config(cfg))
    before=np.asarray(agent.params['dec/nodeprojection/kernel']).copy()
    data=dict(obs,**targets,plan=np.zeros((1,3),np.int32),teacher_mask=np.ones((1,3),bool),
              consec=np.zeros((1,3),np.int32),stepid=np.zeros((1,3,20),np.uint8))
    if recovery and receipts:
        data['bc_local_success']=np.zeros((1,3,3),bool)
    stream=iter(agent.stream(iter(lambda:dict(data),None)))
    carry=agent.init_train(1)
    scales=[]
    for _ in range(4):
        carry,_,metrics=agent.train(carry,next(stream))
        if metrics:
            scales.append(float(metrics['bc/effective_scale']))
            assert np.isfinite([float(v) for v in metrics.values()]).all()
    assert scales[0]>scales[1]>scales[2]==0
    if recovery:
        if receipts or guarded:
            assert metrics['bc/confirmed_interactions'] == 1
        else:
            assert 'bc/confirmed_interactions' not in metrics and 'bc/partial_rows' not in metrics
            assert metrics['bc/receipt_rejected']==metrics['bc/receipt_rescued']==0
        assert metrics['imag/nsr_choice_rate'] > 0
        assert metrics['imag/nsr_policy_entropy'] > 0
        assert metrics['imag/nsr_abs_policy'] > 0
        assert metrics['imag/invalid_action_rate'] == 0
    else:
        assert metrics['imag/nsr_fallback_hold'] == 1
        assert metrics['imag/nsr_abs_policy'] == 0
    print('recovery', recovery, {k:float(v) for k,v in metrics.items()
                                if k.startswith('imag/nsr') or k=='loss/policy'})
    assert not np.array_equal(before,np.asarray(agent.params['dec/nodeprojection/kernel']))
    current={k:v[:,0] for k,v in obs.items()}
    _,action,out=agent.policy(agent.init_policy(1),current,mode='eval')
    assert current['candidate_valid'][0,int(np.asarray(action['plan'])[0])]
    assert out['log/nsr_rerank_valid'].shape==(1,8)
    if guarded:
        from evaluate_c3_policy import rerank_trace
        assert out['log/nsr_rerank_future_trace'].shape==(1,8,2,3)
        trace=rerank_trace(out,current['nsr_candidate_skill'][0])
        assert trace and [r['step'] for r in trace[0]['future']]==[1,2]
    assert np.isfinite(out['log/nsr_decision_probability']).all()


def test_stress_gate_uses_all_cases_and_rechecks_decisions(tmp_path):
    from c3_nsr_stress import summarize
    from c3_nsr_experiments import stress_summary
    p=dict(protocol(),window=4,alternatives=['e'*64])
    (tmp_path/'commands.json').write_text(json.dumps(dict(protocol=p)))
    for arm in p['arms']:
        fault=PostAdmissionFault(p)
        for t in (0,1):
            fault.decide('g1','OPEN','door',t)
        choices=[dict(attempt=t<2,target_available=True,alternative_available=True,
                      alternative_chosen=t==2 and arm=='kb_residual') for t in range(3)]
        ev=summarize(p,fault.rows,attempted=2,alternatives_available=3)
        ev.update(decisions=choices,recovery=recovery(p,choices,fault.rows))
        report=dict(nsr_stress={'protocol':p,'arm':arm},checkpoint_agent_sha256='c',frozen_sha256='d',
                    episode_count=1,completion_rate=0.,episodes=[dict(steps=3,nsr_stress=ev)])
        out=tmp_path/arm
        out.mkdir()
        (out/'report.json').write_text(json.dumps(report))
    result=stress_summary(tmp_path)
    assert result['avoidance_gate_by_failures']=={'2':True,'3':False}
    ev['recovery']['2']['avoided']=False
    (out/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='recovery'):
        stress_summary(tmp_path)


@pytest.mark.parametrize("q", [-1., float("nan"), 2.])
def test_filtered_soft_labels_return_rejected_mass_to_demonstration(q):
    obs = nav()
    keep, target, audit = semantic_bc_policy(
        jnp.array([[0.,3.,0.,0.,0.,0.,0.]]), jnp.array([[2.,1.,q,0.,0.,0.,0.]]),
        obs, jnp.array([0]), jnp.array([True]), True, 0., True)
    assert keep[0] and audit["bc/nav_soft_count"] == int(q >= 1.)
    np.testing.assert_allclose(target.sum(), 1.)
    assert bool(target[0,2] > 0) == (q >= 1.)
    if not q >= 1.:
        assert target[0,0] == 1.


def test_uncertain_recovery_respects_capability_and_is_permutation_equivariant():
    from test_nsr_learner import nsr_observations
    from c3_condition_effect import imagined_template_pool
    x, _ = nsr_observations()
    obs = {k:jnp.asarray(v[:,0]) for k,v in x.items() if k.startswith('nsr_')}
    obs['nsr_skill_avail'] = jnp.ones_like(obs['nsr_skill_avail']).at[:,1,7].set(0)
    obs['nsr_skill_avail_known'] = jnp.ones_like(obs['nsr_skill_avail_known'])
    obs['nsr_template_mapped'] = obs['nsr_template_mapped'].at[:,3,2].set(False)
    prob = jnp.full_like(obs['nsr_entity_feasibility'], .5, dtype=jnp.float32)
    strict, _ = imagined_template_pool(obs, prob)
    assert strict['candidate_valid'].sum() == 1
    run = jax.jit(lambda x,p: imagined_template_pool(x,p,recover=True))
    pool, stats = run(obs, prob)
    assert stats['strict_empty'][0] and stats['recovered'][0] and not stats['fallback_hold'][0]
    np.testing.assert_array_equal(jnp.flatnonzero(pool['candidate_valid'][0]),[0,1])
    assert stats['max_rule'][0] == pytest.approx(.125)
    moved = {k:(v[:,::-1] if k.startswith('nsr_template_') else v) for k,v in obs.items()}
    np.testing.assert_array_equal(run(moved,prob)[0]['candidate_valid'],pool['candidate_valid'][:,::-1])
    blocked, reason = run(obs,prob.at[:,0,0,7,0].set(.02))
    assert reason['fallback_hold'][0] and blocked['candidate_valid'].sum() == 1
    assert not run(obs,jnp.ones_like(prob))[1]['recovered'][0]
    # No gradients through a deterministic HOLD-only distribution. A recovered
    # non-HOLD option must restore an actual policy gradient, not just a count.
    def loss(logits, valid):
        return -jax.nn.log_softmax(jnp.where(valid, logits, -1e30))[0,0]
    grad = jax.grad(loss)
    zeros = jnp.zeros_like(pool['candidate_valid'],dtype=jnp.float32)
    assert jnp.linalg.norm(grad(zeros,strict['candidate_valid'])) == 0
    assert jnp.linalg.norm(grad(zeros,pool['candidate_valid'])) > 0


def test_receipt_gate_uses_success_only_on_aligned_interactions():
    x = nav()
    obs = {k: jnp.repeat(jnp.asarray(v),6,axis=0) for k,v in x.items()}
    obs.update(is_last=jnp.array([0,0,0,0,1,0],bool),
               nsr_execution_mask=jnp.array([1,1,0,1,1,1],bool),
               nsr_execution_label=jnp.array([1,0,1,1,1,1],jnp.float32))
    logits = jnp.zeros((6,7)).at[:,1].set(1.)
    values = logits.at[1,4].set(2.)
    plan = jnp.array([4,4,4,0,4,6])
    keep, _, stats = semantic_bc_policy(logits,values,obs,plan,jnp.ones(6,bool),
                                        True,0.,True,use_receipts=True)
    np.testing.assert_array_equal(keep,[1,0,0,0,0,0])
    assert stats['bc/pick_count']==3 and stats['bc/pick_kept']==1
    assert stats['bc/receipt_rescued']==stats['bc/receipt_rejected']==1


def test_bc_row_weights_preserve_loss_scale_and_limit_gradient_ratio():
    from c3_dreamerv3_graph_agent import teacher_behavior_cloning
    def loss(x):
        return teacher_behavior_cloning(
            x,jnp.ones_like(x,bool),jnp.zeros(3,jnp.int32),jnp.array([1,1,0],bool),
            jnp.zeros(3,bool),row_weight=jnp.array([4.,1.,4.]))[0].mean()
    value, grad = jax.value_and_grad(loss)(jnp.zeros((3,2)))
    assert float(value) == pytest.approx(np.log(2))
    np.testing.assert_allclose(grad[0],4*grad[1])
    assert not grad[2].any()


def test_teacher_success_requires_same_execution_receipt(tmp_path):
    from c3_semantic_teacher import validate_receipt
    rows = dict(plan=[1], nsr_execution_mask=[True], nsr_execution_label=[1.])
    target = dict(schema='delivered_execution_target_v1', episode_id='e',
                  plan_id='p', requested_slot=1, before_step=0, delivered_step=1,
                  invalid_proposal=False, mask=True, label=1., receipt_sha256=['a'*64])
    (tmp_path/'execution_000000.json').write_text(json.dumps(target))
    validate_receipt(rows, 0, 'e', 'p', tmp_path)
    with pytest.raises(ValueError, match='receipt'):
        validate_receipt(rows, 0, 'e', 'other', tmp_path)
    with pytest.raises(ValueError, match='receipt'):
        validate_receipt(dict(rows, nsr_execution_label=[0.]), 0, 'e', 'p', tmp_path)


@pytest.mark.parametrize('warmup',[True,False])
def test_guarded_teacher_filters_failed_interactions_and_preserves_nav(warmup):
    obs = {k:jnp.repeat(jnp.asarray(v),4,axis=0) for k,v in nav().items()}
    obs.update(nsr_execution_mask=jnp.array([1,1,0,1],bool),
               nsr_execution_label=jnp.array([1,0,0,0],jnp.float32))
    logits = jnp.zeros((4,7)).at[:,1].set(1.)
    values = jnp.ones_like(logits).at[0,4].set(0.)
    keep, _, stats = semantic_bc_policy(logits,values,obs,jnp.array([4,4,4,0]),jnp.ones(4,bool),
        True,0.,True,guard_interactions=True,filter_active=not warmup)
    np.testing.assert_array_equal(keep,[1,0,1,1])
    assert stats['bc/receipt_rejected']==1
    assert stats['bc/receipt_rescued']==int(not warmup)
    assert stats['bc/unknown_interactions_kept']==stats['bc/failed_navigation_kept']==1
    assert stats['bc/pick_kept']==2 and stats['bc/pick_confirmed']==1
    assert stats['bc/open_confirmed']==0


def test_guarded_teacher_group_does_not_reward_wrong_executor_or_target():
    obs=nav()
    obs['nsr_candidate_skill'][0,:4]=[[5,0,3],[5,3,3],[5,4,3],[3,5,3]]
    obs.update(nsr_execution_mask=np.array([True]),nsr_execution_label=np.array([1.]))
    logits=jnp.zeros((1,7))
    _, dist, stats=semantic_bc_policy(logits,logits,obs,jnp.array([4]),jnp.array([True]),
                                      True,0.,True,guard_interactions=True)
    assert dist[0,0]>0 and dist[0,4]>=.8
    np.testing.assert_allclose(dist.sum(),1.)
    np.testing.assert_allclose(stats['bc/semantic_mass_sum'],2/6)
    np.testing.assert_array_equal(dist[0,jnp.array([1,2,3,5,6])],0.)


def test_bounded_risk_preserves_zero_and_only_changes_final_penalty():
    from evaluate_c3_policy import rerank_trace
    slots=jnp.array([[1,0,2]])
    scores={'execution_probability':jnp.array([[1.,.01,0.]])}
    forecast=jnp.array([[.5,0.,.9]])
    old=risk_adjusted_return(forecast,slots,scores,.25)
    new=risk_adjusted_return(forecast,slots,scores,.25,'bounded')
    assert old.argmax()==1 and new.argmax()==0
    assert old[0,2]==new[0,2] and new[0,2]<-10
    assert old[0,1]==new[0,1]==0
    trace=rerank_trace({'log/nsr_rerank_slots':slots,'log/nsr_rerank_forecast':forecast,
        'log/nsr_rerank_valid':np.array([[1,1,0]],bool),'log/nsr_rerank_value':new,
        'log/nsr_decision_probability':scores['execution_probability']},np.array([[0],[5],[7]]))
    assert [r['slot'] for r in trace]==[1,0] and trace[0]['skills']==['PICK']
    assert trace[0]['penalty']==pytest.approx(-.2475) and trace[1]['penalty']==0


@pytest.mark.parametrize('mode',['bounded','log'])
def test_bad_execution_probability_cannot_win_rerank(mode):
    scores={'execution_probability':jnp.array([[jnp.inf,-jnp.inf,jnp.nan,-.01,1.1,0.,1.]])}
    values=risk_adjusted_return(jnp.ones((1,7)),jnp.arange(7)[None],scores,.25,mode)
    np.testing.assert_array_equal(jnp.isfinite(values),[[False]*5+[True,True]])
    assert values[0,5]<0 and values[0,6]==1
