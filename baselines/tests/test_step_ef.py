import json
from pathlib import Path
import sys
from dataclasses import replace

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / 'legacy')]
from policy_adapter import ExperimentRequest, build_plan, AdapterUnavailable
from formal_protocol import file_sha256
from study import ARMS, SCHEMA, SUITES, read, write_once, key, matrix, verify_receipts


def inputs(tmp_path):
    train = tmp_path / 'train.json'
    write_once(train, dict(qualification='habitat_observed_exploration',
                           kwargs={'candidate_abi': 'semantic_v2'}))
    suites = {s: dict(parent_frozen_sha256=str(i+1)*64, episodes=(60,120)[i], max_segments=64)
              for i, s in enumerate(SUITES)}
    handoff = tmp_path / 'handoff.json'
    write_once(handoff, dict(accepted=True, suites=suites))
    protocol = tmp_path / 'study.json'
    write_once(protocol, dict(schema=SCHEMA, training_seeds=[1, 2, 3], budgets=[2000, 4000],
                               candidate_abi='semantic_v2', evaluation_gamma=.997, bc_scale=.03,
                               decoder_units=128, train_worker_spec_sha256=file_sha256(train),
                               teacher_manifest_sha256='a'*64, teacher_pool_sha256='b'*64,
                               handoff_sha256=file_sha256(handoff), suites=suites))
    return ExperimentRequest(method='ppo', phase='baseline', seed=1, steps=4000, suite='suite_ab',
                             worker_spec=train, protocol=protocol, protocol_sha256=file_sha256(protocol),
                             holdout=tmp_path/'MUST_NOT_BE_READ')


def plan(req):
    return build_plan(req, BASE.parent, git_sha='1234567')


def test_baseline_training_no_frozen_model_or_test_access(tmp_path):
    req = inputs(tmp_path)
    cmd = plan(req).command
    assert str(req.holdout) not in cmd and '--environment-seed' in cmd
    for changes in [dict(method='lift_nsr'), dict(stage='eval'), dict(seed=77), dict(steps=2000),
                    dict(method='nsr'), dict(phase='formal'), dict(suite='dev')]:
        with pytest.raises((ValueError, AdapterUnavailable)):
            plan(replace(req, **changes))
    (tmp_path/'handoff.json').write_text('{}')
    with pytest.raises(ValueError, match='SHA-256'):
        plan(req)


def test_semantic_arms_use_team_trainer(tmp_path):
    from train_c3_dreamerv3_official import argument_parser
    common = []
    for method, mode in ARMS.items():
        req = ExperimentRequest(method=method, worker_spec=tmp_path/'spec.json')
        req.worker_spec.write_text('{"kwargs":{}}')
        cmd = plan(req).command
        args = argument_parser().parse_args(cmd[3:])
        assert args.nsr_enabled and args.feasibility_mode == mode
        assert args.environment_seed == args.seed and not args.slot_id_ablation
        assert not args.nsr_kb_enabled and not args.nsr_rerank_enabled and not args.nsr_critic_summary
        common.append({k: v for k, v in vars(args).items() if k not in ('logdir', 'feasibility_mode')})
    assert common[0] == common[1] == common[2]
    with pytest.raises(AdapterUnavailable):
        plan(replace(req, method='no_feas', stage='openloop', checkpoint=tmp_path/'ckpt/id/agent.pkl'))
    cfg = tmp_path/'full.json'
    write_once(cfg, dict(kb=True, critic=True, filter_bc=False, horizon=3, anneal_updates=0))
    args = argument_parser().parse_args(plan(replace(req, method='lift_nsr', full_config=cfg)).command[3:])
    assert args.nsr_kb_enabled and args.nsr_rerank_enabled and args.nsr_plan_horizon == 3


@pytest.mark.parametrize('method', ['ppo_bc_same_teacher', 'mappo_bc'])
def test_bc_gradients_and_checkpoint(tmp_path, method):
    import train_c3_ppo_baseline as ppo
    import optax
    import jax.numpy as jnp
    import jax
    rng = np.random.default_rng(27)
    x = rng.normal(size=(4, 5, 700)).astype('float32')
    x[:, 2] = x[:, 1]
    mask = np.ones((4, 5), np.float32)
    mask[:, -1] = 0
    params = ppo.init_baseline(2, x.shape[-1], 8, method)
    lp, prob, value = ppo.forward(params, x, mask)
    np.testing.assert_allclose(prob.sum(-1), 1., atol=1e-6)
    assert not np.asarray(prob[:, -1]).any()
    order = [4,2,3,0,1]
    np.testing.assert_allclose(ppo.forward(params, x[:, order], mask[:, order])[1],
                               prob[:, order], atol=1e-6)
    rows = [dict(context=a, valid=m, action=0, logp_old=float(l[0]), reward=.25, last=False,
                 next_context=a, next_valid=m) for a, m, l in zip(x,mask,lp)]
    batch = ppo.build_update_batch([rows], params, .99)
    batch.update(advantage=jnp.zeros(4), teacher=(x,mask,jnp.ones(4, jnp.int32)), bc_scale=.1)
    opt = optax.adam(1e-3)
    updated, state, loss, aux = ppo.make_update(opt, 0., .2)(params,opt.init(params),batch)
    assert np.isfinite(loss) and aux[-1] > 0
    actor = 'robots' if method == 'mappo_bc' else 'policy'
    assert ppo.tree_l2_diff(params[actor], updated[actor]) > 0
    ppo.save_checkpoint(tmp_path, updated, state, 4, 1, rng, [], {'algorithm':method})
    _, loaded = ppo.load_checkpoint(tmp_path/'ckpt')
    assert ppo.tree_l2_diff(updated,loaded['params']) == 0


def test_projection_and_generator_hash(tmp_path, monkeypatch):
    from teacher_view import KB_FIELDS, project, verify_view
    from c3_holdout_audit import _semantic_generator
    import c3_semantic_teacher
    source, base = tmp_path/'full', tmp_path/'base'
    source.mkdir()
    for name in ('worker_spec.json', 'collector_selected_worker.json'):
        write_once(source/name, {})
    frame = source/'context/frame_000000.npz'
    frame.parent.mkdir()
    np.savez(frame, test=[1])
    write_once(frame.with_suffix('.json'), {'test':True})
    write_once(source/'bindings.json', [dict(frame_file=str(frame.relative_to(source)),
                                               frame_sha256=file_sha256(frame))])
    np.savez(source/'episode.npz', plan=[2], **{k:[1] for k in KB_FIELDS})
    scripts = BASE.parent/'graph_scorer/scripts'
    generator = dict(kind='model_free', actor='choose_observed_plan', seed=1,
                     actor_source_sha256=file_sha256(scripts/'evaluate_c3_world_model.py'),
                     collector_source_sha256=file_sha256(scripts/'collect_c3_semantic_teacher.py'))
    meta = dict(schema='c3_semantic_teacher_replay_v1', generator=generator,
                worker_spec_sha256=file_sha256(source/'worker_spec.json'),
                selected_worker_sha256=file_sha256(source/'collector_selected_worker.json'),
                episodes=[dict(file='episode.npz', sha256=file_sha256(source/'episode.npz'),
                               bindings_file='bindings.json', bindings_sha256=file_sha256(source/'bindings.json'))])
    write_once(source/'manifest.json', meta)
    project(source, base)
    assert read(base/'context/frame_000000.json') == {'test':True}
    with np.load(base/'episode.npz') as rows:
        assert rows.files == ['plan'] and rows['plan'][0] == 2
    monkeypatch.setattr(c3_semantic_teacher, 'validate_semantic_dataset', lambda *args: None)
    evidence = {}
    assert _semantic_generator(meta, base, evidence)['kind'] == 'model_free'
    assert len(evidence) == 4
    focused=dict(generator, actor='choose_interaction_plan')
    with pytest.raises(ValueError, match='provenance changed'):
        _semantic_generator(dict(meta, generator=focused), base, {})
    focused['actor_source_sha256']=focused['collector_source_sha256']
    assert _semantic_generator(dict(meta, generator=focused), base, {})['kind']=='model_free'
    generator['collector_source_sha256'] = 'a'*64
    with pytest.raises(ValueError, match='provenance changed'):
        _semantic_generator(meta, base, {})
    np.savez(base/'episode.npz', plan=[3])
    view = read(base/'manifest.json')
    view['episodes'][0]['sha256'] = file_sha256(base/'episode.npz')
    (base/'manifest.json').write_text(json.dumps(view))
    with pytest.raises(ValueError, match='trajectory changed'):
        verify_view(base, source, file_sha256(source/'manifest.json'))


def test_claim_precedes_dataset_access(tmp_path, monkeypatch):
    from run_yuexin_experiment import prepare_evaluation
    from types import SimpleNamespace
    import study
    req = replace(inputs(tmp_path), suite='suite_a', stage='eval', phase='formal', method='priority')
    calls = []
    run = SimpleNamespace(request=req, run_id='first', run_dir=tmp_path,
                          formal_binding={'protocol_sha256':req.protocol_sha256})
    def validate(request, protocol, binding):
        calls.append(request.suite)
        raise ValueError('bad input')
    monkeypatch.setattr(study,'validate_suite',validate)
    with pytest.raises(ValueError, match='bad input'):
        prepare_evaluation(run)
    run.run_id = 'repeat'
    with pytest.raises(FileExistsError):
        prepare_evaluation(run)
    assert calls == ['suite_a']


def test_paired_tables(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace
    import study_reports as reports
    req = inputs(tmp_path)
    p = read(req.protocol)
    for suite in p['suites'].values():
        suite['episodes'] = 2  # synthetic table fixture only
    lock = dict(stage='F', protocol_sha256=req.protocol_sha256, runs={})
    path = tmp_path/'experiment_manifest.json'
    write_once(path, lock)
    args = SimpleNamespace(protocol=req.protocol, protocol_sha256=req.protocol_sha256,
                           release=path, release_sha256=file_sha256(path), output=tmp_path/'tables')
    with pytest.raises(ValueError, match='矩阵'):
        reports.tables(args,p)
    monkeypatch.setattr(reports,'verify_receipts',lambda *args: None)
    def result(args, lock, suite, stage, method, seed, steps, sources):
        if stage == 'openloop':
            return {}
        values = np.full((2,len(reports.METRICS)), seed + int(method=='nsr'))
        return values, [['scene1'],['scene2']]
    monkeypatch.setattr(reports, 'read_result', result)
    reports.tables(args,p)
    def rows(name):
        with (args.output/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    assert len(rows('main')) == 14 and len(rows('sample_efficiency')) == 16
    assert len(rows('per_scene')) == 48
    for row in rows('paired_ci'):
        assert float(row['low']) == float(row['high']) == int(row['target']=='nsr')
    assert len(read(args.output/'table_provenance.json')['outputs']) == 5
    report = dict(episode_count=1, episodes=[dict(scene_id='other')])
    with pytest.raises(ValueError, match='场景'):
        reports.episode_values(report, [['scene1',None,None,None]])


def test_step_e_receipts_and_f_training_gate(tmp_path, monkeypatch, capsys):
    import study
    import study_reports as reports
    from c3_nsr_evaluation import runtime_binding
    from formal_protocol import record_training_completion
    from types import SimpleNamespace
    request = inputs(tmp_path)
    protocol = read(request.protocol)
    teacher = tmp_path/'teacher'
    teacher.mkdir()
    pool = tmp_path/'pool.json'
    write_once(teacher/'manifest.json', {})
    write_once(pool, {})
    protocol.update(teacher_manifest_sha256=file_sha256(teacher/'manifest.json'),
                    teacher_pool_sha256=file_sha256(pool))
    request.protocol.write_text(json.dumps(protocol))
    request = replace(request, protocol_sha256=file_sha256(request.protocol))
    reports.print_matrix(protocol)
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 1 + 33 + 72 + 24
    cfg = tmp_path/'full.json'
    write_once(cfg, dict(kb=False,critic=True,filter_bc=True,horizon=3,anneal_updates=10))
    runs = []
    for method, seed, steps in matrix(protocol,study.BASELINES):
        kwargs = {} if method=='ppo' else dict(teacher=teacher,teacher_pool=pool)
        run_plan = plan(replace(request, method=method, seed=seed, steps=steps,
                                output_root=tmp_path, **kwargs))
        run = run_plan.run_dir
        runs.append(run)
        (run/'ckpt').mkdir(parents=True)
        (run/'ckpt/latest').write_text('final')
        if method == 'no_feas':
            (run/'ckpt/final').mkdir()
            (run/'ckpt/final/done').touch()
            (run/'ckpt/final/agent.pkl').write_bytes(b'world')
            for name in ('config.yaml','nsr_parameter_counts.json','worker_spec.json',
                         'action_input_schema.json','nsr_schema.json'):
                write_once(run/name, {})
            write_once(run/'lineage.json',dict(source_datasets=[
                dict(manifest_sha256=protocol['teacher_manifest_sha256'])]))
            integration = dict(nsr=dict(feasibility_mode='no_feas'))
            integration['nsr_evaluation_binding'] = runtime_binding({},integration)
            write_once(run/'integration.json',integration)
        else:
            (run/'ckpt/final.pkl').write_bytes(b'policy')
        write_once(run/'result.json',dict(steps=steps,new_steps=steps,trained=True,
            qualification='habitat_observed_exploration',algorithm=method,teacher_rows=3,
            teacher_sha256=protocol['teacher_manifest_sha256'],teacher_bc=dict(total_teacher_rows=3)))
        write_once(run/'run_manifest.json',run_plan.manifest())
        (run/'console.log').write_text('test')
        record_training_completion(run_plan)
    # Only Git tag resolution is simulated. All receipt and runtime hashes are real.
    monkeypatch.setattr(reports,'freeze_commit',lambda *a:'abc')
    monkeypatch.setattr(study,'freeze_commit',lambda *a:'abc')
    lock = tmp_path/'step_e.json'
    reports.seal(SimpleNamespace(stage='E', protocol_sha256=request.protocol_sha256,
                                 full_config=cfg, run=runs, output=lock),protocol)
    f = replace(request,phase='formal',method='m2_blackbox',frozen_tag=study.TAG,release=lock,
                release_sha256=file_sha256(lock),teacher=teacher,teacher_pool=pool)
    assert 'blackbox' in plan(f).command
    assert '--nsr-critic-summary' in plan(replace(f,method='lift_nsr',full_config=cfg)).command
    (runs[0]/'console.log').write_text('modified')
    with pytest.raises(ValueError,match='SHA-256'):
        plan(f)


def test_opening_bound_to_release_and_not_pending(tmp_path):
    from study import opening_approval
    path = tmp_path/'opening.json'
    record = dict(status='pending', approved_by='reviewer', protocol_sha256='a'*64,
                  experiment_manifest_sha256='b'*64)
    write_once(path, record)
    with pytest.raises(ValueError):
        opening_approval(path, 'a'*64, 'b'*64)
    path.write_text(json.dumps(dict(record,status='approved')))
    assert opening_approval(path, 'a'*64, 'b'*64) == file_sha256(path)
    with pytest.raises(ValueError):
        opening_approval(path, 'a'*64, 'c'*64)


def test_no_partial_suite_or_missing_lift_budget(tmp_path):
    req = inputs(tmp_path)
    p = read(req.protocol)
    assert len(list(matrix(p, {'lift_nsr'}))) == 6
    p['suites']['suite_b']['episodes'] = 10
    req.protocol.write_text(json.dumps(p))
    with pytest.raises(ValueError, match='120'):
        plan(replace(req,protocol_sha256=file_sha256(req.protocol)))


def test_opt_in_registered_graph_is_separate_and_teacher_free(tmp_path,monkeypatch,capsys):
    import study
    import study_reports
    from c3_d1_repair import WORKER_OPTIONS
    from train_c3_dreamerv3_official import argument_parser
    req=inputs(tmp_path)
    protocol=dict(read(req.protocol),budgets=[2000,5000,10000],inference_profiles=study.D1_PROFILES)
    study_reports.print_matrix(protocol)
    rows=capsys.readouterr().out.splitlines()
    assert sum(',train,suite_ab,dreamerv3_graph,' in r for r in rows)==3
    assert sum(',eval,suite_a,no_feas,' in r for r in rows)==9
    with pytest.raises(ValueError): study.study_methods(dict(protocol,inference_profiles={'lift_nsr':'packed'}))
    with pytest.raises(ValueError): study.check_executor(protocol,read(req.worker_spec))
    worker=read(req.worker_spec)
    worker['kwargs'].update(WORKER_OPTIONS)
    req.worker_spec.write_text(json.dumps(worker))
    protocol.update(train_worker_spec_sha256=file_sha256(req.worker_spec))
    req.protocol.write_text(json.dumps(protocol))
    lock=tmp_path/'release.json'
    write_once(lock,dict(protocol_sha256=file_sha256(req.protocol),frozen_commit='1234567',
                         stage='E',full_config_sha256='f'*64))
    graph=replace(req,phase='formal',method='dreamerv3_graph',steps=10000,frozen_tag=study.TAG,
                  protocol_sha256=file_sha256(req.protocol),release=lock,release_sha256=file_sha256(lock))
    monkeypatch.setattr(study,'freeze_commit',lambda *args:'1234567')
    monkeypatch.setattr(study,'verify_receipts',lambda *args:None)
    train=plan(graph)
    args=argument_parser().parse_args(train.command[3:])
    assert train.formal_binding['inference_profile']=='graph_sample'
    assert args.frozen_holdout is None and not args.teacher_sampling_enabled and not args.teacher_dataset
    assert args.compute_dtype=='float32' and args.opt_warmup==22 and not args.nsr_enabled
    assert str(graph.holdout) not in train.command
    from policy_adapter import _command,METHODS
    for method,profile in study.D1_PROFILES.items():
        ev=replace(graph,method=method,stage='eval',suite='suite_a',checkpoint=tmp_path/'ckpt/id/agent.pkl',
                   eval_spec=tmp_path/'spec')
        binding=dict(inference_profile=profile,episodes=60,max_segments=64,evaluation_gamma=.997,
                     checkpoint_sha256='c'*64,config_sha256='a'*64)
        cmd=_command(ev,METHODS[method],BASE.parent,tmp_path,binding)
        assert cmd[cmd.index('--policy-profile')+1]==profile
        assert cmd[cmd.index('--action-selection')+1]==('greedy' if method=='lift_nsr' else 'sampled')
        assert '--require-independent' in cmd and '--dev-d1-final' not in cmd
    from d1_dev import config_for,final_schedule
    cfg=tmp_path/'config.json'
    write_once(cfg,config_for(BASE.parent,final_schedule()))
    full=replace(graph,method='lift_nsr',full_config=cfg,teacher=tmp_path/'teacher',teacher_pool=tmp_path/'pool')
    command=_command(full,METHODS['lift_nsr'],BASE.parent,tmp_path,
                     dict(inference_profile='search_packed',bc_scale=.4,decoder_units=128))
    args=argument_parser().parse_args(command[3:])
    assert args.registered_h3 and not args.dev_d1_final and not args.dev_d1_repair
    assert args.nsr_plan_horizon==3 and args.compute_dtype=='float32'
