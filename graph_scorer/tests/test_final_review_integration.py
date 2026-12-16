"""Final-review producer/consumer regressions using real NPZ, Replay and CPU workers."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import os
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture
def audit_case(request):
    from test_holdout_audit_v2 import HoldoutAuditV2Tests
    case = HoldoutAuditV2Tests()
    request.addfinalizer(case.doCleanups)
    return case, case.fixture()


def pinned_teacher(case, fixture):
    from c3_evaluation_contract import pin_checkpoint
    from c3_training_provenance import teacher_generator
    root, dataset, replay, run, ts, hs, _ = fixture
    generator = root / 'generator'
    shutil.copytree(run, generator)
    (generator / 'ckpt/step1/done').write_text('done')
    teacher = case._teacher(root, ts, generator={'kind':'model_free'})
    record = pin_checkpoint(generator, teacher)
    meta = json.loads((teacher / 'manifest.json').read_text())
    meta.update(teacher_generator(record))
    (teacher / 'manifest.json').write_text(json.dumps(meta))
    return generator, teacher, record


@pytest.mark.parametrize('damage', [None, 'snapshot', 'config', 'record', 'source', 'missing_record', 'config_symlink'])
def test_teacher_owned_checkpoint_survives_source_retention(audit_case, damage):
    from c3_evaluation_contract import verify_checkpoint
    from prepare_c3_independent_holdout import finalize
    case, fixture = audit_case
    root, dataset, replay, run, ts, hs, _ = fixture
    generator, teacher, record = pinned_teacher(case, fixture)
    (generator / 'ckpt/step2').mkdir()
    (generator / 'ckpt/step2/agent.pkl').write_bytes(b'legitimate later checkpoint')
    (generator / 'ckpt/latest').write_text('step2')
    shutil.rmtree(generator / 'ckpt/step1')
    verify_checkpoint(record)
    if damage in ('snapshot', 'config'):
        path = Path(record['path']) / 'agent.pkl' if damage == 'snapshot' else Path(record['config_path'])
        path.chmod(0o644)
        path.write_bytes(b'modified snapshot')
    if damage in ('record', 'source'):
        saved = dict(record, **({'id':'another'} if damage == 'record' else {'source_run':str(run)}))
        (teacher / 'checkpoint_snapshot/record.json').write_text(json.dumps(saved))
    if damage == 'missing_record':
        (teacher / 'checkpoint_snapshot/record.json').unlink()
    if damage == 'config_symlink':
        Path(record['config_path']).unlink()
        Path(record['config_path']).symlink_to(generator / 'config.yaml')
    args = (dataset, ts, 1, [replay])
    kw = dict(holdout_spec=hs, source_runs=[run], teacher_datasets=[teacher])
    if damage:
        with pytest.raises(ValueError, match='checkpoint|snapshot|source'):
            finalize(*args, **kw)
    else:
        result = finalize(*args, **kw)['independence']
        assert result['status'] == 'verified'
        assert result['coverage']['source_runs'] == 2
        assert str((teacher / 'checkpoint_snapshot/record.json').resolve()) in result['evidence']
        assert str((Path(record['path']) / 'agent.pkl').resolve()) in result['evidence']
        assert str(Path(record['config_path']).resolve()) in result['evidence']
        # The pinned generator's training pool still participates in C5.
        info = json.loads((generator / 'integration.json').read_text())
        info['worker_spec'] = json.loads(hs.read_text())
        (generator / 'integration.json').write_text(json.dumps(info))
        with pytest.raises(ValueError, match='scene overlaps'):
            finalize(*args, **kw)


def teacher_fork_args(root):
    import elements
    from dreamerv3.main import make_replay
    from c3_training_provenance import sha256
    from train_c3_dreamerv3_official import ensure_menu_contract
    source = root / 'source'; source.mkdir()
    output = root / 'fork'; teacher = root / 'teacher'; teacher.mkdir()
    ensure_menu_contract(source)
    (source / 'ckpt/step1').mkdir(parents=True)
    (source / 'ckpt/latest').write_text('step1')
    (source / 'ckpt/step1/agent.pkl').write_bytes(b'checkpoint copied but never loaded')
    config = elements.Config(dict(logdir=str(source), batch_size=1, batch_length=2,
        consec_train=1, replay_context=0, replicas=1, replica=0,
        replay=dict(size=20, online=False, chunksize=4, fracs=dict(uniform=1.)),
        agent=dict(teacher_bc_scale=0.)))
    config.save(str(source / 'config.yaml'))
    rows = dict(is_first=np.array([1,0,0,0], bool), is_last=np.array([0,0,0,1], bool),
        is_terminal=np.array([0,0,0,1], bool), reward=np.zeros(4, np.float32),
        plan=np.zeros(4, np.int32), candidatevalid=np.ones((4,1), np.float32),
        candidates=np.zeros((4,36), np.float32))
    rows['candidates'].reshape(4,1,3,12)[:,:,:,4] = 1
    replay = make_replay(config, 'replay'); replay.save_wait = True
    try:
        for i in range(4):
            replay.add({k:v[i] for k,v in rows.items()})
        replay.save()
    finally:
        replay.workers.shutdown(wait=True)
    spec = root / 'train.json'
    spec.write_text(json.dumps(dict(worker_scenes=[dict(scene_id='train', scene=str(root / 'unused.glb'))])))
    np.savez(teacher / 'episode.npz',
        **{('plan' if k=='plan' else 'obs__'+k):v for k,v in rows.items()})
    episode = dict(scene_id='train', variant_id=None, episode_seed=11,
        spawn_center_xyz=[0,0,0], robot_spawns_xyz={'g1':[0,0,0]}, task_complete=True,
        crossings=0, file='episode.npz', sha256=sha256(teacher / 'episode.npz'),
        observations=4, transitions=3)
    (teacher / 'manifest.json').write_text(json.dumps(dict(
        schema='c3_training_teacher_replay_v1', source='training_scene_only',
        scene_id='train', worker_spec_sha256=sha256(spec),
        source_checkpoint_agent_sha256=sha256(source / 'ckpt/step1/agent.pkl'),
        source_checkpoint_config_sha256=sha256(source / 'config.yaml'), episodes=[episode])))
    return SimpleNamespace(output=output, worker_spec=spec, source_run=source,
        teacher_bc_scale=0., dataset=[teacher], min_crossings=0, min_up_crossings=0,
        min_down_crossings=0, required_teacher_skills={},
        upstream=Path(__file__).resolve().parents[2] / 'third_party/dreamerv3',
        mode='targeted', repeat=1)


@pytest.mark.parametrize('marker', ['valid', 'missing', 'wrong'])
def test_teacher_prepare_preserves_validated_menu_before_output(tmp_path, marker):
    from prepare_c3_teacher_replay import prepare
    from train_c3_dreamerv3_official import ensure_menu_contract
    args = teacher_fork_args(tmp_path)
    source = args.source_run / 'menu_contract.json'
    if marker == 'missing':
        source.unlink()
    elif marker == 'wrong':
        source.write_text('{"menu_contract_version":"legacy"}')
    if marker != 'valid':
        before = source.read_bytes() if source.exists() else None
        with pytest.raises(ValueError, match='menu contract'):
            prepare(args)
        assert not args.output.exists()
        assert (source.read_bytes() if source.exists() else None) == before
    else:
        prepare(args)
        ensure_menu_contract(args.output)
        assert (args.output / 'menu_contract.json').read_bytes() == source.read_bytes()


@pytest.mark.parametrize('semantic', [False, True])
@pytest.mark.parametrize('external_manifest', [False, True])
def test_train_resolves_original_spec_before_frozen_holdout_gate(audit_case, monkeypatch, semantic, external_manifest):
    import train_c3_dreamerv3_official as runner
    from c3_training_provenance import freeze_worker_spec
    from prepare_c3_independent_holdout import finalize
    _, fixture = audit_case
    root, dataset, replay, run, ts, hs, _ = fixture
    original = json.loads(ts.read_text())
    original['worker_scenes'] += json.loads(hs.read_text())['worker_scenes']
    original.update(exclude_scene_ids=['hold'], kwargs={},
                    qualification='habitat_observed_exploration')
    resolved = deepcopy(original)
    if external_manifest:
        # A previously resolved pool is immutable; resume checks its original
        # external input hashes without regenerating historic assignments.
        manifest = root / 'scene_manifest.json'
        manifest.write_text(json.dumps(dict(total_scenes=2, categories=[
            dict(name='general_physical',count=2,scenes=['train','hold'])])))
        original.pop('worker_scenes')
        original['scene_manifest'] = str(manifest)
    ts.write_text(json.dumps(original))
    if semantic:
        resolved['kwargs']['candidate_abi'] = 'semantic_v2'
    frozen = freeze_worker_spec(ts, run, resolved=resolved)
    (run / 'integration.json').write_text(json.dumps(dict(worker_spec=frozen, seed=1)))
    finalize(dataset, run / 'worker_spec.json', 1, [replay],
             holdout_spec=hs, source_runs=[run], teacher_datasets=[])
    class ReachedUpstream(Exception):
        pass
    def stop_at_upstream(path):
        raise ReachedUpstream()
    monkeypatch.setattr(runner, 'verify_upstream', stop_at_upstream)
    args = SimpleNamespace(nondeterministic_gpu=False, platform='cpu', worker_spec=ts,
        logdir=run, frozen_holdout=dataset, seed=1, independence_scope='scene_disjoint',
        upstream='unused', actor_type='semantic_set' if semantic else 'legacy_actor',
        slot_id_ablation=False, semantic_action_units=8, teacher_bc_scale=0.,
        candidate_td_scale=0., teacher_dataset=[], allow_contract_test=False)
    with pytest.raises(ReachedUpstream):
        runner.train(args)
    # Preserve the original path identity; switching CLI to the resolved file is not a workaround.
    args.worker_spec = run / 'worker_spec.json'
    with pytest.raises(ValueError, match='worker spec input'):
        runner.train(args)
    args.worker_spec = ts
    if external_manifest:
        contents = manifest.read_text()
        manifest.write_text(contents + ' ')
        with pytest.raises(ValueError, match='worker spec input'):
            runner.train(args)
        manifest.write_text(contents)
    original['kwargs']['max_plans'] = 16
    ts.write_text(json.dumps(original))
    with pytest.raises(ValueError, match='worker spec input'):
        runner.train(args)


def test_cpu_fixture_reset_and_transition_reach_trainer_replay_callback(tmp_path):
    import embodied
    import train_c3_dreamerv3_official as runner
    from c3_training_provenance import actual_reset
    worker_spec = dict(qualification='contract_test_only',
        factory='c3_dreamerv3_contract_fixture:make_env',
        kwargs=dict(output=str(tmp_path / 'runtime'), candidate_abi='semantic_v2'))
    default = Path('/home/aslam/c3/bin/c3-habitat-python')
    python = os.environ.get('WORKER_PYTHON',str(default) if default.is_file() else sys.executable)
    worker = runner.WorkerEnv(python, worker_spec, timeout=45, threads=1)
    replay = embodied.Replay(length=2, capacity=4, chunksize=2,
        directory=str(tmp_path / 'replay'), save_wait=True)
    try:
        callback = runner.replay_callback(replay, [worker], tmp_path,
            qualification='contract_test_only', preserve_teacher_mask=False)
        for reset in (True, False):
            row = worker.step(dict(reset=np.bool_(reset), plan=np.int32(0)))
            row['plan'] = np.int32(0)
            callback(row, 0)
        replay.save()
        assert len(replay) == 1
        assert not (tmp_path / 'reset_history.jsonl').exists()
        assert not (tmp_path / 'reset_identities.json').exists()
        with pytest.raises(ValueError, match='actual spawn'):
            actual_reset(worker.worker_info)
        physical = runner.replay_callback(replay, [worker], tmp_path,
            qualification='habitat_observed_exploration', preserve_teacher_mask=False)
        with pytest.raises(ValueError, match='actual spawn'):
            physical(dict(row,is_first=np.bool_(True)),0)
        assert len(replay) == 1
    finally:
        replay.workers.shutdown(wait=True)
        worker.close()


def trajectory(start=0, *, dtype=np.int32):
    return dict(is_first=np.array([True,False,False]), is_last=np.array([False,False,True]),
        plan=np.array([0,1,0],np.int32), x=np.arange(start,start+3,dtype=dtype),
        candidates=np.arange(3,dtype=np.int32)[:,None], candidatevalid=np.ones((3,1),bool),
        immutable_extra=np.array([[11],[12],[13]],np.int32))


def test_batch_replay_scan_distinct_needles_cross_chunks_once(tmp_path, monkeypatch):
    import c3_holdout_audit as audit
    first, second = trajectory(), trajectory(10)
    values = {k:np.concatenate([first[k],second[k]]) for k in first}
    values['plan'][2] = 99  # last observation's action was never executed
    values['dyn/deter'] = np.zeros((6,4096),np.float32)
    values['dyn/stoch'] = np.zeros((6,32,32),np.float32)
    np.savez_compressed(tmp_path/'t-a-b-2.npz', **{k:v[:2] for k,v in values.items()})
    np.savez_compressed(tmp_path/'t-b-0-4.npz', **{k:v[2:] for k,v in values.items()})
    negative = deepcopy(second); negative['immutable_extra'][1] += 1
    different_dtype = trajectory(dtype=np.int64)
    loads, keys = [], []
    original_load = np.load
    getitem = np.lib.npyio.NpzFile.__getitem__
    def load(path, *args, **kwargs):
        loads.append(str(path))
        return original_load(path,*args,**kwargs)
    def read(archive, key):
        keys.append(key)
        return getitem(archive,key)
    monkeypatch.setattr(audit.np,'load',load)
    monkeypatch.setattr(np.lib.npyio.NpzFile,'__getitem__',read)
    assert audit.replay_contains_trajectories(tmp_path,
        [first,second,negative,trajectory(50),different_dtype]) == [True,True,False,False,False]
    assert len(loads) == 2
    assert not {'dyn/deter','dyn/stoch'} & set(keys)
    # A fresh audit must re-read mutable files; there is no persistent cache.
    changed = dict(values); changed['x'] = values['x'].copy(); changed['x'][3] = 777
    np.savez(tmp_path/'t-b-0-4.npz', **{k:v[2:] for k,v in changed.items()})
    assert audit.replay_contains_trajectories(tmp_path,[second]) == [False]
    assert len(loads) == 4


@pytest.mark.parametrize('damage',['cycle','missing','immutable_shape','cache_shape'])
def test_batch_replay_scan_never_hides_invalid_tail_after_match(tmp_path, damage):
    from c3_holdout_audit import replay_contains_trajectories
    arrays = trajectory()
    np.savez(tmp_path/'t-a-0-3.npz',**arrays)
    other = trajectory(10)
    if damage=='cycle':
        np.savez(tmp_path/'t-b-c-3.npz',**other)
        np.savez(tmp_path/'t-c-b-3.npz',**other)
    elif damage=='missing':
        np.savez(tmp_path/'t-b-missing-3.npz',**other)
    else:
        other['immutable_extra' if damage=='immutable_shape' else 'dyn/deter'] = np.ones((2,4))
        np.savez(tmp_path/'t-b-0-3.npz',**other)
    with pytest.raises(ValueError,match='cyclic|successor|length'):
        replay_contains_trajectories(tmp_path,[arrays])


def test_audit_scans_replay_once_for_many_frozen_episodes(audit_case, monkeypatch):
    import c3_holdout_audit as audit
    from prepare_c3_independent_holdout import finalize, canonical_bytes
    import hashlib
    _, fixture = audit_case
    root,dataset,replay,run,ts,hs,_ = fixture
    manifest=json.loads((dataset/'manifest.json').read_text())
    template=manifest['episodes'][0]
    for i in range(1,5):
        path=dataset/f'episode_{i}.npz'
        with np.load(dataset/'episode.npz') as archive:
            arrays={k:archive[k] for k in archive.files}
        arrays['obs__x']=arrays['obs__x']+100*i
        np.savez(path,**arrays)
        manifest['episodes'].append(dict(template,file=path.name,
            episode_seed=3+i,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest.pop('frozen_sha256')
    manifest['frozen_sha256']=hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (dataset/'manifest.json').write_text(json.dumps(manifest))
    loads=[]
    original=np.load
    def load(path,*args,**kw):
        if Path(path).resolve().parent==replay.resolve():loads.append(str(path))
        return original(path,*args,**kw)
    monkeypatch.setattr(audit.np,'load',load)
    result=finalize(dataset,ts,1,[replay],holdout_spec=hs,source_runs=[run],teacher_datasets=[])
    assert result['independence']['episodes_checked']==5
    assert len(loads)==1


def test_contract_fixture_cannot_establish_formal_physical_c5(audit_case):
    _, fixture = audit_case
    _,_,_,_,ts,_,finalize = fixture
    spec=json.loads(ts.read_text())
    spec['qualification']='contract_test_only'
    ts.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='contract-test fixture'):
        finalize()


def test_resume_keeps_model_configuration_strict_during_description_correction(tmp_path):
    from train_c3_dreamerv3_official import write_or_verify_manifest
    from graph_scorer.c3.planning.action_space import MENU_CONTRACT_VERSION
    old=dict(menu_contract_version=MENU_CONTRACT_VERSION,actor_type='semantic_set',
        action_input='semantic_action_v2',
        action_proposal=dict(priority='interaction_coverage_then_target_diversity_then_actual_route_distance'),
        worker_spec=dict(kwargs=dict(candidate_abi='semantic_v2')))
    current=deepcopy(old)
    current['action_proposal']['priority']='interaction_coverage_then_bounded_atomic_treatment_then_target_diversity_then_actual_route_distance'
    path=tmp_path/'integration.json';path.write_text(json.dumps(old))
    write_or_verify_manifest(path,current)
    for key,value in [('actor_type','legacy_actor'),('action_input','legacy_slot')]:
        changed=deepcopy(current);changed[key]=value
        with pytest.raises(ValueError,match='resume experiment'):
            write_or_verify_manifest(path,changed)
    changed=deepcopy(current);changed['worker_spec']['kwargs']['candidate_abi']='legacy_v1'
    with pytest.raises(ValueError,match='resume experiment'):
        write_or_verify_manifest(path,changed)
