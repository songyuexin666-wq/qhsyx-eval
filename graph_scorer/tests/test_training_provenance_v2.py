import hashlib
import json
from pathlib import Path
import numpy as np
import pytest


def test_frozen_spec_survives_loader_change_and_rejects_input_change(tmp_path, monkeypatch):
    from c3_training_provenance import freeze_worker_spec
    import train_c3_dreamerv3_official as runner
    original = tmp_path / 'input.json'
    manifest = tmp_path / 'pool.json'
    manifest.write_text('{}')
    original.write_text(json.dumps(dict(scene_manifest=str(manifest), kwargs={})))
    monkeypatch.setattr(runner, '_scene_pool', lambda spec: [dict(scene_id='one', scene='one.glb', taskir={'x':1})])
    out = tmp_path / 'run'; out.mkdir()
    first = freeze_worker_spec(original, out)
    assert 'scene_manifest' not in first
    monkeypatch.setattr(runner, '_scene_pool', lambda spec: [dict(scene_id='changed')])
    assert freeze_worker_spec(original, out) == first
    manifest.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='input'):
        freeze_worker_spec(original, out)


def test_lineage_preserves_consumed_dataset_with_controls_disabled(tmp_path):
    from c3_training_provenance import ensure_lineage
    dataset = tmp_path/'teacher'; dataset.mkdir()
    (dataset/'manifest.json').write_text('{"episodes":[]}')
    run = tmp_path/'run'; run.mkdir()
    doc = ensure_lineage(run, [dataset])
    assert ensure_lineage(run, []) == doc
    (dataset/'manifest.json').write_text('{"episodes":[1]}')
    with pytest.raises(ValueError, match='hash'):
        ensure_lineage(run, [])
    other = tmp_path/'old'; (other/'ckpt').mkdir(parents=True)
    (other/'ckpt'/'latest').write_text('old')
    with pytest.raises(ValueError, match='lineage'):
        ensure_lineage(other, [])


def test_reset_history_survives_replay_eviction(tmp_path):
    from c3_training_provenance import append_reset, publish_reset_identities
    sid = np.arange(20, dtype=np.uint8)
    reset = dict(scene_id='s', episode_seed=7, spawn_center_xyz=[1.,2.,3.],
                 robot_spawns_xyz={'g1':[1.,2.,3.], 'go2':[2.,2.,3.], 'wheeled':[3.,2.,3.]})
    append_reset(tmp_path, reset, sid)
    replay=tmp_path/'replay'; replay.mkdir()
    np.savez(replay/'chunk.npz', is_first=np.array([False]), stepid=np.array([sid]))
    doc=publish_reset_identities(tmp_path)
    assert doc['resets'] == []
    assert Path(doc['history']['path']).read_text().count('\n') == 1
    assert doc['history']['sha256'] == hashlib.sha256(Path(doc['history']['path']).read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='actual spawn'):
        append_reset(tmp_path, dict(scene_id='s', episode_seed=9), sid)



def test_trajectory_fingerprint_ignores_only_pinned_rssm_caches():
    from c3_holdout_audit import normalized_trajectory_fingerprint
    rows = dict(is_first=np.array([True, False]), is_last=np.array([False,True]),
        plan=np.array([0,0], np.int32), candidatevalid=np.ones((2,1),np.float32),
        candidates=np.ones((2,36),np.float32), **{'dyn/deter':np.zeros((2,4),np.float32),
        'dyn/stoch':np.zeros((2,2,2),np.float32), 'immutable_extra':np.ones((2,1),np.int32)})
    changed = dict(rows, **{'dyn/deter':np.ones((2,4),np.float32)})
    assert normalized_trajectory_fingerprint(rows) == normalized_trajectory_fingerprint(changed)
    changed['immutable_extra'] = np.zeros((2,1), np.int32)
    assert normalized_trajectory_fingerprint(rows) != normalized_trajectory_fingerprint(changed)



def _b_fixture(request):
    from test_holdout_audit_v2 import HoldoutAuditV2Tests
    helper = HoldoutAuditV2Tests()
    request.addfinalizer(helper.doCleanups)
    root, dataset, replay, run, ts, hs, finalize = helper.fixture()
    training, held = json.loads(ts.read_text()), json.loads(hs.read_text())
    training['worker_scenes'][0]['taskir'] = dict(schema_version='taskir_v3', subtasks=[dict(id='a', type='explore_flat')])
    held['worker_scenes'][0]['taskir'] = dict(schema_version='taskir_v3', subtasks=[dict(id='b', type='explore_rough')])
    held['worker_scenes'][0]['scene'] = training['worker_scenes'][0]['scene']
    ts.write_text(json.dumps(training)); hs.write_text(json.dumps(held))
    (run/'integration.json').write_text(json.dumps(dict(worker_spec=training,seed=1)))
    manifest=json.loads((dataset/'manifest.json').read_text()); manifest.pop('frozen_sha256')
    manifest['worker_spec_sha256']=hashlib.sha256(hs.read_bytes()).hexdigest()
    manifest['frozen_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    (dataset/'manifest.json').write_text(json.dumps(manifest))
    helper._reset_evidence(run)
    return run, replay, finalize


@pytest.mark.parametrize('damage', ['missing_history', 'tampered_history', 'missing_view', 'v1'])
def test_b_rejects_incomplete_actual_reset_evidence(request, damage):
    run, replay, finalize = _b_fixture(request)
    doc=json.loads((run/'reset_identities.json').read_text())
    if damage == 'missing_history': doc.pop('history')
    elif damage == 'tampered_history': (run/'reset_history.jsonl').write_text('{}\n')
    elif damage == 'missing_view': doc['resets'] = []
    else: doc['schema']='c3_reset_identities_v1'
    (run/'reset_identities.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError): finalize('task_disjoint')


def test_b_checks_evicted_reset_history_and_accepts_empty_current_view(request):
    from c3_training_provenance import append_reset, publish_reset_identities
    run, replay, finalize = _b_fixture(request)
    path=next(replay.glob('*.npz'))
    with np.load(path) as archive: arrays={k:archive[k] for k in archive.files}
    arrays['is_first'][:]=False
    np.savez(path, **arrays)
    assert publish_reset_identities(run)['resets'] == []
    finalize('task_disjoint')
    append_reset(run, dict(scene_id='train', episode_seed=3, spawn_center_xyz=[0,0,0],
                          robot_spawns_xyz={'g1':[0,0,0]}), np.arange(100,120,dtype=np.uint8))
    publish_reset_identities(run)
    with pytest.raises(ValueError, match='history'):
        finalize('task_disjoint')


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_real_replay_records_actual_stepids_across_chunk_and_eviction(compression, tmp_path):
    import embodied
    from c3_training_provenance import add_replay_row, publish_reset_identities
    replay=embodied.Replay(compression=compression, length=2, capacity=3, chunksize=2, directory=str(tmp_path/'replay'))
    replay.save_wait=True
    reset=dict(scene_id='s',episode_seed=1,spawn_center_xyz=[0,0,0],robot_spawns_xyz={'g1':[0,0,0]})
    for i in range(12):
        add_replay_row(replay, dict(is_first=np.bool_(i%3==0), is_last=np.bool_(i%3==2),
                                   plan=np.int32(0)), 0, run=tmp_path, reset=dict(reset,episode_seed=i//3))
    replay.save()
    doc=publish_reset_identities(tmp_path, replay)
    history=[json.loads(line) for line in (tmp_path/'reset_history.jsonl').read_text().splitlines()]
    assert len(history)==4 and len({row['stepid'] for row in history})==4
    observed=[]
    for path in (tmp_path/'replay').glob('*.npz'):
        with np.load(path) as archive:
            observed.extend(archive['stepid'][i].tobytes().hex() for i in np.flatnonzero(archive['is_first']))
    assert sorted(observed)==sorted(row['stepid'] for row in doc['resets'])
    replay.workers.shutdown(wait=True)



@pytest.mark.parametrize('tamper', [None, 'x', 'plan', 'immutable_extra'])
@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_actual_teacher_import_and_mutable_cache_pass_c5(compression, request, tamper):
    import embodied
    import elements
    import shutil
    from test_holdout_audit_v2 import HoldoutAuditV2Tests
    from c3_training_provenance import (ensure_lineage, teacher_generator, import_scratch_teachers,
        publish_reset_identities, sha256)
    from prepare_c3_independent_holdout import finalize
    helper=HoldoutAuditV2Tests(); request.addfinalizer(helper.doCleanups)
    root, holdout, _, source, ts, hs, _ = helper.fixture()
    teacher=root/'teacher'; teacher.mkdir()
    obs=dict(is_first=np.array([True,False]),is_last=np.array([False,True]),
             is_terminal=np.array([False,True]),reward=np.array([0.,1.],np.float32),
             x=np.array([9,10],np.int32),candidates=np.ones((2,72),np.float32),
             candidatevalid=np.ones((2,2),np.float32))
    extras={'dyn/deter':np.zeros((2,4),np.float32),'dyn/stoch':np.zeros((2,2,2),np.float32),
            'immutable_extra':np.ones((2,1),np.int32)}
    arrays={f'obs__{k}':v for k,v in obs.items()}
    arrays.update({f'extra__{k}':v for k,v in extras.items()})
    arrays['plan']=np.zeros(2,np.int32)
    episode=teacher/'episode.npz'; np.savez_compressed(episode,**arrays)
    metadata=dict(file=episode.name,sha256=sha256(episode), observations=2,transitions=1,
                  scene_id='train',episode_seed=17,spawn_center_xyz=[1,0,0],robot_spawns_xyz={'g1':[1,0,0]})
    (teacher/'manifest.json').write_text(json.dumps(dict(worker_spec_path=str(ts),worker_spec_sha256=sha256(ts),
        **teacher_generator(),episodes=[metadata])))
    run=root/'scratch'; run.mkdir(); ensure_lineage(run,[teacher])
    shutil.copytree(source/'ckpt',run/'ckpt')
    shutil.copy2(source/'config.yaml',run/'config.yaml')
    shutil.copy2(source/'integration.json',run/'integration.json')
    replay=embodied.Replay(compression=compression, length=2,capacity=8,chunksize=2,directory=str(run/'replay'),save_wait=True)
    spaces={k:elements.Space(v.dtype,v.shape[1:]) for k,v in obs.items()}
    ext={k:elements.Space(v.dtype,v.shape[1:]) for k,v in extras.items()}
    import_scratch_teachers(replay,[teacher],spaces,ext,run)
    chunk=next(chunk for chunk in replay.chunks.values() if chunk.length==2)
    replay.update({'stepid':chunk.slice(0, 2, ['stepid'])['stepid'][None],
                   'dyn/deter':np.ones((1,2,4),np.float32),
                   'dyn/stoch':np.ones((1,2,2,2),np.float32)})
    replay.save(); replay.workers.shutdown(wait=True)
    publish_reset_identities(run, replay)
    path=next((run/'replay').glob('*.npz'))
    with np.load(path) as archive: stored={k:archive[k] for k in archive.files}
    assert stored['dyn/deter'].any()
    if tamper:
        stored[tamper]=stored[tamper].copy(); stored[tamper][0]+=1
        np.savez(path,**stored)
        inventory=json.loads((run/'replay_inventory.json').read_text())
        inventory['chunks'][0].update(sha256=sha256(path), bytes=path.stat().st_size)
        (run/'replay_inventory.json').write_text(json.dumps(inventory))
        with pytest.raises(ValueError,match='unexplained teacher'):
            finalize(holdout,ts,1,[run/'replay'],holdout_spec=hs,source_runs=[run],teacher_datasets=[])
    else:
        result=finalize(holdout,ts,1,[run/'replay'],holdout_spec=hs,source_runs=[run],teacher_datasets=[])
        assert result['independence']['status']=='verified'
        assert (run/'teacher_imports.json').is_file()



@pytest.mark.parametrize('damage', [None, 'delete_middle', 'delete_tail_chunk', 'extra', 'hash', 'nonempty_tail', 'undeclared'])
@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_real_replay_inventory_accepts_only_recorded_empty_tails(compression, tmp_path, damage):
    import embodied
    from c3_training_provenance import publish_replay_inventory, verify_replay_inventory
    from c3_holdout_audit import replay_contains_trajectory
    replay=embodied.Replay(compression=compression, length=2,capacity=20,chunksize=2,directory=str(tmp_path/'replay'),save_wait=True)
    for i in range(6):
        replay.add(dict(is_first=np.bool_(i==0),is_last=np.bool_(i==5),plan=np.int32(0),
                        x=np.int32(i),candidates=np.ones(3,np.float32),candidatevalid=np.ones(1,np.float32)))
    replay.save(); replay.workers.shutdown(wait=True)
    doc=publish_replay_inventory(tmp_path,replay)
    files=sorted((tmp_path/'replay').glob('*.npz'))
    if damage in ('delete_middle','delete_tail_chunk'): files[1 if damage=='delete_middle' else -1].unlink()
    elif damage=='extra': (tmp_path/'replay'/'extra.npz').write_bytes(files[0].read_bytes())
    elif damage=='hash': doc['chunks'][0]['sha256']='0'*64
    elif damage=='nonempty_tail': doc['open_tails'][0]['length']=1
    elif damage=='undeclared': doc['open_tails']=[]
    (tmp_path/'replay_inventory.json').write_text(json.dumps(doc))
    if damage:
        with pytest.raises(ValueError): verify_replay_inventory(tmp_path)
        return
    tails=verify_replay_inventory(tmp_path)
    needle=dict(is_first=np.array([True,False]),is_last=np.array([False,True]),plan=np.zeros(2,np.int32),
                x=np.array([50,51],np.int32),candidates=np.ones((2,3),np.float32),candidatevalid=np.ones((2,1),np.float32))
    with pytest.raises(ValueError,match='successor'): replay_contains_trajectory(tmp_path/'replay',needle)
    assert not replay_contains_trajectory(tmp_path/'replay',needle,terminal_successors=tails)


def test_selected_asset_failure_is_recorded_and_closed(tmp_path):
    from c3_training_provenance import freeze_worker_spec
    source=tmp_path/'spec.json'
    source.write_text(json.dumps(dict(qualification='habitat_observed_exploration',kwargs={},
        worker_scenes=[dict(scene_id='required',scene=str(tmp_path/'missing.glb'))])))
    with pytest.raises((OSError,ValueError)):
        freeze_worker_spec(source,tmp_path)
    assert json.loads((tmp_path/'asset_failure.json').read_text())['scene_id']=='required'



@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_real_replay_inventory_retains_empty_tail_after_resume(compression, tmp_path):
    import embodied
    from c3_training_provenance import publish_replay_inventory, verify_replay_inventory
    def new():
        return embodied.Replay(compression=compression, length=2,capacity=20,chunksize=2,directory=str(tmp_path/'replay'),save_wait=True)
    replay=new()
    for i in range(2): replay.add(dict(is_first=np.bool_(i==0),is_last=np.bool_(i==1),plan=np.int32(0)))
    replay.save(); replay.workers.shutdown(wait=True)
    publish_replay_inventory(tmp_path,replay)
    before=verify_replay_inventory(tmp_path)
    resumed=new(); resumed.load()
    for i in range(2): resumed.add(dict(is_first=np.bool_(i==0),is_last=np.bool_(i==1),plan=np.int32(0)))
    resumed.save(); resumed.workers.shutdown(wait=True)
    publish_replay_inventory(tmp_path,resumed)
    assert before < verify_replay_inventory(tmp_path)
