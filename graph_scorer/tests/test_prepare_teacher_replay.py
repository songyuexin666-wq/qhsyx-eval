from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_c3_teacher_replay import (  # noqa: E402
    _parse_skill_minimums, _teacher_skill_rows)


def test_teacher_skill_rows_uses_executed_plan():
    rows, plans, robots, width = 4, 2, 3, 12
    candidates = np.zeros((rows, plans, robots, width), np.float32)
    candidates[..., 4] = 1.0
    candidates[0, 1, 0, 4] = 0.0
    candidates[0, 1, 0, 9] = 1.0
    candidates[1, 1, 0, 4] = 0.0
    candidates[1, 1, 0, 10] = 1.0
    candidates[2, 1, 0, 4] = 0.0
    candidates[2, 1, 0, 8] = 1.0
    candidates[2, 1, 0, 0] = 1.0
    candidates[2, 1, 0, 1] = 1.0
    graphnodes = np.zeros((rows, 4, 70), np.float32)
    graphnodes[2, 1, 58] = 1.0
    result = _teacher_skill_rows(dict(
        plan=np.asarray([1, 1, 1, 0], np.int32),
        candidatevalid=np.ones((rows, plans), np.float32),
        candidates=candidates.reshape(rows, -1),
        graphnodes=graphnodes.reshape(rows, -1)))
    assert result['PICK'] == 1
    assert result['PLACE'] == 1
    assert result['PRESS_BUTTON'] == 1
    assert result['SELECT'] == 1


def test_teacher_skill_minimum_parser_is_strict():
    assert _parse_skill_minimums(['PICK=8', 'place=9']) == {
        'PICK': 8, 'PLACE': 9}
    with pytest.raises(ValueError):
        _parse_skill_minimums(['UNKNOWN=1'])
    with pytest.raises(ValueError):
        _parse_skill_minimums(['PICK=0'])



def test_semantic_replay_import_is_explicitly_unsupported():
    import pytest
    from prepare_c3_teacher_replay import _teacher_skill_rows
    with pytest.raises(ValueError,match='semantic teacher Replay importer'):
        _teacher_skill_rows(dict(plan=np.zeros(2,np.int32),candidate_valid=np.ones((2,1),bool)))


@pytest.mark.parametrize('module_name,mode,history_only', [
    ('prepare_c3_teacher_replay', 'mixed', False),
    ('prepare_c3_teacher_replay', 'targeted', False),
    ('prepare_c3_crossfloor_replay', 'mixed', False),
    ('prepare_c3_crossfloor_replay', 'targeted', False),
    ('prepare_c3_teacher_replay', 'mixed', True),
])
@pytest.mark.parametrize('bc_scale', [0., .5])
@pytest.mark.parametrize('legacy', [False, True])
def test_prepare_zlib_fork_roundtrip_and_inventory(tmp_path, module_name, mode, bc_scale, legacy, history_only):
    import importlib
    import json
    from types import SimpleNamespace
    import elements
    from embodied.core.replay import Replay
    from c3_training_provenance import add_replay_row, publish_replay_inventory, verify_replay_inventory
    from evaluate_c3_world_model import file_sha256
    from train_c3_dreamerv3_official import ensure_menu_contract
    from test_prepare_crossfloor_replay import _chunk_arrays
    module = importlib.import_module(module_name)
    source = tmp_path/'source'; source.mkdir()
    ensure_menu_contract(source)
    config = elements.Config(dict(logdir=str(source), batch_size=1, batch_length=1,
        report_length=1, consec_train=1, consec_report=1, replay_context=0,
        replicas=1, replica=0, agent=dict(units=64),
        replay=dict(size=100, online=False, chunksize=4, compression='zlib1',
                    migrate_legacy=False, fracs=dict(uniform=1.))))
    config.save(str(source/'config.yaml'))
    ckpt=source/'ckpt'/'1'; ckpt.mkdir(parents=True)
    (source/'ckpt'/'latest').write_text('1')
    (ckpt/'agent.pkl').write_bytes(b'fixture checkpoint only; never executed')
    arrays = _chunk_arrays('00000000000000000000000000000001')
    arrays.pop('stepid')
    candidates=np.zeros((3,4,3,12),np.float32); candidates[...,4]=1.
    arrays['candidates']=candidates.reshape(3,-1)
    replay=Replay(1,100,directory=source/'replay',chunksize=4,compression='zlib1',save_wait=True)
    reset = dict(scene_id='fixture-scene', episode_seed=6, spawn_center_xyz=[0.,0.,0.],
                 robot_spawns_xyz={'robot':[0.,0.,0.]})
    for index in range(3):
        step = {k:v[index] for k,v in arrays.items()}
        if history_only:
            add_replay_row(replay, step, 0, run=source, reset=reset)
        else:
            replay.add(step)
    replay.save()
    if not history_only:
        publish_replay_inventory(source,replay)
    replay.workers.shutdown(wait=True)
    if legacy: (source/'replay'/'replay_storage.json').unlink()
    source_hashes={p.name:file_sha256(p) for p in (source/'replay').glob('*')}
    spec=tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(worker_scenes=[dict(scene_id='fixture-scene',
        task_variants=[dict(variant_id='fixture-task')])], exclude_scene_ids=[])))
    dataset=tmp_path/'dataset'; dataset.mkdir()
    episode=dataset/'episode.npz'
    np.savez_compressed(episode, **{'obs__'+k:v for k,v in arrays.items() if k!='plan'}, plan=arrays['plan'])
    manifest=dict(schema='c3_training_crossfloor_replay_v1', source='training_scene_only',
        scene_id='fixture-scene', worker_spec_sha256=file_sha256(spec),
        source_checkpoint_agent_sha256=file_sha256(ckpt/'agent.pkl'),
        source_checkpoint_config_sha256=file_sha256(source/'config.yaml'),
        episodes=[dict(file=episode.name, sha256=file_sha256(episode),scene_id='fixture-scene',
            variant_id='fixture-task',episode_seed=7,task_complete=True,crossings=1,
            observations=3,transitions=2,spawn_center_xyz=[0.,0.,0.],robot_spawns_xyz={'robot':[0.,0.,0.]})])
    (dataset/'manifest.json').write_text(json.dumps(manifest))
    output=tmp_path/'output'
    args=SimpleNamespace(output=output,worker_spec=spec,source_run=source,teacher_bc_scale=bc_scale,
        dataset=[dataset],mode=mode,repeat=1,min_crossings=1,min_up_crossings=0,min_down_crossings=0,
        required_teacher_skills={},upstream=Path(__file__).resolve().parents[2]/'third_party/dreamerv3')
    module.prepare(args)
    report=json.loads((output/'fork_origin.json').read_text())
    assert report['added_rows']==3
    assert report['initial_replay_items']==(3 if mode=='mixed' else 0)
    assert report['reloaded_replay_items']==(6 if mode=='mixed' else 3)
    restored=Replay(1,100,directory=output/'replay',compression='zlib1')
    try:
        restored.load()
        inventory_path = output/'replay_inventory.json'
        if history_only:
            identities = json.loads((output/'reset_identities.json').read_text())
            assert sorted(r['episode_seed'] for r in identities['resets']) == [6, 7]
            assert not inventory_path.exists()
        else:
            inventory = json.loads(inventory_path.read_text())
            assert sum(c['rows'] for c in inventory['chunks'])==(6 if mode=='mixed' else 3)
            verify_replay_inventory(output)
    finally: restored.workers.shutdown(wait=True)
    assert {p.name:file_sha256(p) for p in (source/'replay').glob('*')}==source_hashes


@pytest.mark.parametrize('module_name', ['prepare_c3_teacher_replay', 'prepare_c3_crossfloor_replay'])
@pytest.mark.parametrize('metadata', ['{broken', '{"version":999}'])
def test_migration_preserves_invalid_storage_contract_for_rejection(tmp_path, module_name, metadata):
    import importlib
    from embodied.core.replay import Replay
    from test_prepare_crossfloor_replay import _write_chunk, _chunk_arrays
    source=tmp_path/'source'
    uuid='00000000000000000000000000000001'
    _write_chunk(source,uuid,_chunk_arrays(uuid))
    (source/'replay_storage.json').write_text(metadata)
    target=tmp_path/'target'
    importlib.import_module(module_name)._migrate_source_replay(source,target)
    replay=Replay(1,100,directory=target,compression='zlib1')
    try:
        with pytest.raises(ValueError,match='metadata'):
            replay.load(migrate_legacy=True)
    finally: replay.workers.shutdown(wait=True)
