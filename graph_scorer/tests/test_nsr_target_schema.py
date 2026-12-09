"""Actual importer/audit rejection of ambiguous v1 next-condition targets."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from c3_nsr_replay import validate_target_fields
from graph_scorer.c3.planning.feasibility_tensor import NSR_TARGET_SCHEMA, tensorize_frame, write_record
from graph_scorer.c3.world_model.nsr_delivered import teacher_supervision
from test_nsr_delivered_integration import frame


def targets(tmp_path):
    for t in range(2):
        current,_=frame(t)
        write_record(tmp_path/f'frame_{t:06d}.npz',tensorize_frame(current,entity_capacity=128))
    return teacher_supervision(tmp_path,2)


@pytest.mark.parametrize('missing', ['schema','nsr_next_applicable','nsr_next_applicability_known'])
def test_actual_teacher_import_rejects_old_or_partial_targets(tmp_path,missing):
    from c3_training_provenance import import_scratch_teachers,sha256
    data=targets(tmp_path)
    expected={k:SimpleNamespace(dtype=v.dtype,shape=v.shape[1:]) for k,v in data.items()}
    if missing!='schema': data.pop(missing)
    data['plan']=np.zeros(2,np.int32)
    arrays={('plan' if k=='plan' else 'extra__'+k):v for k,v in data.items()}
    path=tmp_path/'episode.npz';np.savez(path,**arrays)
    manifest=dict(nsr_target_schema=NSR_TARGET_SCHEMA,generator=dict(kind='model_free'),source_datasets=[],
        episodes=[dict(file=path.name,sha256=sha256(path),scene_id='test',episode_seed=1,
            spawn_center_xyz=[0,0,0],robot_spawns_xyz={'a':[0,0,0]})])
    if missing=='schema': manifest.pop('nsr_target_schema')
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='target schema'):
        import_scratch_teachers(None,[tmp_path],{},expected,tmp_path)


def test_semantic_binding_audit_rejects_missing_targets_before_identity_read(tmp_path):
    from c3_semantic_teacher import validate_semantic_bindings
    data=targets(tmp_path);validate_target_fields(data)
    data.pop('nsr_next_applicable')
    with pytest.raises(ValueError,match='target schema v2'):
        validate_semantic_bindings(data,{},tmp_path)


def test_independence_replay_scanner_rejects_old_target_fields(tmp_path):
    from c3_holdout_audit import replay_contains_trajectories
    data=targets(tmp_path)
    data.pop('nsr_next_applicable')
    data.update(nsr_entity_feasibility=np.zeros((2,128,3,10,3),np.int8),
        is_first=np.array([True,False]),is_last=np.array([False,True]),plan=np.zeros(2,np.int32),
        candidate_valid=np.ones((2,1),bool),candidate_semantics=np.zeros((2,1,3,10)))
    replay=tmp_path/'replay';replay.mkdir()
    np.savez(replay/'20261209-abc-0-2.npz',**data)
    with pytest.raises(ValueError,match='target schema v2'):
        replay_contains_trajectories(replay,[data])
