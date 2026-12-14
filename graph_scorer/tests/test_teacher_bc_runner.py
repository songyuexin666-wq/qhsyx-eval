from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def test_teacher_bc_options_are_fail_closed():
    from train_c3_dreamerv3_official import validate_teacher_bc_options

    validate_teacher_bc_options(0.0, 0)
    validate_teacher_bc_options(0.1, 1)
    with pytest.raises(ValueError, match='finite and nonnegative'):
        validate_teacher_bc_options(float('nan'), 0)
    with pytest.raises(ValueError, match='at least one teacher row'):
        validate_teacher_bc_options(0.1, 0)
    with pytest.raises(ValueError, match='requires positive'):
        validate_teacher_bc_options(0.0, 1)
    with pytest.raises(ValueError, match='effective minimum'):
        validate_teacher_bc_options(1e-9, 1, 0.5)
    with pytest.raises(ValueError, match='positive teacher sample fraction'):
        validate_teacher_bc_options(0.1, 1, 0.0)


def test_teacher_sequence_selector_stratifies_only_usable_rows(monkeypatch):
    from train_c3_dreamerv3_official import TeacherSequenceSelector

    monkeypatch.setitem(
        sys.modules, 'elements', SimpleNamespace(UUID=lambda raw: raw))

    def stepids(chunkid, length=4):
        return np.stack([
            np.frombuffer(chunkid + index.to_bytes(4, 'big'), np.uint8)
            for index in range(length)])

    teacher_id = bytes.fromhex('01' * 16)
    other_id = bytes.fromhex('02' * 16)
    context_id = bytes.fromhex('03' * 16)
    terminal_id = bytes.fromhex('04' * 16)
    chunks = {
        teacher_id: SimpleNamespace(length=4, data=dict(
            teacher_mask=np.asarray([False, True, False, False]),
            is_last=np.asarray([False, False, False, True]))),
        other_id: SimpleNamespace(length=4, data=dict(
            teacher_mask=np.zeros(4, bool), is_last=np.asarray(
                [False, False, False, True]))),
        context_id: SimpleNamespace(length=4, data=dict(
            teacher_mask=np.asarray([True, False, False, False]),
            is_last=np.asarray([False, False, False, True]))),
        terminal_id: SimpleNamespace(length=4, data=dict(
            teacher_mask=np.asarray([False, False, False, True]),
            is_last=np.asarray([False, False, False, True]))),
    }
    selector = TeacherSequenceSelector(
        SimpleNamespace(chunks=chunks), 0.75, replay_context=1, seed=7)
    selector['teacher'] = stepids(teacher_id)
    selector['other'] = stepids(other_id)
    selector['context-only'] = stepids(context_id)
    selector['terminal-only'] = stepids(terminal_id)

    assert selector.stats()['teacher_items'] == 1
    assert selector.stats()['other_items'] == 3
    draws = [selector() for _ in range(2000)]
    assert 0.70 < draws.count('teacher') / len(draws) < 0.80

    del selector['teacher']
    assert selector.stats()['teacher_items'] == 0
    assert all(selector() != 'teacher' for _ in range(20))


def test_teacher_sequence_selector_detects_rare_events(monkeypatch):
    from train_c3_dreamerv3_official import TeacherSequenceSelector

    monkeypatch.setitem(
        sys.modules, 'elements', SimpleNamespace(UUID=lambda raw: raw))
    chunkid = bytes.fromhex('05' * 16)
    length, plans, robots, width, nodes = 4, 2, 3, 12, 4
    stepid = np.stack([
        np.frombuffer(chunkid + index.to_bytes(4, 'big'), np.uint8)
        for index in range(length)])
    candidates = np.zeros((length, plans, robots, width), np.float32)
    candidates[..., 4] = 1.0  # HOLD

    def control(row, skill, target=3):
        candidates[row, 0, 0, 4:12] = 0.0
        candidates[row, 0, 0, 4 + skill] = 1.0
        candidates[row, 0, 0, 0] = target
        candidates[row, 0, 0, 1] = 1.0

    control(0, 2)  # OPEN
    control(1, 1)  # GOTO after OPEN
    control(2, 4)  # PRESS on an elevator SELECT target
    graphnodes = np.zeros((length, nodes, 70), np.float32)
    graphnodes[:, 3, 58] = 1.0
    graphnodes[3, :3, 45] = 0.5
    data = dict(
        stepid=stepid,
        teacher_mask=np.asarray([True, True, True, True]),
        is_last=np.asarray([False, False, False, True]),
        plan=np.zeros(length, np.int32),
        candidatevalid=np.ones((length, plans), np.float32),
        candidates=candidates.reshape(length, -1),
        graphnodes=graphnodes.reshape(length, -1),
    )
    replay = SimpleNamespace(chunks={
        chunkid: SimpleNamespace(length=length, data=data)})
    selector = TeacherSequenceSelector(replay, 1.0, replay_context=0, seed=3)
    selector['events'] = stepid

    stats = selector.stats()
    assert stats['teacher_items'] == 1
    assert stats['event_items']['OPEN'] == 1
    assert stats['event_items']['SELECT'] == 1
    assert stats['event_items']['FLOOR_TRANSITION'] == 1
    assert stats['event_items']['ENTER_BEHIND_DOOR'] == 1


def test_teacher_sequence_selector_tracks_all_action_skills(monkeypatch):
    from train_c3_dreamerv3_official import TeacherSequenceSelector

    monkeypatch.setitem(
        sys.modules, 'elements', SimpleNamespace(UUID=lambda raw: raw))
    chunkid = bytes.fromhex('06' * 16)
    stepid = np.stack([
        np.frombuffer(chunkid + index.to_bytes(4, 'big'), np.uint8)
        for index in range(4)])
    candidates = np.zeros((4, 1, 3, 12), np.float32)
    candidates[..., 4] = 1.0
    candidates[0, 0, 0, 5] = 1.0  # GOTO
    candidates[0, 0, 0, 4] = 0.0
    candidates[1, 0, 0, 8] = 1.0  # PRESS_BUTTON
    candidates[1, 0, 0, 4] = 0.0
    candidates[1, 0, 0, 0] = 3.0
    candidates[1, 0, 0, 1] = 1.0
    candidates[2, 0, 0, 10] = 1.0  # PLACE
    candidates[2, 0, 0, 4] = 0.0
    data = dict(
        stepid=stepid, teacher_mask=np.ones(4, bool),
        is_last=np.asarray([False, False, False, True]),
        plan=np.zeros(4, np.int32),
        candidatevalid=np.ones((4, 1), np.float32),
        candidates=candidates.reshape(4, -1),
    )
    replay = SimpleNamespace(chunks={
        chunkid: SimpleNamespace(length=3, data=data)})
    selector = TeacherSequenceSelector(replay, 1.0, replay_context=0, seed=4)
    selector['all-skills'] = stepid
    stats = selector.stats()['event_items']
    assert stats['GOTO'] == 1
    assert stats['PRESS_BUTTON'] == 1
    assert stats['PLACE'] == 1


def test_teacher_replay_schema_requires_bool_mask_and_teacher_rows():
    from train_c3_dreamerv3_official import validate_teacher_replay_schema

    aligned = dict(
        is_last=np.asarray([False, False, True]),
        plan=np.asarray([0, 1, 0], np.int32),
        candidatevalid=np.asarray([[1, 0], [1, 1], [1, 0]], np.float32))
    missing = SimpleNamespace(chunks={1: SimpleNamespace(
        data=aligned, length=3)})
    with pytest.raises(RuntimeError, match='without teacher_mask'):
        validate_teacher_replay_schema(missing, True)

    wrong_dtype = SimpleNamespace(chunks={1: SimpleNamespace(
        data=dict(aligned, teacher_mask=np.ones(3, np.uint8)), length=3)})
    with pytest.raises(RuntimeError, match='scalar bool'):
        validate_teacher_replay_schema(wrong_dtype, True)

    no_teacher = SimpleNamespace(chunks={1: SimpleNamespace(
        data=dict(aligned, teacher_mask=np.zeros(3, bool)), length=3)})
    with pytest.raises(RuntimeError, match='no actionable teacher rows'):
        validate_teacher_replay_schema(no_teacher, True)

    replay = SimpleNamespace(chunks={1: SimpleNamespace(
        data=dict(aligned, teacher_mask=np.asarray([False, True, True])),
        length=3)})
    assert validate_teacher_replay_schema(replay, True) == {
        'chunks': 1, 'rows': 3, 'teacher_rows': 2,
        'teacher_actionable_rows': 1,
        'teacher_terminal_or_padding_rows': 1}
    assert validate_teacher_replay_schema(missing, False) == {
        'chunks': 0, 'rows': 0, 'teacher_rows': 0,
        'teacher_actionable_rows': 0,
        'teacher_terminal_or_padding_rows': 0}

    illegal = SimpleNamespace(chunks={1: SimpleNamespace(
        data=dict(aligned, teacher_mask=np.asarray([False, True, False]),
                  plan=np.asarray([0, 0, 0], np.int32),
                  candidatevalid=np.asarray(
                      [[1, 0], [0, 1], [1, 0]], np.float32)),
        length=3)})
    with pytest.raises(RuntimeError, match='misaligned teacher action'):
        validate_teacher_replay_schema(illegal, True)


def test_teacher_batch_and_metrics_require_bc_contract():
    from train_c3_dreamerv3_official import (
        validate_teacher_training_batch, validate_training_metrics)

    with pytest.raises(RuntimeError, match='no teacher_mask'):
        validate_teacher_training_batch({'plan': np.zeros((2, 3))}, True)
    validate_teacher_training_batch({'plan': np.zeros((2, 3))}, False)
    validate_teacher_training_batch({'teacher_mask': np.zeros((2, 3), bool)}, True)

    metrics = {
        'loss/policy': 0.1,
        'imag/invalid_action_rate': 0.0,
        'bc/loss': 1.2,
        'bc/teacher_count': 4.0,
        'bc/accuracy': 0.5,
        'bc/valid_teacher_fraction': 1.0,
    }
    validate_training_metrics(metrics, teacher_bc_scale=0.1)
    validate_training_metrics(
        dict(metrics, **{'bc/valid_teacher_fraction': 1.0 + 2 ** -23}),
        teacher_bc_scale=0.1)
    with pytest.raises(RuntimeError, match='metrics missing'):
        validate_training_metrics(
            {key: value for key, value in metrics.items() if key != 'bc/loss'},
            teacher_bc_scale=0.1)
    with pytest.raises(FloatingPointError, match=r'must be in \[0, 1\]'):
        validate_training_metrics(
            dict(metrics, **{'bc/accuracy': 1.1}), teacher_bc_scale=0.1)
    with pytest.raises(RuntimeError, match='misaligned teacher action'):
        validate_training_metrics(
            dict(metrics, **{'bc/valid_teacher_fraction': 0.75}),
            teacher_bc_scale=0.1)


def test_teacher_progress_uses_cumulative_rows_per_audited_update():
    from train_c3_dreamerv3_official import validate_training_progress

    base = dict(new_updates=3, gnn_parameter_update_l2=0.1,
                teacher_bc=dict(scale=0.1, audited_updates=2,
                                min_teacher_rows_per_update=2,
                                total_teacher_rows=4))
    validate_training_progress(base, 1)
    failing = dict(base, teacher_bc=dict(
        base['teacher_bc'], total_teacher_rows=3))
    with pytest.raises(RuntimeError, match='at least 4 required'):
        validate_training_progress(failing, 1)


def test_openloop_report_injects_false_teacher_mask_only_when_required():
    from evaluate_c3_world_model import add_training_only_report_fields

    batch = {'plan': np.asarray([[1, 2], [3, 4]], np.int32)}
    result = add_training_only_report_fields(batch.copy(), {'plan': object()})
    assert 'teacher_mask' not in result
    result = add_training_only_report_fields(
        batch.copy(), {'plan': object(), 'teacher_mask': object()})
    assert result['teacher_mask'].dtype == np.bool_
    assert result['teacher_mask'].shape == batch['plan'].shape
    assert not result['teacher_mask'].any()


@pytest.mark.parametrize('sampling', [False, True])
@pytest.mark.parametrize('scale', [0.0, 0.1])
def test_independent_sampling_and_bc(sampling, scale):
    from train_c3_dreamerv3_official import resolve_teacher_controls
    controls = resolve_teacher_controls(sampling, scale, 1 if scale else 0, .5)
    assert controls['sampling_enabled'] is sampling
    assert controls['bc_enabled'] == bool(scale)
    assert controls['requires_teacher_schema'] == (sampling or bool(scale))


def test_bc_to_zero_resume_keeps_contract_and_mask(tmp_path):
    from train_c3_dreamerv3_official import write_or_verify_manifest, teacher_mask_required
    path = tmp_path / 'integration.json'
    saved = dict(worker_spec={}, teacher_bc=dict(scale=.1, sampling_enabled=True,
        min_teacher_rows_per_update=1, target_sample_fraction=.5, source_key='teacher_mask'))
    write_or_verify_manifest(path, saved)
    current = dict(worker_spec={}, teacher_bc=dict(scale=0., sampling_enabled=False,
        min_teacher_rows_per_update=0, target_sample_fraction=.5, source_key='teacher_mask'))
    write_or_verify_manifest(path, current)
    replay = SimpleNamespace(chunks={1: SimpleNamespace(length=2,
        data=dict(teacher_mask=np.array([True, False])))})
    assert teacher_mask_required(replay, False)


def test_semantic_teacher_controls_fail_explicitly():
    from train_c3_dreamerv3_official import resolve_teacher_controls
    with pytest.raises(ValueError, match='semantic teacher Replay importer'):
        resolve_teacher_controls(True, 0., 0, .5, actor_type='semantic_set')



@pytest.mark.parametrize('sampling', [False, True])
@pytest.mark.parametrize('scale', [0., .1])
@pytest.mark.parametrize('compression', ['none', 'zlib1'])
def test_four_controls_on_actual_upstream_replay(tmp_path, sampling, scale, compression):
    import embodied
    from train_c3_dreamerv3_official import resolve_teacher_controls, configure_teacher_replay, TeacherSequenceSelector
    replay=embodied.Replay(compression=compression, length=2,capacity=8,chunksize=2,directory=str(tmp_path/'replay'))
    for index in range(4):
        replay.add(dict(teacher_mask=np.bool_(index < 2),is_first=np.bool_(index%2==0),
                        is_last=np.bool_(index%2==1), plan=np.int32(0),
                        candidatevalid=np.ones(1,np.float32)))
    controls=resolve_teacher_controls(sampling,scale,1 if scale else 0,.5)
    audit,mask,stats=configure_teacher_replay(replay,controls,.5,0,9)
    assert isinstance(replay.sampler,TeacherSequenceSelector) is sampling
    assert mask  # Persisted schema remains even when BC/sampling are both off.
    assert (stats is not None) is sampling
    if sampling or scale: assert audit['teacher_actionable_rows']==1
    replay.workers.shutdown(wait=True)


@pytest.mark.parametrize('compression', ['none', 'zlib1'])
@pytest.mark.parametrize('semantic', [False, True])
def test_teacher_selector_and_audit_skip_non_teacher_candidates(monkeypatch, compression, semantic):
    import embodied
    from embodied.core.chunk import Chunk
    from train_c3_dreamerv3_official import configure_teacher_replay, resolve_teacher_controls

    replay = embodied.Replay(length=3, capacity=128, chunksize=1024, compression=compression)
    for index in range(81):
        # Teacher-false OPEN directly before GOTO must not supply a teacher event.
        skill = 0 if index == 68 else 7
        if semantic:
            candidates = np.zeros((2, 3, 10), np.float32)
            candidates[0, 0, skill] = 1
            payload = dict(candidate_valid=np.ones(2, bool), candidate_semantics=candidates)
        else:
            candidates = np.zeros((2, 3, 12), np.float32)
            candidates[0, 0, 5 if skill == 0 else 6] = 1
            payload = dict(candidatevalid=np.ones(2, np.float32), candidates=candidates.flatten())
        graph = np.zeros((3, 70), np.float32)
        graph[:, 45] = index >= 69
        replay.add(dict(teacher_mask=np.bool_(index in (68, 80)), plan=np.int32(0),
                        is_first=np.bool_(index == 0), is_last=np.bool_(index == 80),
                        graphnodes=graph.flatten(), **payload))
    reads = []
    original = Chunk.slice

    def track(chunk, index, length, keys=None):
        reads.append((index, length, set(keys or chunk.keys())))
        return original(chunk, index, length, keys)

    monkeypatch.setattr(Chunk, 'slice', track)
    controls = resolve_teacher_controls(True, 0., 0, 1.)
    audit, mask, sampler = configure_teacher_replay(replay, controls, 1., 0, 123)
    assert mask and audit['teacher_actionable_rows'] == 1
    assert max(length for _, length, _ in reads) <= 16
    assert {index for start, length, keys in reads if any(
        key.startswith('candidate') for key in keys) for index in range(start, start + length)} == {68}
    assert sampler['event_items']['GOTO'] == 3
    assert sampler['event_items']['FLOOR_TRANSITION'] == 2
    assert sampler['event_items']['ENTER_BEHIND_DOOR'] == 0
