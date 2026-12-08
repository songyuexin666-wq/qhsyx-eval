"""CPU fixtures for fixed-denominator constructive solvability witnesses."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

import c3_task_solvability_qa as qa


def specs():
    from c3_benchmark_suites import scheduled_variants
    task = dict(variant_id='task', taskir=dict(subtasks=[
        dict(id='cover', type='coverage', coverage_target_pct=95),
        dict(id='find', type='semantic_search')], precedence=[]))
    return {suite: dict(kwargs=dict(episode_segments=64,
        schedule_semantics='benchmark_per_scene_v1'), worker_scenes=[
        dict(scene_id=f'{suite}{i}', task_variants=scheduled_variants(
            suite, f'{suite}{i}', [task, {**task, 'variant_id':'task2'}]))
        for i in range(count)]) for suite, count in [('A',10),('B',5)]}


def test_full90_preserves_original_interleaved_offsets():
    rows = qa.assignments(specs())
    assert len(rows) == 90
    assert [r['suite'] for r in rows].count('A') == 60
    assert [r['offset'] for r in rows[:11]] == list(range(11))
    assert rows[1]['scene_id'] == 'A1'
    assert rows[10]['scene_id'] == 'A0'
    assert all(r['variant']['condition_id'] == 'default' for r in rows)
    assert [r['offset'] for r in rows[60:70]] == [0,1,2,3,4,20,21,22,23,24]


@pytest.mark.parametrize('change', ['horizon','coverage','duplicate','schedule'])
def test_protocol_contract_is_not_relaxed(change):
    value = specs()
    if change == 'horizon': value['A']['kwargs']['episode_segments'] = 63
    if change == 'schedule': value['B']['kwargs']['schedule_semantics'] = 'legacy_global_v1'
    if change == 'coverage':
        value['A']['worker_scenes'][0]['task_variants'][0]['taskir']['subtasks'][0]['coverage_target_pct'] = 90
    if change == 'duplicate': value['A']['worker_scenes'][1] = deepcopy(value['A']['worker_scenes'][0])
    with pytest.raises(ValueError): qa.assignments(value)


def task():
    return dict(subtasks=[dict(id='cover',type='coverage',coverage_target_pct=95),
        dict(id='open',type='semantic_interaction',semantic_goal={'operation':'open'})],
        precedence=[['cover','open']])


def final():
    return dict(raw=dict(task_completion=1,task_failure=0),task_order_valid=True,
        task_order_rejected=[],task_completion_order={'cover':1,'open':2},
        minimum_floor_coverage_fraction=.96, floor_coverage_fraction={'0':.96,'1':.97},
        failure_reason='')


def test_success_requires_original_termination_tasks_precedence_coverage():
    assert qa.outcome(final(), task(), last=True, terminal=True, segments=64)['status'] == 'witness_success'
    for field, value in [('task_order_valid',False),('minimum_floor_coverage_fraction',.94),
                         ('task_completion_order',{'cover':2,'open':1})]:
        row=final(); row[field]=value
        with pytest.raises(ValueError): qa.outcome(row, task(), last=True, terminal=True, segments=4)
    with pytest.raises(ValueError): qa.outcome(final(),task(),last=False,terminal=False,segments=4)


@pytest.mark.parametrize('reason,terminal,segments', [('episode_horizon',False,64),
    ('battery_depleted',True,4),('no_executable_plan',True,3)])
def test_native_failures_stay_unresolved(reason,terminal,segments):
    row=final();row['raw']={'task_completion':0,'task_failure':1};row['failure_reason']=reason
    assert qa.outcome(row,task(),last=True,terminal=terminal,segments=segments) == {
        'status':'unresolved', 'terminal_reason':reason}


def test_reward_magnitude_cannot_authorize_success():
    row=final(); row.update(reward=100000,raw={'task_completion':0,'task_failure':0})
    with pytest.raises(ValueError): qa.outcome(row,task(),last=True,terminal=True,segments=2)


def test_safe_inventory_rejects_symlinks_and_tampering(tmp_path):
    (tmp_path/'native.jsonl').write_text('receipt\n')
    files=qa.inventory(tmp_path)
    qa.validate_inventory(tmp_path,files)
    (tmp_path/'native.jsonl').write_text('changed\n')
    with pytest.raises(ValueError): qa.validate_inventory(tmp_path,files)
    with pytest.raises(ValueError): qa.validate_inventory(tmp_path,{'../outside':'x'})
    (tmp_path/'link').symlink_to(tmp_path/'native.jsonl')
    with pytest.raises(ValueError): qa.inventory(tmp_path)


def test_reset_exact_pose_seed_and_hash_check():
    expected={'episode_seed':3,'semantic_seed':4,'interaction_failure_seed':5,
        'robot_spawns_xyz':{'g1':[1,2,3]},'initial_observation_sha256':'abc'}
    qa.compare_reset(expected,deepcopy(expected))
    for key in expected:
        actual=deepcopy(expected);actual[key]='wrong'
        with pytest.raises(ValueError,match='reset'): qa.compare_reset(expected,actual)


def test_summary_keeps_all90_and_rejects_foreign_duplicate_missing():
    expected=qa.assignments(specs())
    rows=[dict(protocol_episode_id=r['protocol_episode_id'],status='unresolved') for r in expected]
    rows[0]['status']='witness_success';rows[1]['status']='operational_error'
    summary=qa.count_results(expected,rows,require_full=True)
    assert summary['expected_episodes']==90 and summary['counts']=={
        'witness_success':1,'unresolved':88,'operational_error':1,'missing':0}
    assert qa.count_results(expected,rows[:1])['counts']['missing']==89
    for bad in (rows[:-1], rows+[rows[0]], rows[:-1]+[dict(protocol_episode_id='foreign',status='unresolved')]):
        with pytest.raises(ValueError): qa.count_results(expected,bad,require_full=True)


def delivered(cover_done=False):
    pytest.importorskip('torch')
    from graph_scorer.c3.planning.hetero_graph import BINDING_FEATURE_LAYOUT
    def binding(key, task, ready):
        x=[0.]*len(BINDING_FEATURE_LAYOUT)
        x[BINDING_FEATURE_LAYOUT.index('precedence_ready')]=float(ready)
        return dict(binding_id=key,source_task_id=task,x=x)
    def plan(key, arm, binding):
        return dict(plan_id=key,controls=[dict(arm=arm,binding_id=binding)])
    return dict(hetero_graph=dict(binding_contexts=[binding('cover-b','cover',True),
        binding('open-b','open',cover_done)]),plan_menu=[
            plan('cover-plan','ASSIGN_FRONTIER','cover-b'),
            plan('open-a','OPEN','open-b'),plan('open-b','OPEN','open-b')])


def test_original_helper_is_deterministic_and_skips_completed_persistent_coverage():
    pytest.importorskip('torch');pytest.importorskip('yaml')
    before=qa.select_reference(delivered(),task(),[],seed=7,step=0)
    assert before[0]==0
    after=qa.select_reference(delivered(True),task(),['cover'],seed=7,step=1)
    assert after[0] in (1,2)
    assert qa.select_reference(delivered(True),task(),['cover'],seed=7,step=1)==after
    assert after[1]['ready']=={'cover':True,'open':True}
    assert 'QA_extension.task_order.completed_task_ids' in after[1]['read_fields']
    view,_=qa.reference_view(delivered(True),task(),['cover'])
    assert set(vars(view))=={'decision','runtime','task_order'}
    assert not hasattr(view,'sim')


@pytest.mark.parametrize('bad', ['readiness','foreign_task','duplicate_binding','foreign_binding','duplicate_plan','completed'])
def test_reference_rejects_conflicting_delivered_identities(bad):
    meta=delivered(True);complete=['cover']
    if bad=='readiness': complete=[]
    if bad=='foreign_task':meta['hetero_graph']['binding_contexts'][0]['source_task_id']='foreign'
    if bad=='duplicate_binding':meta['hetero_graph']['binding_contexts'].append(meta['hetero_graph']['binding_contexts'][0])
    if bad=='foreign_binding':meta['plan_menu'][0]['controls'][0]['binding_id']='foreign'
    if bad=='duplicate_plan':meta['plan_menu'].append(meta['plan_menu'][0])
    if bad=='completed':complete=['foreign']
    with pytest.raises(ValueError):qa.reference_view(meta,task(),complete)


def batch_fixture(tmp_path,monkeypatch):
    row=qa.assignments(specs())[0]
    row['expected_reset']={'episode_seed':1}
    batch=dict(batch_sha256='batch',expected=[row],source={'commit':'a'*40},
        contract={},reference={'tie_seed':7},formal_ready=False)
    monkeypatch.setattr(qa,'load_batch',lambda p:(batch,specs()))
    return batch,row


def test_init_error_retained_then_verified_resume_without_second_attempt(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    batch,row=batch_fixture(tmp_path,monkeypatch)
    calls=[]
    def fail(**kwargs): calls.append(kwargs);raise RuntimeError('init fixture')
    monkeypatch.setitem(sys.modules,'c3_dreamerv3_habitat_env',NS(make_env=fail))
    monkeypatch.setitem(sys.modules,'train_c3_dreamerv3_official',NS(worker_specs=lambda *a,**k:[{'kwargs':{}}]))
    first=qa.run_episode(tmp_path,row['protocol_episode_id'])
    assert first['status']=='operational_error' and first['segments']==0
    assert 'init fixture' in first['error']
    assert qa.run_episode(tmp_path,row['protocol_episode_id'])['resumed'] is True
    assert len(calls)==1
    summary=qa.summarize(tmp_path,True)
    assert summary['counts']['operational_error']==1
    directory=qa.episode_directory(tmp_path,batch,row['protocol_episode_id'])
    (directory/'attempt.json').write_text('tampered')
    with pytest.raises(ValueError):qa.run_episode(tmp_path,row['protocol_episode_id'])
    assert len(calls)==1


def test_reset_error_closes_env_and_retains_original_error(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    _,row=batch_fixture(tmp_path,monkeypatch);closed=[]
    class Env:
        def reset(self):raise RuntimeError('reset fixture')
        def close(self):closed.append(True)
    monkeypatch.setitem(sys.modules,'c3_dreamerv3_habitat_env',NS(make_env=lambda **kw:Env()))
    monkeypatch.setitem(sys.modules,'train_c3_dreamerv3_official',NS(worker_specs=lambda *a,**k:[{'kwargs':{}}]))
    summary=qa.run_episode(tmp_path,row['protocol_episode_id'])
    assert closed==[True] and 'reset fixture' in summary['error']


def test_partial_process_attempt_is_visible_and_not_resumed(tmp_path,monkeypatch):
    batch,row=batch_fixture(tmp_path,monkeypatch)
    path=qa.episode_directory(tmp_path,batch,row['protocol_episode_id']);path.mkdir(parents=True)
    (path/'partial.json').write_text('{}')
    summary=qa.summarize(tmp_path,True)
    assert summary['counts']['operational_error']==1
    assert summary['attempts'][0]['terminal_reason']=='incomplete_attempt'
    with pytest.raises(FileNotFoundError):qa.run_episode(tmp_path,row['protocol_episode_id'])


def test_source_archive_identity_tracks_actual_bytes_and_requires_claims(tmp_path,monkeypatch):
    root=tmp_path/'archive';(root/'graph_scorer').mkdir(parents=True)
    script=root/'graph_scorer'/'fixture.py';script.write_text('x=1\n')
    monkeypatch.setattr(qa,'SOURCE_ROOT',root)
    with pytest.raises(ValueError,match='explicit'):qa.source_identity()
    with pytest.raises(ValueError,match='SHA-1'):qa.source_identity('bad','b'*40)
    before=qa.source_identity('a'*40,'b'*40)
    assert before['files']=={'graph_scorer/fixture.py':qa.file_hash(script)}
    script.write_text('x=2\n')
    assert qa.source_identity('a'*40,'b'*40)!=before


def complete_artifact(tmp_path,monkeypatch):
    batch,row=batch_fixture(tmp_path,monkeypatch)
    row['variant']['taskir']=task()
    directory=qa.episode_directory(tmp_path,batch,row['protocol_episode_id']);directory.mkdir(parents=True)
    native=dict(rewards='rewards.jsonl',transitions='transitions.jsonl',actions='actions.jsonl',
                execution_receipts='receipts.jsonl',observations='observations')
    plan={'plan_id':'plan','controls':[]}
    def lines(name,values):
        (directory/name).write_text(''.join(json.dumps(value)+'\n' for value in values))
    lines(native['rewards'],[final()])
    lines(native['transitions'],[dict(segment=0,episode_id='episode',plan=plan,
        before_observation='before',after_observation='after',terminated=True,truncated=False)])
    lines(native['actions'],[dict(segment=0,requested_slot=0,executed_plan_id='plan',
        observation_sha256='before',invalid_proposal=False)])
    lines(native['execution_receipts'],[dict(plan_id='plan',episode_id='episode')]*3)
    lines('decisions.jsonl',[dict(step=0,selected_slot=0,selected_plan=plan,boundary_sha256='before')])
    for i,key in enumerate(('before','after')):
        path=directory/'observations'/f'observe_{i:06d}';path.mkdir(parents=True)
        qa.write_new(path/'observation.json',dict(observation_sha256=key,plan_menu=[plan]))
    summary=dict(batch_sha256=batch['batch_sha256'],assignment=row,
        source=batch['source'],contract=batch['contract'],reference=batch['reference'],
        complete=True,segments=1,actual_reset=row['expected_reset'],native=native,
        status='witness_success',terminal_reason='task_complete',formal_ready=False)
    summary['files']=qa.inventory(directory);summary['summary_sha256']=qa.digest(summary)
    qa.write_new(directory/'summary.json',summary)
    return batch,row,directory


def test_completed_native_chain_validates_and_resume_rejects_identity_drift(tmp_path,monkeypatch):
    batch,row,directory=complete_artifact(tmp_path,monkeypatch)
    assert qa.validate_episode(directory,batch,row)['status']=='witness_success'
    changed=deepcopy(batch);changed['reference']['tie_seed']+=1
    with pytest.raises(ValueError,match='identity'):qa.validate_episode(directory,changed,row)


@pytest.mark.parametrize('damage',['chain','receipt','native_path','extra'])
def test_native_artifact_checks_even_when_inventory_is_rehashed(tmp_path,monkeypatch,damage):
    batch,row,directory=complete_artifact(tmp_path,monkeypatch)
    summary=qa.read(directory/'summary.json')
    if damage=='chain':
        value=qa.json_lines(directory/'transitions.jsonl')[0];value['before_observation']='foreign'
        (directory/'transitions.jsonl').write_text(json.dumps(value)+'\n')
    elif damage=='receipt':
        (directory/'receipts.jsonl').write_text(json.dumps(dict(plan_id='foreign',episode_id='episode'))+'\n')
    elif damage=='native_path':summary['native']['rewards']='../outside'
    else:(directory/'unbound.txt').write_text('unbound')
    if damage!='extra':
        summary['files']=qa.inventory(directory);summary['files'].pop('summary.json')
        summary.pop('summary_sha256');summary['summary_sha256']=qa.digest(summary)
        (directory/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError):qa.validate_episode(directory,batch,row)
