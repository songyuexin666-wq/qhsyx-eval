"""Public graph-array regressions for episode-local exploration memory."""
from copy import deepcopy
import hashlib
import pytest

torch=pytest.importorskip('torch')
from graph_scorer.c3.planning.hetero_graph import (
    BINDING_FEATURE_LAYOUT, HISTORY_FEATURE_LAYOUT, ROBOT_FEATURE_LAYOUT,
    TypedNodeBatch, TypedEdgeBatch)
import c3_task_solvability_qa as qa


def boundary(targets=((.1,.1,0),(.7,.1,0)), *, task='cover', robot='g1', prefix='p'):
    bindings=[];plans=[];ids=[];rows=[]
    for i,(x,y,floor) in enumerate(targets):
        key=f'{prefix}{i}';ids.append(key);rows.append([x,y,1.,1.,1.,floor]+[0.]*12)
        features=[0.]*len(BINDING_FEATURE_LAYOUT)
        features[BINDING_FEATURE_LAYOUT.index('precedence_ready')]=1.
        bindings.append(dict(binding_id=key,source_task_id=task,target_type='frontier',target_id=key,x=features))
        plans.append(dict(plan_id=f'plan{i}',controls=[dict(robot_id=robot,arm='ASSIGN_FRONTIER',binding_id=key,target_id=key)]))
    return dict(plan_menu=plans,hetero_graph=dict(binding_contexts=bindings,node_sets=[
        TypedNodeBatch('frontier',tuple(ids),torch.tensor(rows,dtype=torch.float32)).canonical(),
        TypedNodeBatch('robot',(robot,),torch.zeros((1,len(ROBOT_FEATURE_LAYOUT)))).canonical(),
        TypedNodeBatch('history',(),torch.empty((0,len(HISTORY_FEATURE_LAYOUT)))).canonical()],edge_sets=[]))


def public(task='cover'):
    return dict(subtasks=[dict(id=task,type='coverage')],precedence=[])


def history(meta, ticks=(1,), *, failed=1, completed=0, owner=0):
    rows=[]
    for tick in ticks:
        x=[0.]*len(HISTORY_FEATURE_LAYOUT)
        for name,value in [('decision_tick_id',tick),('failed',failed),('completed',completed)]:
            x[HISTORY_FEATURE_LAYOUT.index(name)]=value
        rows.append(x)
    meta['hetero_graph']['node_sets'][2]=TypedNodeBatch('history',tuple(f'h{i}' for i in range(len(rows))),
        torch.tensor(rows,dtype=torch.float32).reshape(-1,len(HISTORY_FEATURE_LAYOUT))).canonical()
    meta['hetero_graph']['edge_sets']=[TypedEdgeBatch('robot','has_history','history',
        torch.tensor([[owner]*len(rows),list(range(len(rows)))],dtype=torch.long),
        torch.ones((len(rows),3))).canonical()]
    return meta


def test_failed_frontier_changes_equal_base_choice_despite_patch_rename():
    # Both old hashes choose plan1. Frozen geometry, not mutable patch IDs, carries memory.
    assert all(min(range(2),key=lambda i:hashlib.sha256(f'23|{s}|plan{i}'.encode()).digest())==1 for s in (0,1))
    state={}
    first,_=qa.select_reference(boundary(),public(),[],seed=23,step=0,memory=state)
    assert first==1
    slot,audit=qa.select_reference(history(boundary(prefix='changed')),public(),[],seed=23,step=1,memory=state)
    assert slot==0
    assert audit['exploration']['history'][0]['status']=='failed'


@pytest.mark.parametrize('ticks,failed,completed,status,failures',[
    ((1,),1,0,'failed',1),((1,),0,1,'completed',0),
    ((),1,0,'unknown',0),((0,),1,0,'unknown',0),((2,),1,0,'unknown',0),
    ((1,1),1,0,'unknown',0),((1,),0,0,'unknown',0),((1,),1,1,'unknown',0)])
def test_history_requires_unique_exact_robot_tick_and_actual_status(ticks,failed,completed,status,failures):
    state={}
    qa.select_reference(boundary(),public(),[],seed=23,step=0,memory=state)
    prior=state['previous'][0]
    _,audit=qa.select_reference(history(boundary(),ticks,failed=failed,completed=completed),
        public(),[],seed=23,step=1,memory=state)
    row=audit['exploration']['history'][0]
    assert row['expected_tick']==1 and row['observed_ticks']==list(ticks)
    assert row['status']==status
    assert row['failure_flag']==(None if status=='unknown' else failures)
    assert state['counts'][prior]==[1,failures]
    # Even zero-motion/progress placeholders above cannot imply actual failure.
    assert audit['exploration']['memory_penalty']==[0,0]


def test_old_latest_and_json_last_cannot_substitute_for_expected_tick():
    state={}
    for step in range(20):
        meta=boundary(targets=((.1,.1,0),))
        qa.select_reference(meta,public(),[],seed=23,step=step,memory=state)
    # Latest=21 and JSON-last=9 are failures; unique expected tick20 is complete.
    meta=history(boundary(),(20,21,9))
    meta['hetero_graph']['node_sets'][2]['x'][0][HISTORY_FEATURE_LAYOUT.index('failed')]=0.
    meta['hetero_graph']['node_sets'][2]['x'][0][HISTORY_FEATURE_LAYOUT.index('completed')]=1.
    _,audit=qa.select_reference(meta,public(),[],seed=23,step=20,memory=state)
    assert audit['exploration']['history'][0]['status']=='completed'
    assert all(counts[1]==0 for counts in state['counts'].values())


def test_formal_history_owner_edge_overrides_id_text_and_foreign_robot():
    state={}
    qa.select_reference(boundary(targets=((.1,.1,0),)),public(),[],seed=23,step=0,memory=state)
    meta=history(boundary(),owner=1)
    robots=meta['hetero_graph']['node_sets'][1]
    robots['ids'].append('g2');robots['x'].append([0.]*len(ROBOT_FEATURE_LAYOUT))
    # The ID claims g1, but its formal owner is g2.
    meta['hetero_graph']['node_sets'][2]['ids']=['g1:1']
    _,audit=qa.select_reference(meta,public(),[],seed=23,step=1,memory=state)
    assert audit['exploration']['history'][0]['status']=='unknown'
    assert list(state['counts'].values())[0][1]==0


@pytest.mark.parametrize('x,y,expected',[(.39,.01,(1,0)),(-.01,-.21,(-1,-2)),(0.,0.,(0,0))])
def test_math_floor_spatial_bucket_from_public_float32_nodes(x,y,expected):
    state={}
    _,audit=qa.select_reference(boundary(targets=((x,y,2),)),public(),[],seed=23,step=0,memory=state)
    assert audit['exploration']['selected_frontiers'][0]['key']==['g1','cover',2,*expected]


@pytest.mark.parametrize('change',['floor','task','robot'])
def test_same_xy_separates_floor_source_task_and_robot(change):
    state={}
    qa.select_reference(boundary(targets=((.1,.1,0),)),public(),[],seed=23,step=0,memory=state)
    kwargs=dict(targets=((.1,.1,0),))
    if change=='floor':kwargs['targets']=((.1,.1,1),)
    if change=='task':kwargs['task']='other'
    if change=='robot':kwargs['robot']='g2'
    _,audit=qa.select_reference(history(boundary(**kwargs)),public(kwargs.get('task','cover')),
        [],seed=23,step=1,memory=state)
    row=audit['exploration']['selected_frontiers'][0]
    assert row['attempts_before']==row['failed_attempts_before']==0
    assert len(state['counts'])==2


def test_unknown_still_counts_one_visit_and_failure_counts_beat_visit_counts():
    state={}
    # A fails once. B is visited three times with unknown status.
    qa.select_reference(boundary(targets=((.1,.1,0),)),public(),[],seed=23,step=0,memory=state)
    qa.select_reference(history(boundary(targets=((.7,.1,0),))),public(),[],seed=23,step=1,memory=state)
    for step in (2,3):
        qa.select_reference(boundary(targets=((.7,.1,0),)),public(),[],seed=23,step=step,memory=state)
    slot,audit=qa.select_reference(boundary(),public(),[],seed=23,step=4,memory=state)
    assert slot==1 # Unfailed B wins although it has more visits.
    assert audit['exploration']['memory_penalty']==[0,3]
    assert sorted(state['counts'].values())==[[1,1],[4,0]]


def test_visit_penalty_changes_old_hash_even_when_history_is_missing():
    state={}
    qa.select_reference(boundary(),public(),[],seed=23,step=0,memory=state)
    slot,audit=qa.select_reference(boundary(),public(),[],seed=23,step=1,memory=state)
    assert slot==0 and audit['exploration']['history'][0]['status']=='unknown'
    assert all(value[1]==0 for value in state['counts'].values())


def test_state_updates_are_transactional_ordered_and_reset_per_episode():
    state={}
    with pytest.raises(ValueError,match='order'):
        qa.select_reference(boundary(),public(),[],seed=23,step=1,memory=state)
    assert state=={}
    qa.select_reference(boundary(),public(),[],seed=23,step=0,memory=state)
    saved=deepcopy(state)
    for step in (0,2):
        with pytest.raises(ValueError,match='order'):
            qa.select_reference(boundary(),public(),[],seed=23,step=step,memory=state)
        assert state==saved
    bad=history(boundary());bad['plan_menu'][1]['controls'][0]['target_id']='foreign'
    with pytest.raises(ValueError):
        qa.select_reference(bad,public(),[],seed=23,step=1,memory=state)
    assert state==saved
    fresh={}
    qa.select_reference(boundary(),public(),[],seed=23,step=0,memory=fresh)
    assert fresh==saved


def test_maximum_64_by_three_keys_and_no_silent_eviction():
    state={}
    for step in range(64):
        meta=boundary(targets=((step,0,0),))
        for robot in ('g2','wheeled'):
            meta['hetero_graph']['node_sets'][1]['ids'].append(robot)
            meta['hetero_graph']['node_sets'][1]['x'].append([0.]*len(ROBOT_FEATURE_LAYOUT))
            control=deepcopy(meta['plan_menu'][0]['controls'][0]);control['robot_id']=robot
            meta['plan_menu'][0]['controls'].append(control)
        qa.select_reference(meta,public(),[],seed=23,step=step,memory=state)
    assert len(state['counts'])==192
    assert sum(value[0] for value in state['counts'].values())==192
    with pytest.raises(ValueError,match='64'):
        qa.select_reference(meta,public(),[],seed=23,step=64,memory=state)


@pytest.mark.parametrize('bad',['target','binding_target','type','robot','coordinate','floor','duplicate_robot'])
def test_reject_malformed_or_foreign_frontier_control_without_changing_memory(bad):
    meta=boundary();control=meta['plan_menu'][0]['controls'][0]
    if bad=='target':control['target_id']='foreign'
    if bad=='binding_target':meta['hetero_graph']['binding_contexts'][0]['target_id']='foreign'
    if bad=='type':meta['hetero_graph']['binding_contexts'][0]['target_type']='semantic'
    if bad=='robot':control['robot_id']='foreign'
    if bad=='coordinate':meta['hetero_graph']['node_sets'][0]['x'][0][0]=float('nan')
    if bad=='floor':meta['hetero_graph']['node_sets'][0]['x'][0][5]=.5
    if bad=='duplicate_robot':meta['plan_menu'][0]['controls'].append(deepcopy(control))
    state={}
    with pytest.raises(ValueError):qa.select_reference(meta,public(),[],seed=23,step=0,memory=state)
    assert state=={}


def test_base_utility_dominates_even_failed_memory():
    state={}
    qa.select_reference(boundary(targets=((.1,.1,0),)),public(),[],seed=23,step=0,memory=state)
    meta=history(boundary())
    # More movement is better in v2, after equal desired and frontier counts.
    meta['plan_menu'][0]['controls'].append(dict(robot_id='g2',arm='ASSIGN_STATIC',binding_id=None))
    slot,audit=qa.select_reference(meta,public(),[],seed=23,step=1,memory=state)
    assert slot==0
    assert audit['exploration']['base_utility']==[1,1,2,0]
    assert audit['exploration']['memory_penalty']==[1,1]


@pytest.mark.parametrize('arm',['OPEN','CLOSE','PICK','PLACE','PRESS','ASSIGN_STATIC',
    'TRAVERSE_STAIR','KEEP','HOLD'])
def test_nonfrontier_repeated_semantic_or_elevator_legs_have_no_spatial_penalty(arm):
    state={}
    for step in range(3):
        meta=boundary()
        for plan in meta['plan_menu']:
            plan['controls'][0]['arm']=arm
        slot,audit=qa.select_reference(meta,public(),[],seed=23,step=step,memory=state)
        assert audit['exploration']['selected_frontiers']==[]
        assert audit['exploration']['memory_penalty']==[0,0]
        assert slot==min(range(2),key=lambda i:hashlib.sha256(f'23|{step}|plan{i}'.encode()).digest())
    assert state['counts']=={} and state['previous']==[]


def test_no_memory_matches_native_v2_helper_across_real_menu_arms_and_states():
    pytest.importorskip('yaml')
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm
    for completed in ([],['cover']):
        for seed in (0,23,20261208):
            for step in (0,1,63):
                meta=boundary()
                binding=meta['hetero_graph']['binding_contexts'][0]
                for arm in RequestArm:
                    if arm is RequestArm.ASSIGN_FRONTIER:continue
                    meta['plan_menu'].append(dict(plan_id=arm.value,controls=[dict(
                        robot_id='g1',arm=arm.value,binding_id=binding['binding_id'],target_id=binding['target_id'])]))
                view,_=qa.reference_view(meta,public(),completed)
                expected=int(HabitatObservedProvider.observed_teacher_plan(view,seed=seed,step=step))
                slot,_=qa.select_reference(meta,public(),completed,seed=seed,step=step)
                assert slot==expected


def test_public_audit_and_graph_are_sufficient_to_replay_every_choice_and_state_digest(tmp_path):
    import json
    records=[];state={}
    for step in range(4):
        meta=boundary(prefix=f'patch{step}')
        if step:history(meta,(step,),failed=step%2,completed=1-step%2)
        slot,audit=qa.select_reference(meta,public(),[],seed=23,step=step,memory=state)
        records.append(dict(metadata=meta,slot=slot,audit=audit))
    path=tmp_path/'decisions.json';path.write_text(json.dumps(records))
    replay={};independent={};previous=[]
    def independent_digest(step):
        body=dict(next_step=step,previous=previous,counts=[dict(key=list(key),
            attempts=counts[0],failed_attempts=counts[1]) for key,counts in sorted(independent.items())])
        return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    for step,record in enumerate(json.loads(path.read_text())):
        slot,audit=qa.select_reference(record['metadata'],public(),[],seed=23,step=step,memory=replay)
        assert (slot,audit)==(record['slot'],record['audit'])
        exploration=audit['exploration']
        graph=record['metadata']['hetero_graph']
        if step:
            # The fixture has one formal owner edge and one exact-tick row.
            row=graph['node_sets'][2]['x'][0]
            assert graph['edge_sets'][0]['edge_index']==[[0],[0]]
            assert row[HISTORY_FEATURE_LAYOUT.index('decision_tick_id')]==step
            independent[previous[0]][1]+=int(row[HISTORY_FEATURE_LAYOUT.index('failed')])
        assert exploration['state_digest_before']==independent_digest(step)
        frontiers=dict(zip(graph['node_sets'][0]['ids'],graph['node_sets'][0]['x']))
        bindings={b['binding_id']:b for b in graph['binding_contexts']}
        keys=[]
        import math
        for plan in record['metadata']['plan_menu']:
            c=plan['controls'][0];b=bindings[c['binding_id']];x=frontiers[c['target_id']]
            keys.append((c['robot_id'],b['source_task_id'],int(x[5]),math.floor(x[0]/.2),math.floor(x[1]/.2)))
        expected=min(range(len(keys)),key=lambda i:(independent.get(keys[i],[0,0])[1],
            independent.get(keys[i],[0,0])[0],hashlib.sha256(f'23|{step}|plan{i}'.encode()).digest()))
        assert record['slot']==expected
        assert exploration['base_utility']==[1,1,1,0]
        independent.setdefault(keys[expected],[0,0])[0]+=1;previous=[keys[expected]]
        assert exploration['state_digest_after']==independent_digest(step+1)
    assert replay==state


def test_native_base_eligibility_and_all_four_utilities_match_on_joint_menus():
    import random
    from c3_dreamerv3_habitat_env import HabitatObservedProvider
    from graph_scorer.c3.planning.contracts import RequestArm
    rng=random.Random(20261208)
    for case in range(30):
        meta=boundary(targets=((.1,.1,0),(.7,.1,0),(1.1,.1,0)))
        public_tasks=dict(subtasks=[dict(id='cover',type='coverage'),
            dict(id='open',type='manipulate',semantic_goal={'operation':'open'}),
            dict(id='inspect',type='semantic_search',semantic_goal={'operation':'locate'})],precedence=[['open','inspect']])
        completed=[] if case%3==0 else ['open'] if case%3==1 else ['open','inspect','cover']
        for i,binding in enumerate(meta['hetero_graph']['binding_contexts']):
            binding['source_task_id']=public_tasks['subtasks'][i]['id']
            binding['x'][BINDING_FEATURE_LAYOUT.index('precedence_ready')]=float(i!=2 or 'open' in completed)
        meta['hetero_graph']['node_sets'][1]['ids']=['g1','g2','wheeled']
        meta['hetero_graph']['node_sets'][1]['x']=[[0.]*len(ROBOT_FEATURE_LAYOUT)]*3
        meta['plan_menu']=[]
        for i in range(25):
            controls=[]
            for robot in ('g1','g2','wheeled'):
                binding=rng.choice(meta['hetero_graph']['binding_contexts'])
                controls.append(dict(robot_id=robot,arm=rng.choice(list(RequestArm)).value,
                    binding_id=binding['binding_id'],target_id=binding['target_id']))
            meta['plan_menu'].append(dict(plan_id=f'joint{i}',controls=controls))
        view,_=qa.reference_view(meta,public_tasks,completed)
        expected=int(HabitatObservedProvider.observed_teacher_plan(view,seed=20261208,step=case))
        slot,_=qa.select_reference(meta,public_tasks,completed,seed=20261208,step=case)
        assert slot==expected


def test_run_loop_reuses_one_fresh_memory_before_each_env_step_without_claiming_success(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from test_task_solvability_qa import batch_fixture
    batch,row=batch_fixture(tmp_path,monkeypatch)
    row['variant']['taskir']=public();batch['reference']['tie_seed']=23
    metadata=boundary();metadata['skill_state']={}
    seen=[]
    class Env:
        boundary=NS(metadata=metadata,identity='boundary',validate=lambda:None)
        provider=NS(task_order=NS(completed_task_ids=[]))
        def reset(self):return {'is_last':False}
        def step(self,action):
            seen.append(int(action['plan']))
            if len(seen)==2:raise RuntimeError('intentional fixture stop, no physical execution')
            return {'is_last':False}
        def close(self):pass
    monkeypatch.setitem(sys.modules,'c3_dreamerv3_habitat_env',NS(make_env=lambda **kwargs:Env()))
    monkeypatch.setitem(sys.modules,'train_c3_dreamerv3_official',NS(worker_specs=lambda *a,**k:[{'kwargs':{}}]))
    monkeypatch.setattr(qa,'actual_reset',lambda *a:row['expected_reset'])
    monkeypatch.setattr(qa,'observation_hash',lambda obs:'observation')
    result=qa.run_episode(tmp_path,row['protocol_episode_id'])
    assert result['status']=='operational_error' and 'intentional fixture stop' in result['error']
    assert seen==[1,0]
    decisions=qa.json_lines(qa.episode_directory(tmp_path,batch,row['protocol_episode_id'])/'decisions.jsonl')
    assert [d['task_state']['exploration']['history'][0]['status'] for d in decisions[1:]]==['unknown']
    assert decisions[0]['task_state']['exploration']['selected_frontiers'][0]['attempts_before']==0
