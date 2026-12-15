import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from c3_nsr_evaluation import PredictionPairs,aligned_labels,score_episode,pooled_result,audit_kb_reset
from test_nsr_delivered_integration import frame
from graph_scorer.c3.planning.feasibility_tensor import tensorize_frame
from test_nsr_learner import nsr_observations


def test_missing_forecast_unavailable_zero_evaluated_denominator():
    metric=PredictionPairs();metric.add(None,np.array([1,0]),np.array([True,True]))
    assert metric.result()==dict(status='unavailable',eligible_count=2,evaluated_count=0,ap=None,brier=None,positive_count=0)


def test_ap_is_pooled_and_ties_are_not_order_dependent():
    metric=PredictionPairs()
    metric.add(np.array([.9,.8]),np.array([1,0]),np.ones(2,bool))
    metric.add(np.array([.7,.6]),np.array([1,0]),np.ones(2,bool))
    assert metric.result()['ap']==pytest.approx(5/6)
    assert metric.result()['brier']==pytest.approx((.01+.64+.09+.36)/4)
    tie=PredictionPairs();tie.add(np.array([.5,.5]),np.array([0,1]),np.ones(2,bool))
    assert tie.result()['ap']==.5


def test_mask_nan_and_no_positives_do_not_fabricate_scores():
    metric=PredictionPairs()
    metric.add(np.array([np.nan,.4,99]),np.array([1,0,-1]),np.array([True,True,False]))
    assert metric.result()['evaluated_count']==1 and metric.result()['ap'] is None
    assert metric.result()['eligible_count']==2


def test_generation_change_is_unavailable():
    a,_=frame(0); b,_=frame(1,generation=1)
    before=tensorize_frame(a,entity_capacity=128,robot_capacity=3)
    after=tensorize_frame(b,entity_capacity=128,robot_capacity=3)
    _,mask=aligned_labels(before,after)
    assert not mask.any()


def test_real_metric_caller_uses_prefix_and_final_step_events():
    obs,_=nsr_observations()
    obs={k:np.repeat(v[0,:1],22,axis=0) for k,v in obs.items()}
    obs['is_last'][:]=False
    records=[];menus=[]
    for t in range(22):
        current,plans=frame(t)
        records.append(tensorize_frame(current,entity_capacity=128,robot_capacity=3));menus.append(plans)
    calls=[]
    def predictor(prefix,plans,h,slots,valid):
        calls.append((len(plans),h,slots.copy()))
        assert all(len(v)==len(plans) for v in prefix.values())
        assert len(slots)==h-1 and valid.all()
        p=np.full((1,128,3,10,3),.4)
        return dict(condition=p,unlock=p,block=p,matched=np.array([True]))
    # plans[2] is HOLD and is representable at every origin.
    pairs,counts=score_episode(obs,np.full(22,2,np.int32),records,menus,predictor)
    result=pooled_result([(pairs,counts)])
    assert result['event_scope']=='final_step_H_minus_1_to_H'
    assert set(h for _,h,_ in calls)=={1,5,10,20}
    for h in (1,5,10,20):
        assert counts[h]['eligible_windows']==22-h
        assert all(y==0 for _,y in pairs[h,'unlock',0].rows)


def test_kb_reset_requires_empty_worker_state(tmp_path):
    from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB
    kb=DynamicSemanticKB();kb.reset('episode')
    (tmp_path/'kb_reset.json').write_text(json.dumps(kb.state_dict()))
    obs=dict(kb_reliability=np.zeros((128,3,10,7),np.float32),
             kb_reliability_valid=np.zeros((128,3,10),bool))
    assert audit_kb_reset(tmp_path,obs)['observed_updates']==0
    state=kb.state_dict();state['observed_updates']=1
    (tmp_path/'kb_reset.json').write_text(json.dumps(state))
    with pytest.raises(ValueError,match='carry-over'): audit_kb_reset(tmp_path,obs)


def test_training_extras_are_explicitly_masked_unavailable():
    from evaluate_c3_world_model import add_training_only_report_fields
    batch={'plan':np.zeros((1,3),np.int32)}
    spaces={k:SimpleNamespace(dtype=dtype,shape=shape) for k,dtype,shape in [
        ('nsr_next_labels',np.int8,(128,3,10,3)),('nsr_next_mask',bool,(128,3,10,3)),
        ('nsr_next_matched',bool,(128,)),('nsr_execution_mask',bool,())]}
    add_training_only_report_fields(batch,spaces)
    assert not batch['nsr_next_mask'].any() and not batch['nsr_execution_mask'].any()
    assert np.all(batch['nsr_next_labels']==-1)


def binding_fixture(tmp_path):
    from c3_evaluation_contract import pin_checkpoint,file_sha256
    from c3_nsr_evaluation import runtime_binding
    from graph_scorer.c3.planning.canonical import sha256_hex
    run=tmp_path/'run';(run/'ckpt/one').mkdir(parents=True)
    (run/'ckpt/one/agent.pkl').write_bytes(b'fixed checkpoint bytes')
    (run/'ckpt/one/done').write_text('done')
    (run/'ckpt/latest').write_text('one');(run/'config.yaml').write_text('agent: {}')
    integration={'nsr':{'kb_prior':{'alpha0':2.,'beta0':.5}},'teacher_bc':{'scale':0}}
    integration['nsr_evaluation_binding']=runtime_binding({},integration)
    (run/'integration.json').write_text(json.dumps(integration))
    for name in ('worker_spec.json','lineage.json','action_input_schema.json'):
        (run/name).write_text('{}')
    (run/'nsr_schema.json').write_text(json.dumps({'current_fields':{}}))
    pinned=pin_checkpoint(run,tmp_path/'evaluation')
    manifest={'frozen_sha256':'a'*64,'observation_spaces':{}}
    experiment=dict(schema='c3_nsr_experiment_v1',checkpoint_agent_sha256=pinned['agent_sha256'],
        config_sha256=pinned['config_sha256'],integration_sha256=file_sha256(run/'integration.json'),
        binding_sha256=sha256_hex(integration['nsr_evaluation_binding']),frozen_sha256='a'*64,
        abi_sha256={name:file_sha256(run/name) for name in
            ('nsr_schema.json','worker_spec.json','lineage.json','action_input_schema.json')},
        scope='dev_engineering_smoke')
    path=tmp_path/'experiment.json';path.write_text(json.dumps(experiment))
    return run,pinned,path,manifest


def test_real_binding_accepts_exact_bytes_then_rejects_checkpoint_tamper(tmp_path):
    from c3_nsr_evaluation import validate_binding
    run,pin,path,manifest=binding_fixture(tmp_path)
    assert validate_binding(run,pin,path,manifest,{})['experiment']['scope']=='dev_engineering_smoke'
    checkpoint=Path(pin['path'])/'agent.pkl';checkpoint.chmod(0o644);checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint'): validate_binding(run,pin,path,manifest,{})


@pytest.mark.parametrize('field',['condition','sources','prior','agent','prototype'])
def test_rule_condition_prior_config_and_prototype_fail_closed(tmp_path,field):
    from c3_nsr_evaluation import validate_binding
    run,pin,path,manifest=binding_fixture(tmp_path)
    integration=json.loads((run/'integration.json').read_text());binding=integration['nsr_evaluation_binding']
    if field=='condition': binding['condition']['schema_sha256']='f'*64
    if field=='sources': binding['sources']['scripts/c3_feasibility_reasoner.py']='f'*64
    if field=='prior': integration['nsr']['kb_prior']['alpha0']=99
    if field=='agent': binding['agent']['changed']=True
    if field=='prototype': binding['kb_prototype']={'source':'unaudited'}
    (run/'integration.json').write_text(json.dumps(integration))
    with pytest.raises(ValueError): validate_binding(run,pin,path,manifest,{})


def frozen_fixture(path,extra=False):
    import hashlib
    from evaluate_c3_world_model import canonical_bytes
    from c3_evaluation_contract import file_sha256
    path.mkdir()
    arrays={'obs__base':np.array([[1.],[2.]],np.float32),'plan':np.zeros(2,np.int32)}
    spaces={'base':dict(dtype='<f4',shape=[1])}
    if extra: arrays['obs__nsr_test']=np.array([False,True]);spaces['nsr_test']=dict(dtype='|b1',shape=[])
    np.savez(path/'episode.npz',**arrays)
    manifest=dict(schema='c3_frozen_observed_openloop',worker_spec_sha256='0'*64,observation_spaces=spaces,
        episodes=[dict(file='episode.npz',sha256=file_sha256(path/'episode.npz'),
            scene_id='scene',variant_id='v',episode_seed=7,observations=2,transitions=1)])
    manifest['frozen_sha256']=hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (path/'manifest.json').write_text(json.dumps(manifest))
    return manifest


def test_derived_abi_keeps_parent_projection_and_detects_resealed_tamper(tmp_path):
    from c3_nsr_evaluation import derive_dataset
    from evaluate_c3_world_model import verify_dataset,canonical_bytes
    from c3_evaluation_contract import file_sha256
    import hashlib
    parent=tmp_path/'parent';child=tmp_path/'child'
    frozen_fixture(parent);frozen_fixture(child,True)
    for directory,enabled in ((parent,False),(child,True)):
        spec=directory/'spec.json';spec.write_text(json.dumps({'kwargs':{'nsr_enabled':enabled}}))
        m=json.loads((directory/'manifest.json').read_text());m['worker_spec_sha256']=file_sha256(spec);m.pop('frozen_sha256')
        m['frozen_sha256']=hashlib.sha256(canonical_bytes(m)).hexdigest();(directory/'manifest.json').write_text(json.dumps(m))
    derive_dataset(parent,child,parent/'spec.json',child/'spec.json')
    verify_dataset(child)
    np.savez(child/'episode.npz',obs__base=np.array([[9.],[2.]],np.float32),
             obs__nsr_test=np.array([False,True]),plan=np.zeros(2,np.int32))
    m=json.loads((child/'manifest.json').read_text());m['episodes'][0]['sha256']=file_sha256(child/'episode.npz');m.pop('frozen_sha256')
    m['frozen_sha256']=hashlib.sha256(canonical_bytes(m)).hexdigest();(child/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='projection'): verify_dataset(child)


def test_sidecars_cannot_omit_frames_or_escape_dataset(tmp_path):
    from c3_nsr_evaluation import verify_sidecars
    from c3_evaluation_contract import file_sha256
    d=tmp_path/'nsr';d.mkdir();(d/'frame_000000.npz').write_bytes(b'frame')
    row={'nsr_directory':'nsr','observations':1,'nsr_sidecars':{'nsr/frame_000000.npz':file_sha256(d/'frame_000000.npz')}}
    with pytest.raises(ValueError,match='incomplete'):verify_sidecars(tmp_path,row)
    row['nsr_sidecars']={'../outside':'0'*64}
    with pytest.raises(ValueError,match='sidecar'):verify_sidecars(tmp_path,row)


def test_events_are_final_step_not_cumulative(monkeypatch):
    import c3_nsr_evaluation as evaluation
    obs,_=nsr_observations();obs={k:np.repeat(v[0,:1],6,axis=0) for k,v in obs.items()};obs['is_last'][:]=False
    frames=[frame(t) for t in range(6)]
    records=[tensorize_frame(f,entity_capacity=128,robot_capacity=3) for f,_ in frames]
    def labels(origin,target):
        y=np.full((128,3,10,3),int(target.audit['boundary']['step']>0),np.int8)
        return y,np.ones_like(y,bool)
    monkeypatch.setattr(evaluation,'aligned_labels',labels)
    def predictor(*args):
        p=np.zeros((1,128,3,10,3));return dict(condition=p,unlock=p,block=p,matched=np.array([True]))
    pairs,_=score_episode(obs,np.full(6,2,np.int32),records,[p for _,p in frames],predictor)
    assert pairs[1,'unlock',0].result()['positive_count']>0
    assert pairs[5,'unlock',0].result()['positive_count']==0


def test_dataset_entry_consumes_bound_frames_and_marks_no_feas_unavailable(tmp_path):
    from dataclasses import asdict
    from c3_nsr_evaluation import evaluate_dataset
    from c3_evaluation_contract import file_sha256
    from graph_scorer.c3.planning.feasibility_tensor import write_record
    obs,_=nsr_observations();obs={k:v[0].copy() for k,v in obs.items()}
    directory=tmp_path/'nsr';directory.mkdir()
    for t in range(3):
        current,plans=frame(t);record=tensorize_frame(current,entity_capacity=128,robot_capacity=3)
        write_record(directory/f'frame_{t:06d}.npz',record)
        for key,value in record.current_inputs().items(): obs['nsr_'+key][t]=value
        (directory/f'menu_{t:06d}.json').write_text(json.dumps([
            dict(plan_id=p.plan_id,controls=[asdict(c) for c in p.controls]) for p in plans]))
    arrays={f'obs__{k}':v for k,v in obs.items()};arrays['plan']=np.full(3,2,np.int32)
    np.savez(tmp_path/'episode.npz',**arrays)
    row=dict(file='episode.npz',observations=3,nsr_directory='nsr',
        nsr_sidecars={str(p.relative_to(tmp_path)):file_sha256(p) for p in directory.iterdir()})
    manifest=dict(burnin=1,observation_spaces={k:{} for k in obs},episodes=[row])
    agent=SimpleNamespace(model=SimpleNamespace(feasibility_mode='no_feas'))
    result=evaluate_dataset(agent,tmp_path,manifest,seed=3)
    assert result['horizons']['1']['windows']['predicted_windows']==0
    assert all(v['status']=='unavailable' for v in result['horizons']['1']['metrics']['condition'].values())
    arrays['obs__nsr_entity_present'][0,0]=~arrays['obs__nsr_entity_present'][0,0]
    np.savez(tmp_path/'episode.npz',**arrays)
    with pytest.raises(ValueError,match='delivered frame'):evaluate_dataset(agent,tmp_path,manifest,seed=3)


def test_actual_score_dispatch_recognizes_training_nsr_schema_and_rejects_missing_binding(tmp_path,monkeypatch):
    import evaluate_c3_world_model as evaluation
    import train_c3_dreamerv3_official as training
    import c3_dreamerv3_graph_agent as models
    run=tmp_path/'run';(run/'ckpt/one').mkdir(parents=True)
    (run/'ckpt/latest').write_text('one');(run/'ckpt/one/agent.pkl').write_bytes(b'fixture')
    (run/'ckpt/one/done').write_text('done')
    (run/'config.yaml').write_text('''agent:
  actor_type: semantic_set
  nsr_schema: c3_condition_effect_single_control_v1
seed: 3
jax: {platform: cpu, prealloc: false}
logdir: unused
batch_size: 1
batch_length: 3
replay_context: 0
report_length: 3
''')
    (run/'integration.json').write_text('{}')
    dataset=tmp_path/'data';m=frozen_fixture(dataset)
    m.pop('frozen_sha256');m.update(burnin=1,max_horizon=20,action_space={'dtype':'<i4','shape':[],'low':0,'high':1})
    import hashlib
    m['frozen_sha256']=hashlib.sha256(evaluation.canonical_bytes(m)).hexdigest()
    (dataset/'manifest.json').write_text(json.dumps(m))
    monkeypatch.setattr(training,'verify_upstream',lambda p:p)
    monkeypatch.setattr(models,'create_graph_agent',lambda *args:SimpleNamespace())
    loaded=[];monkeypatch.setattr(evaluation,'load_checkpoint',lambda *args:loaded.append(True))
    args=SimpleNamespace(platform='cpu',dataset=dataset,run=run,output=tmp_path/'score',
        require_independent=False,upstream=tmp_path,batch_size=1,audit_full_episode=False)
    with pytest.raises(ValueError,match='training-time evaluation binding'):evaluation.score(args)
    assert not loaded


@pytest.mark.parametrize('tamper',['hash_only','proof_and_hash','missing_proof'])
def test_resealed_child_spec_cannot_change_execution_contract(tmp_path,tamper):
    import hashlib
    from c3_nsr_evaluation import derive_dataset
    from evaluate_c3_world_model import verify_dataset,canonical_bytes
    from c3_evaluation_contract import file_sha256
    parent=tmp_path/'parent';child=tmp_path/'child'
    frozen_fixture(parent);frozen_fixture(child,True)
    for directory,enabled in ((parent,False),(child,True)):
        spec=directory/'spec.json';spec.write_text(json.dumps({'kwargs':{'nsr_enabled':enabled,'max_segments':64}}))
        m=json.loads((directory/'manifest.json').read_text());m['worker_spec_sha256']=file_sha256(spec);m.pop('frozen_sha256')
        m['frozen_sha256']=hashlib.sha256(canonical_bytes(m)).hexdigest();(directory/'manifest.json').write_text(json.dumps(m))
    original={p.name:p.read_bytes() for p in parent.iterdir()}
    derive_dataset(parent,child,parent/'spec.json',child/'spec.json');verify_dataset(child)
    m=json.loads((child/'manifest.json').read_text())
    spec=json.loads((child/'spec.json').read_text());spec['kwargs']['max_segments']=999
    (child/'spec.json').write_text(json.dumps(spec));m['worker_spec_sha256']=file_sha256(child/'spec.json')
    if tamper=='proof_and_hash':
        m['nsr_derivation']['spec_evidence']={
            'parent':dict(raw_utf8=(parent/'spec.json').read_text(),sha256=file_sha256(parent/'spec.json')),
            'extension':dict(raw_utf8=(child/'spec.json').read_text(),sha256=file_sha256(child/'spec.json'))}
    if tamper=='missing_proof':m['nsr_derivation'].pop('spec_evidence',None)
    m.pop('frozen_sha256');m['frozen_sha256']=hashlib.sha256(canonical_bytes(m)).hexdigest()
    (child/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='spec'):verify_dataset(child)
    assert original=={p.name:p.read_bytes() for p in parent.iterdir()}


def test_agent_binding_config_roundtrip(tmp_path):
    import elements
    from c3_nsr_evaluation import same_agent_config
    config = elements.Config({'agent': {'layers': [32, 64], 'nested': {'enabled': True}}})
    path = str(tmp_path / 'config.yaml')
    config.save(path)
    restored = elements.Config.load(path).agent
    saved = json.loads(json.dumps(dict(config.agent)))
    assert same_agent_config(restored, saved)
    assert not same_agent_config(restored, dict(saved, layers=[64, 32]))
    assert not same_agent_config(restored, dict(saved, nested={'enabled': 1}))
    assert not same_agent_config(restored, dict(saved, extra=None))


def test_frozen_reset_identity_replays_absolute_index_and_checks_hash(tmp_path):
    from evaluate_c3_policy import bind_frozen_ids, file_sha256
    from train_c3_dreamerv3_official import episode_worker_spec
    spec = {'kwargs': {'nsr_enabled': True}}
    rows = []
    for i in range(2):
        path = tmp_path / f'nsr_{i}' / 'frame_000000.json'
        path.parent.mkdir()
        boundary = dict(step=0, episode_id=f'habitat-observed:{i:032x}')
        path.write_text(json.dumps(dict(audit=dict(boundary=boundary))))
        rows.append(dict(nsr_directory=path.parent.name,
                         nsr_sidecars={str(path.relative_to(tmp_path)): file_sha256(path)}))
    bind_frozen_ids(spec, tmp_path, rows)
    worker = episode_worker_spec(spec, 1)
    assert worker['frozen_reset_ids'][worker['worker_episode_index']] == boundary['episode_id']
    with pytest.raises(ValueError, match='duplicate'):
        bind_frozen_ids(spec, tmp_path, rows[:1]*2)
    path.write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        bind_frozen_ids(spec, tmp_path, rows)
    legacy = {'kwargs': {}}
    bind_frozen_ids(legacy, tmp_path, rows)
    assert 'frozen_reset_ids' not in legacy


def test_reset_diagnostic_rejects_changed_nsr_field(tmp_path):
    from evaluate_c3_policy import verify_episode_start, observation_sha256
    obs = dict(nsr_context_node=np.array([2, 1]), reward=np.array(0.))
    np.savez(tmp_path/'episode.npz', obs__nsr_context_node=np.array([[1, 2]]),
             obs__reward=np.array([0.]))
    with pytest.raises(ValueError, match=r"changed_fields=\['nsr_context_node'\]"):
        verify_episode_start(tmp_path, {'file':'episode.npz'}, obs, observation_sha256(obs, obs), obs)
