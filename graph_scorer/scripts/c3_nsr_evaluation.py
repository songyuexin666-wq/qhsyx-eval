"""Fail-closed NSR provenance and pooled identity-matched metrics."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from c3_evaluation_contract import file_sha256, verify_checkpoint
from graph_scorer.c3.planning.canonical import sha256_hex
from graph_scorer.c3.planning.feasibility_contract import schema_manifest, CHANNELS

HORIZONS=(1,5,10,20)
D1_DATA='deb03f82662f42fb35c195f9e44d83358abcae6d63f24dd891145e236cdf02d9'
D1_TRAIN='6ad86d848d25ecf03ebf4c05eb807529fc116e43'
# Exact old -> new pairs for one reviewed Dev migration only.
D1_PATCH={
    "scripts/c3_nsr_policy.py": [
        "ff0a4433f9ef5164477b750f915ba44858290ef6e463b5339e150add8a74eeef",
        "0007f945f74488b8e418ffeb0a439c4a20628c4b33a60149a1cbdccd389ddd2f"
    ],
    "graph_scorer/c3/world_model/nsr_delivered.py": [
        "f5225656c5954c8714ea2d91cbb04710e858a09e76c54c9614d3dd30c42b317b",
        "ee32c69a65205c20d4e7e2b415bedc034699fd96cd52a6ba7d768cd9174e9909"
    ]
}
GOAL_SOURCES={
    "graph_scorer/c3/planning/candidate_semantics.py": "124e8da76bbad91b7d49aacf317441c844ece94774b3ae0d0c76f47ab1536165",
    "graph_scorer/c3/world_model/raw_graph.py": "4cf1aa2a0e06a95de1d65bef0e2693cfe8d26f0035847f05224e542d4c1f0b72",
    "graph_scorer/c3/world_model/upstream_observed.py": "d1a784b563fd61fd53ae1320712437ab3591eb8d6ac23af8bb1de1642252bc9c"
}


LIFT_TRAIN = 'e0fe616af4272ea03ede42ff238fa02c9e6d1d7f'
LIFT_AGENT = 'b83150bc7627c58847327807ebeb2b7a3e518ad8079a78aa06521acd9e51c7a8'
LIFT_EXECUTOR = {
    'scripts/c3_d1_repair.py': (
        'fea2132c6ecce649a4af925ca720c5effbf69dffbf7c59ba63b80b2ddf4b6219',
        '96de41346501afd0607fd8fd3ec034f8ab3ae5b5dae769582c8b0d8f1b398b56'),
    'scripts/c3_dreamerv3_habitat_env.py': (
        '887f2f443b3e73d6c329e3ef2ae479ee0f6d472c85beb73cb9917eeb881ad9bd',
        'c2bc9bbca9a129c8b4571c1d40c91cc9289933e1a90222f77b893fffd696d329'),
}


def dev_migration(run,experiment,manifest,saved,current):
    if ((experiment or {}).get('scope')!='dev_engineering_smoke' or manifest.get('independence')
            or manifest.get('frozen_sha256')!=D1_DATA or manifest.get('nsr_derivation')):
        return None
    train=json.loads((Path(run)/'run_manifest.json').read_text())
    if train.get('git_sha') == LIFT_TRAIN:
        req = train['request']
        if ((train['method'],train['suite'],train['phase'],req['steps'],req['stage'],req['seed'])
                != ('lift_nsr','dev','smoke',2000,'train',20261208)
                or experiment.get('checkpoint_agent_sha256') != LIFT_AGENT):
            return None
        sources = dict(current['sources'])
        for path,(old,new) in LIFT_EXECUTOR.items():
            if sources.get(path)!=new or saved['sources'].get(path)!=old:
                return None
            sources[path]=old
        if dict(current,sources=sources)!=saved:
            return None
        return dict(training_git_sha=LIFT_TRAIN,eval_sources=current['sources'],
                    reason='elevator_executor_only')
    if (train.get('git_sha'),train.get('method'),train.get('suite'),train.get('phase'),
        train['request'].get('steps'),train['request'].get('stage'))!=(D1_TRAIN,'lift_nsr','dev','smoke',10000,'train'):
        return None
    sources=dict(current['sources'])
    for path,(old,new) in D1_PATCH.items():
        if sources.get(path)!=new or saved['sources'].get(path)!=old:
            return None
        sources[path]=old
    for path,digest in GOAL_SOURCES.items():
        if sources.pop(path,None)!=digest:
            return None
    if dict(current,sources=sources)!=saved:
        return None
    return dict(training_git_sha=D1_TRAIN,eval_sources=current['sources'],
                reason='delivered_target_xy_and_top8_boundary')


def runtime_binding(config, integration):
    """Persist at training time; evaluation compares instead of refreshing hashes."""
    root=Path(__file__).resolve().parents[1]
    files=['scripts/c3_condition_effect.py','scripts/c3_feasibility_reasoner.py',
           'scripts/c3_empirical.py','scripts/c3_nsr_replay.py','scripts/c3_nsr_baselines.py','scripts/c3_dreamerv3_graph_agent.py',
           'graph_scorer/c3/planning/feasibility_adapter.py',
           'graph_scorer/c3/planning/feasibility_contract.py',
           'graph_scorer/c3/planning/feasibility_tensor.py',
           'graph_scorer/c3/world_model/nsr_delivered.py',
           'graph_scorer/c3/world_model/dynamic_semantic_kb.py']
    if config.get('nsr_recover_uncertain') or config.get('teacher_bc_receipts'):
        files.extend(['scripts/c3_nsr_policy.py', 'scripts/c3_semantic_teacher.py',
                      'scripts/c3_semantic_set.py'])
    if config.get('d1_calibrated'):
        files.append('scripts/c3_d1_scoring.py')
    if config.get('d1_repair'):
        files.extend(['scripts/c3_d1_repair.py','scripts/c3_dreamerv3_habitat_env.py'])
    files.extend(GOAL_SOURCES)
    files.extend(['scripts/c3_joint_actions.py', 'scripts/c3_frontier_tracking.py'])
    if config.get('nsr_route_counts') is not None:
        files.append('scripts/c3_route_calibration.py')
    if config.get('nsr_spatial_carry','off') != 'off' or config.get('nsr_task_carry','off') != 'off':
        files.append('scripts/c3_condition_carry.py')
    return dict(schema='c3_nsr_evaluation_binding_v1',condition=schema_manifest(),
        sources={p:file_sha256(root/p) for p in files},
        agent=dict(config),nsr=integration['nsr'],
        inputs=integration.get('observation_spaces',integration.get('obs_space')),
        teacher=integration.get('teacher_bc'),
        kb_initialization='episode_reset_prior_only',kb_prototype=None)


def same_agent_config(current, saved):
    def canonical(config):
        return json.dumps(dict(config), sort_keys=True, allow_nan=False)
    return canonical(current) == canonical(saved)


def validate_binding(run, pinned, experiment_path, manifest, agent_config=None):
    verify_checkpoint(pinned)
    integration_path=Path(run)/'integration.json'
    integration=json.loads(integration_path.read_text())
    saved=integration.get('nsr_evaluation_binding')
    if not saved: raise ValueError('NSR checkpoint lacks training-time evaluation binding')
    # elements.Config restores sequences as tuples. integration.json stores arrays.
    if agent_config is not None and not same_agent_config(agent_config, saved['agent']):
        raise ValueError('NSR checkpoint agent configuration differs from training binding')
    experiment=json.loads(Path(experiment_path).read_text()) if experiment_path else None
    current=runtime_binding(saved['agent'],integration)
    migration=None
    if saved!=current:
        migration=dev_migration(run,experiment,manifest,saved,current)
        if not migration:
            raise ValueError('NSR rule/condition/KB/model source or prior mismatch')
    abi_paths={name:Path(run)/name for name in ('nsr_schema.json','worker_spec.json','lineage.json','action_input_schema.json')}
    abi_hashes={name:file_sha256(path) for name,path in abi_paths.items()}
    model_abi=json.loads(abi_paths['nsr_schema.json'].read_text())
    fields=model_abi['current_fields']
    spaces=manifest['observation_spaces']
    if any(spaces.get(k)!=v for k,v in fields.items()):
        raise ValueError('NSR dataset differs from trained observation ABI')
    if any(k.startswith(('nsr_','kb_')) and k not in fields for k in spaces):
        raise ValueError('unexpected NSR observation extension')
    expected=dict(schema='c3_nsr_experiment_v1',abi_sha256=abi_hashes,checkpoint_agent_sha256=pinned['agent_sha256'],
        config_sha256=pinned['config_sha256'],integration_sha256=file_sha256(integration_path),
        binding_sha256=sha256_hex(saved),frozen_sha256=manifest['frozen_sha256'])
    if not experiment or any(experiment.get(k)!=v for k,v in expected.items()):
        raise ValueError('NSR experiment checkpoint/config/dataset binding mismatch')
    if experiment.get('scope') not in ('dev_engineering_smoke','formal_independent'):
        raise ValueError('explicit NSR experiment scope required')
    if experiment['scope']=='formal_independent':
        from c3_holdout_audit import validate_independence
        from c3_evaluation_contract import validate_checkpoint_audit
        audit=validate_independence(manifest,required_scope=experiment.get('independence_scope','scene_disjoint'))
        if str(Path(run).resolve()) not in audit['source_runs']: raise ValueError('NSR run outside C5 source ancestry')
        validate_checkpoint_audit(pinned,audit)
    if saved['kb_prototype'] is not None or saved['kb_initialization']!='episode_reset_prior_only':
        raise ValueError('prototype evaluation requires audited training-source importer; unavailable')
    return dict(experiment=experiment,binding=saved,experiment_sha256=file_sha256(experiment_path),dev_migration=migration)


def audit_kb_reset(directory, observation):
    """Worker evidence is necessary: prior-looking arrays alone prove nothing."""
    directory=Path(directory)
    reset=json.loads((directory/'kb_reset.json').read_text())
    if reset['observed_updates']!=0 or reset['events'] or reset['rows'] or reset['training_source_sha256'] is not None:
        raise ValueError('KB reset contains episode carry-over/prototype evidence')
    from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB
    expected={k:getattr(DynamicSemanticKB,k) for k in ('alpha0','beta0','decay','failure_weight')}
    if reset['prior']!=expected: raise ValueError('KB reset prior mismatch')
    valid=np.asarray(observation['kb_reliability_valid'],bool)
    values=np.asarray(observation['kb_reliability'])
    if (not np.allclose(values[...,0][valid],.8,rtol=0,atol=1e-7)
            or np.any(values[...,1:][valid])):
        raise ValueError('KB reset numeric observation disagrees with prior')
    return dict(episode_id=reset['episode_id'],sha256=file_sha256(directory/'kb_reset.json'),observed_updates=0)


class PredictionPairs:
    """Exact pooled AP (threshold ties grouped), Brier and valid counts."""
    def __init__(self): self.rows=[]; self.eligible=0
    def add(self, probability, label, mask):
        label=np.asarray(label); mask=np.asarray(mask,bool)
        if label.shape!=mask.shape: raise ValueError('label/mask shape mismatch')
        self.eligible+=int(mask.sum())
        if probability is None: return
        p=np.asarray(probability)
        if p.shape!=label.shape: raise ValueError('forecast shape mismatch')
        good=mask & np.isfinite(p)
        if np.any((p[good]<0)|(p[good]>1)) or np.any(~np.isin(label[good],[0,1])):
            raise ValueError('probability/binary label outside range')
        self.rows.extend(zip(p[good].astype(float).tolist(),label[good].astype(int).tolist()))
    def result(self):
        n=len(self.rows)
        if not n: return dict(status='unavailable',eligible_count=self.eligible,evaluated_count=0,ap=None,brier=None,positive_count=0)
        pairs=np.asarray(self.rows); p,y=pairs[:,0],pairs[:,1]
        order=np.argsort(-p,kind='stable'); p,y=p[order],y[order]
        ends=np.r_[np.flatnonzero(p[1:]!=p[:-1]),n-1]
        tp=np.cumsum(y)[ends]; positive=int(y.sum())
        ap=float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/positive) if positive else None
        return dict(status='available',eligible_count=self.eligible,evaluated_count=n,
            ap=ap,ap_status='available' if positive else 'no_positive_labels',
            brier=float(np.mean((p-y)**2)),positive_count=positive)


def aligned_labels(origin, target):
    """Delivered target labels in origin axes, including nonadjacent endpoints."""
    from graph_scorer.c3.planning.feasibility_tensor import validate_batch
    validate_batch(origin);validate_batch(target)
    b,n=origin.audit['boundary'],target.audit['boundary']
    if b['episode_id']!=n['episode_id'] or n['step']<b['step']:
        raise ValueError('target outside origin episode/future boundary')
    labels=np.full_like(origin.arrays['entity_feasibility'],-1)
    mask=np.zeros_like(origin.arrays['entity_feasibility_known'])
    future={c['key']:i for i,c in enumerate(target.audit['contexts']) if c['matchable']}
    for e,c in enumerate(origin.audit['contexts']):
        if not c['matchable'] or c['key'] not in future: continue
        for r,robot in enumerate(origin.audit['robot_ids']):
            if robot not in target.audit['robot_ids']: continue
            rr=target.audit['robot_ids'].index(robot);j=future[c['key']]
            labels[e,r]=target.arrays['entity_feasibility'][j,rr]
            mask[e,r]=target.arrays['entity_feasibility_known'][j,rr]
    return labels,mask


def score_episode(observations, plans, records, menus, predictor, *, burnin=1,
                  action_mode='single', frontier_sources=None):
    """Predictor sees only prefix; future frames supply action identities and labels."""
    from c3_nsr_diagnostics import map_origin_template_actions
    from graph_scorer.c3.world_model.symbolic_feasibility_explainer import frame_from_audit
    pairs={(h,event,c):PredictionPairs() for h in HORIZONS for event in ('condition','unlock','block') for c in range(3)}
    counts={h:Counter() for h in HORIZONS}
    from c3_joint_actions import joint_actions
    from c3_frontier_tracking import track_links, tracked_rows
    if action_mode not in ('single','joint','joint_skill','joint_typed'):
        raise ValueError('unsupported intervention mode')
    links = None if frontier_sources is None else track_links(
        [r.audit for r in records], frontier_sources)

    def labels(t,h):
        if links is None or h==0:
            return aligned_labels(records[t],records[t+h])
        origin=records[t].arrays
        end=records[t+h].arrays
        y=np.full_like(origin['entity_feasibility'],-1)
        mask=np.zeros_like(origin['entity_feasibility_known'])
        for i,j in tracked_rows(links,t,h).items():
            y[i]=end['entity_feasibility'][j]
            mask[i]=end['entity_feasibility_known'][j]
        return y,mask

    length=len(plans)
    if len(records)!=length or len(menus)!=length: raise ValueError('record/menu/observation length mismatch')
    for t in range(burnin-1,length-1):
        if observations['is_last'][t]: continue
        for h in HORIZONS:
            if t+h>=length or np.any(observations['is_last'][t:t+h]): continue
            counts[h]['eligible_windows']+=1
            origin_obs={k:v[t] for k,v in observations.items()}
            frame=frame_from_audit(records[t].audit)
            interventions=[(frame_from_audit(records[i].audit),menus[i][int(plans[i])]) for i in range(t+1,t+h)]
            if action_mode=='single':
                mapped=map_origin_template_actions(frame,origin_obs,interventions)
            else:
                mapped=joint_actions(frame,origin_obs,interventions,
                                     allow_unseen=action_mode in ('joint_skill','joint_typed'),
                                     typed=action_mode=='joint_typed')
                counts[h]['joint_windows']+=int(((mapped['actions']!=0).sum(-1)>1).any())
            matched=bool(mapped['valid'].all())
            partial=bool(np.any(mapped.get('skill_only', False)))
            counts[h]['identity_matched_windows']+=int(matched and not partial)
            if action_mode!='single':
                counts[h]['typed_windows' if action_mode=='joint_typed' else 'skill_only_windows']+=int(matched and partial)
            for reason in mapped['reasons']:
                if reason: counts[h][reason]+=1
            prediction=None
            if matched and predictor is not None:
                prefix={k:v[:t+1] for k,v in observations.items()}
                prediction=predictor(prefix,np.asarray(plans[:t+1]),h,mapped['actions'],mapped['valid'])
                if not bool(np.asarray(prediction['matched']).all()): prediction=None
            counts[h]['predicted_windows']+=prediction is not None
            y,mask=labels(t,h)
            old,old_mask=labels(t,h-1)
            targets={'condition':(y,mask),'unlock':(((old==0)&(y==1)).astype(np.int8),mask&old_mask),
                     'block':(((old==1)&(y==0)).astype(np.int8),mask&old_mask)}
            for event,(label,valid) in targets.items():
                p=None if prediction is None else np.asarray(prediction[event])[0]
                for c in range(3): pairs[h,event,c].add(None if p is None else p[...,c],label[...,c],valid[...,c])
    return pairs,counts


def pooled_result(episodes):
    pooled={};counts={h:Counter() for h in HORIZONS}
    for pairs,windows in episodes:
        for key,value in pairs.items():
            dest=pooled.setdefault(key,PredictionPairs());dest.rows.extend(value.rows);dest.eligible+=value.eligible
        for h,row in windows.items(): counts[h].update(row)
    return dict(schema='c3_nsr_forecast_metrics_v1',conditioning='recorded_identity_in_origin_templates',
        event_scope='final_step_H_minus_1_to_H',
        horizons={str(h):dict(windows=dict(counts[h]),metrics={event:{CHANNELS[c]:pooled.get((h,event,c),PredictionPairs()).result()
            for c in range(3)} for event in ('condition','unlock','block')}) for h in HORIZONS})


def make_predictor(agent, *, seed):
    """Read-only pure model execution using recorded controls in posterior prefix."""
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from profile_c3_latency_and_menu import measure
    model=agent.model; timings=[]; cache={}
    def predict(prefix,plans,horizon,actions,valid):
        length=len(plans);key=(length,horizon)
        if key not in cache:
            def call(inputs,recorded,slots,mask):
                carry=model.init_policy(1)
                for t in range(length):
                    obs={k:v[t:t+1] for k,v in inputs.items()}
                    carry,_,out=model.policy(carry,obs,mode='eval')
                    action=recorded[t:t+1]
                    carry=(*carry[:-1],dict(plan=action,_semantic=model._select_context(model._action_context(obs),action)))
                origin={k:out['log/belief_'+k] for k in ('deter','stoch')}
                return model.forecast_conditions(origin,obs,recorded[-1:],horizon,slots[None],mask[None])
            cache[key]=jax.jit(nj.pure(call))
        fn=lambda:cache[key](agent.params,{k:jnp.asarray(v) for k,v in prefix.items()},jnp.asarray(plans),
            jnp.asarray(actions),jnp.asarray(valid),seed=seed)[1]
        result=fn();jax.block_until_ready(result)
        timings.append(dict(prefix=length,horizon=horizon,**measure(fn,repeats=1)))
        return result
    predict.timings=timings
    return predict


def verify_sidecars(dataset, row):
    """Every delivered frame/menu/reset byte is bound into the frozen manifest."""
    files=row.get('nsr_sidecars')
    if not isinstance(files,dict) or not files: raise ValueError('missing frozen NSR frame/menu/reset provenance')
    root=Path(dataset).resolve()
    for relative,digest in files.items():
        path=(root/relative).resolve()
        if root not in path.parents or file_sha256(path)!=digest: raise ValueError('NSR sidecar hash mismatch')
    directory=(root/row['nsr_directory']).resolve()
    if root not in directory.parents: raise ValueError('NSR directory escapes dataset')
    required=[directory/f'{kind}_{t:06d}.{suffix}' for t in range(row['observations'])
              for kind,suffix in (('frame','npz'),('frame','json'),('menu','json'))]
    if not all(str(p.relative_to(root)) in files for p in required):
        raise ValueError('incomplete NSR frame/menu sidecar binding')
    return directory


def evaluate_dataset(agent, dataset, manifest, *, seed, action_mode='single', track_frontiers=False):
    from graph_scorer.c3.planning.feasibility_tensor import read_record
    from explain_c3_feasibility import plan_from_dict
    predictor=make_predictor(agent,seed=seed) if agent.model.feasibility_mode=='nsr' else None
    results=[];resets=[]
    for row in manifest['episodes']:
        directory=verify_sidecars(dataset,row)
        with np.load(Path(dataset)/row['file'],allow_pickle=False) as data:
            observations={k:np.array(data['obs__'+k]) for k in manifest['observation_spaces']}
            plans=np.array(data['plan'])
        records=[read_record(directory/f'frame_{t:06d}.npz') for t in range(len(plans))]
        menus=[[plan_from_dict(p) for p in json.loads((directory/f'menu_{t:06d}.json').read_text())] for t in range(len(plans))]
        for t,record in enumerate(records):
            if record.audit['boundary']['step']!=t or record.audit['boundary']['episode_id']!=records[0].audit['boundary']['episode_id']:
                raise ValueError('NSR frame sequence/episode mismatch')
            for key,value in record.current_inputs().items():
                if not np.array_equal(observations['nsr_'+key][t],value):
                    raise ValueError('frozen observation differs from delivered frame')
        if 'kb_reliability' in observations:
            relative=str((directory/'kb_reset.json').relative_to(Path(dataset)))
            if relative not in row['nsr_sidecars']: raise ValueError('unbound KB reset')
            if json.loads((directory/'kb_reset.json').read_text())['episode_id']!=records[0].audit['boundary']['episode_id']:
                raise ValueError('KB reset belongs to another episode')
            resets.append(audit_kb_reset(directory,{k:v[0] for k,v in observations.items()}))
        sources=None
        if track_frontiers:
            sources=[]
            for t in range(len(records)):
                path=directory/f'sources_{t:06d}.json'
                if str(path.relative_to(Path(dataset).resolve())) not in row['nsr_sidecars']:
                    raise ValueError('unbound frontier source')
                sources.append(json.loads(path.read_text())['observation'])
        results.append(score_episode(observations,plans,records,menus,predictor,burnin=manifest['burnin'],
                                     action_mode=action_mode,frontier_sources=sources))
    report=dict(pooled_result(results),kb_resets=resets,stage_latency=predictor.timings if predictor else [])
    if action_mode!='single' or track_frontiers:
        report.update(schema='c3_nsr_joint_metrics_v1', conditioning=action_mode,
                      identity_scope='continuous_frontier' if track_frontiers else 'exact')
    return report


def _verify_spec_extension(evidence, parent_hash, extension_hash):
    """Recheck exact persisted bytes and the NSR-only delta on every acceptance."""
    import hashlib
    specs=[]
    if not isinstance(evidence,dict) or set(evidence)!={'parent','extension'}:
        raise ValueError('derived NSR spec proof missing')
    for name,expected in (('parent',parent_hash),('extension',extension_hash)):
        proof=evidence[name]
        if not isinstance(proof,dict) or not isinstance(proof.get('raw_utf8'),str):
            raise ValueError('derived NSR spec bytes missing')
        raw=proof['raw_utf8'].encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=expected or proof.get('sha256')!=expected:
            raise ValueError('derived NSR spec hash mismatch')
        try:
            spec=json.loads(raw)
        except (ValueError,UnicodeError) as error:
            raise ValueError('invalid derived NSR spec JSON') from error
        if not isinstance(spec,dict) or not isinstance(spec.get('kwargs'),dict):
            raise ValueError('invalid derived NSR spec structure')
        for key in ('nsr_enabled','nsr_entity_capacity','kb_enabled'):
            spec['kwargs'].pop(key,None)
        specs.append(spec)
    if specs[0]!=specs[1]:
        raise ValueError('NSR worker spec changed frozen base configuration')


def verify_derivation(directory, manifest):
    from evaluate_c3_world_model import verify_dataset
    derived=manifest['nsr_derivation']
    if derived.get('schema')!='c3_nsr_sealed_extension_v2':
        raise ValueError('derived NSR spec proof version missing or obsolete')
    parent_path=Path(derived['parent_directory']).resolve()
    if parent_path==Path(directory).resolve() or json.loads((parent_path/'manifest.json').read_text()).get('nsr_derivation'):
        raise ValueError('NSR extension must reference original sealed parent, not derived cycle/chain')
    parent_dir,parent=verify_dataset(parent_path)
    if parent['frozen_sha256']!=derived['parent_frozen_sha256']:
        raise ValueError('derived NSR parent hash mismatch')
    _verify_spec_extension(derived.get('spec_evidence'),parent['worker_spec_sha256'],manifest['worker_spec_sha256'])
    if len(parent['episodes'])!=len(manifest['episodes']): raise ValueError('derived episode quota mismatch')
    base=parent['observation_spaces'];extended=manifest['observation_spaces']
    if derived.get('parent_worker_spec_sha256')!=parent['worker_spec_sha256'] or derived.get('base_observation_spaces')!=base:
        raise ValueError('derived NSR parent spec/base ABI declaration mismatch')
    if any(extended.get(k)!=v for k,v in base.items()): raise ValueError('NSR derivation changed base ABI')
    for old,new in zip(parent['episodes'],manifest['episodes']):
        for key in ('scene_id','variant_id','episode_seed','protocol_episode_id','condition_id','semantic_seed','interaction_failure_seed','transitions','observations'):
            if old.get(key)!=new.get(key): raise ValueError('NSR derivation changed parent task/seed/quota')
        with np.load(parent_dir/old['file'],allow_pickle=False) as a,np.load(Path(directory)/new['file'],allow_pickle=False) as b:
            for key in [*('obs__'+k for k in base),'plan']:
                if a[key].dtype!=b[key].dtype or not np.array_equal(a[key],b[key],equal_nan=True):
                    raise ValueError('NSR derivation changed parent/base trajectory projection')
    return parent


def derive_dataset(parent_directory, extended_directory, parent_spec, extended_spec):
    """Seal an independently collected extension, never mutate the sealed parent."""
    from evaluate_c3_world_model import verify_dataset,canonical_bytes
    import hashlib
    parent_dir,parent=verify_dataset(parent_directory)
    directory,manifest=verify_dataset(extended_directory)
    if directory==parent_dir or manifest.get('nsr_derivation'): raise ValueError('new extension dataset required')
    evidence={name:dict(raw_utf8=Path(path).read_bytes().decode('utf-8'),sha256=file_sha256(path))
              for name,path in (('parent',parent_spec),('extension',extended_spec))}
    _verify_spec_extension(evidence,parent['worker_spec_sha256'],manifest['worker_spec_sha256'])
    manifest['nsr_derivation']=dict(schema='c3_nsr_sealed_extension_v2',spec_evidence=evidence,
        parent_directory=str(parent_dir),parent_frozen_sha256=parent['frozen_sha256'],
        parent_worker_spec_sha256=parent['worker_spec_sha256'],
        base_observation_spaces=parent['observation_spaces'],
        semantics='exact full parent trajectory/base projection; NSR-only observation extension')
    verify_derivation(directory,manifest)
    manifest.pop('frozen_sha256')
    manifest['frozen_sha256']=hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
