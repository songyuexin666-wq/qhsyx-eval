#!/usr/bin/env python3
"""Evaluate a saved policy on the fixed, unseen Habitat holdout episodes.

This is an online task score. It complements evaluate_c3_world_model.py's
open-loop prediction score and never adds holdout transitions to replay.
"""
from __future__ import annotations

import time
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from evaluate_c3_world_model import choose_observed_plan, file_sha256, verify_dataset
from c3_evaluation_contract import (DISCOUNT_GAMMA, pin_checkpoint, verify_checkpoint,
    load_checkpoint, validate_checkpoint_audit, episode_metrics_v2, code_identity,
    observation_sha256)
from train_c3_dreamerv3_official import WorkerEnv, worker_specs, verify_upstream

SKILL_STATE_WIDTH = 26



def bind_frozen_ids(spec, dataset, rows):
    """Replay only the reset identity. NSR orders contexts by episode-scoped hashes."""
    if not spec.get('kwargs',{}).get('nsr_enabled'):
        return
    import re
    root = Path(dataset).resolve()
    ids = []
    for row in rows:
        relative = str(Path(row['nsr_directory']) / 'frame_000000.json')
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError('NSR reset metadata escapes dataset')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['nsr_sidecars'].get(relative):
            raise ValueError('NSR reset metadata hash mismatch')
        boundary = json.loads(raw)['audit']['boundary']
        uid = boundary['episode_id']
        if boundary['step'] != 0 or not re.fullmatch(r'habitat-observed:[0-9a-f]{32}', uid):
            raise ValueError('invalid frozen Habitat reset identity')
        ids.append(uid)
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate frozen Habitat reset identity')
    spec['frozen_reset_ids'] = ids


def verify_episode_start(dataset, reference, spaces, actual_hash, observation=None):
    path = (dataset / reference['file']).resolve()
    if dataset.resolve() not in path.parents:
        raise ValueError('frozen episode path escapes the dataset')
    with np.load(path, allow_pickle=False) as episode:
        expected = {key: episode[f'obs__{key}'][0] for key in spaces}
    if observation_sha256(expected, spaces) != actual_hash:
        changed = [] if observation is None else [
            k for k in sorted(spaces)
            if observation_sha256(expected, [k]) != observation_sha256(observation, [k])]
        raise ValueError(f"initial observation differs from the frozen trajectory: "
                         f"{reference['file']} changed_fields={changed}")


def verify_dev_start(worker,dataset,reference,spaces,observation):
    # The old and new encoders must see exactly the same reset. Never replace
    # any policy input by values loaded from the recorded future trajectory.
    from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS
    legacy=dict(observation)
    fields=worker.decision_evidence('legacy_start_fields')
    xy=[SEMANTIC_FIELDS.index('relative_goal_'+k) for k in ('x','y')]
    for key,old in fields.items():
        short=key.removeprefix('nsr_template_')
        if short not in ('candidate_semantics','candidate_semantic_known','candidate_unknown'):
            raise ValueError('unexpected legacy field')
        new=observation[key]
        if new.shape!=old.shape or new.dtype!=old.dtype:
            raise ValueError('candidate ABI changed')
        if short!='candidate_unknown' and not np.array_equal(np.delete(new,xy,-1),np.delete(old,xy,-1)):
            raise ValueError('non-coordinate candidate features changed')
        legacy[key]=old
    for prefix in ('','nsr_template_'):
        key=prefix+'candidate_unknown'
        if key in legacy:
            known=prefix+'candidate_semantic_known'
            changed=np.any(legacy[known]!=observation[known],axis=(-1,-2))
            if np.any((legacy[key]!=observation[key]) & ~changed):
                raise ValueError('candidate unknown mask changed without coordinate evidence')
    digest=observation_sha256(legacy,spaces)
    verify_episode_start(dataset,reference,spaces,digest,legacy)
    return digest


def physical_tie(worker,observation,policy_out):
    from c3_semantic_set import semantic_descriptor_numpy
    valid=np.asarray(observation['candidate_valid'],bool)
    logits=np.asarray(policy_out['log/policy_logits'])[0]
    if not valid.any() or not np.isfinite(logits[valid]).all():
        raise ValueError('empty candidates or nonfinite policy scores')
    tied=np.flatnonzero(valid & (logits==logits[valid].max())).tolist()
    if len(tied)<2:
        raise ValueError('unresolved flag without a top-score tie')
    coords=worker.decision_evidence('physical_targets',tied)
    descriptors=semantic_descriptor_numpy(observation)
    # Coordinates and path geometry distinguish shared waypoints. If no
    # physical distinction survives, fail rather than silently using a slot.
    keys=[hashlib.sha256(json.dumps(target,allow_nan=False,separators=(',',':')).encode()
          +descriptors[i].astype('<f4').tobytes()).hexdigest() for i,target in zip(tied,coords,strict=True)]
    if keys.count(min(keys))!=1:
        raise ValueError('physically indistinguishable maximum after delivered target tie-break')
    slot=tied[keys.index(min(keys))]
    return slot,dict(count=len(tied),target_sha256=min(keys),resolution='delivered_geometry')


def correct_previous_action(carry,slot,batch,model):
    import jax
    from c3_semantic_set import semantic_descriptor_numpy, fixed_action_context_numpy
    context=(semantic_descriptor_numpy if model.action_input=='semantic_action_v2'
             else fixed_action_context_numpy)(batch)[0,slot]
    previous=carry[-1]
    def put(key,value):
        return [jax.device_put(value,previous[key][0].sharding)]
    return (*carry[:-1],dict(previous,plan=put('plan',np.int32(slot)),_semantic=put('_semantic',context)))


def interaction_stages(policy_out, skills, valid, selected):
    """Count skills once per decision. Score ties include every maximum."""
    from graph_scorer.c3.planning.feasibility_contract import INTERACTION_SKILLS, SKILLS
    def names(indices):
        unique = np.unique(skills[indices])
        return [k for k in INTERACTION_SKILLS if SKILLS.index(k) in unique]
    def field(name):
        return np.asarray(policy_out['log/nsr_'+name])[0]
    def maxima(scores, mask):
        allowed = mask & np.isfinite(scores)
        return allowed & (scores == np.max(np.where(allowed,scores,-np.inf)))
    stages = dict(available=names(valid), selected=names([selected]))
    if 'log/nsr_raw_actor' in policy_out:
        for name in ('raw_actor','adjusted_actor'):
            stages[name] = names(maxima(field(name),valid))
    if 'log/nsr_rerank_shortlist' in policy_out:
        slots, mask = field('rerank_slots'), field('rerank_valid')
        stages['shortlist'] = names(slots[field('rerank_shortlist')])
        stages['forecast_valid'] = names(slots[mask])
        for name in ('forecast','value'):
            stages[name+'_best'] = names(slots[maxima(field('rerank_'+name),mask)])
        if 'log/nsr_rerank_shortlist_ambiguous' in policy_out and field('rerank_shortlist_ambiguous'):
            stages['shortlist_boundary_tie']=['decisions']
        if field('rerank_fallback'):
            stages['fallback'] = ['decisions']
    return stages


def rerank_trace(policy_out, skills):
    """Keep only matched, valid forecasts and their first-step penalties."""
    from graph_scorer.c3.planning.feasibility_contract import SKILLS
    def field(key):
        return np.asarray(policy_out['log/nsr_'+key])[0]
    if 'log/nsr_rerank_valid' not in policy_out:
        return []
    rows = []
    for i in np.flatnonzero(field('rerank_valid')):
        slot = int(field('rerank_slots')[i])
        forecast = float(field('rerank_forecast')[i])
        value = float(field('rerank_value')[i])
        row = dict(slot=slot, skills=[SKILLS[int(k)] if 0<=k<len(SKILLS) else None for k in skills[slot]],
                   forecast=forecast, value=value, penalty=value-forecast)
        if 'log/nsr_rerank_task_credit' in policy_out:
            row['task_credit'] = float(field('rerank_task_credit')[i])
            row['risk_cost'] = float(field('rerank_risk_cost')[i])
            row['net_adjustment'] = row.pop('penalty')
        for key in ('current_rule_prob','decision_probability','kappa'):
            if 'log/nsr_'+key in policy_out:
                x = float(field(key)[slot])
                row[key] = x if np.isfinite(x) else None
        if 'log/nsr_rerank_future_trace' in policy_out:
            row['future'] = [dict(step=t,hold=bool(h),nonhold_available=bool(a),
                                  before_prior_prefers_nonhold=bool(raw))
                             for t,(h,a,raw) in enumerate(field('rerank_future_trace')[i],1)]
        rows.append(row)
    return rows


def observed_candidate_audit(observation):
    """Classify legal button plans from the delivered action and graph ABI."""
    if 'candidate_valid' in observation:
        from graph_scorer.c3.planning.candidate_semantics import SKILLS
        valid = np.flatnonzero(np.asarray(observation['candidate_valid']))
        semantics = np.asarray(observation['candidate_semantics'])
        press = [int(i) for i in valid if semantics[i, :, SKILLS.index('PRESS')].any()]
        return dict(valid_plan_count=len(valid), press_slots=press,
                    call_slots=None, select_slots=None,
                    facility_action_audit='unavailable_in_semantic_r1')
    valid = np.flatnonzero(np.asarray(observation['candidatevalid']) > .5)
    plans = len(observation['candidatevalid'])
    candidates = np.asarray(observation['candidates'], np.float32).reshape(
        plans, 3, -1)
    mask = np.asarray(observation['graphmask'])
    node_width = len(observation['graphnodes']) // len(mask)
    nodes = np.asarray(observation['graphnodes'], np.float32).reshape(
        len(mask), node_width)
    types = np.asarray(observation['graphtypes'])
    # This lightweight evaluator runs without PyTorch, so its constant is
    # cross-checked against the producer in a regression test.
    # FACILITY_ACTIONS=('NONE','CALL','SELECT') occupies offsets 12:15.
    state_start = node_width - SKILL_STATE_WIDTH
    if state_start < 0:
        raise ValueError('graph node width cannot contain skill state')
    press, call, select = [], [], []
    for slot in valid:
        control = candidates[slot, 0]  # Only G1 supports PRESS_BUTTON.
        if control[8] <= .5:
            continue
        press.append(int(slot))
        target = int(control[0])
        if (control[1] <= .5 or target < 0 or target >= len(mask)
                or mask[target] <= .5 or types[target] != 6):
            continue
        if nodes[target, state_start + 13] > .5:
            call.append(int(slot))
        if nodes[target, state_start + 14] > .5:
            select.append(int(slot))
    return dict(valid_plan_count=len(valid), press_slots=press,
                call_slots=call, select_slots=select)


def make_agent(run, output, worker, action_selection, policy_platform, pinned=None, overrides=None):
    import elements
    import c3_dreamerv3_graph_agent as agent_module


    pinned = pinned if pinned is not None else pin_checkpoint(run, output)
    verify_checkpoint(pinned)
    obs_space = {key: value for key, value in worker.obs_space.items()
                 if not key.startswith('log/')}
    act_space = {key: value for key, value in worker.act_space.items()
                 if key != 'reset'}
    config = elements.Config.load(pinned['config_path']).update(
        logdir=str(output),
        **{'jax.platform': policy_platform, 'jax.prealloc': False,
           'jax.profiler': False})
    nested = dict(config)
    nested['jax'] = dict(config.jax)
    nested['jax']['precompile'] = False
    if overrides:
        if not getattr(config.agent,'nsr_schema','') or getattr(config.agent,'feasibility_mode','nsr')!='nsr':
            raise ValueError('C2 evaluation requires an NSR checkpoint')
        nested['agent'] = dict(config.agent)
        nested['agent'].update(overrides)
        if overrides.get('plan_horizon',0)>1:
            nested['agent']['dev_trace_future']=True
    if (getattr(config.agent,'actor_type','')=='semantic_set'
            and not getattr(config.agent,'nsr_schema','') and not overrides):
        # A graph-only checkpoint consumes just its original view. Episode
        # start hashes and KB resets were checked on the entire observation.
        obs_space = {k:v for k,v in obs_space.items() if not k.startswith(('nsr_','kb_'))}
    config = elements.Config(nested)
    actor_class = (agent_module.SemanticSetAgent if getattr(config.agent, 'actor_type', 'legacy_actor')
                   == 'semantic_set' else agent_module.GraphAgent)
    if action_selection == 'greedy' and getattr(actor_class, 'eval_action_selection', None) not in (
            'argmax_observed_valid', 'semantic_argmax_observed_valid'):
        raise ValueError('greedy evaluation requires an explicit argmax contract')
    agent = agent_module.create_graph_agent(obs_space, act_space, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length, replica=0, replicas=1))
    load_checkpoint(elements, agent, pinned)
    return agent, obs_space, file_sha256(Path(agent_module.__file__))


D1_COUNTER_BASE = 1 << 30


def reset_dev_policy_counter(agent, index, seed):
    # Dreamer samples RSSM state even in greedy mode. Keep all 64 possible
    # calls disjoint across episodes, independent of preceding rollout lengths.
    if not 0 <= index < 10 or agent.config.seed != seed:
        raise ValueError('D1-Final episode index or learner seed mismatch')
    start = D1_COUNTER_BASE + 64 * index
    with agent.n_actions.lock:
        agent.n_actions.value = start
    return start


def final_dev_protocol(args, run, frozen, commit):
    probe = getattr(args, 'dev_fixed_policy', None)
    profile = getattr(args, 'policy_profile', None)
    selection = 'sampled' if probe == 'graph_sample' or profile in ('graph_sample','h0_sample') else 'greedy'
    if probe:
        from d1_final import verify_baseline
        from d1_inference import SOURCE
        if (args.dev_d1_final or args.nsr_explanations or not args.checkpoint_sha256
                or not args.config_sha256 or not args.checkpoint_id
                or (args.dev_d1_repair, args.dev_plan_horizon) != {
                    'graph_sample': (False, None), 'graph_marginal': (False, None),
                    'search': (True, 3), 'search_packed': (True, 3), 'packed': (True, 0)}[probe]):
            raise ValueError('fixed Dev probe needs a pinned compatible D1 checkpoint')
        verify_baseline(Path(__file__).resolve().parents[2], SOURCE)
        commit = SOURCE
    from c3_d1_repair import WORKER_OPTIONS
    from c3_nsr_evaluation import D1_DATA
    train = json.loads((run/'run_manifest.json').read_text())
    integration = json.loads((run/'integration.json').read_text())
    if profile:
        from inference_profiles import verify_training_source
        verify_training_source(Path(__file__).resolve().parents[2], train['git_sha'], commit)
        commit = train['git_sha']
    full = args.dev_d1_repair
    if (args.require_independent or frozen.get('independence') or frozen.get('nsr_derivation')
            or frozen['frozen_sha256'] != D1_DATA or args.nsr_stress_arm
            or (args.method, args.action_selection, args.policy_platform) != ('actor',selection,'cuda')
            or (args.start_index, args.episodes, args.max_segments) != (0,10,64)
            or (train['suite'], train['phase'], train['git_sha']) != ('dev','smoke',commit)
            or train['method'] != ('lift_nsr' if full else 'dreamerv3_graph')
            or train['request']['stage'] != 'train' or train['request']['steps'] != 10000
            or '--dev-d1-final' not in train['command']
            or integration['action_proposal'].get('dev_worker_overrides') != WORKER_OPTIONS
            or (not full and (args.dev_plan_horizon is not None or args.nsr_experiment))):
        raise ValueError('D1-Final requires matched 10k Dev training and evaluation')
    return dict(seed=train['request']['seed'], base=D1_COUNTER_BASE, stride=64)


def evaluate(args):
    if getattr(args,'nsr_explanations',False) and (args.method!='actor' or args.action_selection!='greedy'):
        raise ValueError('NSR explanations require greedy actor evaluation with origin belief logs')
    os.environ['JAX_PLATFORMS'] = args.policy_platform
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'evaluation output must be new and empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    if getattr(args, 'method', 'actor') == 'actor' and args.run is None:
        raise ValueError('actor evaluation requires --run')
    run = args.run.resolve() if args.run is not None else None
    _, frozen = verify_dataset(args.dataset)
    audit = None
    if args.require_independent:
        from c3_holdout_audit import validate_independence
        audit = validate_independence(frozen, required_scope=args.independence_scope)
        if str(args.dataset.resolve()) != audit['dataset']:
            raise ValueError('audit belongs to another holdout dataset')
        if args.method == 'actor' and str(run) not in audit['source_runs']:
            raise ValueError('evaluated run is not covered by the independence audit')
    if (frozen.get('schema') != 'c3_frozen_observed_openloop'
            or not frozen.get('training_replay_excluded')
            or file_sha256(args.worker_spec) != frozen['worker_spec_sha256']):
        raise ValueError('holdout spec or manifest mismatch')
    pinned = pin_checkpoint(run, output, getattr(args, 'checkpoint_id', None)) if args.method == 'actor' else None
    if pinned is not None:
        for name, field in (('checkpoint_sha256', 'agent_sha256'), ('config_sha256', 'config_sha256')):
            expected_digest = getattr(args, name, None)
            if expected_digest is not None and pinned[field] != expected_digest:
                raise ValueError(f'{name} differs from the declared run')
    if pinned is not None and audit is not None:
        validate_checkpoint_audit(pinned, audit)
    identity = code_identity()
    evaluation_config = dict(method=args.method, max_segments=args.max_segments,
        action_selection=args.action_selection, worker_spec_sha256=frozen['worker_spec_sha256'])
    overrides = {}
    profile = getattr(args, 'policy_profile', None)
    runtime = None
    if profile:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'baselines'))
        import d1_inference
        from inference_profiles import validate_profile
        train = json.loads((run/'run_manifest.json').read_text())
        runtime = validate_profile(profile, args, train, identity['code_commit'])
        evaluation_config['inference_profile'] = dict(name=profile, source=train['git_sha'],
            module_sha256=file_sha256(Path(d1_inference.__file__)))
    dev = getattr(args,'dev_plan_horizon',None)
    if dev is not None:
        if (args.require_independent or args.method!='actor' or (args.action_selection!='greedy' and profile!='h0_sample')
                or not args.nsr_experiment or frozen.get('independence') or frozen.get('nsr_derivation')
                or json.loads(Path(args.nsr_experiment).read_text())['scope']!='dev_engineering_smoke'):
            raise ValueError('C2 sweep requires separate unsealed Dev data and a greedy NSR actor')
        overrides.update(plan_horizon=dev,rerank_enabled=dev>0,plan_tau=args.dev_plan_tau)
        if getattr(args,'dev_final_risk',None):
            if not dev:
                raise ValueError('final risk requires positive horizon')
            overrides['final_risk_mode']=args.dev_final_risk
        if args.dev_plan_risk_weight is not None:
            overrides['plan_risk_weight']=args.dev_plan_risk_weight
        if args.dev_failure_gain is not None:
            overrides['failure_gain']=args.dev_failure_gain
        if args.dev_lambda_res is not None:
            if args.dev_lambda_res<0 or not np.isfinite(args.dev_lambda_res):
                raise ValueError('invalid residual scale')
            overrides['lambda_res']=args.dev_lambda_res
        evaluation_config['dev_settings']=dict(overrides)
    repair = getattr(args,'dev_d1_repair',False)
    probe = getattr(args, 'dev_fixed_policy', None)
    final = getattr(args, 'dev_d1_final', False) or bool(probe)
    if probe:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'baselines'))
        import d1_inference
        evaluation_config['fixed_probe'] = dict(name=probe, source=d1_inference.SOURCE,
            module_sha256=file_sha256(Path(d1_inference.__file__)))
    if final:
        from c3_d1_repair import WORKER_OPTIONS
        evaluation_config['policy_rng'] = final_dev_protocol(args, run, frozen, identity['code_commit'])
        evaluation_config['dev_worker_overrides'] = dict(WORKER_OPTIONS)
    if dev is not None:
        saved=json.loads((run/'integration.json').read_text())['nsr_evaluation_binding']['agent']
        if bool(saved.get('d1_repair')) != repair:
            raise ValueError('D1 checkpoint and executor profile disagree')
    if repair:
        from c3_d1_repair import WORKER_OPTIONS, AGENT_OPTIONS
        from c3_nsr_evaluation import D1_DATA
        if dev not in (0,3) or frozen['frozen_sha256']!=D1_DATA or args.nsr_stress_arm:
            raise ValueError('D1 repair requires the pinned Dev H0/H3 protocol')
        if any(saved.get(k)!=v for k,v in AGENT_OPTIONS.items()):
            raise ValueError('D1 repair cannot reuse an incompatible agent')
        evaluation_config['dev_worker_overrides']=dict(WORKER_OPTIONS)
    config_sha256 = hashlib.sha256(json.dumps(evaluation_config, sort_keys=True).encode()).hexdigest()
    expected = frozen['episodes'][args.start_index:args.start_index + args.episodes]
    if len(expected) != args.episodes:
        raise ValueError('requested more episodes than the fixed holdout contains')
    spec = json.loads(args.worker_spec.read_text())
    if repair or final:
        spec['kwargs'].update(WORKER_OPTIONS)
    stress=spec.get('kwargs',{}).get('nsr_stress_protocol')
    if bool(stress)!=bool(getattr(args,'nsr_stress_arm',None)):
        raise ValueError('stress worker and explicit stress arm must be supplied together')
    if stress:
        from c3_nsr_stress import validate_protocol
        validate_protocol(stress)
        if dev is not None and stress['scope']!='dev_engineering_smoke':
            raise ValueError('Dev tuning cannot use formal stress data')
        if args.nsr_stress_arm in ('static_rules','dynamic_kb'):
            overrides['lambda_res']=0.
        if args.method!='actor': raise ValueError('stress comparison requires NSR actor')
    spec = worker_specs(spec, 1, 1, args.worker_gpu_offset,
                        output_root=output / 'habitat')[0]
    bind_frozen_ids(spec, args.dataset, frozen['episodes'][:args.start_index + args.episodes])
    worker = WorkerEnv(str(args.worker_python), spec, timeout=args.worker_timeout,
                       threads=1)
    try:
        actual_spaces = {
            key: dict(dtype=value.dtype.str, shape=list(value.shape))
            for key, value in worker.obs_space.items()
            if not key.startswith('log/')}
        if actual_spaces != frozen['observation_spaces']:
            raise ValueError('holdout observation spaces differ from the frozen ABI')
        # Reset-only skips reproduce the collector's scene/variant/seed schedule
        # without executing or scoring earlier holdout episodes again.
        for _ in range(args.start_index):
            worker.step({'reset': True, 'plan': np.int32(0)})
        agent = obs_space = agent_source_sha256 = None
        fast = None
        nsr_model_identity=None
        nsr_audit=None; kb_resets=[]
        reward_path = output / 'habitat' / 'worker_000' / 'segment_rewards.jsonl'
        reward_rows_seen = 0
        receipt_offsets = {}
        episodes = []
        for index, reference in enumerate(expected, start=args.start_index):
            observation = worker.step({'reset': True, 'plan': np.int32(0)})
            assignment = worker.worker_info.get('scene_assignment') or {}
            actual = (assignment.get('scene_id'), assignment.get('variant_id'),
                      worker.worker_info.get('episode_seed'))
            wanted = (reference['scene_id'], reference.get('variant_id'),
                      reference['episode_seed'])
            if actual != wanted:
                raise ValueError(f'holdout episode {index} changed: {actual} != {wanted}')
            start_hash = observation_sha256(observation, actual_spaces)
            frozen_start_hash=start_hash
            try:
                verify_episode_start(args.dataset, reference, actual_spaces, start_hash, observation)
            except ValueError:
                from c3_nsr_evaluation import D1_DATA
                if args.require_independent or frozen.get('independence') or frozen['frozen_sha256']!=D1_DATA:
                    raise
                frozen_start_hash=verify_dev_start(worker,args.dataset,reference,actual_spaces,observation)
            if 'kb_reliability' in observation:
                from c3_nsr_evaluation import audit_kb_reset
                kb_resets.append(audit_kb_reset(worker.worker_info['nsr_directory'],observation))
            if args.method == 'actor' and agent is None:
                upstream = verify_upstream(args.upstream)
                sys.path.insert(0, str(upstream))
                agent, obs_space, agent_source_sha256 = make_agent(
                    run, output, worker, args.action_selection,
                    args.policy_platform, pinned=pinned, **({'overrides':overrides} if overrides else {}))
                if runtime and runtime.search and not (getattr(agent.model, 'rerank_enabled', False)
                        and agent.model.plan_horizon == 3):
                    raise ValueError('搜索重排需要实际启用 H3')
                if (runtime and runtime.packed) or probe in ('packed', 'search_packed'):
                    fast = d1_inference.PackedPolicy(agent)
                if getattr(agent.model,'nsr_enabled',False):
                    from c3_nsr_evaluation import validate_binding
                    import elements
                    nsr_audit=validate_binding(run,pinned,getattr(args,'nsr_experiment',None),frozen,
                        dict(elements.Config.load(pinned['config_path']).agent))
                    if stress:
                        if not agent.model.kb_enabled: raise ValueError('stress three arms require common KB checkpoint')
                        if args.nsr_stress_arm=='kb_residual' and agent.model.lambda_res<=0:
                            raise ValueError('residual comparison requires a positive scale')
                if getattr(args,'nsr_explanations',False):
                    from c3_nsr_diagnostics import model_snapshot_identity
                    if not getattr(agent.model,'nsr_enabled',False):
                        raise ValueError('NSR explanations require an NSR checkpoint')
                    nsr_model_identity=model_snapshot_identity(agent.params,dict(agent.model.config),
                        training_state=('trained' if int(agent.n_updates)>0 else 'untrained'),
                        source_files=[Path(__file__).with_name(name) for name in
                            ('c3_dreamerv3_graph_agent.py','c3_nsr_policy.py','c3_condition_effect.py')])

            with (output / 'episode_starts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=index, scene_id=actual[0],
                    episode_seed=actual[2], observation_sha256=start_hash)) + '\n')
            if final:
                counter_start = reset_dev_policy_counter(agent, index, evaluation_config['policy_rng']['seed'])
            carry = agent.init_policy(1) if agent is not None else None
            memory = d1_inference.ViewpointMemory() if (runtime and runtime.search) or probe in ('search', 'search_packed') else None
            rewards = []
            steps = 0
            decisions=[]
            selected_skills = Counter()
            available_skills = Counter()
            stage_counts = {}
            stage_latency=[]
            resolved_ties=0
            for step in range(args.max_segments):
                decision_start=time.perf_counter()
                if agent is None:
                    slot = choose_observed_plan(observation, step, 1,
                                                int(frozen['seed']) + index)
                else:
                    policy_observation=observation
                    if stress:
                        from c3_nsr_stress import policy_inputs
                        policy_observation=policy_inputs(observation,stress,args.nsr_stress_arm)
                    batch = {key: np.asarray(policy_observation[key])[None]
                             for key in obs_space}
                    mode = 'eval' if args.action_selection == 'greedy' else 'train'
                    if fast is not None:
                        carry, action, policy_out = fast(carry, batch)
                    else:
                        carry, action, policy_out = agent.policy(carry, batch, mode=mode)
                    slot = int(np.asarray(action['plan'])[0])
                if agent is not None:
                    from profile_c3_latency_and_menu import synchronize_tree
                    synchronize_tree((carry,action,policy_out))
                tie_audit=None
                if agent is not None and np.any(policy_out.get('log/empty_candidates', False)):
                    raise ValueError(f'empty legal candidates index={index} step={step+1}')
                if agent is not None and np.any(policy_out.get('log/invalid_execution_probability', False)):
                    raise FloatingPointError('invalid execution probability on a legal candidate')
                if agent is not None and np.any(policy_out.get('log/unresolved_semantic_tie',False)):
                    if args.require_independent or frozen.get('independence') or stress or mode!='eval':
                        raise ValueError('unresolved semantic tie outside standard Dev')
                    try:
                        slot,tie_audit=physical_tie(worker,observation,policy_out)
                    except ValueError as exc:
                        raise ValueError(f'physical tie index={index} step={step+1}: {exc}') from exc
                    carry=correct_previous_action(carry,slot,batch,agent.model)
                    synchronize_tree(carry)
                    resolved_ties+=1
                search_audit = None
                marginal_audit = None
                original_slot = slot
                if probe == 'graph_marginal':
                    slot, marginal_audit = d1_inference.marginal_selection(
                        observation, np.asarray(policy_out['log/policy_logits'])[0], slot)
                if memory is not None:
                    slot, search_audit = d1_inference.search_selection(memory, observation, policy_out, slot)
                if slot != original_slot:
                    carry = correct_previous_action(carry, slot, batch, agent.model)
                    synchronize_tree(carry)
                policy_ms=(time.perf_counter()-decision_start)*1000
                mask_key = 'candidate_valid' if 'candidate_valid' in observation else 'candidatevalid'
                if not np.asarray(observation[mask_key])[slot]:
                    raise ValueError(f'policy selected invalid plan {slot}')
                if nsr_model_identity is not None:
                    from c3_nsr_diagnostics import export_policy_explanation
                    export_policy_explanation(worker.worker_info['nsr_directory'],step,slot,policy_out,
                        output/'explanations'/f'episode_{index:03d}_step_{step:06d}.json',
                        model_identity=nsr_model_identity)
                if stress:
                    from explain_c3_feasibility import plan_from_dict
                    from c3_nsr_diagnostics import action_identity
                    menu=[plan_from_dict(p) for p in json.loads((Path(worker.worker_info['nsr_directory'])/
                        f'menu_{step:06d}.json').read_text())]
                    from c3_nsr_stress import choice_record
                    decisions.append(choice_record(stress,menu,slot))
                candidate_audit = observed_candidate_audit(observation)
                if probe or runtime:
                    candidate_audit['search'] = search_audit
                    candidate_audit['marginal'] = marginal_audit
                    if (probe or profile).startswith('graph_') or profile == 'h0_sample':
                        candidate_audit['choice'] = d1_inference.audit_choice(
                            observation, np.asarray(policy_out['log/policy_logits'])[0], slot)
                if 'nsr_candidate_skill' in observation:
                    from graph_scorer.c3.planning.feasibility_contract import SKILLS
                    skills = np.asarray(observation['nsr_candidate_skill'])
                    names = [SKILLS[int(i)] for i in skills[slot] if 0 <= i < len(SKILLS)]
                    selected_skills.update(set(names))
                    available_skills.update(SKILLS[int(i)] for i in
                        np.unique(skills[np.asarray(observation[mask_key], bool)]) if 0 <= i < len(SKILLS))
                    candidate_audit['selected_skills'] = names
                    if agent is not None and args.action_selection == 'greedy':
                        stages = interaction_stages(policy_out,skills,np.asarray(observation[mask_key],bool),slot)
                        candidate_audit['interaction_stages'] = stages
                        if repair:
                            keys=('raw_actor','adjusted_actor','decision_probability','current_rule_prob','kappa')
                            candidate_audit['risk_by_slot'] = {
                                int(i): {k:float(np.asarray(policy_out['log/nsr_'+k])[0,i]) for k in keys}
                                for i in np.flatnonzero(observation[mask_key])}
                        if dev or (runtime and runtime.search):
                            candidate_audit['rerank'] = rerank_trace(policy_out,skills)
                            if search_audit and not search_audit.get('fallback'):
                                for row in candidate_audit['rerank']:
                                    row['model_value'] = row['value']
                                    row['search_gain'] = search_audit['positive_gains'].get(row['slot'], 0.)
                                    row['value'] = float(np.float32(row['model_value'] + row['search_gain']))
                                    row['net_adjustment'] = row['value'] - row['forecast']
                        for stage, items in stages.items():
                            stage_counts.setdefault(stage,Counter()).update(items)
                ranking = None
                if agent is not None and args.action_selection == 'greedy':
                    logits = np.asarray(policy_out['log/policy_logits'])[0]
                    decoder_logits = (np.asarray(policy_out['log/predicted_candidatevalid_logits'])[0]
                                      if 'log/predicted_candidatevalid_logits' in policy_out else None)
                    selected_logit = float(logits[slot])
                    select_slots = candidate_audit['select_slots'] or []
                    best_select = (max(select_slots, key=lambda index: logits[index])
                                   if select_slots else None)
                    ranking = dict(selected_logit=selected_logit,
                        best_select_slot=best_select,
                        best_select_logit=(float(logits[best_select])
                                           if best_select is not None else None),
                        select_margin=(selected_logit - float(logits[best_select])
                                       if best_select is not None else None),
                        select_decoder_logits={str(index): float(decoder_logits[index])
                                               for index in select_slots} if decoder_logits is not None else None)
                with (output / 'actions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(index=index,
                        decision_step=step + 1, plan_slot=slot,
                        candidate_audit=candidate_audit,
                        physical_tie=tie_audit,ranking=ranking)) + '\n')
                worker_start=time.perf_counter()
                try:
                    observation = worker.step({'reset': False,
                                               'plan': np.int32(slot)})
                except Exception as error:
                    try:
                        worker_return_code = worker.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        worker_return_code = None
                    failure = dict(index=index, scene_id=actual[0],
                                   variant_id=actual[1], episode_seed=actual[2],
                                   decision_step=step + 1, plan_slot=slot,
                                   action_selection=args.action_selection,
                                   worker_return_code=worker_return_code,
                                   error=repr(error))
                    (output / 'failure.json').write_text(
                        json.dumps(failure, indent=2, ensure_ascii=False) + '\n')
                    raise
                stage_latency.append(dict(step=step,policy_ms=policy_ms,worker_ms=(time.perf_counter()-worker_start)*1000,
                    includes_lazy_compile=(index==0 and step==0 and agent is not None)))
                rewards.append(float(observation['reward']))
                steps += 1
                if bool(observation['is_last']):
                    break
            reward_rows = [json.loads(line) for line in reward_path.read_text().splitlines()]
            current = reward_rows[reward_rows_seen:]
            reward_rows_seen = len(reward_rows)
            if len(current) != steps or not current:
                raise ValueError('reward ledger does not match policy transitions')
            last = current[-1]
            row = dict(index=index, scene_id=actual[0], variant_id=actual[1],
                       episode_seed=actual[2],
                       initial_observation_sha256=start_hash, steps=steps,
                       terminal=bool(observation['is_terminal']),
                       truncated=bool(observation['is_last'] and not
                                      observation['is_terminal']),
                       task_complete=bool(sum(v['raw']['task_completion']
                                              for v in current)),
                       task_failed=bool(sum(v['raw']['task_failure']
                                            for v in current)),
                       coverage_fraction=last['coverage_fraction'],
                       minimum_floor_coverage_fraction=(
                           last['minimum_floor_coverage_fraction']),
                       task_order_valid=last.get('task_order_valid'),
                       task_completion_order=last.get('task_completion_order'),
                       task_order_rejected=last.get('task_order_rejected'),
                       pending_queries=last.get('pending_queries'),
                       pending_coverage=last.get('pending_coverage'),
                       interaction_stages={k:dict(v) for k,v in stage_counts.items()},
                       decisions_with_skill_available=dict(available_skills),
                       decisions_with_skill_selected=dict(selected_skills),
                       failure_reason=last['failure_reason'])
            if final:
                row['execution_episode_id'] = current[0]['episode_id']
                row['policy_counter_start'] = counter_start
                row['policy_counter_end'] = int(agent.n_actions)
                if row['policy_counter_end'] != counter_start + steps:
                    raise ValueError('D1-Final policy counter drift')
            if repair or final:
                from c3_d1_repair import summarize_execution
                row['d1_diagnostics'] = summarize_execution(reward_path.parent,current,receipt_offsets)
            row = episode_metrics_v2(rewards, current, **row,
                reset_seed=actual[2],
                reset=dict(episode_seed=actual[2], worker_seed=worker.worker_info.get('seed'),
                    spawn_resolution_distance_m=worker.worker_info.get('spawn_resolution_distance_m')),
                condition_id=assignment.get('condition_id', actual[1]),
                scene_assignment_sha256=hashlib.sha256(json.dumps(
                    assignment, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                frozen_sha256=frozen['frozen_sha256'],
                episode_data_sha256=reference['sha256'],
                worker_spec_sha256=frozen['worker_spec_sha256'],
                config_sha256=config_sha256, evaluation_config=evaluation_config,
                checkpoint=pinned, **identity)
            if stress:
                from c3_nsr_stress import recovery, summarize
                fault_path=Path(worker.worker_info['nsr_directory'])/'stress_faults.json'
                history=json.loads(fault_path.read_text())
                if history['protocol']!=stress:
                    raise ValueError('stress history protocol mismatch')
                faults=history['events']
                row['nsr_stress']=summarize(stress,faults,attempted=sum(d['attempt'] for d in decisions),
                    alternatives_available=sum(d['alternative_available'] for d in decisions))
                row['nsr_stress'].update(decisions=decisions,recovery=recovery(stress,decisions,faults))
            row['stage_latency']=stage_latency
            row['physical_tie_count']=resolved_ties
            row['verified_frozen_start_sha256']=frozen_start_hash
            # Keep prior Dev report fields as aliases of the v2 accounting.
            totals = row['physical_totals']
            row.update(gamma=row['discount_gamma'], simulated_time_s=totals['time_s'],
                       collision_count=totals['collision_count'], energy_wh=totals['energy_wh'],
                       decision_latency_p95_ms=float(np.percentile(
                           [stage['policy_ms'] for stage in stage_latency], 95)))
            episodes.append(row)
            # A long Habitat run may hit its scheduler limit before all held-out
            # episodes finish. Keep completed episode outcomes reviewable.
            for filename in ('episode_metrics_v2.jsonl', 'episodes.jsonl'):
                with (output / filename).open('a') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if pinned is not None:
            verify_checkpoint(pinned)
        report = dict(schema='c3_frozen_closedloop_report', method=args.method,
                      action_selection=(args.action_selection if agent is not None
                                        else 'priority'),
                      policy_platform=(args.policy_platform if agent is not None
                                       else None),
                      policy_impl_sha256=agent_source_sha256,
                      physical_tie_count=sum(r['physical_tie_count'] for r in episodes),
                      checkpoint_id=pinned['id'] if pinned else None,
                      checkpoint_agent_sha256=pinned['agent_sha256'] if pinned else None,
                      checkpoint=pinned, discount_gamma=DISCOUNT_GAMMA,
                      config_sha256=config_sha256, evaluation_config=evaluation_config, nsr_audit=nsr_audit,kb_resets=kb_resets, **identity,
                      frozen_sha256=frozen['frozen_sha256'],
                      independence=frozen.get('independence'),
                      nsr_stress=dict(protocol=stress,arm=args.nsr_stress_arm) if stress else None,
                      episode_count=len(episodes),
                      completion_rate=float(np.mean([v['task_complete']
                                                     for v in episodes])),
                      mean_coverage_fraction=float(np.mean([
                          v['coverage_fraction'] for v in episodes])),
                      mean_minimum_floor_coverage_fraction=float(np.mean([
                          v['minimum_floor_coverage_fraction'] for v in episodes])),
                      mean_return=float(np.mean([v['return_'] for v in episodes])),
                      mean_discounted_return=float(np.mean([v['discounted_return'] for v in episodes])),
                      mean_undiscounted_return=float(np.mean([v['undiscounted_return'] for v in episodes])),
                      failure_reasons=dict(Counter(v['failure_reason']
                                                   for v in episodes if v['failure_reason'])),
                      episodes=episodes)
        (output / 'report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev-plan-horizon', type=int, choices=(0,1,3,5))
    parser.add_argument('--dev-plan-tau', type=float, default=.5)
    parser.add_argument('--dev-plan-risk-weight', type=float, default=None)
    parser.add_argument('--dev-final-risk', choices=('log','bounded'))
    parser.add_argument('--dev-d1-repair', action='store_true')
    parser.add_argument('--dev-d1-final', action='store_true')
    parser.add_argument('--policy-profile', choices=('search_packed','search','packed','graph_sample','h0_sample'))
    parser.add_argument('--dev-fixed-policy', choices=('graph_sample', 'graph_marginal', 'search', 'search_packed', 'packed'))
    parser.add_argument('--dev-failure-gain', type=float)
    parser.add_argument('--dev-lambda-res', type=float)
    parser.add_argument('--run', type=Path, help='required for actor evaluation')
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--config-sha256')
    parser.add_argument('--gamma', type=float, choices=(DISCOUNT_GAMMA,), default=DISCOUNT_GAMMA,
                        help='verify the fixed episode_metrics_v2 discount')
    parser.add_argument('--checkpoint-id', help='completed save id; defaults to latest selected once')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--worker-spec', type=Path, required=True)
    parser.add_argument('--worker-python', type=Path, required=True)
    parser.add_argument('--upstream', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'third_party/dreamerv3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('actor', 'priority'), default='actor')
    parser.add_argument('--action-selection', choices=('sampled', 'greedy'),
                        default='sampled')
    parser.add_argument('--policy-platform', choices=('cuda', 'cpu'),
                        default='cuda')
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-segments', type=int, default=64)
    parser.add_argument('--worker-timeout', type=int, default=900)
    parser.add_argument('--worker-gpu-offset', type=int, default=0,
                        help='place Habitat on another allocated GPU while the policy uses GPU 0')
    parser.add_argument('--independence-scope', choices=('scene_disjoint', 'task_disjoint'),
                        default='scene_disjoint')
    parser.add_argument('--require-independent', action='store_true',
                        help='reject a holdout without the SHA-256 independence audit')
    parser.add_argument('--nsr-experiment',type=Path)
    parser.add_argument('--nsr-stress-arm',choices=('static_rules','dynamic_kb','kb_residual'))
    parser.add_argument('--nsr-explanations',action='store_true',help='Persist bound model/check attribution per decision')
    args = parser.parse_args()
    if (min(args.episodes, args.max_segments, args.worker_timeout) < 1
            or min(args.start_index, args.worker_gpu_offset) < 0):
        parser.error('episodes, max-segments and worker-timeout must be positive')
    if args.dev_plan_horizon is None and (args.dev_final_risk or args.dev_plan_tau!=.5 or args.dev_plan_risk_weight is not None
            or args.dev_lambda_res is not None or args.dev_failure_gain is not None):
        parser.error('Dev tuning requires --dev-plan-horizon')
    evaluate(args)


if __name__ == '__main__':
    main()
