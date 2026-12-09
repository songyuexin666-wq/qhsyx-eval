"""Audited host join of numeric model outputs to delivered frames and actions."""
import hashlib
import json
from pathlib import Path
import numpy as np
from graph_scorer.c3.planning.canonical import sha256_hex
from graph_scorer.c3.planning.feasibility_contract import Forecast,CHANNELS
from graph_scorer.c3.world_model.symbolic_feasibility_explainer import (
    BoundForecast,SymbolicFeasibilityExplainer,action_identity,frame_identity,
    context_generation,frame_from_audit)
from graph_scorer.c3.planning.feasibility_tensor import read_record
from explain_c3_feasibility import plan_from_dict


def numeric_tree_sha256(tree):
    """Bind the actual parameter/latent snapshot, including shape and dtype."""
    digest=hashlib.sha256()
    def visit(value,path):
        if isinstance(value,dict):
            for key in sorted(value):visit(value[key],path+'/'+str(key))
        else:
            array=np.ascontiguousarray(value)
            digest.update(path.encode()+b'\0'+array.dtype.str.encode()+b'\0')
            digest.update(json.dumps(list(array.shape)).encode()+b'\0'+array.tobytes())
    visit(tree,'')
    return digest.hexdigest()


def model_snapshot_identity(params, config, *, training_state, source_files):
    if training_state not in ('trained','untrained'):raise ValueError('explicit model training state required')
    sources={str(Path(p).resolve()):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files}
    metadata=dict(params_sha256=numeric_tree_sha256(params),config=config,
                  training_state=training_state,sources=sources)
    return dict(model_version=sha256_hex(metadata),**metadata)


def bind_numeric_forecasts(frame, plans, slots, valid, probability, *, horizon,
                           model_version, origin_state_sha256, training_state,
                           rollout_mode='prior_policy'):
    if horizon<1:raise ValueError('future probability requires positive horizon')
    slots=np.asarray(slots);valid=np.asarray(valid,bool);probability=np.asarray(probability)
    if slots.ndim!=1 or valid.shape!=slots.shape or probability.shape!=(len(slots),128,3,10,3):
        raise ValueError('numeric forecast candidate/target shape mismatch')
    records=[]
    from graph_scorer.c3.planning.feasibility_contract import SKILLS
    for index,slot in enumerate(slots):
        if not valid[index]:continue
        if not 0<=int(slot)<len(plans):raise ValueError('forecast slot outside audited origin menu')
        action_id=action_identity(plans[int(slot)])
        for e,context in enumerate(frame.contexts):
            skill=SKILLS.index(context.skill)
            for r,robot in enumerate(frame.robot_ids):
                for c,channel in enumerate(CHANNELS):
                    condition=frame.conditions[context.key,robot,context.skill,channel]
                    if condition.state in ('not_applicable','unknown_applicability'):continue
                    value=float(probability[index,e,r,skill,c])
                    records.append(BoundForecast(Forecast(frame.boundary,horizon,value),
                        context.key,context_generation(frame,context),context.target_id,
                        robot,context.skill,channel,action_id,model_version,
                        frame_identity(frame),training_state,origin_state_sha256,rollout_mode))
    return records


def export_policy_explanation(directory, step, slot, policy_out, output, *, model_identity):
    """The real evaluator calls this after policy, before executing the action."""
    directory=Path(directory)
    frame=frame_from_audit(read_record(directory/f'frame_{step:06d}.npz').audit)
    plans=[plan_from_dict(r) for r in json.loads((directory/f'menu_{step:06d}.json').read_text())]
    origin=numeric_tree_sha256({k:np.asarray(policy_out['log/belief_'+k])[0]
                              for k in ('deter','stoch')})
    forecasts=[]
    if 'log/nsr_rerank_condition' in policy_out:
        horizon=int(np.asarray(policy_out['log/nsr_plan_horizon'])[0])
        if horizon:
            forecasts=bind_numeric_forecasts(frame,plans,
                np.asarray(policy_out['log/nsr_rerank_slots'])[0],
                np.asarray(policy_out['log/nsr_rerank_valid'])[0],
                np.asarray(policy_out['log/nsr_rerank_condition'])[0],horizon=horizon,
                model_version=model_identity['model_version'],origin_state_sha256=origin,
                training_state=model_identity['training_state'])
    scores=dict(origin=frame.boundary.__dict__,action_id=action_identity(plans[slot]),
        frame_sha256=frame_identity(frame),model_version=model_identity['model_version'],
        rule_prob=float(np.asarray(policy_out['log/nsr_current_rule_prob'])[0,slot]),
        empirical_prob=None,combined_score=None)
    if 'log/nsr_kappa' in policy_out:
        kappa=float(np.asarray(policy_out['log/nsr_kappa'])[0,slot])
        residual=float(np.asarray(policy_out['log/nsr_execution_residual'])[0,slot])
        residual_scale=float(model_identity['config'].get('lambda_res',1.))
        odds=float(np.exp(np.clip(residual_scale*residual,-30,30)))
        scores['empirical_prob']=kappa*odds/(1-kappa+kappa*odds)
        scores['combined_score']=float(np.asarray(policy_out['log/nsr_success_prob'])[0,slot])
    result=SymbolicFeasibilityExplainer().explain(frame,plans[slot],forecasts=forecasts,scores=scores)
    result.update(model_identity=model_identity,origin_state_sha256=origin)
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def map_origin_template_actions(origin_frame, origin_obs, interventions):
    """Map future *action identities* into origin templates, with no future features.

    interventions is [(delivered_action_frame, PlanAction), ...]. Only context
    identities/rosters are read from those frames; no conditions/facts/routes.
    Missing or multi-active actions remain -1/False, never guessed as HOLD.
    """
    from graph_scorer.c3.planning.feasibility_contract import SKILLS
    origin={c.key:i for i,c in enumerate(origin_frame.contexts) if c.matchable}
    template_entity=np.asarray(origin_obs['nsr_template_entity'])
    template_skill=np.asarray(origin_obs['nsr_template_skill'])
    template_mapped=np.asarray(origin_obs['nsr_template_mapped'])
    structural=np.asarray(origin_obs['nsr_template_candidate_valid'],bool)
    if template_entity.ndim!=2 or structural.ndim!=1:
        raise ValueError('host origin-template mapping expects one unbatched observation')
    actions=[];valid=[];reasons=[]
    for frame,plan in interventions:
        reason='';entity=np.full(3,-1,np.int32)
        skill=np.full(3,SKILLS.index('HOLD'),np.int32);mapped=np.zeros(3,bool)
        if (frame.boundary.episode_id!=origin_frame.boundary.episode_id
                or frame.boundary.step<=origin_frame.boundary.step
                or frame.robot_ids!=origin_frame.robot_ids
                or {c.robot_id for c in plan.controls}!=set(origin_frame.robot_ids)):
            reason='episode_boundary_or_robot_mismatch'
        contexts={c.binding_id:c for c in frame.contexts}
        for control in plan.controls:
            if reason:break
            r=origin_frame.robot_ids.index(control.robot_id)
            skill[r]=SKILLS.index(control.arm.value)
            if control.arm.value=='HOLD':continue
            context=contexts.get(control.binding_id)
            if (context is None or not context.matchable or context.key not in origin
                    or context.target_id!=control.target_id or context.skill!=control.arm.value):
                reason='action_context_absent_from_origin';break
            entity[r]=origin[context.key];mapped[r]=True
        matches=np.flatnonzero(structural & np.all(template_entity==entity,-1)
            & np.all(template_skill==skill,-1) & np.all(template_mapped==mapped,-1)) if not reason else []
        if len(matches)!=1:
            reason=reason or 'action_not_uniquely_representable_in_origin_single_active_pool'
        actions.append(int(matches[0]) if not reason else -1)
        valid.append(not reason);reasons.append(reason)
    return dict(actions=np.asarray(actions,np.int32),valid=np.asarray(valid,bool),reasons=reasons,
                rollout_mode='origin_action_sequence')
