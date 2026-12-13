"""Host-only attribution over delivered checks and explicitly bound forecasts."""
from dataclasses import asdict, dataclass
import math

from ..planning.canonical import sha256_hex
from ..planning.contracts import PlanAction
from ..planning.feasibility_contract import (
    Boundary, CHANNELS, SKILLS, Fact, FactSource, Forecast, require_sha256)
from ..planning.feasibility_adapter import ConditionFrame

EXPLANATION_SCHEMA = 'symbolic_feasibility_explanation_v1'
FORECAST_SCHEMA = 'bound_condition_forecast_v1'


def action_identity(plan):
    if not isinstance(plan, PlanAction) or not plan.controls:
        raise ValueError('complete identified plan controls required')
    return sha256_hex([dict(robot_id=c.robot_id, skill=c.arm.value,
        binding_id=c.binding_id, target_id=c.target_id)
        for c in sorted(plan.controls, key=lambda c:c.robot_id)])


def frame_identity(frame):
    return sha256_hex(dict(boundary=asdict(frame.boundary),
        contexts=[asdict(c) for c in frame.contexts], robot_ids=frame.robot_ids,
        facts=[dict(path=f.path, value=f.value, source=f.source.value,
                    scope=f.scope, evidence_sha256=f.evidence_sha256) for f in frame.facts]))


def context_generation(frame, context):
    values = [f.value.get('generation') for f in frame.facts
        if f.path == ('binding', context.binding_id, 'entity_identity')
        and f.source == FactSource.OBSERVATION and isinstance(f.value,dict)]
    if len(set(values)) > 1:
        raise ValueError('conflicting context generation')
    return values[0] if values else None


@dataclass(frozen=True)
class BoundForecast:
    forecast: Forecast
    context_key: str
    generation: object
    target_id: str
    robot_id: str
    skill: str
    channel: str
    action_id: str
    model_version: str
    frame_sha256: str
    training_state: str
    origin_state_sha256: str
    rollout_mode: str = 'prior_policy'

    def __post_init__(self):
        if not isinstance(self.forecast, Forecast):
            raise ValueError('Forecast required')
        for value in (self.context_key,self.action_id,self.frame_sha256,self.origin_state_sha256):
            require_sha256(value)
        if (self.generation is not None and
                (type(self.generation) is not int or self.generation < 0)):
            raise ValueError('invalid context generation')
        if (not self.target_id or not self.robot_id or self.skill not in SKILLS
                or self.channel not in CHANNELS or not self.model_version
                or self.training_state not in ('trained','untrained')
                or self.rollout_mode not in ('prior_policy','origin_action_sequence')):
            raise ValueError('incomplete forecast binding')

    @classmethod
    def from_dict(cls, value):
        row=dict(value)
        if row.pop('schema',None)!=FORECAST_SCHEMA:
            raise ValueError('bound forecast schema mismatch')
        forecast=dict(row.pop('forecast'))
        forecast['origin']=Boundary(**forecast['origin'])
        return cls(Forecast(**forecast),**row)

    def to_dict(self):
        return dict(schema=FORECAST_SCHEMA,**asdict(self))


class SymbolicFeasibilityExplainer:
    def explain(self, frame, plan, *, kb_facts=(), forecasts=None, scores=None):
        if not isinstance(frame,ConditionFrame):
            raise ValueError('ConditionFrame required')
        action_id=action_identity(plan)
        if {c.robot_id for c in plan.controls} != set(frame.robot_ids):
            raise ValueError('plan must identify every frame robot')
        contexts={c.key:c for c in frame.contexts}
        bindings={c.binding_id:c for c in frame.contexts}
        source=frame_identity(frame)
        forecasts=tuple(forecasts or ())
        versions={(f.model_version,f.training_state,f.rollout_mode,f.origin_state_sha256,f.forecast.horizon) for f in forecasts
                  if isinstance(f,BoundForecast)}
        if len(versions)>1:
            raise ValueError('mixed forecast model/training/rollout/horizon/origin state versions')
        seen=set()
        for f in forecasts:
            if not isinstance(f,BoundForecast):
                raise ValueError('only explicitly BoundForecast records accepted')
            context=contexts.get(f.context_key)
            if (f.forecast.origin != frame.boundary or f.frame_sha256 != source
                    or context is None or context.target_id != f.target_id
                    or context_generation(frame,context) != f.generation
                    or f.robot_id not in frame.robot_ids or f.skill != context.skill):
                raise ValueError('forecast origin/context/entity/robot/skill/source mismatch')
            key=(f.context_key,f.robot_id,f.skill,f.channel,f.action_id,f.forecast.horizon)
            if key in seen: raise ValueError('duplicate bound forecast')
            seen.add(key)
        if scores is not None:
            if (scores.get('origin') != asdict(frame.boundary)
                    or scores.get('action_id') != action_id
                    or scores.get('frame_sha256') != source
                    or not scores.get('model_version')):
                raise ValueError('score binding mismatch')
            if forecasts and scores['model_version'] != forecasts[0].model_version:
                raise ValueError('score/forecast model mismatch')
            for key in ('rule_prob','empirical_prob','combined_score'):
                value=scores.get(key)
                if value is not None and (type(value) not in (int,float)
                        or not math.isfinite(value) or not 0<=value<=1):
                    raise ValueError('invalid score: '+key)
        kb=[]
        for fact in kb_facts:
            if (not isinstance(fact,Fact) or fact.boundary != frame.boundary
                    or fact.source != FactSource.EMPIRICAL_KB):
                raise ValueError('only same-boundary empirical KB facts accepted')
            kb.append(dict(path=list(fact.path),value=fact.value,
                scope=fact.scope,evidence_sha256=fact.evidence_sha256))
        controls=[]
        truth=[]
        for control in plan.controls:
            context=bindings.get(control.binding_id)
            if control.arm.value not in ('KEEP','HOLD') and (
                    context is None or context.target_id != control.target_id
                    or context.skill != control.arm.value):
                raise ValueError('plan control cannot align to frame context')
            conditions=[]
            source_conditions=[('skill_support',frame.skills[control.robot_id,control.arm.value])]
            if context is not None and control.arm.value not in ('KEEP','HOLD'):
                source_conditions += [(channel,frame.conditions[
                    context.key,control.robot_id,control.arm.value,channel]) for channel in CHANNELS]
            for channel,condition in source_conditions:
                checks=[dict(**asdict(check),probability=None) for check in condition.checks]
                known=condition.state in ('known_true','known_false')
                if condition.state != 'not_applicable':
                    truth.append(condition.state=='known_true' if known else None)
                selected=[f for f in forecasts if context is not None
                    and (f.context_key,f.robot_id,f.skill,f.channel,f.action_id)==(
                        context.key,control.robot_id,control.arm.value,channel,action_id)]
                conditions.append(dict(channel=channel,state=condition.state,
                    scope=condition.scope,reason=condition.reason,checks=checks,
                    blockers=[c for c in checks if c['value'] is False] if known else [],
                    contradictory_checks=[c for c in checks if c['reason']=='conflicting_evidence'],
                    unknown_reasons=[dict(name=c['name'],reason=c['reason']) for c in checks
                        if c['value'] is None or c['reason']=='conflicting_evidence'],
                    forecasts=[f.to_dict() for f in selected],
                    future_probability=(selected[0].forecast.probability if len(selected)==1 else None),
                    future_probability_available=bool(selected)))
            controls.append(dict(robot_id=control.robot_id,skill=control.arm.value,
                binding_id=control.binding_id,target_id=control.target_id,
                context_key=context.key if context else None,conditions=conditions))
        pairs=[]
        for f in forecasts:
            if f.action_id != action_id: continue
            for other in forecasts:
                if (other.action_id != action_id and
                    (other.context_key,other.generation,other.target_id,other.robot_id,other.skill,
                     other.channel,other.forecast.horizon)==
                    (f.context_key,f.generation,f.target_id,f.robot_id,f.skill,
                     f.channel,f.forecast.horizon)):
                    pairs.append(dict(context_key=f.context_key,robot_id=f.robot_id,
                        skill=f.skill,channel=f.channel,horizon=f.forecast.horizon,
                        baseline_action=other.action_id,intervention_action=action_id,
                        baseline_probability=other.forecast.probability,
                        intervention_probability=f.forecast.probability,
                        gain=f.forecast.probability-other.forecast.probability,
                        status='paired_model_prediction',training_state=f.training_state,
                        model_version=f.model_version,origin_state_sha256=f.origin_state_sha256,rollout_mode=f.rollout_mode))
        return dict(schema=EXPLANATION_SCHEMA,origin=asdict(frame.boundary),
            frame_sha256=source,plan_id=plan.plan_id,action_id=action_id,controls=controls,target_forecasts=[f.to_dict() for f in forecasts if f.action_id==action_id],
            rule_truth=False if False in truth else (None if None in truth or not truth else True),
            rule_prob=scores.get('rule_prob') if scores else None,
            empirical_prob=scores.get('empirical_prob') if scores else None,
            combined_score=scores.get('combined_score') if scores else None,
            score_availability={k:bool(scores and scores.get(k) is not None)
                for k in ('rule_prob','empirical_prob','combined_score')},
            empirical_evidence=kb,paired_counterfactuals=pairs,
            counterfactual_gain=(pairs[0]['gain'] if len(pairs)==1 else None),
            counterfactual_gain_available=bool(pairs),
            unverified_suggestions=[dict(robot_id=c['robot_id'],check=b['name'],
                status='unverified_rule_dependency',gain=None)
                for c in controls for condition in c['conditions'] for b in condition['blockers']])


def frame_from_audit(audit):
    """Load only the already validated TensorBatch audit on the host."""
    from ..planning.feasibility_tensor import _condition_load
    from ..planning.feasibility_contract import EntityContext
    boundary=Boundary(**audit['boundary'])
    return ConditionFrame(boundary,tuple(audit['robot_ids']),
        tuple(EntityContext(**row) for row in audit['contexts']),
        {(r['entity_key'],r['robot_id'],r['skill'],r['channel']):_condition_load(r['condition'])
         for r in audit['cells']},
        {(r['robot_id'],r['skill']):_condition_load(r['condition']) for r in audit['skills']},
        tuple(Fact.create(boundary,r['path'],r['value'],FactSource(r['source']),
                         r['scope'],r['evidence_sha256']) for r in audit['facts']))
