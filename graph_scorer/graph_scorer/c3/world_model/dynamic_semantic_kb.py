"""Episode-local empirical reliability from matched, delivered native receipts.

This is historical outcome evidence, never hard condition truth. Persistent
identities, generations, embodiment declarations and hashes stay in audit only.
"""
from dataclasses import dataclass, asdict
from copy import deepcopy
import math
import numpy as np
from ..planning.feasibility_contract import Boundary, Fact, FactSource, SKILLS, require_sha256
from ..planning.canonical import sha256_hex

KB_SCHEMA='delivered_empirical_kb_v1'
KB_INPUT_SCHEMA='c3_delivered_nsr_kb_inputs_v1'
REASONS=('clearance','reach','nav_stall','collision','precondition','timeout')


@dataclass(frozen=True)
class KBKey:
    identity: str
    generation: int
    embodiment: str
    skill: str

    def __post_init__(self):
        if (not isinstance(self.identity,str) or not self.identity or not isinstance(self.embodiment,str)
                or not self.embodiment or self.skill not in SKILLS
                or type(self.generation) is not int or self.generation<0):
            raise ValueError('explicit persistent identity/generation/embodiment/skill required')


@dataclass(frozen=True)
class ExecutionEvent:
    before: Boundary
    delivered: Boundary
    plan_id: str
    robot_id: str
    key: KBKey
    receipt_id: str
    observation_sha256: str
    source_sha256: str
    status: str
    collision_count: int
    failure_reason: str
    capture_time: float

    def __post_init__(self):
        if not isinstance(self.before,Boundary) or not isinstance(self.delivered,Boundary) or not isinstance(self.key,KBKey):
            raise ValueError('typed boundaries and persistent KB key required')
        if not self.plan_id or not self.robot_id or not self.receipt_id:
            raise ValueError('dispatched plan/robot/unique receipt required')
        require_sha256(self.observation_sha256); require_sha256(self.source_sha256)
        if self.status not in ('completed','failed','unknown'):
            raise ValueError('explicit native status required')
        if type(self.collision_count) is not int or self.collision_count<0:
            raise ValueError('nonnegative collision count required')
        if not isinstance(self.failure_reason,str) or not math.isfinite(self.capture_time) or self.capture_time<0:
            raise ValueError('explicit reason and finite delivery time required')


def classify_reason(reason):
    # Collision alone is not high-collision stall. Only explicit native causes
    # are mapped; unfamiliar strings remain in the unclassified audit.
    aliases={'body_clearance':'clearance','physical_interaction_route_body_clearance':'clearance',
        'physical_interaction_route_endpoint_shortfall':'reach','endpoint_out_of_reach':'reach',
        'physical_route_endpoint_blocked':'nav_stall','physical_interaction_route_navmesh_step_shortfall':'nav_stall',
        'physical_interaction_route_floor_or_navmesh':'nav_stall',
        'high_collision_stall':'collision','collision_stall':'collision',
        'task_precedence_not_met':'precondition','navigation_endpoint_outside_skill_precondition':'precondition',
        'physical_interaction_route_closed_door':'precondition','execution_timeout':'timeout'}
    return reason if reason in REASONS else aliases.get(reason)


class DynamicSemanticKB:
    alpha0=2.; beta0=.5; decay=.95; failure_weight=1.5

    def __init__(self, *, prototype=None, training_source_sha256=None):
        if prototype is not None:
            require_sha256(training_source_sha256)
        elif training_source_sha256 is not None:
            raise ValueError('prototype provenance without prototype')
        self.prototype=deepcopy(tuple(prototype or ()))
        self.training_source_sha256=training_source_sha256
        self.reset('uninitialized')

    def reset(self,episode_id):
        if not isinstance(episode_id,str) or not episode_id: raise ValueError('episode identity required')
        self.episode_id=episode_id; self.rows={}; self.seen={}; self.dispatches={}; self.audit=[]; self.last_step=0
        for row in self.prototype:
            key=KBKey(**row['key'])
            success=float(row['success']); failure=float(row['failure'])
            if min(success,failure)<0 or not math.isfinite(success+failure): raise ValueError('invalid prototype')
            self.rows[key]=dict(success=success,failure=failure,reasons=np.zeros(6,np.int64),observed_updates=0)

    def reliability(self,key):
        row=self.rows.get(key,{})
        a=self.alpha0+row.get('success',0.); b=self.beta0+row.get('failure',0.)
        reasons=np.asarray(row.get('reasons',np.zeros(6)),np.float64)
        return np.asarray([a/(a+b),*(reasons/max(1.,reasons.sum()))],np.float64)

    def update(self,event,delivered_boundary):
        if not isinstance(event,ExecutionEvent): raise ValueError('only delivered ExecutionEvent accepted, never Forecast')
        if (event.before.episode_id != self.episode_id or event.delivered != delivered_boundary
                or event.delivered.episode_id != self.episode_id
                or event.delivered.step != event.before.step+1):
            raise ValueError('wrong episode, future or nonadjacent receipt')
        digest=sha256_hex(asdict(event))
        if event.receipt_id in self.seen:
            if self.seen[event.receipt_id]!=digest: raise ValueError('conflicting duplicate receipt')
            return False
        if event.delivered.step<self.last_step: raise ValueError('stale receipt')
        dispatch=(event.before.step,event.robot_id)
        if dispatch in self.dispatches: raise ValueError('conflicting receipt for one dispatched control')
        self.dispatches[dispatch]=digest
        self.seen[event.receipt_id]=digest; self.last_step=event.delivered.step
        success=event.status=='completed' and event.collision_count==0 and not event.failure_reason
        failure=event.status=='failed' and bool(event.failure_reason)
        reason=classify_reason(event.failure_reason) if failure else None
        self.audit.append(dict(**asdict(event),source=FactSource.EMPIRICAL_KB.value,
            outcome=('success' if success else 'failure' if failure else 'unknown'),classified_reason=reason))
        if not(success or failure): return False
        row=self.rows.setdefault(event.key,dict(success=0.,failure=0.,reasons=np.zeros(6,np.int64),observed_updates=0))
        row['success']*=self.decay; row['failure']*=self.decay
        row['success']+=float(success); row['failure']+=self.failure_weight*failure
        if reason: row['reasons'][REASONS.index(reason)]+=1
        row['observed_updates']+=1
        return True

    def facts(self,boundary):
        if boundary.episode_id!=self.episode_id or boundary.step<self.last_step:
            raise ValueError('KB cannot expose future episode evidence')
        result=[]
        for key,row in self.rows.items():
            value=dict(key=asdict(key),reliability=self.reliability(key).tolist(),observed_updates=row['observed_updates'])
            # This digest binds the empirical record; it is never hard truth.
            digest=sha256_hex(dict(value=value,events=[x for x in self.audit if x['key']==asdict(key)],
                training_source_sha256=self.training_source_sha256))
            result.append(Fact.create(boundary,('kb',sha256_hex(asdict(key))),value,
                FactSource.EMPIRICAL_KB,'historical_execution_reliability',digest))
        return tuple(result)

    def state_dict(self):
        return dict(schema=KB_SCHEMA,episode_id=self.episode_id,
            prior=dict(alpha0=self.alpha0,beta0=self.beta0,decay=self.decay,failure_weight=self.failure_weight),
            training_source_sha256=self.training_source_sha256,
            observed_updates=sum(x['observed_updates'] for x in self.rows.values()),
            unclassified_failures=sum(x['outcome']=='failure' and x['classified_reason'] is None for x in self.audit),
            rows=[dict(key=asdict(k),**{n:(v.tolist() if isinstance(v,np.ndarray) else v) for n,v in row.items()}) for k,row in self.rows.items()],
            events=list(self.audit))


def context_key(frame,context,embodiment):
    if not context.matchable or not embodiment: return None
    rows=[f for f in frame.facts if f.path==('binding',context.binding_id,'entity_identity')
          and f.source==FactSource.OBSERVATION and f.scope=='target_identity']
    if len(rows)!=1: return None
    value=rows[0].value
    return KBKey(value['identity'],value['generation'],embodiment,context.skill)


def frame_kb_inputs(kb,frame,embodiments,*,entity_capacity):
    kb.facts(frame.boundary)
    if set(embodiments)!=set(frame.robot_ids): raise ValueError('authoritative embodiment roster required')
    values=np.zeros((entity_capacity,len(frame.robot_ids),10,7),np.float32)
    valid=np.zeros(values.shape[:-1],bool)
    if len(frame.contexts)>entity_capacity: raise ValueError('KB entity capacity exceeded')
    for e,context in enumerate(frame.contexts):
        for r,robot in enumerate(frame.robot_ids):
            key=context_key(frame,context,embodiments[robot])
            if key is not None:
                s=SKILLS.index(context.skill); values[e,r,s]=kb.reliability(key); valid[e,r,s]=True
    return dict(kb_reliability=values,kb_reliability_valid=valid)


def validated_execution_receipts(frame,plan,before,after,delivered,raw_receipts):
    """Match all actual active controls, even those without persistent KB keys."""
    if (delivered.episode_id!=frame.boundary.episode_id or delivered.step!=frame.boundary.step+1
            or before.metadata.get('episode_id',frame.boundary.episode_id)!=frame.boundary.episode_id):
        raise ValueError('execution boundary mismatch')
    rows=[]
    for control in plan.controls:
        if control.arm.value in ('HOLD','KEEP'): continue
        raw=raw_receipts.get(control.robot_id)
        if raw is None: continue
        raw=dict(raw); source=raw.pop('receipt_sha256')
        require_sha256(source)
        if sha256_hex(raw)!=source: raise ValueError('native receipt hash mismatch')
        if (raw['episode_id']!=frame.boundary.episode_id or raw['plan_id']!=plan.plan_id
                or raw['robot_id']!=control.robot_id or raw['observation_sha256']!=before.identity
                or raw['binding_id']!=control.binding_id or raw['skill']!=control.arm.value
                or raw['target_id']!=control.target_id
                or raw['before_step']!=frame.boundary.step or raw['delivered_step']!=delivered.step
                or not math.isfinite(raw['capture_time'])
                or not before.metadata['information_cutoff']<=raw['capture_time']<=after.metadata['information_cutoff']):
            raise ValueError('native receipt does not match dispatched control or delivery')
        if (raw['status'] not in ('completed','failed','unknown')
                or type(raw['collision_count']) is not int or raw['collision_count']<0
                or not isinstance(raw['failure_reason'],str)):
            raise ValueError('invalid explicit native outcome')
        rows.append((control,raw,source))
    return rows


def execution_events(frame,plan,before,after,delivered,raw_receipts):
    """Bind source-hashed actual controls to BEFORE identities and declarations."""
    contexts={c.binding_id:c for c in frame.contexts}
    events=[]
    for control,raw,source in validated_execution_receipts(frame,plan,before,after,delivered,raw_receipts):
        context=contexts.get(control.binding_id)
        if context is None or context.skill!=control.arm.value: continue
        if context.target_id!=control.target_id: raise ValueError('dispatched target differs from binding')
        key=context_key(frame,context,before.metadata['robot_embodiments'].get(control.robot_id))
        if key is None: continue
        events.append(ExecutionEvent(frame.boundary,delivered,plan.plan_id,control.robot_id,key,
            raw['receipt_id'],before.identity,source,raw['status'],raw['collision_count'],
            raw['failure_reason'],raw['capture_time']))
    return events


def execution_target(frame,plan,before,after,delivered,raw_receipts,*,requested_slot,invalid_proposal):
    rows=validated_execution_receipts(frame,plan,before,after,delivered,raw_receipts)
    known=[]
    for _,raw,source in rows:
        success=raw['status']=='completed' and raw['collision_count']==0 and not raw['failure_reason']
        failure=raw['status']=='failed' and bool(raw['failure_reason'])
        if success or failure: known.append((success,source))
    active=sum(c.arm.value not in ('KEEP','HOLD') for c in plan.controls)
    # One explicit failed conjunct decides the joint outcome; missing outcomes
    # can never certify joint success. Persistence is required only by the KB.
    failed=any(not success for success,_ in known)
    mask=(failed or (active>0 and len(known)==active)) and not invalid_proposal
    return dict(schema='delivered_execution_target_v1',episode_id=frame.boundary.episode_id,
        before_step=frame.boundary.step,delivered_step=delivered.step,
        observation_sha256=before.identity,plan_id=plan.plan_id,requested_slot=requested_slot,
        invalid_proposal=invalid_proposal,label=float(bool(known) and not failed),mask=bool(mask),
        receipt_sha256=[source for _,source in known])
