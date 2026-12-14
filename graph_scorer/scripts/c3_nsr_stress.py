"""Opt-in fixed-location synthetic post-admission faults; real gates stay authoritative."""
import json
from pathlib import Path
import numpy as np
from graph_scorer.c3.planning.canonical import sha256_hex
from graph_scorer.c3.planning.feasibility_contract import CHANNELS,SKILLS,require_sha256


def validate_protocol(value):
    required={'schema','protocol_id','scope','scene_sha256','target_id','skill','robot_id',
              'seed','failure_probability','window','alternatives','rule_mask','arms'}
    if set(value)!=required or value['schema']!='c3_nsr_stress_v1':
        raise ValueError('complete versioned NSR stress protocol required')
    if value['scope'] not in ('dev_engineering_smoke','formal_independent') or not value['protocol_id'].startswith('nsr-stress-'):
        raise ValueError('independent NSR stress protocol/scope required')
    if value['arms']!=['static_rules','dynamic_kb','kb_residual']:
        raise ValueError('stress must declare all three matched arms')
    if (type(value['seed']) is not int or value['seed']<0 or
            not 0<=value['failure_probability']<=1 or type(value['window']) is not int or value['window']<1):
        raise ValueError('invalid fixed stress RNG/window')
    if not isinstance(value['alternatives'],list) or len(set(value['alternatives']))!=len(value['alternatives']):
        raise ValueError('explicit alternative action identities required, including empty list')
    if not isinstance(value['rule_mask'],list) or set(value['rule_mask'])-set(CHANNELS):
        raise ValueError('rule mask uses declared NSR condition channels only')
    if any(not value[k] for k in ('target_id','skill','robot_id','scene_sha256')):
        raise ValueError('fixed fault location/robot/skill/scene required')
    require_sha256(value['scene_sha256'])
    for identity in value['alternatives']: require_sha256(identity)
    if value['skill'] not in SKILLS or len(set(value['rule_mask']))!=len(value['rule_mask']):
        raise ValueError('invalid stress skill or repeated rule mask')
    return dict(value)


class PostAdmissionFault:
    def __init__(self,protocol):
        self.protocol=validate_protocol(protocol);self.reset()
    def reset(self): self.invocations=0;self.rows=[]
    def decide(self,robot,skill,target,segment):
        p=self.protocol
        if (robot,skill,target)!=(p['robot_id'],p['skill'],p['target_id']): return False
        index=self.invocations;self.invocations+=1
        draw=float(np.random.default_rng(np.random.SeedSequence([p['seed'],index,0x4E5352])).random())
        failed=segment<p['window'] and draw<p['failure_probability']
        self.rows.append(dict(eligible_invocation=index,segment=segment,draw=draw,injected=failed,
            target_id=target,skill=skill,robot_id=robot,synthetic_post_admission=True))
        return failed


def summarize(protocol,rows,*,attempted,alternatives_available):
    p=validate_protocol(protocol)
    return dict(protocol_sha256=sha256_hex(p),attempted=attempted,post_admission_feedback=len(rows),
        injected=sum(r['injected'] for r in rows),alternatives_available=alternatives_available,
        status=('no_post_admission_feedback' if not rows else 'no_alternative_actions' if not alternatives_available else 'available'),
        retained_in_denominator=True,window=p['window'],faults=rows)


def policy_inputs(observation,protocol,arm):
    """Mask only model inference copies. Delivered labels and execution gates stay intact."""
    p=validate_protocol(protocol)
    if arm not in p['arms']: raise ValueError('unknown stress arm')
    result=dict(observation)
    for key in ('nsr_entity_feasibility','nsr_entity_feasibility_known',
                'nsr_entity_feasibility_applicable','nsr_entity_feasibility_applicability_known'):
        result[key]=np.array(observation[key],copy=True)
    for channel in p['rule_mask']:
        c=CHANNELS.index(channel)
        result['nsr_entity_feasibility'][...,c]=1
        result['nsr_entity_feasibility_known'][...,c]=True
        result['nsr_entity_feasibility_applicable'][...,c]=False
        result['nsr_entity_feasibility_applicability_known'][...,c]=True
    if arm=='static_rules':
        result['kb_reliability']=np.array(observation['kb_reliability'],copy=True)
        result['kb_reliability'][...,0]=1
        result['kb_reliability'][...,1:]=0
    return result


def recovery(protocol, decisions, events):
    """Measure substitution only where the same failed control remains an option."""
    validate_protocol(protocol)
    if len(decisions)>protocol['window']:
        raise ValueError('decisions exceed the measurement window')
    faults = set()
    for row in events:
        t = row['segment']
        if (not 0 <= t < len(decisions) or not decisions[t]['attempt']
                or (row['robot_id'],row['skill'],row['target_id']) !=
                   (protocol['robot_id'],protocol['skill'],protocol['target_id'])):
            raise ValueError('stress feedback not aligned to decision')
        if row['injected']:
            if t in faults:
                raise ValueError('duplicate failure at the same decision')
            faults.add(t)
    result = {}
    for n in (2,3):
        count = 0
        status = 'insufficient_failures'
        at = None
        for t, decision in enumerate(decisions):
            if count >= n:
                status = 'no_comparable_choice'
                if decision['target_available'] and decision['alternative_available']:
                    status = 'avoided' if decision['alternative_chosen'] else 'not_avoided'
                    at = t
                    break
            count += int(t in faults)
            if count == n:
                status = 'no_comparable_choice'
        result[str(n)] = dict(status=status, decision=at, avoided=status=='avoided',
                              eligible=at is not None)
    return result


def choice_record(protocol, menu, slot):
    from c3_nsr_diagnostics import action_identity
    def risky(plan):
        return any((c.robot_id,c.arm.value,c.target_id)==
                   (protocol['robot_id'],protocol['skill'],protocol['target_id']) for c in plan.controls)
    targets = [risky(plan) for plan in menu]
    alternatives = [not risk and action_identity(plan) in protocol['alternatives']
                    for risk,plan in zip(targets,menu)]
    return dict(attempt=targets[slot],target_available=any(targets),
                alternative_available=any(alternatives),alternative_chosen=alternatives[slot],
                action_id=action_identity(menu[slot]))
