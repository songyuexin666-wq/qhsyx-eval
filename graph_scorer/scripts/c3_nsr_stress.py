"""Opt-in fixed-location synthetic post-admission faults; real gates stay authoritative."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from c3_evaluation_contract import file_sha256
from graph_scorer.c3.planning.canonical import sha256_hex
from graph_scorer.c3.planning.feasibility_contract import CHANNELS,SKILLS,require_sha256


# Explicit skill-condition clauses. Never drop robot capability, legality or
# the simulator's physical checks. HOLD and KEEP have no entity conditions.
RULE_CLAUSES=tuple(f'{skill}.{channel}' for skill in SKILLS if skill not in ('HOLD','KEEP')
                   for channel in CHANNELS)


def missing_rules(seed, count):
    """Nested, reproducible masks for the two Dev stress levels."""
    if type(seed) is not int or seed<0 or count not in (8,12):
        raise ValueError('require an explicit seed and 8 or 12 of 24 clauses')
    return sorted(RULE_CLAUSES,key=lambda name:sha256_hex([seed,name]))[:count]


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
    mask=value['rule_mask']
    if not isinstance(mask,list) or not all(isinstance(x,str) for x in mask):
        raise ValueError('invalid rule mask')
    if set(mask)-set(CHANNELS):
        if mask!=missing_rules(value['seed'],len(mask)):
            raise ValueError('skill-condition mask differs from declared seed')
    if any(not value[k] for k in ('target_id','skill','robot_id','scene_sha256')):
        raise ValueError('fixed fault location/robot/skill/scene required')
    require_sha256(value['scene_sha256'])
    for identity in value['alternatives']: require_sha256(identity)
    if value['skill'] not in SKILLS or len(set(value['rule_mask']))!=len(value['rule_mask']):
        raise ValueError('invalid stress skill or repeated rule mask')
    return dict(value)


_FIXED_PREFIX = 'nsr-stress-fixed-'
_SEEDS = ('reset_seed', 'semantic_seed', 'interaction_failure_seed')


def _fixed_protocol(row):
    """Bind the exact expanded assignment (including all three seeds) in the v1 ID."""
    variants = row.get('task_variants', ())
    if len(variants) != 1:
        raise ValueError('fixed stress requires one variant')
    variant = variants[0]
    if any(k in variant for k in ('scene', 'scene_id', 'scene_sha256', 'navmesh',
                                  'scene_dataset_config', 'scene_schedule', 'task_variants')):
        raise ValueError('stress variant cannot override scene or schedule')
    if any(row.get(k) != v for k, v in variant.items()):
        raise ValueError('stress assignment differs from its variant')
    if (variant.get('condition_id') != 'default' or not variant.get('protocol_episode_id')
            or not variant.get('spawn_center_xyz')
            or any(type(variant.get(k)) is not int or variant[k] < 0 for k in _SEEDS)):
        raise ValueError('fixed stress requires a default episode, spawn and three seeds')
    if row.get('interaction_failure_probability', 0):
        raise ValueError('stress requires its own exclusive fault stream')

    targets = variant.get('skill_targets', ())
    goal = next((t.get('semantic_goal', {}) for t in variant['taskir']['subtasks']
                 if t['type'] == 'manipulate'), {})
    target = targets[0] if targets else {}
    facility = target.get('facility', {})
    if target.get('kind') == 'door':
        skill = 'OPEN'
    elif (target.get('kind') == 'button' and facility.get('type') == 'elevator'
          and facility.get('action') == 'call' and facility.get('served_floor') == 0):
        skill = 'PRESS'
    else:
        raise ValueError('expected first door or ground-floor elevator call button')
    if goal.get('operation') != skill.lower() or goal.get('label') != target.get('label'):
        raise ValueError('first stress target differs from task')
    return validate_protocol(dict(schema='c3_nsr_stress_v1', scope='formal_independent',
        protocol_id=_FIXED_PREFIX + sha256_hex(row), scene_sha256=row['scene_sha256'],
        robot_id='g1', skill=skill, target_id=target['target_id'],
        seed=variant['interaction_failure_seed'], failure_probability=.10, window=64,
        alternatives=[], rule_mask=['interactable'], arms=['static_rules', 'dynamic_kb', 'kb_residual']))


def fixed_stress_cases(default_spec):
    """Split a default benchmark into independent one-reset stress workers."""
    kwargs = default_spec['kwargs']
    if (kwargs.get('schedule_semantics') != 'benchmark_per_scene_v1'
            or kwargs.get('episode_segments') != 64
            or any(kwargs.get(k) for k in ('scene_schedule', 'task_variants',
                    'episode_index_offset', 'interaction_failure_probability', 'nsr_stress_protocol'))):
        raise ValueError('unmodified default benchmark required')
    cases = []
    seen = set()
    for scene in default_spec['worker_scenes']:
        if scene['scene_sha256'] != file_sha256(scene['scene']):
            raise ValueError('stress scene asset mismatch')
        if scene.get('interaction_failure_probability') or not scene.get('task_variants'):
            raise ValueError('default scene with variants and no faults required')
        for variant in scene['task_variants']:
            # Mirror worker_specs: expand the sole variant onto the scene as well.
            row = deepcopy({**scene, **variant, 'task_variants': [variant]})
            protocol = _fixed_protocol(row)
            episode_id = variant['protocol_episode_id']
            if episode_id in seen:
                raise ValueError('duplicate stress episode')
            seen.add(episode_id)
            output = Path(kwargs['output']).parent / 'nsr-stress' / protocol['protocol_id']
            worker = deepcopy({k: v for k, v in default_spec.items() if k != 'worker_scenes'})
            worker['worker_scenes'] = [row]
            worker['kwargs'].update(output=str(output), nsr_enabled=True, kb_enabled=True,
                                    nsr_entity_capacity=128, nsr_stress_protocol=deepcopy(protocol))
            cases.append(dict(episode_id=episode_id, worker_spec=worker, protocol=protocol))
    return cases


def validate_stress_assignment(protocol, base, schedule, semantics, offset, probability, segments):
    """Keep legacy fixed scenes, or admit one fully bound benchmark assignment."""
    if protocol['scene_sha256'] != file_sha256(base['scene']):
        raise ValueError('stress scene asset mismatch')
    if probability:
        raise ValueError('stress requires its own exclusive fault stream')
    if not schedule and not base['task_variants'] and not protocol['protocol_id'].startswith(_FIXED_PREFIX):
        return
    if semantics != 'benchmark_per_scene_v1' or len(schedule) != 1 or offset != 0:
        raise ValueError('fixed stress requires a single benchmark scene at offset zero')
    row = schedule[0]
    # worker_specs also mirrors task_variants and other scene fields into kwargs.
    if sha256_hex(base) != sha256_hex({k: row.get(k) for k in base}):
        raise ValueError('stress scene schedule differs from worker assignment')
    if _fixed_protocol(row) != protocol or segments != protocol['window']:
        raise ValueError('stress assignment differs from bound protocol')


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
    for clause in p['rule_mask']:
        skill,_,channel=clause.rpartition('.')
        index=(Ellipsis,SKILLS.index(skill),CHANNELS.index(channel)) if skill else (Ellipsis,CHANNELS.index(channel))
        result['nsr_entity_feasibility'][index]=1
        result['nsr_entity_feasibility_known'][index]=True
        result['nsr_entity_feasibility_applicable'][index]=False
        result['nsr_entity_feasibility_applicability_known'][index]=True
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
