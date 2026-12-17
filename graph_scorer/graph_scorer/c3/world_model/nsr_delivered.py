"""Causal NSR facts from explicit delivered producer receipts.

Snapshot defaults and legal menu membership are never evidence sources.
Hashes/references remain in the audit; numeric indices only route graph features.
"""
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import numpy as np

from ..planning.canonical import canonical_bytes, sha256_hex
from ..planning.contracts import RequestArm
from ..planning.feasibility_contract import Fact, FactSource, INTERACTION_SKILLS, SKILLS
from ..planning.feasibility_adapter import EvidenceBook, adapt_snapshot
from ..planning.feasibility_tensor import (
    KNOWN, LABEL, read_record, transition_supervision)

NSR_SCHEMA = 'c3_delivered_nsr_inputs_v2'
# These unary executors take only the selected target. PLACE also needs an
# object identity; elevator PRESS has compound parameters and remains unknown.
_UNARY = {'ASSIGN_STATIC', 'OPEN', 'CLOSE', 'PICK'}


def delivered_frame(snapshot, boundary, *, robot_ids, telemetry, robot_manifest,
                    compiler_receipt, delivered_tracks, skill_state,
                    information_cutoff, route_receipt=None):
    """Attest only fields delivered by the named boundary's real producers."""
    facts = []
    def emit(path, value, source, scope, producer):
        receipt = dict(producer=producer, boundary=asdict(boundary),
                       path=path, value=value)
        facts.append(Fact.create(boundary,path,value,source,scope,sha256_hex(receipt)))
    observation, manifest, compiler = FactSource.OBSERVATION, FactSource.MANIFEST, FactSource.COMPILER
    for robot in snapshot.robots:
        rid = robot.robot_id
        if rid in telemetry and 'alive' in telemetry[rid]:
            emit(('robot',rid,'alive'),telemetry[rid]['alive'],observation,'robot_state','delivered_robot_telemetry')
        declaration = robot_manifest.get(rid,{})
        for key,scope in (('skill_profile','robot_capabilities_complete'),
                          ('capability_values','robot_capabilities_complete'),
                          ('navigation_supported','robot_capabilities')):
            if key in declaration:
                emit(('robot',rid,key),declaration[key],manifest,scope,'habitat_robot_manifest_v1')
    tracks = {}
    for row in delivered_tracks:
        capture = row.get('last_capture_time')
        if (type(capture) not in (int,float) or not math.isfinite(capture)
                or capture > information_cutoff):
            continue
        target = row['global_track_id']
        if target in tracks:
            raise ValueError('ambiguous delivered target identity')
        tracks[target] = row
    compiler_valid = (compiler_receipt is not None and
                      compiler_receipt.get('boundary') == boundary)
    tasks, predecessors, completed = {}, {}, set()
    if compiler_valid:
        mission = compiler_receipt['mission']
        tasks = {t.task_id:t for t in mission.subtasks}
        for left,right in mission.precedence:
            predecessors.setdefault(right,[]).append(left)
        completed = set(compiler_receipt['completed_task_ids'])
    routes_valid = (route_receipt is not None and route_receipt.get('boundary') == boundary
                    and route_receipt.get('contract_version') == snapshot.route_contract_version)
    if routes_valid:
        supplied = route_receipt['routes']
        if canonical_bytes(supplied) != canonical_bytes(snapshot.robot_binding_routes):
            raise ValueError('route receipt disagrees with planning snapshot')
        for row in supplied:
            route = row.route
            if (route.map_evidence_id != route_receipt['map_evidence_id']
                    or route.map_revision != route_receipt['map_revision']):
                raise ValueError('route receipt map revision mismatch')
            prefix = ('route',row.robot_id,row.binding_id)
            for key,value in (
                ('delivered',route.delivered),('route_sha256',route.route_sha256),
                ('map_evidence_id',route.map_evidence_id),('map_revision',route.map_revision),
                ('clearance',[route.clearance_m,route.required_clearance_m]),
                ('discovered_portal',route.discovered_portal),('quarantine',route.quarantine)):
                emit(prefix+(key,),value,observation,'route_admission','delivered_occupancy_astar')
            emit(('map',route.map_evidence_id,'revision'),route.map_revision,
                 observation,'delivered_map_revision','delivered_occupancy_astar')
        # No complete reservation authority exists in the Habitat producer.
        # Empty snapshot defaults must not certify absence of reservations.
    for binding in snapshot.bindings:
        bp = ('binding',binding.binding_id)
        track = tracks.get(binding.target_id)
        if track and {'persistent_identity','identity_generation'} <= track.keys():
            emit(bp+('entity_identity',),dict(target_id=binding.target_id,
                 identity=track['persistent_identity'],generation=track['identity_generation']),
                 observation,'target_identity','delivered_semantic_instance_lifecycle_v1')
        if compiler_valid and binding.source_task_id in tasks:
            expected_ready = all(x in completed for x in predecessors.get(binding.source_task_id,()))
            if expected_ready != binding.precedence_ready or binding.hard_ready is not True:
                raise ValueError('compiler readiness receipt disagrees with snapshot')
            for key in ('precedence_ready','hard_ready'):
                emit(bp+(key,),getattr(binding,key),compiler,'task_readiness','taskir_compiler')
            # Compiler unary parameters are fully represented by the binding.
            emit(bp+('parameters',),dict(complete=binding.request_arm.value in _UNARY,values={}),
                 compiler,'context_parameters','taskir_executor_contract_v1')
            if binding.request_arm.value in INTERACTION_SKILLS:
                emit(bp+('capability_requirements',),dict(
                    required_role=binding.required_role,
                    requires_open_vocab=binding.requires_open_vocab,
                    requires_dual_arm_grasp=binding.requires_dual_arm_grasp,
                    min_manip_reach=binding.min_manip_reach),
                    compiler,'interaction_requirements','taskir_compiler')
        if not track:
            continue
        if (binding.semantic_track is not None
                and binding.semantic_track.track_id == track['global_track_id']
                and binding.semantic_track.version == track.get('track_version')):
            emit(bp+('semantic_state',),dict(query=binding.semantic_query,track=binding.semantic_track),
                 observation,'semantic_state_complete','delivered_semantic_association')
        state = skill_state.get('targets',{}).get(binding.target_id)
        if not state or state.get('observed') is not True or not compiler_valid:
            continue
        arm = binding.request_arm.value
        name = {'OPEN':'open_precondition','CLOSE':'close_precondition',
                'PICK':'pick_inventory','PLACE':'place_inventory'}.get(arm)
        if name is None or 'kind' not in track:
            continue
        emit(bp+('interaction_requirements',),
             dict(stage='dispatch',skill=arm,checks=['target_observed',name]),
             compiler,'interaction_requirements','high_level_unary_dispatch_v1')
        for robot in snapshot.robots:
            rid = robot.robot_id
            held = skill_state.get('held_by',{})
            values = {'target_observed':True}
            if arm in ('OPEN','CLOSE') and 'opened' in state:
                values[name] = track['kind']=='door' and state['opened'] == (arm=='CLOSE')
            elif arm=='PICK' and 'held_by' in state:
                values[name] = track['kind']=='object' and state['held_by'] is None and rid not in held
            elif arm=='PLACE':
                values[name] = track['kind']=='receptacle' and rid in held
            for key,value in values.items():
                emit(('interaction',rid,binding.binding_id,key),value,observation,
                     'interaction_dispatch','delivered_skill_state')
    return adapt_snapshot(snapshot,EvidenceBook(boundary,facts),robot_ids)


def candidate_mapping(frame, plans, *, max_plans):
    """Map actual joint controls to frame contexts; no string IDs become features."""
    if len(plans)>max_plans:
        raise ValueError('candidate capacity exceeded')
    shape = (max_plans,len(frame.robot_ids))
    entity = np.full(shape,-1,np.int32)
    skill = np.full(shape,-1,np.int32)
    mapped = np.zeros(shape,bool)
    contexts = {c.binding_id:i for i,c in enumerate(frame.contexts)}
    for p,plan in enumerate(plans):
        for control in plan.controls:
            r = frame.robot_ids.index(control.robot_id)
            skill[p,r] = SKILLS.index(control.arm.value)
            if control.binding_id in contexts and control.arm not in (RequestArm.KEEP,RequestArm.HOLD):
                entity[p,r] = contexts[control.binding_id]
                mapped[p,r] = True
    return dict(nsr_candidate_entity=entity,nsr_candidate_skill=skill,nsr_candidate_mapped=mapped)


def frame_coverage(batch, previous=None):
    conditions = batch.audit['cells']
    result = dict(entities=len(batch.audit['contexts']),
        matchable_entities=sum(c['matchable'] for c in batch.audit['contexts']),
        known_cells=int(batch.arrays[KNOWN].sum()),
        present_cells=len(conditions),
        known_by_channel=batch.arrays[KNOWN].sum(axis=(0,1,2)).tolist(),
        known_true_by_channel=(batch.arrays[LABEL]==1).sum(axis=(0,1,2)).tolist(),
        known_false_by_channel=(batch.arrays[LABEL]==0).sum(axis=(0,1,2)).tolist(),
        reason_counts=dict(Counter(row['condition']['reason'] for row in conditions)))
    if previous is not None:
        result['transition'] = transition_supervision(previous,batch).coverage
    return result


def teacher_supervision(directory, length):
    """Separate loss arrays aligned with current rows; final row is unsupervised.

    This versioned artifact is not a semantic-set Dreamer importer. Legacy
    importers reject its additional fields until the learner opts into NSR.
    """
    paths = sorted(Path(directory).glob('frame_*.npz'))
    if len(paths) != length:
        raise ValueError('NSR frame count disagrees with teacher episode')
    batches = [read_record(p) for p in paths]
    labels = np.full((length,)+batches[0].arrays[LABEL].shape,-1,np.int8)
    mask = np.zeros(labels.shape,bool)
    applicable = np.zeros(labels.shape,bool)
    applicability_known = np.zeros(labels.shape,bool)
    matched = np.zeros((length,batches[0].manifest['entity_capacity']),bool)
    skill_labels=np.full((length,)+batches[0].arrays['skill_avail'].shape,-1,np.int8)
    skill_mask=np.zeros(skill_labels.shape,bool)
    for i in range(length-1):
        supervision = transition_supervision(batches[i],batches[i+1])
        labels[i],mask[i],matched[i] = supervision.labels,supervision.mask,supervision.matched_entities
        skill_labels[i],skill_mask[i] = supervision.skill_labels,supervision.skill_mask
        applicable[i],applicability_known[i] = supervision.applicable,supervision.applicability_known
    return dict(nsr_next_labels=labels,nsr_next_mask=mask,nsr_next_matched=matched,
                nsr_next_applicable=applicable,nsr_next_applicability_known=applicability_known,
                nsr_next_skill_labels=skill_labels,nsr_next_skill_mask=skill_mask)


def current_templates(snapshot, frame, *, entity_capacity, skill_state=None, mission=None, goal_offsets=None):
    """Bounded future action vocabulary: one declared active control + HOLD.

    Structural presence is independent of today's route/condition truth. All
    bindings come from the current delivered snapshot; no future menu is read.
    """
    from ..planning.contracts import AtomicAssignment, PlanAction, PlanControl
    from ..planning.candidate_semantics import tensorize_semantic_candidates, LEARNING_KEYS
    e,r=entity_capacity,len(frame.robot_ids)
    if len(frame.contexts)>e:
        raise ValueError('template entity capacity exceeded')
    count=e*r+1
    hold=tuple(PlanControl(robot,RequestArm.HOLD) for robot in frame.robot_ids)
    plans=[PlanAction('nsr-template-hold',(),(),True,hold)]
    slots=[0]
    bindings={b.binding_id:b for b in snapshot.bindings}
    entity=np.full((count,r),-1,np.int32)
    skill=np.full((count,r),SKILLS.index('HOLD'),np.int32)
    mapped=np.zeros((count,r),bool)
    for i,context in enumerate(frame.contexts):
        binding=bindings[context.binding_id]
        for j,robot in enumerate(frame.robot_ids):
            slot=1+i*r+j
            controls=list(hold)
            controls[j]=PlanControl(robot,binding.request_arm,binding.binding_id,binding.target_id)
            member=AtomicAssignment(robot,binding.binding_id,binding.target_id,binding.request_arm)
            plans.append(PlanAction(f'nsr-template-{slot}',(member,),(),False,tuple(controls)))
            slots.append(slot)
            entity[slot,j],skill[slot,j],mapped[slot,j]=i,SKILLS.index(context.skill),True
    packed=tensorize_semantic_candidates(snapshot,tuple(plans),robot_ids=frame.robot_ids,
        max_plans=len(plans),skill_state=skill_state,mission=mission,goal_offsets=goal_offsets).learning_inputs()
    output={}
    for key in LEARNING_KEYS:
        values=np.zeros((count,)+packed[key].shape[1:],packed[key].dtype)
        values[slots]=packed[key]
        output['nsr_template_'+key]=values
    output.update(nsr_template_entity=entity,nsr_template_skill=skill,
        nsr_template_mapped=mapped,nsr_template_hold=np.arange(count)==0)
    return output
