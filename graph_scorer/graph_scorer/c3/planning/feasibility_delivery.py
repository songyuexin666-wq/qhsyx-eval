"""Real delivered-boundary producers for M2 (no simulator access).

Compiler inputs are captured at decision construction, not reconstructed
from a later task tracker. Discrete interaction facts use the exact frozen
policy state; unexposed executor-only preconditions remain unknown.
"""
from dataclasses import asdict
import inspect
import math

from .canonical import canonical_bytes, sha256_hex
from .contracts import RequestArm
from .feasibility_contract import Boundary, Fact, FactSource, INTERACTION_SKILLS
from .feasibility_adapter import EvidenceBook, adapt_snapshot


SOURCES_SCHEMA = 'm2_planning_source_receipt_v2'
DELIVERY_SCHEMA = 'm2_delivered_source_receipts_v2'


def capture_planning_sources(snapshot, *, mission, perception_capabilities,
                             completed_task_ids, information_cutoff):
    """Called where the actual compiler inputs are available, before execution."""
    if not math.isfinite(float(information_cutoff)) or information_cutoff < 0:
        raise ValueError('invalid compiler cutoff')
    from ..world_model.agentic_skills import ROBOT_PROFILES
    from ..world_model.high_level_skills import HighLevelSkillExecutor
    payload = dict(schema=SOURCES_SCHEMA, snapshot_id=snapshot.snapshot_id,
                   revision=snapshot.revision, information_cutoff=float(information_cutoff),
                   mission=mission.canonical(),
                   completed_task_ids=(None if completed_task_ids is None else sorted(set(completed_task_ids))),
                   perception_capabilities={k:asdict(v) for k,v in sorted(perception_capabilities.items())},
                   executor_registry={k:dict(v) for k,v in ROBOT_PROFILES.items()},
                   executor_dispatch_source_sha256=sha256_hex(dict(
                       admission=inspect.getsource(HighLevelSkillExecutor.admissibility_checks),
                       facility=inspect.getsource(HighLevelSkillExecutor._facility_press_admissible))),
                   compiled_bindings=[dict(binding_id=b.binding_id,task_id=b.source_task_id,
                       predicate_id=b.completion_predicate_id,precedence_ready=b.precedence_ready,
                       hard_ready=b.hard_ready,capability_requirements=dict(
                           required_role=b.required_role,requires_open_vocab=b.requires_open_vocab,
                           requires_dual_arm_grasp=b.requires_dual_arm_grasp,
                           min_manip_reach=b.min_manip_reach)) for b in snapshot.bindings])
    return dict(payload,receipt_sha256=sha256_hex(payload))


def _verified_sources(raw, snapshot, cutoff):
    if not isinstance(raw,dict) or 'receipt_sha256' not in raw:
        raise ValueError('compiler-time source receipt required')
    body={k:v for k,v in raw.items() if k!='receipt_sha256'}
    if raw['receipt_sha256']!=sha256_hex(body) or body.get('schema')!=SOURCES_SCHEMA:
        raise ValueError('compiler source receipt integrity/version mismatch')
    if (body['snapshot_id'],body['revision'],body['information_cutoff'])!=(snapshot.snapshot_id,snapshot.revision,cutoff):
        raise ValueError('compiler receipt is not the current delivered boundary')
    return body


def _required_interaction_checks(skill, state):
    common=['target_observed','target_kind_compatible']
    if skill=='OPEN': return common+['door_not_open']
    if skill=='CLOSE': return common+['door_open']
    if skill=='PICK': return common+['target_unheld','robot_inventory_empty']
    if skill=='PLACE': return common+['robot_carries_object']
    if skill=='PRESS':
        if state is None: return common+['facility_press']
        if state['facility_action']=='SELECT':
            return common+['landing_door_open','same_served_floor','destination_in_range',
                           'departure_coverage_ready','passenger_boarding_ready']
        return common+['facility_press']
    return []


def delivered_condition_frame(observed, decision, *, step):
    """Convert *current already delivered* data into conditions and receipts.

    Source receipts are returned for persistence alongside M2 Replay records.
    No execution outcome, simulator handle, internal skill target or menu is
    consulted. The known missing predicate set is deliberately not filled.
    """
    observed.validate()
    meta=observed.metadata; snapshot=decision.planning_snapshot
    if meta['planning_snapshot_id']!=snapshot.snapshot_id:
        raise ValueError('snapshot does not belong to observation')
    provenance=meta['provenance']
    if (provenance.get('hidden_truth_present') is not False
            or provenance.get('delivery_cutoff_enforced') is not True
            or provenance.get('semantic_direct_annotation_pose_exposed',False) is not False):
        raise ValueError('requires delivered non-privileged boundary')
    cutoff=float(meta['information_cutoff'])
    source=_verified_sources(decision.condition_sources,snapshot,cutoff)
    boundary=Boundary(meta['episode_id'],int(step),snapshot.snapshot_id,snapshot.revision)
    state=meta['skill_state']
    # Current ABI contains entries for unobserved simulator targets too.
    # Never turn those entries into facts, identities or negative labels.
    visible={key:value for key,value in state['targets'].items() if value.get('observed') is True}
    frozen=meta['observed_world_state']
    map_id=frozen['map_evidence_id']; map_revision=int(frozen['map_revision'])
    if map_revision!=snapshot.revision:
        raise ValueError('map and planning revision differ')
    cycle=decision.cycle_result
    tracks={t.global_track_id:t for t in cycle['semantic_belief'].tracks}
    patches={p.patch_id:p for p in cycle.get('frontier_patches',())}
    source_bindings={row['binding_id']:row for row in source['compiled_bindings']}
    if set(source_bindings)!={b.binding_id for b in snapshot.bindings}:
        raise ValueError('compiler binding roster mismatch')
    # These receipts contain only delivered material or public compiler inputs.
    observation_receipt=dict(schema=DELIVERY_SCHEMA,episode_id=boundary.episode_id,
        step=boundary.step,observation_sha256=observed.identity,information_cutoff=cutoff,
        snapshot_id=snapshot.snapshot_id,revision=snapshot.revision,
        frames=meta['frames'],provenance=provenance,
        robot_rows=cycle['robot_snapshot'].robots,map_evidence_id=map_id,map_revision=map_revision,
        skill_state=dict(held_by=state['held_by'],robot_floors=state['robot_floors'],targets=visible),
        robot_binding_routes=snapshot.robot_binding_routes,
        reservations=snapshot.reservations,incumbent_controls=snapshot.incumbent_controls,
        semantic_tracks=list(tracks.values()))
    observation_receipt['frontier_patches']=[p.canonical() for p in patches.values()]
    # A coordinate contract is required before matching exact frontier cells.
    map_geometry=(observed.tensors['map_geometry'].tolist()
                  if hasattr(observed,'tensors') and 'map_geometry' in observed.tensors else None)
    observation_receipt['map_geometry']=map_geometry
    obs_sha=sha256_hex(observation_receipt)
    compiler_sha=decision.condition_sources['receipt_sha256']
    facts=[]
    def add(path,value,kind,scope,digest):
        facts.append(Fact.create(boundary,path,value,kind,scope,digest))
    O,C,M=FactSource.OBSERVATION,FactSource.COMPILER,FactSource.MANIFEST
    add(('map',map_id,'revision'),map_revision,O,'delivered_map_revision',obs_sha)
    add(('snapshot','reservations'),snapshot.reservations,O,'reservations_complete',obs_sha)
    robot_rows={row[0]:row for row in cycle['robot_snapshot'].robots}
    # Registry is the public executable capability declaration, not sim truth.
    from ..world_model.agentic_skills import ROBOT_PROFILES, executor_skill_profile, supports_request_arm
    for robot in snapshot.robots:
        rp=('robot',robot.robot_id); telemetry=robot_rows[robot.robot_id]
        if bool(telemetry[-1])!=robot.alive:
            raise ValueError('robot alive field disagrees with delivered telemetry')
        add(rp+('alive',),robot.alive,O,'robot_state',obs_sha)
        incumbent=next((r for r in snapshot.incumbent_controls if r.robot_id==robot.robot_id),None)
        add(rp+('incumbent',),incumbent,O,'incumbent_controls_complete',obs_sha)
        cap=source['perception_capabilities'][robot.robot_id]
        if (tuple(cap['continuous_capability'])!=tuple(robot.continuous_capability)
                or sorted(cap['skill_profile'])!=sorted(robot.skill_profile)):
            raise ValueError('snapshot capability differs from compiler input')
        profile=ROBOT_PROFILES.get(robot.embodiment)
        complete=(profile is not None and robot.skill_profile==executor_skill_profile(robot.embodiment)
                  and tuple(robot.continuous_capability)==tuple(profile['continuous_capability']))
        if complete:
            add(rp+('skill_profile',),sorted(robot.skill_profile),M,'robot_capabilities_complete',compiler_sha)
            add(rp+('navigation_supported',),supports_request_arm(robot.embodiment,RequestArm.ASSIGN_STATIC),
                M,'robot_capabilities',compiler_sha)
            values=dict(roles=sorted(robot.roles),supports_open_vocab_instance=robot.supports_open_vocab_instance,
                        supports_dual_arm_grasp=robot.supports_dual_arm_grasp,manip_reach=robot.manip_reach)
            for field in values:
                if canonical_bytes(values[field])!=canonical_bytes(sorted(cap[field]) if field=='roles' else cap[field]):
                    raise ValueError('capability field was not emitted by compiler')
            add(rp+('capability_values',),values,M,'robot_capabilities_complete',compiler_sha)
            add(rp+('stair_adaptation',),dict(embodiment=robot.embodiment,
                continuous_capability=robot.continuous_capability),M,'robot_capabilities_complete',compiler_sha)
    for row in snapshot.robot_binding_routes:
        route=row.route; prefix=('route',row.robot_id,row.binding_id)
        if (route.planner!='astar_octile' or route.map_evidence_id!=map_id or route.map_revision!=map_revision
                or route.route_id!='delivered-astar-route:'+route.route_sha256):
            raise ValueError('route is not bound to the delivered map')
        for name in ('delivered','route_sha256','map_evidence_id','map_revision','discovered_portal','quarantine'):
            add(prefix+(name,),getattr(route,name),O,'route_admission',obs_sha)
        # The legacy A* builder writes clearance=0 when it finds no path.
        # That is absence of a witness, not a measured clearance blocker.
        if route.path_cells and route.world_waypoints_xy:
            add(prefix+('clearance',),[route.clearance_m,route.required_clearance_m],O,'route_admission',obs_sha)
    mission=source['mission']; tasks={t['task_id']:t for t in mission['subtasks']}
    completed=source['completed_task_ids']
    context_receipts={}; operator_receipts={}
    for binding in snapshot.bindings:
        bp=('binding',binding.binding_id); compiled=source_bindings[binding.binding_id]
        if (compiled['task_id'],compiled['predicate_id'])!=(binding.source_task_id,binding.completion_predicate_id):
            raise ValueError('compiler task identity mismatch')
        track=tracks.get(binding.target_id)
        if track is not None and binding.semantic_track is not None:
            if (track.global_track_id!=binding.semantic_track.track_id
                    or track.track_version!=binding.semantic_track.version):
                raise ValueError('track lineage does not match delivered snapshot')
            first=float(track.first_capture_time)
            if not math.isfinite(first) or first<0 or first>cutoff:
                raise ValueError('invalid delivered track generation')
            add(bp+('entity_identity',),dict(target_id=binding.target_id,
                identity=track.global_track_id,generation=int(round(first*1000000))),O,'target_identity',obs_sha)
        elif binding.target_id in patches and map_geometry is not None:
            patch=patches[binding.target_id]
            if patch.cells_xy:
                # Existing lineage uses nearest-centroid matching. For this
                # acceptance use exact unchanged delivered cell regions only:
                # splits, merges and moved frontiers receive different keys.
                identity='frontier-exact-region:'+sha256_hex(dict(
                    cells=tuple(sorted(patch.cells_xy)),floor=patch.floor,map_geometry=map_geometry))
                add(bp+('entity_identity',),dict(target_id=binding.target_id,
                    identity=identity,generation=0),O,'target_identity',obs_sha)
        params={}; complete=True
        if binding.request_arm==RequestArm.PLACE:
            held=sorted(set(state['held_by'].values()))
            complete=len(held)==1 and binding.target_id in visible
            if complete: params=dict(object_identity=held[0],destination_identity=binding.target_id)
        parameter_value=dict(complete=complete,values=params)
        context_receipt=dict(schema='m2_compiled_context_parameters_v1',
            compiler_sha256=compiler_sha,observation_sha256=obs_sha,
            binding_id=binding.binding_id,parameters=parameter_value)
        context_receipts[binding.binding_id]=context_receipt
        add(bp+('parameters',),parameter_value,C,'context_parameters',sha256_hex(context_receipt))
        if completed is not None:
            predecessors=[a for a,b in mission['precedence'] if b==binding.source_task_id]
            ready=all(p in completed for p in predecessors)
            hard=binding.source_task_id in tasks
            if (ready,hard)!=(binding.precedence_ready,binding.hard_ready):
                raise ValueError('compiler readiness disagrees with actual compiler inputs')
            add(bp+('precedence_ready',),ready,C,'task_readiness',compiler_sha)
            add(bp+('hard_ready',),hard,C,'task_readiness',compiler_sha)
        req=dict(required_role=binding.required_role,requires_open_vocab=binding.requires_open_vocab,
                 requires_dual_arm_grasp=binding.requires_dual_arm_grasp,min_manip_reach=binding.min_manip_reach)
        if canonical_bytes(req)!=canonical_bytes(compiled['capability_requirements']):
            raise ValueError('compiler requirements changed after capture')
        add(bp+('capability_requirements',),req,C,'interaction_requirements',compiler_sha)
        add(bp+('semantic_state',),dict(query=binding.semantic_query,track=binding.semantic_track),
            O,'semantic_state_complete',obs_sha)
        if binding.stair_portal is not None:
            add(bp+('stair_portal',),binding.stair_portal,O,'stair_geometry',obs_sha)
        skill=binding.request_arm.value
        if skill not in INTERACTION_SKILLS: continue
        target=visible.get(binding.target_id)
        required=_required_interaction_checks(skill,target)
        required_value=dict(stage='dispatch',skill=skill,checks=required)
        operator_receipt=dict(schema='m2_compiled_observed_operator_v1',
            compiler_sha256=compiler_sha,observation_sha256=obs_sha,
            binding_id=binding.binding_id,requirements=required_value)
        operator_receipts[binding.binding_id]=operator_receipt
        add(bp+('interaction_requirements',),required_value,
            C,'interaction_requirements',sha256_hex(operator_receipt))
        for robot in snapshot.robots:
            ip=('interaction',robot.robot_id,binding.binding_id)
            checks={}
            if target is not None:
                checks['target_observed']=True
                if skill=='OPEN': checks['door_not_open']=not target['opened']
                if skill=='CLOSE': checks['door_open']=target['opened']
                if skill=='PICK':
                    checks.update(target_unheld=target['held_by'] is None,
                                  robot_inventory_empty=robot.robot_id not in state['held_by'])
                if skill=='PLACE': checks['robot_carries_object']=robot.robot_id in state['held_by']
                if skill=='PRESS':
                    floor=state['robot_floors'].get(robot.robot_id)
                    if target['facility_type']=='NONE': checks['facility_press']=True
                    elif floor is not None and target['facility_action']=='CALL':
                        checks['facility_press']=floor==target['served_floor']
                    elif floor is not None and target['facility_action']=='SELECT':
                        checks.update(landing_door_open=bool(target['door_open']),
                            same_served_floor=target['current_floor']==target['served_floor']==floor)
            for name,answer in checks.items():
                add(ip+(name,),bool(answer),O,'interaction_dispatch',obs_sha)
            # Target kind, floor range, departure coverage
            # and passenger constraints are not all present in policy_state.
            # Their missing evidence intentionally prevents a positive label.
    frame=adapt_snapshot(snapshot,EvidenceBook(boundary,facts),tuple(meta['robot_ids']))
    receipts=dict(schema=DELIVERY_SCHEMA,observation=observation_receipt,
                  observation_receipt_sha256=obs_sha,compiler=decision.condition_sources,
                  context_parameters=context_receipts,operator_requirements=operator_receipts,
                  no_path_policy='unknown_without_explicit_blocking_certificate',
                  rule_program='observed_dispatch_preconditions_v1',
                  rule_program_sha256=sha256_hex(dict(version='observed_dispatch_preconditions_v1',
                      missing_predicates_preserved=True)))
    return frame,receipts
