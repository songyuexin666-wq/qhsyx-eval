"""One-way bridge from TaskIR/world-state evidence to planning action contracts.

world-state remains the identity owner for fused belief, frontiers and bindings.
This module does not reconstruct them: it only attaches policy-visible route
facts and capability metadata, then produces the action-domain view consumed
by planning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

from graph_scorer.c3.task_ir.types import MissionTask, PerceptionRequirement_v1
from graph_scorer.c3.world_state.semantic_reducer import SemanticQueryRuntimeStateReducer
from graph_scorer.c3.world_state.types import (
    ObservedWorldState,
    FrontierPatch,
    PolicyRobotStateSnapshot,
    SemanticBeliefSnapshot,
    SpatialBindingV3 as ObservedSpatialBinding,
)

from .contracts import (
    BindingKind,
    PlanningSnapshot,
    GlobalSemanticTrack,
    QueryStatus,
    RequestArm,
    RobotCapability,
    RobotBindingRoute,
    RouteFacts,
    RouteStatus,
    SemanticQueryState,
    StairPortalSpec,
    SpatialBindingV3,
    TrackStatus,
)


@dataclass(frozen=True)
class PerceptionCapability:
    supports_l2_structure: bool
    supports_open_vocab_instance: bool
    supports_dual_arm_grasp: bool
    manip_reach: float = 0.0
    skill_profile: frozenset[str] = frozenset()
    roles: frozenset[str] = frozenset({"executor"})
    continuous_capability: Tuple[float, ...] = ()
    sensor_profile: Tuple[float, ...] = ()


def _binding_kind(binding: ObservedSpatialBinding) -> BindingKind:
    return {
        "explore_patch": BindingKind.FRONTIER,
        "semantic_search_patch": BindingKind.FRONTIER,
        "static_goal": BindingKind.SEMANTIC_TRACK,
        "room_entry": BindingKind.ROOM,
        "recovery": BindingKind.RECOVERY,
        "stair_portal": BindingKind.PORTAL,
    }.get(binding.kind, BindingKind.STATIC)


_INTERACTION_ARM_BY_OPERATION = {
    "press": RequestArm.PRESS,
    "pick": RequestArm.PICK,
    "place": RequestArm.PLACE,
    "open": RequestArm.OPEN,
    "close": RequestArm.CLOSE,
}


def _request_arm(
    binding: ObservedSpatialBinding, operation: Optional[str] = None
) -> RequestArm:
    # An unconfirmed semantic target still binds to a search frontier.  The
    # interaction arm is exposed only after world-state materializes a static target
    # from delivered belief evidence.
    if binding.stair_portal_ref is not None:
        return RequestArm.TRAVERSE_STAIR
    if binding.patch_id is not None:
        return RequestArm.ASSIGN_FRONTIER
    return _INTERACTION_ARM_BY_OPERATION.get(
        str(operation or "").lower(), RequestArm.ASSIGN_STATIC
    )


def _query_status(raw: Optional[str]) -> QueryStatus:
    if raw == "ACTIVE":
        return QueryStatus.ACTIVE
    if raw == "BLOCKED":
        return QueryStatus.BLOCKED
    return QueryStatus.TERMINAL


def _track_status(raw: str) -> TrackStatus:
    try:
        return TrackStatus(raw)
    except ValueError:
        return TrackStatus.ABSENT


def build_planning_snapshot(
    *,
    observed_world_state: ObservedWorldState,
    robot_snapshot: PolicyRobotStateSnapshot,
    bindings: Sequence[ObservedSpatialBinding],
    patches: Sequence[FrontierPatch],
    semantic_belief: SemanticBeliefSnapshot,
    requirement: PerceptionRequirement_v1,
    reducer: SemanticQueryRuntimeStateReducer,
    mission: MissionTask,
    perception_capabilities: Mapping[str, PerceptionCapability],
    route_facts_by_binding: Optional[
        Mapping[Union[str, Tuple[str, str]], RouteFacts]
    ] = None,
    completed_task_ids: Optional[Sequence[str]] = None,
    production: bool = False,
) -> PlanningSnapshot:
    """Translate world-state values without admitting hidden truth defaults.

    In production every binding must have delivered route facts.  Smoke mode
    may use a neutral, explicitly named route fact so the interface can be
    exercised without pretending that clearance/safety was measured.
    """
    route_facts_by_binding = dict(route_facts_by_binding or {})
    robot_values = []
    for robot_id, embodiment, x, y, battery, alive in robot_snapshot.robots:
        capability = perception_capabilities.get(robot_id)
        if capability is None:
            raise ValueError("missing perception capability for %s" % robot_id)
        if production and len(capability.continuous_capability) != 6:
            raise ValueError(
                "production continuous capability must use the frozen 6D CAP_DIMS"
            )
        if production and len(capability.sensor_profile) != 4:
            raise ValueError(
                "production sensor profile must use the frozen 4D sensor contract"
            )
        robot_values.append(
            RobotCapability(
                robot_id=robot_id,
                alive=bool(alive),
                supports_l2_structure=capability.supports_l2_structure,
                supports_open_vocab_instance=capability.supports_open_vocab_instance,
                supports_dual_arm_grasp=capability.supports_dual_arm_grasp,
                manip_reach=float(capability.manip_reach),
                skill_profile=capability.skill_profile,
                roles=capability.roles,
                embodiment=str(embodiment),
                continuous_capability=tuple(
                    float(value) for value in capability.continuous_capability
                ),
                sensor_profile=tuple(
                    float(value) for value in capability.sensor_profile
                ),
                pose_xy=(float(x), float(y)),
                battery_pct=float(battery),
            )
        )

    query_by_id = {query.query_id: query for query in requirement.semantic_queries}
    task_by_id = {task.task_id: task for task in mission.subtasks}
    if completed_task_ids is None:
        # Non-Habitat callers can prove semantic completion from their reducer.
        # Coverage predecessors require an explicit measured completion set.
        completed = {
            task_id for task_id in task_by_id
            if (any(q.source_task_id == task_id
                    for q in requirement.semantic_queries)
                and all(reducer.state.query_status.get(q.query_id) == 'DONE'
                        for q in requirement.semantic_queries
                        if q.source_task_id == task_id))}
    else:
        completed = set(completed_task_ids)
    predecessors = {}
    for source, target in mission.precedence:
        predecessors.setdefault(target, set()).add(source)
    track_by_id = {track.global_track_id: track for track in semantic_belief.tracks}
    converted = []
    for binding in bindings:
        route = route_facts_by_binding.get(binding.binding_id)
        if route is None:
            pair_routes = [
                value
                for key, value in route_facts_by_binding.items()
                if isinstance(key, tuple)
                and len(key) == 2
                and key[1] == binding.binding_id
            ]
            # SpatialBindingV3.route is retained as a non-authoritative legacy
            # field.  Production gating and graph edges read the complete
            # per-robot table constructed below.
            route = pair_routes[0] if pair_routes else RouteFacts(
                route_id="smoke-unmeasured:%s" % binding.binding_id,
                clearance_m=0.0,
                required_clearance_m=0.0,
                delivered=True,
            )
        query = query_by_id.get(binding.query_id or "")
        query_state = None
        if query is not None:
            status = reducer.state.query_status.get(query.query_id)
            query_state = SemanticQueryState(
                query_id=query.query_id,
                status=_query_status(status),
                requires_open_vocab=query.requires_open_vocab,
                object_semantics_enabled=reducer.object_semantics_enabled(),
                route_status=(
                    RouteStatus.READY if status == "ACTIVE" else RouteStatus.BLOCKED
                ),
                operation=query.operation,
                source_task_id=query.source_task_id,
                completion_predicate_id=query.completion_predicate_id,
                query_generation=reducer.state.query_set_generation,
                search_epoch=reducer.state.search_epoch,
            )
        semantic_track = None
        if binding.static_goal_ref is not None and binding.static_goal_ref.provider_kind == "semantic_track":
            source = track_by_id.get(binding.static_goal_ref.ref_id)
            if source is not None:
                semantic_track = GlobalSemanticTrack(
                    track_id=source.global_track_id,
                    version=source.track_version,
                    status=_track_status(source.status),
                    semantic_label=source.canonical_label,
                    evidence_sha256=binding.static_goal_ref.evidence_sha,
                )
        source_task = task_by_id.get(binding.source_task_id or "")
        needs_grasp = bool(
            query is not None and query.operation in {"pick", "grasp", "place"}
        )
        converted.append(
            SpatialBindingV3(
                binding_id=binding.binding_id,
                kind=_binding_kind(binding),
                target_id=(
                    binding.patch_id
                    or (
                        binding.stair_portal_ref.portal_id
                        if binding.stair_portal_ref is not None
                        else None
                    )
                    or (binding.static_goal_ref.ref_id if binding.static_goal_ref else binding.binding_id)
                ),
                conflict_key=binding.conflict_key,
                request_arm=_request_arm(
                    binding, query.operation if query is not None else None
                ),
                route=route,
                required_role="executor",
                requires_open_vocab=bool(query and query.requires_open_vocab),
                requires_dual_arm_grasp=needs_grasp,
                min_manip_reach=0.0,
                semantic_query=query_state,
                semantic_track=semantic_track,
                precedence_ready=all(
                    source in completed
                    for source in predecessors.get(binding.source_task_id, ())),
                hard_ready=source_task is not None,
                coalition_required=bool(source_task and source_task.coalition_required),
                source_task_id=str(binding.source_task_id or ""),
                completion_predicate_id=(
                    "" if query is None else query.completion_predicate_id
                ),
                stair_portal=(
                    None
                    if binding.stair_portal_ref is None
                    else StairPortalSpec(
                        portal_id=binding.stair_portal_ref.portal_id,
                        entry_xyz=binding.stair_portal_ref.entry_xyz,
                        exit_xyz=binding.stair_portal_ref.exit_xyz,
                        entry_floor=binding.stair_portal_ref.entry_floor,
                        exit_floor=binding.stair_portal_ref.exit_floor,
                        step_count=binding.stair_portal_ref.step_count,
                        riser_height_m=binding.stair_portal_ref.riser_height_m,
                        traversal_verified_by_embodiment=(
                            binding.stair_portal_ref.traversal_verified_by_embodiment
                        ),
                        evidence_sha256=binding.stair_portal_ref.evidence_sha256,
                    )
                ),
            )
        )
    per_robot_routes = []
    for robot in robot_values:
        for binding in converted:
            route = route_facts_by_binding.get((robot.robot_id, binding.binding_id))
            if route is None:
                # A binding-global route is admitted only in probe mode.  It
                # preserves old fixtures without pretending that it is a
                # valid heterogeneous production distance/reachability row.
                route = route_facts_by_binding.get(binding.binding_id)
            if route is None:
                route = binding.route
            if (
                production
                and robot.alive
                and (robot.robot_id, binding.binding_id) not in route_facts_by_binding
            ):
                raise ValueError(
                    "production binding lacks per-robot delivered route facts: %s/%s"
                    % (robot.robot_id, binding.binding_id)
                )
            per_robot_routes.append(
                RobotBindingRoute(
                    robot_id=robot.robot_id,
                    binding_id=binding.binding_id,
                    route=route,
                )
            )

    return PlanningSnapshot(
        snapshot_id=observed_world_state.decision_snapshot_id,
        revision=int(observed_world_state.map_revision),
        robots=tuple(sorted(robot_values, key=lambda row: row.robot_id)),
        bindings=tuple(sorted(converted, key=lambda row: row.binding_id)),
        robot_binding_routes=tuple(
            sorted(
                per_robot_routes,
                key=lambda row: (row.robot_id, row.binding_id),
            )
        ),
        route_contract_version="per_robot_route_v1",
        semantic_belief_id=observed_world_state.semantic_belief_id,
        route_memory_id=observed_world_state.route_memory_id,
        delivered_route_rows=(),
    )


def binding_goal_xy(
    binding: ObservedSpatialBinding, patches: Sequence[FrontierPatch]
) -> Tuple[float, float]:
    if binding.static_goal_ref is not None:
        return binding.static_goal_ref.goal_pose_xy
    if binding.stair_portal_ref is not None:
        return binding.stair_portal_ref.entry_xy
    patch_by_id = {patch.patch_id: patch for patch in patches}
    if binding.patch_id not in patch_by_id:
        raise ValueError("binding references missing frontier patch")
    return patch_by_id[binding.patch_id].centroid_xy
