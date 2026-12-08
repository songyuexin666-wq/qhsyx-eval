"""SpatialBindingV3 materialization + ObservedWorldState assembly (T1.0).

Materializes every legal binding from the current belief:

* semantic-search bindings: only for queries that are ACTIVE, require open
  vocab, have object_semantics_enabled and route READY -- unconfirmed
  existential targets bind to FrontierPatch search; once such a target has a
  current CONFIRMED track, only its static goal remains. Exhaustive ``all``
  and ``count`` queries keep searching for additional instances;
* static-goal bindings: only CONFIRMED tracks with a valid current
  query-association produce StaticGoalRefV3(source_kind=fused_belief,
  provider_kind=semantic_track);
* room-entry bindings: every belief-reachable un-entered RoomHypothesis
  gets a versioned room-entry binding (conflict_key=room:<id>);
* explore bindings: generic explore tasks may bind multiple patches; the
  same patch conflicts within one task.
* stair-portal bindings: a delivered, verified stair remains a portal rather
  than being disguised as a frontier.  It is exposed beside same-floor
  frontiers for explicit cross-floor tasks and for general exploration.

Stale/lost tracks invalidate old bindings at the next snapshot; released
intervals are never retargeted mid-flight.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir.types import MissionTask, PerceptionRequirement_v1
from graph_scorer.c3.world_state.mission_static_goal import static_hint_bindings
from graph_scorer.c3.world_state.semantic_reducer import SemanticQueryRuntimeStateReducer
from graph_scorer.c3.world_state.types import (
    ObservedWorldState,
    FrontierPatch,
    GlobalSemanticTrack,
    RoomHypothesis,
    SemanticBeliefSnapshot,
    SpatialBindingV3,
    StaticGoalRefV3,
)


def materialize_bindings(
    mission: MissionTask,
    requirement: PerceptionRequirement_v1,
    reducer: SemanticQueryRuntimeStateReducer,
    patches: Sequence[FrontierPatch],
    belief: Optional[SemanticBeliefSnapshot],
    decision_snapshot_id: str,
    static_hints: Sequence[Mapping[str, Any]] = (),
) -> Tuple[Tuple[SpatialBindingV3, ...], str]:
    """All legal bindings for one decision boundary (deterministic order)."""
    bindings: List[SpatialBindingV3] = []
    query_by_id = {q.query_id: q for q in requirement.semantic_queries}
    st = reducer.state

    tracks_by_id = {
        track.global_track_id: track
        for track in (() if belief is None else belief.tracks)
        if track.status == "CONFIRMED"
    }
    current_confirmed_assoc_by_track = {}
    for assoc in (() if belief is None else belief.associations):
        if (
            assoc.association_status == "CONFIRMED"
            and assoc.global_track_id in tracks_by_id
            and assoc.query_id in query_by_id
            and assoc.query_set_generation == st.query_set_generation
            and assoc.search_epoch == st.search_epoch
            and assoc.perception_route_generation == st.perception_route_generation
            and assoc.query_prompt_sha256 == requirement.query_prompt_sha256
            and st.query_status.get(assoc.query_id) == "ACTIVE"
        ):
            current_confirmed_assoc_by_track[assoc.global_track_id] = assoc
    confirmed_query_ids = {
        assoc.query_id for assoc in current_confirmed_assoc_by_track.values()
    }

    # 1) semantic search x frontier patch bindings.
    if reducer.object_semantics_enabled():
        for query in requirement.semantic_queries:
            if st.query_status.get(query.query_id) != "ACTIVE":
                continue
            if not query.requires_open_vocab:
                continue
            if (
                query.query_id in confirmed_query_ids
                and query.quantifier in {"any", "at_least_one"}
                and query.operation != "count"
            ):
                continue
            for patch in patches:
                if patch.status != "open":
                    continue
                body = {
                    "kind": "semantic_search_patch",
                    "query_id": query.query_id,
                    "patch_id": patch.patch_id,
                }
                bindings.append(
                    SpatialBindingV3(
                        binding_id=tagged_sha256("spatial_binding_v3", body),
                        kind="semantic_search_patch",
                        source_task_id=query.source_task_id,
                        query_id=query.query_id,
                        patch_id=patch.patch_id,
                        static_goal_ref=None,
                        conflict_key="patch:%s" % patch.patch_id,
                        decision_snapshot_id=decision_snapshot_id,
                    )
                )

    # 2) confirmed-track static goals.
    if belief is not None:
        for track in belief.tracks:
            assoc = current_confirmed_assoc_by_track.get(track.global_track_id)
            if assoc is None:
                continue
            source_query = query_by_id.get(assoc.query_id)
            if source_query is None:
                continue
            ref = StaticGoalRefV3(
                source_kind="fused_belief",
                provider_kind="semantic_track",
                ref_id=track.global_track_id,
                ref_version=track.track_version,
                goal_pose_xy=track.pose_xy,
                evidence_sha=canonical_sha256(track.canonical()),
            )
            body = {"kind": "static_goal", "ref": ref.canonical()}
            bindings.append(
                SpatialBindingV3(
                    binding_id=tagged_sha256("spatial_binding_v3", body),
                    kind="static_goal",
                    source_task_id=source_query.source_task_id if source_query else None,
                    query_id=assoc.query_id,
                    patch_id=None,
                    static_goal_ref=ref,
                    conflict_key="track:%s" % track.global_track_id,
                    decision_snapshot_id=decision_snapshot_id,
                )
            )

        # 3) room-entry bindings only for an active enter_rooms task/query.
        enter_task_ids = {
            task.task_id for task in mission.subtasks if task.task_type == "enter_rooms"
        }
        room_queries = [
            q
            for q in requirement.semantic_queries
            if q.source_task_id in enter_task_ids
            and q.target_kind == "room_class"
            and q.operation == "enter"
            and reducer.state.query_status.get(q.query_id) == "ACTIVE"
        ]
        for room in belief.room_hypotheses:
            if (
                room.entered
                or not room.belief_accessible
                or room.evidence_source != "delivered_belief"
                or not room.accessibility_evidence_sha
            ):
                continue
            for room_query in room_queries:
                ref = StaticGoalRefV3(
                    source_kind="fused_belief",
                    provider_kind="room_hypothesis",
                    ref_id=room.room_hypothesis_id,
                    ref_version=room.version,
                    goal_pose_xy=room.interior_centroid_xy,
                    evidence_sha=room.accessibility_evidence_sha,
                )
                body = {
                    "kind": "room_entry",
                    "query_id": room_query.query_id,
                    "ref": ref.canonical(),
                }
                bindings.append(
                    SpatialBindingV3(
                        binding_id=tagged_sha256("spatial_binding_v3", body),
                        kind="room_entry",
                        source_task_id=room_query.source_task_id,
                        query_id=room_query.query_id,
                        patch_id=None,
                        static_goal_ref=ref,
                        conflict_key="room:%s" % room.room_hypothesis_id,
                        decision_snapshot_id=decision_snapshot_id,
                    )
                )

    # 4) generic explore/coverage bindings (one per open patch per task).
    # Coverage is a persistent mission-level completion condition; its current
    # executable choices are still ordinary delivered FrontierPatch objects.
    for st_task in mission.subtasks:
        if st_task.task_type not in ("explore_flat", "explore_rough", "coverage"):
            continue
        for patch in patches:
            if patch.status != "open":
                continue
            if st_task.floor is not None and int(st_task.floor) != int(patch.floor):
                continue
            body = {
                "kind": "explore_patch",
                "task_id": st_task.task_id,
                "patch_id": patch.patch_id,
            }
            bindings.append(
                SpatialBindingV3(
                    binding_id=tagged_sha256("spatial_binding_v3", body),
                    kind="explore_patch",
                    source_task_id=st_task.task_id,
                    query_id=None,
                    patch_id=patch.patch_id,
                    static_goal_ref=None,
                    conflict_key="patch:%s" % patch.patch_id,
                    decision_snapshot_id=decision_snapshot_id,
                )
            )

    # 5) verified stair portals.  There is deliberately no fixed coverage
    # threshold here: Q8/STCH compares this action with the remaining same-floor
    # frontier actions.  A floor-constrained task narrows the portal direction;
    # general exploration can consider every delivered direction.
    stair_tasks = tuple(
        task
        for task in mission.subtasks
        if task.task_type in {"stair_traversal", "portal_traversal"}
    )
    explore_tasks = tuple(
        task
        for task in mission.subtasks
        if task.task_type in {"explore_flat", "explore_rough", "coverage"}
    )
    for portal in (() if belief is None else belief.stair_portals):
        if (
            not portal.discovered
            or not portal.geometry_verified
            or portal.evidence_source != "delivered_belief"
            or not portal.traversal_verified_by_embodiment
        ):
            continue
        eligible_tasks = [
            task
            for task in stair_tasks
            if task.floor is None
            or int(task.floor) in {int(portal.entry_floor), int(portal.exit_floor)}
        ]
        if not eligible_tasks:
            eligible_tasks = list(explore_tasks)
        for task in eligible_tasks:
            body = {
                "kind": "stair_portal",
                "task_id": task.task_id,
                "portal": portal.canonical(),
            }
            bindings.append(
                SpatialBindingV3(
                    binding_id=tagged_sha256("spatial_binding_v3", body),
                    kind="stair_portal",
                    source_task_id=task.task_id,
                    query_id=None,
                    patch_id=None,
                    static_goal_ref=None,
                    stair_portal_ref=portal,
                    conflict_key="portal:%s" % portal.portal_id,
                    decision_snapshot_id=decision_snapshot_id,
                )
            )

    bindings.extend(static_hint_bindings(
        mission, static_hints, decision_snapshot_id, tuple(bindings)))
    bindings.sort(key=lambda b: (b.kind, b.conflict_key, b.binding_id))
    digest = canonical_sha256([b.canonical() for b in bindings])
    return tuple(bindings), digest


def assemble_decision_snapshot(
    information_cutoff: float,
    map_evidence,
    robot_snapshot,
    belief: Optional[SemanticBeliefSnapshot],
    reducer: SemanticQueryRuntimeStateReducer,
    route_memory_id: str,
    frontier_set_digest: str,
    binding_set_digest: str,
) -> ObservedWorldState:
    """Bind every policy-visible input into one decision boundary identity."""
    st = reducer.state
    body = {
        "information_cutoff": float(information_cutoff),
        "map_evidence_id": map_evidence.map_evidence_id,
        "map_revision": map_evidence.revision,
        "semantic_belief_id": belief.semantic_belief_id if belief else "",
        "semantic_revision": belief.revision if belief else 0,
        "policy_robot_state_snapshot_id": robot_snapshot.snapshot_id,
        "alive_roster_digest": robot_snapshot.alive_roster_digest,
        "route_memory_id": route_memory_id,
        "query_set_generation": st.query_set_generation,
        "search_epoch": st.search_epoch,
        "perception_route_generation": st.perception_route_generation,
        "frontier_set_digest": frontier_set_digest,
        "binding_set_digest": binding_set_digest,
    }
    snapshot_id = tagged_sha256("decision_snapshot_v3", body)
    return ObservedWorldState(
        decision_snapshot_id=snapshot_id,
        information_cutoff=float(information_cutoff),
        map_evidence_id=map_evidence.map_evidence_id,
        map_revision=map_evidence.revision,
        semantic_belief_id=belief.semantic_belief_id if belief else "",
        semantic_revision=belief.revision if belief else 0,
        policy_robot_state_snapshot_id=robot_snapshot.snapshot_id,
        alive_roster_digest=robot_snapshot.alive_roster_digest,
        route_memory_id=route_memory_id,
        query_set_generation=st.query_set_generation,
        search_epoch=st.search_epoch,
        perception_route_generation=st.perception_route_generation,
        frontier_set_digest=frontier_set_digest,
        binding_set_digest=binding_set_digest,
    )
