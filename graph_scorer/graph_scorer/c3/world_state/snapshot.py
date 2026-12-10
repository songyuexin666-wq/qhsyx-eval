"""world-state decision-cycle orchestrator: one unified cutoff end to end.

    delivered local maps + semantic evidence + public telemetry
      -> observation cutoff
      -> MapEvidence + SemanticBeliefSnapshot + PolicyRobotStateSnapshot
      -> delivered route ledger rows -> TeamDeliveredRouteMemory
      -> complete FrontierPatchSet (+ lineage)
      -> SemanticQueryRuntimeStateReducer (object_semantics_enabled)
      -> SemanticPerceptionRouter (L2 always-on, conditional YOLOE)
      -> SpatialBindingV3 set -> ObservedWorldState

This module produces FROZEN EVIDENCE and runtime state only; it never
selects actions, trains models or computes neural scores (planning or learning).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir.types import MissionTask, PerceptionRequirement_v1
from graph_scorer.c3.world_state import belief as belief_mod
from graph_scorer.c3.world_state.bindings import assemble_decision_snapshot, materialize_bindings
from graph_scorer.c3.world_state.perception_router import SemanticPerceptionRouter
from graph_scorer.c3.world_state.route_ledger import RobotLocalRouteLedger
from graph_scorer.c3.world_state.semantic_reducer import SemanticQueryRuntimeStateReducer
from graph_scorer.c3.world_state.team_memory import TeamDeliveredRouteMemoryBuilder
from graph_scorer.c3.world_state.types import (
    GlobalSemanticTrack,
    QUERY_RUNTIME_STATUSES,
    RoomHypothesis,
    SemanticBeliefSnapshot,
    StairPortalHypothesis,
    TrackQueryAssociation,
)


def build_semantic_belief(
    revision: int,
    tracks: Sequence[GlobalSemanticTrack],
    associations: Sequence[TrackQueryAssociation],
    room_hypotheses: Sequence[RoomHypothesis],
    requirement: PerceptionRequirement_v1,
    reducer: SemanticQueryRuntimeStateReducer,
    stair_portals: Sequence[StairPortalHypothesis] = (),
) -> SemanticBeliefSnapshot:
    """Fuse delivered semantic evidence into a snapshot with canonical id."""
    body = {
        "revision": int(revision),
        "tracks": [t.canonical() for t in tracks],
        "associations": [a.canonical() for a in associations],
        "room_hypotheses": [r.canonical() for r in room_hypotheses],
        "stair_portals": [p.canonical() for p in stair_portals],
        "query_definition_set_sha256": canonical_sha256(
            [q.canonical() for q in requirement.semantic_queries]
        ),
        "query_runtime_state_sha256": reducer.state.state_sha256(),
    }
    return SemanticBeliefSnapshot(
        semantic_belief_id=tagged_sha256("semantic_belief_snapshot", body),
        revision=int(revision),
        tracks=tuple(tracks),
        associations=tuple(associations),
        room_hypotheses=tuple(room_hypotheses),
        stair_portals=tuple(stair_portals),
        query_definition_set_sha256=canonical_sha256(
            [q.canonical() for q in requirement.semantic_queries]
        ),
        query_runtime_state_sha256=reducer.state.state_sha256(),
    )


class WorldStateAssembler:
    """Runs one decision boundary over delivered evidence."""

    def __init__(
        self,
        router: Optional[SemanticPerceptionRouter] = None,
        w_recent: int = 32, adaptive_history: bool = False,
        history_budget_min: int = 8, history_budget_max: Optional[int] = None,
    ) -> None:
        self.reducer = SemanticQueryRuntimeStateReducer()
        self.router = router or SemanticPerceptionRouter()
        self.memory_builder = TeamDeliveredRouteMemoryBuilder(
            w_recent=w_recent, adaptive_history=adaptive_history,
            history_budget_min=history_budget_min,
            history_budget_max=history_budget_max)
        self.ledgers: Dict[str, RobotLocalRouteLedger] = {}
        self.prior_lineage: Dict[str, Dict[str, Any]] = {}

    def ledger_for(self, robot_id: str) -> RobotLocalRouteLedger:
        if robot_id not in self.ledgers:
            self.ledgers[robot_id] = RobotLocalRouteLedger(robot_id)
        return self.ledgers[robot_id]

    def snapshot_policy_state(self) -> Dict[str, Any]:
        """Return every mutable world-state policy-side state as canonical data.

        This is deliberately narrower than a simulator snapshot: physics,
        controller and transport-worker state remain caller-owned hooks.
        """
        ledgers = {}
        for robot_id, ledger in sorted(self.ledgers.items()):
            ledgers[robot_id] = {
                "rows": deepcopy(ledger.rows),
                "polylines": {
                    ref: [list(point) for point in polyline]
                    for ref, polyline in sorted(ledger._polyline_store.items())
                },
                "manifest": ledger.manifest(),
            }
        reducer = self.reducer.state
        body = {
            "schema_version": "c3_decision_cycle_policy_state_v1",
            "frontier_lineage": deepcopy(self.prior_lineage),
            "route": {
                "memory_builder": {
                    "w_recent": self.memory_builder.w_recent,
                    "adaptive_history": self.memory_builder.adaptive_history,
                    "history_budget_min": self.memory_builder.history_budget_min,
                    "history_budget_max": self.memory_builder.history_budget_max,
                    "route_runtime_contract_sha256": (
                        self.memory_builder.route_runtime_contract_sha256
                    ),
                },
                "ledgers": ledgers,
            },
            "semantic": {
                "query_status": dict(sorted(reducer.query_status.items())),
                "blocked_reason": dict(sorted(reducer.blocked_reason.items())),
                "requires_open_vocab": dict(
                    sorted(reducer.requires_open_vocab.items())
                ),
                "current_query_ids": list(reducer.current_query_ids),
                "query_set_generation": reducer.query_set_generation,
                "search_epoch": reducer.search_epoch,
                "perception_route_generation": (
                    reducer.perception_route_generation
                ),
                "yoloe_calls_since_done_boundary": (
                    reducer.yoloe_calls_since_done_boundary
                ),
                "done_admitted_boundaries": dict(
                    sorted(reducer.done_admitted_boundaries.items())
                ),
                "decision_boundary": reducer.decision_boundary,
            },
            "router": {
                "manifest_sha256": self.router.manifest_sha,
                "router_config_sha256": self.router.router_config_sha,
                "drop_log": deepcopy(self.router.drop_log),
                "l2_dispatches": deepcopy(self.router.l2_dispatches),
                "yoloe_dispatches": deepcopy(self.router.yoloe_dispatches),
            },
        }
        body["state_sha256"] = canonical_sha256(body)
        return body

    def restore_policy_state(self, snapshot: Dict[str, Any]) -> None:
        """Validate then atomically replace state from ``snapshot_policy_state``."""
        if not isinstance(snapshot, dict):
            raise ValueError("decision cycle policy snapshot must be a mapping")
        body = deepcopy(snapshot)
        supplied_sha = body.pop("state_sha256", None)
        if body.get("schema_version") != "c3_decision_cycle_policy_state_v1":
            raise ValueError("decision cycle policy snapshot schema mismatch")
        if supplied_sha != canonical_sha256(body):
            raise ValueError("decision cycle policy snapshot SHA mismatch")
        frontier = body.get("frontier_lineage")
        route = body.get("route")
        semantic = body.get("semantic")
        router = body.get("router")
        if not all(
            isinstance(value, dict)
            for value in (frontier, route, semantic, router)
        ):
            raise ValueError("decision cycle policy snapshot sections are malformed")

        builder = route.get("memory_builder")
        raw_ledgers = route.get("ledgers")
        if not isinstance(builder, dict) or not isinstance(raw_ledgers, dict):
            raise ValueError("decision cycle route snapshot is malformed")
        w_recent = int(builder.get("w_recent", 0))
        contract_sha = builder.get("route_runtime_contract_sha256")
        if w_recent <= 0 or not isinstance(contract_sha, str) or not contract_sha:
            raise ValueError("decision cycle route builder snapshot is invalid")
        rebuilt_ledgers: Dict[str, RobotLocalRouteLedger] = {}
        for robot_id, raw_ledger in sorted(raw_ledgers.items()):
            if not isinstance(robot_id, str) or not isinstance(raw_ledger, dict):
                raise ValueError("decision cycle ledger snapshot is malformed")
            rows = raw_ledger.get("rows")
            polylines = raw_ledger.get("polylines")
            if not isinstance(rows, list) or not isinstance(polylines, dict):
                raise ValueError("decision cycle ledger rows/polylines are malformed")
            ledger = RobotLocalRouteLedger(robot_id)
            for ref, polyline in sorted(polylines.items()):
                if not isinstance(ref, str) or not isinstance(polyline, list):
                    raise ValueError("decision cycle polyline snapshot is malformed")
                ledger.register_polyline(
                    ref,
                    [(float(point[0]), float(point[1])) for point in polyline],
                )
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("decision cycle route row is malformed")
                ledger.append(deepcopy(row))
            if raw_ledger.get("manifest") != ledger.manifest():
                raise ValueError("decision cycle route manifest mismatch")
            rebuilt_ledgers[robot_id] = ledger

        query_status = semantic.get("query_status")
        blocked_reason = semantic.get("blocked_reason")
        requires_open_vocab = semantic.get("requires_open_vocab")
        current_query_ids = semantic.get("current_query_ids")
        done_boundaries = semantic.get("done_admitted_boundaries")
        if not all(
            isinstance(value, dict)
            for value in (
                query_status,
                blocked_reason,
                requires_open_vocab,
                done_boundaries,
            )
        ) or not isinstance(current_query_ids, list):
            raise ValueError("decision cycle semantic snapshot is malformed")
        if any(status not in QUERY_RUNTIME_STATUSES for status in query_status.values()):
            raise ValueError("decision cycle semantic status is invalid")
        rebuilt_reducer = SemanticQueryRuntimeStateReducer()
        state = rebuilt_reducer.state
        state.query_status = {str(key): str(value) for key, value in query_status.items()}
        state.blocked_reason = {
            str(key): str(value) for key, value in blocked_reason.items()
        }
        state.requires_open_vocab = {
            str(key): bool(value) for key, value in requires_open_vocab.items()
        }
        state.current_query_ids = tuple(str(value) for value in current_query_ids)
        for field_name in (
            "query_set_generation",
            "search_epoch",
            "perception_route_generation",
            "yoloe_calls_since_done_boundary",
            "decision_boundary",
        ):
            value = int(semantic.get(field_name, -1))
            if value < 0:
                raise ValueError("decision cycle semantic generation is invalid")
            setattr(state, field_name, value)
        state.done_admitted_boundaries = {
            str(key): int(value) for key, value in done_boundaries.items()
        }

        if (
            router.get("manifest_sha256") != self.router.manifest_sha
            or router.get("router_config_sha256") != self.router.router_config_sha
        ):
            raise ValueError("decision cycle router contract mismatch")
        for field_name in ("drop_log", "l2_dispatches", "yoloe_dispatches"):
            if not isinstance(router.get(field_name), list):
                raise ValueError("decision cycle router log is malformed")

        # Every section above is validated/rebuilt before mutating self.
        self.prior_lineage = deepcopy(frontier)
        self.memory_builder = TeamDeliveredRouteMemoryBuilder(
            w_recent=w_recent,
            adaptive_history=bool(builder.get("adaptive_history", False)),
            history_budget_min=int(builder.get("history_budget_min", 8)),
            history_budget_max=int(builder.get("history_budget_max", w_recent)),
            route_runtime_contract_sha256=contract_sha,
        )
        self.ledgers = rebuilt_ledgers
        self.reducer = rebuilt_reducer
        self.router.drop_log = deepcopy(router["drop_log"])
        self.router.l2_dispatches = deepcopy(router["l2_dispatches"])
        self.router.yoloe_dispatches = deepcopy(router["yoloe_dispatches"])

    def run(
        self,
        information_cutoff: float,
        grid: np.ndarray,
        resolution_m: float,
        origin_xy: Tuple[float, float],
        map_revision: int,
        robot_rows: Sequence[Tuple[str, str, float, float, float, bool]],
        mission: MissionTask,
        requirement: PerceptionRequirement_v1,
        capability_route_ready: Dict[str, bool],
        delivered_watermarks: Dict[str, int],
        tracks: Sequence[GlobalSemanticTrack] = (),
        associations: Sequence[TrackQueryAssociation] = (),
        room_hypotheses: Sequence[RoomHypothesis] = (),
        stair_portals: Sequence[StairPortalHypothesis] = (),
        frontier_floor: int = 0,
        frontier_min_cluster_size: int = 8,
        semantic_revision: int = 0,
        frames: Optional[Dict[str, str]] = None,
        static_hints: Sequence[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Execute the full boundary; returns every frozen artifact."""
        # 1) materialize policy-visible geometry/state.
        map_evidence = belief_mod.materialize_map_evidence(
            grid, resolution_m, origin_xy, map_revision
        )
        robot_snapshot = belief_mod.materialize_robot_state(robot_rows)
        patches, frontier_digest = belief_mod.extract_frontier_patches(
            map_evidence, prior_lineage=self.prior_lineage,
            min_cluster_size=max(1, int(frontier_min_cluster_size)),
            floor=int(frontier_floor),
        )
        self.prior_lineage = {
            p.lineage_id: {
                "lineage_id": p.lineage_id,
                "centroid_xy": p.centroid_xy,
                "cell_count": p.cell_count,
                "revision_born": p.revision_born,
                "floor": p.floor,
            }
            for p in patches
        }

        # 2) semantic reducer at the boundary.
        self.reducer.advance_boundary()
        self.reducer.adopt_query_set(requirement, capability_route_ready)

        # 3) semantic belief snapshot.
        belief = build_semantic_belief(
            semantic_revision,
            tracks,
            associations,
            room_hypotheses,
            requirement,
            self.reducer,
            stair_portals=stair_portals,
        )

        # 4) perception routing (L2 always-on + conditional YOLOE).
        alive = [r[0] for r in robot_rows if r[5]]
        roster = {r[0]: r[1] for r in robot_rows}
        dispatch = self.router.schedule(
            alive, requirement, self.reducer, int(information_cutoff), frames,
            roster=roster,
        )

        # 5) route memory from delivered rows only.
        route_memory = self.memory_builder.build(
            information_cutoff=information_cutoff,
            route_memory_revision=int(information_cutoff),
            ledgers=list(self.ledgers.values()),
            delivered_watermarks=delivered_watermarks,
            map_evidence_id=map_evidence.map_evidence_id,
            robot_state_snapshot_id=robot_snapshot.snapshot_id,
        )

        # 6) bindings + decision snapshot.
        pre_snapshot_id = ""
        bindings, binding_digest = materialize_bindings(
            mission,
            requirement,
            self.reducer,
            patches,
            belief,
            pre_snapshot_id,
            static_hints=static_hints,
        )
        snapshot = assemble_decision_snapshot(
            information_cutoff=information_cutoff,
            map_evidence=map_evidence,
            robot_snapshot=robot_snapshot,
            belief=belief,
            reducer=self.reducer,
            route_memory_id=route_memory["route_memory_id"],
            frontier_set_digest=frontier_digest,
            binding_set_digest=binding_digest,
        )
        # Binding identity excludes the snapshot id to avoid a hash cycle, but
        # every executable binding must still carry the exact snapshot it was
        # admitted under.  Frozen dataclasses require a second materialization
        # pass after the snapshot digest is known.
        bindings = tuple(
            replace(binding, decision_snapshot_id=snapshot.decision_snapshot_id)
            for binding in bindings
        )

        return {
            "mission": mission,
            "decision_snapshot": snapshot,
            "map_evidence": map_evidence,
            "robot_snapshot": robot_snapshot,
            "semantic_belief": belief,
            "frontier_patches": patches,
            "frontier_set_digest": frontier_digest,
            "bindings": bindings,
            "binding_set_digest": binding_digest,
            "route_memory": route_memory,
            "dispatch": dispatch,
            "object_semantics_enabled": self.reducer.object_semantics_enabled(),
        }
