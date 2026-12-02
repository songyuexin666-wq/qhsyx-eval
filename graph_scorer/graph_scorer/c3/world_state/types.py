"""Frozen value objects for observed world state.

Policy-visible objects only.  Hidden truth (occupancy/navmesh/GT semantics)
must never enter these structures; the ACL lives in belief materialization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

QUERY_RUNTIME_STATUSES: Tuple[str, ...] = (
    "ACTIVE",
    "DONE",
    "CANCELLED",
    "FAILED",
    "BLOCKED",
)
TERMINAL_STATUSES = frozenset({"DONE", "CANCELLED", "FAILED"})

ROUTE_STATUSES: Tuple[str, ...] = ("NOT_ELIGIBLE", "BLOCKED", "READY")
TRACK_STATUSES: Tuple[str, ...] = (
    "NONE",
    "TENTATIVE",
    "CONFIRMED",
    "LOST",
    "SUPERSEDED",
    "ATTACHED",
)


@dataclass(frozen=True)
class MapEvidence:
    """Frozen fused occupancy at an observation cutoff (policy-visible)."""

    grid: Any  # np.ndarray int8: -1 unknown, 0 free, 1 occupied
    resolution_m: float
    origin_xy: Tuple[float, float]
    revision: int
    map_evidence_id: str = ""

    def canonical_meta(self) -> Dict[str, Any]:
        # Grid bytes are hashed by belief.materialize; meta carries no grid.
        return {
            "resolution_m": self.resolution_m,
            "origin_xy": list(self.origin_xy),
            "revision": self.revision,
        }


@dataclass(frozen=True)
class PolicyRobotStateSnapshot:
    """Public telemetry of all robots at the cutoff (delivered only)."""

    robots: Tuple[Tuple[str, str, float, float, float, bool], ...]
    # each row: (robot_id, embodiment, x, y, battery_pct, alive)
    alive_roster_digest: str = ""
    snapshot_id: str = ""

    def canonical(self) -> Dict[str, Any]:
        return {"robots": [list(row) for row in self.robots]}


@dataclass(frozen=True)
class FrontierPatch:
    """One robot-neutral frontier patch of the COMPLETE set (not top-k)."""

    patch_id: str
    lineage_id: str
    centroid_xy: Tuple[float, float]
    cell_count: int
    pocket_cell_count: int
    floor: int = 0
    status: str = "open"  # open | resolved | lost
    revision_born: int = 0
    # Complete observed boundary, in (column, row) order. The centroid is a
    # graph summary, not the only location from which this patch can be seen.
    cells_xy: Tuple[Tuple[int, int], ...] = ()

    def canonical(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "lineage_id": self.lineage_id,
            "centroid_xy": list(self.centroid_xy),
            "cell_count": self.cell_count,
            "pocket_cell_count": self.pocket_cell_count,
            "floor": self.floor,
            "status": self.status,
            "revision_born": self.revision_born,
            "cells_xy": [list(cell) for cell in self.cells_xy],
        }


@dataclass(frozen=True)
class GlobalSemanticTrack:
    """Cross-frame deduplicated instance track (physical identity)."""

    global_track_id: str
    track_version: int
    canonical_label: str
    pose_xy: Tuple[float, float]
    confidence: float
    status: str  # TENTATIVE | CONFIRMED | LOST | SUPERSEDED | ATTACHED
    first_capture_time: float
    last_capture_time: float
    evidence_refs: Tuple[str, ...]
    observer_ids: Tuple[str, ...]

    def canonical(self) -> Dict[str, Any]:
        return {
            "global_track_id": self.global_track_id,
            "track_version": self.track_version,
            "canonical_label": self.canonical_label,
            "pose_xy": list(self.pose_xy),
            "confidence": self.confidence,
            "status": self.status,
            "first_capture_time": self.first_capture_time,
            "last_capture_time": self.last_capture_time,
            "evidence_refs": list(self.evidence_refs),
            "observer_ids": list(self.observer_ids),
        }


@dataclass(frozen=True)
class TrackQueryAssociation:
    """Association between a physical track and the CURRENT query identity."""

    query_id: str
    query_set_generation: int
    search_epoch: int
    perception_route_generation: int
    query_prompt_sha256: str
    global_track_id: str
    association_status: str  # TENTATIVE | CONFIRMED | SUPERSEDED

    def canonical(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_set_generation": self.query_set_generation,
            "search_epoch": self.search_epoch,
            "perception_route_generation": self.perception_route_generation,
            "query_prompt_sha256": self.query_prompt_sha256,
            "global_track_id": self.global_track_id,
            "association_status": self.association_status,
        }


@dataclass(frozen=True)
class RoomHypothesis:
    """Belief-derived room instance (never single-frame segmentation truth)."""

    room_hypothesis_id: str
    version: int
    interior_centroid_xy: Tuple[float, float]
    interior_cell_count: int
    entered: bool
    entry_evidence_sha: Optional[str]
    belief_accessible: bool = False
    accessibility_evidence_sha: Optional[str] = None
    evidence_source: str = "delivered_belief"

    def canonical(self) -> Dict[str, Any]:
        return {
            "room_hypothesis_id": self.room_hypothesis_id,
            "version": self.version,
            "interior_centroid_xy": list(self.interior_centroid_xy),
            "interior_cell_count": self.interior_cell_count,
            "entered": self.entered,
            "entry_evidence_sha": self.entry_evidence_sha,
            "belief_accessible": self.belief_accessible,
            "accessibility_evidence_sha": self.accessibility_evidence_sha,
            "evidence_source": self.evidence_source,
        }


@dataclass(frozen=True)
class StairPortalHypothesis:
    """One delivered, direction-specific stair portal available to policy.

    A ``.house`` annotation by itself is not enough.  The policy may see this
    value only after the stair geometry and at least one embodiment traversal
    have been verified and bound to ``evidence_sha256``.  ``entry_xyz`` and
    ``exit_xyz`` use Habitat's y-up world frame.
    """

    portal_id: str
    entry_xyz: Tuple[float, float, float]
    exit_xyz: Tuple[float, float, float]
    entry_floor: int
    exit_floor: int
    step_count: int
    riser_height_m: float
    traversal_verified_by_embodiment: Tuple[str, ...]
    evidence_sha256: str
    geometry_verified: bool = True
    discovered: bool = True
    evidence_source: str = "delivered_belief"

    def __post_init__(self) -> None:
        if not self.portal_id:
            raise ValueError("stair portal_id must be non-empty")
        if len(self.entry_xyz) != 3 or len(self.exit_xyz) != 3:
            raise ValueError("stair portal entry/exit must be 3-vectors")
        if self.entry_floor == self.exit_floor:
            raise ValueError("stair portal must connect different floors")
        if self.step_count < 1 or self.riser_height_m <= 0.0:
            raise ValueError("stair portal step geometry is invalid")
        if not self.traversal_verified_by_embodiment:
            raise ValueError("stair portal needs verified embodiment traversal")
        if len(self.evidence_sha256) != 64:
            raise ValueError("stair portal evidence_sha256 is invalid")
        if self.evidence_source != "delivered_belief":
            raise ValueError("stair portal must come from delivered belief")

    @property
    def entry_xy(self) -> Tuple[float, float]:
        return (float(self.entry_xyz[0]), float(self.entry_xyz[2]))

    def canonical(self) -> Dict[str, Any]:
        return {
            "portal_id": self.portal_id,
            "entry_xyz": list(self.entry_xyz),
            "exit_xyz": list(self.exit_xyz),
            "entry_floor": self.entry_floor,
            "exit_floor": self.exit_floor,
            "step_count": self.step_count,
            "riser_height_m": self.riser_height_m,
            "traversal_verified_by_embodiment": list(
                sorted(self.traversal_verified_by_embodiment)
            ),
            "evidence_sha256": self.evidence_sha256,
            "geometry_verified": self.geometry_verified,
            "discovered": self.discovered,
            "evidence_source": self.evidence_source,
        }


@dataclass(frozen=True)
class SemanticBeliefSnapshot:
    """Delivered semantic evidence fused at the cutoff."""

    semantic_belief_id: str
    revision: int
    tracks: Tuple[GlobalSemanticTrack, ...]
    associations: Tuple[TrackQueryAssociation, ...]
    room_hypotheses: Tuple[RoomHypothesis, ...]
    query_definition_set_sha256: str
    query_runtime_state_sha256: str
    stair_portals: Tuple[StairPortalHypothesis, ...] = ()

    def canonical(self) -> Dict[str, Any]:
        return {
            "revision": self.revision,
            "tracks": [t.canonical() for t in self.tracks],
            "associations": [a.canonical() for a in self.associations],
            "room_hypotheses": [r.canonical() for r in self.room_hypotheses],
            "stair_portals": [p.canonical() for p in self.stair_portals],
            "query_definition_set_sha256": self.query_definition_set_sha256,
            "query_runtime_state_sha256": self.query_runtime_state_sha256,
        }


@dataclass(frozen=True)
class StaticGoalRefV3:
    """A confirmed, belief-derived static goal (track or room entry)."""

    source_kind: str  # fused_belief | mission_prior
    provider_kind: str  # semantic_track | room_hypothesis | static_hint
    ref_id: str
    ref_version: int
    goal_pose_xy: Tuple[float, float]
    evidence_sha: str

    def canonical(self) -> Dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "provider_kind": self.provider_kind,
            "ref_id": self.ref_id,
            "ref_version": self.ref_version,
            "goal_pose_xy": list(self.goal_pose_xy),
            "evidence_sha": self.evidence_sha,
        }


@dataclass(frozen=True)
class SpatialBindingV3:
    """Task/query x goal binding handed to planning for action generation."""

    binding_id: str
    kind: str  # semantic_search_patch | static_goal | room_entry | explore_patch
    source_task_id: Optional[str]
    query_id: Optional[str]
    patch_id: Optional[str]
    static_goal_ref: Optional[StaticGoalRefV3]
    conflict_key: str
    decision_snapshot_id: str
    stair_portal_ref: Optional[StairPortalHypothesis] = None

    def canonical(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "source_task_id": self.source_task_id,
            "query_id": self.query_id,
            "patch_id": self.patch_id,
            "static_goal_ref": self.static_goal_ref.canonical()
            if self.static_goal_ref
            else None,
            "stair_portal_ref": self.stair_portal_ref.canonical()
            if self.stair_portal_ref
            else None,
            "conflict_key": self.conflict_key,
        }


@dataclass(frozen=True)
class ObservedWorldState:
    """One decision boundary identity binding every policy-visible input."""

    decision_snapshot_id: str
    information_cutoff: float
    map_evidence_id: str
    map_revision: int
    semantic_belief_id: str
    semantic_revision: int
    policy_robot_state_snapshot_id: str
    alive_roster_digest: str
    route_memory_id: str
    query_set_generation: int
    search_epoch: int
    perception_route_generation: int
    frontier_set_digest: str
    binding_set_digest: str

    def canonical(self) -> Dict[str, Any]:
        return {
            "information_cutoff": self.information_cutoff,
            "map_evidence_id": self.map_evidence_id,
            "map_revision": self.map_revision,
            "semantic_belief_id": self.semantic_belief_id,
            "semantic_revision": self.semantic_revision,
            "policy_robot_state_snapshot_id": self.policy_robot_state_snapshot_id,
            "alive_roster_digest": self.alive_roster_digest,
            "route_memory_id": self.route_memory_id,
            "query_set_generation": self.query_set_generation,
            "search_epoch": self.search_epoch,
            "perception_route_generation": self.perception_route_generation,
            "frontier_set_digest": self.frontier_set_digest,
            "binding_set_digest": self.binding_set_digest,
        }
