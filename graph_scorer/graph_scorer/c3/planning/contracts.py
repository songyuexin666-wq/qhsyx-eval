from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

OUTCOME_DIM = 8

class RequestArm(str, Enum):
    ASSIGN_FRONTIER = "ASSIGN_FRONTIER"
    ASSIGN_STATIC = "ASSIGN_STATIC"
    KEEP = "KEEP"
    HOLD = "HOLD"
    PRESS = "PRESS"
    PICK = "PICK"
    PLACE = "PLACE"
    OPEN = "OPEN"
    CLOSE = "CLOSE"
    TRAVERSE_STAIR = "TRAVERSE_STAIR"


# The order is a serialized neural feature contract.  New controls are
# appended so the four legacy channels keep their historical indices.
REQUEST_ARM_ORDER: Tuple[RequestArm, ...] = (
    RequestArm.ASSIGN_FRONTIER,
    RequestArm.ASSIGN_STATIC,
    RequestArm.KEEP,
    RequestArm.HOLD,
    RequestArm.PRESS,
    RequestArm.PICK,
    RequestArm.PLACE,
    RequestArm.OPEN,
    RequestArm.CLOSE,
)
REQUEST_ARM_INDEX: Mapping[RequestArm, int] = {
    arm: index for index, arm in enumerate(REQUEST_ARM_ORDER)
}
# Keep graph schema v3 and existing warm-start checkpoints compatible.  Stair
# traversal has its own executable arm, while its neural control-mode channel
# reuses the legacy static-dispatch feature; the portal target token and route
# facts carry the stair-specific information.
REQUEST_ARM_FEATURE_ALIAS: Mapping[RequestArm, RequestArm] = {
    RequestArm.TRAVERSE_STAIR: RequestArm.ASSIGN_STATIC,
}


def request_arm_feature_index(arm: RequestArm) -> int:
    return REQUEST_ARM_INDEX[REQUEST_ARM_FEATURE_ALIAS.get(arm, arm)]
STATUS_REQUEST_ARMS: FrozenSet[RequestArm] = frozenset(
    {RequestArm.KEEP, RequestArm.HOLD}
)
INTERACTION_REQUEST_ARMS: FrozenSet[RequestArm] = frozenset(
    {
        RequestArm.PRESS,
        RequestArm.PICK,
        RequestArm.PLACE,
        RequestArm.OPEN,
        RequestArm.CLOSE,
    }
)
DISPATCH_REQUEST_ARMS: FrozenSet[RequestArm] = frozenset(
    {
        RequestArm.ASSIGN_FRONTIER,
        RequestArm.ASSIGN_STATIC,
        RequestArm.TRAVERSE_STAIR,
        *INTERACTION_REQUEST_ARMS,
    }
)
SKILL_NAME_BY_REQUEST_ARM: Mapping[RequestArm, str] = {
    RequestArm.PRESS: "button_press",
    RequestArm.PICK: "pick",
    RequestArm.PLACE: "place",
    RequestArm.OPEN: "open_door",
    RequestArm.CLOSE: "close_door",
    RequestArm.TRAVERSE_STAIR: "stair_walk",
}

class BindingKind(str, Enum):
    FRONTIER = "FRONTIER"
    STATIC = "STATIC"
    RECOVERY = "RECOVERY"
    ROOM = "ROOM"
    SEMANTIC_TRACK = "SEMANTIC_TRACK"
    PORTAL = "PORTAL"

class QueryStatus(str, Enum):
    ACTIVE = "ACTIVE"
    TERMINAL = "TERMINAL"
    BLOCKED = "BLOCKED"

class RouteStatus(str, Enum):
    READY = "READY"
    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"

class TrackStatus(str, Enum):
    ABSENT = "ABSENT"
    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    LOST = "LOST"
    STALE = "STALE"
    SUPERSEDED = "SUPERSEDED"

@dataclass(frozen=True)
class RobotCapability:
    robot_id: str
    alive: bool = True
    supports_l2_structure: bool = True
    supports_open_vocab_instance: bool = False
    supports_dual_arm_grasp: bool = False
    manip_reach: float = 0.0
    skill_profile: FrozenSet[str] = frozenset()
    roles: FrozenSet[str] = frozenset({"executor"})
    # Continuous, policy-visible robot manifest.  Embodiment is retained as
    # provider-routing metadata; learned code consumes the capability/sensor
    # vectors and must not use the string as a shortcut.
    embodiment: str = ""
    continuous_capability: Tuple[float, ...] = ()
    sensor_profile: Tuple[float, ...] = ()
    pose_xy: Tuple[float, float] = (0.0, 0.0)
    battery_pct: float = 0.0

@dataclass(frozen=True)
class SemanticQueryState:
    query_id: str
    status: QueryStatus
    requires_open_vocab: bool
    object_semantics_enabled: bool
    route_status: RouteStatus
    operation: str = "locate"
    # Compiler-owned task/predicate identities are execution metadata.  They
    # are not neural features, but the formal Habitat side must carry them all
    # the way to the physical-effect receipt so completion cannot be credited
    # to a different TaskIR subtask or to a weaker predicate.
    source_task_id: str = ""
    completion_predicate_id: str = ""
    query_generation: int = 0
    search_epoch: int = 0

@dataclass(frozen=True)
class GlobalSemanticTrack:
    track_id: str
    version: int
    status: TrackStatus
    semantic_label: str
    evidence_sha256: str = ""

@dataclass(frozen=True)
class RouteFacts:
    route_id: str
    clearance_m: float
    required_clearance_m: float
    discovered_portal: bool = True
    quarantine: bool = False
    corridor_id: Optional[str] = None
    direction: int = 0
    repeat_ratio: float = 0.0
    backtrack_ratio: float = 0.0
    progress_per_meter: float = 1.0
    stalled: bool = False
    deadlock_cycle: bool = False
    delivered: bool = True
    # Belief-derived geodesic length for this exact robot/binding pair.  It is
    # soft scoring evidence only; reachability is still decided by the hard
    # delivered/clearance/portal/quarantine gates above.
    distance_m: float = 0.0
    # The executable route is frozen at the same decision boundary as the
    # scoring facts.  ``route_sha256`` binds the exact delivered map revision,
    # A* cells, world waypoints, floor/portal lineage and horizon contract used
    # by both Habitat and the real-robot executor.
    planner: str = ""
    route_sha256: str = ""
    map_evidence_id: str = ""
    map_revision: int = -1
    floor_id: int = 0
    portal_lineage: Tuple[str, ...] = ()
    path_cells: Tuple[Tuple[int, int], ...] = ()
    world_waypoints_xy: Tuple[Tuple[float, float], ...] = ()
    max_horizon_steps: int = 0
    horizon_contract_sha256: str = ""
    # Identity of the delivered frontier extraction that produced this route.
    # A route from an older frontier generation must never be dispatched after
    # the map has been refreshed.
    frontier_generation: int = 0


@dataclass(frozen=True)
class RobotBindingRoute:
    """One policy-visible route for one robot/binding pair.

    A binding-global route is not physically meaningful for heterogeneous
    embodiments.  Production snapshots therefore carry a complete table of
    these rows; the legacy ``SpatialBindingV3.route`` field remains only for
    old probe/checkpoint compatibility.
    """

    robot_id: str
    binding_id: str
    route: RouteFacts


@dataclass(frozen=True)
class StairPortalSpec:
    """Execution-relevant, evidence-bound stair portal facts."""

    portal_id: str
    entry_xyz: Tuple[float, float, float]
    exit_xyz: Tuple[float, float, float]
    entry_floor: int
    exit_floor: int
    step_count: int
    riser_height_m: float
    traversal_verified_by_embodiment: Tuple[str, ...]
    evidence_sha256: str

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
            raise ValueError("stair portal has no verified embodiment")
        if len(self.evidence_sha256) != 64:
            raise ValueError("stair portal evidence SHA-256 is invalid")

@dataclass(frozen=True)
class SpatialBindingV3:
    binding_id: str
    kind: BindingKind
    target_id: str
    conflict_key: str
    request_arm: RequestArm
    route: RouteFacts
    required_role: str = "executor"
    requires_open_vocab: bool = False
    requires_dual_arm_grasp: bool = False
    min_manip_reach: float = 0.0
    semantic_query: Optional[SemanticQueryState] = None
    semantic_track: Optional[GlobalSemanticTrack] = None
    expected_lease_version: Optional[int] = None
    precedence_ready: bool = True
    hard_ready: bool = True
    coalition_required: bool = False
    source_task_id: str = ""
    completion_predicate_id: str = ""
    stair_portal: Optional[StairPortalSpec] = None

@dataclass(frozen=True)
class AtomicAssignment:
    robot_id: str
    binding_id: str
    target_id: str
    request_arm: RequestArm
    role: str = "executor"

@dataclass(frozen=True)
class PlanControl:
    """Complete per-robot control semantics for one :class:`PlanAction`.

    ``members`` remains the set of newly dispatched task assignments.  This
    companion row closes the otherwise ambiguous residual action for every
    alive robot: an omitted robot either keeps an externally witnessed
    incumbent or explicitly holds.  A KEEP row must name the real incumbent;
    a HOLD row deliberately carries no invented binding/target.
    """

    robot_id: str
    arm: RequestArm
    binding_id: str = ""
    target_id: str = ""

    def __post_init__(self) -> None:
        if not self.robot_id:
            raise ValueError("PlanControl.robot_id must be non-empty")
        if self.arm == RequestArm.HOLD:
            if self.binding_id or self.target_id:
                raise ValueError("HOLD control must not invent a binding or target")
            return
        if self.arm == RequestArm.KEEP:
            if not self.binding_id or not self.target_id:
                raise ValueError("KEEP control requires witnessed incumbent binding and target")
            return
        if self.arm not in DISPATCH_REQUEST_ARMS:
            raise ValueError("unsupported PlanControl arm")
        if not self.binding_id or not self.target_id:
            raise ValueError("assignment control requires binding and target")

@dataclass(frozen=True)
class PlanAction:
    plan_id: str
    members: Tuple[AtomicAssignment, ...]
    conflict_keys: Tuple[str, ...]
    status_quo: bool = False
    # Exactly one row per alive robot in formal menus.  The default only keeps
    # old probe constructors readable; production/menu construction always
    # materializes the complete tuple and training fails closed when absent.
    controls: Tuple[PlanControl, ...] = ()

    def __post_init__(self) -> None:
        robot_ids = [control.robot_id for control in self.controls]
        if len(robot_ids) != len(set(robot_ids)):
            raise ValueError("PlanAction controls must contain at most one row per robot")
        if not self.controls:
            return
        controls = {control.robot_id: control for control in self.controls}
        for member in self.members:
            control = controls.get(member.robot_id)
            if control is None:
                raise ValueError("assigned robot is missing its PlanControl")
            if (
                control.arm != member.request_arm
                or control.binding_id != member.binding_id
                or control.target_id != member.target_id
            ):
                raise ValueError("assignment and PlanControl disagree")
        if self.status_quo:
            if self.members:
                raise ValueError("status quo cannot dispatch a new assignment")
            if any(control.arm not in STATUS_REQUEST_ARMS for control in self.controls):
                raise ValueError("status quo controls must be KEEP or HOLD")

@dataclass(frozen=True)
class CorridorReservation:
    corridor_id: str
    holder_plan_id: str
    direction: int
    version: int

@dataclass(frozen=True)
class PlanningSnapshot:
    snapshot_id: str
    revision: int
    robots: Tuple[RobotCapability, ...]
    bindings: Tuple[SpatialBindingV3, ...]
    robot_binding_routes: Tuple[RobotBindingRoute, ...] = ()
    route_contract_version: str = "legacy_binding_route_probe_v1"
    reservations: Tuple[CorridorReservation, ...] = ()
    semantic_belief_id: str = ""
    route_memory_id: str = ""
    topology_lineage: str = ""
    quarantine_sha256: str = ""
    delivered_route_rows: Tuple[str, ...] = ()
    # Externally witnessed controller incumbents at this exact before-state.
    # Missing alive robots are not guessed: action-space construction emits an
    # explicit HOLD.  KEEP rows must carry their real binding and target.
    incumbent_controls: Tuple[PlanControl, ...] = ()

    def route_for(self, robot_id: str, binding_id: str) -> Optional[RouteFacts]:
        for row in self.robot_binding_routes:
            if row.robot_id == robot_id and row.binding_id == binding_id:
                return row.route
        if self.route_contract_version == "legacy_binding_route_probe_v1":
            for binding in self.bindings:
                if binding.binding_id == binding_id:
                    return binding.route
        return None

@dataclass(frozen=True)
class DispatchRequest:
    robot_id: str
    arm: RequestArm
    target_id: str
    binding_id: str

@dataclass
class DispatchReceipt:
    accepted: bool
    reason: str
    snapshot_id: str
    plan_id: str
    requests: List[DispatchRequest] = field(default_factory=list)
    acquired_reservation_versions: Dict[str, int] = field(default_factory=dict)
    acquired_lease_versions: Dict[str, int] = field(default_factory=dict)
