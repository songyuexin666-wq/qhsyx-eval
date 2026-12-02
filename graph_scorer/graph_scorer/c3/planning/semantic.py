from __future__ import annotations
from typing import Tuple
from .contracts import (
    BindingKind, GlobalSemanticTrack, QueryStatus, RouteStatus,
    SpatialBindingV3, TrackStatus, RobotCapability
)
from .capability import check_capability

def check_semantic_gate(robot: RobotCapability, binding: SpatialBindingV3) -> Tuple[bool, str]:
    q = binding.semantic_query
    track = binding.semantic_track

    if q is None and track is None:
        return check_capability(robot, binding)

    if q is not None:
        if q.status != QueryStatus.ACTIVE and binding.kind != BindingKind.SEMANTIC_TRACK:
            return False, "query_not_active"
        if q.requires_open_vocab:
            if not q.object_semantics_enabled:
                return False, "object_semantics_disabled"
            if q.route_status != RouteStatus.READY:
                return False, "semantic_route_not_ready"

    if binding.kind == BindingKind.SEMANTIC_TRACK:
        if track is None:
            return False, "missing_track"
        if track.status != TrackStatus.CONFIRMED:
            return False, f"track_not_confirmed:{track.status.value}"

    ok, reason = check_capability(robot, binding)
    if not ok:
        return ok, reason

    # locate/verify can be perception-only; pick/place need the grasp chain in
    # addition to the concrete skill-profile gate enforced by capability.py.
    if q is not None and q.operation in {"pick", "grasp", "place"}:
        if not robot.supports_dual_arm_grasp:
            return False, "operation_requires_dual_arm_grasp"

    return True, "ok"

def completion_authorized(
    operation: str,
    track: GlobalSemanticTrack | None,
    execution_receipt_success: bool,
) -> bool:
    if track is None or track.status != TrackStatus.CONFIRMED:
        return False
    if operation in {"locate", "identify", "verify", "inspect"}:
        return True
    if operation in {"press", "pick", "grasp", "place", "open", "close"}:
        return bool(execution_receipt_success)
    return False
