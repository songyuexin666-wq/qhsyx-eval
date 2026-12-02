from __future__ import annotations
from dataclasses import replace
from typing import Iterable, Optional, Tuple
from .contracts import (
    BindingKind, CorridorReservation, RequestArm, RouteFacts, SpatialBindingV3
)

def check_route_gate(
    binding: SpatialBindingV3,
    reservations: Iterable[CorridorReservation],
    route_override: Optional[RouteFacts] = None,
) -> Tuple[bool, str]:
    r = route_override if route_override is not None else binding.route
    if not r.delivered:
        return False, "route_not_delivered_to_policy"
    if r.clearance_m < r.required_clearance_m:
        return False, "clearance_insufficient"
    if not r.discovered_portal:
        return False, "portal_not_discovered"
    if r.quarantine:
        return False, "route_quarantined"

    if r.corridor_id:
        for res in reservations:
            if res.corridor_id != r.corridor_id:
                continue
            # confirmed one-lane opposite direction conflict
            if r.direction and res.direction and r.direction != res.direction:
                return False, "corridor_opposite_direction_conflict"

    return True, "ok"

def route_soft_features(binding: SpatialBindingV3) -> dict:
    r = binding.route
    return {
        "repeat_ratio": float(r.repeat_ratio),
        "backtrack_ratio": float(r.backtrack_ratio),
        "progress_per_meter": float(r.progress_per_meter),
        "stalled": float(bool(r.stalled)),
        "deadlock_cycle": float(bool(r.deadlock_cycle)),
    }

def make_recovery_binding(
    *,
    robot_id: str,
    safe_pose_id: str,
    route: RouteFacts,
    reason: str,
) -> SpatialBindingV3:
    return SpatialBindingV3(
        binding_id=f"recovery:{robot_id}:{safe_pose_id}:{reason}",
        kind=BindingKind.RECOVERY,
        target_id=safe_pose_id,
        conflict_key=f"recovery:{robot_id}",
        request_arm=RequestArm.ASSIGN_STATIC,
        route=route,
        required_role="executor",
    )
