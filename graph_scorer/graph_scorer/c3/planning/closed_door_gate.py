"""Closed-door route admission gate (C1a).

The occupancy grid cannot encode a semantic door.  This module adds an
explicit, tri-state route gate between delivered routes and the M2 reachable
channel:

    True  -> the route crosses a door that is observed closed
    False -> no crossed door is closed
    None  -> the route crosses a door whose state is not observed (unknown)

Only observed door state is used.  An unobserved door whose gate the route
crosses yields None, never a fabricated negative.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence, Tuple

from .delivered_route_facts import DeliveredOccupancyRouteFactsBuilder
from .feasibility_contract import Boundary, Fact, FactSource


CLOSED_DOOR_GATE_CONTRACT = "closed_door_route_admission_v1"
GATE_SCOPE = "route_admission"
FACT_NAME = "closed_door_clear"
# Delivered route waypoints are the map plane (x, z); the floor height is not
# part of the polyline.  A y-axis gate cannot be evaluated from this plane.
PLANE_AXES = {"x": 0, "z": 1}


def _physical(target: Mapping) -> Mapping:
    value = target.get("physical")
    return value if isinstance(value, Mapping) else {}


def _is_door(target: Mapping) -> bool:
    return target.get("kind") == "door"


def _observed(target: Mapping) -> bool:
    return target.get("observed") is True


def _opened(target: Mapping) -> bool:
    return bool(target.get("opened", False)) or bool(target.get("door_open", False))


def _crosses_gate(target: Mapping, start, end,
                  radius: float) -> Optional[bool]:
    physical = _physical(target)
    axis_name = str(physical.get("gate_axis", ""))
    span_name = str(physical.get("gate_span_axis", ""))
    if axis_name not in PLANE_AXES or span_name not in PLANE_AXES:
        return None
    axis, span_axis = PLANE_AXES[axis_name], PLANE_AXES[span_name]
    try:
        coordinate = float(physical["gate_coordinate"])
        low, high = (float(value) for value in physical["gate_span"])
    except (KeyError, TypeError, ValueError):
        return False
    start_axis = float(start[axis])
    delta = float(end[axis]) - start_axis
    if abs(delta) < 1e-9:
        return False
    fraction = (coordinate - start_axis) / delta
    if not 0.0 <= fraction <= 1.0:
        return False
    crossing = float(start[span_axis]) + fraction * (
        float(end[span_axis]) - float(start[span_axis]))
    return low - float(radius) <= crossing <= high + float(radius)


def segment_gate_state(targets: Iterable[Mapping], start, end,
                       radius: float) -> Optional[bool]:
    """Return True=blocked, False=clear, None=unknown for one segment."""
    blocked = False
    unknown = False
    for target in targets:
        if not _is_door(target):
            continue
        crossing = _crosses_gate(target, start, end, radius)
        if crossing is None:
            unknown = True
            continue
        if not crossing:
            continue
        if not _observed(target):
            unknown = True
        elif not _opened(target):
            blocked = True
    if blocked:
        return True
    return None if unknown else False


def route_gate_state(waypoints: Sequence[Tuple[float, float]],
                     targets: Iterable[Mapping],
                     radius: float) -> Optional[bool]:
    """Return the tri-state gate result for a whole polyline route."""
    blocked = False
    unknown = False
    points = tuple(waypoints)
    for start, end in zip(points, points[1:]):
        state = segment_gate_state(targets, start, end, radius)
        if state is True:
            return True
        if state is None:
            unknown = True
    return None if unknown else False


def route_gate_state_for_binding(waypoints, targets, radius: float,
                                 binding_target_id) -> Optional[bool]:
    """A route whose goal is the door itself is an approach, not a crossing.

    Opening/closing/pressing the door must remain admissible while the door is
    closed; otherwise the gate would make the very action that opens it
    unreachable.
    """
    rows = tuple(targets)
    if binding_target_id is not None and any(
            _is_door(target) and target.get("target_id") == binding_target_id
            for target in rows):
        return False
    return route_gate_state(waypoints, rows, radius)


class GateAwareRouteFactsBuilder(DeliveredOccupancyRouteFactsBuilder):
    """Route builder that also records closed-door gate states.

    ``door_targets`` is a zero-argument provider so the builder can read the
    current observed target states each decision boundary without changing the
    base builder's constructor or the frozen ``RouteFacts`` dataclass.
    """

    def __init__(self, *args, door_targets=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._door_targets = door_targets or (lambda: ())

    def __call__(self, cycle_result):
        routes = super().__call__(cycle_result)
        targets = tuple(self._door_targets())
        target_by_binding = {
            str(getattr(binding, "binding_id", "")): getattr(binding, "target_id", None)
            for binding in cycle_result.get("bindings", ())}
        states = {}
        for (robot_id, binding_id), route in routes.items():
            radius = self.required_clearance_m_by_robot[robot_id]
            states[(robot_id, binding_id)] = route_gate_state_for_binding(
                route.world_waypoints_xy, targets, radius,
                target_by_binding.get(str(binding_id)))
        cycle_result[CLOSED_DOOR_GATE_CONTRACT] = states
        return routes


def add_closed_door_fact(facts, prefix, state, boundary: Boundary,
                         evidence_sha256: str) -> None:
    """Append the tri-state fact only when the door state is known."""
    if state is None:
        return
    facts.append(Fact.create(
        boundary, tuple(prefix) + (FACT_NAME,), not bool(state),
        FactSource.RULE, GATE_SCOPE, evidence_sha256))


def closed_door_clear_check(book, prefix):
    """Return the EvidenceBook check for a known gate state, else None."""
    path = tuple(prefix) + (FACT_NAME,)
    if not book.has(path):
        return None
    return book.check(path, lambda value: value is True, scope=GATE_SCOPE)
