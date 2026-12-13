"""Policy-visible per-robot route facts built from delivered occupancy only.

The builder intentionally runs *after* world-state has frozen its complete binding
set and before planning applies route gates.  It never receives Habitat's
pathfinder, navmesh, completed map, or simulator truth.  Unknown cells are not
traversed, except for the exact start cell occupied by an alive robot whose
pose is present in the delivered policy snapshot.  That one-cell witness
prevents the robot's unobserved camera/footprint origin from invalidating every
otherwise delivered-free route; it does not open any unknown neighbour or
goal.  Observed occupied cells provide the conservative clearance field.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .bridge import binding_goal_xy
from .canonical import sha256_hex
from .contracts import RouteFacts


DELIVERED_ROUTE_CONTRACT = "c3_delivered_occupancy_astar_route_facts_v9"
DELIVERED_ROUTE_CONTRACT_SPEC = {
    "contract": DELIVERED_ROUTE_CONTRACT,
    "traversable_cell": "delivered_grid_equals_zero",
    "alive_start_cell_witness": (
        "exact_unknown_cell_from_delivered_policy_robot_pose_only"
    ),
    "unknown_cell_policy": (
        "not_traversable_except_exact_delivered_alive_robot_start"
    ),
    "goal_cell_policy": (
        "exact delivered-free goal, or nearest reachable delivered-free approach "
        "cell inside an explicit arrival tolerance; frontier approaches must "
        "have a delivered-free sightline to the frontier and prefer proximity to it"
    ),
    "occupied_cell_policy": "not_traversable_including_start_and_goal",
    "frontier_target_policy": (
        "try centroid then actual cells of the same delivered patch ordered "
        "by distance from the robot; retain body clearance and free sightline"
    ),
    "clearance_source": "distance_to_delivered_occupied_cell",
    "neighborhood": "eight_connected_octile",
    "planner": "deterministic_clearance_masked_astar_octile",
    "route_identity": (
        "map_revision_frontier_generation_start_goal_floor_portal_"
        "path_waypoints_horizon"
    ),
    "execution_contract": (
        "same_route_sha_for_selection_and_execution_then_terminal_receipt"
    ),
    "truth_acl": "no_navmesh_pathfinder_completed_map_or_hidden_occupancy",
}
DELIVERED_ROUTE_CONTRACT_SHA256 = sha256_hex(DELIVERED_ROUTE_CONTRACT_SPEC)


class DeliveredRouteFactsError(ValueError):
    """Delivered route evidence is malformed or incomplete."""


def _cell(
    xy: Sequence[float], *, origin_xy: Tuple[float, float], resolution_m: float
) -> Tuple[int, int]:
    if len(xy) != 2 or any(not math.isfinite(float(value)) for value in xy):
        raise DeliveredRouteFactsError("route endpoint must be a finite XY pair")
    column = int(math.floor((float(xy[0]) - origin_xy[0]) / resolution_m))
    row = int(math.floor((float(xy[1]) - origin_xy[1]) / resolution_m))
    return row, column


def _inside(cell: Tuple[int, int], shape: Tuple[int, int]) -> bool:
    return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]


_NEIGHBORS = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


def _octile_heuristic_m(
    cell: Tuple[int, int], goal: Tuple[int, int], resolution_m: float
) -> float:
    """Admissible and consistent heuristic for the eight-connected grid."""

    drow = abs(int(cell[0]) - int(goal[0]))
    dcolumn = abs(int(cell[1]) - int(goal[1]))
    diagonal = min(drow, dcolumn)
    straight = max(drow, dcolumn) - diagonal
    return float(resolution_m) * (straight + math.sqrt(2.0) * diagonal)


def _occupied_clearance(grid: np.ndarray, resolution_m: float) -> np.ndarray:
    """Octile distance to the nearest *delivered occupied* cell."""

    shape = tuple(int(value) for value in grid.shape)
    distance = np.full(shape, np.inf, dtype=np.float64)
    queue = []
    for row, column in np.argwhere(grid == 1):
        row = int(row)
        column = int(column)
        distance[row, column] = 0.0
        heapq.heappush(queue, (0.0, row, column))
    if not queue:
        # The finite belief rectangle is the only supported denominator.  A
        # map with no observed obstacle must not emit infinity/NaN features.
        distance.fill(math.hypot(*shape) * float(resolution_m))
        return distance
    while queue:
        current, row, column = heapq.heappop(queue)
        if current != distance[row, column]:
            continue
        for drow, dcolumn, weight in _NEIGHBORS:
            other = (row + drow, column + dcolumn)
            if not _inside(other, shape):
                continue
            candidate = current + weight * float(resolution_m)
            if candidate < distance[other]:
                distance[other] = candidate
                heapq.heappush(queue, (candidate, other[0], other[1]))
    return distance


def _route(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    resolution_m: float,
    *,
    start_witnessed_by_delivered_alive_pose: bool = False,
) -> Tuple[Tuple[Tuple[int, int], ...], float]:
    shape = tuple(int(value) for value in grid.shape)
    if (
        not _inside(start, shape)
        or not _inside(goal, shape)
        or int(grid[goal]) != 0
    ):
        return (), 0.0
    start_value = int(grid[start])
    if start_value != 0 and not (
        start_value == -1 and start_witnessed_by_delivered_alive_pose
    ):
        return (), 0.0
    distance: Dict[Tuple[int, int], float] = {start: 0.0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    queue = [
        (
            _octile_heuristic_m(start, goal, resolution_m),
            0.0,
            start[0],
            start[1],
        )
    ]
    while queue:
        _priority, current, row, column = heapq.heappop(queue)
        cell = (row, column)
        if current != distance.get(cell):
            continue
        if cell == goal:
            break
        for drow, dcolumn, weight in _NEIGHBORS:
            other = (row + drow, column + dcolumn)
            if not _inside(other, shape) or int(grid[other]) != 0:
                continue
            if drow and dcolumn and (
                int(grid[row + drow, column]) != 0
                or int(grid[row, column + dcolumn]) != 0
            ):
                # A diagonal may not cut through an occupied/unknown corner.
                continue
            candidate = current + weight * float(resolution_m)
            if candidate < distance.get(other, math.inf):
                distance[other] = candidate
                parent[other] = cell
                priority = candidate + _octile_heuristic_m(
                    other, goal, resolution_m
                )
                heapq.heappush(
                    queue, (priority, candidate, other[0], other[1])
                )
    if goal not in distance:
        return (), 0.0
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()
    return tuple(path), float(distance[goal])


def _reachable_mask(grid: np.ndarray, start: Tuple[int, int]) -> np.ndarray:
    """One robot's connected component in its already radius-gated grid.

    Used only to skip impossible A* queries. Diagonal corner checks match
    _route; an unknown start is the caller's delivered alive-pose witness.
    """
    reached = np.zeros(grid.shape, dtype=bool)
    if not _inside(start, grid.shape) or grid[start] == 1:
        return reached
    reached[start] = True
    queue = [start]
    for row, column in queue:
        for dr, dc, _ in _NEIGHBORS:
            other = row+dr, column+dc
            if not _inside(other, grid.shape) or reached[other] or grid[other] != 0:
                continue
            if dr and dc and (grid[row+dr, column] != 0 or grid[row, column+dc] != 0):
                continue
            reached[other] = True
            queue.append(other)
    return reached


def _world_waypoints(
    path: Sequence[Tuple[int, int]],
    *,
    origin_xy: Tuple[float, float],
    resolution_m: float,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
) -> Tuple[Tuple[float, float], ...]:
    if not path:
        return ()
    points = [
        (
            float(origin_xy[0]) + (float(column) + 0.5) * float(resolution_m),
            float(origin_xy[1]) + (float(row) + 0.5) * float(resolution_m),
        )
        for row, column in path
    ]
    points[0] = (float(start_xy[0]), float(start_xy[1]))
    points[-1] = (float(goal_xy[0]), float(goal_xy[1]))
    return tuple(points)


def build_delivered_astar_route(
    grid: np.ndarray,
    *,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    origin_xy: Sequence[float],
    resolution_m: float,
    required_clearance_m: float,
    map_evidence_id: str,
    map_revision: int,
    robot_id: str,
    binding_id: str,
    floor_id: int = 0,
    portal_lineage: Sequence[str] = (),
    frontier_generation: int = 0,
    start_witnessed_by_delivered_alive_pose: bool = True,
    speed_ceiling_mps: float = 0.5,
    control_hz: float = 10.0,
    horizon_margin_s: float = 15.0,
    occupied_clearance: Optional[np.ndarray] = None,
    goal_tolerance_m: float = 0.0,
    frontier_approach: bool = False,
    reachable_mask: Optional[np.ndarray] = None,
) -> RouteFacts:
    """Freeze one delivered-only A* route for scoring and execution.

    The horizon is only an execution safety cap.  A successful branch ends on
    the terminal arrival receipt, and measured execution time/path remain the
    label authority.
    """

    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.dtype != np.int8:
        raise DeliveredRouteFactsError("delivered occupancy grid must be int8 2-D")
    origin = tuple(float(value) for value in origin_xy)
    if len(origin) != 2 or not math.isfinite(float(resolution_m)) or resolution_m <= 0:
        raise DeliveredRouteFactsError("delivered map geometry is invalid")
    required_clearance = float(required_clearance_m)
    goal_tolerance = float(goal_tolerance_m)
    speed_ceiling = float(speed_ceiling_mps)
    tick_rate = float(control_hz)
    margin = float(horizon_margin_s)
    if any(
        not math.isfinite(value) or value <= 0.0
        for value in (required_clearance, speed_ceiling, tick_rate)
    ) or not math.isfinite(margin) or margin < 0.0 or not math.isfinite(goal_tolerance) or goal_tolerance < 0.0:
        raise DeliveredRouteFactsError("route execution limits are invalid")
    if int(frontier_generation) < 0:
        raise DeliveredRouteFactsError("frontier generation must be nonnegative")

    start = _cell(start_xy, origin_xy=origin, resolution_m=resolution_m)
    requested_goal = _cell(goal_xy, origin_xy=origin, resolution_m=resolution_m)
    clearance = (
        _occupied_clearance(grid, resolution_m)
        if occupied_clearance is None
        else np.asarray(occupied_clearance, dtype=np.float64)
    )
    if clearance.shape != grid.shape:
        raise DeliveredRouteFactsError("occupied clearance shape disagrees with grid")
    if reachable_mask is not None and reachable_mask.shape != grid.shape:
        raise DeliveredRouteFactsError("reachable mask shape disagrees with grid")
    # Clearance is a search constraint, not a post-hoc rejection. Otherwise
    # A* can choose a short narrow path, fail the radius check, and incorrectly
    # report no route even when a slightly longer wide path exists.
    traversal_grid = grid.copy()
    traversal_grid[(grid == 0) & (clearance < required_clearance)] = 1
    # The current delivered alive pose is itself a collision-free witness.
    # Permit the first move out when grid quantization underestimates clearance
    # at that exact occupied pose; all following cells remain radius-gated.
    if (start_witnessed_by_delivered_alive_pose
            and _inside(start, tuple(grid.shape)) and int(grid[start]) != 1):
        traversal_grid[start] = grid[start]
    candidates = [requested_goal]
    if goal_tolerance > 0:
        radius = int(math.ceil(goal_tolerance / resolution_m))
        candidates = []
        for row in range(requested_goal[0]-radius,requested_goal[0]+radius+1):
            for column in range(requested_goal[1]-radius,requested_goal[1]+radius+1):
                cell = (row,column)
                if not _inside(cell,tuple(grid.shape)) or int(grid[cell]) != 0:
                    continue
                center = (origin[0]+(column+.5)*resolution_m,
                          origin[1]+(row+.5)*resolution_m)
                if math.dist(center,(float(goal_xy[0]),float(goal_xy[1]))) <= goal_tolerance:
                    candidates.append(cell)
    if frontier_approach:
        # A frontier is an observation target, not a demand to put the body
        # centre on the boundary cell. Do not admit an approach across a wall
        # or unknown gap, even when it is within the metric tolerance.
        from .habitat_rgbd_belief import _bresenham
        candidates = [cell for cell in candidates if all(
            _inside((row,col),tuple(grid.shape)) and grid[row,col] == 0
            for col,row in _bresenham(cell[::-1],requested_goal[::-1]))]
    choices = []
    # The delivered alive pose is itself a collision-free witness.  If the
    # robot already lies inside an explicit interaction radius, no unknown
    # neighbour or hidden goal cell has to be opened: the legal route is the
    # zero-motion singleton at the witnessed start pose.
    if (not frontier_approach and goal_tolerance > 0 and start_witnessed_by_delivered_alive_pose
            and _inside(start, tuple(grid.shape)) and int(grid[start]) != 1
            and math.dist(tuple(map(float,start_xy)),tuple(map(float,goal_xy)))
                <= goal_tolerance):
        choices.append((0.,math.dist(tuple(map(float,start_xy)),
                                     tuple(map(float,goal_xy))),
                        start,(start,),required_clearance,tuple(map(float,start_xy))))
    def goal_offset(cell):
        center=(origin[0]+(cell[1]+.5)*resolution_m,
                origin[1]+(cell[0]+.5)*resolution_m)
        return math.dist(center,(float(goal_xy[0]),float(goal_xy[1])))
    if frontier_approach:
        candidates.sort(key=goal_offset)
    for candidate in candidates:
        if reachable_mask is not None and (
                not _inside(candidate, grid.shape) or not reachable_mask[candidate]):
            continue
        # Frontier proximity is the primary objective. Once a reachable
        # distance group is found, farther groups cannot improve the result.
        if frontier_approach and choices and goal_offset(candidate)>choices[0][1]:
            break
        candidate_path,candidate_distance = _route(
            traversal_grid,start,candidate,resolution_m,
            start_witnessed_by_delivered_alive_pose=start_witnessed_by_delivered_alive_pose)
        clearance_path = (candidate_path[1:] if
                          start_witnessed_by_delivered_alive_pose else candidate_path)
        candidate_clearance = min(
            (float(clearance[cell]) for cell in clearance_path),
            default=required_clearance if candidate_path else 0.)
        if candidate_path and candidate_clearance >= required_clearance:
            center = (origin[0]+(candidate[1]+.5)*resolution_m,
                      origin[1]+(candidate[0]+.5)*resolution_m)
            choices.append((candidate_distance,math.dist(center,(float(goal_xy[0]),float(goal_xy[1]))),
                            candidate,candidate_path,candidate_clearance,center))
    if choices:
        distance_m,_offset,goal,path,minimum_clearance,approach_goal = min(
            choices,key=(lambda row:(row[1],row[0],row[2])) if frontier_approach else None)
    else:
        goal,path,distance_m,minimum_clearance,approach_goal = requested_goal,(),0.,0.,tuple(goal_xy)
    waypoints = _world_waypoints(
        path,
        origin_xy=origin,
        resolution_m=resolution_m,
        start_xy=start_xy,
        goal_xy=approach_goal,
    )
    max_horizon_steps = (
        int(math.ceil((distance_m / speed_ceiling + margin) * tick_rate))
        if path
        else 0
    )
    horizon_contract = {
        "contract": "distance_conditioned_event_termination_v1",
        "distance_m": distance_m,
        "speed_ceiling_mps": speed_ceiling,
        "control_hz": tick_rate,
        "margin_s": margin,
        "max_horizon_steps": max_horizon_steps,
        "terminal_events": [
            "arrived",
            "frontier_resolved",
            "execution_failed",
            "no_progress",
            "portal_complete",
            "episode_terminal",
            "max_horizon",
        ],
    }
    horizon_sha = sha256_hex(horizon_contract)
    start_grid_value = int(grid[start]) if _inside(start, tuple(grid.shape)) else None
    goal_grid_value = int(grid[goal]) if _inside(goal, tuple(grid.shape)) else None
    route_evidence = {
        "contract_sha256": DELIVERED_ROUTE_CONTRACT_SHA256,
        "planner": "astar_octile",
        "map_evidence_id": str(map_evidence_id),
        "map_revision": int(map_revision),
        "frontier_generation": int(frontier_generation),
        "robot_id": str(robot_id),
        "binding_id": str(binding_id),
        "floor_id": int(floor_id),
        "portal_lineage": [str(value) for value in portal_lineage],
        "start_xy": [float(start_xy[0]), float(start_xy[1])],
        "goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
        "approach_goal_xy": [float(approach_goal[0]),float(approach_goal[1])],
        "goal_tolerance_m": goal_tolerance,
        "frontier_approach": bool(frontier_approach),
        "start_cell": list(start),
        "requested_goal_cell": list(requested_goal),
        "goal_cell": list(goal),
        "start_delivered_grid_value": start_grid_value,
        "goal_delivered_grid_value": goal_grid_value,
        "path_cells": [list(cell) for cell in path],
        "world_waypoints_xy": [list(point) for point in waypoints],
        "required_clearance_m": required_clearance,
        "minimum_observed_obstacle_clearance_m": minimum_clearance,
        "distance_m": distance_m,
        "horizon_contract_sha256": horizon_sha,
    }
    route_sha = sha256_hex(route_evidence)
    return RouteFacts(
        route_id="delivered-astar-route:" + route_sha,
        clearance_m=minimum_clearance,
        required_clearance_m=required_clearance,
        discovered_portal=True,
        quarantine=False,
        progress_per_meter=1.0 if path else 0.0,
        delivered=True,
        distance_m=distance_m,
        planner="astar_octile",
        route_sha256=route_sha,
        map_evidence_id=str(map_evidence_id),
        map_revision=int(map_revision),
        floor_id=int(floor_id),
        portal_lineage=tuple(str(value) for value in portal_lineage),
        path_cells=tuple(path),
        world_waypoints_xy=waypoints,
        max_horizon_steps=max_horizon_steps,
        horizon_contract_sha256=horizon_sha,
        frontier_generation=int(frontier_generation),
    )


class DeliveredOccupancyRouteFactsBuilder:
    """Build the complete robot/binding table from one delivered world-state cut."""

    def __init__(
        self,
        *,
        required_clearance_m_by_robot: Mapping[str, float],
        speed_ceiling_mps_by_robot: Optional[Mapping[str, float]] = None,
        control_hz: float = 10.0,
        horizon_margin_s: float = 15.0,
        static_goal_tolerance_m_by_robot: Optional[Mapping[str,float]] = None,
        frontier_goal_tolerance_m: float = 0.0,
        collect_blockage_certificates: bool = False,
    ) -> None:
        if not required_clearance_m_by_robot:
            raise DeliveredRouteFactsError("required clearance roster is empty")
        self.collect_blockage_certificates=bool(collect_blockage_certificates)
        self.required_clearance_m_by_robot = {
            str(robot_id): float(value)
            for robot_id, value in required_clearance_m_by_robot.items()
        }
        if any(
            not robot_id
            or not math.isfinite(value)
            or value <= 0.0
            for robot_id, value in self.required_clearance_m_by_robot.items()
        ):
            raise DeliveredRouteFactsError(
                "required robot clearance must be finite and positive"
            )
        supplied_speeds = dict(speed_ceiling_mps_by_robot or {})
        unknown = set(supplied_speeds).difference(self.required_clearance_m_by_robot)
        if unknown:
            raise DeliveredRouteFactsError("speed ceiling contains an unknown robot")
        self.speed_ceiling_mps_by_robot = {
            robot_id: float(supplied_speeds.get(robot_id, 0.5))
            for robot_id in self.required_clearance_m_by_robot
        }
        supplied_tolerances = dict(static_goal_tolerance_m_by_robot or {})
        unknown_tolerances = set(supplied_tolerances).difference(
            self.required_clearance_m_by_robot)
        if unknown_tolerances:
            raise DeliveredRouteFactsError(
                'static-goal tolerance contains an unknown robot')
        self.static_goal_tolerance_m_by_robot = {
            robot_id:float(supplied_tolerances.get(robot_id,0.))
            for robot_id in self.required_clearance_m_by_robot}
        self.control_hz = float(control_hz)
        self.frontier_goal_tolerance_m = float(frontier_goal_tolerance_m)
        if not math.isfinite(self.frontier_goal_tolerance_m) or self.frontier_goal_tolerance_m < 0:
            raise DeliveredRouteFactsError('frontier tolerance must be finite and nonnegative')
        self.horizon_margin_s = float(horizon_margin_s)
        if any(
            not math.isfinite(value) or value <= 0.0
            for value in (*self.speed_ceiling_mps_by_robot.values(), self.control_hz)
        ) or any(not math.isfinite(value) or value < 0.
                 for value in self.static_goal_tolerance_m_by_robot.values()
        ) or not math.isfinite(self.horizon_margin_s) or self.horizon_margin_s < 0.0:
            raise DeliveredRouteFactsError("route execution limits are invalid")

    def __call__(self, cycle_result: Mapping[str, Any]) -> Dict[Any, RouteFacts]:
        map_evidence = cycle_result.get("map_evidence")
        robot_snapshot = cycle_result.get("robot_snapshot")
        bindings = cycle_result.get("bindings")
        patches = cycle_result.get("frontier_patches")
        if (
            map_evidence is None
            or robot_snapshot is None
            or not isinstance(bindings, Sequence)
            or not isinstance(patches, Sequence)
        ):
            raise DeliveredRouteFactsError("world-state cycle result is incomplete")
        grid = np.asarray(map_evidence.grid)
        if grid.ndim != 2 or grid.size == 0 or grid.dtype != np.int8:
            raise DeliveredRouteFactsError("delivered occupancy grid must be int8 2-D")
        if not set(int(value) for value in np.unique(grid)).issubset({-1, 0, 1}):
            raise DeliveredRouteFactsError("delivered occupancy values are invalid")
        resolution = float(map_evidence.resolution_m)
        origin = tuple(float(value) for value in map_evidence.origin_xy)
        if resolution <= 0.0 or len(origin) != 2:
            raise DeliveredRouteFactsError("delivered map geometry is invalid")
        robots = tuple(robot_snapshot.robots)
        alive = {str(row[0]) for row in robots if bool(row[5])}
        if alive != set(self.required_clearance_m_by_robot):
            raise DeliveredRouteFactsError(
                "route clearance authority must exactly cover the alive roster"
            )
        clearance = _occupied_clearance(grid, resolution)
        result: Dict[Any, RouteFacts] = {}
        certificates=[]
        frontier_generation = int(cycle_result.get("frontier_generation", 0))
        if frontier_generation < 0:
            raise DeliveredRouteFactsError("frontier generation must be nonnegative")
        for row in robots:
            robot_id = str(row[0])
            if robot_id not in alive:
                continue
            start = _cell((row[2],row[3]), origin_xy=origin, resolution_m=resolution)
            traversable = grid.copy()
            traversable[(grid == 0) &
                        (clearance < self.required_clearance_m_by_robot[robot_id])] = 1
            if _inside(start, grid.shape) and grid[start] != 1:
                traversable[start] = grid[start]
            reachable = _reachable_mask(traversable, start)
            for binding in bindings:
                goal_xy = binding_goal_xy(binding, patches)
                patch = next(
                    (
                        item
                        for item in patches
                        if str(item.patch_id) == str(getattr(binding, "patch_id", ""))
                    ),
                    None,
                )
                stair_portal = getattr(binding, "stair_portal_ref", None)
                route_kwargs = dict(
                    start_xy=(float(row[2]), float(row[3])),
                    origin_xy=origin,
                    resolution_m=resolution,
                    required_clearance_m=self.required_clearance_m_by_robot[robot_id],
                    map_evidence_id=str(map_evidence.map_evidence_id),
                    map_revision=int(map_evidence.revision),
                    robot_id=robot_id,
                    binding_id=str(binding.binding_id),
                    floor_id=int(
                        stair_portal.entry_floor
                        if stair_portal is not None
                        else getattr(patch, "floor", 0)
                    ),
                    portal_lineage=(
                        (stair_portal.portal_id,)
                        if stair_portal is not None
                        else ()
                    ),
                    frontier_generation=frontier_generation,
                    start_witnessed_by_delivered_alive_pose=True,
                    speed_ceiling_mps=self.speed_ceiling_mps_by_robot[robot_id],
                    control_hz=self.control_hz,
                    horizon_margin_s=self.horizon_margin_s,
                    occupied_clearance=clearance,
                    reachable_mask=reachable,
                    goal_tolerance_m=(self.static_goal_tolerance_m_by_robot[robot_id]
                                      if getattr(binding,'static_goal_ref',None) is not None
                                      else self.frontier_goal_tolerance_m if patch is not None else 0.),
                    frontier_approach=patch is not None and self.frontier_goal_tolerance_m > 0.,
                )
                route = build_delivered_astar_route(grid, goal_xy=goal_xy, **route_kwargs)
                if not route.world_waypoints_xy and route_kwargs['frontier_approach']:
                    # A long or bent patch can have an unreachable centroid
                    # while its near end is safely observable. Never discard
                    # that entire action because one representative failed.
                    # These are only cells frozen in this same world-state patch;
                    # no hidden map, radius relaxation or unknown traversal.
                    goals = [(origin[0]+(x+.5)*resolution,
                              origin[1]+(y+.5)*resolution)
                             for x,y in patch.cells_xy]
                    goals.sort(key=lambda xy:(math.dist(xy,route_kwargs['start_xy']),xy))
                    for target in goals:
                        if target == tuple(goal_xy):
                            continue
                        route = build_delivered_astar_route(grid, goal_xy=target, **route_kwargs)
                        if route.world_waypoints_xy:
                            break
                if self.collect_blockage_certificates and not route.world_waypoints_xy and stair_portal is None:
                    goals_to_check=[goal_xy]
                    if route_kwargs['frontier_approach']:
                        goals_to_check.extend((origin[0]+(x+.5)*resolution,origin[1]+(y+.5)*resolution)
                                              for x,y in patch.cells_xy)
                    certificate=observed_blockage_certificate(grid,goals_to_check,route_kwargs)
                    if certificate is not None:
                        certificates.append(certificate)
                result[(robot_id, str(binding.binding_id))] = route
        expected = len(alive) * len(bindings)
        if len(result) != expected:
            raise DeliveredRouteFactsError("per-robot route table is incomplete")
        if self.collect_blockage_certificates:
            cycle_result['route_blockage_certificates']=tuple(certificates)
        return result


def observed_blockage_certificate(grid,goals,route_kwargs):
    """Prove no admissible route even with unknown cells relaxed to free.

    Scope is the declared delivered-map window and the exact goal tolerance,
    not global physical impossibility. Out-of-window queries remain unknown.
    """
    origin=route_kwargs['origin_xy']; resolution=route_kwargs['resolution_m']
    start=_cell(route_kwargs['start_xy'],origin_xy=origin,resolution_m=resolution)
    goal_cells=[_cell(goal,origin_xy=origin,resolution_m=resolution) for goal in goals]
    if not goals or not _inside(start,grid.shape) or grid[start]==1 or any(not _inside(g,grid.shape) for g in goal_cells):
        return None
    optimistic=np.where(grid==-1,0,grid).astype(np.int8)
    options=dict(route_kwargs)
    clearance=options.get('occupied_clearance')
    if clearance is None: clearance=_occupied_clearance(grid,resolution)
    traversable=optimistic.copy()
    traversable[clearance<options['required_clearance_m']]=1
    traversable[start]=0
    options['occupied_clearance']=clearance
    options['reachable_mask']=_reachable_mask(traversable,start)
    for goal in goals:
        if build_delivered_astar_route(optimistic,goal_xy=goal,**options).world_waypoints_xy:
            return None
    body=dict(schema='observed_optimistic_route_blockage_v1',
              scope='no_admissible_route_within_delivered_map_window',
              robot_id=options['robot_id'],binding_id=options['binding_id'],
              map_evidence_id=options['map_evidence_id'],map_revision=options['map_revision'],
              grid_sha256=sha256_hex(grid),goals=goals,
              origin_xy=origin,resolution_m=resolution,start_xy=options['start_xy'],
              required_clearance_m=options['required_clearance_m'],
              goal_tolerance_m=options.get('goal_tolerance_m',0.),
              frontier_approach=options.get('frontier_approach',False),
              unknown_cells_relaxed_to_free=True)
    return dict(body,certificate_sha256=sha256_hex(body))


__all__ = [
    "DELIVERED_ROUTE_CONTRACT",
    "DELIVERED_ROUTE_CONTRACT_SPEC",
    "DELIVERED_ROUTE_CONTRACT_SHA256",
    "DeliveredOccupancyRouteFactsBuilder",
    "DeliveredRouteFactsError",
    "build_delivered_astar_route",
]
