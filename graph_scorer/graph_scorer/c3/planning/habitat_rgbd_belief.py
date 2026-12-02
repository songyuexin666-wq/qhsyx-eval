"""Delivered RGB-D only occupancy belief for the Habitat branch collector.

This producer is intentionally small and conservative.  It ray-carves a
fixed local X/Z grid from frames which have actually crossed the delivery
cutoff.  It never accepts a top-down map, pathfinder or navmesh, so it cannot
silently turn label-side geometry into a policy input.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from graph_scorer.semantic_frontier import unproject_depth_to_world


BELIEF_SCHEMA = "c3_delivered_rgbd_local_belief_v1"
POLICY_INPUT_SCHEMA = "c3_delivered_policy_input_v1"
COVERAGE_REDUCER_CONTRACT = "delivered_rgbd_ray_coverage_reducer_v1"
COVERAGE_REDUCER_CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(
        {
            "contract": COVERAGE_REDUCER_CONTRACT,
            "source": "delivered RGB-D only",
            "new_team": "first team-visible cell",
            "new_multi": "first distinct-observer-count crossing to two",
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()


class DeliveredRgbdBeliefError(ValueError):
    """A frame or policy input violates the delivered-only contract."""


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _bresenham(start: Tuple[int, int], end: Tuple[int, int]):
    """Yield a deterministic inclusive integer grid ray."""
    x0, y0 = start
    x1, y1 = end
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * error
        if twice >= dy:
            error += dy
            x0 += sx
        if twice <= dx:
            error += dx
            y0 += sy


@dataclass(frozen=True)
class DeliveredFrameEvidence:
    robot_id: str
    frame_id: str
    rgb_sha256: str
    depth_sha256: str
    capture_time: float
    arrival_time: float
    ready_time: float
    delivery_time: float

    def canonical(self) -> Dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "frame_id": self.frame_id,
            "rgb_ref": "memory://rgb/%s" % self.frame_id,
            "depth_ref": "memory://depth/%s" % self.frame_id,
            "rgb_sha256": self.rgb_sha256,
            "depth_sha256": self.depth_sha256,
            "capture_time": self.capture_time,
            "arrival_time": self.arrival_time,
            "ready_time": self.ready_time,
            "delivery_time": self.delivery_time,
        }


class DeliveredRgbdBeliefProducer:
    """Fuse delivered depth rays into one team-local {-1,0,1} belief grid."""

    def __init__(
        self,
        *,
        origin_xy: Sequence[float],
        shape: Sequence[int] = (240, 240),
        resolution_m: float = 0.20,
        hfov_deg: float = 90.0,
        min_depth_m: float = 0.05,
        max_depth_m: float = 10.0,
        pixel_stride: int = 8,
        obstacle_min_height_m: float = 0.12,
        obstacle_max_height_m: float = 2.20,
        fixed_map_area_contract_sha256: Optional[str] = None,
        map_area_support_status: str = "PROVISIONAL",
    ) -> None:
        if len(tuple(shape)) != 2 or any(int(v) <= 0 for v in shape):
            raise DeliveredRgbdBeliefError("shape must contain two positive values")
        if len(tuple(origin_xy)) != 2:
            raise DeliveredRgbdBeliefError("origin_xy must contain X and Z")
        if float(resolution_m) <= 0.0 or int(pixel_stride) <= 0:
            raise DeliveredRgbdBeliefError("resolution and pixel_stride must be positive")
        self.origin_xy = (float(origin_xy[0]), float(origin_xy[1]))
        self.resolution_m = float(resolution_m)
        self.hfov_deg = float(hfov_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.pixel_stride = int(pixel_stride)
        self.obstacle_min_height_m = float(obstacle_min_height_m)
        self.obstacle_max_height_m = float(obstacle_max_height_m)
        support_status = str(map_area_support_status).upper()
        if support_status not in {"PROVISIONAL", "SUPPORTED"}:
            raise DeliveredRgbdBeliefError(
                "map_area_support_status must be PROVISIONAL or SUPPORTED"
            )
        contract_sha = "" if fixed_map_area_contract_sha256 is None else str(
            fixed_map_area_contract_sha256
        )
        if support_status == "SUPPORTED" and not (
            len(contract_sha) == 64
            and all(character in "0123456789abcdef" for character in contract_sha)
        ):
            raise DeliveredRgbdBeliefError(
                "SUPPORTED fixed map area requires an approved contract SHA-256"
            )
        self.fixed_map_area_contract_sha256 = contract_sha
        self.map_area_support_status = support_status
        self.coverage_reducer_contract_sha256 = COVERAGE_REDUCER_CONTRACT_SHA256
        self.coverage_config_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "origin_xy": list(self.origin_xy),
                    "shape": [int(v) for v in shape],
                    "resolution_m": self.resolution_m,
                    "hfov_deg": self.hfov_deg,
                    "min_depth_m": self.min_depth_m,
                    "max_depth_m": self.max_depth_m,
                    "pixel_stride": self.pixel_stride,
                    "obstacle_min_height_m": self.obstacle_min_height_m,
                    "obstacle_max_height_m": self.obstacle_max_height_m,
                    "fixed_map_area_contract_sha256": contract_sha,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.grid = np.full(tuple(int(v) for v in shape), -1, dtype=np.int8)
        self.map_revision = 0
        self._frames: Dict[str, DeliveredFrameEvidence] = {}
        self._watermarks: Dict[str, int] = {}
        self._seen_by_cell: Dict[Tuple[int, int], set[str]] = {}
        self._multi_cells: set[Tuple[int, int]] = set()
        self._last_observation: Dict[str, Dict[str, Any]] = {}
        self._delivered_rgbd: Dict[str, Dict[str, Any]] = {}
        self._latest_delivery_time = -1.0

    def _cell(self, x: float, z: float) -> Optional[Tuple[int, int]]:
        column = int(np.floor((float(x) - self.origin_xy[0]) / self.resolution_m))
        row = int(np.floor((float(z) - self.origin_xy[1]) / self.resolution_m))
        if 0 <= row < self.grid.shape[0] and 0 <= column < self.grid.shape[1]:
            return row, column
        return None

    def ingest(
        self,
        *,
        robot_id: str,
        frame_id: str,
        rgb: np.ndarray,
        depth: np.ndarray,
        world_from_camera: np.ndarray,
        floor_y_m: float,
        capture_time: float,
        arrival_time: float,
        ready_time: float,
        delivery_time: float,
        information_cutoff: float,
    ) -> bool:
        """Ingest one delivered frame; return ``False`` while it is pending."""
        times = tuple(
            float(v)
            for v in (capture_time, arrival_time, ready_time, delivery_time)
        )
        if not all(np.isfinite(v) and v >= 0.0 for v in times):
            raise DeliveredRgbdBeliefError("frame timestamps must be finite and nonnegative")
        if not times[0] <= times[1] <= times[2] <= times[3]:
            raise DeliveredRgbdBeliefError("frame timestamps are not causally ordered")
        if times[3] > float(information_cutoff):
            return False
        if not robot_id or not frame_id:
            raise DeliveredRgbdBeliefError("robot_id and frame_id are required")
        rgb_array = np.asarray(rgb)
        depth_array = np.asarray(depth, dtype=np.float32)
        if depth_array.ndim == 3 and depth_array.shape[-1] == 1:
            depth_array = depth_array[..., 0]
        if rgb_array.ndim != 3 or rgb_array.shape[:2] != depth_array.shape:
            raise DeliveredRgbdBeliefError("RGB and depth spatial shapes disagree")
        transform = np.asarray(world_from_camera, dtype=np.float64)
        points, valid = unproject_depth_to_world(
            depth_array,
            transform,
            hfov_deg=self.hfov_deg,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
        )
        camera_cell = self._cell(transform[0, 3], transform[2, 3])
        if camera_cell is None:
            raise DeliveredRgbdBeliefError("camera is outside the fixed local belief grid")

        changed = False
        visible_cells: set[Tuple[int, int]] = set()
        rows = range(0, depth_array.shape[0], self.pixel_stride)
        columns = range(0, depth_array.shape[1], self.pixel_stride)
        for pixel_row in rows:
            for pixel_column in columns:
                if not bool(valid[pixel_row, pixel_column]):
                    continue
                point = points[pixel_row, pixel_column]
                endpoint = self._cell(point[0], point[2])
                if endpoint is None:
                    continue
                ray = list(_bresenham(camera_cell, endpoint))
                for row, column in ray[:-1]:
                    visible_cells.add((row, column))
                    if self.grid[row, column] != 0:
                        self.grid[row, column] = 0
                        changed = True
                height = float(point[1]) - float(floor_y_m)
                endpoint_value = (
                    1
                    if self.obstacle_min_height_m <= height <= self.obstacle_max_height_m
                    else 0
                )
                row, column = endpoint
                visible_cells.add((row, column))
                # An observed obstacle dominates a free ray endpoint.  Later
                # free interiors may clear it only when the ray passes through
                # the cell, which supplies stronger visibility evidence.
                if endpoint_value == 1 or self.grid[row, column] == -1:
                    if int(self.grid[row, column]) != endpoint_value:
                        self.grid[row, column] = endpoint_value
                        changed = True

        new_team = {
            cell for cell in visible_cells if not self._seen_by_cell.get(cell)
        }
        new_multi = {
            cell
            for cell in visible_cells
            if cell not in self._multi_cells
            and bool(self._seen_by_cell.get(cell, set()).difference({str(robot_id)}))
        }
        for cell in visible_cells:
            self._seen_by_cell.setdefault(cell, set()).add(str(robot_id))
        self._multi_cells.update(new_multi)

        def cell_id(cell: Tuple[int, int]) -> str:
            return "cell:%d:%d" % cell

        self._last_observation[str(robot_id)] = {
            "visible_cell_ids": [cell_id(cell) for cell in sorted(visible_cells)],
            "new_team_visible_cell_ids": [cell_id(cell) for cell in sorted(new_team)],
            "new_multi_observed_cell_ids": [cell_id(cell) for cell in sorted(new_multi)],
            "cell_area_m2": self.resolution_m * self.resolution_m,
            "fixed_map_area_m2": float(self.grid.size) * self.resolution_m * self.resolution_m,
            "sensor_frame_ref": "memory://rgbd/%s" % frame_id,
            "sensor_frame_rgb_sha256": _array_sha256(rgb_array),
            "sensor_frame_depth_sha256": _array_sha256(depth_array),
            "capture_time": times[0],
            "arrival_time": times[1],
            "ready_time": times[2],
            "delivery_time": times[3],
            "coverage_reducer_contract": COVERAGE_REDUCER_CONTRACT,
            "coverage_reducer_contract_sha256": self.coverage_reducer_contract_sha256,
            "coverage_config_sha256": self.coverage_config_sha256,
            "fixed_map_area_contract_sha256": self.fixed_map_area_contract_sha256,
            "map_area_support_status": self.map_area_support_status,
        }
        evidence = DeliveredFrameEvidence(
            robot_id=str(robot_id),
            frame_id=str(frame_id),
            rgb_sha256=_array_sha256(rgb_array),
            depth_sha256=_array_sha256(depth_array),
            capture_time=times[0],
            arrival_time=times[1],
            ready_time=times[2],
            delivery_time=times[3],
        )
        self._frames[str(robot_id)] = evidence
        self._delivered_rgbd[str(robot_id)] = {
            "rgb": rgb_array.copy(), "depth": depth_array.copy(),
            "evidence": evidence.canonical(),
        }
        self._latest_delivery_time = max(self._latest_delivery_time, times[3])
        self._watermarks[str(robot_id)] = self._watermarks.get(str(robot_id), -1) + 1
        self.map_revision += 1
        return True

    def policy_input(
        self,
        *,
        information_cutoff: float,
        robot_rows: Sequence[Sequence[Any]],
        capability_route_ready: Optional[Mapping[str, bool]] = None,
        route_facts_by_binding: Optional[Mapping[str, Any]] = None,
        incumbent_controls: Optional[Sequence[Any]] = None,
        tracks: Sequence[Any] = (),
        associations: Sequence[Any] = (),
        room_hypotheses: Sequence[Any] = (),
        stair_portals: Sequence[Any] = (),
        semantic_revision: int = 0,
        pair_link_evidence: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        self._validate_current_cutoff(information_cutoff)
        roster = [str(row[0]) for row in robot_rows]
        missing = sorted(set(roster).difference(self._frames))
        if missing:
            raise DeliveredRgbdBeliefError(
                "no delivered RGB-D frame for robots: %s" % missing
            )
        if not np.any(self.grid == -1):
            raise DeliveredRgbdBeliefError("belief grid lost every unknown cell")
        result = {
            "schema_version": POLICY_INPUT_SCHEMA,
            "provenance": {
                "evidence_source": "delivered_rgbd_fog_belief",
                "delivery_cutoff_enforced": True,
                "hidden_truth_present": False,
                "completed_map_present": False,
                "route_source": "delivered_belief_route",
            },
            "information_cutoff": float(information_cutoff),
            "grid": self.grid.copy(),
            "resolution_m": self.resolution_m,
            "origin_xy": self.origin_xy,
            "map_revision": int(self.map_revision),
            "robot_rows": [tuple(row) for row in robot_rows],
            "capability_route_ready": dict(capability_route_ready or {}),
            "delivered_watermarks": {
                robot_id: int(self._watermarks[robot_id]) for robot_id in roster
            },
            "route_facts_by_binding": dict(route_facts_by_binding or {}),
            # These values come only from the delivered online visual bridge.
            # Keeping them explicit avoids the old silent ``tracks=()`` path
            # which made RGB-D inference invisible to world-state/the hetero graph.
            "tracks": tuple(tracks),
            "associations": tuple(associations),
            "room_hypotheses": tuple(room_hypotheses),
            "stair_portals": tuple(stair_portals),
            "semantic_revision": int(semantic_revision),
            "frames": {
                robot_id: self._frames[robot_id].frame_id for robot_id in roster
            },
            "incumbent_controls": incumbent_controls,
        }
        if pair_link_evidence is not None:
            result["pair_link_evidence"] = tuple(
                dict(row) for row in pair_link_evidence)
        return result

    def _validate_current_cutoff(self, information_cutoff: float) -> None:
        cutoff = float(information_cutoff)
        if not np.isfinite(cutoff) or cutoff < 0 or cutoff < self._latest_delivery_time:
            raise DeliveredRgbdBeliefError("current belief contains deliveries after requested cutoff")

    def delivered_rgbd(self, *, information_cutoff: float) -> Dict[str, Dict[str, Any]]:
        """Return owned copies of frames actually admitted into this belief.

        Never reread live simulator sensors after freezing a decision; the new
        sensor frame may not have been delivered to the policy yet.
        """
        self._validate_current_cutoff(information_cutoff)
        return {robot: {"rgb": row["rgb"].copy(), "depth": row["depth"].copy(),
                        "evidence": dict(row["evidence"])}
                for robot, row in self._delivered_rgbd.items()}

    def evidence_rows(self) -> Tuple[Dict[str, Any], ...]:
        return tuple(
            self._frames[robot_id].canonical() for robot_id in sorted(self._frames)
        )

    def observation_event(self, robot_id: str) -> Dict[str, Any]:
        if str(robot_id) not in self._last_observation:
            raise DeliveredRgbdBeliefError(
                "no delivered observation event for %s" % robot_id
            )
        body = self._last_observation[str(robot_id)]
        return {
            key: list(value) if isinstance(value, list) else value
            for key, value in body.items()
        }
