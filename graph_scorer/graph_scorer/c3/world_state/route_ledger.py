"""RobotLocalRouteLedger_v1 (ROUTE.2 section 2): per-robot append-only
full-history evidence ledger.

Canonical executed-route row:

    RouteLedgerRow_v1 = {run_id, scene_id, episode_id, segment_instance_id,
    decision_tick_id, physics_tick_begin, physics_tick_end, robot_id,
    embodiment_provider_sha256, start_pose_world, end_pose_world,
    path_polyline_ref, path_length_m, controller_mode, intended_binding_id,
    plan_id, admission_id, receipt_sha256, map_evidence_id_at_dispatch,
    topology_edge_ids, frontier_lineage_ids, delivered_coverage_delta_m2,
    energy_delta, comm_event_delta, min_body_clearance_m,
    mean_body_clearance_m, unknown_path_ratio, contact_count,
    nonzero_control_zero_motion_s, goal_progress_delta_m, status,
    failure_reason, capture_time, local_commit_time, row_sha256}

Invariants enforced here:

* ``row_sha256 = H(canonical body excluding row_sha256)``;
* same-tick duplicates, gaps, out-of-order appends, unknown robots, bad
  receipt/admission references are rejected;
* ``path_polyline_ref`` must be retrievable (the ledger stores polylines in
  a side store keyed by ref; storing only a length/digest is rejected);
* the ledger is EVIDENCE, not actor-visible information: undelivered rows
  must never surface in features/menus/completion/recovery decisions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256

REQUIRED_ROW_FIELDS: Tuple[str, ...] = (
    "run_id",
    "scene_id",
    "episode_id",
    "segment_instance_id",
    "decision_tick_id",
    "physics_tick_begin",
    "physics_tick_end",
    "robot_id",
    "embodiment_provider_sha256",
    "start_pose_world",
    "end_pose_world",
    "path_polyline_ref",
    "path_length_m",
    "controller_mode",
    "intended_binding_id",
    "plan_id",
    "admission_id",
    "receipt_sha256",
    "map_evidence_id_at_dispatch",
    "topology_edge_ids",
    "frontier_lineage_ids",
    "delivered_coverage_delta_m2",
    "energy_delta",
    "comm_event_delta",
    "min_body_clearance_m",
    "mean_body_clearance_m",
    "unknown_path_ratio",
    "contact_count",
    "nonzero_control_zero_motion_s",
    "goal_progress_delta_m",
    "status",
    "failure_reason",
    "capture_time",
    "local_commit_time",
)


class RouteLedgerError(ValueError):
    """Rejected ledger mutation (duplicate/gap/reorder/bad reference)."""


def compute_row_sha(row: Dict[str, Any]) -> str:
    body = {k: v for k, v in row.items() if k != "row_sha256"}
    return tagged_sha256("route_ledger_row_v1", body)


class RobotLocalRouteLedger:
    """Append-only per-robot ledger with strict admission rules."""

    def __init__(self, robot_id: str) -> None:
        self.robot_id = robot_id
        self.rows: List[Dict[str, Any]] = []
        self._polyline_store: Dict[str, List[Tuple[float, float]]] = {}
        self._seen_ticks: set = set()
        self._last_decision_tick: Optional[int] = None
        self._last_physics_end: Optional[int] = None

    # -- polyline store ------------------------------------------------------
    def register_polyline(
        self, ref: str, polyline: List[Tuple[float, float]]
    ) -> None:
        if not polyline:
            raise RouteLedgerError("polyline %s is empty" % ref)
        if ref in self._polyline_store and self._polyline_store[ref] != list(polyline):
            raise RouteLedgerError(
                "content-addressed polyline ref %s cannot be overwritten" % ref
            )
        self._polyline_store[ref] = list(polyline)

    def get_polyline(self, ref: str) -> List[Tuple[float, float]]:
        if ref not in self._polyline_store:
            raise RouteLedgerError(
                "path_polyline_ref %s not retrievable; rows must keep "
                "recoverable polylines, not just lengths/digests" % ref
            )
        return list(self._polyline_store[ref])

    # -- append ----------------------------------------------------------------
    def append(self, row: Dict[str, Any]) -> Dict[str, Any]:
        missing = [f for f in REQUIRED_ROW_FIELDS if f not in row]
        if missing:
            raise RouteLedgerError("row missing fields: %s" % sorted(missing))
        if row["robot_id"] != self.robot_id:
            raise RouteLedgerError(
                "row for unknown robot %r appended to ledger %r"
                % (row["robot_id"], self.robot_id)
            )
        tick = int(row["decision_tick_id"])
        if tick in self._seen_ticks:
            raise RouteLedgerError("duplicate decision_tick_id %d" % tick)
        if self._last_decision_tick is not None and tick != self._last_decision_tick + 1:
            raise RouteLedgerError(
                "decision ledger gap/reorder: tick %d after %d"
                % (tick, self._last_decision_tick)
            )
        begin, end = int(row["physics_tick_begin"]), int(row["physics_tick_end"])
        if end < begin:
            raise RouteLedgerError("physics tick range inverted")
        if self._last_physics_end is not None and begin != self._last_physics_end:
            raise RouteLedgerError(
                "physics ledger gap/reorder: begin %d != last end %d"
                % (begin, self._last_physics_end)
            )
        if not row["receipt_sha256"] or not row["admission_id"]:
            raise RouteLedgerError("row must reference admission and receipt")
        # Polyline must be retrievable.
        self.get_polyline(row["path_polyline_ref"])

        computed_sha = compute_row_sha(row)
        supplied_sha = row.get("row_sha256")
        if supplied_sha is not None and supplied_sha != computed_sha:
            raise RouteLedgerError("row_sha256 does not match canonical row body")
        stored = dict(row)
        stored["row_sha256"] = computed_sha
        self.rows.append(stored)
        self._seen_ticks.add(tick)
        self._last_decision_tick = tick
        self._last_physics_end = end
        return stored

    # -- reconstruction --------------------------------------------------------
    def total_path_length_m(self) -> float:
        return float(sum(r["path_length_m"] for r in self.rows))

    def topology_edge_traversals(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for row in self.rows:
            for edge_id in row.get("topology_edge_ids", []):
                counts[edge_id] = counts.get(edge_id, 0) + 1
        return counts

    def frontier_attempts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for row in self.rows:
            for lineage_id in row.get("frontier_lineage_ids", []):
                counts[lineage_id] = counts.get(lineage_id, 0) + 1
        return counts

    def manifest(self) -> Dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "row_count": len(self.rows),
            "row_shas": [r["row_sha256"] for r in self.rows],
            "manifest_sha256": canonical_sha256(
                [r["row_sha256"] for r in self.rows]
            ),
        }
