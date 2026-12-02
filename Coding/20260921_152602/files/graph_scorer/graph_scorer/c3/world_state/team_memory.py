"""TeamDeliveredRouteMemory_v1 (ROUTE.2 section 3).

At each unified cutoff, deterministically merge all DELIVERED rows into the
policy-visible layered team memory:

    {information_cutoff, route_memory_revision, delivered_row_manifest_ref,
     delivered_row_manifest_sha256, robot_recent_keyframes[robot_id],
     topology_edge_memory[topology_edge_id],
     frontier_attempt_memory[frontier_lineage_id], corridor_reservations,
     quarantine_entries, progress_monitor_state[robot_id], wait_for_graph,
     route_runtime_contract_sha256, route_memory_id}

Identity:

    route_memory_id = H(canonical body, MapEvidence id,
        PolicyRobotStateSnapshot id, delivery watermarks,
        route-history config/provider SHA)

Changing ONLY hidden truth or undelivered rows keeps this id (and student
inputs) bit-equal; delivered new rows / robot state / belief topology /
reservation changes must produce a new id.  Robot/edge relations are
expressed as ``Robot --TRAVERSED--> BeliefTopologyEdge``; there is no
fixed three-slot assumption.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.world_state.route_ledger import RobotLocalRouteLedger
from graph_scorer.c3.world_state.adaptive_history import select_history_rows
from graph_scorer.c3.world_state.traversed_topology import build_traversed_topology, TOPOLOGY_SCHEMA, TOPOLOGY_SPACING_M


def _recent_keyframes(ledger: RobotLocalRouteLedger, w_recent: int) -> List[Dict[str, Any]]:
    rows = ledger.rows[-w_recent:]
    frames = []
    for row in rows:
        frames.append(
            {
                "decision_tick_id": row["decision_tick_id"],
                "end_pose_world": row["end_pose_world"],
                "path_length_m": row["path_length_m"],
                "goal_progress_delta_m": row["goal_progress_delta_m"],
                "delivered_coverage_delta_m2": row["delivered_coverage_delta_m2"],
                "min_body_clearance_m": row["min_body_clearance_m"],
                "contact_count": row["contact_count"],
                "nonzero_control_zero_motion_s": row["nonzero_control_zero_motion_s"],
                "status": row["status"],
            }
        )
    return frames


class TeamDeliveredRouteMemoryBuilder:
    """Deterministic builder; pass config sha for route_runtime_contract."""

    def __init__(
        self, w_recent: int = 32, route_runtime_contract_sha256: str = "",
        adaptive_history: bool = False, history_budget_min: int = 8,
        history_budget_max: Optional[int] = None,
    ) -> None:
        self.w_recent = int(w_recent)
        self.adaptive_history = bool(adaptive_history)
        self.history_budget_min = max(1, int(history_budget_min))
        self.history_budget_max = max(
            self.history_budget_min,
            int(history_budget_max if history_budget_max is not None else w_recent))
        self.route_runtime_contract_sha256 = route_runtime_contract_sha256 or canonical_sha256(
            {"contract": "route_history_v1_builtin", "w_recent": self.w_recent,
             "traversed_topology": TOPOLOGY_SCHEMA, "topology_spacing_m": TOPOLOGY_SPACING_M}
        )

    def build(
        self,
        information_cutoff: float,
        route_memory_revision: int,
        ledgers: List[RobotLocalRouteLedger],
        delivered_watermarks: Dict[str, int],
        map_evidence_id: str,
        robot_state_snapshot_id: str,
        corridor_reservations: Optional[List[Dict[str, Any]]] = None,
        quarantine_entries: Optional[List[Dict[str, Any]]] = None,
        progress_monitor_state: Optional[Dict[str, Any]] = None,
        wait_for_graph: Optional[List[List[str]]] = None,
    ) -> Dict[str, Any]:
        corridor_reservations = corridor_reservations or []
        quarantine_entries = quarantine_entries or []
        progress_monitor_state = progress_monitor_state or {}
        wait_for_graph = wait_for_graph or []

        # Delivered rows only: rows with decision_tick_id <= watermark.
        robot_recent_keyframes: Dict[str, List[Dict[str, Any]]] = {}
        topology_edge_memory: Dict[str, Dict[str, Any]] = {}
        frontier_attempt_memory: Dict[str, Dict[str, Any]] = {}
        manifest_shas: List[str] = []
        delivered_geometry_rows: List[Dict[str, Any]] = []

        for ledger in sorted(ledgers, key=lambda l: l.robot_id):
            watermark = int(delivered_watermarks.get(ledger.robot_id, -1))
            delivered = [
                r for r in ledger.rows if int(r["decision_tick_id"]) <= watermark
            ]
            delivered_geometry_rows.extend(
                r for r in delivered
                if float(r["capture_time"]) <= information_cutoff
                and float(r["local_commit_time"]) <= information_cutoff
            )
            # Select a bounded policy-visible history while retaining the full
            # delivered ledger and topology evidence separately.
            frames = []
            selected_rows = select_history_rows(
                delivered, maximum=self.history_budget_max,
                minimum=self.history_budget_min,
                adaptive=self.adaptive_history,
                keep_recent=min(4, self.history_budget_max))
            for row in selected_rows:
                frames.append(
                    {
                        "decision_tick_id": row["decision_tick_id"],
                        "physics_tick_begin": row["physics_tick_begin"],
                        "physics_tick_end": row["physics_tick_end"],
                        "start_pose_world": row["start_pose_world"],
                        "end_pose_world": row["end_pose_world"],
                        "path_polyline_ref": row["path_polyline_ref"],
                        "controller_mode": row["controller_mode"],
                        "intended_binding_id": row["intended_binding_id"],
                        "plan_id": row["plan_id"],
                        "topology_edge_ids": list(row["topology_edge_ids"]),
                        "frontier_lineage_ids": list(row["frontier_lineage_ids"]),
                        "path_length_m": row["path_length_m"],
                        "goal_progress_delta_m": row["goal_progress_delta_m"],
                        "delivered_coverage_delta_m2": row["delivered_coverage_delta_m2"],
                        "energy_delta": row["energy_delta"],
                        "comm_event_delta": row["comm_event_delta"],
                        "min_body_clearance_m": row["min_body_clearance_m"],
                        "mean_body_clearance_m": row["mean_body_clearance_m"],
                        "unknown_path_ratio": row["unknown_path_ratio"],
                        "contact_count": row["contact_count"],
                        "nonzero_control_zero_motion_s": row[
                            "nonzero_control_zero_motion_s"
                        ],
                        "status": row["status"],
                        "failure_reason": row["failure_reason"],
                        "capture_time": row["capture_time"],
                        "local_commit_time": row["local_commit_time"],
                    }
                )
            robot_recent_keyframes[ledger.robot_id] = frames
            manifest_shas.append(
                canonical_sha256([r["row_sha256"] for r in delivered])
            )
            # topology edge memory: Robot --TRAVERSED--> BeliefTopologyEdge
            for row in delivered:
                for edge_id in row.get("topology_edge_ids", []):
                    mem = topology_edge_memory.setdefault(
                        edge_id,
                        {
                            "traversal_count": 0,
                            "robots": {},
                            "first_tick": None,
                            "last_tick": None,
                            "min_clearance_m": None,
                            "path_length_m": 0.0,
                            "coverage_delta_m2": 0.0,
                            "energy_delta": 0.0,
                            "contact_count": 0,
                            "zero_motion_s": 0.0,
                            "failure_count": 0,
                        },
                    )
                    mem["traversal_count"] += 1
                    robot_edges = mem["robots"].setdefault(ledger.robot_id, 0)
                    mem["robots"][ledger.robot_id] = robot_edges + 1
                    tick = int(row["decision_tick_id"])
                    if mem["first_tick"] is None or tick < mem["first_tick"]:
                        mem["first_tick"] = tick
                    if mem["last_tick"] is None or tick > mem["last_tick"]:
                        mem["last_tick"] = tick
                    clearance = float(row["min_body_clearance_m"])
                    if mem["min_clearance_m"] is None or clearance < mem["min_clearance_m"]:
                        mem["min_clearance_m"] = clearance
                    mem["path_length_m"] += float(row["path_length_m"])
                    mem["coverage_delta_m2"] += float(
                        row["delivered_coverage_delta_m2"]
                    )
                    mem["energy_delta"] += float(row["energy_delta"])
                    mem["contact_count"] += int(row["contact_count"])
                    mem["zero_motion_s"] += float(
                        row["nonzero_control_zero_motion_s"]
                    )
                    if row["status"] not in ("completed", "running"):
                        mem["failure_count"] += 1
            # frontier attempt memory bound to lineage
            for row in delivered:
                for lineage_id in row.get("frontier_lineage_ids", []):
                    fam = frontier_attempt_memory.setdefault(
                        lineage_id,
                        {
                            "attempt_count": 0,
                            "robots": {},
                            "last_attempt_tick": None,
                            "coverage_delta_m2": 0.0,
                            "progress_delta_m": 0.0,
                            "failure_count": 0,
                        },
                    )
                    fam["attempt_count"] += 1
                    fam["robots"][ledger.robot_id] = (
                        fam["robots"].get(ledger.robot_id, 0) + 1
                    )
                    tick = int(row["decision_tick_id"])
                    if fam["last_attempt_tick"] is None or tick > fam["last_attempt_tick"]:
                        fam["last_attempt_tick"] = tick
                    fam["coverage_delta_m2"] += float(
                        row["delivered_coverage_delta_m2"]
                    )
                    fam["progress_delta_m"] += float(row["goal_progress_delta_m"])
                    if row["status"] not in ("completed", "running"):
                        fam["failure_count"] += 1

        body = {
            "information_cutoff": float(information_cutoff),
            "route_memory_revision": int(route_memory_revision),
            "delivered_row_manifest_sha256": canonical_sha256(manifest_shas),
            "robot_recent_keyframes": robot_recent_keyframes,
            "topology_edge_memory": topology_edge_memory,
            "frontier_attempt_memory": frontier_attempt_memory,
            "corridor_reservations": corridor_reservations,
            "quarantine_entries": quarantine_entries,
            "progress_monitor_state": progress_monitor_state,
            "wait_for_graph": wait_for_graph,
            "route_runtime_contract_sha256": self.route_runtime_contract_sha256,
        }
        topology = build_traversed_topology(
            delivered_geometry_rows, information_cutoff=information_cutoff
        )
        if topology:
            body["traversed_topology"] = topology
        route_memory_id = tagged_sha256(
            "team_delivered_route_memory_v1",
            {
                "body": body,
                "map_evidence_id": map_evidence_id,
                "policy_robot_state_snapshot_id": robot_state_snapshot_id,
                "delivery_watermarks": delivered_watermarks,
            },
        )
        memory = dict(body)
        memory["route_memory_id"] = route_memory_id
        return memory
