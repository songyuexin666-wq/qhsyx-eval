"""Policy-visible plan-level heterogeneous graph contract.

The graph is built once per :class:`PlanningSnapshot` and is shared by all
candidate ``PlanAction`` values at that boundary.  Only frozen world-state belief,
delivered route memory, public robot telemetry and planning hard-gate inputs are
admitted.  Hidden occupancy/navmesh/GT semantics are neither accepted nor
derived here.

This module intentionally depends only on PyTorch (not torch-geometric).  The
typed tensors can therefore be serialized into a label shard and reconstructed
bit-for-bit in the minimal CI environment.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch

from graph_scorer.c3.canonical import canonical_sha256
from graph_scorer.c3.task_ir.types import MissionTask
from graph_scorer.c3.world_state.traversed_topology import validate_traversed_topology
from .capability import check_capability
from .contracts import (
    PlanningSnapshot,
    REQUEST_ARM_FEATURE_ALIAS,
    REQUEST_ARM_ORDER,
    RequestArm,
    RouteFacts,
)
from .route import check_route_gate
from .semantic import check_semantic_gate


GRAPH_SCHEMA_VERSION = "c3_plan_hetero_graph_v3"
LEGACY_GRAPH_SCHEMA_VERSION = "c3_plan_hetero_graph_v2"
CAP_DIMS: Tuple[str, ...] = (
    "climb_m", "rough", "manip", "speed_mps", "reach_h_m", "relay",
)
ASSIGNMENT_FEATURE_LAYOUT: Tuple[str, ...] = (
    "distance_m",
    "clearance_m",
    "required_clearance_m",
    "repeat_ratio",
    "backtrack_ratio",
    "progress_per_meter",
    "stalled",
    "deadlock_cycle",
)
ROUTE_EDGE_FEATURE_LAYOUT: Tuple[str, ...] = (
    "delta_x", "delta_y", "euclidean_distance", "belief_geodesic_distance",
    "clearance_m", "required_clearance_m", "repeat_ratio", "backtrack_ratio",
    "progress_per_meter", "stalled", "deadlock_cycle", "delivered",
    "discovered_portal", "quarantine", "route_gate_ok", "capability_gate_ok",
    "semantic_gate_ok", "precedence_ready", "hard_ready", "coalition_required",
    "robot_alive", "has_corridor", "direction", "per_robot_route", "bias",
)
ASSIGNMENT_ROUTE_FEATURE_LAYOUT: Tuple[str, ...] = ROUTE_EDGE_FEATURE_LAYOUT
HISTORY_FEATURE_LAYOUT: Tuple[str, ...] = (
    "start_x", "start_y", "end_x", "end_y", "delta_x", "delta_y",
    "path_length_m", "goal_progress_delta_m", "delivered_coverage_delta_m2",
    "energy_delta", "comm_event_delta", "min_body_clearance_m",
    "mean_body_clearance_m", "unknown_path_ratio", "contact_count",
    "nonzero_control_zero_motion_s", "completed", "running", "failed", "bias",
    "decision_tick_id", "physics_tick_begin", "physics_tick_end", "sequence_index",
    "sequence_fraction", "age_ticks", "relative_end_x", "relative_end_y",
    "relative_end_distance", "duration_ticks", "capture_age_s", "delivery_lag_s",
    "has_capture_time", "topology_edge_count",
)
COMM_EDGE_FEATURE_LAYOUT: Tuple[str, ...] = (
    "delta_x", "delta_y", "euclidean_distance", "available", "rssi_dbm",
    "packet_loss", "bandwidth_mbps", "latency_s", "evidence_age_s",
    "observed_pair_link", "source_alive", "target_alive", "bias",
)
BINDING_FEATURE_LAYOUT: Tuple[str, ...] = (
    "kind_frontier", "kind_static", "kind_recovery", "kind_room",
    "kind_semantic_track", "arm_assign_frontier", "arm_assign_static", "arm_keep",
    "arm_hold", "arm_press", "arm_pick", "arm_place", "arm_open", "arm_close",
    "precedence_ready", "hard_ready", "coalition_required",
    "requires_open_vocab", "requires_dual_arm_grasp", "min_manip_reach",
    "has_conflict_key", "bias",
)
CAPABILITY_DIMS = 6
SENSOR_DIMS = 4
SENSOR_FEATURE_LAYOUT: Tuple[str, ...] = (
    "rgb_width_px",
    "rgb_height_px",
    "hfov_deg",
    "depth_max_m",
)
ROBOT_FEATURE_LAYOUT: Tuple[str, ...] = (
    "pose_x",
    "pose_y",
    "battery_fraction",
    "alive",
    "supports_l2_structure",
    "supports_open_vocab_instance",
    "supports_dual_arm_grasp",
    "manip_reach",
    *("capability_%s" % name for name in CAP_DIMS),
    *("sensor_%s" % name for name in SENSOR_FEATURE_LAYOUT),
    "history_count",
    "history_path_length_m",
    "history_goal_progress_delta_m",
    "history_delivered_coverage_delta_m2",
    "history_energy_delta",
    "history_comm_event_delta",
    "history_min_clearance_m",
    "history_contact_count",
    "history_nonzero_control_zero_motion_s",
    "history_failure_fraction",
    "history_last_delta_x",
    "history_last_delta_y",
    "history_unknown_path_ratio",
    "bias",
)

NODE_TYPES: Tuple[str, ...] = (
    "robot",
    "frontier",
    "task",
    "region",
    "portal",
    "semantic",
    "history",
    "team",
)

NODE_FEATURE_DIMS: Mapping[str, int] = {
    "robot": 32,
    "frontier": 18,
    "task": 34,
    "region": 10,
    "portal": 12,
    "semantic": 36,
    "history": len(HISTORY_FEATURE_LAYOUT),
    "team": 12,
}
if len(ROBOT_FEATURE_LAYOUT) != NODE_FEATURE_DIMS["robot"]:
    raise RuntimeError("robot feature layout and tensor width differ")

EDGE_TYPES: Tuple[Tuple[str, str, str], ...] = (
    ("robot", "communicates", "robot"),
    ("robot", "route_to", "frontier"),
    ("task", "binds", "frontier"),
    ("task", "binds", "region"),
    ("task", "binds", "semantic"),
    ("frontier", "bound_by", "task"),
    ("region", "bound_by", "task"),
    ("semantic", "bound_by", "task"),
    ("frontier", "spatial_in", "region"),
    ("semantic", "spatial_in", "region"),
    ("region", "contains_frontier", "frontier"),
    ("region", "contains_semantic", "semantic"),
    ("robot", "traversed", "portal"),
    ("portal", "traversed_by", "robot"),
    ("history", "traversed", "portal"),
    ("portal", "traversed_by_history", "history"),
    ("robot", "has_history", "history"),
    ("history", "history_of", "robot"),
    ("robot", "observed", "semantic"),
    ("task", "precedes", "task"),
    ("task", "supports", "task"),
    ("team", "contains", "robot"),
    ("robot", "member_of", "team"),
)

EDGE_FEATURE_DIMS: Mapping[Tuple[str, str, str], int] = {
    ("robot", "communicates", "robot"): len(COMM_EDGE_FEATURE_LAYOUT),
    ("robot", "route_to", "frontier"): len(ROUTE_EDGE_FEATURE_LAYOUT),
    ("task", "binds", "frontier"): 5,
    ("task", "binds", "region"): 5,
    ("task", "binds", "semantic"): 5,
    ("frontier", "bound_by", "task"): 5,
    ("region", "bound_by", "task"): 5,
    ("semantic", "bound_by", "task"): 5,
    ("frontier", "spatial_in", "region"): 4,
    ("semantic", "spatial_in", "region"): 4,
    ("region", "contains_frontier", "frontier"): 4,
    ("region", "contains_semantic", "semantic"): 4,
    ("robot", "traversed", "portal"): 4,
    ("portal", "traversed_by", "robot"): 4,
    ("history", "traversed", "portal"): 4,
    ("portal", "traversed_by_history", "history"): 4,
    ("robot", "has_history", "history"): 3,
    ("history", "history_of", "robot"): 3,
    ("robot", "observed", "semantic"): 3,
    ("task", "precedes", "task"): 1,
    ("task", "supports", "task"): 1,
    ("team", "contains", "robot"): 2,
    ("robot", "member_of", "team"): 2,
}

_TASK_TYPES = (
    "explore_flat", "explore_rough", "enter_rooms", "coverage", "manipulate",
    "semantic_search", "comm_relay", "stair_traversal", "portal_traversal",
)
_TARGET_KINDS = ("object_instance", "structure_class", "room_class")
_OPERATIONS = (
    "locate", "identify", "verify", "count", "inspect", "enter",
    "press", "pick", "place", "open", "close",
)
_LEGACY_OPERATIONS = (
    "locate", "identify", "verify", "count", "inspect", "enter", "pick",
)
_LEGACY_NODE_FEATURE_DIMS: Mapping[str, int] = {
    **NODE_FEATURE_DIMS,
    "task": 30,
    "semantic": 32,
}
_LEGACY_REQUEST_ARMS = (
    "ASSIGN_FRONTIER", "ASSIGN_STATIC", "KEEP", "HOLD",
)
_LEGACY_BINDING_FEATURE_DIM = 17
_QUANTIFIERS = ("any", "all", "at_least_one")
_FORBIDDEN_KEY_MARKERS = (
    "hidden_truth", "ground_truth", "oracle", "gt_semantic", "semantic_gt",
    "true_map", "truth_map", "navmesh", "privileged",
)


def _finite(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("non-numeric graph feature %s" % field) from exc
    if not math.isfinite(result):
        raise ValueError("non-finite graph feature %s" % field)
    return 0.0 if result == 0.0 else result


def _xy(value: Any) -> Tuple[float, float]:
    if value is None:
        return (0.0, 0.0)
    seq = tuple(value)
    if len(seq) < 2:
        return (0.0, 0.0)
    return (_finite(seq[0], field="pose.x"), _finite(seq[1], field="pose.y"))


def _one_hot(value: Any, choices: Sequence[Any]) -> list[float]:
    return [float(value == choice) for choice in choices]


def _enum_text(value: Any) -> str:
    return str(getattr(value, "value", value))


def _scan_forbidden_keys(value: Any, path: str = "cycle_result") -> None:
    """Reject explicit privileged payloads without inspecting opaque arrays."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if any(marker in lowered for marker in _FORBIDDEN_KEY_MARKERS):
                raise ValueError("hidden-truth field forbidden at %s.%s" % (path, key))
            _scan_forbidden_keys(child, "%s.%s" % (path, key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            # Dataclass rows and ndarrays are opaque policy value objects here.
            if isinstance(child, (Mapping, list, tuple)):
                _scan_forbidden_keys(child, "%s[%d]" % (path, index))


@dataclass(frozen=True)
class TypedNodeBatch:
    node_type: str
    ids: Tuple[str, ...]
    x: torch.Tensor

    def __post_init__(self) -> None:
        if self.node_type not in NODE_TYPES:
            raise ValueError("unknown node type %s" % self.node_type)
        if self.x.dtype != torch.float32 or self.x.ndim != 2:
            raise ValueError("node x must be rank-2 float32")
        if self.x.shape != (len(self.ids), NODE_FEATURE_DIMS[self.node_type]):
            raise ValueError("node tensor shape mismatch for %s" % self.node_type)
        if tuple(sorted(self.ids)) != self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("node ids must be unique and sorted")

    def canonical(self) -> Dict[str, Any]:
        return {"node_type": self.node_type, "ids": list(self.ids), "x": self.x.tolist()}


@dataclass(frozen=True)
class TypedEdgeBatch:
    src_type: str
    relation: str
    dst_type: str
    edge_index: torch.Tensor
    edge_attr: torch.Tensor

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.src_type, self.relation, self.dst_type)

    def __post_init__(self) -> None:
        if self.key not in EDGE_TYPES:
            raise ValueError("unknown edge type %r" % (self.key,))
        if self.edge_index.dtype != torch.long or self.edge_index.ndim != 2:
            raise ValueError("edge_index must be rank-2 int64")
        if self.edge_index.shape[0] != 2:
            raise ValueError("edge_index first dimension must be 2")
        if self.edge_attr.dtype != torch.float32 or self.edge_attr.ndim != 2:
            raise ValueError("edge_attr must be rank-2 float32")
        if self.edge_attr.shape != (
            self.edge_index.shape[1], EDGE_FEATURE_DIMS[self.key]
        ):
            raise ValueError("edge tensor shape mismatch for %r" % (self.key,))

    def canonical(self) -> Dict[str, Any]:
        return {
            "src_type": self.src_type,
            "relation": self.relation,
            "dst_type": self.dst_type,
            "edge_index": self.edge_index.tolist(),
            "edge_attr": self.edge_attr.tolist(),
        }


@dataclass(frozen=True)
class BindingGraphContext:
    """Stable graph references for one executable binding.

    String ids remain dispatch/provenance authority; ``x`` contains only
    permutation-safe numeric flags.  The model can therefore gather the exact
    task and target node for an assignment instead of trying to recover the
    binding from a target embedding shared by several tasks.
    """

    binding_id: str
    source_task_id: str
    target_type: str
    target_id: str
    x: torch.Tensor

    def __post_init__(self) -> None:
        if self.target_type and self.target_type not in NODE_TYPES:
            raise ValueError("unknown binding target node type %s" % self.target_type)
        if self.x.dtype != torch.float32 or self.x.shape != (len(BINDING_FEATURE_LAYOUT),):
            raise ValueError("binding context x has wrong tensor ABI")

    def canonical(self) -> Dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "source_task_id": self.source_task_id,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "x": self.x.tolist(),
        }


@dataclass(frozen=True)
class PlanHeteroGraph:
    schema_version: str
    snapshot_id: str
    node_sets: Mapping[str, TypedNodeBatch]
    edge_sets: Mapping[Tuple[str, str, str], TypedEdgeBatch]
    id_to_index: Mapping[str, Mapping[str, int]]
    assignment_features: Mapping[Tuple[str, str], torch.Tensor]
    assignment_route_features: Mapping[Tuple[str, str], torch.Tensor]
    assignment_topology_refs: Mapping[Tuple[str, str], Tuple[str, ...]]
    binding_contexts: Mapping[str, BindingGraphContext]
    provenance: Mapping[str, Any]
    graph_sha256: str
    source_schema_version: str = GRAPH_SCHEMA_VERSION
    model_graph_sha256: str = ""
    traversed_topology: Mapping[str, Any] = field(default_factory=dict)

    def canonical(self, *, include_hash: bool = True) -> Dict[str, Any]:
        if self.source_schema_version != self.schema_version:
            raise ValueError(
                "runtime-upgraded legacy graph cannot be serialized as source evidence"
            )
        body: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "provenance": dict(self.provenance),
            "node_sets": [self.node_sets[kind].canonical() for kind in NODE_TYPES],
            "edge_sets": [self.edge_sets[key].canonical() for key in EDGE_TYPES],
            "assignment_features": [
                {
                    "robot_id": key[0],
                    "binding_id": key[1],
                    "x": self.assignment_features[key].tolist(),
                }
                for key in sorted(self.assignment_features)
            ],
            "assignment_route_features": [
                {
                    "robot_id": key[0],
                    "binding_id": key[1],
                    "x": self.assignment_route_features[key].tolist(),
                    "topology_refs": list(self.assignment_topology_refs.get(key, ())),
                }
                for key in sorted(self.assignment_route_features)
            ],
            "binding_contexts": [
                self.binding_contexts[key].canonical() for key in sorted(self.binding_contexts)
            ],
        }
        if self.traversed_topology:
            body["traversed_topology"] = copy.deepcopy(dict(self.traversed_topology))
        if include_hash:
            body["graph_sha256"] = self.graph_sha256
        return body

    def to_payload(self, *, include_hash: bool = True) -> Dict[str, Any]:
        return self.canonical(include_hash=include_hash)

    def to_model_inputs(self, device: Any = None) -> Dict[str, Any]:
        move = lambda tensor: tensor.to(device) if device is not None else tensor
        return {
            "x_dict": {kind: move(self.node_sets[kind].x) for kind in NODE_TYPES},
            "edge_index_dict": {
                key: move(self.edge_sets[key].edge_index) for key in EDGE_TYPES
            },
            "edge_attr_dict": {
                key: move(self.edge_sets[key].edge_attr) for key in EDGE_TYPES
            },
            "node_ids": {kind: self.node_sets[kind].ids for kind in NODE_TYPES},
            "assignment_features": {
                key: move(value) for key, value in self.assignment_features.items()
            },
            "assignment_feature_layout": ASSIGNMENT_FEATURE_LAYOUT,
            "assignment_route_features": {
                key: move(value) for key, value in self.assignment_route_features.items()
            },
            "assignment_route_feature_layout": ASSIGNMENT_ROUTE_FEATURE_LAYOUT,
            "assignment_topology_refs": dict(self.assignment_topology_refs),
            "binding_contexts": self.binding_contexts,
            "binding_feature_layout": BINDING_FEATURE_LAYOUT,
            "graph_sha256": self.graph_sha256,
            "model_graph_sha256": self.model_graph_sha256 or self.graph_sha256,
            "source_schema_version": self.source_schema_version,
            "traversed_topology": copy.deepcopy(dict(self.traversed_topology)),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PlanHeteroGraph":
        schema_version = payload.get("schema_version")
        if schema_version == LEGACY_GRAPH_SCHEMA_VERSION:
            return _upgrade_legacy_v2_payload(payload)
        if schema_version != GRAPH_SCHEMA_VERSION:
            raise ValueError("unsupported plan heterogeneous graph schema")
        node_rows = {row["node_type"]: row for row in payload.get("node_sets", ())}
        edge_rows = {
            (row["src_type"], row["relation"], row["dst_type"]): row
            for row in payload.get("edge_sets", ())
        }
        if set(node_rows) != set(NODE_TYPES) or set(edge_rows) != set(EDGE_TYPES):
            raise ValueError("graph payload has missing or unknown typed sets")
        nodes: Dict[str, TypedNodeBatch] = {}
        for kind in NODE_TYPES:
            row = node_rows[kind]
            nodes[kind] = TypedNodeBatch(
                kind,
                tuple(str(value) for value in row["ids"]),
                torch.tensor(row["x"], dtype=torch.float32).reshape(
                    len(row["ids"]), NODE_FEATURE_DIMS[kind]
                ),
            )
        edges: Dict[Tuple[str, str, str], TypedEdgeBatch] = {}
        for key in EDGE_TYPES:
            row = edge_rows[key]
            count = len(row["edge_attr"])
            edges[key] = TypedEdgeBatch(
                *key,
                torch.tensor(row["edge_index"], dtype=torch.long).reshape(2, count),
                torch.tensor(row["edge_attr"], dtype=torch.float32).reshape(
                    count, EDGE_FEATURE_DIMS[key]
                ),
            )
        assignments: Dict[Tuple[str, str], torch.Tensor] = {}
        for row in payload.get("assignment_features", ()):
            key = (str(row["robot_id"]), str(row["binding_id"]))
            if key in assignments:
                raise ValueError("duplicate assignment feature %r" % (key,))
            value = torch.tensor(row["x"], dtype=torch.float32)
            if value.shape != (len(ASSIGNMENT_FEATURE_LAYOUT),):
                raise ValueError("assignment feature must be 8-dimensional")
            assignments[key] = value
        assignment_routes: Dict[Tuple[str, str], torch.Tensor] = {}
        assignment_topology: Dict[Tuple[str, str], Tuple[str, ...]] = {}
        for row in payload.get("assignment_route_features", ()):
            key = (str(row["robot_id"]), str(row["binding_id"]))
            if key in assignment_routes:
                raise ValueError("duplicate assignment route feature %r" % (key,))
            value = torch.tensor(row["x"], dtype=torch.float32)
            if value.shape != (len(ASSIGNMENT_ROUTE_FEATURE_LAYOUT),):
                raise ValueError("assignment route feature has wrong tensor ABI")
            assignment_routes[key] = value
            refs = tuple(sorted(str(ref) for ref in row.get("topology_refs", ())))
            if len(set(refs)) != len(refs):
                raise ValueError("assignment topology refs must be unique")
            assignment_topology[key] = refs
        contexts: Dict[str, BindingGraphContext] = {}
        for row in payload.get("binding_contexts", ()):
            context = BindingGraphContext(
                binding_id=str(row["binding_id"]),
                source_task_id=str(row.get("source_task_id", "")),
                target_type=str(row.get("target_type", "")),
                target_id=str(row.get("target_id", "")),
                x=torch.tensor(row["x"], dtype=torch.float32),
            )
            if context.binding_id in contexts:
                raise ValueError("duplicate binding context %r" % context.binding_id)
            contexts[context.binding_id] = context
        if set(assignment_routes) != set(assignments):
            raise ValueError("legacy and full assignment route tables differ")
        topology = payload.get("traversed_topology", {})
        if not isinstance(topology, Mapping):
            raise ValueError("traversed topology must be a mapping")
        validate_traversed_topology(topology)
        if topology and topology["information_cutoff"] != payload.get("provenance", {}).get("traversed_topology_cutoff"):
            raise ValueError("topology cutoff differs from graph provenance")
        graph = cls(
            schema_version=str(payload["schema_version"]),
            snapshot_id=str(payload["snapshot_id"]),
            node_sets=nodes,
            edge_sets=edges,
            id_to_index={kind: {node_id: i for i, node_id in enumerate(nodes[kind].ids)} for kind in NODE_TYPES},
            assignment_features=assignments,
            assignment_route_features=assignment_routes,
            assignment_topology_refs=assignment_topology,
            binding_contexts=contexts,
            provenance=dict(payload.get("provenance", {})),
            graph_sha256="",
            traversed_topology=copy.deepcopy(dict(topology)),
        )
        digest = canonical_sha256(graph.canonical(include_hash=False))
        supplied = str(payload.get("graph_sha256", digest))
        if supplied != digest:
            raise ValueError("graph_sha256 mismatch")
        object.__setattr__(graph, "graph_sha256", digest)
        object.__setattr__(graph, "model_graph_sha256", digest)
        return graph


def _remap_one_hot(
    values: Sequence[Any],
    old_choices: Sequence[str],
    new_choices: Sequence[str],
    *,
    field: str,
) -> list[Any]:
    if len(values) != len(old_choices):
        raise ValueError("legacy %s one-hot width mismatch" % field)
    by_name = dict(zip(old_choices, values))
    return [by_name.get(choice, 0.0) for choice in new_choices]


def _upgrade_legacy_v2_payload(payload: Mapping[str, Any]) -> PlanHeteroGraph:
    """Validate frozen v2 evidence, then adapt only its in-memory tensor ABI.

    The physical replay bundle remains content-addressed by the original v2
    semantic hash.  The returned object exposes v3 tensors to the current
    encoder while retaining that source hash for every existing manifest and
    transition check.  Runtime-upgraded objects deliberately cannot be
    serialized back as evidence.
    """

    source_body = copy.deepcopy(dict(payload))
    supplied = str(source_body.pop("graph_sha256", ""))
    source_digest = canonical_sha256(source_body)
    if supplied and supplied != source_digest:
        raise ValueError("graph_sha256 mismatch")

    upgraded = copy.deepcopy(dict(payload))
    node_rows = upgraded.get("node_sets", ())
    if not isinstance(node_rows, (list, tuple)):
        raise ValueError("legacy graph node_sets must be a sequence")
    by_type = {
        str(row.get("node_type", "")): row
        for row in node_rows
        if isinstance(row, Mapping)
    }
    if len(by_type) != len(node_rows) or set(by_type) != set(NODE_TYPES):
        raise ValueError("graph payload has missing or unknown typed sets")

    for node_type in NODE_TYPES:
        row = by_type[node_type]
        ids = row.get("ids", ())
        rows = row.get("x", ())
        if not isinstance(ids, (list, tuple)) or not isinstance(rows, (list, tuple)):
            raise ValueError("legacy graph node rows must be sequences")
        if len(ids) != len(rows):
            raise ValueError("legacy graph node id/tensor length mismatch")
        expected_width = _LEGACY_NODE_FEATURE_DIMS[node_type]
        converted = []
        for values in rows:
            if not isinstance(values, (list, tuple)) or len(values) != expected_width:
                raise ValueError(
                    "legacy node tensor shape mismatch for %s" % node_type
                )
            values = list(values)
            if node_type == "task":
                values = (
                    values[:12]
                    + _remap_one_hot(
                        values[12:19],
                        _LEGACY_OPERATIONS,
                        _OPERATIONS,
                        field="task operation",
                    )
                    + values[19:]
                )
            elif node_type == "semantic":
                values = (
                    values[:14]
                    + _remap_one_hot(
                        values[14:21],
                        _LEGACY_OPERATIONS,
                        _OPERATIONS,
                        field="semantic operation",
                    )
                    + values[21:]
                )
            converted.append(values)
        row["x"] = converted

    contexts = upgraded.get("binding_contexts", ())
    if not isinstance(contexts, (list, tuple)):
        raise ValueError("legacy graph binding_contexts must be a sequence")
    current_arms = tuple(item.value for item in REQUEST_ARM_ORDER)
    for row in contexts:
        if not isinstance(row, Mapping):
            raise ValueError("legacy binding context must be a mapping")
        values = row.get("x", ())
        if not isinstance(values, (list, tuple)) or len(values) != _LEGACY_BINDING_FEATURE_DIM:
            raise ValueError("legacy binding context x has wrong tensor ABI")
        values = list(values)
        row["x"] = (
            values[:5]
            + _remap_one_hot(
                values[5:9],
                _LEGACY_REQUEST_ARMS,
                current_arms,
                field="binding request arm",
            )
            + values[9:]
        )

    provenance = upgraded.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise ValueError("legacy graph provenance must be a mapping")
    provenance = dict(provenance)
    provenance.update(
        {
            # The 612a43d builder used this exact 32-value construction order
            # but predated the explicit layout names in serialized provenance.
            "robot_feature_layout": list(ROBOT_FEATURE_LAYOUT),
            "continuous_capability_layout": list(CAP_DIMS),
            "sensor_feature_layout": list(SENSOR_FEATURE_LAYOUT),
            "binding_feature_layout": list(BINDING_FEATURE_LAYOUT),
            "runtime_schema_adapter_id": "c3_plan_graph_v2_to_v3_612a43d_v1",
        }
    )
    upgraded["provenance"] = provenance
    upgraded["schema_version"] = GRAPH_SCHEMA_VERSION
    upgraded.pop("graph_sha256", None)
    graph = PlanHeteroGraph.from_payload(upgraded)
    model_digest = graph.graph_sha256
    object.__setattr__(graph, "graph_sha256", source_digest)
    object.__setattr__(graph, "source_schema_version", LEGACY_GRAPH_SCHEMA_VERSION)
    object.__setattr__(graph, "model_graph_sha256", model_digest)
    return graph


def graph_from_payload(payload: Mapping[str, Any]) -> PlanHeteroGraph:
    return PlanHeteroGraph.from_payload(payload)


def _make_node_batch(kind: str, rows: Mapping[str, Sequence[float]]) -> TypedNodeBatch:
    ids = tuple(sorted(rows))
    dim = NODE_FEATURE_DIMS[kind]
    values = [[_finite(v, field="%s.%s" % (kind, node_id)) for v in rows[node_id]] for node_id in ids]
    if any(len(row) != dim for row in values):
        raise ValueError("feature width mismatch for node type %s" % kind)
    tensor = torch.tensor(values, dtype=torch.float32) if values else torch.empty((0, dim), dtype=torch.float32)
    return TypedNodeBatch(kind, ids, tensor)


def _make_edge_batch(
    key: Tuple[str, str, str],
    rows: Iterable[Tuple[str, str, Sequence[float]]],
    index: Mapping[str, Mapping[str, int]],
) -> TypedEdgeBatch:
    dim = EDGE_FEATURE_DIMS[key]
    ordered = sorted(rows, key=lambda row: (row[0], row[1], tuple(float(v) for v in row[2])))
    pairs: list[list[int]] = [[], []]
    attrs: list[list[float]] = []
    for src_id, dst_id, attr in ordered:
        if src_id not in index[key[0]] or dst_id not in index[key[2]]:
            raise ValueError("edge %r references missing node" % (key,))
        values = [_finite(v, field="edge.%s" % key[1]) for v in attr]
        if len(values) != dim:
            raise ValueError("feature width mismatch for edge type %r" % (key,))
        pairs[0].append(index[key[0]][src_id])
        pairs[1].append(index[key[2]][dst_id])
        attrs.append(values)
    edge_index = torch.tensor(pairs, dtype=torch.long) if attrs else torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(attrs, dtype=torch.float32) if attrs else torch.empty((0, dim), dtype=torch.float32)
    return TypedEdgeBatch(*key, edge_index, edge_attr)


def _route_lookup(snapshot: PlanningSnapshot) -> Tuple[Dict[Tuple[str, str], RouteFacts], str]:
    rows = getattr(snapshot, "robot_binding_routes", ())
    result: Dict[Tuple[str, str], RouteFacts] = {}
    for row in rows:
        if isinstance(row, Mapping):
            robot_id, binding_id, route = row["robot_id"], row["binding_id"], row["route"]
        elif isinstance(row, tuple) and len(row) == 3:
            robot_id, binding_id, route = row
        else:
            robot_id, binding_id, route = row.robot_id, row.binding_id, row.route
        key = (str(robot_id), str(binding_id))
        if key in result:
            raise ValueError("duplicate robot-binding route %r" % (key,))
        result[key] = route
    return result, ("per_robot" if result else "legacy_binding_global_probe")


class PlanHeteroGraphBuilder:
    """Build the deterministic policy graph for one unified cutoff."""

    def build(
        self,
        snapshot: PlanningSnapshot,
        cycle_result: Mapping[str, Any],
        mission: Optional[MissionTask] = None,
    ) -> PlanHeteroGraph:
        _scan_forbidden_keys(cycle_result)
        mission = mission or cycle_result.get("mission")
        robot_snapshot = cycle_result["robot_snapshot"]
        frontiers = tuple(cycle_result.get("frontier_patches", ()))
        observed_bindings = tuple(cycle_result.get("bindings", ()))
        semantic_belief = cycle_result["semantic_belief"]
        memory = cycle_result.get("route_memory", {})
        cutoff = _finite(
            getattr(cycle_result.get("decision_snapshot"), "information_cutoff", 0.0),
            field="information_cutoff",
        )

        node_rows: Dict[str, Dict[str, Sequence[float]]] = {kind: {} for kind in NODE_TYPES}
        edge_rows: Dict[Tuple[str, str, str], list[Tuple[str, str, Sequence[float]]]] = {
            key: [] for key in EDGE_TYPES
        }

        capability_by_id = {row.robot_id: row for row in snapshot.robots}
        recent = memory.get("robot_recent_keyframes", {})
        robot_pose: Dict[str, Tuple[float, float]] = {}
        for row in sorted(robot_snapshot.robots, key=lambda item: item[0]):
            robot_id, _embodiment, x, y, battery, alive = row
            if robot_id not in capability_by_id:
                raise ValueError("world-state robot absent from PlanningSnapshot: %s" % robot_id)
            cap = capability_by_id[robot_id]
            frames = tuple(recent.get(robot_id, ()))
            totals = self._robot_history_summary(frames)
            continuous = tuple(getattr(cap, "continuous_capability", ()) or ())
            sensor = tuple(getattr(cap, "sensor_profile", ()) or ())
            if continuous and len(continuous) != CAPABILITY_DIMS:
                raise ValueError("continuous_capability must have 6 dimensions")
            if sensor and len(sensor) != SENSOR_DIMS:
                raise ValueError("sensor_profile must have 4 dimensions")
            continuous_values = [
                _finite(v, field="continuous_capability") for v in continuous
            ] if continuous else [0.0] * CAPABILITY_DIMS
            sensor_values = [
                _finite(v, field="sensor_profile") for v in sensor
            ] if sensor else [0.0] * SENSOR_DIMS
            robot_pose[robot_id] = (_finite(x, field="robot.x"), _finite(y, field="robot.y"))
            values = [
                robot_pose[robot_id][0], robot_pose[robot_id][1], _finite(battery, field="battery") / 100.0,
                float(bool(alive)), float(cap.supports_l2_structure), float(cap.supports_open_vocab_instance),
                float(cap.supports_dual_arm_grasp), _finite(cap.manip_reach, field="manip_reach"),
            ] + continuous_values + sensor_values + totals + [1.0]
            node_rows["robot"][robot_id] = values

        frontier_by_id = {p.patch_id: p for p in frontiers}
        attempts = memory.get("frontier_attempt_memory", {})
        for patch in sorted(frontiers, key=lambda p: p.patch_id):
            mem = attempts.get(patch.lineage_id, {})
            count = _finite(mem.get("attempt_count", 0), field="attempt_count")
            last = mem.get("last_attempt_tick")
            node_rows["frontier"][patch.patch_id] = [
                patch.centroid_xy[0], patch.centroid_xy[1], patch.cell_count, patch.pocket_cell_count,
                patch.pocket_cell_count / max(1.0, float(patch.cell_count)), patch.floor,
                *_one_hot(patch.status, ("open", "resolved", "lost")), patch.revision_born,
                max(0.0, float(snapshot.revision - patch.revision_born)), count,
                len(mem.get("robots", {})), mem.get("coverage_delta_m2", 0.0),
                mem.get("progress_delta_m", 0.0), mem.get("failure_count", 0.0),
                (max(0.0, cutoff - float(last)) if last is not None else 0.0), 1.0,
            ]

        observed_source_ids = {str(b.source_task_id) for b in observed_bindings if b.source_task_id}
        mission_tasks = {task.task_id: task for task in mission.subtasks} if mission is not None else {}
        task_ids = sorted(set(mission_tasks) | observed_source_ids)
        binding_count = {task_id: 0 for task_id in task_ids}
        for binding in observed_bindings:
            if binding.source_task_id:
                binding_count[str(binding.source_task_id)] = binding_count.get(str(binding.source_task_id), 0) + 1
        for task_id in task_ids:
            node_rows["task"][task_id] = self._task_features(mission_tasks.get(task_id), binding_count[task_id])

        regions = tuple(semantic_belief.room_hypotheses)
        region_pose: Dict[str, Tuple[float, float]] = {}
        for region in sorted(regions, key=lambda r: r.room_hypothesis_id):
            rid = region.room_hypothesis_id
            region_pose[rid] = _xy(region.interior_centroid_xy)
            node_rows["region"][rid] = [
                *region_pose[rid], region.interior_cell_count, float(region.entered),
                float(region.belief_accessible), region.version,
                float(bool(region.entry_evidence_sha)), float(bool(region.accessibility_evidence_sha)),
                float(region.evidence_source == "delivered_belief"), 1.0,
            ]

        topology = memory.get("topology_edge_memory", {})
        portal_pose: Dict[str, Tuple[float, float]] = {}
        for portal in sorted(
            semantic_belief.stair_portals, key=lambda row: row.portal_id
        ):
            portal_pose[portal.portal_id] = portal.entry_xy
            node_rows["portal"][portal.portal_id] = [
                0.0,
                float(len(portal.traversal_verified_by_embodiment)),
                float(portal.entry_floor),
                float(portal.exit_floor),
                float(portal.riser_height_m),
                math.dist(portal.entry_xyz, portal.exit_xyz),
                float(portal.step_count),
                0.0,
                float(portal.geometry_verified),
                float(portal.discovered),
                0.0,
                1.0,
            ]
        for portal_id in sorted(topology):
            mem = topology[portal_id]
            history_features = [
                mem.get("traversal_count", 0), len(mem.get("robots", {})),
                mem.get("first_tick") or 0, mem.get("last_tick") or 0,
                mem.get("min_clearance_m") or 0.0, mem.get("path_length_m", 0.0),
                mem.get("coverage_delta_m2", 0.0), mem.get("energy_delta", 0.0),
                mem.get("contact_count", 0), mem.get("zero_motion_s", 0.0),
                mem.get("failure_count", 0), 1.0,
            ]
            if portal_id in node_rows["portal"]:
                node_rows["portal"][portal_id][0] = history_features[0]
                node_rows["portal"][portal_id][8] = history_features[8]
                node_rows["portal"][portal_id][9] = history_features[9]
                node_rows["portal"][portal_id][10] = history_features[10]
            else:
                node_rows["portal"][portal_id] = history_features

        associations_by_track: Dict[str, int] = {}
        query_tracks: Dict[str, set[str]] = {}
        for assoc in semantic_belief.associations:
            associations_by_track[assoc.global_track_id] = associations_by_track.get(assoc.global_track_id, 0) + 1
            query_tracks.setdefault(assoc.query_id, set()).add(assoc.global_track_id)
        semantic_pose: Dict[str, Tuple[float, float]] = {}
        track_node_id: Dict[str, str] = {}
        for track in sorted(semantic_belief.tracks, key=lambda t: t.global_track_id):
            sid = track.global_track_id
            # world-state's canonical GlobalSemanticTrack ids already use the
            # ``track:...`` namespace.  Prefix only legacy bare ids; otherwise
            # PlanAction.target_id cannot resolve the graph node at training
            # or online inference time (``track:track:...``).
            node_id = sid if sid.startswith("track:") else "track:%s" % sid
            track_node_id[sid] = node_id
            semantic_pose[node_id] = _xy(track.pose_xy)
            age = max(0.0, cutoff - float(track.last_capture_time))
            node_rows["semantic"][node_id] = [
                0.0, 1.0, *semantic_pose[node_id], track.confidence, track.track_version,
                *_one_hot(track.status, ("TENTATIVE", "CONFIRMED", "LOST", "SUPERSEDED", "ATTACHED", "NONE", "ACTIVE", "BLOCKED")),
                *_one_hot(None, _OPERATIONS), 0.0, 0.0, 0.0, 0.0,
                track.first_capture_time, track.last_capture_time, age,
                max(0.0, track.last_capture_time - track.first_capture_time),
                len(track.evidence_refs), len(track.observer_ids), 1.0,
            ]
        query_node_id: Dict[str, str] = {}
        query_states = {}
        for binding in snapshot.bindings:
            if binding.semantic_query is not None:
                query_states[binding.semantic_query.query_id] = binding.semantic_query
        for query_id, query in sorted(query_states.items()):
            node_id = "query:%s" % query_id
            query_node_id[query_id] = node_id
            status = getattr(query.status, "value", str(query.status))
            route_status = getattr(query.route_status, "value", str(query.route_status))
            node_rows["semantic"][node_id] = [
                1.0, 0.0, 0.0, 0.0, 0.0, query.query_generation,
                *_one_hot(status, ("TENTATIVE", "CONFIRMED", "LOST", "SUPERSEDED", "ATTACHED", "NONE", "ACTIVE", "BLOCKED")),
                *_one_hot(query.operation, _OPERATIONS), float(query.requires_open_vocab),
                float(query.object_semantics_enabled), float(route_status == "READY"),
                query.search_epoch, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]

        history_owner: Dict[str, str] = {}
        history_topology: Dict[str, Tuple[str, ...]] = {}
        for robot_id in sorted(recent):
            frames = sorted(recent[robot_id], key=lambda row: (int(row.get("decision_tick_id", 0)), canonical_sha256(row)))
            latest_tick = max((int(row.get("decision_tick_id", 0)) for row in frames), default=0)
            for ordinal, frame in enumerate(frames):
                hid = "history:%s:%s:%d" % (robot_id, frame.get("decision_tick_id", 0), ordinal)
                history_owner[hid] = robot_id
                refs = tuple(sorted(set(str(ref) for ref in frame.get("topology_edge_ids", ()))))
                history_topology[hid] = refs
                node_rows["history"][hid] = self._history_features(
                    frame,
                    ordinal=ordinal,
                    count=len(frames),
                    latest_tick=latest_tick,
                    current_pose=robot_pose.get(robot_id, (0.0, 0.0)),
                    information_cutoff=cutoff,
                )

        node_rows["team"]["team"] = [
            len(node_rows["robot"]), sum(1.0 for v in node_rows["robot"].values() if v[3] > 0.5),
            len(node_rows["frontier"]), len(node_rows["task"]), len(node_rows["region"]),
            len(node_rows["portal"]), len(node_rows["semantic"]), len(node_rows["history"]),
            float(bool(cycle_result.get("object_semantics_enabled", False))), snapshot.revision,
            cutoff, 1.0,
        ]

        node_sets = {kind: _make_node_batch(kind, node_rows[kind]) for kind in NODE_TYPES}
        index = {kind: {node_id: i for i, node_id in enumerate(node_sets[kind].ids)} for kind in NODE_TYPES}

        pair_link_evidence = (
            cycle_result["pair_link_evidence"]
            if "pair_link_evidence" in cycle_result
            else memory.get("pair_link_evidence")
        )
        communication_mode, communication_pair_count = self._communication_edges(
            edge_rows,
            robot_pose,
            capability_by_id,
            pair_link_evidence=pair_link_evidence,
            information_cutoff=cutoff,
        )
        route_map, route_mode = _route_lookup(snapshot)
        binding_contexts = self._binding_contexts(
            snapshot,
            observed_bindings,
            node_rows,
            query_node_id,
            track_node_id,
        )
        assignment_route_features, assignment_topology_refs = self._assignment_route_features(
            snapshot,
            route_map,
            binding_contexts,
            robot_pose,
            frontier_by_id,
            region_pose,
            semantic_pose,
            portal_pose,
        )
        self._route_edges(
            edge_rows,
            snapshot,
            observed_bindings,
            frontier_by_id,
            assignment_route_features,
        )
        self._binding_edges(edge_rows, observed_bindings, query_tracks, query_node_id, track_node_id)
        self._spatial_edges(edge_rows, frontier_by_id, semantic_pose, region_pose)
        self._history_edges(edge_rows, history_owner, history_topology, topology)
        self._semantic_observer_edges(edge_rows, semantic_belief.tracks, node_rows["robot"], track_node_id)
        if mission is not None:
            for before, after in sorted(mission.precedence):
                edge_rows[("task", "precedes", "task")].append((before, after, [1.0]))
            for task in sorted(mission.subtasks, key=lambda t: t.task_id):
                if task.supporter_of:
                    edge_rows[("task", "supports", "task")].append((task.task_id, task.supporter_of, [1.0]))
        for robot_id in sorted(node_rows["robot"]):
            alive = float(capability_by_id[robot_id].alive)
            edge_rows[("team", "contains", "robot")].append(("team", robot_id, [alive, 1.0]))
            edge_rows[("robot", "member_of", "team")].append((robot_id, "team", [alive, 1.0]))

        edge_sets = {key: _make_edge_batch(key, edge_rows[key], index) for key in EDGE_TYPES}
        assignment_features = {
            key: torch.tensor(
                [
                    route.distance_m,
                    route.clearance_m,
                    route.required_clearance_m,
                    route.repeat_ratio,
                    route.backtrack_ratio,
                    route.progress_per_meter,
                    float(route.stalled),
                    float(route.deadlock_cycle),
                ],
                dtype=torch.float32,
            )
            for key, route in sorted(route_map.items())
        }
        provenance = {
            "policy_visible_only": True,
            "decision_snapshot_id": snapshot.snapshot_id,
            "observed_world_state_id": getattr(cycle_result.get("decision_snapshot"), "decision_snapshot_id", ""),
            "map_evidence_id": getattr(cycle_result.get("map_evidence"), "map_evidence_id", ""),
            "semantic_belief_id": snapshot.semantic_belief_id,
            "route_memory_id": snapshot.route_memory_id,
            "route_feature_mode": route_mode,
            "legacy_assignment_feature_mode": "probe_compatibility_only",
            "assignment_feature_layout": list(ASSIGNMENT_FEATURE_LAYOUT),
            "assignment_route_feature_layout": list(ASSIGNMENT_ROUTE_FEATURE_LAYOUT),
            "binding_feature_layout": list(BINDING_FEATURE_LAYOUT),
            "robot_feature_layout": list(ROBOT_FEATURE_LAYOUT),
            "continuous_capability_layout": list(CAP_DIMS),
            "sensor_feature_layout": list(SENSOR_FEATURE_LAYOUT),
            "history_feature_layout": list(HISTORY_FEATURE_LAYOUT),
            "communication_feature_layout": list(COMM_EDGE_FEATURE_LAYOUT),
            "communication_feature_mode": communication_mode,
            "communication_observed_pair_count": communication_pair_count,
        }
        topology = memory.get("traversed_topology", {})
        validate_traversed_topology(topology)
        if topology:
            if topology["information_cutoff"] != cutoff:
                raise ValueError("topology is not from the decision cutoff")
            provenance["traversed_topology_cutoff"] = cutoff
        graph = PlanHeteroGraph(
            GRAPH_SCHEMA_VERSION,
            snapshot.snapshot_id,
            node_sets,
            edge_sets,
            index,
            assignment_features,
            assignment_route_features,
            assignment_topology_refs,
            binding_contexts,
            provenance,
            "",
            traversed_topology=copy.deepcopy(dict(topology)),
        )
        digest = canonical_sha256(graph.canonical(include_hash=False))
        object.__setattr__(graph, "graph_sha256", digest)
        object.__setattr__(graph, "model_graph_sha256", digest)
        return graph

    @staticmethod
    def _robot_history_summary(frames: Sequence[Mapping[str, Any]]) -> list[float]:
        if not frames:
            return [0.0] * 13
        def total(name: str) -> float:
            return sum(_finite(row.get(name, 0.0), field=name) for row in frames)
        clearances = [_finite(row.get("min_body_clearance_m", 0.0), field="clearance") for row in frames]
        failures = sum(row.get("status") not in ("completed", "running") for row in frames)
        last_start, last_end = _xy(frames[-1].get("start_pose_world")), _xy(frames[-1].get("end_pose_world"))
        return [
            float(len(frames)), total("path_length_m"), total("goal_progress_delta_m"),
            total("delivered_coverage_delta_m2"), total("energy_delta"), total("comm_event_delta"),
            min(clearances), total("contact_count"), total("nonzero_control_zero_motion_s"),
            failures / float(len(frames)), last_end[0] - last_start[0], last_end[1] - last_start[1],
            total("unknown_path_ratio") / float(len(frames)),
        ]

    @staticmethod
    def _history_features(
        row: Mapping[str, Any],
        *,
        ordinal: int,
        count: int,
        latest_tick: int,
        current_pose: Tuple[float, float],
        information_cutoff: float,
    ) -> list[float]:
        start, end = _xy(row.get("start_pose_world")), _xy(row.get("end_pose_world"))
        status = row.get("status")
        decision_tick = int(row.get("decision_tick_id", 0))
        physics_begin = int(row.get("physics_tick_begin", 0))
        physics_end = int(row.get("physics_tick_end", physics_begin))
        capture = row.get("capture_time")
        commit = row.get("local_commit_time")
        has_capture = capture is not None
        capture_age = (
            max(0.0, information_cutoff - _finite(capture, field="capture_time"))
            if has_capture else 0.0
        )
        delivery_lag = (
            max(
                0.0,
                _finite(commit, field="local_commit_time")
                - _finite(capture, field="capture_time"),
            )
            if has_capture and commit is not None else 0.0
        )
        relative_x = current_pose[0] - end[0]
        relative_y = current_pose[1] - end[1]
        return [
            *start, *end, end[0] - start[0], end[1] - start[1],
            row.get("path_length_m", 0.0), row.get("goal_progress_delta_m", 0.0),
            row.get("delivered_coverage_delta_m2", 0.0), row.get("energy_delta", 0.0),
            row.get("comm_event_delta", 0.0), row.get("min_body_clearance_m", 0.0),
            row.get("mean_body_clearance_m", 0.0), row.get("unknown_path_ratio", 0.0),
            row.get("contact_count", 0.0), row.get("nonzero_control_zero_motion_s", 0.0),
            float(status == "completed"), float(status == "running"),
            float(status not in ("completed", "running")), 1.0,
            decision_tick, physics_begin, physics_end, ordinal,
            ordinal / float(max(1, count - 1)), max(0, latest_tick - decision_tick),
            relative_x, relative_y, math.hypot(relative_x, relative_y),
            max(0, physics_end - physics_begin), capture_age, delivery_lag,
            float(has_capture), len(tuple(row.get("topology_edge_ids", ()))),
        ]

    @staticmethod
    def _task_features(task: Any, bindings: int) -> list[float]:
        if task is None:
            return [0.0] * (NODE_FEATURE_DIMS["task"] - 2) + [
                float(bindings),
                1.0,
            ]
        goal = task.semantic_goal
        values = _one_hot(task.task_type, _TASK_TYPES)
        values += _one_hot(goal.target_kind if goal else None, _TARGET_KINDS)
        values += _one_hot(goal.operation if goal else None, _OPERATIONS)
        values += _one_hot(goal.quantifier if goal else None, _QUANTIFIERS)
        values += [
            task.priority / 3.0, float(task.floor is not None), float(task.floor or 0),
            float(task.coalition_required), float(task.coverage_target_pct or 0) / 100.0,
            float(goal is not None), float(task.supporter_of is not None), float(bindings),
        ]
        return values

    @staticmethod
    def _communication_edges(
        out,
        poses,
        caps,
        *,
        pair_link_evidence: Any,
        information_cutoff: float,
    ) -> Tuple[str, int]:
        """Materialize only delivered pair evidence, or an explicit probe fallback.

        The fallback carries geometry and roster state but sets
        ``observed_pair_link=0``.  It must never be interpreted as a measured
        communication link.
        """

        relation = ("robot", "communicates", "robot")
        if pair_link_evidence is None:
            for src in sorted(poses):
                for dst in sorted(poses):
                    if src == dst:
                        continue
                    dx = poses[dst][0] - poses[src][0]
                    dy = poses[dst][1] - poses[src][1]
                    out[relation].append(
                        (
                            src,
                            dst,
                            [
                                dx, dy, math.hypot(dx, dy), 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, float(caps[src].alive),
                                float(caps[dst].alive), 1.0,
                            ],
                        )
                    )
            return "geometry_roster_probe_fallback", 0

        if isinstance(pair_link_evidence, Mapping) and "rows" in pair_link_evidence:
            raw_rows = tuple(pair_link_evidence["rows"])
        elif isinstance(pair_link_evidence, Mapping):
            expanded = []
            for key, value in pair_link_evidence.items():
                if not isinstance(key, tuple) or len(key) != 2 or not isinstance(value, Mapping):
                    raise ValueError("pair_link_evidence mapping must use (src,dst) keys")
                expanded.append({**value, "src_robot_id": key[0], "dst_robot_id": key[1]})
            raw_rows = tuple(expanded)
        elif isinstance(pair_link_evidence, (list, tuple)):
            raw_rows = tuple(pair_link_evidence)
        else:
            raise ValueError("pair_link_evidence must be rows or a pair mapping")

        latest: Dict[Tuple[str, str], Tuple[float, Mapping[str, Any]]] = {}
        for raw in raw_rows:
            if not isinstance(raw, Mapping):
                raise ValueError("pair link row must be a mapping")
            src = str(raw.get("src_robot_id", raw.get("source_robot_id", raw.get("src", ""))))
            dst = str(raw.get("dst_robot_id", raw.get("target_robot_id", raw.get("dst", ""))))
            if src == dst or src not in poses or dst not in poses:
                raise ValueError("pair link row references invalid robot pair")
            delivered_at = raw.get(
                "delivery_time", raw.get("delivered_at", raw.get("information_cutoff", 0.0))
            )
            delivered_at = _finite(delivered_at, field="pair_link.delivery_time")
            if delivered_at > information_cutoff:
                continue
            capture_at = _finite(
                raw.get("capture_time", raw.get("timestamp", delivered_at)),
                field="pair_link.capture_time",
            )
            order = (capture_at, canonical_sha256(raw))
            previous = latest.get((src, dst))
            if previous is None or order > (previous[0], canonical_sha256(previous[1])):
                latest[(src, dst)] = (capture_at, raw)

        for (src, dst), (capture_at, raw) in sorted(latest.items()):
            dx = poses[dst][0] - poses[src][0]
            dy = poses[dst][1] - poses[src][1]
            out[relation].append(
                (
                    src,
                    dst,
                    [
                        dx,
                        dy,
                        math.hypot(dx, dy),
                        float(bool(raw.get("available", raw.get("connected", False)))),
                        _finite(raw.get("rssi_dbm", 0.0), field="pair_link.rssi_dbm"),
                        _finite(raw.get("packet_loss", 0.0), field="pair_link.packet_loss"),
                        _finite(raw.get("bandwidth_mbps", 0.0), field="pair_link.bandwidth_mbps"),
                        _finite(raw.get("latency_s", 0.0), field="pair_link.latency_s"),
                        max(0.0, information_cutoff - capture_at),
                        1.0,
                        float(caps[src].alive),
                        float(caps[dst].alive),
                        1.0,
                    ],
                )
            )
        return "delivered_pair_link_evidence_v1", len(latest)

    @staticmethod
    def _binding_contexts(
        snapshot,
        observed_bindings,
        node_rows,
        query_node_id,
        track_node_id,
    ) -> Dict[str, BindingGraphContext]:
        observed_by_id = {row.binding_id: row for row in observed_bindings}
        result: Dict[str, BindingGraphContext] = {}
        for binding in sorted(snapshot.bindings, key=lambda row: row.binding_id):
            raw = observed_by_id.get(binding.binding_id)
            source_task_id = str(getattr(raw, "source_task_id", "") or "")
            target_type = ""
            target_id = ""
            if raw is not None and getattr(raw, "patch_id", None) in node_rows["frontier"]:
                target_type, target_id = "frontier", str(raw.patch_id)
            elif raw is not None and getattr(raw, "static_goal_ref", None) is not None:
                ref = raw.static_goal_ref
                if ref.provider_kind == "room_hypothesis" and ref.ref_id in node_rows["region"]:
                    target_type, target_id = "region", str(ref.ref_id)
                elif ref.provider_kind == "semantic_track":
                    candidate = track_node_id.get(ref.ref_id)
                    if candidate in node_rows["semantic"]:
                        target_type, target_id = "semantic", str(candidate)
            if not target_type and raw is not None and getattr(raw, "query_id", None):
                candidate = query_node_id.get(raw.query_id)
                if candidate in node_rows["semantic"]:
                    target_type, target_id = "semantic", str(candidate)
            if not target_type:
                for kind in ("frontier", "region", "portal", "semantic"):
                    if binding.target_id in node_rows[kind]:
                        target_type, target_id = kind, str(binding.target_id)
                        break
            kind = _enum_text(binding.kind).upper()
            arm = _enum_text(binding.request_arm).upper()
            feature_kind = "STATIC" if kind == "PORTAL" else kind
            request_arm = RequestArm(arm)
            feature_arm = REQUEST_ARM_FEATURE_ALIAS.get(
                request_arm, request_arm
            ).value
            x = torch.tensor(
                _one_hot(
                    feature_kind,
                    ("FRONTIER", "STATIC", "RECOVERY", "ROOM", "SEMANTIC_TRACK"),
                )
                + _one_hot(
                    feature_arm, tuple(item.value for item in REQUEST_ARM_ORDER)
                )
                + [
                    float(binding.precedence_ready),
                    float(binding.hard_ready),
                    float(binding.coalition_required),
                    float(binding.requires_open_vocab),
                    float(binding.requires_dual_arm_grasp),
                    binding.min_manip_reach,
                    float(bool(binding.conflict_key)),
                    1.0,
                ],
                dtype=torch.float32,
            )
            result[binding.binding_id] = BindingGraphContext(
                binding.binding_id, source_task_id, target_type, target_id, x
            )
        return result

    @staticmethod
    def _assignment_route_features(
        snapshot,
        route_map,
        binding_contexts,
        robot_pose,
        frontiers,
        region_pose,
        semantic_pose,
        portal_pose,
    ) -> Tuple[Dict[Tuple[str, str], torch.Tensor], Dict[Tuple[str, str], Tuple[str, ...]]]:
        bindings = {row.binding_id: row for row in snapshot.bindings}
        robots = {row.robot_id: row for row in snapshot.robots}
        target_poses = {
            "frontier": {key: _xy(value.centroid_xy) for key, value in frontiers.items()},
            "region": region_pose,
            "semantic": semantic_pose,
            "portal": portal_pose,
        }
        result: Dict[Tuple[str, str], torch.Tensor] = {}
        topology_refs: Dict[Tuple[str, str], Tuple[str, ...]] = {}
        for key, route in sorted(route_map.items()):
            robot_id, binding_id = key
            if robot_id not in robots or binding_id not in bindings:
                raise ValueError("route table references unknown robot/binding %r" % (key,))
            robot, binding = robots[robot_id], bindings[binding_id]
            context = binding_contexts[binding_id]
            target_pose = target_poses.get(context.target_type, {}).get(context.target_id)
            if target_pose is None:
                dx = dy = euclidean = 0.0
            else:
                dx = target_pose[0] - robot_pose[robot_id][0]
                dy = target_pose[1] - robot_pose[robot_id][1]
                euclidean = math.hypot(dx, dy)
            route_ok, _ = check_route_gate(binding, snapshot.reservations, route_override=route)
            cap_ok, _ = check_capability(robot, binding)
            sem_ok, _ = check_semantic_gate(robot, binding)
            result[key] = torch.tensor(
                [
                    dx, dy, euclidean, route.distance_m, route.clearance_m,
                    route.required_clearance_m, route.repeat_ratio, route.backtrack_ratio,
                    route.progress_per_meter, float(route.stalled), float(route.deadlock_cycle),
                    float(route.delivered), float(route.discovered_portal), float(route.quarantine),
                    float(route_ok), float(cap_ok), float(sem_ok),
                    float(binding.precedence_ready), float(binding.hard_ready),
                    float(binding.coalition_required), float(robot.alive),
                    float(route.corridor_id is not None), float(route.direction), 1.0, 1.0,
                ],
                dtype=torch.float32,
            )
            topology_refs[key] = tuple(
                sorted(
                    {
                        *(str(value) for value in route.portal_lineage),
                        *(
                            (str(route.corridor_id),)
                            if route.corridor_id is not None
                            else ()
                        ),
                    }
                )
            )
        return result, topology_refs

    @staticmethod
    def _route_edges(
        out, snapshot, observed_bindings, frontier_by_id, assignment_route_features
    ) -> None:
        observed_by_id = {row.binding_id: row for row in observed_bindings}
        for binding in sorted(snapshot.bindings, key=lambda row: row.binding_id):
            raw = observed_by_id.get(binding.binding_id)
            if raw is None:
                continue
            if raw.patch_id not in frontier_by_id:
                continue
            target_id = frontier_by_id[raw.patch_id].patch_id
            for robot in sorted(snapshot.robots, key=lambda row: row.robot_id):
                if not robot.alive:
                    continue
                feature = assignment_route_features.get((robot.robot_id, binding.binding_id))
                if feature is None:
                    # Production action generation also fails closed on a
                    # missing robot/binding route.  The learned graph must not
                    # resurrect a binding-global compatibility route.
                    continue
                out[("robot", "route_to", "frontier")].append(
                    (robot.robot_id, target_id, feature.tolist())
                )

    @staticmethod
    def _binding_edges(out, bindings, query_tracks, query_node_id, track_node_id) -> None:
        for binding in sorted(bindings, key=lambda row: row.binding_id):
            if not binding.source_task_id:
                continue
            attr = [float(binding.kind == "semantic_search_patch"), float(binding.kind == "room_entry"), float(binding.kind == "static_goal"), float(bool(binding.conflict_key)), 1.0]
            if binding.patch_id:
                out[("task", "binds", "frontier")].append((binding.source_task_id, binding.patch_id, attr))
                out[("frontier", "bound_by", "task")].append((binding.patch_id, binding.source_task_id, attr))
            if binding.static_goal_ref is not None:
                if binding.static_goal_ref.provider_kind == "room_hypothesis":
                    out[("task", "binds", "region")].append((binding.source_task_id, binding.static_goal_ref.ref_id, attr))
                    out[("region", "bound_by", "task")].append((binding.static_goal_ref.ref_id, binding.source_task_id, attr))
                elif binding.static_goal_ref.provider_kind == "semantic_track":
                    node_id = track_node_id.get(binding.static_goal_ref.ref_id)
                    if node_id is not None:
                        out[("task", "binds", "semantic")].append((binding.source_task_id, node_id, attr))
                        out[("semantic", "bound_by", "task")].append((node_id, binding.source_task_id, attr))
            if binding.query_id:
                if binding.query_id in query_node_id:
                    out[("task", "binds", "semantic")].append((binding.source_task_id, query_node_id[binding.query_id], attr))
                    out[("semantic", "bound_by", "task")].append((query_node_id[binding.query_id], binding.source_task_id, attr))
                for track_id in sorted(query_tracks.get(binding.query_id, ())):
                    if track_id in track_node_id:
                        out[("task", "binds", "semantic")].append((binding.source_task_id, track_node_id[track_id], attr))
                        out[("semantic", "bound_by", "task")].append((track_node_id[track_id], binding.source_task_id, attr))

    @staticmethod
    def _spatial_edges(out, frontiers, semantic_pose, region_pose) -> None:
        if not region_pose:
            return
        def nearest(pose):
            return min(region_pose, key=lambda rid: ((pose[0]-region_pose[rid][0])**2 + (pose[1]-region_pose[rid][1])**2, rid))
        for fid, frontier in sorted(frontiers.items()):
            pose, rid = _xy(frontier.centroid_xy), nearest(frontier.centroid_xy)
            dx, dy = region_pose[rid][0]-pose[0], region_pose[rid][1]-pose[1]
            out[("frontier", "spatial_in", "region")].append((fid, rid, [dx, dy, math.hypot(dx, dy), 1.0]))
            out[("region", "contains_frontier", "frontier")].append((rid, fid, [-dx, -dy, math.hypot(dx, dy), 1.0]))
        for sid, pose in sorted(semantic_pose.items()):
            rid = nearest(pose)
            dx, dy = region_pose[rid][0]-pose[0], region_pose[rid][1]-pose[1]
            out[("semantic", "spatial_in", "region")].append((sid, rid, [dx, dy, math.hypot(dx, dy), 1.0]))
            out[("region", "contains_semantic", "semantic")].append((rid, sid, [-dx, -dy, math.hypot(dx, dy), 1.0]))

    @staticmethod
    def _history_edges(out, history_owner, history_topology, topology) -> None:
        histories_by_robot: Dict[str, list[str]] = {}
        for hid, robot in history_owner.items():
            histories_by_robot.setdefault(robot, []).append(hid)
            out[("robot", "has_history", "history")].append((robot, hid, [1.0, 1.0, 1.0]))
            out[("history", "history_of", "robot")].append((hid, robot, [1.0, 1.0, 1.0]))
        for portal_id, mem in sorted(topology.items()):
            for robot, count in sorted(mem.get("robots", {}).items()):
                attr = [count, mem.get("failure_count", 0), mem.get("min_clearance_m") or 0.0, 1.0]
                out[("robot", "traversed", "portal")].append((robot, portal_id, attr))
                out[("portal", "traversed_by", "robot")].append((portal_id, robot, attr))
        for hid, refs in sorted(history_topology.items()):
            for portal_id in refs:
                if portal_id not in topology:
                    raise ValueError("history references absent delivered topology edge %s" % portal_id)
                mem = topology[portal_id]
                robot = history_owner[hid]
                count = mem.get("robots", {}).get(robot, 0)
                attr = [count, mem.get("failure_count", 0), mem.get("min_clearance_m") or 0.0, 1.0]
                out[("history", "traversed", "portal")].append((hid, portal_id, attr))
                out[("portal", "traversed_by_history", "history")].append((portal_id, hid, attr))

    @staticmethod
    def _semantic_observer_edges(out, tracks, robot_rows, track_node_id) -> None:
        for track in sorted(tracks, key=lambda row: row.global_track_id):
            for robot_id in sorted(set(track.observer_ids)):
                if robot_id in robot_rows:
                    out[("robot", "observed", "semantic")].append((robot_id, track_node_id[track.global_track_id], [track.confidence, 1.0, 1.0]))


def build_plan_hetero_graph(
    snapshot: PlanningSnapshot,
    cycle_result: Mapping[str, Any],
    mission: Optional[MissionTask] = None,
) -> PlanHeteroGraph:
    return PlanHeteroGraphBuilder().build(snapshot, cycle_result, mission=mission)


# Short alias for integration callers.
build_hetero_graph = build_plan_hetero_graph
