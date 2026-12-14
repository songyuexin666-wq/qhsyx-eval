"""Topology derived exclusively from delivered, actually executed polylines.

Positions use world XYZ (Y is height). Floors are supplied by the execution
producer, never inferred from a hidden navigation mesh here. No proximity
edges or predicted/planned routes are admitted. Exact revisits share nodes.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Mapping, Sequence

from graph_scorer.c3.canonical import canonical_sha256

TOPOLOGY_SCHEMA = "c3_traversed_topology_v1"
TOPOLOGY_SPACING_M = 1.0


def _geometry(points: Sequence[Sequence[float]], floors: Sequence[int]):
    if not points or len(points) != len(floors):
        raise ValueError("executed geometry needs one floor per point")
    xyz = [tuple(float(value) for value in point) for point in points]
    if any(len(point) != 3 or not all(math.isfinite(v) for v in point) for point in xyz):
        raise ValueError("executed geometry must contain finite XYZ points")
    if any(isinstance(f, bool) or int(f) != f for f in floors):
        raise ValueError("executed floors must be integers")
    return xyz, [int(f) for f in floors]


def build_traversed_topology(
    delivered_rows: Sequence[Mapping[str, Any]], *, information_cutoff: float,
    spacing_m: float = TOPOLOGY_SPACING_M,
) -> dict[str, Any]:
    """Reconstruct a deterministic, episode-scoped graph from delivered rows.

    Sampling keeps actual endpoints, changes of floor and positions at least
    ``spacing_m`` of travelled arc apart. Edge lengths retain that arc, not a
    straight-line shortcut. Rows without explicit XYZ/floors are legacy data
    and cannot invent a floor or a long-term graph.
    """
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("topology spacing must be positive")
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str], float] = {}
    roots: dict[str, str] = {}
    scopes = set()
    rows = sorted(delivered_rows, key=lambda r: (str(r["robot_id"]), int(r["decision_tick_id"])))
    for row in rows:
        geometry = row.get("executed_geometry")
        if geometry is None:
            continue
        points, floors = _geometry(geometry["points_xyz"], geometry["floor_ids"])
        scope = tuple(str(row[k]) for k in ("run_id", "scene_id", "episode_id"))
        scopes.add(scope)
        if len(scopes) > 1:
            raise ValueError("traversed topology cannot mix episodes or scenes")

        def add_node(index: int) -> str:
            body = {"position_xyz": list(points[index]), "floor": floors[index]}
            node_id = "visited:" + canonical_sha256({"scope": scope, **body})
            nodes[node_id] = {"node_id": node_id, **body}
            return node_id

        previous = add_node(0)
        arc = 0.0
        for index in range(1, len(points)):
            arc += math.dist(points[index - 1], points[index])
            # Preserve both endpoints of an observed floor transition.
            boundary = floors[index] != floors[index - 1]
            if boundary and index > 1:
                before = add_node(index - 1)
                length = arc - math.dist(points[index - 1], points[index])
                if before != previous and length > 0:
                    key = tuple(sorted((previous, before)))
                    edges[key] = min(edges.get(key, math.inf), length)
                previous = before
                arc = math.dist(points[index - 1], points[index])
            if arc >= spacing_m or boundary or index == len(points) - 1:
                current = add_node(index)
                if current != previous and arc > 0:
                    key = tuple(sorted((previous, current)))
                    edges[key] = min(edges.get(key, math.inf), arc)
                previous, arc = current, 0.0
        roots[str(row["robot_id"])] = previous
    if not nodes:
        return {}
    body = {
        "schema_version": TOPOLOGY_SCHEMA,
        "information_cutoff": float(information_cutoff),
        "spacing_m": float(spacing_m),
        "scope": list(next(iter(scopes))),
        "nodes": [nodes[key] for key in sorted(nodes)],
        "edges": [{"source": a, "target": b, "length_m": length} for (a, b), length in sorted(edges.items())],
        "robot_roots": dict(sorted(roots.items())),
    }
    body["topology_sha256"] = canonical_sha256(body)
    return body


def validate_traversed_topology(topology: Mapping[str, Any]) -> None:
    if not topology:
        return
    body = dict(topology)
    digest = body.pop("topology_sha256", None)
    if body.get("schema_version") != TOPOLOGY_SCHEMA or digest != canonical_sha256(body):
        raise ValueError("traversed topology schema/SHA mismatch")
    if not math.isfinite(float(body["information_cutoff"])):
        raise ValueError("invalid topology cutoff")
    ids = set()
    for node in body["nodes"]:
        _geometry([node["position_xyz"]], [node["floor"]])
        if node["node_id"] in ids:
            raise ValueError("duplicate topology node")
        ids.add(node["node_id"])
    seen = set()
    for edge in body["edges"]:
        a, b = edge["source"], edge["target"]
        length = float(edge["length_m"])
        key = tuple(sorted((a, b)))
        if a not in ids or b not in ids or a == b or key in seen:
            raise ValueError("invalid/duplicate topology edge")
        if not math.isfinite(length) or length <= 0:
            raise ValueError("invalid traversed length")
        seen.add(key)
    if any(root not in ids for root in body["robot_roots"].values()):
        raise ValueError("unknown topology root")


def bfs_subgraph(topology: Mapping[str, Any], robot_id: str, *, max_hops: int = 4, max_nodes: int = 64) -> dict[str, Any]:
    """Bounded deterministic BFS; retain all observed edges within selection."""
    if max_hops < 0 or max_nodes <= 0:
        raise ValueError("invalid BFS budget")
    root = topology.get("robot_roots", {}).get(robot_id)
    if root is None:
        return {}
    nodes = {n["node_id"]: n for n in topology["nodes"]}

    # IDs include the episode UUID. Use geometry for both BFS ties and packing.
    def node_order(node_id: str):
        node = nodes[node_id]
        xyz = tuple(node["position_xyz"])
        # JSON distinguishes -0.0 and +0.0 even though their numeric values tie.
        signs = tuple(math.copysign(1.0, value) for value in xyz)
        return node["floor"], xyz, signs, node_id

    adjacency = {key: [] for key in nodes}
    for edge in topology["edges"]:
        adjacency[edge["source"]].append(edge["target"])
        adjacency[edge["target"]].append(edge["source"])
    hops = {root: 0}
    queue = deque([root])
    while queue and len(hops) < max_nodes:
        current = queue.popleft()
        if hops[current] >= max_hops:
            continue
        for neighbor in sorted(adjacency[current], key=node_order):
            if neighbor in hops:
                continue
            hops[neighbor] = hops[current] + 1
            queue.append(neighbor)
            if len(hops) == max_nodes:
                break
    selected = sorted(hops, key=lambda key: (hops[key], node_order(key)))
    edges = []
    for edge in topology["edges"]:
        a, b = edge["source"], edge["target"]
        if a in hops and b in hops:
            source, target = sorted((a, b), key=node_order)
            edges.append({**edge, "source": source, "target": target})
    edges.sort(key=lambda e: (node_order(e["source"]), node_order(e["target"])))
    return {
        "nodes": [nodes[key] for key in selected], "hops": [hops[key] for key in selected],
        "edges": edges,
    }


def append_executed_route(
    ledger: Any, *, points_xyz: Sequence[Sequence[float]], floor_ids: Sequence[int],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach actual 3-D geometry to a normal receipt-backed route ledger row.

    The ledger's existing 2-D polyline uses X/Z. Snapshot/restore already
    preserves optional row fields and the associated polyline store.
    """
    points, floors = _geometry(points_xyz, floor_ids)
    geometry = {"points_xyz": [list(p) for p in points], "floor_ids": floors}
    polyline_ref = "executed:" + canonical_sha256(geometry)
    body = dict(row)
    body.update(
        executed_geometry=geometry, path_polyline_ref=polyline_ref,
        start_pose_world=[points[0][0], points[0][2]],
        end_pose_world=[points[-1][0], points[-1][2]],
        path_length_m=sum(math.dist(a, b) for a, b in zip(points, points[1:])),
    )
    ledger.register_polyline(polyline_ref, [(p[0], p[2]) for p in points])
    return ledger.append(body)
