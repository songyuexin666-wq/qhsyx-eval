"""Belief materialization at an observation cutoff (T0.8 / T1.0).

Freezes the policy-visible state from DELIVERED evidence only:

* ``MapEvidence``: fused occupancy grid + canonical id;
* complete ``FrontierPatchSet`` (never a top-k view) with lineage;
* ``PolicyRobotStateSnapshot``: public telemetry rows.

ACL: hidden truth occupancy/navmesh/GT semantics are forbidden inputs; this
module only consumes what the caller marks as delivered.  Deterministic:
same inputs -> bit-equal ids; changing only hidden truth keeps every digest
bit-equal.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from graph_scorer.c3.canonical import canonical_sha256, sha256_hex, tagged_sha256
from graph_scorer.c3.world_state.types import (
    FrontierPatch,
    MapEvidence,
    PolicyRobotStateSnapshot,
)

from graph_scorer.c3.world_state.frontier import (
    find_frontier_clusters,
    unknown_pocket_cells,
)


def materialize_map_evidence(
    grid: np.ndarray,
    resolution_m: float,
    origin_xy: Tuple[float, float],
    revision: int,
) -> MapEvidence:
    """Freeze the fused occupancy grid into a MapEvidence with canonical id.

    The id covers grid bytes + geometry + revision, so any belief change
    yields a new id/revision while hidden-truth-only edits (never passed
    here) cannot perturb it.
    """
    grid = np.asarray(grid)
    if grid.dtype != np.int8:
        grid = grid.astype(np.int8)
    body = {
        "grid_sha256": sha256_hex(np.ascontiguousarray(grid).tobytes()),
        "shape": list(grid.shape),
        "resolution_m": float(resolution_m),
        "origin_xy": [float(origin_xy[0]), float(origin_xy[1])],
        "revision": int(revision),
    }
    return MapEvidence(
        grid=grid,
        resolution_m=float(resolution_m),
        origin_xy=(float(origin_xy[0]), float(origin_xy[1])),
        revision=int(revision),
        map_evidence_id=tagged_sha256("map_evidence", body),
    )


def materialize_robot_state(
    rows: Sequence[Tuple[str, str, float, float, float, bool]],
) -> PolicyRobotStateSnapshot:
    """Freeze delivered public telemetry rows (sorted by robot_id)."""
    ordered = tuple(sorted(rows, key=lambda r: r[0]))
    alive = tuple(r for r in ordered if r[5])
    roster_body = [[r[0], r[1]] for r in alive]
    snap_body = {"robots": [list(r) for r in ordered]}
    return PolicyRobotStateSnapshot(
        robots=ordered,
        alive_roster_digest=canonical_sha256(roster_body),
        snapshot_id=tagged_sha256("policy_robot_state_snapshot", snap_body),
    )


def _grid_to_world(origin_xy: Tuple[float, float], resolution_m: float):
    def grid_to_world(gx: int, gy: int) -> Tuple[float, float]:
        return (
            origin_xy[0] + (gx + 0.5) * resolution_m,
            origin_xy[1] + (gy + 0.5) * resolution_m,
        )

    return grid_to_world


def extract_frontier_patches(
    map_evidence: MapEvidence,
    min_cluster_size: int = 8,
    max_cluster_size: Optional[int] = 40,
    prior_lineage: Optional[Dict[str, Any]] = None,
    floor: int = 0,
) -> Tuple[Tuple[FrontierPatch, ...], str]:
    """Rebuild the COMPLETE FrontierPatchSet for one revision.

    Patch ids are robot/embodiment-neutral (content-derived); lineage ids
    persist across revisions when the centroid stays close, so split/merge/
    resolved/lost can be audited.  Top-k eviction never marks a patch lost.

    Returns (patches, frontier_set_digest).
    """
    grid = map_evidence.grid
    g2w = _grid_to_world(map_evidence.origin_xy, map_evidence.resolution_m)
    clusters = find_frontier_clusters(
        grid,
        g2w,
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
        representative_mode="centroid",
    )
    prior_lineage = prior_lineage or {}
    prior_rows: List[Dict[str, Any]] = []
    for key, value in prior_lineage.items():
        if isinstance(value, dict) and "centroid_xy" in value:
            row = dict(value)
            row.setdefault("lineage_id", str(key))
            prior_rows.append(row)
    prior_rows.sort(key=lambda row: str(row["lineage_id"]))
    used_lineages = set()
    patches: List[FrontierPatch] = []
    for cluster in clusters:
        cells = cluster.cells
        cx, cy = cluster.centroid_xy
        pocket = unknown_pocket_cells(grid, cells) if unknown_pocket_cells else np.zeros((0, 2))
        body = {
            "centroid_xy": [round(cx, 6), round(cy, 6)],
            "cell_count": int(cells.shape[0]),
            "pocket_cell_count": int(pocket.shape[0]),
            "frontier_cells_sha256": sha256_hex(
                np.ascontiguousarray(cells, dtype=np.int32).tobytes()
            ),
            "map_evidence_id": map_evidence.map_evidence_id,
        }
        patch_id = tagged_sha256("frontier_patch", body)
        # Lineage identity must survive map revisions.  Patch ids deliberately
        # include map_evidence_id, so looking them up directly would reset the
        # complete attempt history on every revision.  Match the nearest unused
        # prior centroid within a deterministic cluster-scale radius instead.
        matches = []
        for prior in prior_rows:
            lineage = str(prior["lineage_id"])
            if lineage in used_lineages:
                continue
            if int(prior.get("floor", 0)) != int(floor):
                continue
            px, py = prior["centroid_xy"]
            distance = float(np.hypot(cx - float(px), cy - float(py)))
            prior_count = int(prior.get("cell_count", cells.shape[0]))
            radius = max(
                3.0 * map_evidence.resolution_m,
                np.sqrt(max(prior_count, int(cells.shape[0])) / np.pi)
                * map_evidence.resolution_m,
            )
            if distance <= radius:
                matches.append((distance, lineage, prior))
        if matches:
            _, lineage_id, matched_prior = min(matches, key=lambda item: (item[0], item[1]))
            used_lineages.add(lineage_id)
            revision_born = int(matched_prior.get("revision_born", map_evidence.revision))
        else:
            lineage_id = tagged_sha256("frontier_lineage", {"patch_id": patch_id})
            revision_born = map_evidence.revision
        patches.append(
            FrontierPatch(
                patch_id=patch_id,
                lineage_id=lineage_id,
                centroid_xy=(cx, cy),
                cell_count=int(cells.shape[0]),
                pocket_cell_count=int(pocket.shape[0]),
                floor=int(floor),
                status="open",
                revision_born=revision_born,
                cells_xy=tuple(sorted((int(x), int(y)) for x, y in cells)),
            )
        )
    patches.sort(key=lambda p: (p.centroid_xy[0], p.centroid_xy[1], p.patch_id))
    digest = canonical_sha256([p.canonical() for p in patches])
    return tuple(patches), digest
