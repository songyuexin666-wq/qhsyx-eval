"""Deterministic event-aware selection of delivered route history.

The route ledger is a full evidence log, while the policy-visible graph has a
bounded history-node capacity.  This module selects a compact, auditable view
of that log without changing the graph tensor shape.  The default path remains
the historical fixed recency window; adaptive selection is opt-in.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


_INTERACTION_MARKERS = (
    "open", "close", "press", "pick", "place", "select", "call",
    "elevator", "portal", "floor", "stairs",
)


def _text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key, "")
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(item) for item in value).lower()
    return str(value).lower()


def history_event_score(row: Mapping[str, Any]) -> float:
    """Return an interpretable event score in ``[0, 1]`` for one route row."""
    score = 0.0
    text = " ".join(
        _text(row, key)
        for key in ("controller_mode", "intended_binding_id", "plan_id", "failure_reason")
    )
    if any(marker in text for marker in _INTERACTION_MARKERS):
        score += 0.45
    if row.get("failure_reason") or row.get("status") not in ("completed", "running"):
        score += 0.25
    if row.get("topology_edge_ids"):
        score += 0.15
    if row.get("frontier_lineage_ids"):
        score += 0.05
    try:
        if abs(float(row.get("goal_progress_delta_m", 0.0))) > 0.0:
            score += 0.05
        if float(row.get("unknown_path_ratio", 0.0)) > 0.25:
            score += 0.05
    except (TypeError, ValueError):
        pass
    return min(1.0, score)


def _uncertainty(row: Mapping[str, Any]) -> float:
    try:
        unknown = max(0.0, min(1.0, float(row.get("unknown_path_ratio", 0.0))))
    except (TypeError, ValueError):
        unknown = 0.0
    failed = float(bool(row.get("failure_reason")))
    return max(0.0, min(1.0, 0.65 * unknown + 0.35 * failed))


def adaptive_history_budget(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum: int,
    maximum: int,
) -> int:
    """Choose a budget from recent event density and route uncertainty.

    The result is deterministic and bounded.  It is a policy-memory budget,
    not an environment horizon; the complete ledger and traversed topology are
    still retained separately.
    """
    minimum = max(1, int(minimum))
    maximum = max(minimum, int(maximum))
    if not rows or minimum == maximum:
        return min(maximum, max(minimum, len(rows)))
    events = sum(history_event_score(row) for row in rows) / float(len(rows))
    uncertainty = sum(_uncertainty(row) for row in rows) / float(len(rows))
    pressure = max(0.0, min(1.0, 0.65 * events + 0.35 * uncertainty))
    budget = minimum + int(round((maximum - minimum) * pressure))
    return min(maximum, max(minimum, min(len(rows), budget)))


def select_history_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    maximum: int,
    minimum: int = 8,
    adaptive: bool = True,
    keep_recent: int = 4,
) -> List[Dict[str, Any]]:
    """Select policy-visible rows while preserving event boundaries.

    Recent rows are always retained.  Remaining slots are ranked by recency,
    event importance, uncertainty, topology novelty, and frontier relevance.
    Ties use the original decision tick, making the output replay-stable.
    """
    ordered = sorted((dict(row) for row in rows),
                     key=lambda row: int(row.get("decision_tick_id", 0)))
    if not ordered:
        return []
    maximum = max(1, int(maximum))
    if not adaptive:
        return ordered[-maximum:]
    budget = adaptive_history_budget(ordered, minimum=minimum, maximum=maximum)
    budget = max(1, min(budget, len(ordered)))
    keep_recent = max(0, min(int(keep_recent), budget, len(ordered)))
    selected: Dict[int, Dict[str, Any]] = {}
    for row in ordered[-keep_recent:] if keep_recent else ():
        selected[int(row.get("decision_tick_id", 0))] = row

    # Event boundaries are protected from recency-only eviction.  This is the
    # key safety property for elevator/door/failure credit: a compact history
    # must not remember only the last few ordinary navigation segments.
    protected = [
        row for row in ordered
        if history_event_score(row) >= 0.25
        or bool(row.get("failure_reason"))
    ]
    for row in protected:
        selected[int(row.get("decision_tick_id", 0))] = row
    if len(selected) > budget:
        protected_ticks = {
            int(row.get("decision_tick_id", 0)) for row in protected
        }
        recent_ticks = {
            int(row.get("decision_tick_id", 0))
            for row in (ordered[-keep_recent:] if keep_recent else ())
        }
        ranked = sorted(
            selected.values(),
            key=lambda row: (
                int(row.get("decision_tick_id", 0)) in protected_ticks
                or int(row.get("decision_tick_id", 0)) in recent_ticks,
                history_event_score(row),
                int(row.get("decision_tick_id", 0)),
            ),
            reverse=True,
        )
        selected = {
            int(row.get("decision_tick_id", 0)): row
            for row in ranked[:budget]
        }

    latest_tick = int(ordered[-1].get("decision_tick_id", 0))
    max_tick = max(1, latest_tick - int(ordered[0].get("decision_tick_id", 0)))
    candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    for row in ordered:
        tick = int(row.get("decision_tick_id", 0))
        if tick in selected:
            continue
        age = max(0.0, min(1.0, (latest_tick - tick) / float(max_tick)))
        recency = 1.0 - age
        event = history_event_score(row)
        uncertainty = _uncertainty(row)
        topology = min(1.0, len(tuple(row.get("topology_edge_ids", ()))) / 3.0)
        frontier = min(1.0, len(tuple(row.get("frontier_lineage_ids", ()))) / 2.0)
        score = 0.30 * recency + 0.30 * event + 0.20 * uncertainty + 0.15 * topology + 0.05 * frontier
        candidates.append((score, tick, row))
    slots = max(0, budget - len(selected))
    for _, tick, row in sorted(candidates, key=lambda item: (-item[0], -item[1]))[:slots]:
        selected[tick] = row
    return [selected[tick] for tick in sorted(selected)]
