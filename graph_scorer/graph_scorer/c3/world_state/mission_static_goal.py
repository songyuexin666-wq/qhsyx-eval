"""Task-declared static goals (A: stable target behind a door).

A mission subtask may name a target whose pose is part of the task input
(``skill_targets`` in the worker spec).  This creates a ``static_goal``
binding even when the target has not been observed yet, so the route and the
M2 reachable condition exist while the door is still closed.  The binding is
explicitly marked ``source_kind=mission_prior`` / ``provider_kind=static_hint``
and carries a digest of the declared target row; it is not an observation.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir.types import MissionTask
from graph_scorer.c3.world_state.types import SpatialBindingV3, StaticGoalRefV3


STATIC_HINT_PREFIX = "static_hint:"
STATIC_HINT_PROVIDER = "static_hint"


def _hint_map(static_hints) -> Dict[str, Mapping[str, Any]]:
    if isinstance(static_hints, Mapping):
        rows = static_hints.items()
        return {
            str(key): value
            for key, value in rows
            if isinstance(value, Mapping)
        }
    return {
        str(row.get("target_id")): row
        for row in static_hints or ()
        if isinstance(row, Mapping) and row.get("target_id")
    }


def _goal_pose(hint: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    position = hint.get("position_xyz")
    if not isinstance(position, (list, tuple)) or len(position) < 2:
        return None
    try:
        if len(position) >= 3:
            return (float(position[0]), float(position[2]))
        return (float(position[0]), float(position[1]))
    except (TypeError, ValueError):
        return None


def static_hint_bindings(
    mission: MissionTask,
    static_hints,
    decision_snapshot_id: str,
    existing: Sequence[SpatialBindingV3] = (),
) -> List[SpatialBindingV3]:
    """Create one stable static-goal binding per declared mission target."""
    hints = _hint_map(static_hints)
    if not hints:
        return []
    existing_ids = {binding.binding_id for binding in existing}
    out: List[SpatialBindingV3] = []
    for task in mission.subtasks:
        target = getattr(task, "target", None)
        if not target or str(target) not in hints:
            continue
        hint = hints[str(target)]
        goal = _goal_pose(hint)
        if goal is None:
            continue
        evidence = {
            "target_id": str(target),
            "kind": hint.get("kind"),
            "label": hint.get("label"),
            "position_xyz": list(hint.get("position_xyz") or ()),
        }
        ref = StaticGoalRefV3(
            source_kind="mission_prior",
            provider_kind=STATIC_HINT_PROVIDER,
            ref_id=str(target),
            ref_version=0,
            goal_pose_xy=goal,
            evidence_sha=canonical_sha256(evidence),
        )
        body = {
            "kind": "mission_static_hint",
            "task_id": task.task_id,
            "ref": ref.canonical(),
        }
        binding_id = tagged_sha256("spatial_binding_v3", body)
        if binding_id in existing_ids:
            continue
        out.append(SpatialBindingV3(
            binding_id=binding_id,
            kind="static_goal",
            source_task_id=task.task_id,
            query_id=None,
            patch_id=None,
            static_goal_ref=ref,
            conflict_key=STATIC_HINT_PREFIX + str(target),
            decision_snapshot_id=decision_snapshot_id,
        ))
    return out
