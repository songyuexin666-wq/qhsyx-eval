"""Constrained TaskIR v3 parsing and semantic validation.

Pipeline:

    JSON Schema validation (draft 2020-12, additionalProperties=false)
      -> parse_taskir_v3 semantic validation (duplicate ids, dangling
         support/precedence, semantic_goal x task_type consistency,
         coverage rules, risk attitude fail-closed)
      -> at most ONE repair round with the SAME schema
      -> keyword rule fallback -> legal pure-explore graph (TF.2)

The initial and repair requests MUST carry the identical schema (TF.0); a
failed result is never cached (TF.1).  Structural violations raise
``jsonschema.ValidationError``; semantic violations raise ``TaskIRSemanticError``
so the caller can route them into the single repair attempt.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Tuple, Union

import jsonschema

from graph_scorer.c3.task_ir import config_io
from graph_scorer.c3.task_ir.types import (
    PHASE1_ADMITTED_RISK,
    MissionSubtask,
    MissionTask,
    SemanticGoal,
)

# Task types that may carry a semantic_goal, and the legal operation sets per
# target_kind (SEM.1 closed world).
_SEMANTIC_TASK_TYPES = frozenset({"semantic_search", "manipulate", "enter_rooms", "coverage"})
_OPS_BY_KIND = {
    "object_instance": frozenset(
        {
            "locate", "identify", "verify", "count", "inspect",
            "press", "pick", "place", "open", "close",
        }
    ),
    "structure_class": frozenset(
        {"locate", "verify", "inspect", "press", "open", "close"}
    ),
    "room_class": frozenset({"enter", "locate"}),
}
# Fields the LLM must never emit; additionalProperties=false already rejects
# them at schema level, this list is the defense-in-depth semantic gate and
# the error vocabulary for TF.6 reporting.
ILLEGAL_LLM_FIELDS = frozenset(
    {
        "completion_predicate_id",
        "requires_open_vocab",
        "cap_req",
        "w",
        "weights",
        "frontier_id",
        "frontier_ids",
        "controller_goal",
        "model",
        "model_name",
        "robot_id",
        "robot_ids",
        "device",
        "gpu",
        "threshold",
        "inference_frequency",
        "enable_yoloe",
        "route_ledger",
        "recovery_goal",
        "history_window",
    }
)


class TaskIRSemanticError(ValueError):
    """Semantic violation after a structurally valid schema parse."""


_Schemas = Dict[str, Tuple[Dict[str, Any], str]]
_SCHEMAS: Optional[_Schemas] = None


def _schemas() -> _Schemas:
    global _SCHEMAS
    if _SCHEMAS is None:
        _SCHEMAS = {"taskir_v3": config_io.load_taskir_v3_schema()}
    return _SCHEMAS


def schema_sha(schema_version: str) -> str:
    """File-byte SHA of the frozen schema; the guided_json request identity."""
    return _schemas()[schema_version][1]


def schema_dict(schema_version: str) -> Dict[str, Any]:
    return _schemas()[schema_version][0]


def _scan_illegal_fields(obj: Any, path: str = "$") -> List[str]:
    """Depth-first scan for fields the LLM is forbidden to emit."""
    found: List[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ILLEGAL_LLM_FIELDS:
                found.append("%s.%s" % (path, key))
            found.extend(_scan_illegal_fields(value, "%s.%s" % (path, key)))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(_scan_illegal_fields(value, "%s[%d]" % (path, i)))
    return found


def _validate_semantic_goal(st: Dict[str, Any]) -> SemanticGoal:
    goal = st["semantic_goal"]
    kind, op = goal["target_kind"], goal["operation"]
    if op not in _OPS_BY_KIND[kind]:
        raise TaskIRSemanticError(
            "subtask '%s': illegal operation '%s' for target_kind '%s'"
            % (st["id"], op, kind)
        )
    if kind == "object_instance" and st["type"] not in {"semantic_search", "manipulate"}:
        raise TaskIRSemanticError(
            "subtask '%s': object_instance goals require semantic_search or "
            "manipulate, got '%s'" % (st["id"], st["type"])
        )
    if kind == "room_class" and st["type"] not in {"enter_rooms", "semantic_search"}:
        raise TaskIRSemanticError(
            "subtask '%s': room_class goals require enter_rooms or "
            "semantic_search, got '%s'" % (st["id"], st["type"])
        )
    if kind == "structure_class" and st["type"] not in {
        "manipulate",
        "semantic_search",
        "stair_traversal",
        "portal_traversal",
        "coverage",
    }:
        raise TaskIRSemanticError(
            "subtask '%s': structure_class goals require a structural task "
            "type, got '%s'" % (st["id"], st["type"])
        )
    if op in {"press", "pick", "place", "open", "close"} and st["type"] != "manipulate":
        raise TaskIRSemanticError(
            "subtask '%s': %s requires task type manipulate" % (st["id"], op)
        )
    return SemanticGoal(
        target_kind=kind,
        operation=op,
        quantifier=goal["quantifier"],
        label=goal["label"],
    )


def _build_subtask(st: Dict[str, Any]) -> MissionSubtask:
    goal = None
    if st.get("semantic_goal") is not None:
        goal = _validate_semantic_goal(st)
    return MissionSubtask(
        task_id=st["id"],
        task_type=st["type"],
        priority=int(st.get("priority", 2)),
        floor=st.get("floor"),
        hint=st.get("hint"),
        target=st.get("target"),
        coalition_required=bool(st.get("coalition_required", False)),
        coverage_target_pct=st.get("coverage_target_pct"),
        discovery_closure_ref=st.get("discovery_closure_ref"),
        semantic_goal=goal,
        supporter_of=st.get("support"),
    )


def parse_taskir_v3(
    obj_or_json_str: Union[str, bytes, Dict[str, Any]],
    schema: Optional[Dict[str, Any]] = None,
    phase1: bool = True,
) -> MissionTask:
    """Validate + parse a taskir_v3 document into a canonical MissionTask.

    Raises jsonschema.ValidationError for structural violations and
    TaskIRSemanticError for semantic ones.  ``phase1=True`` fail-closes any
    non-mean risk attitude (TR.1 gate not passed).
    """
    if isinstance(obj_or_json_str, (str, bytes, bytearray)):
        obj = json.loads(obj_or_json_str)
    else:
        obj = obj_or_json_str
    if schema is None:
        schema = schema_dict("taskir_v3")
    jsonschema.validate(instance=obj, schema=schema)

    illegal = _scan_illegal_fields(obj)
    if illegal:
        raise TaskIRSemanticError(
            "LLM emitted illegal field(s): %s" % ", ".join(sorted(illegal))
        )

    raw = copy.deepcopy(obj)
    subtasks_raw: List[Dict[str, Any]] = raw["subtasks"]

    seen, dups = set(), set()
    for st in subtasks_raw:
        if st["id"] in seen:
            dups.add(st["id"])
        seen.add(st["id"])
    if dups:
        raise TaskIRSemanticError("duplicate subtask ids: %s" % sorted(dups))

    by_id = {st["id"]: st for st in subtasks_raw}

    # support pointers: only comm_relay may support; no dangling/chained refs.
    for st in subtasks_raw:
        support = st.get("support")
        if support is None:
            continue
        if st["type"] != "comm_relay":
            raise TaskIRSemanticError(
                "subtask '%s': only comm_relay may carry support" % st["id"]
            )
        if support not in by_id:
            raise TaskIRSemanticError(
                "subtask '%s': dangling support target '%s'" % (st["id"], support)
            )
        if by_id[support].get("support") is not None:
            raise TaskIRSemanticError(
                "subtask '%s': chained support via '%s' is not allowed"
                % (st["id"], support)
            )

    # coverage rules: coverage_target_pct mandatory and only for coverage.
    for st in subtasks_raw:
        pct = st.get("coverage_target_pct")
        if st["type"] == "coverage" and pct is None:
            raise TaskIRSemanticError(
                "subtask '%s': coverage task requires coverage_target_pct" % st["id"]
            )
        if st["type"] != "coverage" and pct is not None:
            raise TaskIRSemanticError(
                "subtask '%s': coverage_target_pct only allowed on coverage "
                "tasks" % st["id"]
            )
        # discovery closure mandatory for object count/all goals.
        goal = st.get("semantic_goal")
        if goal and goal["target_kind"] == "object_instance" and goal[
            "quantifier"
        ] in ("all",) and goal["operation"] in ("count", "verify", "inspect"):
            if not st.get("discovery_closure_ref"):
                raise TaskIRSemanticError(
                    "subtask '%s': object %s/all requires a frozen "
                    "discovery_closure_ref" % (st["id"], goal["operation"])
                )

    # precedence: no dangling / folded references, no self loops.
    folded = {st["id"] for st in subtasks_raw if st.get("support") is not None}
    precedence: List[Tuple[str, str]] = []
    for pair in raw.get("precedence", []) or []:
        before, after = pair[0], pair[1]
        for ref in (before, after):
            if ref in folded:
                raise TaskIRSemanticError(
                    "precedence %s references folded supporter '%s'" % (pair, ref)
                )
            if ref not in by_id:
                raise TaskIRSemanticError(
                    "precedence %s references unknown id '%s'" % (pair, ref)
                )
        if before == after:
            raise TaskIRSemanticError("precedence self-loop on '%s'" % before)
        precedence.append((before, after))

    preference = raw.get("preference", {"profile": "balanced"})
    profile = preference["profile"]
    risk = raw.get("risk_attitude", "mean")
    if phase1 and risk not in PHASE1_ADMITTED_RISK:
        raise TaskIRSemanticError(
            "risk_attitude '%s' is not admitted in phase 1 (TR.1 gate); "
            "fail closed" % risk
        )

    tasks = [_build_subtask(st) for st in subtasks_raw]
    return MissionTask(
        schema_version="taskir_v3",
        preference_profile=profile,
        risk_attitude=risk,
        subtasks=tuple(tasks),
        precedence=tuple(precedence),
    )


def parse_taskir_auto(
    obj_or_json_str: Union[str, bytes, Dict[str, Any]],
    phase1: bool = True,
) -> MissionTask:
    """Validate the repository's single TaskIR version."""
    if isinstance(obj_or_json_str, (str, bytes, bytearray)):
        obj = json.loads(obj_or_json_str)
    else:
        obj = obj_or_json_str
    version = obj.get("schema_version") if isinstance(obj, dict) else None
    if version == "taskir_v3":
        return parse_taskir_v3(obj, phase1=phase1)
    raise TaskIRSemanticError("schema_version must be 'taskir_v3', got %r" % version)
