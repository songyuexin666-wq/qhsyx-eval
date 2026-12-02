"""TF.2 frozen fallback chain: keyword rule -> legal pure-explore graph.

After initial + one repair both fail, the ONLY fallback path is:

    constrained keyword rule (frozen positive micro-grammar)
      -> legal pure-explore graph  (never a third LLM retry)

The keyword fallback must NOT create object queries by default: only when
the frozen positive grammar matches AND negation/quotation/exemplification
scopes are simultaneously confirmed absent may a semantic search task be
produced.  Otherwise the output is ``clarification_required +
pure_explore_degraded + empty query set`` -- e.g. "不要找灭火器" must never
enable object perception just because it contains the keyword.

A fallback pure-explore result must never be logged as a semantic task
success (TF.6 accounting keeps parser_source distinct).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.task_ir import config_io
from graph_scorer.c3.task_ir.types import MissionSubtask, MissionTask

_FALLBACK_CACHE: Optional[Tuple[Dict[str, Any], str]] = None


def _fallback_cfg() -> Tuple[Dict[str, Any], str]:
    global _FALLBACK_CACHE
    if _FALLBACK_CACHE is None:
        _FALLBACK_CACHE = config_io.load_keyword_fallback()
    return _FALLBACK_CACHE


def fallback_config_sha() -> str:
    return _fallback_cfg()[1]


def _contains_any(text_lower: str, markers: List[str]) -> Optional[str]:
    for marker in markers:
        if marker.lower() in text_lower:
            return marker
    return None


def detect_disqualifying_scope(raw_nl: str) -> Optional[str]:
    """Return the disqualifying scope reason or None when the text is clean.

    Reasons: ``negation`` / ``quotation_or_example``.
    """
    cfg, _ = _fallback_cfg()
    text = raw_nl.lower()
    if _contains_any(text, cfg.get("negation_markers", [])) is not None:
        return "negation"
    if _contains_any(text, cfg.get("quotation_markers", [])) is not None:
        return "quotation_or_example"
    return None


def pure_explore_mission(reason: str) -> MissionTask:
    """The legal pure-explore graph: one explore_flat task, no queries."""
    subtask = MissionSubtask(task_id="t_explore", task_type="explore_flat")
    return MissionTask(
        schema_version="taskir_v3",
        preference_profile="balanced",
        risk_attitude="mean",
        subtasks=(subtask,),
        precedence=(),
    )


def keyword_rule_parse(raw_nl: str) -> Tuple[MissionTask, str, Optional[str]]:
    """Frozen keyword rule.

    Returns (mission, parser_source, disqualifying_reason):

    * semantic_search mission + ``keyword_rule`` when the positive grammar
      matches an object keyword and no negation/quotation/example scope
      exists;
    * enter_rooms mission for the frozen room-all keywords under the same
      cleanliness condition;
    * pure-explore mission + ``pure_explore_fallback`` otherwise, with the
      reason recorded for clarification.
    """
    cfg, _ = _fallback_cfg()
    text = raw_nl.strip()
    text_lower = text.lower()
    text_collapsed = re.sub(r"\s+", " ", text_lower)

    reason = detect_disqualifying_scope(text)
    if reason is not None:
        return pure_explore_mission(reason), "pure_explore_fallback", reason

    from graph_scorer.c3.task_ir.types import SemanticGoal

    subtasks: List[MissionSubtask] = []

    # Preserve broad exploration as a distinct persistent task.  Dynamic
    # locations are still bound to current FrontierPatch objects downstream.
    if any(kw.lower() in text_collapsed for kw in cfg.get("pure_explore_keywords", [])):
        subtasks.append(MissionSubtask(task_id="t_explore", task_type="explore_flat"))

    # Object keywords: positive micro-grammar/action token required.
    object_keywords = cfg.get("object_keywords", {})
    matched_kw: Optional[str] = None
    for kw in object_keywords:
        if kw.lower() in text_collapsed:
            matched_kw = kw
            break
    if matched_kw is not None:
        action_tokens = ("寻找", "找到", "找出", "搜索", "locate", "find")
        grammar_ok = any(token in text_collapsed for token in action_tokens)
        if not grammar_ok:
            return (
                pure_explore_mission("positive_grammar_missing"),
                "pure_explore_fallback",
                "positive_grammar_missing",
            )
        subtasks.append(
            MissionSubtask(
                task_id="t_obj",
                task_type="semantic_search",
                semantic_goal=SemanticGoal(
                    target_kind="object_instance",
                    operation="locate",
                    quantifier="any",
                    label=matched_kw,
                ),
            )
        )

    # Universal room entry is a structure query and never opens YOLOE.
    room_requested = any(
        kw.lower() in text_collapsed for kw in cfg.get("room_all_keywords", [])
    )
    if room_requested:
        subtasks.append(
            MissionSubtask(
                task_id="t_rooms",
                task_type="enter_rooms",
                semantic_goal=SemanticGoal(
                    target_kind="room_class",
                    operation="enter",
                    quantifier="all",
                    label="房间" if "房间" in text else "room",
                ),
            )
        )

    # Preserve an explicit online coverage target when present.
    coverage_match = re.search(
        r"(?:覆盖率?|coverage)[^0-9]{0,12}([1-9][0-9]?|100)\s*%",
        text_collapsed,
    )
    if coverage_match:
        subtasks.append(
            MissionSubtask(
                task_id="t_coverage",
                task_type="coverage",
                coverage_target_pct=int(coverage_match.group(1)),
            )
        )

    # Communication is retained as its own task instead of being reduced to a
    # preference adjective.  The fallback cannot safely infer a single support
    # target for a compound graph, so supporter_of remains unset.
    if any(token in text_collapsed for token in ("保持通信", "通信连接", "通信", "connectivity")):
        subtasks.append(MissionSubtask(task_id="t_comm", task_type="comm_relay"))

    if not subtasks:
        return (
            pure_explore_mission("no_acceptable_completion"),
            "pure_explore_fallback",
            "no_acceptable_completion",
        )

    preference_profile = "balanced"
    if any(token in text_collapsed for token in ("成功率", "优先保证成功", "success")):
        preference_profile = "success_first"
    elif any(token in text_collapsed for token in ("完成时间", "尽快", "time")):
        preference_profile = "time_first"
    elif any(token in text_collapsed for token in ("覆盖优先", "coverage first")):
        preference_profile = "coverage_first"
    elif any(token in text_collapsed for token in ("通信优先", "comm first")):
        preference_profile = "comm_first"
    elif any(
        token in text_collapsed
        for token in ("节省能源", "节约能源", "节能", "能耗优先", "电量不足", "energy first")
    ):
        preference_profile = "energy_first"

    return (
        MissionTask(
            schema_version="taskir_v3",
            preference_profile=preference_profile,
            risk_attitude="mean",
            subtasks=tuple(subtasks),
            precedence=(),
        ),
        "keyword_rule",
        None,
    )
