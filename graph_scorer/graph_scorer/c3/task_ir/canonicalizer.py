"""Canonicalization of parsed MissionTask -> canonical ids + query set.

Responsibilities (SEM.1):

* assign ``mission_task_id`` = canonical SHA of the float-free mission body;
* normalize semantic-goal labels through the frozen alias table and align
  each label to a unique raw-NL span (``LabelProvenance``); when unique
  alignment is impossible the caller must fail closed to
  clarification/manual -- fabricating a SHA or silently substituting the
  whole sentence is forbidden;
* build the ordered canonical ``SemanticQuerySet`` with compiler-derived
  ``requires_open_vocab`` / ``completion_predicate_id``.

Deterministic: same inputs -> bit-identical outputs; no clock, no RNG.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir import config_io
from graph_scorer.c3.task_ir.compilers import (
    compile_completion,
    compile_prompt_terms,
    completion_compiler_sha,
    prompt_compiler_sha,
)
from graph_scorer.c3.task_ir.types import (
    LabelProvenance,
    MissionTask,
    SemanticQuery,
    SemanticQuerySet,
)

_ALIAS_CACHE: Optional[Tuple[Dict[str, Any], str]] = None


def _alias_table() -> Tuple[Dict[str, Any], str]:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        _ALIAS_CACHE = config_io.load_semantic_alias()
    return _ALIAS_CACHE


def normalizer_sha256() -> str:
    """Identity of the label normalizer = SHA of the frozen alias table."""
    return _alias_table()[1]


def normalize_label(label: str, target_kind: str) -> str:
    """Map a raw label to its canonical term via the frozen alias table.

    Unknown labels are normalized textually (lowercase, collapsed whitespace,
    edge punctuation stripped) so open but restricted labels stay stable;
    synonym rewrites resolve to identical canonical terms and therefore
    identical query/prompt SHAs.
    """
    cfg, _ = _alias_table()
    tables = {
        "object_instance": cfg.get("object_aliases", {}),
        "room_class": cfg.get("room_aliases", {}),
        "structure_class": cfg.get("structure_aliases", {}),
    }
    table = tables.get(target_kind, {})
    key = label.strip().lower()
    key = re.sub(r"\s+", " ", key)
    if key in table:
        return table[key]
    rules = cfg.get("label_rules", {})
    out = key
    if rules.get("strip_punctuation_edges", True):
        out = out.strip(" .,;:!?'\"-")
    if rules.get("collapse_whitespace", True):
        out = re.sub(r"\s+", " ", out)
    max_chars = int(rules.get("max_label_chars", 32))
    return out[:max_chars]


def align_label_span(raw_nl: str, label: str) -> Optional[Tuple[int, int]]:
    """Find the UNIQUE span of ``label`` (case-insensitive) inside raw NL.

    Returns (start, end) or None when the label is absent or ambiguous
    (multiple candidate spans).  Quotation/example scopes are handled by the
    fallback layer; here we only do literal alignment.
    """
    if not raw_nl or not label:
        return None
    text = raw_nl.lower()
    needle = label.strip().lower()
    needle = re.sub(r"\s+", " ", needle)
    if not needle:
        return None
    hits: List[Tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        hits.append((idx, idx + len(needle)))
        start = idx + 1
        if len(hits) > 1:
            return None  # ambiguous alignment -> fail closed upstream
    if not hits:
        return None
    return hits[0]


def _label_provenance(
    raw_nl: str, raw_label: str, raw_nl_sha256: str
) -> Optional[LabelProvenance]:
    span = align_label_span(raw_nl, raw_label)
    if span is None:
        return None
    start, end = span
    span_bytes = raw_nl[start:end].encode("utf-8")
    return LabelProvenance(
        source_span_start=start,
        source_span_end=end,
        source_span_sha256=hashlib.sha256(span_bytes).hexdigest(),
        normalizer_sha256=normalizer_sha256(),
    )


def canonicalize_mission(mission: MissionTask) -> MissionTask:
    """Return a copy of ``mission`` with its canonical id assigned."""
    body = mission.canonical()
    mission_id = tagged_sha256("mission_task", body)
    return MissionTask(
        schema_version=mission.schema_version,
        preference_profile=mission.preference_profile,
        risk_attitude=mission.risk_attitude,
        subtasks=mission.subtasks,
        precedence=mission.precedence,
        mission_task_id=mission_id,
    )


def build_query_set(
    mission: MissionTask,
    raw_nl: str,
    query_set_generation: int = 0,
) -> Tuple[SemanticQuerySet, List[str]]:
    """Compile every semantic_goal in the mission into canonical queries.

    Returns (query_set, unresolved_task_ids).  A goal whose label cannot be
    uniquely aligned to the raw NL lands in ``unresolved_task_ids`` and the
    pipeline must fail closed to clarification (no fabricated provenance).
    """
    queries: List[SemanticQuery] = []
    unresolved: List[str] = []
    for st in mission.subtasks:
        if st.semantic_goal is None:
            continue
        goal = st.semantic_goal
        canonical_label = normalize_label(goal.label, goal.target_kind)
        predicate_id, requires_open_vocab = compile_completion(
            goal.target_kind,
            goal.operation,
            goal.quantifier,
            discovery_closure_ref=st.discovery_closure_ref,
        )
        prompt_terms = compile_prompt_terms(canonical_label, goal.target_kind)
        provenance = _label_provenance(raw_nl, goal.label, "")
        if provenance is None:
            unresolved.append(st.task_id)
            continue
        query_body = {
            "source_task_id": st.task_id,
            "target_kind": goal.target_kind,
            "operation": goal.operation,
            "quantifier": goal.quantifier,
            "canonical_label": canonical_label,
            "canonical_prompt_terms": list(prompt_terms),
            "requires_open_vocab": requires_open_vocab,
            "completion_predicate_id": predicate_id,
            "label_provenance": provenance.canonical(),
        }
        queries.append(
            SemanticQuery(
                query_id=tagged_sha256("semantic_query", query_body),
                source_task_id=st.task_id,
                target_kind=goal.target_kind,
                operation=goal.operation,
                quantifier=goal.quantifier,
                canonical_label=canonical_label,
                canonical_prompt_terms=prompt_terms,
                requires_open_vocab=requires_open_vocab,
                completion_predicate_id=predicate_id,
                label_provenance=provenance,
                query_set_generation=query_set_generation,
            )
        )
    # Deterministic order: (source_task_id, canonical_label, operation).
    queries.sort(key=lambda q: (q.source_task_id, q.canonical_label, q.operation))
    body = {
        "queries": [q.canonical() for q in queries],
        "query_set_generation": query_set_generation,
    }
    qset = SemanticQuerySet(
        queries=tuple(queries),
        query_set_generation=query_set_generation,
        query_set_sha256=tagged_sha256("semantic_query_set", body),
        query_prompt_sha256=query_prompt_sha(queries),
    )
    return qset, unresolved


def query_prompt_sha(queries: List[SemanticQuery]) -> str:
    """H(canonical ordered prompt terms, compiler, alias/translation).

    Synonymous rewrites share it; alias-table or compiler changes invalidate
    it (and therefore old parse caches).
    """
    ordered = [list(q.canonical_prompt_terms) for q in queries]
    body = {
        "ordered_prompt_terms": ordered,
        "prompt_compiler_sha256": prompt_compiler_sha(),
        "alias_table_sha256": _alias_table()[1],
        "completion_compiler_sha256": completion_compiler_sha(),
    }
    return canonical_sha256(body)
