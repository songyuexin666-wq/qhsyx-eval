"""TaskIR v3 的冻结值对象。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Closed sets (SEM.1).  Order is frozen; canonical bodies always sort keys so
# tuple order only matters for human-readable iteration.
TARGET_KINDS: Tuple[str, ...] = ("object_instance", "structure_class", "room_class")
OPERATIONS: Tuple[str, ...] = (
    "locate",
    "identify",
    "verify",
    "count",
    "inspect",
    "enter",
    "press",
    "pick",
    "place",
    "open",
    "close",
)
QUANTIFIERS: Tuple[str, ...] = ("any", "all", "at_least_one")
RISK_ATTITUDES: Tuple[str, ...] = ("mean", "cautious", "aggressive")
PHASE1_ADMITTED_RISK: Tuple[str, ...] = ("mean",)

# Parser provenance sources (TF.2 decision_log_v2 + TF.6 stratification).
PARSER_SOURCES: Tuple[str, ...] = (
    "llm_initial",
    "llm_repair",
    "keyword_rule",
    "pure_explore_fallback",
    "manual",
)

@dataclass(frozen=True)
class SemanticGoal:
    """LLM-extracted normalized goal: WHAT / operation / quantity only."""

    target_kind: str
    operation: str
    quantifier: str
    label: str

    def canonical(self) -> Dict[str, Any]:
        return {
            "target_kind": self.target_kind,
            "operation": self.operation,
            "quantifier": self.quantifier,
            "label": self.label,
        }


@dataclass(frozen=True)
class LabelProvenance:
    """Parser-produced (never LLM-produced) raw-NL span alignment.

    When the label cannot be uniquely aligned to a raw-NL span the pipeline
    fails closed to clarification/manual instead of fabricating a SHA or
    silently substituting the whole sentence.
    """

    source_span_start: int
    source_span_end: int
    source_span_sha256: str
    normalizer_sha256: str

    def canonical(self) -> Dict[str, Any]:
        return {
            "source_span_start": self.source_span_start,
            "source_span_end": self.source_span_end,
            "source_span_sha256": self.source_span_sha256,
            "normalizer_sha256": self.normalizer_sha256,
        }


@dataclass(frozen=True)
class MissionSubtask:
    """One canonical subtask of a MissionTask (v3, float-free)."""

    task_id: str
    task_type: str
    priority: int = 2
    floor: Optional[int] = None
    hint: Optional[str] = None
    target: Optional[str] = None
    coalition_required: bool = False
    coverage_target_pct: Optional[int] = None
    discovery_closure_ref: Optional[str] = None
    semantic_goal: Optional[SemanticGoal] = None
    supporter_of: Optional[str] = None  # folded support pointer (R8-style)

    def canonical(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "priority": self.priority,
            "floor": self.floor,
            "hint": self.hint,
            "target": self.target,
            "coalition_required": self.coalition_required,
            "coverage_target_pct": self.coverage_target_pct,
            "discovery_closure_ref": self.discovery_closure_ref,
            "semantic_goal": self.semantic_goal.canonical() if self.semantic_goal else None,
            "supporter_of": self.supporter_of,
        }


@dataclass(frozen=True)
class MissionTask:
    """Canonical persistent mission (what to do), never where to go now."""

    schema_version: str  # taskir_v3
    preference_profile: str
    risk_attitude: str
    subtasks: Tuple[MissionSubtask, ...]
    precedence: Tuple[Tuple[str, str], ...]
    mission_task_id: str = ""  # canonical sha, filled by canonicalizer

    def canonical(self) -> Dict[str, Any]:
        body = {
            "schema_version": self.schema_version,
            "preference_profile": self.preference_profile,
            "risk_attitude": self.risk_attitude,
            "subtasks": [st.canonical() for st in self.subtasks],
            "precedence": [list(pair) for pair in self.precedence],
        }
        return body


@dataclass(frozen=True)
class SemanticQuery:
    """One canonical perception query compiled from a semantic_goal.

    ``requires_open_vocab`` is compiler-assigned (object-instance ops only);
    ``completion_predicate_id`` is compiler-derived; the LLM emits neither.
    """

    query_id: str
    source_task_id: str
    target_kind: str
    operation: str
    quantifier: str
    canonical_label: str
    canonical_prompt_terms: Tuple[str, ...]
    requires_open_vocab: bool
    completion_predicate_id: str
    label_provenance: LabelProvenance
    query_set_generation: int = 0  # bumped only on query add/replace/cancel

    def canonical(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "source_task_id": self.source_task_id,
            "target_kind": self.target_kind,
            "operation": self.operation,
            "quantifier": self.quantifier,
            "canonical_label": self.canonical_label,
            "canonical_prompt_terms": list(self.canonical_prompt_terms),
            "requires_open_vocab": self.requires_open_vocab,
            "completion_predicate_id": self.completion_predicate_id,
            "label_provenance": self.label_provenance.canonical(),
        }


@dataclass(frozen=True)
class SemanticQuerySet:
    """Ordered canonical query set + identity fields (SEM.1 output)."""

    queries: Tuple[SemanticQuery, ...]
    query_set_generation: int
    query_set_sha256: str = ""
    query_prompt_sha256: str = ""

    def canonical(self) -> Dict[str, Any]:
        return {
            "queries": [q.canonical() for q in self.queries],
            "query_set_generation": self.query_set_generation,
        }


@dataclass(frozen=True)
class PerceptionRequirement_v1:
    """Static, rule-compiled perception requirement handed to world-state.

    ``open_vocab_required`` is the STATIC demand; the runtime
    ``object_semantics_enabled`` switch is world-state's reducer business and is
    deliberately absent here.
    """

    open_vocab_required: bool
    semantic_queries: Tuple[SemanticQuery, ...]
    source_task_ids: Tuple[str, ...]
    completion_predicate_ids: Tuple[str, ...]
    query_set_generation: int
    completion_compiler_sha256: str
    prompt_compiler_sha256: str
    query_prompt_sha256: str
    requirement_sha256: str = ""

    def canonical(self) -> Dict[str, Any]:
        return {
            "open_vocab_required": self.open_vocab_required,
            "semantic_queries": [q.canonical() for q in self.semantic_queries],
            "source_task_ids": list(self.source_task_ids),
            "completion_predicate_ids": list(self.completion_predicate_ids),
            "query_set_generation": self.query_set_generation,
            "completion_compiler_sha256": self.completion_compiler_sha256,
            "prompt_compiler_sha256": self.prompt_compiler_sha256,
            "query_prompt_sha256": self.query_prompt_sha256,
        }


@dataclass(frozen=True)
class TaskScope:
    """Static scope accompanying a MissionTask (building/mission scope ref).

    The online coverage denominator may ONLY come from an approved, finite,
    versioned scope with provenance; current-discovered footprint is banned.
    """

    scope_source: str  # e.g. mission_prior | building_registry_v1
    scope_ref: str
    scope_digest: str
    scope_revision: int

    def canonical(self) -> Dict[str, Any]:
        return {
            "scope_source": self.scope_source,
            "scope_ref": self.scope_ref,
            "scope_digest": self.scope_digest,
            "scope_revision": self.scope_revision,
        }


@dataclass
class ParseResult:
    """Outcome of the full TaskIR pipeline for one human instruction."""

    parser_source: str  # one of PARSER_SOURCES
    mission: MissionTask
    task_scope: Optional[TaskScope]
    query_set: SemanticQuerySet
    requirement: PerceptionRequirement_v1
    decision_log: Dict[str, Any] = field(default_factory=dict)
    clarification_required: bool = False
    degraded_pure_explore: bool = False
    raw_nl_sha256: str = ""
    parser_generation: int = 1
