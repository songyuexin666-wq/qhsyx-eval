"""Deterministic compilers (SEM.1): completion / prompt / requirement.

All three are PURE functions of the canonical TaskIR plus frozen config
tables; the LLM never free-generates prompts, predicates or requirements.

* ``semantic_completion_compiler_v1`` maps ``(target_kind, operation,
  quantifier)`` to the unique internal completion predicate id; illegal or
  non-unique combinations fail closed.
* ``semantic_prompt_compiler_v1`` builds canonical prompt terms from the
  canonical label + frozen alias/translation table; raw NL sentences are
  never used as prompts.
* ``PerceptionRequirementCompiler`` emits the static
  ``PerceptionRequirement_v1`` consumed by world-state.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256, tagged_sha256
from graph_scorer.c3.task_ir import config_io
from graph_scorer.c3.task_ir.types import (
    PerceptionRequirement_v1,
    SemanticQuery,
    SemanticQuerySet,
)

_PRED_CACHE: Optional[Tuple[Dict[str, Any], str]] = None
_ALIAS_CACHE: Optional[Tuple[Dict[str, Any], str]] = None


def _predicates() -> Tuple[Dict[str, Any], str]:
    global _PRED_CACHE
    if _PRED_CACHE is None:
        _PRED_CACHE = config_io.load_completion_predicates()
    return _PRED_CACHE


def _alias() -> Tuple[Dict[str, Any], str]:
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        _ALIAS_CACHE = config_io.load_semantic_alias()
    return _ALIAS_CACHE


def completion_compiler_sha() -> str:
    return _predicates()[1]


def prompt_compiler_sha() -> str:
    """Prompt compiler identity = H(compiler name, alias table SHA)."""
    return canonical_sha256(
        {
            "compiler": "semantic_prompt_compiler_v1",
            "alias_table_sha256": _alias()[1],
        }
    )


def compile_completion(
    target_kind: str,
    operation: str,
    quantifier: str,
    discovery_closure_ref: Optional[str] = None,
) -> Tuple[str, bool]:
    """Unique (predicate_id, requires_open_vocab) for a goal triple.

    Raises ValueError on illegal combinations, missing unique mapping, or
    object count/all without a frozen discovery closure reference.  The LLM
    has no authority to pick a weaker predicate.
    """
    cfg, _ = _predicates()
    for row in cfg["mappings"]:
        if (
            row["target_kind"] == target_kind
            and row["operation"] == operation
            and row["quantifier"] == quantifier
        ):
            if row.get("requires_discovery_closure") and not discovery_closure_ref:
                raise ValueError(
                    "completion compile fail-closed: %s/%s/%s requires a "
                    "frozen discovery_closure_ref"
                    % (target_kind, operation, quantifier)
                )
            return row["predicate_id"], bool(row["requires_open_vocab"])
    raise ValueError(
        "completion compile fail-closed: no unique mapping for "
        "%s/%s/%s (illegal combination)" % (target_kind, operation, quantifier)
    )


def compile_prompt_terms(
    canonical_label: str, target_kind: str
) -> Tuple[str, ...]:
    """Canonical ordered prompt terms from label + frozen alias table.

    The prompt is NEVER the raw NL sentence.  Terms are ASCII canonical
    labels plus the frozen kind token so the same object found via different
    languages/synonyms hashes identically.
    """
    kind_token = {
        "object_instance": "object",
        "structure_class": "structure",
        "room_class": "room",
    }[target_kind]
    terms = [kind_token, canonical_label]
    return tuple(terms)


class PerceptionRequirementCompiler:
    """Pure compiler: canonical query set -> static PerceptionRequirement_v1.

    The runtime switch ``object_semantics_enabled`` is world-state's reducer
    concern and is deliberately NOT produced here.
    """

    def compile(
        self,
        query_set: SemanticQuerySet,
        source_task_ids: Tuple[str, ...],
    ) -> PerceptionRequirement_v1:
        queries: Tuple[SemanticQuery, ...] = query_set.queries
        open_vocab_required = any(q.requires_open_vocab for q in queries)
        predicate_ids = tuple(
            sorted({q.completion_predicate_id for q in queries})
        )
        req = PerceptionRequirement_v1(
            open_vocab_required=open_vocab_required,
            semantic_queries=queries,
            source_task_ids=tuple(sorted(source_task_ids)),
            completion_predicate_ids=predicate_ids,
            query_set_generation=query_set.query_set_generation,
            completion_compiler_sha256=completion_compiler_sha(),
            prompt_compiler_sha256=prompt_compiler_sha(),
            query_prompt_sha256=query_set.query_prompt_sha256,
        )
        body = req.canonical()
        return PerceptionRequirement_v1(
            open_vocab_required=req.open_vocab_required,
            semantic_queries=req.semantic_queries,
            source_task_ids=req.source_task_ids,
            completion_predicate_ids=req.completion_predicate_ids,
            query_set_generation=req.query_set_generation,
            completion_compiler_sha256=req.completion_compiler_sha256,
            prompt_compiler_sha256=req.prompt_compiler_sha256,
            query_prompt_sha256=req.query_prompt_sha256,
            requirement_sha256=tagged_sha256("perception_requirement_v1", body),
        )
