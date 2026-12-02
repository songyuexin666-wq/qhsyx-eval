"""TaskIR end-to-end pipeline: NL -> canonical TaskIR -> requirement.

Orchestrates the frozen chain:

    constrained TaskIR decode (initial + ONE repair, same schema)
      -> JSON schema + parse_taskir semantic validation
      -> rule fallback / pure-explore fallback (no third LLM retry)
      -> canonicalize + deterministic compilers
      -> MissionTask/TaskScope + SemanticQuerySet + PerceptionRequirement_v1
      -> decision_log_v2 entry

Fail-closed semantics: ambiguous labels, illegal/injection labels, negation,
quotation/exemplification, or missing acceptable completion predicates go to
clarification/manual; geometric exploration may continue but a fallback
pure-explore result is NEVER recorded as a semantic task success.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import sha256_hex
from graph_scorer.c3.task_ir import canonicalizer, compilers, fallback
from graph_scorer.c3.task_ir.llm_client import TaskIRDecoder
from graph_scorer.c3.task_ir.schema import (
    TaskIRSemanticError,
    parse_taskir_auto,
    schema_sha,
)
from graph_scorer.c3.task_ir.types import (
    ParseResult,
    PerceptionRequirement_v1,
    SemanticQuerySet,
    TaskScope,
)


def _empty_query_set() -> SemanticQuerySet:
    return SemanticQuerySet(
        queries=(),
        query_set_generation=0,
        query_set_sha256=canonicalizer_query_set_sha(()),
        query_prompt_sha256=canonicalizer.query_prompt_sha([]),
    )


def canonicalizer_query_set_sha(queries: Tuple) -> str:
    from graph_scorer.c3.canonical import tagged_sha256

    return tagged_sha256(
        "semantic_query_set",
        {"queries": [q.canonical() for q in queries], "query_set_generation": 0},
    )


class TaskIRPipeline:
    """Deterministic orchestrator; inject the decode backend for tests."""

    def __init__(
        self,
        decoder: Optional[TaskIRDecoder] = None,
        parser_generation: int = 1,
    ) -> None:
        self.decoder = decoder
        self.parser_generation = int(parser_generation)
        self.requirement_compiler = compilers.PerceptionRequirementCompiler()

    # ------------------------------------------------------------------
    def _finish(
        self,
        mission,
        raw_nl: str,
        parser_source: str,
        attempts: List[Dict[str, Any]],
        clarification_required: bool = False,
        degraded_pure_explore: bool = False,
        fallback_reason: Optional[str] = None,
        task_scope: Optional[TaskScope] = None,
    ) -> ParseResult:
        mission = canonicalizer.canonicalize_mission(mission)
        query_set, unresolved = canonicalizer.build_query_set(mission, raw_nl)
        if unresolved:
            # Label could not be uniquely aligned -> clarification; keep the
            # mission but drop the unresolved queries (they were not built).
            clarification_required = True
        source_task_ids = tuple(st.task_id for st in mission.subtasks)
        requirement = self.requirement_compiler.compile(query_set, source_task_ids)
        decision_log = {
            "decision_log_version": "decision_log_v2",
            "parser_source": parser_source,
            "parser_generation": self.parser_generation,
            "schema_version": mission.schema_version,
            "schema_sha256": schema_sha(mission.schema_version),
            "attempts": attempts,
            "fallback_reason": fallback_reason,
            "clarification_required": clarification_required,
            "degraded_pure_explore": degraded_pure_explore,
            "mission_task_id": mission.mission_task_id,
            "query_set_sha256": query_set.query_set_sha256,
            "query_prompt_sha256": query_set.query_prompt_sha256,
            "requirement_sha256": requirement.requirement_sha256,
            "raw_nl_sha256": sha256_hex(raw_nl.encode("utf-8")),
        }
        return ParseResult(
            parser_source=parser_source,
            mission=mission,
            task_scope=task_scope,
            query_set=query_set,
            requirement=requirement,
            decision_log=decision_log,
            clarification_required=clarification_required,
            degraded_pure_explore=degraded_pure_explore,
            raw_nl_sha256=sha256_hex(raw_nl.encode("utf-8")),
            parser_generation=self.parser_generation,
        )

    # ------------------------------------------------------------------
    def compile_taskir(self, payload: Dict[str, Any], raw_nl: str,
                       task_scope: Optional[TaskScope] = None) -> ParseResult:
        """Compile a validated revision without an LLM retry or fallback.

        The original instruction is retained for semantic label provenance.
        Callers must separately enforce which mission fields may change.
        """
        result = self._finish(parse_taskir_auto(payload), raw_nl, "llm_repair", [],
                              task_scope=task_scope)
        if result.clarification_required or result.degraded_pure_explore:
            raise TaskIRSemanticError("revised TaskIR has unresolved semantics")
        return result

    def parse(self, raw_nl: str, task_scope: Optional[TaskScope] = None) -> ParseResult:
        """Run the full chain for one human instruction."""
        raw_nl = raw_nl.strip()
        if not raw_nl:
            mission, source, reason = fallback.keyword_rule_parse(raw_nl)
            return self._finish(
                mission,
                raw_nl,
                "pure_explore_fallback",
                [],
                clarification_required=True,
                degraded_pure_explore=True,
                fallback_reason="empty_instruction",
                task_scope=task_scope,
            )

        attempts: List[Dict[str, Any]] = []
        mission = None
        if self.decoder is not None:
            reply, attempts = self.decoder.decode(
                raw_nl,
                validator=lambda candidate: parse_taskir_auto(candidate),
            )
            if reply is not None:
                try:
                    mission = parse_taskir_auto(reply)
                except (TaskIRSemanticError, ValueError, KeyError) as exc:
                    attempts.append(
                        {"stage": "semantic_validation", "ok": False, "error": str(exc)}
                    )
                    mission = None

        if mission is not None:
            stage = attempts[-1].get("stage", "initial") if attempts else "initial"
            parser_source = "llm_repair" if stage == "repair" else "llm_initial"
            return self._finish(
                mission,
                raw_nl,
                parser_source,
                attempts,
                task_scope=task_scope,
            )

        # Frozen fallback chain: keyword rule -> pure explore.  Negation /
        # quotation / example scopes must never open object perception.
        fb_mission, fb_source, fb_reason = fallback.keyword_rule_parse(raw_nl)
        degraded = fb_source == "pure_explore_fallback"
        clarification = fb_reason is not None and fb_reason not in ("none",)
        return self._finish(
            fb_mission,
            raw_nl,
            fb_source,
            attempts,
            clarification_required=clarification,
            degraded_pure_explore=degraded,
            fallback_reason=fb_reason,
            task_scope=task_scope,
        )
