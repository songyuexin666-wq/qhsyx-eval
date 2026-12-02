"""SemanticQueryRuntimeStateReducer (world-state / T1.0, SEM.2 core).

The ONLY runtime owner of query lifecycle and the single task-conditional
perception switch.  Consumed at decision boundaries only:

* query add/replace/cancel (from TaskIR query-set generation),
* completion events,
* robot/network/sensor/model health.

Unique formula:

    object_semantics_enabled = exists(q: q.status == ACTIVE
                                       and q.requires_open_vocab
                                       and approved_available_route(q))

Frozen reduction rules:

* DONE/CANCELLED/FAILED are terminal; BLOCKED keeps an exact reason and may
  return to ACTIVE when capability/network recover;
* DONE takes effect at the FIRST decision boundary admitting it; that
  boundary atomically bumps perception_route_generation and cancels
  queued/not-started YOLOE requests; RUNNING computations may finish but are
  recorded DROPPED(reason=route_generation_stale) and never enter belief;
* track lost/reacquire only changes search_epoch / track / semantic
  revision, never TaskIR's query-set identity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graph_scorer.c3.canonical import canonical_sha256
from graph_scorer.c3.task_ir.types import PerceptionRequirement_v1, SemanticQuery
from graph_scorer.c3.world_state.types import QUERY_RUNTIME_STATUSES, TERMINAL_STATUSES


class QueryRuntimeState:
    """Mutable reducer state; serialized into the decision snapshot identity."""

    def __init__(self) -> None:
        self.query_status: Dict[str, str] = {}
        self.blocked_reason: Dict[str, str] = {}
        self.requires_open_vocab: Dict[str, bool] = {}
        self.current_query_ids: Tuple[str, ...] = ()
        self.query_set_generation: int = 0
        self.search_epoch: int = 0
        self.perception_route_generation: int = 0
        self.yoloe_calls_since_done_boundary: int = 0
        self.done_admitted_boundaries: Dict[str, int] = {}
        self.decision_boundary: int = 0

    def state_sha256(self) -> str:
        body = {
            "query_status": self.query_status,
            "blocked_reason": self.blocked_reason,
            "current_query_ids": list(self.current_query_ids),
            "query_set_generation": self.query_set_generation,
            "search_epoch": self.search_epoch,
            "perception_route_generation": self.perception_route_generation,
        }
        return canonical_sha256(body)


class SemanticQueryRuntimeStateReducer:
    """Deterministic reducer; no clock, no RNG."""

    def __init__(self) -> None:
        self.state = QueryRuntimeState()

    # -- query lifecycle ---------------------------------------------------
    def adopt_query_set(
        self,
        requirement: PerceptionRequirement_v1,
        capability_route_ready: Dict[str, bool],
    ) -> None:
        """Adopt a new query-set generation from TaskIR.

        New/replaced/cancelled queries bump query_set_generation exactly
        once; stale query ids are cancelled.  ``capability_route_ready``
        maps query_id -> whether an approved route exists right now.
        """
        st = self.state
        incoming = {q.query_id: q for q in requirement.semantic_queries}
        previous = set(st.current_query_ids)
        changed = set(incoming) != previous
        for qid in previous:
            if qid not in incoming and st.query_status.get(qid) not in TERMINAL_STATUSES:
                st.query_status[qid] = "CANCELLED"
                st.blocked_reason.pop(qid, None)
                st.perception_route_generation += 1
        for qid, q in incoming.items():
            st.requires_open_vocab[qid] = q.requires_open_vocab
            if qid not in st.query_status:
                ready = capability_route_ready.get(qid, False)
                st.query_status[qid] = "ACTIVE" if ready else "BLOCKED"
                if not ready:
                    st.blocked_reason[qid] = "no_capable_robot_alive"
            elif st.query_status[qid] not in TERMINAL_STATUSES:
                ready = capability_route_ready.get(qid, False)
                if ready and st.query_status[qid] == "BLOCKED":
                    st.query_status[qid] = "ACTIVE"
                    st.blocked_reason.pop(qid, None)
                elif not ready and st.query_status[qid] == "ACTIVE":
                    st.query_status[qid] = "BLOCKED"
                    st.blocked_reason[qid] = "no_capable_robot_alive"
        st.current_query_ids = tuple(sorted(incoming))
        if changed:
            st.query_set_generation += 1

    def mark_blocked(self, query_id: str, reason: str) -> None:
        """Exact reasons: no_capable_robot_alive | network_unavailable |
        sensor_missing | model_contract_rejected | queue_expired."""
        st = self.state
        if st.query_status.get(query_id) in TERMINAL_STATUSES:
            return
        st.query_status[query_id] = "BLOCKED"
        st.blocked_reason[query_id] = reason

    def unblock(self, query_id: str) -> None:
        st = self.state
        if st.query_status.get(query_id) == "BLOCKED":
            st.query_status[query_id] = "ACTIVE"
            st.blocked_reason.pop(query_id, None)

    def admit_done(self, query_id: str) -> None:
        """First-admission DONE at a decision boundary.

        Atomically bumps perception_route_generation and cancels queued
        requests; from this boundary on, new YOLOE calls for the object
        dimension must be 0 (L2 stays always-on).
        """
        st = self.state
        if st.query_status.get(query_id) in TERMINAL_STATUSES:
            return
        st.query_status[query_id] = "DONE"
        st.blocked_reason.pop(query_id, None)
        st.done_admitted_boundaries[query_id] = st.decision_boundary
        st.perception_route_generation += 1
        st.yoloe_calls_since_done_boundary = 0

    def track_lost(self) -> None:
        """Only search_epoch/track/semantic revision change; query identity
        (TaskIR) is untouched."""
        self.state.search_epoch += 1

    def advance_boundary(self) -> None:
        self.state.decision_boundary += 1

    # -- the unique switch formula ------------------------------------------
    def approved_available_route(self, query_id: str) -> bool:
        return self.state.query_status.get(query_id) == "ACTIVE"

    def object_semantics_enabled(self) -> bool:
        st = self.state
        for qid in st.current_query_ids:
            status = st.query_status.get(qid)
            if (
                status == "ACTIVE"
                and st.requires_open_vocab.get(qid, False)
                and self.approved_available_route(qid)
            ):
                return True
        return False

    def yoloe_admission_allowed(self) -> bool:
        """New YOLOE calls are allowed iff a current open-vocab query is active.

        Completion invalidates old requests through
        ``perception_route_generation``.  It must not install a process-wide
        latch: a later, genuinely new object query is allowed to turn YOLOE on
        again.
        """
        return self.object_semantics_enabled()
