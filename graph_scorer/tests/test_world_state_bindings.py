from __future__ import annotations

import pytest

from graph_scorer.c3.task_ir.types import (
    LabelProvenance,
    MissionSubtask,
    MissionTask,
    PerceptionRequirement_v1,
    SemanticGoal,
    SemanticQuery,
)
from graph_scorer.c3.world_state.bindings import materialize_bindings
from graph_scorer.c3.world_state.semantic_reducer import SemanticQueryRuntimeStateReducer
from graph_scorer.c3.world_state.types import (
    FrontierPatch,
    GlobalSemanticTrack,
    SemanticBeliefSnapshot,
    TrackQueryAssociation,
)


def _inputs(quantifier: str, *, association_generation: int = 1):
    task_id = "inspect-cup"
    query_id = "query-cup"
    prompt_sha = "a" * 64
    query = SemanticQuery(
        query_id=query_id,
        source_task_id=task_id,
        target_kind="object_instance",
        operation="inspect",
        quantifier=quantifier,
        canonical_label="cup",
        canonical_prompt_terms=("object", "cup"),
        requires_open_vocab=True,
        completion_predicate_id="object_inspected_any_v1",
        label_provenance=LabelProvenance(0, 3, "b" * 64, "c" * 64),
    )
    requirement = PerceptionRequirement_v1(
        open_vocab_required=True,
        semantic_queries=(query,),
        source_task_ids=(task_id,),
        completion_predicate_ids=(query.completion_predicate_id,),
        query_set_generation=1,
        completion_compiler_sha256="d" * 64,
        prompt_compiler_sha256="e" * 64,
        query_prompt_sha256=prompt_sha,
        requirement_sha256="f" * 64,
    )
    mission = MissionTask(
        schema_version="taskir_v3",
        preference_profile="balanced",
        risk_attitude="mean",
        subtasks=(MissionSubtask(
            task_id=task_id,
            task_type="semantic_search",
            semantic_goal=SemanticGoal(
                target_kind="object_instance",
                operation="inspect",
                quantifier=quantifier,
                label="cup",
            ),
        ),),
        precedence=(),
    )
    reducer = SemanticQueryRuntimeStateReducer()
    reducer.adopt_query_set(requirement, {query_id: True})
    track = GlobalSemanticTrack(
        global_track_id="track:cup",
        track_version=1,
        canonical_label="cup",
        pose_xy=(1.0, 2.0),
        confidence=1.0,
        status="CONFIRMED",
        first_capture_time=0.0,
        last_capture_time=0.0,
        evidence_refs=("mask:cup",),
        observer_ids=("g1",),
    )
    belief = SemanticBeliefSnapshot(
        semantic_belief_id="belief-1",
        revision=1,
        tracks=(track,),
        associations=(TrackQueryAssociation(
            query_id=query_id,
            query_set_generation=association_generation,
            search_epoch=0,
            perception_route_generation=0,
            query_prompt_sha256=prompt_sha,
            global_track_id=track.global_track_id,
            association_status="CONFIRMED",
        ),),
        room_hypotheses=(),
        query_definition_set_sha256="1" * 64,
        query_runtime_state_sha256="2" * 64,
    )
    patches = (FrontierPatch(
        patch_id="frontier-1",
        lineage_id="lineage-1",
        centroid_xy=(9.0, 9.0),
        cell_count=4,
        pocket_cell_count=0,
    ),)
    return mission, requirement, reducer, patches, belief


@pytest.mark.parametrize("quantifier", ["any", "at_least_one"])
def test_confirmed_existential_target_replaces_search_frontier(quantifier: str) -> None:
    bindings, _ = materialize_bindings(
        *_inputs(quantifier), decision_snapshot_id="snapshot-1"
    )
    assert [binding.kind for binding in bindings] == ["static_goal"]
    assert bindings[0].static_goal_ref is not None
    assert bindings[0].static_goal_ref.ref_id == "track:cup"


def test_exhaustive_query_keeps_searching_after_one_confirmed_track() -> None:
    bindings, _ = materialize_bindings(
        *_inputs("all"), decision_snapshot_id="snapshot-1"
    )
    assert {binding.kind for binding in bindings} == {
        "semantic_search_patch",
        "static_goal",
    }


def test_stale_confirmed_association_does_not_suppress_search() -> None:
    bindings, _ = materialize_bindings(
        *_inputs("any", association_generation=0),
        decision_snapshot_id="snapshot-1",
    )
    assert [binding.kind for binding in bindings] == ["semantic_search_patch"]
