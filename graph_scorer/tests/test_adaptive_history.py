from graph_scorer.c3.world_state.adaptive_history import (
    adaptive_history_budget,
    history_event_score,
    select_history_rows,
)


def _row(tick, *, controller_mode="navigate", failure_reason="",
         topology_edge_ids=(), frontier_lineage_ids=(), unknown=0.0):
    return {
        "decision_tick_id": tick,
        "controller_mode": controller_mode,
        "intended_binding_id": "binding",
        "plan_id": "plan",
        "failure_reason": failure_reason,
        "status": "failed" if failure_reason else "completed",
        "topology_edge_ids": list(topology_edge_ids),
        "frontier_lineage_ids": list(frontier_lineage_ids),
        "unknown_path_ratio": unknown,
    }


def test_adaptive_budget_grows_for_interaction_and_failure_events():
    quiet = [_row(i) for i in range(1, 33)]
    events = [_row(i, controller_mode="navigate") for i in range(1, 25)]
    events += [_row(25, controller_mode="select elevator", topology_edge_ids=("e",))]
    events += [_row(26, failure_reason="blocked", unknown=0.8)]
    events += [_row(27, controller_mode="open door", frontier_lineage_ids=("f",))]
    assert adaptive_history_budget(events, minimum=8, maximum=32) > adaptive_history_budget(
        quiet, minimum=8, maximum=32)


def test_selection_keeps_recent_rows_and_event_boundaries():
    rows = [_row(i) for i in range(1, 33)]
    rows[4] = _row(5, controller_mode="select elevator", topology_edge_ids=("lift",))
    rows[9] = _row(10, failure_reason="blocked", unknown=0.9)
    selected = select_history_rows(rows, maximum=12, minimum=8, adaptive=True, keep_recent=4)
    ticks = {row["decision_tick_id"] for row in selected}
    assert {29, 30, 31, 32}.issubset(ticks)
    assert 5 in ticks
    assert 10 in ticks
    assert len(selected) <= 12


def test_history_event_score_is_bounded_and_deterministic():
    row = _row(1, controller_mode="OPEN elevator", failure_reason="blocked",
                topology_edge_ids=("edge",), unknown=0.9)
    assert history_event_score(row) == history_event_score(dict(row))
    assert 0.0 <= history_event_score(row) <= 1.0
