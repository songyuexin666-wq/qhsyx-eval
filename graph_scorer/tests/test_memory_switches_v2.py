import pytest
from graph_scorer.c3.world_state.adaptive_history import select_history_rows


def test_disabled_adaptive_is_strict_last_32():
    rows = [dict(decision_tick_id=i, status='completed', controller_mode='goto') for i in range(40)]
    rows[0]['controller_mode'] = 'elevator'
    assert [r['decision_tick_id'] for r in select_history_rows(rows, maximum=32, adaptive=False)] == list(range(8, 40))


def test_memory_controls_validate_aliases():
    pytest.importorskip('torch')
    from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures
    for history in (False, True):
        for topology in (False, True):
            encoder = RawGraphFeatures(include_history=history, include_topology=topology)
            assert encoder.include_history is history
            assert encoder.include_topology is topology
    with pytest.raises(ValueError, match='contradict'):
        RawGraphFeatures(memory_ablation=True, include_history=True)
