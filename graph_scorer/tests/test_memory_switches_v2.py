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


@pytest.fixture
def mission_boundary():
    pytest.importorskip('torch')
    import json
    from graph_scorer.c3.task_ir.llm_client import (
        StaticReplyBackend, TaskIRDecoder, build_parse_prompt)
    from graph_scorer.c3.task_ir.pipeline import TaskIRPipeline
    from graph_scorer.c3.planning.bridge import PerceptionCapability
    from graph_scorer.c3.planning.contracts import PlanControl, RequestArm
    from graph_scorer.c3.planning.delivered_route_facts import DeliveredOccupancyRouteFactsBuilder
    from graph_scorer.c3.planning.habitat_rgbd_belief import DeliveredRgbdBeliefProducer
    from graph_scorer.c3.world_model.decision import ObservedDecisionBuilder
    from graph_scorer.c3.world_model.observations import build_observed_boundary
    from test_traversed_topology import _append
    from test_world_model_observations import ingest

    instruction = 'Explore, open then inspect the door, with communication support.'
    payload = dict(schema_version='taskir_v3', subtasks=[
        dict(id='explore', type='explore_flat', priority=1),
        dict(id='open', type='manipulate', priority=3, semantic_goal=dict(
            target_kind='structure_class', operation='open', quantifier='any', label='door')),
        dict(id='inspect', type='semantic_search', floor=1, semantic_goal=dict(
            target_kind='structure_class', operation='inspect', quantifier='any', label='door')),
        dict(id='relay', type='comm_relay', support='inspect')],
        precedence=[['open', 'inspect']])
    backend = StaticReplyBackend({build_parse_prompt(instruction)[1]: json.dumps(payload)})
    caps = {r: PerceptionCapability(True, False, False) for r in ('g1', 'go2', 'wheeled')}
    runtime = ObservedDecisionBuilder(instruction, caps,
        task_ir_pipeline=TaskIRPipeline(TaskIRDecoder(backend)))
    assert runtime.parse_result.parser_source == 'llm_initial'
    assert not runtime.parse_result.clarification_required
    for robot in caps:
        _append(runtime.cycle.ledger_for(robot), tick=1)
    producer = DeliveredRgbdBeliefProducer(
        origin_xy=(-4, -4), shape=(40, 40), resolution_m=.2, pixel_stride=1)
    ingest(producer, 2.)
    policy = producer.policy_input(information_cutoff=2.,
        robot_rows=[(r, r, i*.2, 0., 100., True) for i, r in enumerate(caps)])
    policy['incumbent_controls'] = tuple(PlanControl(r, RequestArm.HOLD) for r in caps)
    policy['delivered_watermarks'] = {r: 1 for r in caps}
    kwargs = {k: v for k, v in policy.items()
              if k not in ('schema_version', 'provenance', 'route_facts_by_binding')}
    decision = runtime.decide(**kwargs, route_facts_builder=DeliveredOccupancyRouteFactsBuilder(
        required_clearance_m_by_robot={r: .05 for r in caps}))
    boundary = build_observed_boundary(policy, decision,
        producer.delivered_rgbd(information_cutoff=2.), episode_id='mission:episode')
    assert 'mission' not in boundary.metadata
    json.dumps(boundary.metadata)
    return boundary, decision, runtime.parse_result.mission


@pytest.mark.parametrize('history', [False, True])
@pytest.mark.parametrize('topology', [False, True])
@pytest.mark.parametrize('adaptive', [False, True])
def test_memory_controls_preserve_mission_graph(mission_boundary, monkeypatch,
                                                history, topology, adaptive):
    from copy import deepcopy
    import numpy as np
    from graph_scorer.c3.planning.hetero_graph import PlanHeteroGraph
    from graph_scorer.c3.world_model import raw_graph

    boundary, decision, mission = mission_boundary
    original = PlanHeteroGraph.from_payload(boundary.metadata['hetero_graph'])
    task_ids = original.node_sets['task'].ids
    assert set(task_ids) == {task.task_id for task in mission.subtasks}
    bound_tasks = {binding.source_task_id for binding in decision.cycle_result['bindings']}
    assert 'explore' in bound_tasks and 'relay' not in bound_tasks
    # Observe the actual reconstruction; the spy always delegates to the real builder.
    rebuilt = []
    build_graph = raw_graph.build_plan_hetero_graph
    def capture_graph(*args, **kwargs):
        graph = build_graph(*args, **kwargs)
        rebuilt.append(graph)
        return graph
    monkeypatch.setattr(raw_graph, 'build_plan_hetero_graph', capture_graph)
    frozen_boundary = deepcopy(boundary.metadata)
    frozen_memory = deepcopy(decision.cycle_result['route_memory'])
    expected = raw_graph.RawGraphFeatures()(boundary, decision)
    encoder = raw_graph.RawGraphFeatures(include_history=history, include_topology=topology,
                                        adaptive_history_enabled=adaptive)
    actual = encoder(boundary, decision)
    assert bool(rebuilt) is (not history or adaptive)
    assert decision.cycle_result['mission'] is mission
    model_graph = rebuilt[-1] if rebuilt else original
    assert model_graph.node_sets['task'].ids == task_ids
    np.testing.assert_array_equal(model_graph.node_sets['task'].x.numpy(),
                                  original.node_sets['task'].x.numpy())
    start = encoder.offsets['task']
    stop = start + encoder.capacities['task']
    np.testing.assert_array_equal(actual['graphmask'][start:stop], expected['graphmask'][start:stop])
    np.testing.assert_array_equal(
        actual['graphnodes'].reshape(encoder.count, -1)[start:stop],
        expected['graphnodes'].reshape(encoder.count, -1)[start:stop])
    for relation, pair in [('precedes', ('open', 'inspect')), ('supports', ('relay', 'inspect'))]:
        key = ('task', relation, 'task')
        before, after = original.edge_sets[key], model_graph.edge_sets[key]
        assert before.edge_index.T.tolist() == [[task_ids.index(task) for task in pair]]
        np.testing.assert_array_equal(after.edge_index.numpy(), before.edge_index.numpy())
        np.testing.assert_array_equal(after.edge_attr.numpy(), before.edge_attr.numpy())
        def packed_relation(obs):
            rows = obs['graphedges'].reshape(encoder.max_edges, -1)[obs['edgemask'] > 0]
            return rows[rows[:, 2] == raw_graph.RELATIONS.index(key)]
        np.testing.assert_array_equal(packed_relation(actual), packed_relation(expected))
    assert boundary.metadata == frozen_boundary
    assert decision.cycle_result['route_memory'] == frozen_memory
