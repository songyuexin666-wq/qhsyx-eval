from copy import deepcopy

import pytest

from graph_scorer.c3.world_state.route_ledger import RobotLocalRouteLedger
from graph_scorer.c3.world_state.team_memory import TeamDeliveredRouteMemoryBuilder
from graph_scorer.c3.world_state.traversed_topology import (
    append_executed_route,
    bfs_subgraph,
    validate_traversed_topology,
)


def _append(ledger, tick=1, points=None, floors=None, **overrides):
    points = points or [[tick - 1.0, 0.0, 0.0], [float(tick), 0.0, 0.0]]
    floors = [0] * len(points) if floors is None else floors
    row = dict(
        run_id="run",
        scene_id="scene",
        episode_id="episode",
        segment_instance_id=f"tick-{tick}",
        decision_tick_id=tick,
        physics_tick_begin=tick - 1,
        physics_tick_end=tick,
        robot_id=ledger.robot_id,
        embodiment_provider_sha256="provider",
        controller_mode="navigate",
        intended_binding_id="binding",
        plan_id="plan",
        admission_id="admission",
        receipt_sha256="receipt",
        map_evidence_id_at_dispatch="map",
        topology_edge_ids=[],
        frontier_lineage_ids=[],
        delivered_coverage_delta_m2=0.0,
        energy_delta=0.0,
        comm_event_delta=0,
        min_body_clearance_m=1.0,
        mean_body_clearance_m=1.0,
        unknown_path_ratio=0.0,
        contact_count=0,
        nonzero_control_zero_motion_s=0.0,
        goal_progress_delta_m=1.0,
        status="completed",
        failure_reason="",
        capture_time=float(tick),
        local_commit_time=float(tick),
    )
    row.update(overrides)
    return append_executed_route(
        ledger, points_xyz=points, floor_ids=floors, row=row
    )


def _memory(ledgers, cutoff, watermarks):
    return TeamDeliveredRouteMemoryBuilder().build(
        cutoff, int(cutoff), ledgers, watermarks, "map", "robots"
    )


def test_delivery_cutoff_excludes_future_geometry():
    ledger = RobotLocalRouteLedger("r")
    _append(ledger)
    before = _memory([ledger], 1, {"r": 1})
    _append(ledger, 2)
    assert _memory([ledger], 1, {"r": 1}) == before
    assert _memory([ledger], 1, {"r": 2})["traversed_topology"] == before[
        "traversed_topology"
    ]


def test_topology_outlives_the_32_segment_short_history():
    ledger = RobotLocalRouteLedger("r")
    for tick in range(1, 41):
        _append(ledger, tick)
    memory = _memory([ledger], 40, {"r": 40})
    assert len(memory["robot_recent_keyframes"]["r"]) == 32
    assert len(memory["traversed_topology"]["nodes"]) == 41
    assert len(memory["traversed_topology"]["edges"]) == 40


def test_adaptive_history_keeps_topology_but_selects_event_rows():
    ledger = RobotLocalRouteLedger("r")
    for tick in range(1, 41):
        _append(ledger, tick, controller_mode=(
            "select elevator" if tick == 5 else "navigate"),
            topology_edge_ids=("lift",) if tick == 5 else (),
            failure_reason="blocked" if tick == 10 else "")
    memory = TeamDeliveredRouteMemoryBuilder(
        w_recent=32, adaptive_history=True,
        history_budget_min=8, history_budget_max=32,
    ).build(40, 40, [ledger], {"r": 40}, "map", "robots")
    ticks = {row["decision_tick_id"]
             for row in memory["robot_recent_keyframes"]["r"]}
    assert 5 in ticks and 10 in ticks
    assert len(memory["robot_recent_keyframes"]["r"]) <= 32
    assert len(memory["traversed_topology"]["edges"]) == 40


def test_executed_routes_keep_arc_length_and_robot_components():
    first, second = RobotLocalRouteLedger("first"), RobotLocalRouteLedger("second")
    _append(first, points=[[0, 0, 0], [0.4, 0, 0], [0.4, 0, 0.4]])
    _append(second, points=[[0, 0, 0.01], [0.4, 0, 0.01]])
    topology = _memory(
        [first, second], 1, {"first": 1, "second": 1}
    )["traversed_topology"]
    assert len(topology["nodes"]) == 4
    assert sorted(edge["length_m"] for edge in topology["edges"]) == pytest.approx(
        [0.4, 0.8]
    )
    assert len(bfs_subgraph(topology, "first")["nodes"]) == 2


def test_floor_change_is_an_executed_cross_floor_edge():
    ledger = RobotLocalRouteLedger("r")
    _append(ledger, points=[[0, 0, 0], [0, 3, 0]], floors=[0, 1])
    topology = _memory([ledger], 1, {"r": 1})["traversed_topology"]
    assert {node["floor"] for node in topology["nodes"]} == {0, 1}
    assert topology["edges"][0]["length_m"] == 3
    validate_traversed_topology(topology)


def test_nearby_but_unexecuted_routes_do_not_gain_phantom_edges():
    ledger = RobotLocalRouteLedger("r")
    _append(ledger)
    _append(ledger, 2, points=[[100, 0, 0], [101, 0, 0]])
    topology = _memory([ledger], 2, {"r": 2})["traversed_topology"]
    assert len(bfs_subgraph(topology, "r")["nodes"]) == 2


def test_bfs_returns_a_bounded_induced_subgraph():
    ledger = RobotLocalRouteLedger("r")
    _append(
        ledger,
        points=[[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 0, 0]],
    )
    topology = _memory([ledger], 1, {"r": 1})["traversed_topology"]
    selected = bfs_subgraph(topology, "r", max_hops=2, max_nodes=4)
    assert len(selected["edges"]) == 4
    assert len(bfs_subgraph(topology, "r", max_nodes=2)["nodes"]) == 2
    assert len(bfs_subgraph(topology, "r", max_hops=0)["nodes"]) == 1
    shuffled = deepcopy(topology)
    shuffled["nodes"].reverse()
    shuffled["edges"].reverse()
    assert bfs_subgraph(shuffled, "r") == selected


@pytest.mark.parametrize(
    "points,floors",
    [([[0, 0]], [0]), ([[0, float("nan"), 0]], [0]), ([[0, 0, 0]], [])],
)
def test_malformed_executed_geometry_is_rejected(points, floors):
    ledger = RobotLocalRouteLedger("r")
    with pytest.raises(ValueError):
        _append(ledger, points=points, floors=floors)


@pytest.mark.parametrize("max_nodes", [3, 4])
def test_bfs_orders_branches_and_edges_independently_of_episode_uuid(max_nodes):
    root, left, right, upstairs = [0, 0, 0], [-1, 0, 0], [2, 0, 0], [-4, 3, 0]
    digests = set()
    for episode_id in ("00000000-0000-4000-8000-000000000001",
                       "00000000-0000-4000-8000-000000000002"):
        ledger = RobotLocalRouteLedger("r")
        _append(ledger, episode_id=episode_id,
                points=[left, root, right, root, upstairs, root],
                floors=[0, 0, 0, 0, 1, 0])
        topology = _memory([ledger], 1, {"r": 1})["traversed_topology"]
        original = deepcopy(topology)
        sub = bfs_subgraph(topology, "r", max_nodes=max_nodes)
        assert topology == original
        digests.add(topology["topology_sha256"])

        positions = {node["node_id"]: node["position_xyz"] for node in sub["nodes"]}
        assert list(positions.values()) == [root, left, right, upstairs][:max_nodes]
        assert sub["hops"] == [0] + [1] * (max_nodes - 1)
        edges = [(positions[e["source"]], positions[e["target"]], e["length_m"])
                 for e in sub["edges"]]
        assert edges == [(left, root, 1), (root, right, 2), (root, upstairs, 5)][:max_nodes - 1]
    assert len(digests) == 2


def test_bfs_signed_zero_branches_keep_the_same_successor_across_episode_uuids():
    root, neg, pos = [0, 0, 2], [-0.0, 0, 0], [+0.0, 0, 0]
    left, right = [-2, 0, 0], [2, 0, 0]
    # These UUIDs reverse the ID order of the two zero nodes.
    for episode_id in ("00000000-0000-4000-8000-000000000001",
                       "00000000-0000-4000-8000-000000000006"):
        ledger = RobotLocalRouteLedger("r")
        _append(ledger, episode_id=episode_id,
                points=[left, neg, root, pos, right, pos, root])
        topology = _memory([ledger], 1, {"r": 1})["traversed_topology"]
        sub = bfs_subgraph(topology, "r", max_nodes=4)
        positions = [node["position_xyz"] for node in sub["nodes"]]
        assert positions == [root, neg, pos, left]
        assert [p[0].hex() for p in positions[1:3]] == [(-0.0).hex(), (+0.0).hex()]
