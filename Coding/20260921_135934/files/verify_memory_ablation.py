"""CPU-only verification for the memory_ablation observation switch.

Checks, against one captured boundary that contains history and topology:
  1. new code with the switch off is bit-identical to the HEAD baseline;
  2. switch on keeps every tensor shape/dtype, blanks only the history and
     traversed-topology segments, and removes exactly the edges that touch
     those segments;
  3. on a boundary without history/topology the switch is an identity;
  4. make_env(memory_ablation=True) reaches RawGraphFeatures unchanged.

Run: PYTHONPATH=graph_scorer:graph_scorer/scripts:graph_scorer/tests \
     python3 Coding/20260921_135934/files/verify_memory_ablation.py
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]

from graph_scorer.c3.planning.bridge import PerceptionCapability
from graph_scorer.c3.planning.contracts import PlanControl, RequestArm
from graph_scorer.c3.planning.delivered_route_facts import (
    DeliveredOccupancyRouteFactsBuilder)
from graph_scorer.c3.planning.habitat_rgbd_belief import DeliveredRgbdBeliefProducer
from graph_scorer.c3.world_model.decision import ObservedDecisionBuilder
from graph_scorer.c3.world_model.observations import build_observed_boundary
from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures, NODE_TYPES
from test_traversed_topology import _append

ROBOTS = ('g1', 'go2', 'wheeled')


def load_baseline_encoder_class():
    """Load the pre-change RawGraphFeatures from git HEAD as a sibling module."""
    src = subprocess.run(
        ['git', '-C', str(REPO), 'show',
         'HEAD:graph_scorer/graph_scorer/c3/world_model/raw_graph.py'],
        capture_output=True, check=True, text=True).stdout
    name = 'graph_scorer.c3.world_model.raw_graph_head_baseline'
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = 'graph_scorer.c3.world_model'
    exec(compile(src, 'raw_graph_head_baseline.py', 'exec'), module.__dict__)
    return module.RawGraphFeatures


def ingest(producer, tick):
    for i, robot in enumerate(ROBOTS):
        rgb = np.full((24, 32, 3), i * 40, np.uint8)
        depth = np.full((24, 32), 2., np.float32)
        transform = np.eye(4)
        transform[1, 3] = 1.
        transform[0, 3] = i * .2
        producer.ingest(robot_id=robot, frame_id=f'{robot}:{tick}', rgb=rgb,
                        depth=depth, world_from_camera=transform, floor_y_m=0.,
                        capture_time=tick, arrival_time=tick, ready_time=tick,
                        delivery_time=tick, information_cutoff=tick)


def make_fixture():
    torch.set_num_threads(1)
    producer = DeliveredRgbdBeliefProducer(
        origin_xy=(-4, -4), shape=(40, 40), resolution_m=.2, pixel_stride=1)
    caps = {r: PerceptionCapability(True, False, False) for r in ROBOTS}
    runtime = ObservedDecisionBuilder('探索整栋建筑', caps)

    def boundary(tick, route_watermarks=None):
        ingest(producer, tick)
        policy = producer.policy_input(
            information_cutoff=tick,
            robot_rows=[(r, r, i * .2, 0., 100., True) for i, r in enumerate(caps)])
        policy['incumbent_controls'] = tuple(
            PlanControl(r, RequestArm.HOLD) for r in caps)
        if route_watermarks is not None:
            policy['delivered_watermarks'] = route_watermarks
        kw = {k: v for k, v in policy.items()
              if k not in ('schema_version', 'provenance', 'route_facts_by_binding')}
        decision = runtime.decide(
            **kw, route_facts_builder=DeliveredOccupancyRouteFactsBuilder(
                required_clearance_m_by_robot={r: .05 for r in caps}))
        result = build_observed_boundary(
            policy, decision, producer.delivered_rgbd(information_cutoff=tick),
            episode_id='scene:episode')
        return result, decision

    return boundary, runtime


def encode_pair(boundary, decision):
    off = RawGraphFeatures()
    on = RawGraphFeatures(memory_ablation=True)
    return off(boundary, decision), on(boundary, decision), off


def segment_slices(encoder):
    history = slice(encoder.offsets['history'],
                    encoder.offsets['history'] + encoder.capacities['history'])
    topology = slice(encoder.topology_offset, encoder.count)
    rest = slice(0, encoder.offsets['history'])
    return rest, history, topology


def check_same_layout(a, b):
    assert set(a) == set(b), 'observation keys differ'
    for key in a:
        assert a[key].shape == b[key].shape, f'{key} shape changed'
        assert a[key].dtype == b[key].dtype, f'{key} dtype changed'


def main():
    BaselineFeatures = load_baseline_encoder_class()

    # Scenario A: boundary with executed history and traversed topology.
    make, runtime = make_fixture()
    for robot in ROBOTS:
        _append(runtime.cycle.ledger_for(robot), tick=1)
    boundary, decision = make(2., {r: 1 for r in ROBOTS})

    encoder = RawGraphFeatures()
    rest, history, topology = segment_slices(encoder)
    baseline = BaselineFeatures()(boundary, decision)
    off, on, _ = encode_pair(boundary, decision)

    # 1. Switch off must be bit-identical to the HEAD baseline.
    check_same_layout(baseline, off)
    for key in baseline:
        assert np.array_equal(baseline[key], off[key]), \
            f'default path diverged from HEAD: {key}'
    print('PASS 1 default(off) == HEAD baseline, byte-identical, all keys:',
          sorted(baseline))

    # 2. Switch on: identical layout, memory segments blanked, rest untouched.
    check_same_layout(off, on)
    width = off['graphnodes'].reshape(len(off['graphmask']), -1).shape[-1]
    nodes_off = off['graphnodes'].reshape(-1, width)
    nodes_on = on['graphnodes'].reshape(-1, width)
    assert (nodes_off[history] != 0).any() and (nodes_off[topology] != 0).any(), \
        'fixture must contain nonzero history and topology features'
    assert not nodes_on[history].any(), 'history features must be zeroed'
    assert not nodes_on[topology].any(), 'topology features must be zeroed'
    assert np.array_equal(nodes_off[rest], nodes_on[rest]), \
        'non-memory node features changed'
    assert off['graphmask'][history].sum() == 3, 'fixture must hold 3 history nodes'
    assert off['graphmask'][topology].sum() > 0, 'fixture must hold topology nodes'
    assert not on['graphmask'][history].any(), 'history mask must be cleared'
    assert not on['graphmask'][topology].any(), 'topology mask must be cleared'
    assert np.array_equal(off['graphmask'][rest], on['graphmask'][rest])
    # Types keep the padding convention: history slots keep their type id,
    # topology slots fall back to zero like unused slots.
    assert np.array_equal(off['graphtypes'][:encoder.topology_offset],
                          on['graphtypes'][:encoder.topology_offset])
    assert not on['graphtypes'][topology].any(), 'topology types must be cleared'
    assert (off['graphtypes'][topology] == len(NODE_TYPES)).sum() > 0

    edge_width = 3 + (len(off['graphedges']) // len(off['edgemask']) - 3)
    edges_off = off['graphedges'].reshape(-1, edge_width)
    edges_on = on['graphedges'].reshape(-1, edge_width)
    n_off = int(off['edgemask'].sum())
    n_on = int(on['edgemask'].sum())
    assert 0 < n_on < n_off, 'ablation must drop a nonzero number of edges'
    live = edges_on[:n_on]
    in_memory = lambda idx: (idx >= encoder.offsets['history'])
    assert not in_memory(live[:, 0]).any() and not in_memory(live[:, 1]).any(), \
        'an edge touching history/topology survived the ablation'
    # Remaining edges keep their rows and relative order: the on-table equals
    # the off-table with every memory-touching row removed.
    expected = np.stack([row for row in edges_off[:n_off]
                         if not in_memory(row[0]) and not in_memory(row[1])])
    assert np.array_equal(live, expected), 'surviving edges changed or reordered'
    assert np.array_equal(edges_on[n_on:], np.zeros_like(edges_on[n_on:]))
    assert not on['edgemask'][n_on:].any() and on['edgemask'][:n_on].all()
    for key in ('candidates', 'candidatevalid', 'frameage'):
        assert np.array_equal(off[key], on[key]), f'{key} changed under ablation'
    print(f'PASS 2 ablation blanks history[{history.start}:{history.stop}] and '
          f'topology[{topology.start}:{topology.stop}], edges {n_off} -> {n_on}; '
          f'candidatecontext identical: '
          f'{np.array_equal(off["candidatecontext"], on["candidatecontext"])}')

    # 3. Boundary without history/topology: the switch is an exact identity.
    make_fresh, _ = make_fixture()
    first, first_decision = make_fresh(1.)
    off1, on1, _ = encode_pair(first, first_decision)
    for key in off1:
        assert np.array_equal(off1[key], on1[key]), \
            f'switch changed a memory-free observation: {key}'
    print('PASS 3 memory-free observation is identical with the switch on')

    # 4. Env-kwargs plumbing: worker-spec kwargs reach RawGraphFeatures.
    import c3_dreamerv3_habitat_env as habitat_env

    class FakeProvider:
        def __init__(self, **kwargs):
            assert 'memory_ablation' not in kwargs, \
                'memory_ablation must not leak into the Habitat provider'

        def close(self):
            pass

    original = habitat_env.HabitatObservedProvider
    habitat_env.HabitatObservedProvider = FakeProvider
    try:
        env = habitat_env.make_env(output='/tmp/memory_ablation_probe',
                                   scene='s', navmesh='n')
        assert env.encoder.memory_ablation is False
        env_on = habitat_env.make_env(output='/tmp/memory_ablation_probe',
                                      scene='s', navmesh='n',
                                      memory_ablation=True)
        assert env_on.encoder.memory_ablation is True
    finally:
        habitat_env.HabitatObservedProvider = original
    print('PASS 4 make_env(memory_ablation=...) reaches RawGraphFeatures; '
          'provider kwargs untouched')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    sys.exit(main())
