from dataclasses import replace
from unittest.mock import patch
import json
import numpy as np
import pytest

from graph_scorer.c3.planning import action_space as space
from graph_scorer.c3.planning.contracts import (
    BindingKind, PlanningSnapshot, RequestArm, RobotCapability, RouteFacts,
    RobotBindingRoute, SpatialBindingV3)


def fixture(coalition=False):
    robots = tuple(RobotCapability(x, skill_profile=frozenset({'button_press'})) for x in ('a', 'b', 'c'))
    rows = [('near', 'same', 1.), ('duplicate', 'same', 2.), ('far', 'other', 9.)]
    bindings = tuple(SpatialBindingV3(name, BindingKind.FRONTIER, target, name,
        RequestArm.ASSIGN_FRONTIER, RouteFacts(name, 1., .2, distance_m=distance))
        for name, target, distance in rows)
    if coalition:
        bindings += (replace(bindings[0], binding_id='pair', target_id='pair', conflict_key='pair', coalition_required=True),)
    return PlanningSnapshot('fixture', 1, robots, bindings)


def test_every_online_and_oracle_plan_is_strictly_legal():
    snapshot = fixture(True)
    for menu in (space.build_plan_menu(snapshot, max_plan_actions=10000),
                 space.build_exhaustive_collection_menu(snapshot)):
        for plan in menu:
            space.validate_plan_action(snapshot, plan)


def test_online_oracle_untruncated_domain_is_identical():
    snapshot = fixture(True)
    online = space.build_plan_menu(snapshot, max_plan_actions=10000)
    oracle = space.build_exhaustive_collection_menu(snapshot)
    assert {p.plan_id for p in online} == {p.plan_id for p in oracle}


def test_diversity_route_distance_and_storage_order():
    snapshot = replace(fixture(), robots=fixture().robots[:1])
    menu = space.build_plan_menu(snapshot, max_plan_actions=3)
    assert [p.members[0].binding_id for p in menu[1:]] == ['near', 'far']
    changed = replace(snapshot, robot_binding_routes=tuple(RobotBindingRoute('a', b.binding_id,
        replace(b.route, distance_m=0.1 if b.binding_id == 'far' else 10.)) for b in snapshot.bindings))
    assert space.build_plan_menu(changed, max_plan_actions=2)[1].members[0].binding_id == 'far'
    assert space.build_plan_menu(replace(snapshot, bindings=snapshot.bindings[::-1]), max_plan_actions=3) == menu
    atoms = space.enumerate_legal_plans(snapshot, max_atoms_per_robot=2)
    assert {m.target_id for p in atoms.plans for m in p.members} == {'same', 'other'}


def test_rare_interaction_retained():
    snapshot = fixture()
    press = replace(snapshot.bindings[0], binding_id='press', target_id='button',
                    conflict_key='button', request_arm=RequestArm.PRESS)
    snapshot = replace(snapshot, bindings=snapshot.bindings + (press,))
    menu = space.build_plan_menu(snapshot, max_plan_actions=2, max_atoms_per_robot=2)
    assert menu[0].status_quo
    assert any(m.request_arm == RequestArm.PRESS for m in menu[1].members)


def test_cap_is_incomplete_and_never_a_known_denominator():
    from profile_c3_latency_and_menu import menu_coverage
    snapshot = fixture()
    result = space.enumerate_legal_plans(snapshot, max_candidates=2)
    assert not result.complete and result.total_candidates is None and len(result.plans) == 2
    report = menu_coverage(snapshot, [8], max_candidates=2, max_atoms_per_robot=1)
    assert report['full_set_total'] is None
    assert report['by_k']['8']['full_miss_fraction'] is None
    assert report['atom_pruning_miss_fraction'] is None
    with pytest.raises(space.MenuEnumerationIncomplete):
        space.build_exhaustive_collection_menu(snapshot, max_candidates=2)
    with pytest.raises(space.MenuEnumerationIncomplete):
        space.build_plan_menu(snapshot, max_candidates=2)


def test_legal_atoms_are_computed_once_per_enumeration():
    with patch.object(space, 'legal_atomic_assignments', wraps=space.legal_atomic_assignments) as atoms:
        result = space.enumerate_legal_plans(fixture(True))
    assert result.complete and atoms.call_count == 1


def test_known_percentiles_and_tree_synchronization():
    from profile_c3_latency_and_menu import timing_summary, synchronize_tree, measure
    stats = timing_summary([1., 2., 3., 4., 5.])
    assert stats['median_ms'] == 3. and stats['p95_ms'] == pytest.approx(4.8)
    events = []
    class Async:
        def block_until_ready(self):
            events.append('sync')
    synchronize_tree({'a': Async(), 'b': [Async(), (Async(),)]})
    assert events == ['sync'] * 3
    events.clear()
    def call():
        events.append('call')
        return {'a': Async(), 'b': Async()}
    result = measure(call, repeats=3, warmup=2)
    assert events == ['call', 'sync', 'sync'] * 5
    assert len(result['samples_ms']) == 3 and result['warmup_iterations'] == 2


def test_menu_contract_blocks_unversioned_slot_replay(tmp_path):
    from train_c3_dreamerv3_official import ensure_menu_contract
    (tmp_path / 'replay').mkdir()
    (tmp_path / 'replay' / 'old.npz').write_bytes(b'old')
    with pytest.raises(ValueError, match='menu'):
        ensure_menu_contract(tmp_path)
    (tmp_path / 'replay' / 'old.npz').unlink()
    ensure_menu_contract(tmp_path)
    saved = json.loads((tmp_path / 'menu_contract.json').read_text())
    assert saved['menu_contract_version'] == space.MENU_CONTRACT_VERSION
    (tmp_path / 'menu_contract.json').write_text(json.dumps({'menu_contract_version': 'legacy'}))
    with pytest.raises(ValueError, match='menu'):
        ensure_menu_contract(tmp_path)


def test_full_four_robot_domain_and_exact_cap_boundary():
    snapshot = fixture(True)
    snapshot = replace(snapshot, robots=snapshot.robots + (replace(snapshot.robots[0], robot_id='d'),))
    full = space.enumerate_legal_plans(snapshot)
    assert max(len(p.members) for p in full.plans) == 4
    assert space.enumerate_legal_plans(snapshot, max_candidates=len(full.plans)).complete
    oracle = space.build_exhaustive_collection_menu(snapshot)
    assert {p.plan_id for p in oracle} == {p.plan_id for p in full.plans}
    for plan in oracle:
        space.validate_plan_action(snapshot, plan)
    with pytest.raises(ValueError, match='restrict'):
        space.build_exhaustive_collection_menu(snapshot, max_joint_members=3)


def test_complete_coverage_separates_atomic_and_k_loss():
    from profile_c3_latency_and_menu import menu_coverage
    snapshot = fixture()
    report = menu_coverage(snapshot, [2, 1000], max_atoms_per_robot=1)
    total, pruned = report['full_set_total'], report['atom_pruned_set_total']
    assert total > pruned
    assert report['atom_pruning_missed_count'] == total - pruned
    assert report['by_k']['2']['k_pruning_missed_count'] == pruned - 2
    assert report['by_k']['2']['full_miss_fraction'] == (total - 2) / total
    assert report['by_k']['1000']['k_pruning_miss_fraction'] == 0
    assert report['by_k']['1000']['full_miss_fraction'] == (total - pruned) / total


def test_snapshot_json_roundtrip_and_versioned_digest(tmp_path):
    from dataclasses import asdict
    from profile_c3_latency_and_menu import load_snapshot
    from graph_scorer.c3.planning.canonical import sha256_hex
    snapshot = fixture(True)
    path = tmp_path / 'snapshot.json'
    path.write_text(json.dumps(asdict(snapshot), default=list))
    assert load_snapshot(path) == snapshot
    menu = space.build_plan_menu(snapshot)
    assert space.explicit_plan_menu_digest(menu) != sha256_hex({'plans': tuple(menu), 'provenance': {}})


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_caps_fail_closed(value):
    with pytest.raises(ValueError):
        space.enumerate_legal_plans(fixture(), max_candidates=value)
    with pytest.raises(ValueError):
        space.enumerate_legal_plans(fixture(), max_atoms_per_robot=value)


def test_cpu_cli_records_real_samples_without_fabricated_gpu_stages(tmp_path):
    from profile_c3_latency_and_menu import main
    path = tmp_path / 'smoke.json'
    report = main(['--output', str(path), '--repeats', '2', '--warmup', '1'])
    assert json.loads(path.read_text()) == report
    assert report['coverage']['full_set_complete']
    assert report['worker_reset_ms'] is None and report['graph_encoder_latency'] is None
    for k in ('8', '16', '32', '64'):
        row = report['by_k'][k]
        assert row['actor'] is None
        assert row['valid_count'] == int(k)
        for stage in ('legality_and_enumeration', 'menu_ranking', 'semantic_tensorization', 'component_end_to_end'):
            assert len(row[stage]['samples_ms']) == 2
            assert row[stage]['warmup_iterations'] == 1


def test_timing_excludes_prepare_and_warmup_and_syncs_before_stop(monkeypatch):
    import profile_c3_latency_and_menu as profiler
    events = []
    class Async:
        def block_until_ready(self):
            events.append('sync')
    def prepare():
        events.append('prepare')
        return Async()
    def call(value):
        events.append('call')
        return {'a': Async(), 'b': [Async()]}
    def clock():
        events.append('clock')
        return len(events) * 1000000
    monkeypatch.setattr(profiler.time, 'perf_counter_ns', clock)
    result = profiler.measure(call, repeats=2, warmup=1, prepare=prepare)
    assert events == ['prepare', 'sync', 'call', 'sync', 'sync'] + [
        'prepare', 'sync', 'clock', 'call', 'sync', 'sync', 'clock'] * 2
    assert result['samples_ms'] == [4., 4.]


def test_actor_component_stages_are_real_and_per_k():
    from argparse import Namespace
    from profile_c3_latency_and_menu import actor_profile
    from graph_scorer.c3.planning.candidate_semantics import tensorize_semantic_candidates
    args = Namespace(platform='cpu', units=8, belief_width=16, seed=7, repeats=1, warmup=1)
    snapshot = fixture()
    for k in (8, 16):
        calls = []
        def pipeline():
            calls.append(k)
            return tensorize_semantic_candidates(snapshot, space.build_plan_menu(snapshot, max_plan_actions=k),
                robot_ids=('a', 'b', 'c'), max_plans=k).learning_inputs()
        features = pipeline()
        result = actor_profile(features, args, pipeline)
        assert result['model_evidence'] == 'untrained_architecture_only'
        assert result['input_shapes']['candidate_valid'] == [1, k]
        assert result['output_shapes']['logits'] == [1, k]
        assert len(calls) == 3  # initial features + warmup + timed entire pipeline
        for stage in ('host_to_device', 'device_to_host', 'actor_forward', 'action_selection', 'component_end_to_end'):
            assert result[stage]['sample_count'] == 1
        assert result['device_to_host']['input_preparation'] == 'excluded_and_synchronized'
