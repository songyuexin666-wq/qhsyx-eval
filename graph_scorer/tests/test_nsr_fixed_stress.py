"""Synthetic task programs only. No simulator or renderer is constructed."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest

from c3_evaluation_contract import file_sha256
from c3_nsr_experiments import stress_commands
from c3_nsr_stress import fixed_stress_cases
from train_c3_dreamerv3_official import worker_specs


@pytest.fixture
def source(tmp_path):
    scene = tmp_path / 'fixture.scene'
    scene.write_bytes(b'fixture')
    variants = []
    for i, (kind, action) in enumerate([('door', 'open'), ('button', 'press')]):
        target = dict(kind=kind, target_id=f'fixture-{i}', label=kind)
        if kind == 'button':
            target['facility'] = dict(type='elevator', action='call', served_floor=0)
        goal = dict(operation=action, label=kind)
        variants.append(dict(variant_id=str(i), protocol_episode_id=f'unit-{i}',
            taskir=dict(subtasks=[dict(type='manipulate', semantic_goal=goal)]),
            instruction=action, skill_targets=[target], spawn_center_xyz=[0, 0, i],
            reset_seed=i, semantic_seed=i+2, interaction_failure_seed=i+4,
            condition_id='default', interaction_failure_probability=0.))
    return dict(kwargs=dict(output=str(tmp_path / 'original'), episode_segments=64,
                            schedule_semantics='benchmark_per_scene_v1'),
                worker_scenes=[dict(scene_id='unit', scene=str(scene), navmesh=str(scene),
                    scene_sha256=file_sha256(scene), task_variants=variants)])


def test_singleton_workers_reproduce_command_bytes(source, tmp_path):
    previous = deepcopy(source)
    cases = fixed_stress_cases(source)
    assert source == previous
    assert [case['episode_id'] for case in cases] == ['unit-0', 'unit-1']
    assert len({case['protocol']['protocol_id'] for case in cases}) == 2
    for i, case in enumerate(cases):
        spec, protocol = case['worker_spec'], case['protocol']
        kwargs = spec['kwargs']
        assert kwargs['nsr_enabled'] and kwargs['kb_enabled']
        assert kwargs['nsr_entity_capacity'] == 128
        assert kwargs['output'] != source['kwargs']['output']
        assert kwargs['nsr_stress_protocol'] == protocol
        scene, = spec['worker_scenes']
        variant, = scene['task_variants']
        assert variant == source['worker_scenes'][0]['task_variants'][i]
        assert protocol['skill'] == ('OPEN', 'PRESS')[i]
        assert protocol['target_id'] == variant['skill_targets'][0]['target_id']
        assert protocol['seed'] == variant['interaction_failure_seed']
        assert protocol['alternatives'] == []
        path = tmp_path / 'fixture.json'
        path.write_text(json.dumps(spec, indent=2) + '\n')
        args = '--run a --dataset b --nsr-experiment c --episodes 1 --worker-python d --upstream e'.split()
        stress_commands(dict(schema='c3_nsr_stress_experiment_v1', protocol=protocol,
            worker_spec=str(path), learner_python='python',
            evaluation_args=args + ['--max-segments', str(protocol['window'])]), tmp_path)
        assert (tmp_path / 'stress-worker.json').read_bytes() == path.read_bytes()


@pytest.fixture
def provider(monkeypatch):
    pytest.importorskip('torch')
    import c3_dreamerv3_habitat_env as env
    monkeypatch.setattr(env, 'ObservedPlanEnv', lambda provider, **kw: provider)
    monkeypatch.setitem(sys.modules, 'habitat_sim', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'habitat_sim.utils.common',
                        SimpleNamespace(quat_from_angle_axis=None, quat_rotate_vector=None))
    return env.make_env


@pytest.fixture
def configured(source):
    spec = fixed_stress_cases(source)[1]['worker_spec']
    return worker_specs(spec, 1)[0]['kwargs']


def test_provider_accepts_exactly_one_bound_reset(provider, configured):
    instance = provider(**configured)
    assert instance.current_scene_assignment['protocol_episode_id'] == 'unit-1'
    with pytest.raises(ValueError, match='exhausted'):
        instance._activate_scene(1)


@pytest.mark.parametrize('field', ['reset_seed', 'semantic_seed', 'interaction_failure_seed',
                                    'spawn_center_xyz', 'interaction_failure_probability'])
def test_binding_survives_worker_expansion(provider, source, field):
    spec = fixed_stress_cases(source)[0]['worker_spec']
    variant, = spec['worker_scenes'][0]['task_variants']
    variant[field] = [9, 9, 9] if field == 'spawn_center_xyz' else 1
    with pytest.raises(ValueError):
        provider(**worker_specs(spec, 1)[0]['kwargs'])


@pytest.mark.parametrize('change', ['scene', 'variant', 'copy', 'hash', 'offset', 'legacy',
                                     'unbound', 'stripped', 'fault', 'protocol'])
def test_provider_rejects_ambiguous_assignment(provider, configured, change):
    kw = configured
    if change == 'scene':
        kw['scene_schedule'] *= 2
    elif change == 'variant':
        kw['scene_schedule'][0]['task_variants'] *= 2
    elif change == 'copy':
        kw['task_variants'] = []
    elif change == 'hash':
        from pathlib import Path
        Path(kw['scene']).write_bytes(b'changed')
    elif change == 'offset':
        kw['episode_index_offset'] = 1
    elif change == 'legacy':
        kw['schedule_semantics'] = 'legacy_global_v1'
    elif change == 'unbound':
        kw['nsr_stress_protocol']['protocol_id'] = 'nsr-stress-other'
    elif change == 'stripped':
        kw.update(scene_schedule=[], task_variants=[])
    elif change == 'fault':
        kw['interaction_failure_probability'] = .2
    else:
        kw['nsr_stress_protocol']['target_id'] = 'other'
    with pytest.raises(ValueError):
        provider(**kw)


def test_unscheduled_stress_still_requires_matching_asset(provider, configured):
    configured.update(scene_schedule=[], task_variants=[], schedule_semantics='legacy_global_v1')
    configured['nsr_stress_protocol']['protocol_id'] = 'nsr-stress-unit'
    assert provider(**configured).nsr_stress
    configured['nsr_stress_protocol']['scene_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='asset mismatch'):
        provider(**configured)


@pytest.mark.parametrize('change', ['duplicate', 'hash', 'seed', 'floor', 'fault', 'variant_scene'])
def test_invalid_source(source, change):
    scene, = source['worker_scenes']
    first, second = scene['task_variants']
    if change == 'duplicate':
        second['protocol_episode_id'] = first['protocol_episode_id']
    elif change == 'hash':
        scene['scene_sha256'] = '0' * 64
    elif change == 'seed':
        first['semantic_seed'] = False
    elif change == 'floor':
        second['skill_targets'][0]['facility']['served_floor'] = 1
    elif change == 'fault':
        first['interaction_failure_probability'] = .5
    else:
        second['scene'] = 'other'
    with pytest.raises(ValueError):
        fixed_stress_cases(source)
