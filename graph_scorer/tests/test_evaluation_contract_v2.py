import json
import pickle
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from c3_evaluation_contract import (
    pin_checkpoint, verify_checkpoint, load_checkpoint, validate_checkpoint_audit,
    episode_metrics_v2, horizon_valid_counts, aggregate_openloop_metrics,
)


def checkpoint_run(tmp_path):
    run = tmp_path / 'run'
    saved = run / 'ckpt' / 'step1'
    saved.mkdir(parents=True)
    (saved / 'done').write_bytes(b'')
    (saved / 'agent.pkl').write_bytes(pickle.dumps({'weights': np.arange(3)}))
    (run / 'ckpt' / 'latest').write_text('step1')
    (run / 'config.yaml').write_text('agent: test\n')
    return run


def test_pin_survives_latest_change_and_source_deletion(tmp_path):
    run = checkpoint_run(tmp_path)
    pinned = pin_checkpoint(run, tmp_path / 'out')
    original = (Path(pinned['path']) / 'agent.pkl').read_bytes()
    (run / 'ckpt' / 'latest').write_text('step2')
    shutil.rmtree(run)
    verify_checkpoint(pinned)
    assert pinned['id'] == 'step1'
    assert (Path(pinned['path']) / 'agent.pkl').read_bytes() == original
    assert Path(pinned['config_path']).read_text() == 'agent: test\n'


def test_pin_rejects_incomplete_and_unsafe_ids(tmp_path):
    run = checkpoint_run(tmp_path)
    (run / 'ckpt' / 'step1' / 'done').unlink()
    with pytest.raises(ValueError, match='complete'):
        pin_checkpoint(run, tmp_path / 'out')
    with pytest.raises(ValueError):
        pin_checkpoint(run, tmp_path / 'out', '../step1')


@pytest.mark.parametrize('filename', ['agent.pkl', '../config.yaml', 'done'])
def test_modified_snapshot_rejected(tmp_path, filename):
    pinned = pin_checkpoint(checkpoint_run(tmp_path), tmp_path / 'out')
    path = Path(pinned['path']) / filename
    path.chmod(0o600)
    path.write_bytes(b'modified')
    with pytest.raises(ValueError, match='checkpoint'):
        verify_checkpoint(pinned)


def test_load_uses_explicit_completed_snapshot_and_checks_after_load(tmp_path):
    import elements
    pinned = pin_checkpoint(checkpoint_run(tmp_path), tmp_path / 'out')
    class Saveable:
        def save(self):
            return None
        def load(self, data):
            self.weights = data['weights']
    agent = Saveable()
    load_checkpoint(elements, agent, pinned)
    np.testing.assert_array_equal(agent.weights, np.arange(3))
    with mock.patch.object(elements.Checkpoint, 'load') as load:
        load_checkpoint(elements, agent, pinned)
        assert str(load.call_args.kwargs['path']) == pinned['path']
        assert load.call_args.kwargs['keys'] == ['agent']
    def corrupt(**kwargs):
        path = Path(pinned['path']) / 'agent.pkl'
        path.chmod(0o600)
        path.write_bytes(b'changed while loading')
    with mock.patch.object(elements.Checkpoint, 'load', side_effect=corrupt):
        with pytest.raises(ValueError):
            load_checkpoint(elements, agent, pinned)


def test_pin_rejects_source_mutation_during_copy(tmp_path):
    run = checkpoint_run(tmp_path)
    copy = shutil.copy2
    def mutate(source, target):
        result = copy(source, target)
        if Path(source).name == 'agent.pkl':
            Path(source).write_bytes(b'race')
        return result
    with mock.patch('c3_evaluation_contract.shutil.copy2', side_effect=mutate):
        with pytest.raises(ValueError, match='changed'):
            pin_checkpoint(run, tmp_path / 'out')


def test_audit_covers_loaded_bytes_not_just_run(tmp_path):
    pinned = pin_checkpoint(checkpoint_run(tmp_path), tmp_path / 'out')
    audit = dict(source_runs=[pinned['source_run']], evidence={
        pinned['source_agent_path']: pinned['agent_sha256'],
        pinned['source_config_path']: pinned['config_sha256']})
    validate_checkpoint_audit(pinned, audit)
    audit['evidence'][pinned['source_agent_path']] = 'wrong'
    with pytest.raises(ValueError, match='audit'):
        validate_checkpoint_audit(pinned, audit)


def test_discounted_returns_and_physical_ledger(tmp_path):
    ledger = [dict(reward=r, raw=dict(time_s=2, collision_count=1, energy_wh=.5))
              for r in (1, 2, 3)]
    result = episode_metrics_v2([1, 2, 3], ledger, scene_id='actual', checkpoint=None)
    assert result['schema'] == 'episode_metrics_v2'
    assert result['discounted_return'] == pytest.approx(1 + .997*2 + .997**2*3)
    assert result['return_'] == result['undiscounted_return'] == 6
    assert result['discount_gamma'] == .997
    assert result['physical_totals'] == dict(time_s=6., collision_count=3., energy_wh=1.5)
    assert result['checkpoint'] is None
    with pytest.raises(ValueError, match='ledger'):
        episode_metrics_v2([1, 2], ledger)


def test_short_episodes_have_no_h20_evidence():
    episodes = [(dict(is_last=np.array([False]*7 + [True]*21)), None)]
    assert horizon_valid_counts(episodes, 8) == {'1': 0, '5': 0, '10': 0, '20': 0}
    reports = [{'openloop/h20/valid_count': 0., 'openloop/h20/reward_mae': 0.,
                'openloop/h20/graphmask/tp': 0., 'openloop/h20/graphmask/fp': 0.,
                'openloop/h20/graphmask/fn': 0.}]
    result = aggregate_openloop_metrics(reports)
    assert result['openloop/h20/valid_count'] == 0
    assert result['openloop/h20/reward_mae'] is None
    assert result['openloop/h20/graphmask/f1'] is None


def shard(tmp_path, index, **changes):
    report = dict(schema='c3_frozen_closedloop_report', method='priority',
        action_selection='priority', policy_platform=None, policy_impl_sha256=None,
        checkpoint_id=None, checkpoint_agent_sha256=None, frozen_sha256='suite',
        discount_gamma=.997, checkpoint=None, config_sha256='config', code_commit='code',
        code_sha256={'evaluate_c3_policy.py': 'source'},
        episodes=[dict(schema='episode_metrics_v2', index=index, task_complete=True,
            steps=3, coverage_fraction=1., minimum_floor_coverage_fraction=1.,
            return_=6., undiscounted_return=6., discounted_return=5.97,
            discount_gamma=.997, frozen_sha256='suite', checkpoint=None,
            config_sha256='config', code_commit='code',
            code_sha256={'evaluate_c3_policy.py': 'source'}, failure_reason='')])
    report.update(changes)
    directory = tmp_path / f'episode_{index}'
    directory.mkdir()
    path = directory / 'report.json'
    path.write_text(json.dumps(report))
    return path


@pytest.mark.parametrize('field,value', [('discount_gamma', .99),
    ('frozen_sha256', 'other'), ('checkpoint_agent_sha256', 'other')])
def test_summary_rejects_mixed_v2_contract(tmp_path, field, value):
    from summarize_c3_policy_evaluation import summarize
    shard(tmp_path, 0)
    shard(tmp_path, 1, **{field: value})
    with pytest.raises(ValueError):
        summarize(tmp_path, 2)


def test_summary_handles_v2(tmp_path):
    from summarize_c3_policy_evaluation import summarize
    shard(tmp_path, 0)
    result = summarize(tmp_path, 1)
    assert result['mean_discounted_return'] == 5.97
    assert result['mean_undiscounted_return'] == 6.


def actor_shard(tmp_path, index):
    path = shard(tmp_path, index)
    report = json.loads(path.read_text())
    checkpoint = dict(id='step1', agent_sha256='weights', config_sha256='model_config',
                      path=f'/output/episode_{index}/checkpoint_snapshot/step1')
    report.update(method='actor', action_selection='greedy', policy_platform='cpu',
                  policy_impl_sha256='policy', checkpoint_id='step1',
                  checkpoint_agent_sha256='weights', checkpoint=checkpoint)
    report['episodes'][0]['checkpoint'] = checkpoint.copy()
    path.write_text(json.dumps(report))
    return path


@pytest.mark.parametrize('field', ['checkpoint_id', 'checkpoint_agent_sha256'])
def test_summary_rejects_single_shard_top_nested_checkpoint_conflict(tmp_path, field):
    from summarize_c3_policy_evaluation import summarize
    path = actor_shard(tmp_path, 0)
    report = json.loads(path.read_text())
    report[field] = 'different'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='checkpoint'):
        summarize(tmp_path, 1)


@pytest.mark.parametrize('location', ['report', 'episode'])
@pytest.mark.parametrize('checkpoint', [None, {},
    dict(id=None, agent_sha256='weights', config_sha256='model_config'),
    dict(id='step1', agent_sha256=None, config_sha256='model_config'),
    dict(id='step1', agent_sha256='weights', config_sha256=None)])
def test_summary_rejects_missing_actor_checkpoint(tmp_path, location, checkpoint):
    from summarize_c3_policy_evaluation import summarize
    path = actor_shard(tmp_path, 0)
    report = json.loads(path.read_text())
    target = report if location == 'report' else report['episodes'][0]
    target['checkpoint'] = checkpoint
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='checkpoint'):
        summarize(tmp_path, 1)


@pytest.mark.parametrize('location,field,value', [
    ('report', 'checkpoint_id', 'step1'),
    ('report', 'checkpoint_agent_sha256', 'weights'),
    ('report', 'checkpoint', {}),
    ('report', 'checkpoint', dict(id='step1', agent_sha256='weights', config_sha256='model')),
    ('episode', 'checkpoint', {}),
    ('episode', 'checkpoint', dict(id='step1', agent_sha256='weights', config_sha256='model'))])
def test_summary_rejects_nonnull_priority_checkpoint(tmp_path, location, field, value):
    from summarize_c3_policy_evaluation import summarize
    path = shard(tmp_path, 0)
    report = json.loads(path.read_text())
    target = report if location == 'report' else report['episodes'][0]
    target[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='checkpoint'):
        summarize(tmp_path, 1)


@pytest.mark.parametrize('field,value', [
    ('config_sha256', 'different'), ('code_commit', 'different'),
    ('code_sha256', {'evaluate_c3_policy.py': 'different'})])
def test_summary_rejects_episode_config_code_mismatch(tmp_path, field, value):
    from summarize_c3_policy_evaluation import summarize
    path = actor_shard(tmp_path, 0)
    report = json.loads(path.read_text())
    report['episodes'][0][field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='episode v2 evidence'):
        summarize(tmp_path, 1)


def test_summary_handles_actor_checkpoint_with_shard_owned_paths(tmp_path):
    from summarize_c3_policy_evaluation import summarize
    actor_shard(tmp_path, 0)
    actor_shard(tmp_path, 1)
    result = summarize(tmp_path, 2)
    assert result['checkpoint_id'] == 'step1'
    assert result['checkpoint_agent_sha256'] == 'weights'
    assert result['episode_count'] == 2


def test_summary_preserves_legacy_reports(tmp_path):
    from summarize_c3_policy_evaluation import summarize
    path = shard(tmp_path, 0)
    report = json.loads(path.read_text())
    del report['discount_gamma']
    report['episodes'][0]['schema'] = 'legacy'
    path.write_text(json.dumps(report))
    result = summarize(tmp_path, 1)
    assert result['mean_return'] == 6.
    assert 'mean_discounted_return' not in result


def test_legacy_make_agent_call_uses_configured_factory(tmp_path):
    import elements
    import sys
    from types import SimpleNamespace
    from evaluate_c3_policy import make_agent
    run = checkpoint_run(tmp_path)
    (run / 'config.yaml').write_text('''agent:
  actor_type: semantic_set
seed: 7
jax:
  platform: cpu
  prealloc: false
  profiler: false
  precompile: false
logdir: unused
batch_size: 1
batch_length: 2
replay_context: 0
report_length: 2
''')
    class Agent:
        eval_action_selection = 'semantic_argmax_observed_valid'
        def save(self):
            return None
        def load(self, data):
            self.weights = data['weights']
    factory = mock.Mock(return_value=Agent())
    module = SimpleNamespace(SemanticSetAgent=Agent, GraphAgent=object,
        create_graph_agent=factory, __file__=__file__)
    worker = SimpleNamespace(obs_space={'x': elements.Space(np.float32, ())},
                             act_space={'reset': None, 'plan': elements.Space(np.int32, (), 0, 1)})
    with mock.patch.dict(sys.modules, c3_dreamerv3_graph_agent=module):
        agent, spaces, digest = make_agent(run, tmp_path / 'out', worker, 'greedy', 'cpu')
    assert factory.call_args.args[2].actor_type == 'semantic_set'
    np.testing.assert_array_equal(agent.weights, np.arange(3))
    assert list(spaces) == ['x']
    assert len(digest) == 64


@pytest.mark.parametrize('mismatch', [False, True])
def test_priority_without_checkpoint_and_reset_gate(tmp_path, mismatch):
    from types import SimpleNamespace
    import evaluate_c3_policy as policy
    from evaluate_c3_world_model import canonical_bytes, file_sha256
    import hashlib
    output = tmp_path / 'output'
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    spec = tmp_path / 'worker.json'
    spec.write_text('{}')
    observation = dict(reward=np.float32(0), is_last=np.bool_(False),
        is_terminal=np.bool_(False), candidate_valid=np.ones(1, np.bool_),
        candidate_semantics=np.zeros((1, 3, 64), np.float32))
    np.savez(dataset / 'episode.npz', **{f'obs__{key}': np.stack([value, value])
        for key, value in observation.items()})
    manifest = dict(schema='c3_frozen_observed_openloop', seed=42,
        training_replay_excluded=True, worker_spec_sha256=file_sha256(spec),
        observation_spaces={key: dict(dtype=value.dtype.str, shape=list(value.shape))
                            for key, value in observation.items()},
        episodes=[dict(file='episode.npz', sha256=file_sha256(dataset / 'episode.npz'),
            scene_id='actual', variant_id='variant', episode_seed=8)])
    manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    class Worker:
        obs_space = {key: SimpleNamespace(dtype=value.dtype, shape=value.shape)
                     for key, value in observation.items()}
        worker_info = dict(scene_assignment=dict(scene_id='actual', variant_id='variant'), episode_seed=8)
        actions = 0
        def __init__(self, *args, **kwargs):
            pass
        def step(self, action):
            obs = observation.copy()
            if action['reset']:
                if mismatch:
                    obs['reward'] = np.float32(1)
                return obs
            self.actions += 1
            reward_path = output / 'habitat/worker_000/segment_rewards.jsonl'
            reward_path.parent.mkdir(parents=True, exist_ok=True)
            reward_path.write_text(json.dumps(dict(reward=1., raw=dict(task_completion=1.,
                task_failure=0., time_s=2., collision_count=0., energy_wh=.1),
                coverage_fraction=1., minimum_floor_coverage_fraction=1., failure_reason='')) + '\n')
            return dict(obs, reward=np.float32(1), is_last=np.bool_(True), is_terminal=np.bool_(True))
        def close(self):
            pass
    worker = Worker()
    args = SimpleNamespace(output=output, run=tmp_path / 'missing_run', dataset=dataset,
        policy_platform='cpu', require_independent=False, worker_spec=spec, method='priority',
        max_segments=64, episodes=1, start_index=0, worker_gpu_offset=0,
        worker_python=Path('/unused'), worker_timeout=1, action_selection='sampled')
    with mock.patch.object(policy, 'WorkerEnv', return_value=worker), mock.patch.object(
            policy, 'worker_specs', return_value=[{}]), mock.patch.object(policy, 'make_agent') as make:
        if mismatch:
            with pytest.raises(ValueError, match='initial observation'):
                policy.evaluate(args)
            assert worker.actions == 0
        else:
            policy.evaluate(args)
            result = json.loads((output / 'report.json').read_text())
            assert result['checkpoint'] is None
            episode = json.loads((output / 'episode_metrics_v2.jsonl').read_text())
            assert episode['discounted_return'] == 1.
            assert episode['initial_observation_sha256']
        make.assert_not_called()


@pytest.mark.parametrize('actor_type,forecast', [('semantic_set', False),
    ('semantic_set', True), ('legacy_actor', True)])
def test_openloop_factory_and_unavailable_forecasts(tmp_path, actor_type, forecast):
    import hashlib
    import sys
    from types import SimpleNamespace
    from evaluate_c3_world_model import score, canonical_bytes, file_sha256
    from embodied.core.streams import Prefetch
    from train_c3_dreamerv3_official import DEFAULT_UPSTREAM
    streams = []
    run = checkpoint_run(tmp_path)
    (run / 'config.yaml').write_text(f'''agent:
  actor_type: {actor_type}
seed: 7
jax:
  platform: cpu
  prealloc: false
logdir: unused
batch_size: 1
batch_length: 4
replay_context: 0
report_length: 4
''')
    dataset = tmp_path / 'data'
    dataset.mkdir()
    arrays = dict(is_first=np.array([True] + [False]*9),
                  is_last=np.array([False]*9 + [True]),
                  is_terminal=np.array([False]*9 + [True]),
                  reward=np.arange(10, dtype=np.float32))
    episode_path = dataset / 'episode.npz'
    np.savez(episode_path, plan=np.zeros(10, np.int32),
             **{f'obs__{key}': value for key, value in arrays.items()})
    manifest = dict(episodes=[dict(file='episode.npz', sha256=file_sha256(episode_path),
        observations=10)], burnin=8, max_horizon=20,
        observation_spaces={key: dict(dtype=value.dtype.str, shape=[]) for key, value in arrays.items()},
        action_space=dict(dtype='<i4', shape=[], low=0, high=1))
    manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    class Agent:
        spaces = {}
        def save(self):
            return None
        def load(self, data):
            np.testing.assert_array_equal(data['weights'], np.arange(3))
        def stream(self, source):
            streams.append(Prefetch(source))
            return streams[-1]
        def init_report(self, batch_size):
            return None
        def report(self, carry, batch):
            assert batch['is_last'].shape == (1, 28)
            if not forecast:
                return None, {'posterior_loss': np.float32(2.)}
            return None, {'openloop/h1/valid_count': np.float32(1),
                'openloop/h1/reward_mae': np.float32(.2),
                'openloop/h20/valid_count': np.float32(0),
                'openloop/h20/reward_mae': np.float32(0)}
    factory = mock.Mock(return_value=Agent())
    args = SimpleNamespace(platform='cpu', dataset=dataset, run=run,
        output=tmp_path / 'score', require_independent=False, upstream=DEFAULT_UPSTREAM,
        batch_size=1, audit_full_episode=False)
    with mock.patch.dict(
            sys.modules, c3_dreamerv3_graph_agent=SimpleNamespace(create_graph_agent=factory)):
        score(args)
    assert len(streams) == 1 and not streams[0].worker.running
    result = json.loads((args.output / 'report.json').read_text())
    assert factory.call_args.args[2].actor_type == actor_type
    assert result['eligible_window_counts']['1'] == 1
    assert result['eligible_window_counts']['20'] == 0
    assert result['metrics']['openloop/h20/reward_mae'] is None
    if not forecast:
        assert result['forecast_prefix_length'] is None
        assert result['evaluated_window_counts']['1'] is None
        assert result['metrics']['posterior_loss'] == 2.
        assert result['forecast_availability']['1'] == 'configured_actor_has_no_forecast_interface'
    else:
        assert result['forecast_prefix_length'] == 8
        assert result['evaluated_window_counts']['1'] == 1.
        assert result['evaluated_window_counts']['20'] == 0.
        assert result['batches'][0]['openloop/h20/reward_mae'] is None
    if actor_type == 'legacy_actor':
        manifest.pop('frozen_sha256')
        manifest['burnin'] = 2
        manifest['frozen_sha256'] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
        (dataset / 'manifest.json').write_text(json.dumps(manifest))
        args.output = tmp_path / 'wrong-prefix'
        with mock.patch.dict(
                sys.modules, c3_dreamerv3_graph_agent=SimpleNamespace(create_graph_agent=factory)):
            with pytest.raises(ValueError, match='prefix'):
                score(args)
