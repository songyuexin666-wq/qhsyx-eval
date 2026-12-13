from datetime import datetime
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zoneinfo import ZoneInfo


BASELINES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINES))

from policy_adapter import (  # noqa: E402
    AdapterUnavailable,
    ExperimentRequest,
    build_plan,
)
from formal_protocol import record_training_completion


class PolicyAdapterTest(unittest.TestCase):

    def setUp(self):
        self.root = Path("/workspace/IJCAI")
        self.now = datetime(2026, 12, 8, 16, 30, tzinfo=ZoneInfo("Asia/Shanghai"))

    def test_dreamerv3_plan_uses_latest_semantic_set_contract(self):
        request = ExperimentRequest(method="dreamerv3_graph", steps=2000)
        plan = build_plan(request, self.root, now=self.now, git_sha="abcdef123456")
        command = list(plan.command)
        self.assertEqual(
            plan.run_id,
            "yuexin_smoke_dreamerv3_graph_dev_s20261208_b2000_abcdef1_20261208_163000")
        self.assertIn("--actor-type", command)
        self.assertEqual(command[command.index("--actor-type") + 1], "semantic_set")
        self.assertEqual(
            command[command.index("--action-input") + 1], "semantic_action_v2")
        self.assertEqual(command[command.index("--worker-gpu-offset") + 1], "1")
        self.assertIn("--holdout-audit-only", command)

    def test_ppo_dev_evaluation_uses_v2_discount(self):
        request = ExperimentRequest(method="ppo", stage="eval", eval_spec=Path("dev.json"),
                                    checkpoint=Path("model.pkl"))
        command = build_plan(request, self.root, now=self.now, git_sha="abcdef123456").command
        self.assertEqual(float(command[command.index("--eval-gamma") + 1]), .997)

    def test_m1_dev_ablation_changes_only_the_slot_input(self):
        request = ExperimentRequest(method="dreamerv3_graph", steps=2000)
        baseline = build_plan(request, self.root, now=self.now, git_sha="abcdef123456")
        ablation = build_plan(replace(request, m1_variant="slot_ablation"),
                              self.root, now=self.now, git_sha="abcdef123456")
        self.assertNotEqual(baseline.run_dir, ablation.run_dir)
        restored = tuple(
            str(baseline.run_dir) if item == str(ablation.run_dir) else item
            for item in ablation.command if item != "--slot-id-ablation")
        self.assertEqual(restored, baseline.command)
        with self.assertRaisesRegex(AdapterUnavailable, "槽位消融"):
            build_plan(replace(request, method="ppo", m1_variant="slot_ablation"),
                       self.root, now=self.now, git_sha="abcdef123456")

    def test_legacy_mappo_is_not_mappo_bc(self):
        plan = build_plan(
            ExperimentRequest(method="mappo_legacy", steps=128),
            self.root, now=self.now, git_sha="abcdef123456")
        self.assertTrue(plan.command[2].endswith("train_c3_mappo_baseline.py"))
        with self.assertRaises(AdapterUnavailable):
            build_plan(
                ExperimentRequest(method="mappo_bc", steps=128),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_ppo_bc_pilot_requires_teacher(self):
        with self.assertRaises(ValueError):
            build_plan(
                ExperimentRequest(method="ppo_bc_same_teacher", steps=128),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_suite_ab_cannot_be_opened_by_smoke(self):
        with self.assertRaises(AdapterUnavailable):
            build_plan(
                ExperimentRequest(
                    method="dreamerv3_graph", suite="suite_ab", steps=2000),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_formal_run_requires_a_protocol_even_with_expected_tag(self):
        with self.assertRaisesRegex(ValueError, 'protocol-sha256'):
            build_plan(
                ExperimentRequest(
                    method="dreamerv3_graph", phase="formal", suite="suite_ab",
                    frozen_tag="v2.1-nsr-frozen", steps=20000),
                self.root, now=self.now, git_sha="abcdef123456")

    def test_frozen_protocol_enables_priority_and_ppo_plans(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                return subprocess.check_output(
                    ['git', '-C', str(root), *args], text=True).strip()
            def write_json(path, value):
                payload = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
                path.write_bytes(payload)
                return sha256(payload).hexdigest()
            git('init', '-q')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                'commit', '--allow-empty', '-qm', 'freeze')
            git('tag', 'v2.1-nsr-frozen')
            spec = root / 'training.json'
            eval_spec = root / 'evaluation.json'
            holdout = root / 'suite-a'
            holdout.mkdir()
            common = dict(qualification='habitat_observed_exploration',
                          kwargs=dict(candidate_abi='semantic_v2'))
            spec_sha = write_json(spec, dict(common, exclude_scene_ids=['room-a']))
            eval_sha = write_json(eval_spec, common)
            episode = holdout / 'episode.npz'
            episode.write_bytes(b'test fixture')
            data = dict(
                schema='c3_frozen_observed_openloop', worker_spec_sha256=eval_sha,
                training_replay_excluded=True,
                independence=dict(status='verified', training_spec_sha256=spec_sha,
                                  episode_hash_overlap_count=0),
                observation_spaces=dict(candidate_valid={}, candidate_semantics={}),
                episodes=[dict(scene_id='room-a', episode_seed=77, file=episode.name,
                               sha256=sha256(episode.read_bytes()).hexdigest())])
            manifest = holdout / 'manifest.json'
            data['frozen_sha256'] = write_json(manifest, data)
            suite = dict(manifest_sha256=write_json(manifest, data), worker_spec_sha256=eval_sha,
                         episodes=1, max_segments=70)
            protocol = root / 'protocol.json'
            digest = write_json(protocol, dict(
                schema='yuexin_formal_protocol_v1', frozen_tag='v2.1-nsr-frozen',
                frozen_commit=git('rev-parse', 'HEAD'), candidate_abi='semantic_v2',
                training_seeds=[1, 2, 3], training_steps=20000, evaluation_gamma=.997,
                train_worker_spec_sha256=spec_sha,
                suites=dict(suite_a=suite, suite_b=dict(suite, manifest_sha256='b' * 64))))
            request = ExperimentRequest(
                method='priority', phase='formal', stage='eval', suite='suite_a',
                seed=1, steps=20000, output_root=root / 'runs', worker_spec=spec,
                eval_spec=eval_spec, holdout=holdout, protocol=protocol, protocol_sha256=digest,
                frozen_tag='v2.1-nsr-frozen')
            plan = build_plan(request, root, now=self.now)
            self.assertIn('--require-independent', plan.command)
            self.assertNotIn('--run', plan.command)
            self.assertEqual(plan.formal_binding['max_segments'], 70)
            train = build_plan(replace(request, method='ppo', stage='train'), root, now=self.now)
            self.assertIn('train_c3_ppo_baseline.py', str(train.command))
            checkpoint = train.run_dir / 'ckpt' / 'ppo.pkl'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'checkpoint fixture')
            (checkpoint.parent / 'latest').write_text('ppo\n', encoding='utf-8')
            write_json(train.run_dir / 'result.json', dict(
                steps=20000, new_steps=20000, trained=True,
                qualification='habitat_observed_exploration'))
            record_training_completion(train)
            ppo = build_plan(replace(request, method='ppo', checkpoint=checkpoint,
                                    checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()),
                             root, now=self.now)
            self.assertIn('--checkpoint-sha256', ppo.command)
            with self.assertRaisesRegex(ValueError, '训练凭据'):
                build_plan(replace(ppo.request, seed=2), root, now=self.now)
            write_json(protocol, json.loads(protocol.read_text()) | {
                'dev_manifest_sha256': write_json(root / 'manifest.json', {'suite': 'dev'})})
            digest = sha256(protocol.read_bytes()).hexdigest()
            dreamer = build_plan(replace(request, method='dreamerv3_graph', stage='train',
                                           holdout=root, protocol_sha256=digest), root, now=self.now)
            self.assertNotIn('--holdout-audit-only', dreamer.command)
            model_checkpoint = dreamer.run_dir / 'ckpt' / 'frozen-id' / 'agent.pkl'
            model_checkpoint.parent.mkdir(parents=True)
            model_checkpoint.write_bytes(b'model checkpoint fixture')
            (model_checkpoint.parent.parent / 'latest').write_text('frozen-id\n')
            (dreamer.run_dir / 'config.yaml').write_text('seed: 1\n')
            write_json(dreamer.run_dir / 'result.json', dict(
                steps=20000, new_steps=20000, trained=True,
                qualification='habitat_observed_exploration'))
            record_training_completion(dreamer)
            evaluation = build_plan(replace(
                request, method='dreamerv3_graph', checkpoint=model_checkpoint,
                checkpoint_sha256=sha256(model_checkpoint.read_bytes()).hexdigest(),
                protocol_sha256=digest), root, now=self.now)
            self.assertIn('frozen-id', evaluation.command)
            self.assertIn('--config-sha256', evaluation.command)
            episode.write_bytes(b'changed fixture')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                build_plan(replace(request, protocol_sha256=digest), root, now=self.now)

    def test_manifest_hash_is_stable(self):
        request = ExperimentRequest(method="ppo", steps=256)
        first = build_plan(
            request, self.root, now=self.now, git_sha="abcdef123456")
        second = build_plan(
            request, self.root, now=self.now, git_sha="abcdef123456")
        self.assertEqual(first.manifest_sha256(), second.manifest_sha256())


if __name__ == "__main__":
    unittest.main()
