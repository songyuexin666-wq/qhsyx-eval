import os
import sys
import tempfile
import json
import hashlib
import struct
import shutil
import subprocess
import unittest
from unittest import mock
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from c3_holdout_audit import normalized_trajectory_fingerprint, replay_contains_trajectory



def _write_glb(path, coordinate):
    binary = struct.pack('<9f', 0, 0, 0, coordinate, 0, 0, 0, 1, 0)
    data = {'asset':{'version':'2.0'}, 'buffers':[{'byteLength':len(binary)}],
            'bufferViews':[{'buffer':0, 'byteOffset':0, 'byteLength':len(binary)}],
            'accessors':[{'bufferView':0, 'componentType':5126, 'count':3, 'type':'VEC3'}],
            'meshes':[{'primitives':[{'attributes':{'POSITION':0}}]}]}
    encoded = json.dumps(data, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 4)
    payload = struct.pack('<II', len(encoded), 0x4E4F534A) + encoded
    payload += struct.pack('<II', len(binary), 0x004E4942) + binary
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(payload)) + payload)


class HoldoutAuditV2Tests(unittest.TestCase):

    def fixture(self):
        from prepare_c3_independent_holdout import finalize
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if True:
            root = Path(tmp.name)
            dataset, run = root/'holdout', root/'run'
            replay = run/'replay'
            dataset.mkdir()
            run.mkdir()
            replay.mkdir()
            (run/'ckpt'/'step1').mkdir(parents=True)
            (run/'ckpt'/'latest').write_text('step1')
            (run/'ckpt'/'step1'/'agent.pkl').write_bytes(b'test checkpoint')
            (run/'config.yaml').write_text('agent: test')
            train_asset, hold_asset = root/'train.glb', root/'hold.glb'
            _write_glb(train_asset, 2)
            _write_glb(hold_asset, 3)
            training = {'worker_scenes': [{'scene_id':'train', 'scene':str(train_asset)}]}
            heldout = {'worker_scenes': [{'scene_id':'hold', 'scene':str(hold_asset), 'spawn_center_xyz':[0,0,0]}]}
            ts, hs = root/'train.json', root/'hold.json'
            ts.write_text(json.dumps(training))
            hs.write_text(json.dumps(heldout))
            (run/'integration.json').write_text(json.dumps({'worker_spec':training, 'seed':1}))
            (run/'lineage.json').write_text(json.dumps({
                'schema':'c3_training_lineage_v1', 'initialization':'scratch',
                'source_datasets':[], 'source_run':None}))
            episode = dataset/'episode.npz'
            np.savez_compressed(episode, obs__is_first=np.array([1, 0], bool),
                obs__is_last=np.array([0, 1], bool),
                obs__x=np.array([1, 2], np.int32), plan=np.array([0, 1], np.int32),
                obs__candidates=np.array([[1], [2]], np.int32),
                obs__candidatevalid=np.ones((2, 1), np.bool_))
            np.savez(replay/'t-a-0-2.npz', stepid=np.arange(40, dtype=np.uint8).reshape(2,20), is_first=np.array([1, 0], bool),
                is_last=np.array([0, 1], bool), x=np.array([3, 4], np.int32),
                plan=np.array([0, 1], np.int32),
                candidates=np.array([[3], [4]], np.int32),
                candidatevalid=np.ones((2, 1), np.bool_))
            manifest = {'schema':'c3_frozen_observed_openloop', 'seed':2,
                'max_horizon':20, 'worker_spec_sha256':hashlib.sha256(hs.read_bytes()).hexdigest(),
                'episodes':[{'file':episode.name, 'sha256':hashlib.sha256(episode.read_bytes()).hexdigest(),
                    'scene_id':'hold', 'worker_seed':2, 'episode_seed':3,
                    'spawn_center_xyz':[0,0,0], 'robot_spawns_xyz':{'g1':[0,0,0]}}]}
            manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            def finalize_fixture(scope='scene_disjoint'):
                return finalize(dataset, ts, 1, [replay], holdout_spec=hs,
                                source_runs=[run], teacher_datasets=[], scope=scope)
            return root, dataset, replay, run, ts, hs, finalize_fixture


    def _reset_evidence(self, run, *, seed=4, center=(1,0,0)):
        from c3_training_provenance import append_reset, publish_reset_identities
        append_reset(run, dict(scene_id='train', episode_seed=seed,
            spawn_center_xyz=list(center), robot_spawns_xyz={'g1':list(center)}),
            np.arange(20, dtype=np.uint8))
        return publish_reset_identities(run)

    def _teacher(self, root, spec, *, generator, name='teacher'):
        teacher = root/name
        teacher.mkdir()
        episode = teacher/'episode.npz'
        np.savez(episode, obs__is_first=np.array([1, 0], bool),
                 obs__is_last=np.array([0, 1], bool), obs__x=np.array([9, 10], np.int32),
                 plan=np.array([0, 0], np.int32),
                 obs__candidates=np.array([[9], [10]], np.int32),
                 obs__candidatevalid=np.ones((2, 1), np.bool_))
        generator = {'schema':'c3_teacher_generator_v1', **generator}
        metadata = {'worker_spec_path':str(spec),
                    'worker_spec_sha256':hashlib.sha256(spec.read_bytes()).hexdigest(),
                    'generator':generator, 'source_datasets':[],
                    'episodes':[{'file':episode.name, 'sha256':hashlib.sha256(episode.read_bytes()).hexdigest()}]}
        if generator['kind'] == 'model':
            from c3_evaluation_contract import pin_checkpoint
            from c3_training_provenance import teacher_generator
            run = Path(generator['source_run'])
            (run/'ckpt'/'step1'/'done').write_text('done')
            metadata.update(teacher_generator(pin_checkpoint(run, teacher, 'step1')))
        (teacher/'manifest.json').write_text(json.dumps(metadata))
        return teacher

    def test_teacher_generator_ancestry_is_audited(self):
        from prepare_c3_independent_holdout import finalize
        root, dataset, replay, run, ts, hs, _ = self.fixture()
        generator = root/'generator'
        shutil.copytree(run, generator)
        (generator/'integration.json').write_text(json.dumps({
            'worker_spec':json.loads(hs.read_text()), 'seed':1}))
        (generator/'config.yaml').write_text('agent: test')
        teacher = self._teacher(root, ts, generator={'kind':'model', 'source_run':str(generator)})
        # Even an explicitly supplied teacher must pull its model's training lineage.
        with self.assertRaisesRegex(ValueError, 'scene overlaps'):
            finalize(dataset, ts, 1, [replay], holdout_spec=hs, source_runs=[run],
                     teacher_datasets=[teacher])

    def test_scratch_declares_teacher_and_audit_discovers_it(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        teacher = self._teacher(root, ts, generator={'kind':'model_free'})
        lineage = {'schema':'c3_training_lineage_v1', 'initialization':'scratch',
                   'source_run':None, 'source_datasets':[{'path':str(teacher),
                   'manifest_sha256':hashlib.sha256((teacher/'manifest.json').read_bytes()).hexdigest()}]}
        (run/'lineage.json').write_text(json.dumps(lineage))
        with np.load(teacher/'episode.npz', allow_pickle=False) as archive:
            arrays = {key.removeprefix('obs__'):archive[key] for key in archive.files}
        arrays['teacher_mask'] = np.array([True, False])
        np.savez(replay/'t-a-0-2.npz', **arrays)
        finalize()
        record = validate_independence(json.loads((dataset/'manifest.json').read_text()))
        self.assertEqual(record['coverage']['teacher_datasets'], 1)

    def test_taskir_support_rename_and_defaults_preserve_identity(self):
        from c3_holdout_audit import _task_identity
        a = {'schema_version':'taskir_v3', 'subtasks':[
            {'id':'coverage_old', 'type':'coverage', 'coverage_target_pct':95},
            {'id':'relay_old', 'type':'comm_relay', 'support':'coverage_old'}]}
        b = {'schema_version':'taskir_v3', 'preference':{'profile':'balanced'},
             'risk_attitude':'mean', 'precedence':[], 'subtasks':[
            {'id':'coverage_new', 'type':'coverage', 'coverage_target_pct':95, 'priority':2},
            {'id':'relay_new', 'type':'comm_relay', 'support':'coverage_new', 'priority':2}]}
        # TaskIR schema parsing also runs in the local learner test environment.
        habitat = '/home/aslam/c3/bin/c3-habitat-python'
        python = os.environ.get('WORKER_PYTHON') or (habitat if Path(habitat).is_file() else sys.executable)
        result = subprocess.run([python, '-c',
            'import json,sys; from graph_scorer.c3.task_ir.schema import parse_taskir_auto; '
            '[parse_taskir_auto(x) for x in json.load(sys.stdin)]'],
            input=json.dumps([a, b]), text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(_task_identity({'taskir':a}), _task_identity({'taskir':b}))



    def test_teacher_generator_checkpoint_tamper_fails_reverification(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        generator = root/'generator'
        shutil.copytree(run, generator)
        (generator/'config.yaml').write_text('agent: test')
        teacher = self._teacher(root, ts, generator={'kind':'model', 'source_run':str(generator)})
        lineage = json.loads((run/'lineage.json').read_text())
        lineage['source_datasets'] = [{'path':str(teacher),
            'manifest_sha256':hashlib.sha256((teacher/'manifest.json').read_bytes()).hexdigest()}]
        (run/'lineage.json').write_text(json.dumps(lineage))
        finalize()
        snapshot = teacher/'checkpoint_snapshot'/'step1'/'agent.pkl'
        snapshot.chmod(0o644)
        snapshot.write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError, 'teacher generator checkpoint hash mismatch'):
            validate_independence(json.loads((dataset/'manifest.json').read_text()))

    def test_shared_teacher_generator_is_a_dag_not_a_cycle(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        generator = root/'generator'
        shutil.copytree(run, generator)
        (generator/'config.yaml').write_text('agent: test')
        first = self._teacher(root, ts, generator={'kind':'model', 'source_run':str(generator)}, name='teacher1')
        second = self._teacher(root, ts, generator={'kind':'model', 'source_run':str(generator)}, name='teacher2')
        lineage = json.loads((run/'lineage.json').read_text())
        lineage['source_datasets'] = [
            {'path':str(path), 'manifest_sha256':hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()}
            for path in (first, second)]
        (run/'lineage.json').write_text(json.dumps(lineage))
        finalize()
        record = validate_independence(json.loads((dataset/'manifest.json').read_text()))
        self.assertEqual(record['coverage']['source_runs'], 2)
        self.assertEqual(record['coverage']['teacher_datasets'], 2)

    def test_teacher_generator_lineage_cycle_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (run/'config.yaml').write_text('agent: test')
        teacher = self._teacher(root, ts, generator={'kind':'model', 'source_run':str(run)})
        lineage = json.loads((run/'lineage.json').read_text())
        lineage['source_datasets'] = [{'path':str(teacher),
            'manifest_sha256':hashlib.sha256((teacher/'manifest.json').read_bytes()).hexdigest()}]
        (run/'lineage.json').write_text(json.dumps(lineage))
        with self.assertRaisesRegex(ValueError, 'cyclic source run'):
            finalize()


    def test_declared_but_unrelated_teacher_cannot_explain_masked_rows(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        teacher = self._teacher(root, ts, generator={'kind':'model_free'})
        lineage = json.loads((run/'lineage.json').read_text())
        lineage['source_datasets'] = [{'path':str(teacher),
            'manifest_sha256':hashlib.sha256((teacher/'manifest.json').read_bytes()).hexdigest()}]
        (run/'lineage.json').write_text(json.dumps(lineage))
        with np.load(replay/'t-a-0-2.npz', allow_pickle=False) as archive:
            arrays = {key:archive[key] for key in archive.files}
        arrays['teacher_mask'] = np.array([True, False])
        np.savez(replay/'t-a-0-2.npz', **arrays)
        with self.assertRaisesRegex(ValueError, 'unexplained teacher replay rows'):
            finalize()

    def test_extra_teacher_argument_cannot_cover_undeclared_replay_rows(self):
        from prepare_c3_independent_holdout import finalize
        root, dataset, replay, run, ts, hs, _ = self.fixture()
        teacher = self._teacher(root, ts, generator={'kind':'model_free'})
        with np.load(replay/'t-a-0-2.npz', allow_pickle=False) as archive:
            arrays = {key:archive[key] for key in archive.files}
        arrays['teacher_mask'] = np.array([True, False])
        np.savez(replay/'t-a-0-2.npz', **arrays)
        with self.assertRaisesRegex(ValueError, 'teacher replay rows lack'):
            finalize(dataset, ts, 1, [replay], holdout_spec=hs,
                     source_runs=[run], teacher_datasets=[teacher])


    def test_renamed_support_task_is_rejected_by_b_finalize(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        training, holdout = json.loads(ts.read_text()), json.loads(hs.read_text())
        training['worker_scenes'][0]['taskir'] = {'schema_version':'taskir_v3',
            'subtasks':[{'id':'a', 'type':'coverage', 'coverage_target_pct':95},
                        {'id':'b', 'type':'comm_relay', 'support':'a'}]}
        holdout['worker_scenes'][0]['taskir'] = {'schema_version':'taskir_v3',
            'subtasks':[{'id':'x', 'type':'coverage', 'coverage_target_pct':95, 'priority':2},
                        {'id':'y', 'type':'comm_relay', 'support':'x', 'priority':2}]}
        ts.write_text(json.dumps(training))
        hs.write_text(json.dumps(holdout))
        (run/'integration.json').write_text(json.dumps({'worker_spec':training, 'seed':1}))
        self._reset_evidence(run)
        manifest = json.loads((dataset/'manifest.json').read_text())
        manifest.pop('frozen_sha256')
        manifest['worker_spec_sha256'] = hashlib.sha256(hs.read_bytes()).hexdigest()
        manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        (dataset/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'task structure overlaps'):
            finalize('task_disjoint')

    def test_distinct_task_semantics_remain_distinct(self):
        from c3_holdout_audit import _task_identity
        a = {'schema_version':'taskir_v3', 'subtasks':[
            {'id':'c', 'type':'coverage', 'coverage_target_pct':95},
            {'id':'r', 'type':'comm_relay', 'support':'c'}]}
        b = {'schema_version':'taskir_v3', 'subtasks':[
            {'id':'c', 'type':'coverage', 'coverage_target_pct':80},
            {'id':'r', 'type':'comm_relay', 'support':'c'}]}
        self.assertNotEqual(_task_identity({'taskir':a}), _task_identity({'taskir':b}))

    def test_teacher_generator_kind_and_hash_are_mandatory(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        teacher = self._teacher(root, ts, generator={'kind':'model_free'})
        metadata = json.loads((teacher/'manifest.json').read_text())
        metadata.pop('generator')
        (teacher/'manifest.json').write_text(json.dumps(metadata))
        lineage = json.loads((run/'lineage.json').read_text())
        lineage['source_datasets'] = [{'path':str(teacher),
            'manifest_sha256':hashlib.sha256((teacher/'manifest.json').read_bytes()).hexdigest()}]
        (run/'lineage.json').write_text(json.dumps(lineage))
        with self.assertRaisesRegex(ValueError, 'teacher generator provenance missing'):
            finalize()

    def test_valid_independent_fixture(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        finalize()
        result = validate_independence(json.loads((dataset/'manifest.json').read_text()))
        self.assertEqual(result['status'], 'verified')

    def test_same_scene_other_variant_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        spec = json.loads(hs.read_text())
        spec['worker_scenes'][0]['scene'] = str(root/'train.glb')
        spec['worker_scenes'][0]['task_variants'] = [{'variant_id':'different'}]
        hs.write_text(json.dumps(spec))
        manifest = json.loads((dataset/'manifest.json').read_text())
        manifest.pop('frozen_sha256')
        manifest['worker_spec_sha256'] = hashlib.sha256(hs.read_bytes()).hexdigest()
        manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        (dataset/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'scene overlaps'):
            finalize()


    def test_unresolved_resume_origin_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (run/'resume_origin.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'resume checkpoint ancestry'):
            finalize()


    def test_teacher_rows_without_dataset_lineage_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        path = replay/'t-a-0-2.npz'
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key:archive[key] for key in archive.files}
        arrays['teacher_mask'] = np.array([True, False])
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, 'teacher replay rows lack'):
            finalize()

    def test_missing_lineage_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (run/'lineage.json').unlink()
        with self.assertRaises(ValueError):
            finalize()


    def test_valid_task_scope_and_scene_scope_rejection(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        training, holdout = json.loads(ts.read_text()), json.loads(hs.read_text())
        training['worker_scenes'][0]['taskir'] = {
            'schema_version':'taskir_v3', 'subtasks':[{'id':'a', 'type':'explore_flat'}], 'precedence':[]}
        holdout['worker_scenes'][0]['taskir'] = {
            'schema_version':'taskir_v3', 'subtasks':[{'id':'b', 'type':'explore_rough'}], 'precedence':[]}
        ts.write_text(json.dumps(training))
        hs.write_text(json.dumps(holdout))
        (run/'integration.json').write_text(json.dumps({'worker_spec':training, 'seed':1}))
        self._reset_evidence(run)
        manifest = json.loads((dataset/'manifest.json').read_text())
        manifest.pop('frozen_sha256')
        manifest['worker_spec_sha256'] = hashlib.sha256(hs.read_bytes()).hexdigest()
        manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        (dataset/'manifest.json').write_text(json.dumps(manifest))
        finalize('task_disjoint')
        frozen = json.loads((dataset/'manifest.json').read_text())
        self.assertEqual(validate_independence(frozen, required_scope='task_disjoint')['scope'],
                         'task_disjoint')
        with self.assertRaisesRegex(ValueError, 'scope'):
            validate_independence(frozen)


    def test_scene_instance_resolves_referenced_stage_and_objects(self):
        from c3_holdout_audit import _scene_identity
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ('scenes', 'stages', 'objects', 'urdf/doors'):
                (root/directory).mkdir(parents=True)
            (root/'stages'/'room.obj').write_text(
                'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
            (root/'stages'/'room.stage_config.json').write_text(json.dumps({
                'render_asset':'room.obj', 'collision_asset':'room.obj'}))
            _write_glb(root/'objects'/'cup.glb', 2)
            (root/'objects'/'cup.object_config.json').write_text(json.dumps({
                'render_asset':'cup.glb', 'collision_asset':'cup.glb'}))
            _write_glb(root/'urdf'/'doors'/'door.glb', 3)
            (root/'urdf'/'doors'/'door.urdf').write_text(
                '<robot name="door"><link name="a"><visual><geometry>'
                '<mesh filename="door.glb"/></geometry></visual></link></robot>')
            dataset = {'stages':{'paths':{'.json':['stages']}},
                       'objects':{'paths':{'.json':['objects']}},
                       'articulated_objects':{'paths':{'.urdf':['urdf/*/']}}}
            config = root/'dataset.json'
            config.write_text(json.dumps(dataset))
            scene = {'stage_instance':{'template_name':'stages/room'},
                     'object_instances':[{'template_name':'objects/cup'}],
                     'articulated_object_instances':[{'template_name':'door'}]}
            first, second = root/'scenes'/'a.scene_instance.json', root/'scenes'/'b.scene_instance.json'
            first.write_text(json.dumps(scene))
            scene['object_instances'][0]['translation'] = [1, 2, 3]
            second.write_text(json.dumps(scene))
            a = _scene_identity({'scene_id':'a', 'scene':str(first), 'scene_dataset_config':str(config)})
            b = _scene_identity({'scene_id':'b', 'scene':str(second), 'scene_dataset_config':str(config)})
            self.assertEqual(a[2], b[2])
            self.assertIn(str((root/'urdf'/'doors'/'door.glb').resolve()), a[3])
            (root/'urdf'/'doors'/'door.glb').unlink()
            with self.assertRaises(ValueError):
                _scene_identity({'scene_id':'a', 'scene':str(first), 'scene_dataset_config':str(config)})

    def test_glb_alias_ignores_non_geometry_metadata(self):
        from c3_holdout_audit import _glb_geometry_hash
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp)/'house.glb', Path(temp)/'renamed.glb'
            _write_glb(first, 2)
            raw = first.read_bytes()
            # Rebuild with different metadata and identical binary geometry.
            json_len = struct.unpack_from('<I', raw, 12)[0]
            doc = json.loads(raw[20:20 + json_len])
            doc['materials'] = [{'name':'different material'}]
            encoded = json.dumps(doc, separators=(',', ':')).encode()
            encoded += b' ' * (-len(encoded) % 4)
            tail = raw[20 + json_len:]
            payload = struct.pack('<II', len(encoded), 0x4E4F534A) + encoded + tail
            second.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(payload)) + payload)
            self.assertNotEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(_glb_geometry_hash(first), _glb_geometry_hash(second))

    def test_certificate_tamper_rejected(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        finalize()
        (run/'lineage.json').write_text('{}')
        with self.assertRaises(ValueError):
            validate_independence(json.loads((dataset/'manifest.json').read_text()))



    def test_finalize_rejects_recompressed_cross_chunk_duplicate(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (replay/'t-a-0-2.npz').unlink()
        with np.load(dataset/'episode.npz', allow_pickle=False) as source:
            values = {key.removeprefix('obs__'):source[key] for key in source.files}
        np.savez(replay/'t-a-b-1.npz', **{key:value[:1] for key,value in values.items()},
                 stepid=np.zeros((1, 20), np.uint8))
        values['plan'] = values['plan'].copy()
        values['plan'][-1] = 99
        np.savez_compressed(replay/'t-b-0-1.npz',
                            **{key:value[1:] for key,value in values.items()},
                            stepid=np.ones((1, 20), np.uint8))
        with self.assertRaisesRegex(ValueError, 'occurs in training replay'):
            finalize()

    def test_changed_checkpoint_invalidates_certificate(self):
        from c3_holdout_audit import validate_independence
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        finalize()
        (run/'ckpt'/'step1'/'agent.pkl').write_bytes(b'changed checkpoint')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            validate_independence(json.loads((dataset/'manifest.json').read_text()))


    def test_fork_ancestor_scene_overlap_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        ancestor = root/'ancestor'
        shutil.copytree(run, ancestor)
        (ancestor/'integration.json').write_text(json.dumps({
            'worker_spec':json.loads(hs.read_text()), 'seed':1}))
        (run/'lineage.json').unlink()
        (run/'fork_origin.json').write_text(json.dumps({
            'source_run':str(ancestor), 'source_checkpoint':'step1', 'source_datasets':[]}))
        with self.assertRaisesRegex(ValueError, 'scene overlaps'):
            finalize()

    def test_ancestor_scene_overlap_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (run/'integration.json').write_text(json.dumps({'worker_spec':json.loads(hs.read_text()), 'seed':1}))
        with self.assertRaisesRegex(ValueError, 'scene overlaps'):
            finalize()

    def test_teacher_scene_overlap_rejected(self):
        from prepare_c3_independent_holdout import finalize
        root, dataset, replay, run, ts, hs, unused = self.fixture()
        teacher = root/'teacher'
        teacher.mkdir()
        episode = teacher/'episode.npz'
        np.savez(episode, obs__is_first=np.array([1], bool), obs__is_last=np.array([1], bool),
                 obs__x=np.array([9], np.int32), plan=np.array([0], np.int32),
                 obs__candidates=np.array([[9]], np.int32),
                 obs__candidatevalid=np.ones((1, 1), np.bool_))
        teacher_manifest = {'generator':{'schema':'c3_teacher_generator_v1', 'kind':'model_free'}, 'source_datasets':[],
                            'worker_spec_path':str(hs),
            'worker_spec_sha256':hashlib.sha256(hs.read_bytes()).hexdigest(),
            'episodes':[{'file':episode.name,'sha256':hashlib.sha256(episode.read_bytes()).hexdigest()}]}
        (teacher/'manifest.json').write_text(json.dumps(teacher_manifest))
        with self.assertRaisesRegex(ValueError, 'scene overlaps'):
            finalize(dataset, ts, 1, [replay], holdout_spec=hs,
                     source_runs=[run], teacher_datasets=[teacher])

    def test_task_scope_cannot_satisfy_scene_scope(self):
        from c3_holdout_audit import validate_independence
        manifest = {'independence': {'schema':'c3_independence_audit_v2',
                                     'replay_field_contract':'c3_replay_evidence_fields_v2',
                                     'scope':'task_disjoint'}}
        manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'scope'):
            validate_independence(manifest)


    def test_invalid_and_unsafe_manifest_rejected(self):
        from prepare_c3_independent_holdout import finalize
        root, dataset, replay, run, ts, hs, unused = self.fixture()
        manifest = json.loads((dataset/'manifest.json').read_text())
        manifest.pop('frozen_sha256')
        manifest['episodes'][0]['file'] = '../outside.npz'
        manifest['frozen_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        (dataset/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            finalize(dataset, ts, 1, [replay], holdout_spec=hs,
                     source_runs=[run], teacher_datasets=[])

    def test_corrupt_replay_npz_rejected(self):
        root, dataset, replay, run, ts, hs, finalize = self.fixture()
        (replay/'t-a-0-2.npz').write_bytes(b'not an npz')
        with self.assertRaises(ValueError):
            finalize()

    def test_legacy_status_rejected(self):
        from c3_holdout_audit import validate_independence
        with self.assertRaises(ValueError):
            validate_independence({'independence': {'status':'verified',
                'schema':'c3_independence_audit_v1'}})

    def test_renaming_task_does_not_change_identity(self):
        from c3_holdout_audit import _task_identity
        first = {'taskir':{'schema_version':'taskir_v3',
                   'subtasks':[{'id':'a', 'type':'explore_flat'},
                   {'id':'b', 'type':'explore_rough'}], 'precedence':[['a','b']]}}
        second = {'taskir':{'schema_version':'taskir_v3',
                    'subtasks':[{'id':'x', 'type':'explore_flat'},
                    {'id':'y', 'type':'explore_rough'}], 'precedence':[['x','y']]}}
        self.assertEqual(_task_identity(first), _task_identity(second))


    def test_score_rejects_legacy_before_agent_import(self):
        from evaluate_c3_world_model import score
        args = SimpleNamespace(platform='cpu', dataset=Path('/unused'),
                               require_independent=True,
                               independence_scope='scene_disjoint')
        manifest = {'independence':{'schema':'c3_independence_audit_v1',
                                    'status':'verified'}}
        with mock.patch('evaluate_c3_world_model.verify_dataset',
                        return_value=(Path('/unused'), manifest)):
            with self.assertRaisesRegex(ValueError, 'v2 independence'):
                score(args)

    def test_policy_rejects_legacy_before_worker(self):
        from evaluate_c3_policy import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(policy_platform='cpu', output=root/'out',
                run=root/'run', dataset=root/'data', require_independent=True,
                independence_scope='scene_disjoint')
            manifest = {'independence':{'schema':'c3_independence_audit_v1',
                                        'status':'verified'}}
            with mock.patch('evaluate_c3_policy.verify_dataset',
                            return_value=(root/'data', manifest)), mock.patch(
                                'evaluate_c3_policy.WorkerEnv') as worker:
                with self.assertRaisesRegex(ValueError, 'v2 independence'):
                    evaluate(args)
                worker.assert_not_called()

    def test_recompressed_npz_ignores_order_and_storage_metadata(self):
        a = {'obs__is_first': np.array([True, False]),
             'obs__is_last': np.array([False, True]),
             'obs__x': np.array([[1], [2]], np.int32),
             'obs__candidates': np.array([[1], [2]], np.int32),
             'obs__candidatevalid': np.ones((2, 1), np.bool_),
             'plan': np.array([0, 1], np.int32)}
        b = {'plan': a['plan'], 'x': a['obs__x'],
             'is_last': a['obs__is_last'], 'is_first': a['obs__is_first'],
             'candidates':a['obs__candidates'], 'candidatevalid':a['obs__candidatevalid'],
             'stepid': np.ones((2, 20), np.uint8),
             'teacher_mask': np.zeros(2, np.bool_)}
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp) / 'first.npz', Path(temp) / 'second.npz'
            np.savez_compressed(first, **a)
            np.savez(second, **b)
            self.assertNotEqual(first.read_bytes(), second.read_bytes())
            with np.load(first, allow_pickle=False) as left, np.load(second, allow_pickle=False) as right:
                self.assertEqual(normalized_trajectory_fingerprint(left),
                                 normalized_trajectory_fingerprint(right))


    def test_linked_replay_chunks_contain_frozen_trajectory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = root / 'frozen.npz'
            np.savez_compressed(frozen, obs__is_first=np.array([1, 0, 0], bool),
                                obs__is_last=np.array([0, 0, 1], bool),
                                obs__x=np.array([5, 6, 7], np.int32),
                                obs__candidates=np.array([[1],[2],[3]], np.int32),
                                obs__candidatevalid=np.ones((3, 1), np.bool_),
                                plan=np.array([0, 1, 2], np.int32))
            replay = root / 'replay'
            replay.mkdir()
            np.savez(replay / 't-a-b-2.npz', is_first=np.array([1, 0], bool),
                     is_last=np.array([0, 0], bool), x=np.array([5, 6], np.int32),
                     plan=np.array([0, 1], np.int32), candidates=np.array([[1],[2]], np.int32),
                     candidatevalid=np.ones((2, 1), np.bool_), stepid=np.zeros((2, 20), np.uint8))
            np.savez(replay / 't-b-0-1.npz', is_first=np.array([0], bool),
                     is_last=np.array([1], bool), x=np.array([7], np.int32),
                     plan=np.array([42], np.int32), candidates=np.array([[3]], np.int32),
                     candidatevalid=np.ones((1, 1), np.bool_), stepid=np.ones((1, 20), np.uint8))
            with np.load(frozen, allow_pickle=False) as episode:
                self.assertTrue(replay_contains_trajectory(replay, episode))


    def test_replay_rejects_missing_successor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / 't-a-missing-1.npz',
                     is_first=np.array([1], bool), is_last=np.array([1], bool),
                     x=np.array([5], np.int32), plan=np.array([0], np.int32),
                     candidates=np.array([[1]], np.int32), candidatevalid=np.ones((1, 1), np.bool_))
            episode = {'obs__is_first': np.array([1], bool),
                       'obs__is_last': np.array([1], bool),
                       'obs__x': np.array([6], np.int32),
                       'obs__candidates':np.array([[1]], np.int32),
                       'obs__candidatevalid':np.ones((1, 1), np.bool_),
                       'plan': np.array([0], np.int32)}
            with self.assertRaises(ValueError):
                replay_contains_trajectory(root, episode)

    def test_fingerprint_detects_physical_action_observation_change(self):
        a = {'plan': np.array([0], np.int32),
             'obs__is_first': np.array([True]), 'obs__is_last': np.array([True]),
             'obs__candidatevalid':np.ones((1, 1), np.bool_),
             'obs__candidates': np.array([[1, 2]], np.int32)}
        b = {'plan': np.array([0], np.int32),
             'obs__is_first': np.array([True]), 'obs__is_last': np.array([True]),
             'obs__candidatevalid':np.ones((1, 1), np.bool_),
             'obs__candidates': np.array([[1, 3]], np.int32)}
        self.assertNotEqual(normalized_trajectory_fingerprint(a),
                            normalized_trajectory_fingerprint(b))



if __name__ == '__main__':
    unittest.main()
