from pathlib import Path


def test_relocate_manifest_changes_only_paths_and_gpu_placement(tmp_path):
    from relocate_c3_resume import relocate_manifest

    old = Path('/cluster/c3')
    source = {
        'size': 'size12m',
        'worker_gpus': 2,
        'worker_gpu_offset': 1,
        'worker_spec': {
            'scene_manifest': str(old / 'datasets/training_scenes_50/MANIFEST.json'),
        },
        'workers': [
            {'kwargs': {
                'output': str(old / 'runs/old/habitat_workers/worker_000'),
                'scene': str(old / 'datasets/ReplicaCAD_dataset/scene.glb'),
                'gpu_device_id': 1,
            }},
            {'kwargs': {
                'output': str(old / 'runs/old/habitat_workers/worker_001'),
                'navmesh': str(old / 'datasets/training_scenes_50/scene.navmesh'),
                'gpu_device_id': 2,
            }},
        ],
        'frozen_holdout': {
            'path': str(old / 'evaluations/frozen'),
            'frozen_sha256': 'abc',
        },
    }
    run = tmp_path / 'resume'
    data = tmp_path / 'data'
    frozen = data / 'runtime/frozen_evaluation'
    result = relocate_manifest(source, run, data, frozen, 1, 1)

    assert result['size'] == 'size12m'
    assert result['frozen_holdout']['frozen_sha256'] == 'abc'
    assert result['worker_spec']['scene_manifest'] == str(
        data / 'training_scenes_50/MANIFEST.json')
    assert result['workers'][0]['kwargs']['scene'] == str(
        data / 'ReplicaCAD_dataset/scene.glb')
    assert result['workers'][1]['kwargs']['navmesh'] == str(
        data / 'training_scenes_50/scene.navmesh')
    assert result['workers'][0]['kwargs']['output'] == str(
        run / 'habitat_workers/worker_000')
    assert [row['kwargs']['gpu_device_id'] for row in result['workers']] == [1, 1]
    assert result['worker_gpus'] == 1
    assert result['worker_gpu_offset'] == 1
