import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


GRAPH_SCORER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRAPH_SCORER))
sys.path.insert(0, str(GRAPH_SCORER / "scripts"))

from c3_dreamerv3_scene_pool import (  # noqa: E402
    _elevator_task_variants,
    _mp3d_pick_place,
    _replicacad_door_task,
)
from graph_scorer.c3.task_ir.schema import parse_taskir_v3  # noqa: E402


class ScenePoolTaskIRContractTest(unittest.TestCase):

    def assert_valid_priorities(self, taskir):
        mission = parse_taskir_v3(taskir)
        self.assertTrue(mission.subtasks)
        self.assertTrue(all(1 <= row.priority <= 3 for row in mission.subtasks))

    def test_replicacad_door_task_obeys_frozen_priority_contract(self):
        task = _replicacad_door_task("apt_0")
        self.assert_valid_priorities(task["taskir"])

    def test_elevator_tasks_obey_frozen_priority_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_dir = root / "elevator/g1_simple_two_floor_elevator"
            metadata_dir.mkdir(parents=True)
            (metadata_dir / "elevator_navmesh_exclusion.json").write_text(
                json.dumps({"floors": [
                    {"floor_y_m": 0.0}, {"floor_y_m": 4.1}
                ]}), encoding="utf-8")
            variants = _elevator_task_variants(
                root, "g1_simple_two_floor_elevator")
            self.assertEqual(len(variants), 2)
            for variant in variants:
                self.assert_valid_priorities(variant["taskir"])

    def test_mp3d_pick_place_obeys_frozen_priority_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "interactive_objects_mp3d_ycb"
            dataset_dir.mkdir()
            matrix = lambda x, y, z: [
                [1, 0, 0, x], [0, 1, 0, y],
                [0, 0, 1, z], [0, 0, 0, 1]]
            episode_path = dataset_dir / "mp3d_episodes.json.gz"
            with gzip.open(episode_path, "wt") as stream:
                json.dump({"episodes": [{
                    "episode_id": "4",
                    "scene_id": "data/mp3d/scene-a/scene-a.glb",
                    "rigid_objs": [[
                        "065-b_cups.object_config.json", matrix(1.0, 2.0, 3.0)]],
                    "goal_receptacles": [[
                        "frl_apartment_wall_cabinet_01_:0001",
                        matrix(1.5, 2.1, 3.5), [1.5, 2.1, 3.5]]],
                }]}, stream)
            screening_path = root / "screening.json"
            screening_path.write_text(json.dumps({
                "schema": "c3_mp3d_body_reachable_pairs_v1",
                "episode_dataset_sha256": hashlib.sha256(
                    episode_path.read_bytes()).hexdigest(),
                "scenes": {"scene-a": {
                    "episode_id": 4,
                    "cup_handle": "065-b_cups.object_config.json",
                    "receptacle_handle":
                        "frl_apartment_wall_cabinet_01_:0001",
                }},
            }), encoding="utf-8")
            task = _mp3d_pick_place(
                root, "scene-a", screening_path=screening_path)
            self.assert_valid_priorities(task["taskir"])


if __name__ == "__main__":
    unittest.main()
