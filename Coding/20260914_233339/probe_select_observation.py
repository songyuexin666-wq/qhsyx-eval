#!/usr/bin/env python3
"""Verify SELECT goal floors in a real Habitat boundary and graph tensor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import c3_dreamerv3_habitat_env as habitat
from c3_dreamerv3_scene_pool import load_scene_pool
from graph_scorer.c3.planning.hetero_graph import PlanHeteroGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scene = next(row for row in load_scene_pool(args.manifest)
                 if row['scene_id'] == 'habitat_three_floor_asset')
    variant = next(row for row in scene['task_variants']
                   if row['variant_id'].endswith('all_floors_1_2'))
    integration = json.loads(args.integration.read_text())
    kwargs = dict(integration['workers'][0]['kwargs'])
    kwargs['scene_schedule'] = (dict(scene, task_variants=[variant]),)
    kwargs['episode_index_offset'] = 0
    kwargs['gpu_device_id'] = 0
    kwargs['output'] = str(args.output/'habitat')
    args.output.mkdir(parents=True, exist_ok=True)
    env = habitat.make_env(**kwargs)
    try:
        obs = env.reset()
        states = env.boundary.metadata['skill_state']['targets']
        graph = PlanHeteroGraph.from_payload(env.boundary.metadata['hetero_graph'])
        semantic_ids = graph.node_sets['semantic'].ids
        nodes = obs['graphnodes'].reshape(len(obs['graphmask']),-1)
        rows = []
        for target_id,state in states.items():
            if state['facility_action'] != 'SELECT':
                continue
            graph_floor = None
            if target_id in semantic_ids:
                index = env.encoder.offsets['semantic'] + semantic_ids.index(target_id)
                graph_floor = float(nodes[index,-1])
                assert np.isclose(graph_floor,
                                  (state['target_destination_floor']+1)/4)
            rows.append(dict(target_id=target_id,
                             facility_destination_floor=state['destination_floor'],
                             target_destination_floor=state['target_destination_floor'],
                             graph_floor_feature=graph_floor))
        assert sorted(row['target_destination_floor'] for row in rows) == [1,2]
        assert all(row['facility_destination_floor'] == -1 for row in rows)
        result = dict(scene_id=scene['scene_id'], node_width=nodes.shape[-1],
                      select_targets=rows)
    finally:
        env.close()
    (args.output/'select_observation.json').write_text(
        json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
