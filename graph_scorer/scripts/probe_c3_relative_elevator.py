#!/usr/bin/env python3
"""Audit relative SELECT observations and one real Habitat elevator episode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import c3_dreamerv3_habitat_env as habitat
from c3_dreamerv3_scene_pool import load_scene_pool
from evaluate_c3_world_model import choose_observed_plan
from graph_scorer.c3.planning.hetero_graph import PlanHeteroGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--segments', type=int, default=96)
    args = parser.parse_args()
    if args.segments < 0:
        parser.error('--segments must be nonnegative')
    scene = next(row for row in load_scene_pool(args.manifest)
                 if row['scene_id'] == 'habitat_three_floor_asset')
    variant = next(row for row in scene['task_variants']
                   if row['variant_id'].endswith('all_floors_1_2_1_0'))
    integration = json.loads(args.integration.read_text())
    kwargs = dict(integration['workers'][0]['kwargs'])
    kwargs.update(scene_schedule=(dict(scene, task_variants=[variant]),),
                  episode_index_offset=0, gpu_device_id=0,
                  episode_segments=max(args.segments, kwargs['episode_segments']),
                  output=str(args.output/'habitat'))
    args.output.mkdir(parents=True, exist_ok=True)
    env = habitat.make_env(**kwargs)
    history = []
    try:
        obs = env.reset()
        graph = PlanHeteroGraph.from_payload(
            env.boundary.metadata['hetero_graph'])
        semantic_ids = graph.node_sets['semantic'].ids
        nodes = obs['graphnodes'].reshape(len(obs['graphmask']), -1)
        if nodes.shape[-1] != 70:
            raise AssertionError(f'expected 70-dimensional graph nodes: {nodes.shape}')
        states = env.boundary.metadata['skill_state']['targets']
        select_rows = []
        for target_id, state in states.items():
            if state['facility_action'] != 'SELECT':
                continue
            step = state['select_floor_step']
            if step not in (-1, 1):
                raise AssertionError((target_id, step))
            graph_direction = None
            if target_id in semantic_ids:
                node = nodes[env.encoder.offsets['semantic'] + semantic_ids.index(target_id)]
                graph_direction = node[-2:].tolist()
                if graph_direction != [float(step == 1), float(step == -1)]:
                    raise AssertionError((target_id, graph_direction))
            select_rows.append(dict(target_id=target_id, floor_step=step,
                                    graph_direction=graph_direction))
        if [row['floor_step'] for row in select_rows] != [1, 1, -1, -1]:
            raise AssertionError(select_rows)
        receipt_path = args.output/'habitat'/'skill_receipts.jsonl'
        lines_read = 0
        for segment in range(args.segments):
            slot = choose_observed_plan(obs, segment, 1, 20260915)
            if np.asarray(obs['candidatevalid'])[slot] <= .5:
                raise AssertionError('selected a padded plan')
            controls = [(c.robot_id, c.arm.value, c.target_id)
                        for c in env.decision.plan_menu[slot].controls]
            obs = env.step({'reset':False, 'plan':np.int32(slot)})
            lines = receipt_path.read_text().splitlines() if receipt_path.exists() else []
            new_receipts = [json.loads(line) for line in lines[lines_read:]]
            lines_read = len(lines)
            for row in new_receipts:
                for receipt in row['receipts'].values():
                    if receipt.get('effect') == 'shared_elevator_floor_transition':
                        if abs(receipt['arrival_floor'] - receipt['departure_floor']) != 1:
                            raise AssertionError(receipt)
                        print(json.dumps(dict(segment=segment + 1,
                            departure=receipt['departure_floor'],
                            arrival=receipt['arrival_floor'])), flush=True)
            history.append(dict(segment=segment+1, controls=controls,
                                receipts=new_receipts,
                                floor=env.provider.skills.facilities[
                                    f'elevator:{scene["scene_id"]}']['current_floor'],
                                task_complete=bool(obs['is_terminal']),
                                is_last=bool(obs['is_last'])))
            if obs['is_last']:
                break
        crossings = [(receipt['departure_floor'], receipt['arrival_floor'])
                     for row in history for batch in row['receipts']
                     for receipt in batch['receipts'].values()
                     if receipt.get('effect') == 'shared_elevator_floor_transition']
        result = dict(scene_id=scene['scene_id'], variant_id=variant['variant_id'],
                      graph_node_width=nodes.shape[-1], select_targets=select_rows,
                      crossings=crossings, completed=bool(history and history[-1]['task_complete']),
                      task_order_valid=env.provider.task_order.order_valid(),
                      segments=len(history), history=history)
    finally:
        env.close()
    (args.output/'relative_elevator.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'history'},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
