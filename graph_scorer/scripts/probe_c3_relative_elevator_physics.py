#!/usr/bin/env python3
"""Exercise four adjacent SELECT effects against real Habitat floor geometry.

This diagnostic stages task-level CALL/boarding endpoints directly. It checks
the skill executor and simulator transition, not observed-route policy success.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import c3_dreamerv3_habitat_env as habitat
from c3_dreamerv3_scene_pool import load_scene_pool
from graph_scorer.c3.planning.contracts import RequestArm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scene = next(row for row in load_scene_pool(args.manifest)
                 if row['scene_id'] == 'habitat_three_floor_asset')
    variant = next(row for row in scene['task_variants']
                   if row['variant_id'].endswith('all_floors_1_2_1_0'))
    integration = json.loads(args.integration.read_text())
    kwargs = dict(integration['workers'][0]['kwargs'])
    kwargs.update(scene_schedule=(dict(scene, task_variants=[variant]),),
                  episode_index_offset=0, gpu_device_id=0,
                  output=str(args.output/'habitat'))
    args.output.mkdir(parents=True, exist_ok=True)
    env = habitat.make_env(**kwargs)
    rows = []
    try:
        env.reset()
        provider = env.provider
        for leg, expected_floor in enumerate((1,2,1,0)):
            call_id = f'track:{scene["scene_id"]}:call:{leg}'
            direction = 'up' if leg < 2 else 'down'
            select_id = f'track:{scene["scene_id"]}:select:{leg}:{direction}'
            call = provider.skills.internal_target(call_id)
            target = provider.skills.internal_target(select_id)
            departure = provider.skills.facilities[target['facility_id']]['current_floor']
            if target['select_floor_step'] != expected_floor - departure:
                raise AssertionError((leg, departure, expected_floor))
            # Directly place G1 at the verified CALL interaction anchor.
            # The policy route to that anchor is assessed by the other probe.
            proposal = np.asarray(call['position_xyz'], dtype=float)
            snapped = np.asarray(provider.sim.pathfinder.snap_point(proposal), dtype=float)
            if not np.isfinite(snapped).all() or abs(snapped[1]-proposal[1]) > .35:
                raise AssertionError(('call anchor is not navigable', leg, snapped.tolist()))
            state = provider.agents['g1'].get_state()
            state.position = snapped
            provider.agents['g1'].set_state(state)
            provider.skills.update_robot_state(provider._team_positions())
            provider.skills.admit_observed(call_id, ('g1',))
            call_receipt = provider.skills.execute(
                'g1','g1',RequestArm.PRESS,call_id,snapped,
                team_robot_positions=provider._team_positions())
            if call_receipt['effect'] != 'elevator_called_and_door_opened':
                raise AssertionError(call_receipt)
            traces = {robot:[np.asarray(agent.get_state().position).tolist()]
                      for robot,agent in provider.agents.items()}
            provider._stage_elevator_passengers(target, traces)
            provider.skills.admit_observed(select_id, ('g1',))
            g1_xyz = np.asarray(provider.agents['g1'].get_state().position)
            receipt = provider.skills.execute(
                'g1','g1',RequestArm.PRESS,select_id,g1_xyz,
                team_robot_positions=provider._team_positions())
            provider._apply_elevator_transition(receipt, traces)
            floors = dict(provider.robot_floor_id)
            if (receipt['arrival_floor'] != expected_floor
                    or abs(receipt['arrival_floor']-receipt['departure_floor']) != 1
                    or set(floors.values()) != {expected_floor}):
                raise AssertionError((receipt, floors))
            rows.append(dict(leg=leg, departure_floor=departure,
                             arrival_floor=expected_floor, robot_floors=floors,
                             robot_positions=provider._team_positions()))
            print(json.dumps(dict(leg=leg, departure=departure,
                                  arrival=expected_floor)), flush=True)
    finally:
        env.close()
    result = dict(scene_id=scene['scene_id'], variant_id=variant['variant_id'],
                  crossings=rows, navigation_bypassed=True)
    (args.output/'physics.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(crossings=len(rows), final_floor=rows[-1]['arrival_floor'])),
          flush=True)


if __name__ == '__main__':
    main()
