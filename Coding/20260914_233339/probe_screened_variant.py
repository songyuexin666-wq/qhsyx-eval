#!/usr/bin/env python3
"""Run a deterministic skill-first Habitat smoke on a screened MP3D task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import c3_dreamerv3_habitat_env as habitat
from c3_dreamerv3_scene_pool import load_scene_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--scene-id', required=True)
    parser.add_argument('--segments', type=int, default=20)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    scene = next(row for row in load_scene_pool(args.manifest)
                 if row['scene_id'] == args.scene_id)
    variant = next(row for row in scene['task_variants']
                   if row['variant_id'].endswith(':pick_place_cup'))
    integration = json.loads(args.integration.read_text())
    kwargs = dict(integration['workers'][0]['kwargs'])
    kwargs['scene_schedule'] = (dict(scene, task_variants=[variant]),)
    kwargs['episode_index_offset'] = 0
    kwargs['gpu_device_id'] = 0
    kwargs['output'] = str(args.output/'habitat')
    args.output.mkdir(parents=True, exist_ok=True)
    env = habitat.make_env(**kwargs)
    history = []
    try:
        obs = env.reset()
        for segment in range(args.segments):
            plans = env.decision.plan_menu
            valid = np.asarray(obs['candidatevalid']) > .5
            choices = [index for index in range(len(plans)) if valid[index]]
            if not choices:
                break
            priority = {'PLACE':5,'PICK':4,'OPEN':3,'PRESS':3,
                        'ASSIGN_STATIC':2,'ASSIGN_FRONTIER':1,'HOLD':0}
            def rank(index):
                arms = [control.arm.value for control in plans[index].controls]
                return (max(priority.get(arm,0) for arm in arms),
                        sum(arm != 'HOLD' for arm in arms), -index)
            slot = max(choices,key=rank)
            controls = [(control.robot_id,control.arm.value,
                         control.target_id) for control in plans[slot].controls]
            obs = env.step({'reset':False,'plan':np.int32(slot)})
            receipts = []
            receipt_path = args.output/'habitat'/'skill_receipts.jsonl'
            if receipt_path.exists():
                for line in receipt_path.read_text().splitlines():
                    row = json.loads(line)
                    if row['segment'] == segment+1:
                        receipts.append(row['receipts'])
            history.append(dict(segment=segment+1,controls=controls,
                                skill_receipts=receipts,
                                terminal=bool(obs['is_last'])))
            effects = {receipt.get('effect') for row in history
                       for batch in row['skill_receipts']
                       for receipt in batch.values()}
            if {'held_relation_added','support_relation_added'} <= effects:
                break
            if bool(obs['is_last']):
                break
    finally:
        env.close()
    result=dict(scene_id=args.scene_id,source_episode_id=variant['source_episode_id'],
                history=history)
    (args.output/'smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
