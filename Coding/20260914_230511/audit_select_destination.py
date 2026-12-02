#!/usr/bin/env python3
"""Demonstrate SELECT target destination lost in the exported skill state."""
from __future__ import annotations

import json

from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor


def main():
    common = dict(facility_id='elevator:probe', type='elevator',
                  action='select', served_floor=0,
                  floor_levels_m=[0., 3., 6.], cabin_xz=[0., 0.],
                  portal_xz=[0., 1.], required_occupants=['g1'], capacity=3)
    targets = [dict(target_id=f'select:{floor}', kind='button',
                    label=f'前往{floor}层', position_xyz=[0., 0., 1.],
                    facility=dict(common, destination_floor=floor))
               for floor in (1, 2)]
    executor = HighLevelSkillExecutor(targets)
    state = executor.policy_state()['targets']
    result = dict(
        internal_target_floors={key: executor.internal_target(key)['destination_floor']
                                for key in state},
        observed_destination_floors={key: value['destination_floor']
                                     for key, value in state.items()},
        observed_states_equal=state['select:1'] == state['select:2'],
        observed_fields=list(state['select:1']),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
