"""Compare refactored gates against a frozen pre-change executor method."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path

from graph_scorer.c3.planning.contracts import RequestArm
from graph_scorer.c3.world_model.high_level_skills import HighLevelSkillExecutor
from graph_scorer.c3.world_model.agentic_skills import (
    AgentSkill, ROBOT_PROFILES, skill_for_request_arm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.baseline.read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
               and n.name == 'HighLevelSkillExecutor')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'admissible')
    scope = dict(AgentSkill=AgentSkill, ROBOT_PROFILES=ROBOT_PROFILES,
                 skill_for_request_arm=skill_for_request_arm)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(args.baseline), 'exec'), scope)
    original = scope['admissible']
    facility = dict(facility_id='lift', type='elevator', floor_levels_m=[0., 3.],
                    cabin_xz=[0., 0.], portal_xz=[1., 0.],
                    required_occupants=['g1'], capacity=1, served_floor=0)
    skills = HighLevelSkillExecutor([
        dict(target_id='door', kind='door', position_xyz=[0, 0, 0]),
        dict(target_id='cup', kind='object', position_xyz=[0, 0, 0]),
        dict(target_id='table', kind='receptacle', position_xyz=[0, 0, 0]),
        dict(target_id='goal', kind='receptacle', position_xyz=[0, 0, 0], completion_robot_id='wheeled'),
        dict(target_id='call', kind='button', position_xyz=[0, 0, 0], facility=dict(facility, action='CALL')),
        dict(target_id='select', kind='button', position_xyz=[0, 0, 0],
             facility=dict(facility, action='SELECT', floor_step=1))])
    count = 0
    for observed, opened, holding, door_open, floor in itertools.product(
            (False, True), (False, True), (False, True), (False, True), (0, 1)):
        for target in skills.targets.values():
            target.update(observed=observed, opened=opened, held_by='g1' if holding else None)
        skills.held_by = {'g1': 'cup'} if holding else {}
        skills.facilities['lift'].update(door_open=door_open, current_floor=floor)
        skills.robot_floors = dict.fromkeys(ROBOT_PROFILES, floor)
        for robot, arm, target_id, xyz in itertools.product(
                ROBOT_PROFILES, RequestArm, ['', *skills.targets], (None, [0, 0, 0], [10, 0, 0], [0, 3, 0])):
            old = original(skills, robot, arm, target_id, robot_xyz=xyz)
            new = skills.admissible(robot, arm, target_id, robot_xyz=xyz)
            assert old == new, (robot, arm, target_id, xyz, old, new)
            count += 1
    result = dict(comparisons=count, all_equal=True,
                  baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
