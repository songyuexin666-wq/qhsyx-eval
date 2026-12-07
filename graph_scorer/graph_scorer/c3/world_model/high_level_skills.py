"""Atomic task skills and shared facility effects for observed Dreamer training.

Navigation finishes before this executor runs. It checks embodiment support,
observed targets, reach, inventory, and shared door/elevator state. A successful
macro commits the task-level effect; arm and cabin control are outside the
learned high-level policy.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Mapping, Sequence

from .agentic_skills import AgentSkill, ROBOT_PROFILES, skill_for_request_arm
from ..planning.feasibility_evidence import check


TARGET_KINDS = frozenset({'object', 'receptacle', 'door', 'button'})
FACILITY_STATES = ('NONE', 'IDLE', 'DOOR_OPEN', 'BOARDING', 'MOVING', 'ARRIVED')
FACILITY_ACTIONS = ('NONE', 'CALL', 'SELECT')
TARGET_STATE_FIELDS = frozenset({
    'observed', 'held_by', 'placed_on', 'opened', 'pressed',
    'facility_type', 'facility_state', 'facility_action', 'current_floor',
    'destination_floor', 'select_floor_step', 'served_floor',
    'door_open', 'occupants', 'capacity',
    'route_enabled',
})


def _xyz(value, label):
    point = tuple(float(item) for item in value)
    if len(point) != 3 or not all(map(math.isfinite, point)):
        raise ValueError(f'{label} must be a finite 3-vector')
    return point


class HighLevelSkillExecutor:
    """Episode-local inventory plus observed shared door/elevator state."""

    def __init__(self, targets: Sequence[Mapping] = ()):
        self._initial = tuple(deepcopy(dict(row)) for row in targets)
        self.reset()

    def reset(self):
        self.targets = {}
        self.held_by = {}
        self.facilities = {}
        self.robot_positions = {}
        self.robot_floors = {}
        for raw in self._initial:
            target_id = str(raw.get('target_id', '')).strip()
            kind = str(raw.get('kind', '')).strip().lower()
            position = _xyz(raw.get('position_xyz', ()), f'{target_id} position')
            if not target_id or target_id in self.targets:
                raise ValueError('high-level skill targets require unique nonempty ids')
            if kind not in TARGET_KINDS:
                raise ValueError(f'invalid high-level skill target kind: {target_id}/{kind}')
            facility = self._normalize_facility(raw.get('facility'), target_id)
            completion_robot_id = str(
                raw.get('completion_robot_id', '')).strip()
            completion_radius_m = float(raw.get(
                'completion_radius_m', raw.get('detection_radius_m', 2.0)))
            self.targets[target_id] = dict(
                target_id=target_id, kind=kind,
                label=str(raw.get('label', target_id)), position_xyz=list(position),
                observed=bool(raw.get('observed', False)), observer_ids=[],
                detection_radius_m=float(raw.get('detection_radius_m', 2.0)),
                held_by=None, placed_on=None, opened=bool(raw.get('opened', False)),
                pressed=bool(raw.get('pressed', False)),
                physical=deepcopy(dict(raw.get('physical', {}))),
                requires_open_target_id=str(
                    raw.get('requires_open_target_id', '')).strip(),
                completion_robot_id=completion_robot_id,
                completion_radius_m=completion_radius_m,
                facility_id=facility['facility_id'] if facility else '',
                facility_action=facility['action'] if facility else 'NONE',
                served_floor=facility['served_floor'] if facility else -1,
                select_floor_step=facility['floor_step'] if facility else 0,
                minimum_departure_coverage_pct=(
                    facility['minimum_departure_coverage_pct'] if facility else 0.))
        if any(not math.isfinite(row['detection_radius_m'])
               or row['detection_radius_m'] <= 0 for row in self.targets.values()):
            raise ValueError('skill target detection radii must be finite and positive')
        if any((row['completion_robot_id']
                and row['completion_robot_id'] not in ROBOT_PROFILES)
               or not math.isfinite(row['completion_radius_m'])
               or row['completion_radius_m'] <= 0
               for row in self.targets.values()):
            raise ValueError('skill target completion robot or radius is invalid')
        for target in self.targets.values():
            required = target['requires_open_target_id']
            if required and (required not in self.targets
                             or self.targets[required]['kind'] != 'door'):
                raise ValueError('semantic visibility precondition must reference a door')
        self._sync_facility_targets()

    def _normalize_facility(self, raw, target_id):
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(f'{target_id} facility must be a mapping')
        facility_id = str(raw.get('facility_id', '')).strip()
        kind = str(raw.get('type', '')).strip().lower()
        action = str(raw.get('action', '')).strip().upper()
        if not facility_id or kind != 'elevator' or action not in {'CALL', 'SELECT'}:
            raise ValueError(f'{target_id} has an invalid elevator facility binding')
        levels = tuple(float(value) for value in raw.get('floor_levels_m', ()))
        if len(levels) < 2 or not all(map(math.isfinite, levels)):
            raise ValueError(f'{facility_id} requires at least two finite floor levels')
        served = int(raw.get('served_floor', 0))
        if action == 'SELECT':
            if 'destination_floor' in raw or type(raw.get('floor_step')) is not int:
                raise ValueError(f'{target_id} SELECT requires an integer floor_step, not destination_floor')
            floor_step = raw['floor_step']
            if floor_step not in (-1, 1) or served + floor_step not in range(len(levels)):
                raise ValueError(f'{target_id} SELECT must move to an adjacent floor')
        else:
            if 'floor_step' in raw:
                raise ValueError(f'{target_id} CALL cannot specify floor_step')
            floor_step = 0
        if served not in range(len(levels)):
            raise ValueError(f'{target_id} served floor is outside the facility')
        config = dict(
            facility_id=facility_id, type=kind, action=action,
            floor_levels_m=levels, served_floor=served,
            floor_step=floor_step,
            cabin_xz=tuple(float(value) for value in raw.get('cabin_xz', ())),
            portal_xz=tuple(float(value) for value in raw.get('portal_xz', ())),
            boarding_radius_m=float(raw.get('boarding_radius_m', 2.5)),
            capacity=int(raw.get('capacity', 3)),
            required_occupants=tuple(str(value) for value in
                                     raw.get('required_occupants', ())),
            minimum_departure_coverage_pct=float(
                raw.get('minimum_departure_coverage_pct', 0.)))
        if (len(config['cabin_xz']) != 2 or len(config['portal_xz']) != 2
                or not all(map(math.isfinite, config['cabin_xz'] + config['portal_xz']))
                or not math.isfinite(config['boarding_radius_m'])
                or config['boarding_radius_m'] <= 0 or config['capacity'] < 1
                or not math.isfinite(config['minimum_departure_coverage_pct'])
                or not 0. <= config['minimum_departure_coverage_pct'] <= 100.):
            raise ValueError(f'{facility_id} has invalid cabin geometry or capacity')
        existing = self.facilities.get(facility_id)
        shared = {key: config[key] for key in (
            'facility_id', 'type', 'floor_levels_m', 'cabin_xz', 'portal_xz',
            'boarding_radius_m', 'capacity', 'required_occupants')}
        if existing is None:
            self.facilities[facility_id] = dict(
                **shared, state='IDLE', current_floor=0, destination_floor=-1,
                door_open=False, occupants=[])
        elif any(existing[key] != shared[key] for key in shared):
            raise ValueError(f'inconsistent shared facility specification: {facility_id}')
        return config

    def update_robot_state(self, robot_positions, *, admit_targets=False):
        """Update observed robot poses; optionally admit nearby target detections."""
        self.robot_positions = {
            str(robot_id): _xyz(position, f'{robot_id} position')
            for robot_id, position in robot_positions.items()}
        levels = next(iter(self.facilities.values()), {}).get('floor_levels_m', (0.0,))
        for robot_id, position in self.robot_positions.items():
            self.robot_floors[robot_id] = min(
                range(len(levels)), key=lambda index: abs(position[1] - levels[index]))
        if not admit_targets:
            return
        for target in self.targets.values():
            point = target['position_xyz']
            nearby = [robot_id for robot_id, position in self.robot_positions.items()
                      if math.dist(position, tuple(point)) <= target['detection_radius_m']]
            if nearby:
                self.admit_observed(target['target_id'], nearby)

    def update_observed(self, robot_positions):
        """Compatibility entry point for direct tests without a perception adapter."""
        self.update_robot_state(robot_positions, admit_targets=True)

    def admit_observed(self, target_id, observer_ids):
        target = self._target(target_id)
        observers = tuple(str(value) for value in observer_ids if str(value))
        if not observers:
            raise ValueError('an observed skill target requires an observer')
        target['observer_ids'] = sorted(set(target['observer_ids']).union(observers))
        target['observed'] = True

    def _target(self, target_id):
        try:
            return self.targets[str(target_id)]
        except KeyError as error:
            raise ValueError(f'unknown high-level skill target: {target_id}') from error

    def _within_reach(self, embodiment, robot_xyz, target):
        reach = float(ROBOT_PROFILES[str(embodiment)]['continuous_capability'][4])
        robot = _xyz(robot_xyz, 'robot position')
        point = tuple(target['position_xyz'])
        # At this task level the target pose is a base interaction anchor.
        # Button/handle/table height and arm contact belong to the atomic skill
        # implementation rather than the navigation action space.
        return math.dist((robot[0], robot[2]), (point[0], point[2])) <= reach

    def _facility_press_admissible(self, robot_id, target):
        facility_id = target['facility_id']
        if not facility_id:
            return True
        facility = self.facilities[facility_id]
        robot_floor = self.robot_floors.get(str(robot_id), target['served_floor'])
        if target['facility_action'] == 'CALL':
            return robot_floor == target['served_floor']
        return (target['facility_action'] == 'SELECT'
                and facility['door_open']
                and facility['current_floor'] == target['served_floor'] == robot_floor
                and facility['current_floor'] + target['select_floor_step']
                in range(len(facility['floor_levels_m'])))

    def admissible(self, embodiment, arm, target_id, *, robot_xyz=None):
        return all(row['passed'] for row in self.admissibility_checks(
            embodiment, arm, target_id, robot_xyz=robot_xyz))


    def admissibility_checks(self, embodiment, arm, target_id, *, robot_xyz=None):
        """The actual admission rules, with evidence; stop at first rejection.

        Execution-only facts stay in audit records, never policy observations.
        A missing/unobserved target rejects admission, not physical existence.
        """
        skill = skill_for_request_arm(arm)
        rows = [check('embodiment_support',
                      skill in ROBOT_PROFILES[str(embodiment)]['supports'],
                      robot_id=str(embodiment), skill=skill.value)]
        if not rows[-1]['passed']:
            return rows
        if skill is AgentSkill.HOLD:
            return rows
        target = self.targets.get(str(target_id))
        if skill is AgentSkill.GOTO:
            # A task may explicitly require one beneficiary to reach the
            # target (for example, the wheeled robot crossing a door opened by
            # G1). Do not offer another robot a non-completing static GOTO.
            required = '' if target is None else target['completion_robot_id']
            return rows + [check('completion_robot', not required or str(embodiment) == required,
                                 required_robot_id=required, robot_id=str(embodiment))]
        if skill is AgentSkill.CLIMB_STAIRS:
            return rows
        rows.append(check('target_observed', target is not None and target['observed'],
                          target_id=str(target_id), exists=target is not None,
                          observed=bool(target and target['observed'])))
        if target is None or not target['observed']:
            return rows
        if robot_xyz is not None:
            rows.append(check('endpoint_reach', self._within_reach(embodiment, robot_xyz, target),
                              robot_xyz=list(map(float, robot_xyz)),
                              target_xyz=list(target['position_xyz']),
                              reach_m=float(ROBOT_PROFILES[str(embodiment)]['continuous_capability'][4]),
                              max_height_difference_m=1.5))
            if not rows[-1]['passed']:
                return rows
        if skill is AgentSkill.PICK:
            rows.append(check('pick_inventory', target['kind'] == 'object' and
                              target['held_by'] is None and str(embodiment) not in self.held_by,
                              target_kind=target['kind'], held_by=target['held_by'],
                              carried_object=self.held_by.get(str(embodiment))))
        if skill is AgentSkill.PLACE:
            rows.append(check('place_inventory', target['kind'] == 'receptacle' and
                              str(embodiment) in self.held_by, target_kind=target['kind'],
                              carried_object=self.held_by.get(str(embodiment))))
        if skill is AgentSkill.OPEN:
            rows.append(check('open_precondition', target['kind'] == 'door' and not target['opened'],
                              target_kind=target['kind'], opened=target['opened']))
        if skill is AgentSkill.CLOSE:
            rows.append(check('close_precondition', target['kind'] == 'door' and target['opened'],
                              target_kind=target['kind'], opened=target['opened']))
        if skill is AgentSkill.PRESS_BUTTON:
            rows.append(check('facility_press', target['kind'] == 'button' and
                              self._facility_press_admissible(embodiment, target),
                              target_kind=target['kind'],
                              facility=self.facilities.get(target['facility_id'], {}),
                              served_floor=target['served_floor'],
                              floor_step=target['select_floor_step'],
                              robot_floor=self.robot_floors.get(str(embodiment), target['served_floor']),
                              facility_action=target['facility_action']))
        if skill not in (AgentSkill.PICK, AgentSkill.PLACE, AgentSkill.OPEN,
                         AgentSkill.CLOSE, AgentSkill.PRESS_BUTTON):
            rows.append(check('implemented_skill', False, skill=skill.value))
        return rows


    def _press_elevator(self, robot_id, target):
        facility = self.facilities[target['facility_id']]
        if target['facility_action'] == 'CALL':
            facility.update(state='DOOR_OPEN', current_floor=target['served_floor'],
                            destination_floor=-1, door_open=True, occupants=[])
            return dict(effect='elevator_called_and_door_opened', moved_robots=[],
                        facility_id=facility['facility_id'],
                        arrival_floor=facility['current_floor'])

        nearby = []
        for candidate, position in self.robot_positions.items():
            if self.robot_floors.get(candidate) != facility['current_floor']:
                continue
            planar = (position[0], position[2])
            distance = min(math.dist(planar, facility['cabin_xz']),
                           math.dist(planar, facility['portal_xz']))
            if distance <= facility['boarding_radius_m']:
                nearby.append(candidate)
        required = set(facility['required_occupants'])
        if str(robot_id) not in nearby or not required.issubset(nearby):
            raise ValueError('elevator occupants are not inside the open boarding region')
        if len(nearby) > facility['capacity']:
            raise ValueError('elevator cabin capacity exceeded')
        departure = facility['current_floor']
        destination = departure + target['select_floor_step']
        if destination not in range(len(facility['floor_levels_m'])):
            raise ValueError('SELECT would leave the elevator floor range')
        facility.update(state='MOVING', destination_floor=destination,
                        door_open=False, occupants=sorted(nearby))
        facility.update(state='ARRIVED', current_floor=destination, door_open=True)
        for occupant in nearby:
            self.robot_floors[occupant] = destination
        self._sync_facility_targets()
        return dict(effect='shared_elevator_floor_transition',
                    moved_robots=sorted(nearby), facility_id=facility['facility_id'],
                    departure_floor=departure, arrival_floor=destination,
                    door_open=True)

    def execute(self, robot_id, embodiment, arm, target_id, robot_xyz,
                *, team_robot_positions=None):
        """Commit one task-level effect after its navigation endpoint."""
        if team_robot_positions is not None:
            self.update_robot_state(team_robot_positions)
        skill = skill_for_request_arm(arm)
        if not self.admissible(embodiment, arm, target_id, robot_xyz=robot_xyz):
            raise ValueError(
                f'high-level skill precondition failed: {robot_id}/{skill.value}/{target_id}')
        target = self._target(target_id)
        before = self.policy_state()
        details = {}
        if skill is AgentSkill.PICK:
            target['held_by'] = str(robot_id)
            target['placed_on'] = None
            target['position_xyz'] = [float(robot_xyz[0]), float(robot_xyz[1]) + .85,
                                      float(robot_xyz[2])]
            self.held_by[str(embodiment)] = target['target_id']
            effect = 'held_relation_added'
        elif skill is AgentSkill.PLACE:
            object_id = self.held_by.pop(str(embodiment))
            obj = self._target(object_id)
            obj['held_by'] = None
            obj['placed_on'] = target['target_id']
            obj['position_xyz'] = [target['position_xyz'][0],
                                   target['position_xyz'][1] + .15,
                                   target['position_xyz'][2]]
            effect = 'support_relation_added'
        elif skill is AgentSkill.OPEN:
            target['opened'] = True
            effect = 'shared_door_route_enabled'
        elif skill is AgentSkill.CLOSE:
            target['opened'] = False
            effect = 'shared_door_route_disabled'
        elif skill is AgentSkill.PRESS_BUTTON:
            target['pressed'] = True
            if target['facility_id']:
                details = self._press_elevator(robot_id, target)
                effect = details.pop('effect')
            else:
                effect = 'pressed_state_added'
        else:
            raise ValueError(f'skill has no atomic effect executor: {skill.value}')
        self._sync_facility_targets()
        return dict(robot_id=str(robot_id), embodiment=str(embodiment),
                    skill=skill.value, target_id=str(target_id), effect=effect,
                    before=before, after=self.policy_state(),
                    controller='atomic_high_level_skill', **details)

    def _sync_facility_targets(self):
        for target in self.targets.values():
            facility_id = target.get('facility_id', '')
            if not facility_id:
                continue
            facility = self.facilities[facility_id]
            if target['facility_action'] == 'SELECT':
                # A SELECT target is the floor-local boarding/interaction
                # anchor for the atomic enter-cabin-and-press skill.  Moving
                # it with the cabin keeps its observed route on the served
                # floor without exposing a cross-floor NavMesh shortcut.
                target['served_floor'] = facility['current_floor']
                target['position_xyz'][1] = facility['floor_levels_m'][facility['current_floor']]

    def sync_carried(self, robot_id, embodiment, robot_xyz):
        object_id = self.held_by.get(str(embodiment))
        if object_id:
            target = self._target(object_id)
            if target['held_by'] == str(robot_id):
                target['position_xyz'] = [float(robot_xyz[0]), float(robot_xyz[1]) + .85,
                                          float(robot_xyz[2])]

    def set_door_state(self, target_id, opened):
        target = self._target(target_id)
        if target['kind'] != 'door':
            raise ValueError('door state may only be written for a door target')
        target['opened'] = bool(opened)

    def internal_target(self, target_id):
        """Return execution-only target metadata; never place this in observations."""
        return deepcopy(self._target(target_id))

    def policy_state(self, *, include_internal_positions=False):
        result = {}
        for target_id, target in sorted(self.targets.items()):
            facility = self.facilities.get(target['facility_id'])
            state = dict(
                observed=bool(target['observed']), held_by=target['held_by'],
                placed_on=target['placed_on'], opened=bool(target['opened']),
                pressed=bool(target['pressed']),
                facility_type=(facility['type'].upper() if facility else 'NONE'),
                facility_state=(facility['state'] if facility else 'NONE'),
                facility_action=target['facility_action'],
                current_floor=(facility['current_floor'] if facility else -1),
                destination_floor=(facility['destination_floor'] if facility else -1),
                select_floor_step=target['select_floor_step'],
                served_floor=int(target['served_floor']),
                door_open=(bool(facility['door_open']) if facility else
                           bool(target['opened']) if target['kind'] == 'door' else False),
                occupants=(list(facility['occupants']) if facility else []),
                capacity=(int(facility['capacity']) if facility else 0),
                route_enabled=(bool(facility['door_open']) if facility else
                               bool(target['opened']) if target['kind'] == 'door' else True))
            if include_internal_positions:
                state['position_xyz'] = deepcopy(target['position_xyz'])
            result[target_id] = state
        return dict(held_by={key: value for key, value in sorted(self.held_by.items())},
                    robot_floors={key: int(value)
                                  for key, value in sorted(self.robot_floors.items())},
                    targets=result)
