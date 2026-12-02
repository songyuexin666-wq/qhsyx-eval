"""Fixed high-level skill ABI and embodiment declarations for world-model runs."""
from __future__ import annotations

from enum import Enum
from types import MappingProxyType
import numpy as np

from ..planning.contracts import RequestArm, SKILL_NAME_BY_REQUEST_ARM


class AgentSkill(str, Enum):
    HOLD = 'HOLD'
    GOTO = 'GOTO'
    OPEN = 'OPEN'
    CLOSE = 'CLOSE'
    PRESS_BUTTON = 'PRESS_BUTTON'
    PICK = 'PICK'
    PLACE = 'PLACE'
    CLIMB_STAIRS = 'CLIMB_STAIRS'


# Serialized action-feature ABI. Append new skills; never reorder existing IDs.
GLOBAL_SKILL_ORDER = tuple(AgentSkill)
GLOBAL_SKILL_INDEX = MappingProxyType(
    {skill:index for index,skill in enumerate(GLOBAL_SKILL_ORDER)})
SKILL_BY_REQUEST_ARM = MappingProxyType({
    RequestArm.HOLD: AgentSkill.HOLD,
    RequestArm.KEEP: AgentSkill.GOTO,
    RequestArm.ASSIGN_FRONTIER: AgentSkill.GOTO,
    RequestArm.ASSIGN_STATIC: AgentSkill.GOTO,
    RequestArm.OPEN: AgentSkill.OPEN,
    RequestArm.CLOSE: AgentSkill.CLOSE,
    RequestArm.PRESS: AgentSkill.PRESS_BUTTON,
    RequestArm.PICK: AgentSkill.PICK,
    RequestArm.PLACE: AgentSkill.PLACE,
    RequestArm.TRAVERSE_STAIR: AgentSkill.CLIMB_STAIRS,
})

# Geometry comes from main's capability_table.yaml; RGB-D height comes from
# habitat_mas/agents/robots/c3_asset_registry.py. The current cameras are
# 128x96 at 90 degrees and 10 Hz in c3_dreamerv3_habitat_env.py.
ROBOT_PROFILES = MappingProxyType({
    'g1': MappingProxyType(dict(
        radius_m=.36, body_height_m=1.45, camera_height_m=1.294,
        continuous_capability=(.20,1.,1.,.8,1.3,0.),
        supports=frozenset(GLOBAL_SKILL_ORDER))),
    'go2': MappingProxyType(dict(
        radius_m=.38, body_height_m=.55, camera_height_m=.353,
        continuous_capability=(.20,1.,0.,1.2,0.,0.),
        supports=frozenset({AgentSkill.HOLD,AgentSkill.GOTO,
                            AgentSkill.CLIMB_STAIRS}))),
    'wheeled': MappingProxyType(dict(
        radius_m=.30, body_height_m=.60, camera_height_m=.155,
        continuous_capability=(.05,0.,0.,.6,0.,1.),
        supports=frozenset({AgentSkill.HOLD,AgentSkill.GOTO}))),
})


def skill_for_request_arm(arm):
    try:
        return SKILL_BY_REQUEST_ARM[RequestArm(arm)]
    except (KeyError, ValueError) as error:
        raise ValueError(f'no world-model skill mapping for request arm: {arm}') from error


def capability_mask(embodiment):
    try:
        supported = ROBOT_PROFILES[str(embodiment)]['supports']
    except KeyError as error:
        raise ValueError(f'unknown embodiment for skill mask: {embodiment}') from error
    return np.asarray([skill in supported for skill in GLOBAL_SKILL_ORDER], np.float32)


def skill_one_hot(arm):
    result = np.zeros(len(GLOBAL_SKILL_ORDER), np.float32)
    result[GLOBAL_SKILL_INDEX[skill_for_request_arm(arm)]] = 1.
    return result


def supports_request_arm(embodiment, arm):
    return bool(capability_mask(embodiment)[GLOBAL_SKILL_INDEX[skill_for_request_arm(arm)]])


def executor_skill_profile(embodiment):
    """Return legacy executor names consumed by the existing hard legality gate."""
    supported = ROBOT_PROFILES[str(embodiment)]['supports']
    return frozenset(name for arm,name in SKILL_NAME_BY_REQUEST_ARM.items()
                     if skill_for_request_arm(arm) in supported)
