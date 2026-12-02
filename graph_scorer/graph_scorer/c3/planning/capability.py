from __future__ import annotations
from typing import Tuple
from .contracts import (
    SKILL_NAME_BY_REQUEST_ARM,
    RobotCapability,
    SpatialBindingV3,
)

def check_capability(robot: RobotCapability, binding: SpatialBindingV3) -> Tuple[bool, str]:
    if not robot.alive:
        return False, "robot_not_alive"
    if binding.required_role not in robot.roles:
        return False, "missing_required_role"
    if binding.requires_open_vocab and not robot.supports_open_vocab_instance:
        return False, "open_vocab_capability_unavailable"
    if binding.requires_dual_arm_grasp and not robot.supports_dual_arm_grasp:
        return False, "dual_arm_grasp_capability_unavailable"
    if binding.min_manip_reach > robot.manip_reach:
        return False, "manip_reach_insufficient"
    required_skill = SKILL_NAME_BY_REQUEST_ARM.get(binding.request_arm)
    if required_skill is not None and required_skill not in robot.skill_profile:
        return False, "skill_profile_missing:%s" % required_skill
    if binding.request_arm.value == "TRAVERSE_STAIR":
        portal = binding.stair_portal
        if portal is None:
            return False, "stair_portal_spec_missing"
        if robot.embodiment == "wheeled":
            return False, "wheeled_stair_traversal_forbidden"
        if robot.embodiment not in portal.traversal_verified_by_embodiment:
            return False, "stair_traversal_not_verified_for_embodiment"
        if (
            len(robot.continuous_capability) < 1
            or float(robot.continuous_capability[0]) < float(portal.riser_height_m)
        ):
            return False, "declared_climb_capability_insufficient"
    return True, "ok"
