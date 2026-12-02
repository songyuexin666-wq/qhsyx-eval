from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_c3_teacher import (  # noqa: E402
    _default_skill_requirements,
    _new_skill_stats,
    _parse_skill_requirements,
    _requirements_met,
    _serializable_skill_stats,
    _update_skill_stats,
)


def test_skill_stats_separate_success_and_failure_reasons():
    stats = _new_skill_stats()
    _update_skill_stats(stats, [
        {'skill': 'PICK', 'status': 'failed', 'effect': '',
         'failure_reason': 'physical_interaction_route_body_clearance'},
        {'skill': 'PICK', 'status': 'completed', 'effect': 'object_grasped'},
    ])
    result = _serializable_skill_stats(stats)
    assert result['PICK']['attempts'] == 2
    assert result['PICK']['successes'] == 1
    assert result['PICK']['success_rate'] == .5
    assert result['PICK']['failure_reasons'] == {
        'physical_interaction_route_body_clearance': 1}


def test_skill_quota_is_strict_and_category_defaults_prioritize_interaction():
    assert _parse_skill_requirements(['pick=3', 'PLACE=2']) == {
        'PICK': 3, 'PLACE': 2}
    with pytest.raises(ValueError):
        _parse_skill_requirements(['GOTO=0'])
    stats = _new_skill_stats()
    stats['PICK']['successes'] = 3
    stats['PLACE']['successes'] = 2
    assert _requirements_met(stats, {'PICK': 3, 'PLACE': 2})
    assert _default_skill_requirements('interactive_objects_cups') == {
        'PICK': 4, 'PLACE': 4}
