import json
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def test_skill_summary_has_all_skills_and_merges_press(tmp_path):
    path = tmp_path / 'skill_receipts.jsonl'
    path.write_text('\n'.join([
        json.dumps({'receipts': {
            'g1': {'skill': 'PRESS', 'status': 'completed', 'effect': 'pressed'},
            'go2': {'skill': 'GOTO', 'status': 'failed', 'effect': '',
                    'failure_reason': 'blocked'},
        }}),
        json.dumps({'receipts': {
            'g1': {'skill': 'PLACE', 'status': 'failed', 'effect': '',
                    'failure_reason': 'body_clearance'},
        }}),
    ]) + '\n')

    from monitor_c3_training import skill_summary

    result = skill_summary([path])
    assert result['PRESS_BUTTON']['successes'] == 1
    assert result['PRESS_BUTTON']['trials'] == 1
    assert result['GOTO']['failures'] == 1
    assert result['PLACE']['failure_reasons'] == {'body_clearance': 1}
    assert result['PICK']['observed'] is False
