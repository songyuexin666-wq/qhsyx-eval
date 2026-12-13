from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_c3_teacher_replay import (  # noqa: E402
    _parse_skill_minimums, _teacher_skill_rows)


def test_teacher_skill_rows_uses_executed_plan():
    rows, plans, robots, width = 4, 2, 3, 12
    candidates = np.zeros((rows, plans, robots, width), np.float32)
    candidates[..., 4] = 1.0
    candidates[0, 1, 0, 4] = 0.0
    candidates[0, 1, 0, 9] = 1.0
    candidates[1, 1, 0, 4] = 0.0
    candidates[1, 1, 0, 10] = 1.0
    candidates[2, 1, 0, 4] = 0.0
    candidates[2, 1, 0, 8] = 1.0
    candidates[2, 1, 0, 0] = 1.0
    candidates[2, 1, 0, 1] = 1.0
    graphnodes = np.zeros((rows, 4, 70), np.float32)
    graphnodes[2, 1, 58] = 1.0
    result = _teacher_skill_rows(dict(
        plan=np.asarray([1, 1, 1, 0], np.int32),
        candidatevalid=np.ones((rows, plans), np.float32),
        candidates=candidates.reshape(rows, -1),
        graphnodes=graphnodes.reshape(rows, -1)))
    assert result['PICK'] == 1
    assert result['PLACE'] == 1
    assert result['PRESS_BUTTON'] == 1
    assert result['SELECT'] == 1


def test_teacher_skill_minimum_parser_is_strict():
    assert _parse_skill_minimums(['PICK=8', 'place=9']) == {
        'PICK': 8, 'PLACE': 9}
    with pytest.raises(ValueError):
        _parse_skill_minimums(['UNKNOWN=1'])
    with pytest.raises(ValueError):
        _parse_skill_minimums(['PICK=0'])



def test_semantic_replay_import_is_explicitly_unsupported():
    import pytest
    from prepare_c3_teacher_replay import _teacher_skill_rows
    with pytest.raises(ValueError,match='semantic teacher Replay importer'):
        _teacher_skill_rows(dict(plan=np.zeros(2,np.int32),candidate_valid=np.ones((2,1),bool)))
