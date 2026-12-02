from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_c3_teacher_bc_gradients import gradient_statistics


def test_gradient_statistics_reports_alignment_and_margin_threshold():
    rl = {'w': np.asarray([3., 4.])}
    bc = {'w': np.asarray([-4., 3.])}
    margin = {'w': np.asarray([1., 0.])}
    result = gradient_statistics(rl, bc, margin, scale=0.5)
    assert result['rl_norm'] == 5
    assert result['bc_norm_unscaled'] == 5
    assert result['bc_to_rl_ratio'] == 0.5
    assert result['gradient_cosine'] == 0
    assert result['rl_teacher_margin_delta'] == -3
    assert result['bc_teacher_margin_delta_unit'] == 4
    assert result['teacher_margin_neutral_scale'] == pytest.approx(0.75)
    assert result['combined_teacher_margin_delta'] == -1


def test_gradient_statistics_rejects_mismatched_trees():
    with pytest.raises(ValueError, match='same nonempty keys'):
        gradient_statistics({'a': np.ones(1)}, {'b': np.ones(1)},
                            {'a': np.ones(1)}, 0.1)
