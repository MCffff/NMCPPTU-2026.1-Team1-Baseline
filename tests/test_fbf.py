"""Formula, oracle cost and stopping conditions for Tseng FBF."""
from unittest.mock import Mock

import numpy as np
import pytest

from src.algorithms import fbf
from src.algorithms.extragradient import EGConfig
from src.problems.base_vip import Problem
from src.utils.projections import Box


def test_correction_after_active_projection():
    # G(x)=2x+1, U=[0,1]. At x=1/4, alpha=1/4, the forward step clips to y=0.
    box = Mock(wraps=Box(np.zeros(1), np.ones(1)))
    operator = Mock(side_effect=lambda x: 2*x + 1)
    problem = Problem("boundary", operator, box, np.array([0.25]), np.zeros(1))
    result = fbf.solve(problem, EGConfig(alpha=0.25, max_iter=1))
    # The unprojected correction is 0 - (1/4)(1 - 3/2) = 1/8.
    np.testing.assert_allclose(result.x_final, [0.125])
    np.testing.assert_allclose(box.project.call_args.args[0], [-0.125])
    assert result.status == "max_iter"
    assert operator.call_count == result.operator_calls == 2
    assert box.project.call_count == result.projection_calls == 1


@pytest.mark.parametrize("start", [0.0, 1.0])
def test_convergence_and_actual_call_counts(start):
    box = Mock(wraps=Box(np.zeros(1), np.ones(1)))
    operator = Mock(side_effect=lambda x: x.copy())
    p = Problem("identity", operator, box, np.array([start]), np.zeros(1))
    result = fbf.solve(p, EGConfig(alpha=0.5, tol=1e-5, max_iter=100))
    assert result.status == "converged"
    assert result.final_error <= 1e-5
    assert (result.iterations == 0) == (start == 0)
    assert operator.call_count == result.operator_calls == 2 * result.iterations
    assert box.project.call_count == result.projection_calls == result.iterations
