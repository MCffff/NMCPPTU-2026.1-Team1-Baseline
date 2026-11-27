import csv
from dataclasses import replace

import numpy as np
import pytest

from experiments.run_example_4_2 import main
from src.algorithms.base_solver import SolverResult
from src.algorithms.extragradient import EGConfig, solve_eg
from src.problems.base_vip import Problem
from src.problems.example_4_2 import example42
from src.utils.projections import Box


def scalar_problem(operator=lambda x: x - .3, start=.9, solution=.3):
    return Problem("scalar", operator, Box([0], [1]), np.array([start]), np.array([solution]))


def test_one_step_uses_original_iterate_for_corrector():
    evaluations = []

    def operator(x):
        evaluations.append(x.copy())
        return x - .3

    problem = scalar_problem(operator)
    result = solve_eg(problem, EGConfig(max_iter=1))
    assert isinstance(result, SolverResult)
    np.testing.assert_allclose(evaluations, [[.9], [.792]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.x_final, [.81144], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(problem.x0, [.9])
    assert result.x_final.dtype == np.float64
    assert result.status == "max_iter" and result.iterations == 1
    assert result.operator_calls == result.projection_calls == 2


@pytest.mark.parametrize("start, tol", [(.25, 1e-6), (.375, .125)])
def test_initial_point_at_or_within_tolerance(start, tol):
    def unexpected_operator(_):
        pytest.fail("the initial point already meets the tolerance")

    result = solve_eg(scalar_problem(unexpected_operator, start=start, solution=.25), EGConfig(tol=tol))
    assert result.converged_to_tol and result.iterations == 0
    assert result.operator_calls == result.projection_calls == 0
    assert result.history[0]["elapsed_wall_s"] == 0


def test_zero_iteration_cap():
    result = solve_eg(scalar_problem(), EGConfig(max_iter=0))
    assert result.status == "max_iter" and result.iterations == 0
    assert result.operator_calls == result.projection_calls == 0
    np.testing.assert_array_equal(result.x_final, [.9])


def test_projection_keeps_predictor_and_corrector_feasible():
    inputs = []

    def operator(point):
        inputs.append(point.copy())
        return np.ones_like(point)

    result = solve_eg(scalar_problem(operator, start=.125, solution=0), EGConfig(max_iter=1))
    np.testing.assert_array_equal(inputs, [[.125], [0]])
    np.testing.assert_array_equal(result.x_final, [0])
    assert result.converged_to_tol and result.final_violation == 0
    assert result.operator_calls == result.projection_calls == 2


def test_failed_corrector_counts_attempted_operations():
    problem = scalar_problem(lambda point: np.where(point > .85, .6, np.nan))
    result = solve_eg(problem)
    assert result.status == "numerical_error" and result.iterations == 0
    assert result.operator_calls == 2 and result.projection_calls == 1
    np.testing.assert_array_equal(result.x_final, problem.x0)


@pytest.mark.parametrize("output", [[np.nan], [[1.0]], [1.0, 2.0]])
def test_failed_predictor_counts_only_operator_call(output):
    result = solve_eg(scalar_problem(lambda _: output))
    assert result.status == "numerical_error" and result.iterations == 0
    assert result.operator_calls == 1 and result.projection_calls == 0


@pytest.mark.parametrize("params", [
    {"alpha": 0}, {"alpha": np.inf}, {"tol": 0}, {"tol": np.nan}, {"max_iter": -1}, {"max_iter": 1.5},
])
def test_invalid_configuration(params):
    with pytest.raises(ValueError):
        EGConfig(**params)


def test_rejects_infeasible_initial_point():
    with pytest.raises(ValueError, match="initial point"):
        solve_eg(scalar_problem(start=1.1))


def test_rejects_wrong_initial_shape():
    with pytest.raises(ValueError, match="one-dimensional"):
        solve_eg(replace(scalar_problem(), x0=np.ones((1, 1))))


def test_box_projection_clips_both_bounds_without_mutating_input():
    box = Box([0, 0, 0], [1, 1, 1])
    point = np.array([-2.0, .3, 4.0])
    projected = box.project(point)
    np.testing.assert_array_equal(projected, [0, .3, 1])
    np.testing.assert_array_equal(box.project(projected), projected)
    np.testing.assert_array_equal(point, [-2, .3, 4])
    assert box.violation(point) == 3 and box.violation(projected) == 0


def test_example42_operator_matches_dense_published_matrix():
    problem = example42(3)
    upper = np.array([.18, .22, .26])
    matrix = np.array([[4, .18, 0], [.18, 4.25, .18], [0, .18, 4.5]])
    point = np.array([.05, .07, .15])
    np.testing.assert_allclose(problem.feasible.lower, np.zeros(3))
    np.testing.assert_allclose(problem.feasible.upper, upper)
    np.testing.assert_allclose(problem.x0, .85 * upper)
    np.testing.assert_allclose(problem.x_star, .35 * upper)
    np.testing.assert_allclose(problem.operator(point), matrix @ (point - problem.x_star))
    np.testing.assert_array_equal(problem.operator(problem.x_star), np.zeros(3))
    with pytest.raises(ValueError, match="n >= 2"):
        example42(1)


@pytest.mark.parametrize("n, iterations, error", [
    (100, 108, 9.9051e-7), (200, 112, 9.2613e-7), (500, 116, 9.4741e-7), (1000, 119, 9.4976e-7),
])
def test_reproduces_table1(n, iterations, error):
    result = solve_eg(example42(n))
    assert result.status == "converged" and result.final_violation == 0
    assert result.iterations == iterations and f"{result.final_error:.4e}" == f"{error:.4e}"
    assert result.operator_calls == result.projection_calls == 2 * iterations
    assert result.history[-2]["error_l2"] > 1e-6 >= result.history[-1]["error_l2"]


def test_canonical_runner_exports_compact_results(tmp_path):
    assert main(["--output-dir", str(tmp_path)]) == 0
    with (tmp_path / "tables/eg_example42.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (tmp_path / "tables/eg_example42_history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    assert [int(row["dimension"]) for row in rows] == [100, 200, 500, 1000]
    assert all(row["iterations"] == row["paper_iterations"] for row in rows)
    assert len(history) == sum(int(row["iterations"]) + 1 for row in rows)
    assert {path.name for path in (tmp_path / "figures").glob("*.png")} == {
        "eg_example42_error_vs_iteration.png", "eg_example42_error_vs_time.png",
    }
