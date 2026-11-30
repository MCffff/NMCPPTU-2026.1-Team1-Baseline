import csv

import numpy as np
import pytest

from experiments.run_example_4_2 import main
from src.algorithms.base_solver import SolverResult
from src.algorithms.konnov_2001 import KonnovConfig, solve_konnov
from src.problems.base_vip import Problem
from src.problems.example_4_2 import example42
from src.utils.lmo_oracles import box_lmo
from src.utils.projections import Box


def scalar_problem(operator=lambda x: x - .5, start=1, solution=.5):
    return Problem("scalar", operator, Box([0], [1]), np.array([start]), np.array([solution]))


def test_box_lmo_uses_both_bounds_and_keeps_ties():
    box = Box([-1, 0, 1], [3, 4, 5])
    current = np.array([1., 2., 3.])
    np.testing.assert_array_equal(box_lmo(box, [2, -1, 0], current), [-1, 4, 3])
    np.testing.assert_array_equal(current, [1, 2, 3])


def test_one_step_uses_first_armijo_trial_and_corrects_from_current_point():
    points = []
    solution = np.array([.25, .25])

    def operator(point):
        points.append(point.copy())
        return (point - solution) * [1, 2]

    problem = Problem("diagonal", operator, Box([0, 0], [1, 1]), np.array([.875, .75]), solution)
    result = solve_konnov(problem, KonnovConfig(max_iter=1))
    assert isinstance(result, SolverResult)
    np.testing.assert_array_equal(points, [[.875, .75], [0, 0], [.4375, .375], [.65625, .5625]])
    p = -problem.x0
    products = ((np.array(points) - solution) * [1, 2]) @ p
    rhs = .5 * products[0]
    assert np.all(products[1:3] > rhs) and products[3] <= rhs
    expected = problem.x0 - (211 / 569) * np.array([.40625, .625])
    np.testing.assert_allclose(result.x_final, expected, rtol=0, atol=1e-15)
    assert result.x_final.dtype == np.float64 and result.final_violation == 0
    assert result.status == "max_iter" and result.iterations == 1
    assert (result.operator_calls, result.line_search_trials, result.lmo_calls, result.projection_calls) == (4, 3, 1, 1)


def test_armijo_accepts_equality_and_respects_backtracking_budget():
    accepted = solve_konnov(scalar_problem(), KonnovConfig(max_iter=1, max_backtracks=2))
    assert accepted.line_search_trials == 3 and accepted.iterations == 1
    np.testing.assert_array_equal(accepted.x_final, [.75])
    failed = solve_konnov(scalar_problem(), KonnovConfig(max_backtracks=1))
    assert failed.status == "line_search_failed" and failed.iterations == 0
    assert (failed.operator_calls, failed.line_search_trials, failed.projection_calls, failed.lmo_calls) == (3, 2, 0, 1)


def test_projection_prevents_an_infeasible_correction():
    result = solve_konnov(scalar_problem(lambda x: np.ones_like(x), start=.25, solution=0),
                          KonnovConfig(gamma=1.5))
    np.testing.assert_array_equal(result.x_final, [0])
    assert result.converged_to_tol and result.final_violation == 0
    assert result.iterations == result.projection_calls == result.lmo_calls == 1


@pytest.mark.parametrize("operator", [lambda x: np.zeros_like(x), lambda x: np.ones_like(x)])
def test_stationary_auxiliary_point_is_distinct_from_reference_tolerance(operator):
    result = solve_konnov(scalar_problem(operator, start=0))
    assert result.status == "stationary_aux" and not result.converged_to_tol
    assert (result.iterations, result.operator_calls, result.lmo_calls, result.projection_calls) == (0, 1, 1, 0)


def test_zero_operator_at_accepted_trial_retains_initial_and_terminal_errors():
    # The negative Armijo bound rounds to zero at the smallest subnormal.
    tiny = np.nextafter(0.0, 1.0)
    result = solve_konnov(scalar_problem(lambda x: np.where(x == 0, 0, tiny), solution=0))
    assert result.converged_to_tol and "zero operator" in result.stop_reason
    assert result.iterations == result.projection_calls == 0
    assert result.operator_calls == 2 and result.line_search_trials == 1
    np.testing.assert_array_equal(result.x_final, [0])
    assert [(row["iteration"], row["error_l2"]) for row in result.history] == [(0, 1.0), (0, 0.0)]


@pytest.mark.parametrize("operator", [lambda x: np.full_like(x, np.nan), lambda x: np.full_like(x, 1e-200)])
def test_nonfinite_operator_and_underflowed_denominator_stop_before_projection(operator):
    result = solve_konnov(scalar_problem(operator))
    assert result.status == "numerical_error"
    assert result.iterations == result.projection_calls == 0
    np.testing.assert_array_equal(result.x_final, [1])


def test_stops_if_search_direction_underflows_at_float_resolution():
    result = solve_konnov(scalar_problem(), KonnovConfig(theta_bar=1e-30))
    assert result.status == "numerical_stagnation"
    assert result.iterations == result.line_search_trials == 0
    assert result.operator_calls == result.lmo_calls == 1


def test_unchanged_projection_reports_stagnation_and_counts_the_correction():
    result = solve_konnov(scalar_problem(), KonnovConfig(gamma=1e-300, history_stride=50))
    assert result.status == "numerical_stagnation" and not result.converged_to_tol
    assert result.iterations == result.projection_calls == 1
    np.testing.assert_array_equal(result.x_final, [1])
    assert [row["iteration"] for row in result.history] == [0, 1]


def test_initial_tolerance_and_iteration_cap_require_no_operator_calls():
    def unexpected_operator(_):
        pytest.fail("unexpected operator evaluation")

    result = solve_konnov(scalar_problem(unexpected_operator, start=.5))
    assert result.iterations == 0 and result.converged_to_tol
    result = solve_konnov(scalar_problem(unexpected_operator), KonnovConfig(max_iter=0))
    assert result.iterations == 0 and result.status == "max_iter"


@pytest.mark.parametrize("params", [
    {"alpha": 0}, {"beta": 1}, {"theta_bar": np.nan}, {"gamma": 2}, {"tol": np.inf},
    {"max_iter": -1}, {"max_backtracks": 1.5}, {"history_stride": 0},
])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        KonnovConfig(**params)


@pytest.mark.parametrize("n, updates, error, calls", [
    (100, 33, 7.477358349422108e-7, 440),
    (200, 32, 8.012211864425157e-7, 424),
    (500, 36, 8.021611679435763e-7, 503),
    (1000, 36, 9.580251950492274e-7, 507),
])
def test_strict_example42_regression_with_sparse_history(n, updates, error, calls):
    result = solve_konnov(example42(n), KonnovConfig(history_stride=10))
    assert result.converged_to_tol and result.final_violation == 0
    assert result.iterations == result.projection_calls == result.lmo_calls == updates
    assert result.operator_calls == calls and result.line_search_trials == calls - updates
    assert result.final_error == pytest.approx(error, rel=2e-9, abs=0)
    assert [row["iteration"] for row in result.history] == [0, 10, 20, 30, updates]


def test_example42_runner_labels_calibration_and_keeps_eg_outputs_separate(tmp_path):
    assert main(["--method", "konnov", "--variant", "calibrated", "--output-dir", str(tmp_path)]) == 0
    table = tmp_path / "tables/konnov_example42_calibrated.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["iterations"]) for row in rows] == [12, 12, 12, 13]
    assert all(row["status"] == "converged" and row["variant"] == "calibrated" for row in rows)
    assert (tmp_path / "tables/konnov_example42_calibrated_history.csv").exists()
    assert not (tmp_path / "tables/eg_example42.csv").exists()


def test_example42_canonical_comparison_includes_both_konnov_histories(tmp_path):
    assert main(["--method", "konnov", "--output-dir", str(tmp_path)]) == 0
    with (tmp_path / "tables/konnov_example42.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (tmp_path / "tables/konnov_example42_history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    assert {row["algorithm"] for row in rows} == {"Konnov (2001)", "Konnov (calibrated)"}
    assert [int(row["iterations"]) for row in rows] == [33, 32, 36, 36, 12, 12, 12, 13]
    for row in rows:
        trace = [point for point in history
                 if (point["dimension"], point["variant"]) == (row["dimension"], row["variant"])]
        assert [int(point["iteration"]) for point in trace] == list(range(int(row["iterations"]) + 1))
        assert trace[-1]["error_l2"] == row["final_error"]
    assert {path.name for path in (tmp_path / "figures").glob("*.png")} == {
        "baselines_example42_n500_error_vs_iteration.png", "baselines_example42_n500_error_vs_time.png",
    }


def test_example43_plot_only_uses_natural_log_and_highlights_main_tolerance(tmp_path, monkeypatch):
    from math import log

    from matplotlib.axes import Axes

    from experiments import run_example_4_3

    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "konnov_example43_history.csv").write_text(
        "tolerance,iteration,error_l2,elapsed_wall_s\n"
        "1e-5,0,1.0,0.0\n1e-5,1,1e-5,2.0\n"
        "1e-6,0,1.0,0.0\n1e-6,2,1e-6,3.0\n",
        encoding="utf-8",
    )

    def unexpected_solve(*args, **kwargs):
        pytest.fail("plot-only must not run the solver")

    plots = {}
    original_plot = Axes.plot

    def record_plot(ax, x, y, **kwargs):
        key = kwargs["label"]
        plots.setdefault(key, []).append((list(x), list(y), ax.get_yscale()))
        return original_plot(ax, x, y, **kwargs)

    monkeypatch.setattr(run_example_4_3, "solve_konnov", unexpected_solve)
    monkeypatch.setattr(Axes, "plot", record_plot)
    assert run_example_4_3.main(["--plot-only", "--output-dir", str(tmp_path)]) == 0
    assert plots == {
        "Konnov, tol = 1e-06 (supplementary)": [
            ([0, 2], [0, log(1e-6)], "linear"),
            ([0, 3], [0, log(1e-6)], "linear"),
        ],
        "Konnov, tol = 1e-05 (main)": [
            ([0, 1], [0, log(1e-5)], "linear"),
            ([0, 2], [0, log(1e-5)], "linear"),
        ],
    }


def test_example42_benchmark_preserves_all_timings_and_plots_nearest_median_runs(tmp_path, monkeypatch):
    from statistics import median, quantiles

    from experiments import run_example_4_2 as runner

    monkeypatch.setattr(runner, "verify_benchmark_threads", lambda: None)
    assert runner.main(["--benchmark", "--output-dir", str(tmp_path)]) == 0
    tables = tmp_path / "tables"
    summaries = runner.read_csv(tables / "example42_benchmark.csv")
    samples = runner.read_csv(tables / "example42_benchmark_runs.csv")
    history = runner.read_csv(tables / "example42_benchmark_history.csv")
    assert len(summaries) == 12 and len(samples) == 120
    assert {row["dimension"] for row in history} == {"500"}

    for n in {"100", "200", "500", "1000"}:
        for run in map(str, range(1, 11)):
            round_samples = [row for row in samples if (row["dimension"], row["run"]) == (n, run)]
            assert {row["position"] for row in round_samples} == {"1", "2", "3"}
            assert len({row["algorithm"] for row in round_samples}) == 3
    for row in summaries:
        assert (row["warmups"], row["runs"]) == ("2", "10")
        n, algorithm = row["dimension"], row["algorithm"]
        runs = [run for run in samples if (run["dimension"], run["algorithm"]) == (n, algorithm)]
        assert len(runs) == 10 and {run["position"] for run in runs} == {"1", "2", "3"}
        times = [float(run["wall_time_s"]) for run in runs]
        midpoint = median(times)
        q1, _, q3 = quantiles(times, n=4, method="inclusive")
        assert float(row["median_wall_time_s"]) == midpoint
        assert (float(row["q1_wall_time_s"]), float(row["q3_wall_time_s"])) == (q1, q3)
        chosen = min(runs, key=lambda run: abs(float(run["wall_time_s"]) - midpoint))
        assert row["representative_run"] == chosen["run"]
        assert row["representative_wall_time_s"] == chosen["wall_time_s"]
        if n == "500":
            trace = [point for point in history if point["algorithm"] == algorithm]
            assert {point["run"] for point in trace} == {chosen["run"]}
            assert trace[-1]["elapsed_wall_s"] == row["representative_trace_end_s"]
            assert trace[-1]["error_l2"] == row["final_error"]

    assert {path.name for path in (tmp_path / "figures").glob("*.png")} == {
        "example42_benchmark_n500_error_vs_iteration.png", "example42_benchmark_n500_error_vs_time.png",
    }
