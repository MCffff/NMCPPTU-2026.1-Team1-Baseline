"""Unit checks plus the two official CLI quick runs, isolated from project results."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.algorithms.yan_alg_3_2 import YanAlg32, solve_yan_3_2
from src.problems.base_vip import Problem
from src.utils.projections import Box


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return yaml.safe_load((ROOT / "configs/algorithms/yan_3_2.yaml").read_text())


@pytest.fixture
def problem():
    feasible = Mock(wraps=Box(np.array([-1.0]), np.array([1.0])))
    return Problem("identity", Mock(side_effect=lambda x: x.copy()), feasible,
                   np.array([0.8]), np.zeros(1))


def test_convergence_and_actual_call_counts(problem, config):
    result = solve_yan_3_2(problem, config)
    assert result.converged_to_tol and np.linalg.norm(result.x_final) <= config["tol"]
    assert problem.feasible.project.call_count == result.projection_calls == result.iterations
    assert problem.operator.call_count == result.operator_calls == 2 * result.iterations
    assert len(result.history) == result.iterations + 1
    assert result.final_violation == 0


def test_inertial_tseng_first_step(problem, config):
    result = YanAlg32(problem, config).solve(x0=[0.5], x1=[0.8], max_iter=1)
    rho = 1 / 25
    w = 0.8 + rho**1.1
    y = 0.7 * w
    z = y - 0.3 * (y - w)
    expected = rho * 0.125 * 0.8 + (1 - rho * 1.7) * z
    np.testing.assert_allclose(result.x_final, [expected], atol=1e-14, rtol=0)
    assert result.history[-1]["theta"] == 0.3
    assert result.history[-1]["residual"] == pytest.approx(abs(y - w))


def test_fixed_point_skips_second_operator(problem, config):
    config["stopping_criterion"] = "residual"
    result = solve_yan_3_2(problem, config, x0=[0.0])
    assert result.converged_to_tol
    assert result.iterations == result.operator_calls == result.projection_calls == 1
    assert problem.operator.call_count == problem.feasible.project.call_count == 1


@pytest.mark.parametrize("mode,expected", [
    ("adaptive_only", 0.07), ("linesearch_only", 0.02), ("combined", 0.02)])
def test_stepsize_branches(problem, config, mode, expected):
    solver = YanAlg32(problem, dict(config, step_size_mode=mode))
    assert solver._next_theta(0.3, 1.0, 10.0) == pytest.approx(expected)
    expected_zero = 0.3 if mode == "adaptive_only" else 0.2
    assert solver._next_theta(0.3, 1.0, 0.0) == expected_zero


@pytest.mark.parametrize("example,table,n,k,error,status", [
    ("4_4", "table3_ex44", 50, 642, 0.000997206432663234, "converged"),
    ("4_5", "table4_ex45", 20, 2000, 0.0015562757039724764, "max_iter"),
])
def test_official_quick(tmp_path, example, table, n, k, error, status):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    tables = tmp_path / "results/tables"
    tables.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-m", f"experiments.run_example_{example}",
                    "--algorithms", "yan_3_2", "--quick"], cwd=tmp_path, env=env,
                   check=True, capture_output=True, text=True)
    with (tables / f"{table}.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert int(row["dimension"]) == n and row["status"] == status
    assert int(row["iterations"]) == int(row["projection_calls"]) == k
    assert int(row["operator_calls"]) == 2 * k
    assert float(row["final_error"]) == pytest.approx(error, rel=1e-8, abs=1e-12)
    with (tables / f"history_yan_3_2_n{n}.csv").open() as stream:
        hist = list(csv.DictReader(stream))
    assert len(hist) == k + 1
    assert float(hist[1]["theta"]) == (0.3 if example == "4_4" else 0.1)
    assert float(hist[-1]["error_l2"]) == pytest.approx(error, rel=1e-8)
