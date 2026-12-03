from pathlib import Path
import numpy as np
import yaml

from src.algorithms.yan_alg_3_1 import YanAlg31, solve_yan_3_1
from src.problems.base_vip import Problem
from src.utils.projections import Box, P_Tk, ScaledSimplex


def _example_4_1_operator(x: np.ndarray) -> np.ndarray:
    x1, x2 = x[0], x[1]
    term = x1 ** 2 + (x2 - 1.0) ** 2
    return np.array([
        term * (1.0 + x2),
        -(x1 ** 3) - x1 * ((x2 - 1.0) ** 2),
    ])


def test_yaml_template_schema() -> None:
    yaml_path = Path("configs/algorithms/yan_3_1.yaml")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    expected_keys = {
        "theta0",
        "tau",
        "l",
        "mu",
        "step_size_mode",
        "max_linesearch_steps",
        "use_inertia",
        "theta_inertial",
        "inertial_exponent",
        "gamma_F",
        "f_contraction",
        "F_type",
        "F_seed",
        "rho_a",
        "rho_b",
        "stopping_criterion",
        "tol",
        "max_iter",
    }
    assert expected_keys.issubset(data.keys())


def test_halfspace_projection_P_Tk() -> None:
    w_k = np.array([1.0, 2.0])
    y_k = np.array([0.5, 1.5])
    G_wk = np.array([0.2, -0.4])
    theta_k = 0.5
    v = np.array([3.0, 4.0])

    z_k = P_Tk(point=v, w_k=w_k, y_k=y_k, G_wk=G_wk, theta_k=theta_k)
    normal = w_k - theta_k * G_wk - y_k

    assert np.dot(normal, z_k - y_k) <= 1e-12


def test_scaled_simplex_projection() -> None:
    simplex = ScaledSimplex(dim=3, scale=3.0)
    proj = simplex.project(np.array([2.5, 2.0, -1.0]))
    assert simplex.violation(proj) <= 1e-12
    assert np.all(proj >= 0.0)
    assert np.sum(proj) <= 3.0 + 1e-12


def test_yan_alg_3_1_convergence() -> None:
    problem = Problem(
        name="Yan2025_Example4.1",
        operator=_example_4_1_operator,
        feasible=Box(lower=np.full(2, -10.0), upper=np.full(2, 10.0)),
        x0=np.array([-0.5, -0.5]),
        x_star=np.array([0.0, -1.0]),
    )

    config = {
        "theta0": 0.1,
        "tau": 0.2,
        "l": 0.7,
        "mu": 0.91,
        "gamma_F": 1.7,
        "f_contraction": 0.125,
        "F_type": "identity",
        "rho_a": 20.0,
        "rho_b": 5.0,
        "use_inertia": True,
        "theta_inertial": 0.6,
        "inertial_exponent": 1.1,
        "step_size_mode": "combined",
        "max_linesearch_steps": 50,
        "stopping_criterion": "error_l2",
        "tol": 1.0e-4,
        "max_iter": 3000,
    }

    result = solve_yan_3_1(problem=problem, config=config)

    assert result.converged_to_tol
    assert result.final_error <= 1e-4
    assert result.iterations == len(result.history) - 1
    assert result.operator_calls == 2 * result.iterations
    assert result.projection_calls == 2 * result.iterations
    assert result.final_violation <= 1e-12
    assert np.allclose(result.x_final, problem.x_star, atol=1e-4)