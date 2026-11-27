"""Classical Extragradient, Hai, Doan and Manh (2026), Eq. (1)."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from time import perf_counter

import numpy as np

from src.algorithms.base_solver import SolverResult
from src.problems.base_vip import Problem
from src.utils.projections import checked_vector


@dataclass(frozen=True)
class EGConfig:
    alpha: float = 0.18
    tol: float = 1e-6
    max_iter: int = 10000

    def __post_init__(self):
        if not isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive and finite")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")


def error_at(point, solution) -> float:
    error = float(np.linalg.norm(point - solution))
    if not isfinite(error):
        raise ValueError("nonfinite error norm")
    return error


def solve_eg(problem: Problem, config: EGConfig | None = None) -> SolverResult:
    """Solve using absolute L2 error and count each attempted operator and projection call."""
    config = config if config is not None else EGConfig()
    box = problem.feasible
    shape = box.lower.shape
    x = checked_vector(problem.x0, shape).copy()
    solution = checked_vector(problem.x_star, shape)
    if box.violation(x) > 1e-12 or box.violation(solution) > 1e-12:
        raise ValueError("initial point and reference solution must be feasible")

    operator_calls = projection_calls = 0

    def evaluate(point):
        nonlocal operator_calls
        operator_calls += 1
        return checked_vector(problem.operator(point), shape)

    def project(point):
        nonlocal projection_calls
        projection_calls += 1
        return box.project(point)

    started = perf_counter()
    error = error_at(x, solution)
    history = [{"iteration": 0, "error_l2": error, "elapsed_wall_s": 0.0}]
    status, reason = "max_iter", "completed-update cap reached"
    with np.errstate(over="raise", invalid="raise"):
        for k in range(1, config.max_iter + 1):
            if error <= config.tol:
                break
            try:
                y = project(x - config.alpha * evaluate(x))
                updated = project(x - config.alpha * evaluate(y))
                error = error_at(updated, solution)
            except (FloatingPointError, ValueError) as exc:
                status, reason = "numerical_error", str(exc)
                break
            x = updated
            history.append({"iteration": k, "error_l2": error, "elapsed_wall_s": perf_counter() - started})
    if error <= config.tol:
        status, reason = "converged", "absolute L2 error reached tolerance"
    elapsed = perf_counter() - started
    return SolverResult(x, status, reason, history, elapsed, operator_calls, projection_calls, box.violation(x))
