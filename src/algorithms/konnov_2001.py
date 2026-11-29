"""Konnov (2001), Method 1.5, Eqs. (1.94)–(1.96), with T_k=0."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from time import perf_counter

import numpy as np

from src.algorithms.base_solver import SolverResult
from src.problems.base_vip import Problem
from src.utils.lmo_oracles import box_lmo
from src.utils.projections import checked_vector


@dataclass(frozen=True)
class KonnovConfig:
    alpha: float = 0.5
    beta: float = 0.5
    theta_bar: float = 1.0
    gamma: float = 1.0
    tol: float = 1e-6
    max_iter: int = 10000
    max_backtracks: int = 100
    history_stride: int = 1

    def __post_init__(self):
        if not 0 < self.alpha < 1 or not 0 < self.beta < 1:
            raise ValueError("alpha and beta must lie in (0, 1)")
        if not 0 < self.theta_bar <= 1 or not 0 < self.gamma < 2:
            raise ValueError("theta_bar must lie in (0, 1] and gamma in (0, 2)")
        if not isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive and finite")
        for name, lower in (("max_iter", 0), ("max_backtracks", 0), ("history_stride", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f"{name} must be an integer of at least {lower}")


def _error_at(point, solution):
    error = float(np.linalg.norm(point - solution))
    if not isfinite(error):
        raise ValueError("nonfinite error norm")
    return error


def solve_konnov(problem: Problem, config: KonnovConfig | None = None) -> SolverResult:
    """Count completed projection corrections, checking the absolute L2 error at every update."""
    config = config if config is not None else KonnovConfig()
    box = problem.feasible
    shape = box.lower.shape
    u = checked_vector(problem.x0, shape).copy()
    solution = checked_vector(problem.x_star, shape)
    if box.violation(u) > 1e-12 or box.violation(solution) > 1e-12:
        raise ValueError("initial point and reference solution must be feasible")

    operator_calls = projection_calls = lmo_calls = line_search_trials = 0

    def evaluate(point):
        nonlocal operator_calls
        operator_calls += 1
        return checked_vector(problem.operator(point), shape)

    started = perf_counter()
    iteration = 0
    error = _error_at(u, solution)
    history = [{"iteration": 0, "error_l2": error, "elapsed_wall_s": 0.0}]
    status, reason = "max_iter", "completed-update cap reached"
    terminal_trial = False
    with np.errstate(over="raise", invalid="raise"):
        while iteration < config.max_iter and error > config.tol:
            try:
                # (1.94) Linear minimization with T_k=0.
                gu = evaluate(u)
                lmo_calls += 1
                z = box_lmo(box, gu, u)
                p = z - u
                if not p.any():
                    status, reason = "stationary_aux", "LMO returned the current point"
                    break
                directional = float(gu @ p)
                if not isfinite(directional) or directional > 0:
                    raise ValueError("invalid LMO directional product")
                if directional == 0:
                    status, reason = "numerical_stagnation", "zero directional product with nonzero direction"
                    break

                # (1.95) Accept the first index satisfying Armijo.
                rhs = config.alpha * directional
                for m in range(config.max_backtracks + 1):
                    theta = config.theta_bar * config.beta ** m
                    v = u + theta * p
                    if np.array_equal(v, u):
                        status, reason = "numerical_stagnation", "backtracking trial rounded to the current point"
                        break
                    line_search_trials += 1
                    gv = evaluate(v)
                    lhs = float(gv @ p)
                    if not isfinite(lhs):
                        raise ValueError("nonfinite Armijo product")
                    if lhs <= rhs:
                        break
                else:
                    status, reason = "line_search_failed", "backtracking budget exhausted"
                    break
                if status == "numerical_stagnation":
                    break

                # (1.96) Correct from u using the cached G(v).
                if not gv.any():
                    error = _error_at(v, solution)
                    u = v
                    terminal_trial = True
                    status, reason = "solved_zero_operator", "accepted trial has exactly zero operator"
                    break
                numerator = float(gv @ (u - v))
                denominator = float(gv @ gv)
                if not isfinite(numerator) or not isfinite(denominator) or denominator <= 0:
                    raise ValueError("invalid correction numerator or denominator")
                sigma = numerator / denominator
                if not isfinite(sigma) or sigma < 0:
                    raise ValueError("invalid correction coefficient")
                w = u - config.gamma * sigma * gv
                projection_calls += 1
                updated = box.project(w)
                error = _error_at(updated, solution)
            except (FloatingPointError, ValueError) as exc:
                status, reason = "numerical_error", str(exc)
                break

            iteration += 1
            if np.array_equal(updated, u):
                status, reason = "numerical_stagnation", "projected correction left the iterate unchanged"
                break
            u = updated
            if iteration % config.history_stride == 0:
                history.append({"iteration": iteration, "error_l2": error, "elapsed_wall_s": perf_counter() - started})

    elapsed = perf_counter() - started
    if terminal_trial or history[-1]["iteration"] != iteration:
        history.append({"iteration": iteration, "error_l2": error, "elapsed_wall_s": elapsed})
    if error <= config.tol:
        if not terminal_trial:
            reason = "absolute L2 error reached tolerance"
        status = "converged"
    return SolverResult(u, status, reason, history, elapsed, operator_calls, projection_calls,
                        box.violation(u), lmo_calls=lmo_calls, line_search_trials=line_search_trials)
