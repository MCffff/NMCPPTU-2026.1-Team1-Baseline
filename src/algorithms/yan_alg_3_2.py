"""Yan et al. (2025), Algorithm 3.2, pp. 10–11."""
from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np

from src.algorithms.base_solver import SolverResult
from src.algorithms.yan_alg_3_1 import YanAlg31
from src.problems.base_vip import Problem
from src.utils.projections import checked_vector


class YanAlg32(YanAlg31):
    """Share Yan 3.1's configuration and viscosity operators, including affine F."""

    def __init__(self, problem: Problem, config: dict[str, Any]):
        super().__init__(problem, config)
        if not all(map(isfinite, (self.theta0, self.tau, self.rho_a, self.rho_b,
                                  self.theta_inertial, self.inertial_exponent))):
            raise ValueError("Nonfinite Yan parameters")
        if self.rho_a <= 0 or self.rho_a + self.rho_b <= 1:
            raise ValueError("Require rho_k in (0,1) decreasing to zero")
        if self.theta_inertial < 0 or self.inertial_exponent <= 1:
            raise ValueError("Require nonnegative inertia and exponent > 1")
        self.max_linesearch_steps = config.get("max_linesearch_steps", 50)
        if not isinstance(self.max_linesearch_steps, Integral) or self.max_linesearch_steps < 0:
            raise ValueError("max_linesearch_steps must be a nonnegative integer")

    def _next_theta(self, theta, displacement, operator_difference):
        bound = self.mu * displacement
        adaptive = theta if operator_difference == 0 else min(theta, bound / operator_difference)
        if self.step_size_mode == "adaptive_only":
            return adaptive
        grid = self.tau
        for m in range(self.max_linesearch_steps + 1):
            if grid * operator_difference <= bound:
                if self.step_size_mode == "linesearch_only":
                    return min(theta, grid)
                return min(adaptive, grid)
            grid *= self.l
        raise ArithmeticError("No admissible grid step within max_linesearch_steps")

    def solve(self, x0=None, x1=None, tol=None, max_iter=None) -> SolverResult:
        started = perf_counter()
        tol = self.tol if tol is None else float(tol)
        limit = self.config["max_iter"] if max_iter is None else max_iter
        if not isfinite(tol) or tol <= 0 or not isinstance(limit, Integral) or limit < 0:
            raise ValueError("Require positive finite tol and nonnegative integer max_iter")
        problem = self.problem
        if problem.x_star is None and self.stopping_criterion == "error_l2":
            raise ValueError("error_l2 requires x_star")
        prev = checked_vector(problem.x0 if x0 is None else x0, self.shape).copy()
        x = prev.copy() if x1 is None else checked_vector(x1, self.shape).copy()
        if max(problem.feasible.violation(p) for p in (prev, x)) > 1e-12:
            raise ValueError("Yan 3.2 requires feasible starting points x0 and x1")
        theta = self.theta0
        calls = projections = 0
        error = self._compute_error_l2(x)
        # The initialization has no projection residual. One actual projection per iteration.
        history = [dict(iteration=0, error_l2=error, residual=float("nan"),
                        theta=theta, elapsed_wall_s=0.0)]
        status, reason = "max_iter", "iteration limit"
        if self.stopping_criterion == "error_l2" and error <= tol:
            status, reason = "converged", "initial error_l2"
        else:
            for k in range(1, limit + 1):
                rho = self._rho_k(k)
                delta = x - prev
                distance = float(np.linalg.norm(delta))
                t = 0.0
                if self.use_inertia and distance > 0:
                    t = min(self.theta_inertial, rho ** self.inertial_exponent / distance)
                w = x + t * delta
                gw = checked_vector(problem.operator(w), self.shape)
                calls += 1
                y = checked_vector(problem.feasible.project(w - theta * gw), self.shape)
                projections += 1
                residual = float(np.linalg.norm(y - w))
                used_theta = theta
                if residual <= 1e-15:
                    x = y
                    status, reason = "converged", "projected fixed point"
                else:
                    difference = checked_vector(problem.operator(y), self.shape) - gw
                    calls += 1
                    z = y - theta * difference
                    candidate = z + rho * (self._f(x) - self.gamma * self._F(z))
                    if not np.isfinite(candidate).all():
                        status, reason = "diverged", "nonfinite viscosity iterate"
                    else:
                        prev, x = x, candidate
                        try:
                            theta = self._next_theta(theta, residual, float(np.linalg.norm(difference)))
                        except ArithmeticError as exc:
                            status, reason = "linesearch_failed", str(exc)
                error = self._compute_error_l2(x)
                history.append(dict(iteration=k, error_l2=error, residual=residual,
                                    theta=float(used_theta), elapsed_wall_s=perf_counter() - started))
                if status != "max_iter":
                    break
                metric = error if self.stopping_criterion == "error_l2" else residual
                if metric <= tol:
                    status, reason = "converged", self.stopping_criterion
                    break
        return SolverResult(x_final=x, status=status, stop_reason=reason, history=history,
                            elapsed_wall_s=perf_counter() - started, operator_calls=calls,
                            projection_calls=projections, final_violation=problem.feasible.violation(x))


def solve_yan_3_2(problem: Problem, config: dict[str, Any], x0=None, x1=None,
                  tol=None, max_iter=None) -> SolverResult:
    return YanAlg32(problem, config).solve(x0, x1, tol, max_iter)
