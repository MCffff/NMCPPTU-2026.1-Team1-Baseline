from dataclasses import dataclass

import numpy as np

from src.algorithms._tracking import Trace


@dataclass(frozen=True)
class FBFConfig:
    alpha: float = 0.5
    tol: float = 1e-6
    max_iter: int = 10000

    def __post_init__(self):
        if not np.isfinite([self.alpha, self.tol]).all() or self.alpha <= 0 or self.tol <= 0:
            raise ValueError("alpha and tol must be finite and positive")
        if not isinstance(self.max_iter, int) or self.max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")


def _solve_two_forward(problem, config, observe, *, second_projection):
    trace = Trace(problem, observe)
    try:
        with np.errstate(over="raise", invalid="raise"):
            if trace.record(0, trace.x) <= config.tol:
                return trace.finish("converged", "error_l2")
            for k in range(1, config.max_iter + 1):
                x = trace.x
                ax = trace.operator(x)
                y = trace.project(x - config.alpha * ax)
                ay = trace.operator(y)
                if second_projection:
                    candidate = trace.project(x - config.alpha * ay)
                else:
                    candidate = y - config.alpha * (ay - ax)
                if trace.record(k, candidate) <= config.tol:
                    return trace.finish("converged", "error_l2")
    except (FloatingPointError, OverflowError) as exc:
        return trace.finish("numerical_error", str(exc))
    return trace.finish("max_iter", "iteration_limit")


def solve(problem, config=FBFConfig(), *, observe=None):
    return _solve_two_forward(problem, config, observe, second_projection=False)