import time

import numpy as np

from src.algorithms.base_solver import SolverResult
from src.utils.projections import checked_vector


def norm(vector):
    value = float(np.linalg.norm(vector))
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite Euclidean norm")
    return value


class Trace:
    def __init__(self, problem, observe):
        self.start = time.perf_counter()
        self.problem = problem
        self.shape = np.shape(problem.x0)
        self.x = checked_vector(problem.x0, self.shape).copy()
        self.star = checked_vector(problem.x_star, self.shape)
        self.observe = observe
        self.history = []
        self.operator_calls = 0
        self.projection_calls = 0

    def operator(self, x):
        checked_vector(x, self.shape)
        self.operator_calls += 1
        return checked_vector(self.problem.operator(x), self.shape)

    def project(self, x):
        checked_vector(x, self.shape)
        self.projection_calls += 1
        return checked_vector(self.problem.feasible.project(x), self.shape)

    def record(self, k, x):
        x = checked_vector(x, self.shape)
        error = norm(x - self.star)
        self.x = x
        self.history.append(dict(iteration=k, error_l2=error,
                                 elapsed_wall_s=time.perf_counter() - self.start))
        if self.observe is not None:
            self.observe(k)
        return error

    def finish(self, status, reason):
        return SolverResult(x_final=self.x, status=status, stop_reason=reason,
                            history=self.history, elapsed_wall_s=time.perf_counter()-self.start,
                            operator_calls=self.operator_calls, projection_calls=self.projection_calls,
                            final_violation=self.problem.feasible.violation(self.x))