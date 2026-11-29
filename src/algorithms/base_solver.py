"""Result contract for solvers that record a convergence history."""

from dataclasses import dataclass

import numpy as np


@dataclass
class SolverResult:
    x_final: np.ndarray
    status: str
    stop_reason: str
    history: list[dict[str, int | float]]
    elapsed_wall_s: float
    operator_calls: int
    projection_calls: int
    final_violation: float
    lmo_calls: int = 0
    line_search_trials: int = 0

    @property
    def iterations(self) -> int:
        """Completed updates, even when only some updates are recorded."""
        return int(self.history[-1]["iteration"]) if self.history else -1

    @property
    def final_error(self) -> float:
        return float(self.history[-1]["error_l2"])

    @property
    def converged_to_tol(self) -> bool:
        return self.status == "converged"
