"""Data needed to solve a box-constrained variational inequality."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.utils.projections import Box


@dataclass(frozen=True)
class Problem:
    name: str
    operator: Callable[[np.ndarray], np.ndarray]
    feasible: Box
    x0: np.ndarray
    x_star: np.ndarray
