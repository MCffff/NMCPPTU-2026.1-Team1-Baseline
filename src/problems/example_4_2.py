"""Deterministic box VI from Hai, Doan and Manh (2026), Example 4.2."""

import numpy as np

from src.problems.base_vip import Problem
from src.utils.projections import Box


def example42(n: int) -> Problem:
    if n < 2:
        raise ValueError("Example 4.2 requires n >= 2")

    upper = np.linspace(0.18, 0.26, n, dtype=np.float64)
    diagonal = np.linspace(4.0, 4.5, n, dtype=np.float64)
    x_star = 0.35 * upper

    def operator(point):
        offset = point - x_star
        product = diagonal * offset
        product[:-1] += 0.18 * offset[1:]
        product[1:] += 0.18 * offset[:-1]
        return product

    return Problem("4.2", operator, Box(np.zeros_like(upper), upper), 0.85 * upper, x_star)
