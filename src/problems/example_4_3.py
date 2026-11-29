"""Dense box VI from Hai, Doan and Manh (2026), Example 4.3."""

from hashlib import sha256

import numpy as np

from src.problems.base_vip import Problem
from src.utils.projections import Box


def generate_matrix(n: int, seed: int) -> np.ndarray:
    if n < 2:
        raise ValueError("Example 4.3 requires n >= 2")
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal((n, n))
    random = rng.standard_normal((n, n))
    diagonal = rng.uniform(1, 3, n)
    matrix = normal @ normal.T
    matrix += (random - random.T) / 2
    matrix.flat[::n + 1] += diagonal
    matrix *= 10 / np.linalg.norm(matrix, ord=2)
    return matrix


def matrix_sha256(matrix: np.ndarray) -> str:
    """Match the research archive's shape-prefixed little-endian float64 hash."""
    digest = sha256(np.asarray([matrix.ndim, *matrix.shape], dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix, dtype="<f8").tobytes())
    return digest.hexdigest()


def example43(matrix: np.ndarray) -> Problem:
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("expected a square Example 4.3 matrix with n >= 2")
    if not np.isfinite(matrix).all():
        raise ValueError("Example 4.3 matrix has nonfinite entries")
    n = matrix.shape[0]
    x_star = np.full(n, 0.5)
    upper = np.ones(n)

    def operator(point):
        return matrix @ (point - x_star)

    return Problem("4.3", operator, Box(np.zeros(n), upper), upper.copy(), x_star)
