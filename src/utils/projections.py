"""Euclidean projection onto a box."""

from dataclasses import dataclass

import numpy as np


def checked_vector(value, shape=None) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or not vector.size or (shape is not None and vector.shape != shape):
        raise ValueError("expected a nonempty one-dimensional vector of the specified shape")
    if not np.isfinite(vector).all():
        raise ValueError("vector has nonfinite entries")
    return vector


@dataclass(frozen=True)
class Box:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        lower = checked_vector(self.lower).copy()
        upper = checked_vector(self.upper, lower.shape).copy()
        if np.any(lower > upper):
            raise ValueError("lower bound exceeds upper bound")
        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def project(self, point) -> np.ndarray:
        return np.clip(checked_vector(point, self.lower.shape), self.lower, self.upper)

    def violation(self, point) -> float:
        point = checked_vector(point, self.lower.shape)
        return max(0.0, float(np.max(self.lower - point)), float(np.max(point - self.upper)))
