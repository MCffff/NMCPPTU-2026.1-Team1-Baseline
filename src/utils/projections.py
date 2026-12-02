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


def project_box(point, lower, upper) -> np.ndarray:
    return Box(lower=lower, upper=upper).project(point)


def project_simplex(point, scale: float = 1.0) -> np.ndarray:
    u = checked_vector(point)
    if scale <= 0.0:
        raise ValueError("scale must be positive")

    u_pos = np.maximum(u, 0.0)
    if float(np.sum(u_pos)) <= scale:
        return u_pos

    n = u.shape[0]
    sorted_u = np.sort(u)[::-1]
    cssv = np.cumsum(sorted_u) - scale
    ind = np.arange(1, n + 1)
    cond = sorted_u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[rho - 1] / float(rho)
    return np.maximum(u - theta, 0.0)


@dataclass(frozen=True)
class ScaledSimplex:

    dim: int
    scale: float

    def __post_init__(self):
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.dim,)

    def project(self, point) -> np.ndarray:
        return project_simplex(checked_vector(point, self.shape), scale=self.scale)

    def violation(self, point) -> float:
        x = checked_vector(point, self.shape)
        neg_violation = float(np.max(-x))
        sum_violation = float(np.sum(x) - self.scale)
        return max(0.0, neg_violation, sum_violation)


def project_halfspace(point, normal, anchor, eps: float = 1e-15) -> np.ndarray:
    v = checked_vector(point)
    a = checked_vector(normal, v.shape)
    y = checked_vector(anchor, v.shape)

    violation = float(np.dot(a, v - y))
    if violation <= 0.0:
        return v.copy()

    norm_sq = float(np.dot(a, a))
    if norm_sq <= eps:
        return v.copy()

    return v - (violation / norm_sq) * a


def P_Tk(point, w_k, y_k, G_wk, theta_k: float) -> np.ndarray:
    w = checked_vector(w_k)
    y = checked_vector(y_k, w.shape)
    gw = checked_vector(G_wk, w.shape)
    normal = w - float(theta_k) * gw - y
    return project_halfspace(point=point, normal=normal, anchor=y)