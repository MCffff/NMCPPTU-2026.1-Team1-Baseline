from dataclasses import dataclass

import numpy as np

from src.algorithms._tracking import Trace, norm
from src.utils.projections import checked_vector


@dataclass(frozen=True)
class YanConfig:
    # Settings of the independent benchmark; gamma assumes F = identity.
    theta0: float = 0.3
    tau: float = 0.2
    ell: float = 0.1
    mu: float = 0.7
    gamma: float = 1.7
    inertia_cap: float = 0.6
    inertia_power: float = 1.1
    rho_slope: float = 20.0
    rho_offset: float = 5.0
    f_scale: float = 0.125
    tol: float = 1e-6
    max_iter: int = 10000

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Parameters must be finite")
        if min(self.theta0, self.tau, self.gamma, self.rho_slope, self.tol) <= 0:
            raise ValueError("Positive scale required")
        if not (0 < self.ell < 1 and 0 < self.mu < 1):
            raise ValueError("ell and mu must belong to (0,1)")
        if self.inertia_cap < 0 or self.inertia_power <= 1:
            raise ValueError("Require nonnegative inertia cap and power > 1")
        if self.rho_slope + self.rho_offset <= 1 or abs(self.f_scale) >= 1:
            raise ValueError("Invalid viscosity schedule or contraction")
        if not isinstance(self.max_iter, int) or self.max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")


def inertia_weight(displacement_norm, rho, cap, power):
    if displacement_norm == 0:
        return cap
    return min(cap, rho**power / displacement_norm)


def update_stepsize(theta, tau, ell, numerator, denominator):
    """Shared update. Yan 3.2 uses mu*||w-y|| and ||Aw-Ay||.
    Yan 3.1 uses mu*(||w-y||²+||z-y||²) and 2<Aw-Ay,z-y>.
    The grid inequality is candidate*denominator <= numerator.
    """
    if not (np.isfinite([theta, tau, ell, numerator, denominator]).all()
            and theta > 0 and tau > 0 and 0 < ell < 1 and numerator >= 0):
        raise ValueError("Invalid line-search input")
    if denominator <= 0:
        return min(theta, tau)
    if numerator == 0:
        raise FloatingPointError("No positive admissible step")
    first = min(theta, numerator / denominator)
    grid = tau
    while grid * denominator > numerator:
        smaller = grid * ell
        if not 0 < smaller < grid:
            raise FloatingPointError("Geometric line search stalled")
        grid = smaller
    return min(first, grid)


def solve(problem, config=YanConfig(), *, x1=None, viscosity_f=None,
          viscosity_F=None, observe=None):
    trace = Trace(problem, observe)
    previous = trace.x
    x = previous if x1 is None else checked_vector(x1, trace.shape).copy()
    if any(problem.feasible.violation(p) > 0 for p in (previous, x)):
        raise ValueError("Yan requires feasible x0 and x1")
    theta = config.theta0
    try:
        with np.errstate(over="raise", invalid="raise"):
            if trace.record(0, x) <= config.tol:
                return trace.finish("converged", "error_l2")
            for k in range(1, config.max_iter + 1):
                rho = 1 / (config.rho_slope * k + config.rho_offset)
                delta = x - previous
                t = inertia_weight(norm(delta), rho, config.inertia_cap, config.inertia_power)
                w = x + t * delta
                aw = trace.operator(w)
                y = trace.project(w - theta * aw)
                if np.array_equal(y, w):
                    trace.record(k, y)
                    return trace.finish("converged", "projected_fixed_point")
                diff = trace.operator(y) - aw
                z = y - theta * diff
                fx = config.f_scale * x if viscosity_f is None else viscosity_f(x)
                Fz = z if viscosity_F is None else viscosity_F(z)
                candidate = z + rho * (checked_vector(fx, trace.shape)
                                       - config.gamma * checked_vector(Fz, trace.shape))
                theta = update_stepsize(theta, config.tau, config.ell,
                                        config.mu * norm(y - w), norm(diff))
                previous, x = x, candidate
                if trace.record(k, x) <= config.tol:
                    return trace.finish("converged", "error_l2")
    except (FloatingPointError, OverflowError) as exc:
        return trace.finish("numerical_error", str(exc))
    return trace.finish("max_iter", "iteration_limit")