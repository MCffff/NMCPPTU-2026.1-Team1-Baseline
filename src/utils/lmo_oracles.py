"""Linear minimization over box constraints."""

import numpy as np

from src.utils.projections import Box, checked_vector


def box_lmo(box: Box, cost, current) -> np.ndarray:
    """Minimize cost @ z over the box, keeping current coordinates on ties."""
    cost = checked_vector(cost, box.lower.shape)
    current = checked_vector(current, box.lower.shape)
    return np.where(cost > 0, box.lower, np.where(cost < 0, box.upper, current))
