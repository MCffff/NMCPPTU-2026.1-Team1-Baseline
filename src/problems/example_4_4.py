"""Example 4.4"""

from dataclasses import dataclass
import numpy as np

from src.problems.base_vip import Problem
from src.utils.projections import Box


@dataclass(frozen=True)
class Example44Data:

    problem: Problem
    matrix_M: np.ndarray
    lipschitz_estimate: float


def build_example_4_4_data(
    n: int = 1000,
    seed: int = 42,
    box_lower: float = -0.5,
    box_upper: float = 0.5,
    skew_norm: float = 5.0,
    diag_shift: float = 0.1,
    x0_value: float = 0.5,
    x_star_value: float = 0.0,
) -> Example44Data:
    if n <= 0:
        raise ValueError("Số chiều n phải dương.")

    rng = np.random.default_rng(seed)
    K = rng.normal(loc=0.0, scale=1.0 / np.sqrt(n), size=(n, n))
    S_raw = 0.5 * (K - K.T)
    s_raw_norm = float(np.linalg.norm(S_raw, ord=2))
    if s_raw_norm <= 1e-15:
        raise RuntimeError("Ma trận phản đối xứng S suy biến; hãy đổi seed.")

    S = (skew_norm / s_raw_norm) * S_raw
    M = S + diag_shift * np.eye(n, dtype=np.float64)
    lipschitz_est = float(np.linalg.norm(M, ord=2))

    def operator(u: np.ndarray) -> np.ndarray:
        vec = np.asarray(u, dtype=np.float64)
        denom = 1.0 + float(np.dot(vec, vec))
        return (M @ vec) / denom

    feasible = Box(
        lower=np.full(n, box_lower, dtype=np.float64),
        upper=np.full(n, box_upper, dtype=np.float64),
    )
    x0 = np.full(n, x0_value, dtype=np.float64)
    x_star = np.full(n, x_star_value, dtype=np.float64)

    problem = Problem(
        name=f"Example_4_4_n{n}",
        operator=operator,
        feasible=feasible,
        x0=x0,
        x_star=x_star,
    )
    return Example44Data(problem=problem, matrix_M=M, lipschitz_estimate=lipschitz_est)


def build_example_4_4(
    n: int = 1000,
    seed: int = 42,
    box_lower: float = -0.5,
    box_upper: float = 0.5,
    skew_norm: float = 5.0,
    diag_shift: float = 0.1,
    x0_value: float = 0.5,
    x_star_value: float = 0.0,
) -> Problem:
    return build_example_4_4_data(
        n=n,
        seed=seed,
        box_lower=box_lower,
        box_upper=box_upper,
        skew_norm=skew_norm,
        diag_shift=diag_shift,
        x0_value=x0_value,
        x_star_value=x_star_value,
    ).problem