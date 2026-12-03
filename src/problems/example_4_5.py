"""Example 4.5"""

from dataclasses import dataclass
import numpy as np

from src.problems.base_vip import Problem
from src.utils.projections import ScaledSimplex


@dataclass(frozen=True)
class Example45Data:

    problem: Problem
    matrix_M: np.ndarray
    vector_q: np.ndarray
    lipschitz_estimate: float


def build_example_4_5_data(
    n: int = 100,
    simplex_scale_factor: float = 1.0,
    s_diag_start: float = 3.0,
    s_diag_end: float = 1.0,
    a_offdiag: float = 8.0,
    x_star_value: float = 0.45,
    x0_first_coeff: float = 0.95,
    x0_second_coeff: float = 0.02,
) -> Example45Data:
    if n < 2:
        raise ValueError("Example 4.5 yêu cầu số chiều n >= 2.")

    diag_entries = np.linspace(s_diag_start, s_diag_end, n, dtype=np.float64)
    S = np.diag(diag_entries)

    A = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n - 1)
    A[idx, idx + 1] = -a_offdiag
    A[idx + 1, idx] = a_offdiag

    M = S + A
    lipschitz_est = float(np.linalg.norm(M, ord=2))

    x_star = np.full(n, x_star_value, dtype=np.float64)
    q = -(M @ x_star)

    x0 = np.zeros(n, dtype=np.float64)
    x0[0] = x0_first_coeff * float(n)
    x0[1] = x0_second_coeff * float(n)

    def operator(u: np.ndarray) -> np.ndarray:
        vec = np.asarray(u, dtype=np.float64)
        return M @ vec + q

    feasible = ScaledSimplex(dim=n, scale=simplex_scale_factor * float(n))

    problem = Problem(
        name=f"Example_4_5_n{n}",
        operator=operator,
        feasible=feasible,  # type: ignore[arg-type]
        x0=x0,
        x_star=x_star,
    )
    return Example45Data(
        problem=problem,
        matrix_M=M,
        vector_q=q,
        lipschitz_estimate=lipschitz_est,
    )


def build_example_4_5(
    n: int = 100,
    simplex_scale_factor: float = 1.0,
    s_diag_start: float = 3.0,
    s_diag_end: float = 1.0,
    a_offdiag: float = 8.0,
    x_star_value: float = 0.45,
    x0_first_coeff: float = 0.95,
    x0_second_coeff: float = 0.02,
) -> Problem:
    return build_example_4_5_data(
        n=n,
        simplex_scale_factor=simplex_scale_factor,
        s_diag_start=s_diag_start,
        s_diag_end=s_diag_end,
        a_offdiag=a_offdiag,
        x_star_value=x_star_value,
        x0_first_coeff=x0_first_coeff,
        x0_second_coeff=x0_second_coeff,
    ).problem