"""Run from the project root with python -m experiments.run_additional_person3."""
from dataclasses import asdict
from statistics import median

import numpy as np

from src.algorithms import fbf, yan_alg_3_2
from src.algorithms.extragradient import EGConfig, solve_eg
from src.problems.base_vip import Problem
from src.utils.plotting import convergence, scalability
from src.utils.projections import Box, checked_vector
from src.utils.runner import benchmark, read_config


def coupled_box(n):
    if n < 2 or n % 2:
        raise ValueError("The paired-block experiment requires positive even n")
    lower = np.full(n, -1.0)
    lower[::2] = 0
    box = Box(lower=lower, upper=np.ones(n))
    x0 = np.full(n, 0.8)

    def operator(x):
        x = checked_vector(x, (n,))
        a = x.copy()
        a[::2] += 0.6 * x[1::2] + 0.25
        a[1::2] -= 0.6 * x[::2]
        return a

    return Problem(name="coupled_box", operator=operator, feasible=box,
                   x0=x0, x_star=np.zeros(n))


def main():
    fixed = fbf.FBFConfig(**read_config("configs/algorithms/fbf.yaml"))
    eg_cfg = EGConfig(alpha=fixed.alpha, tol=fixed.tol, max_iter=fixed.max_iter)
    yan = yan_alg_3_2.YanConfig(**read_config("configs/algorithms/yan_3_2.yaml"))
    print("FBF/EG", asdict(fixed), "\nYan", asdict(yan))
    designs = [
        ("fbf_vs_eg", [1000], {"FBF": (fbf.solve, fixed), "EG": (solve_eg, eg_cfg)}),
        ("scaling", [100, 500, 1000, 2000, 5000],
         {"FBF": (fbf.solve, fixed), "Yan 3.2": (yan_alg_3_2.solve, yan)}),
    ]
    for prefix, dims, solvers in designs:
        summary, history = benchmark(prefix, coupled_box, dims, solvers, repeats=5)
        convergence(prefix, history)
        if prefix == "scaling":
            scalability(prefix, summary)
        print("solver | n | iterations | projections | A calls | median CPU (s) | status")
        for n in dims:
            for name in solvers:
                rows = [r for r in summary if r["dimension"] == n and r["solver"] == name]
                r = rows[0]
                print(name, n, r["iterations"], r["projection_calls"], r["operator_calls"],
                      median(item["elapsed_cpu_s"] for item in rows), r["status"], sep=" | ")


if __name__ == "__main__":
    main()