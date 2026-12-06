"""Two reproducible benchmarks on the paired-block VI with solution zero."""
from pathlib import Path
from time import process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.run_example_4_4 import load_yaml_flat_or_nested
from src.algorithms import fbf
from src.algorithms.extragradient import EGConfig, solve_eg
from src.algorithms.yan_alg_3_2 import solve_yan_3_2
from src.problems.base_vip import Problem
from src.utils.metrics import extract_run_metrics, plot_convergence_curves
from src.utils.projections import Box, checked_vector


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
    fixed = EGConfig(alpha=0.5, tol=1e-6, max_iter=10000)
    yan = load_yaml_flat_or_nested("configs/algorithms/yan_3_2.yaml")
    yan.update(tol=fixed.tol, max_iter=fixed.max_iter)
    root = Path("results/person3")
    root.mkdir(parents=True, exist_ok=True)
    designs = [
        ("fbf_vs_eg", [1000], [("FBF", fbf.solve, fixed), ("EG", solve_eg, fixed)]),
        ("scaling", [100, 500, 1000, 2000, 5000],
         [("FBF", fbf.solve, fixed), ("Yan 3.2", solve_yan_3_2, yan)]),
    ]
    for name, dimensions, solvers in designs:
        rows = []
        for n in dimensions:
            problem = coupled_box(n)
            curves = {}
            for repeat in range(5):
                for label, solve, config in (solvers if repeat % 2 == 0 else reversed(solvers)):
                    start = process_time()
                    result = solve(problem, config)
                    cpu = process_time() - start
                    row = extract_run_metrics(problem.name, n, label, result)
                    rows.append(dict(row, repeat=repeat + 1, cpu_s=cpu))
                    if repeat == 0:
                        curves[label] = result
                        pd.DataFrame(result.history).to_csv(root / f"{name}_{n}_{label}_history.csv", index=False)
            if n == 1000:
                for key in ("iteration", "elapsed_wall_s"):
                    plot_convergence_curves(curves, root / f"{name}_{key}.png",
                                            f"{name}, n={n}", x_key=key, x_label=key, tol=fixed.tol)
        runs = pd.DataFrame(rows)
        runs.to_csv(root / f"{name}_runs.csv", index=False)
        summary = runs.groupby(["dimension", "algorithm"])[
            ["iterations", "projection_calls", "operator_calls", "final_error", "cpu_s", "elapsed_wall_s"]
        ].median()
        summary.to_csv(root / f"{name}_medians.csv")
        print(summary.to_string())
        if name == "scaling":
            ax = summary["cpu_s"].unstack().plot(marker="o", ylabel="Median CPU time (s)")
            ax.figure.tight_layout()
            ax.figure.savefig(root / "scalability.png")
            plt.close(ax.figure)


if __name__ == "__main__":
    main()
