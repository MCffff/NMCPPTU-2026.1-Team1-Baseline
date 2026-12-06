from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.runner import ROOT


def convergence(prefix, history, root=ROOT):
    folder = Path(root) / "results/figures"
    folder.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in history:
        if row["trial"] == 1:
            groups[row["solver"], row["dimension"]].append(row)
    for field, label in [("iteration", "Iterations"), ("elapsed_cpu_s", "CPU Time (s)")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for (solver, n), rows in groups.items():
            points = [(r[field], r["error_l2"]) for r in rows
                      if r[field] is not None and r["error_l2"] > 0]
            if points:
                x, y = zip(*points)
                ax.semilogy(x, y, label=f"{solver}, n={n}")
        ax.set(xlabel=label, ylabel="Euclidean error", title=f"Error vs. {label}")
        if ax.lines:
            ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(folder / f"{prefix}_error_vs_{field}.png", dpi=160)
        plt.close(fig)


def scalability(prefix, summary, root=ROOT):
    folder = Path(root) / "results/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for solver in sorted({r["solver"] for r in summary}):
        grouped = defaultdict(list)
        for row in summary:
            if row["solver"] == solver and row["status"] == "converged":
                grouped[row["dimension"]].append(row)
        dims = sorted(grouped)
        for ax, field, label in zip(axes, ["elapsed_cpu_s", "iterations"],
                                   ["Median CPU time (s)", "Median iterations"]):
            ax.plot(dims, [median(r[field] for r in grouped[n]) for n in dims],
                    marker="o", label=solver)
            ax.set(xscale="log", xlabel="Dimension", ylabel=label)
            ax.set_xticks(dims, labels=[str(n) for n in dims], rotation=30)
            ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_scalability.png", dpi=160)
    plt.close(fig)