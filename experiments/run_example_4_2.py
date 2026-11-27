"""Run and plot the classical Extragradient baseline for Example 4.2."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import yaml

from src.algorithms.extragradient import EGConfig, solve_eg
from src.problems.example_4_2 import example42


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history_path, figures_dir, tolerance):
    """Recreate the two plots from the compact, per-update CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    histories = defaultdict(list)
    with history_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            histories[int(row["dimension"])].append(row)

    for key, label, suffix in (
        ("iteration", "Completed updates", "iteration"),
        ("elapsed_wall_s", "Elapsed wall-clock time (s)", "time"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
        for n, rows in sorted(histories.items()):
            ax.semilogy([float(row[key]) for row in rows],
                        [float(row["error_l2"]) for row in rows], label=f"n = {n}")
        ax.axhline(tolerance, color="0.4", linestyle="--", label=f"Tolerance {tolerance:.0e}")
        ax.set(xlabel=label, ylabel="Absolute L2 error", title="Classical Extragradient, Example 4.2")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(figures_dir / f"eg_example42_error_vs_{suffix}.png", dpi=130)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    config = EGConfig(**yaml.safe_load((CONFIGS / "algorithms/extragradient.yaml").read_text(encoding="utf-8")))
    setup = yaml.safe_load((CONFIGS / "problems/example_4_2.yaml").read_text(encoding="utf-8"))
    summaries, history = [], []
    for n in setup["dimensions"]:
        result = solve_eg(example42(n), config)
        paper = setup["paper_table_1"][n]
        identifiers = {"dimension": n, "method": "eg"}
        summaries.append({
            **identifiers, "iterations": result.iterations, "final_error": result.final_error,
            "wall_time_s": result.elapsed_wall_s, "operator_calls": result.operator_calls,
            "projection_calls": result.projection_calls, "status": result.status,
            "final_violation": result.final_violation, "paper_iterations": paper["iterations"],
            "paper_final_error": paper["final_error"], "paper_reported_time_s": paper["reported_time_s"],
        })
        history.extend({**identifiers, **row} for row in result.history)
        print(f"n={n}: {result.status}, {result.iterations} updates, final error {result.final_error:.4e}")

    tables, figures = args.output_dir / "tables", args.output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "eg_example42.csv", summaries)
    history_path = tables / "eg_example42_history.csv"
    write_csv(history_path, history)
    plot_history(history_path, figures, config.tol)
    return int(any(row["status"] != "converged" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
