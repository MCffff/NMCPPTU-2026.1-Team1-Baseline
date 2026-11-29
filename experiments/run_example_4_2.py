"""Run and plot a baseline for Example 4.2."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import yaml

from src.algorithms.extragradient import EGConfig, solve_eg
from src.algorithms.konnov_2001 import KonnovConfig, solve_konnov
from src.problems.example_4_2 import example42


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history_path, figures_dir, tolerance, *, stem="eg_example42",
                 title="Classical Extragradient, Example 4.2", by_tolerance=False):
    """Recreate error-by-update and error-by-time plots from the history CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    histories = defaultdict(list)
    with history_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            series = float(row["tolerance"]) if by_tolerance else int(row["dimension"])
            histories[series].append(row)

    for key, label, suffix in (
        ("iteration", "Completed updates", "iteration"),
        ("elapsed_wall_s", "Elapsed wall-clock time (s)", "time"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
        for series, rows in sorted(histories.items()):
            label_text = f"tol = {series:.0e}" if by_tolerance else f"n = {series}"
            ax.semilogy([float(row[key]) for row in rows],
                        [float(row["error_l2"]) for row in rows], label=label_text)
        ax.axhline(tolerance, color="0.4", linestyle="--", label=f"Tolerance {tolerance:.0e}")
        ax.set(xlabel=label, ylabel="Absolute L2 error", title=title)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(figures_dir / f"{stem}_error_vs_{suffix}.png", dpi=130)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--method", choices=("eg", "konnov"), default="eg")
    parser.add_argument("--variant", choices=("strict", "calibrated", "over-relaxed"), default="strict")
    args = parser.parse_args(argv)
    if args.method == "eg" and args.variant != "strict":
        parser.error("--variant applies only to Konnov")

    if args.method == "konnov":
        settings = yaml.safe_load((CONFIGS / "algorithms/konnov_2001.yaml").read_text(encoding="utf-8"))
        config = KonnovConfig(**(settings["strict"] | settings[args.variant]))
        solve = solve_konnov
        reference = "paper_table_1_konnov"
        stem = "konnov_example42" if args.variant == "strict" else f"konnov_example42_{args.variant}"
        title = f"Konnov ({args.variant}), Example 4.2"
    else:
        settings = yaml.safe_load((CONFIGS / "algorithms/extragradient.yaml").read_text(encoding="utf-8"))
        config = EGConfig(**settings)
        solve = solve_eg
        reference = "paper_table_1"
        stem = "eg_example42"
        title = "Classical Extragradient, Example 4.2"
    setup = yaml.safe_load((CONFIGS / "problems/example_4_2.yaml").read_text(encoding="utf-8"))
    summaries, history = [], []
    for n in setup["dimensions"]:
        result = solve(example42(n), config)
        paper = setup[reference][n]
        identifiers = {"dimension": n, "method": args.method}
        if args.method == "konnov":
            identifiers["variant"] = args.variant
        summaries.append({
            **identifiers, "iterations": result.iterations, "final_error": result.final_error,
            "wall_time_s": result.elapsed_wall_s, "operator_calls": result.operator_calls,
            "projection_calls": result.projection_calls, "status": result.status,
            "final_violation": result.final_violation, "paper_iterations": paper["iterations"],
            "paper_final_error": paper["final_error"], "paper_reported_time_s": paper["reported_time_s"],
        })
        if args.method == "konnov":
            summaries[-1].update(lmo_calls=result.lmo_calls, line_search_trials=result.line_search_trials)
        history.extend({**identifiers, **row} for row in result.history)
        print(f"n={n}: {result.status}, {result.iterations} updates, final error {result.final_error:.4e}")

    tables, figures = args.output_dir / "tables", args.output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(tables / f"{stem}.csv", summaries)
    history_path = tables / f"{stem}_history.csv"
    write_csv(history_path, history)
    plot_history(history_path, figures, config.tol, stem=stem, title=title)
    return int(any(row["status"] != "converged" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
