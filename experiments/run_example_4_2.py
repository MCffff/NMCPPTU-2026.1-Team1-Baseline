"""Run and plot the baseline comparisons for Example 4.2."""

import argparse
from collections import defaultdict
import csv
from math import log
from pathlib import Path

import yaml

from src.algorithms.extragradient import EGConfig, solve_eg
from src.algorithms.konnov_2001 import KonnovConfig, solve_konnov
from src.problems.example_4_2 import example42


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
KONNOV_LABELS = {
    "strict": "Konnov (2001)",
    "calibrated": "Konnov (calibrated)",
    "over-relaxed": "Konnov (over-relaxed)",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(curves, figures_dir, tolerance, *, stem, title, natural_log=False, paper_axes=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    figures_dir.mkdir(parents=True, exist_ok=True)
    for key, label, suffix in (
        ("iteration", "Iteration k" if paper_axes else "Completed updates", "iteration"),
        ("elapsed_wall_s", "Elapsed wall-clock time (s)", "time"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
        for name, rows, style in curves:
            x = [float(row[key]) for row in rows]
            errors = [float(row["error_l2"]) for row in rows]
            if natural_log:
                ax.plot(x, [log(error) if error else float("-inf") for error in errors], label=name, **style)
            else:
                ax.semilogy(x, errors, label=name, **style)
        target = log(tolerance) if natural_log else tolerance
        ax.axhline(target, color="0.4", linestyle="--", label=f"Tolerance {tolerance:.0e}")
        ax.set(xlabel=label, ylabel="ln(L2 error)" if natural_log else "Absolute L2 error", title=title)
        if paper_axes:
            limit, spacing = (120, 20) if key == "iteration" else (.020, .002)
            # Keep the published ranges when the measured runs fit them.
            if ax.dataLim.xmax <= limit:
                ax.set_xlim(0, limit)
                ax.xaxis.set_major_locator(MultipleLocator(spacing))
            else:
                ax.set_xlim(0, ax.dataLim.xmax * 1.03)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
            ax.set_ylim(1e-7, 10)
            ax.grid(which="minor", axis="y", linestyle=":", alpha=0.3)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right" if paper_axes else "best")
        fig.savefig(figures_dir / f"{stem}_error_vs_{suffix}.png", dpi=130)
        plt.close(fig)


def plot_history(history_path, figures_dir, tolerance, *, stem, title):
    histories = defaultdict(list)
    for row in read_csv(history_path):
        histories[int(row["dimension"])].append(row)
    curves = [(f"n = {n}", rows, {}) for n, rows in sorted(histories.items())]
    plot_curves(curves, figures_dir, tolerance, stem=stem, title=title)


def plot_baselines(konnov_history, eg_history, figures_dir, tolerance):
    eg = [row for row in read_csv(eg_history) if int(row["dimension"]) == 500]
    konnov = defaultdict(list)
    for row in read_csv(konnov_history):
        if int(row["dimension"]) == 500:
            konnov[row["variant"]].append(row)
    curves = [
        ("Extragradient", eg, {"color": "forestgreen", "linestyle": ":"}),
        (KONNOV_LABELS["strict"], konnov["strict"], {"color": "firebrick", "linestyle": "-."}),
        (KONNOV_LABELS["calibrated"], konnov["calibrated"], {"color": "darkorange", "linestyle": "--"}),
    ]
    if any(not rows for _, rows, _ in curves):
        raise ValueError("the baseline plots require all three n=500 histories")
    plot_curves(curves, figures_dir, tolerance, stem="baselines_example42_n500",
                title="Example 4.2, n = 500", paper_axes=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--method", choices=("eg", "konnov"), default="eg")
    parser.add_argument("--variant", choices=KONNOV_LABELS, help="run one Konnov configuration in isolation")
    parser.add_argument("--plot-only", action="store_true", help="plot from saved histories")
    args = parser.parse_args(argv)
    if args.method == "eg" and args.variant not in (None, "strict"):
        parser.error("--variant applies only to Konnov")

    combined = args.method == "konnov" and args.variant is None
    if args.method == "konnov":
        settings = yaml.safe_load((CONFIGS / "algorithms/konnov_2001.yaml").read_text(encoding="utf-8"))
        variants = ("strict", "calibrated") if combined else (args.variant,)
        configs = [(variant, KonnovConfig(**(settings["strict"] | settings[variant]))) for variant in variants]
        solve = solve_konnov
        reference = "paper_table_1_konnov"
        stem = "konnov_example42" if combined else f"konnov_example42_{args.variant}"
        title = f"{KONNOV_LABELS[args.variant]}, Example 4.2" if not combined else ""
    else:
        settings = yaml.safe_load((CONFIGS / "algorithms/extragradient.yaml").read_text(encoding="utf-8"))
        configs = [(None, EGConfig(**settings))]
        solve = solve_eg
        reference = "paper_table_1"
        stem = "eg_example42"
        title = "Classical Extragradient, Example 4.2"

    tables, figures = args.output_dir / "tables", args.output_dir / "figures"
    history_path = tables / f"{stem}_history.csv"
    summaries = []
    if not args.plot_only:
        setup = yaml.safe_load((CONFIGS / "problems/example_4_2.yaml").read_text(encoding="utf-8"))
        history = []
        for variant, config in configs:
            for n in setup["dimensions"]:
                result = solve(example42(n), config)
                paper = setup[reference][n]
                identifiers = {"dimension": n, "method": args.method}
                if variant is not None:
                    identifiers.update(variant=variant, algorithm=KONNOV_LABELS[variant])
                summary = {
                    **identifiers, "iterations": result.iterations, "final_error": result.final_error,
                    "wall_time_s": result.elapsed_wall_s, "operator_calls": result.operator_calls,
                    "projection_calls": result.projection_calls, "status": result.status,
                    "final_violation": result.final_violation, "paper_iterations": paper["iterations"],
                    "paper_final_error": paper["final_error"], "paper_reported_time_s": paper["reported_time_s"],
                }
                if variant is not None:
                    summary.update(lmo_calls=result.lmo_calls, line_search_trials=result.line_search_trials)
                summaries.append(summary)
                history.extend({**identifiers, **row} for row in result.history)
                print(f"n={n}: {result.status}, {result.iterations} updates, final error {result.final_error:.4e}")

        tables.mkdir(parents=True, exist_ok=True)
        write_csv(tables / f"{stem}.csv", summaries)
        write_csv(history_path, history)

    tolerance = configs[0][1].tol
    if combined:
        eg_history = tables / "eg_example42_history.csv"
        if not eg_history.is_file():
            eg_history = ROOT / "results/tables/eg_example42_history.csv"
        plot_baselines(history_path, eg_history, figures, tolerance)
    else:
        plot_history(history_path, figures, tolerance, stem=stem, title=title)
    return int(any(row["status"] != "converged" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
