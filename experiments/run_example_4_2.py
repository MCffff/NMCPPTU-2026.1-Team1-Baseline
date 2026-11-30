"""Run and plot the baseline comparisons for Example 4.2."""

import argparse
from collections import defaultdict
import csv
from math import log
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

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


def plot_baselines(history, figures_dir, tolerance, *, stem, title):
    traces = defaultdict(list)
    for row in history:
        if int(row["dimension"]) == 500:
            traces[row.get("variant") or "eg"].append(row)
    curves = [
        ("Extragradient", traces["eg"], {"color": "forestgreen", "linestyle": ":"}),
        (KONNOV_LABELS["strict"], traces["strict"], {"color": "firebrick", "linestyle": "-."}),
        (KONNOV_LABELS["calibrated"], traces["calibrated"], {"color": "darkorange", "linestyle": "--"}),
    ]
    if any(not rows for _, rows, _ in curves):
        raise ValueError("the baseline plots require all three n=500 histories")
    plot_curves(curves, figures_dir, tolerance, stem=stem, title=title, paper_axes=True)


def verify_benchmark_threads():
    limits = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    if any(os.environ.get(name) != "1" for name in limits):
        raise ValueError("set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 before starting Python")
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        print("Thread limits set to 1. Install threadpoolctl to verify loaded numerical libraries.")
        return

    pools = threadpool_info()
    for pool in pools:
        if pool["num_threads"] != 1:
            raise ValueError(f"{pool['internal_api']} has {pool['num_threads']} threads, expected 1")
        print(f"{pool['internal_api']} {pool['version']}: {pool['num_threads']} thread")
    if not pools:
        print("Thread limits set to 1. No supported numerical thread pools were detected.")


def numerical_metrics(result):
    return {
        "iterations": result.iterations, "final_error": result.final_error,
        "operator_calls": result.operator_calls, "projection_calls": result.projection_calls,
        "lmo_calls": result.lmo_calls, "line_search_trials": result.line_search_trials,
        "status": result.status, "final_violation": result.final_violation,
    }


def error_sequence(result):
    return [(row["iteration"], row["error_l2"]) for row in result.history]


def run_benchmark(tables, eg_config):
    """Measure complete solver calls on shared instances with one history row per update."""
    verify_benchmark_threads()
    settings = yaml.safe_load((CONFIGS / "algorithms/konnov_2001.yaml").read_text(encoding="utf-8"))
    setup = yaml.safe_load((CONFIGS / "problems/example_4_2.yaml").read_text(encoding="utf-8"))
    methods = [("eg", "", "Extragradient", solve_eg, eg_config)]
    for variant in ("strict", "calibrated"):
        config = KonnovConfig(**(settings["strict"] | settings[variant] | {"history_stride": 1}))
        methods.append(("konnov", variant, KONNOV_LABELS[variant], solve_konnov, config))

    warmups, repeats = 2, 10
    summaries, measurements, history = [], [], []
    for index, n in enumerate(setup["dimensions"]):
        problem = example42(n)
        runs = {name: [] for _, _, name, _, _ in methods}
        for round_index in range(warmups + repeats):
            start = (index + round_index) % len(methods)
            for position, (_, _, name, solve, config) in enumerate(methods[start:] + methods[:start], 1):
                started = perf_counter()
                result = solve(problem, config)
                elapsed = perf_counter() - started
                runs[name].append((round_index - warmups + 1, position, elapsed, result))

        for method, variant, name, _, _ in methods:
            all_runs = runs[name]
            reference = all_runs[0][3]
            metrics = numerical_metrics(reference)
            errors = error_sequence(reference)
            if not reference.converged_to_tol or [k for k, _ in errors] != list(range(reference.iterations + 1)):
                raise ValueError(f"{name}, n={n}: expected convergence and a complete history")
            for _, _, _, result in all_runs[1:]:
                if (numerical_metrics(result) != metrics or error_sequence(result) != errors
                        or result.x_final.tobytes() != reference.x_final.tobytes()):
                    raise ValueError(f"{name}, n={n}: numerical results changed across runs")

            measured = all_runs[warmups:]
            times = [elapsed for _, _, elapsed, _ in measured]
            midpoint = median(times)
            q1, _, q3 = quantiles(times, n=4, method="inclusive")
            run_id, _, trace_runtime, trace = min(measured, key=lambda run: abs(run[2] - midpoint))
            identifiers = {"dimension": n, "method": method, "variant": variant, "algorithm": name}
            summaries.append({
                **identifiers, "warmups": warmups, "runs": repeats,
                "median_wall_time_s": midpoint, "q1_wall_time_s": q1, "q3_wall_time_s": q3, **metrics,
                "representative_run": run_id, "representative_wall_time_s": trace_runtime,
                "representative_trace_end_s": trace.history[-1]["elapsed_wall_s"],
            })
            measurements.extend({**identifiers, "run": repeat, "position": position, "wall_time_s": elapsed}
                                for repeat, position, elapsed, _ in measured)
            if n == 500:
                history.extend({**identifiers, "run": run_id, **row} for row in trace.history)

    tables.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "example42_benchmark.csv", summaries)
    write_csv(tables / "example42_benchmark_runs.csv", measurements)
    write_csv(tables / "example42_benchmark_history.csv", history)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--method", choices=("eg", "konnov"), default="eg")
    mode.add_argument("--benchmark", action="store_true", help="benchmark EG and both Konnov configurations")
    parser.add_argument("--variant", choices=KONNOV_LABELS, help="run one Konnov configuration in isolation")
    parser.add_argument("--plot-only", action="store_true", help="plot from saved histories")
    args = parser.parse_args(argv)
    if args.benchmark and args.variant is not None:
        parser.error("--benchmark uses both Konnov configurations")
    if args.method == "eg" and args.variant not in (None, "strict"):
        parser.error("--variant applies only to Konnov")

    tables, figures = args.output_dir / "tables", args.output_dir / "figures"
    if args.benchmark:
        settings = yaml.safe_load((CONFIGS / "algorithms/extragradient.yaml").read_text(encoding="utf-8"))
        eg_config = EGConfig(**settings)
        if not args.plot_only:
            run_benchmark(tables, eg_config)
        plot_baselines(read_csv(tables / "example42_benchmark_history.csv"), figures, eg_config.tol,
                       stem="example42_benchmark_n500", title="Example 4.2, n = 500 (controlled benchmark)")
        return 0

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
        plot_baselines(read_csv(eg_history) + read_csv(history_path), figures, tolerance,
                       stem="baselines_example42_n500", title="Example 4.2, n = 500")
    else:
        plot_history(history_path, figures, tolerance, stem=stem, title=title)
    return int(any(row["status"] != "converged" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
