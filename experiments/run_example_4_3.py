"""Run Konnov on the independent Example 4.3 instance."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.run_example_4_2 import KONNOV_LABEL, plot_curves, read_csv, write_csv
from src.algorithms.konnov_2001 import KonnovConfig, solve_konnov
from src.problems.example_4_3 import example43, generate_matrix, matrix_sha256
from src.utils.runner import read_config


def plot_example43(history_path, figures_dir, main_tol):
    rows = [row for row in read_csv(history_path) if float(row["tolerance"]) == main_tol]
    if not rows:
        raise ValueError("the history is missing the main tolerance run")
    curves = [(KONNOV_LABEL, rows, {"color": "firebrick", "linestyle": "-."})]
    plot_curves(curves, figures_dir, main_tol, stem="konnov_example43", natural_log=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, help="saved NPZ containing M; otherwise regenerate from the seed")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--plot-only", action="store_true", help="plot from the saved history")
    args = parser.parse_args(argv)

    setup = read_config("configs/problems/example_4_3.yaml")
    n, seed = setup["dimension"], setup["seed"]
    main_tol = setup["tolerances"][0]
    tables, figures = args.output_dir / "tables", args.output_dir / "figures"
    history_path = tables / "konnov_example43_history.csv"
    if args.plot_only:
        plot_example43(history_path, figures, main_tol)
        return 0

    settings = read_config("configs/algorithms/konnov_2001.yaml")
    if args.instance is None:
        matrix = generate_matrix(n, seed)
    else:
        with np.load(args.instance, allow_pickle=False) as archive:
            matrix = archive["M"]
    digest = matrix_sha256(matrix)
    if matrix.shape != (n, n) or digest != setup["matrix_sha256"]:
        parser.error(f"matrix does not match the preserved seed-{seed} instance (SHA-256 {digest}); "
                     "use --instance with the archived NPZ")
    source = "archive" if args.instance else "regenerated"
    print(f"Independent seed-{seed} matrix ({source}), SHA-256 {digest}")

    problem = example43(matrix)
    baseline = KonnovConfig(**settings)
    summaries, history = [], []
    for tol in setup["tolerances"]:
        config = replace(baseline, tol=tol, max_iter=setup["max_iter"], history_stride=setup["history_stride"])
        result = solve_konnov(problem, config)
        paper = setup["paper_table_2"] if tol == main_tol else {}
        identifiers = {"dimension": n, "method": "konnov", "variant": "strict", "tolerance": tol}
        summaries.append({
            **identifiers, "seed": seed, "matrix_sha256": digest, "matrix_source": source,
            "iterations": result.iterations, "final_error": result.final_error,
            "wall_time_s": result.elapsed_wall_s, "operator_calls": result.operator_calls,
            "projection_calls": result.projection_calls, "lmo_calls": result.lmo_calls,
            "line_search_trials": result.line_search_trials, "status": result.status,
            "final_violation": result.final_violation, "paper_iterations": paper.get("iterations"),
            "paper_final_error": paper.get("final_error"), "paper_reported_time_s": paper.get("reported_time_s"),
        })
        history.extend({**identifiers, **row} for row in result.history)
        print(f"tol={tol:.0e}: {result.status}, {result.iterations} updates, final error {result.final_error:.4e}")

    tables.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "konnov_example43.csv", summaries)
    write_csv(history_path, history)
    plot_example43(history_path, figures, main_tol)
    return int(any(row["status"] != "converged" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
