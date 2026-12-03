"""Tiện ích trích xuất chỉ số, xuất bảng CSV và vẽ biểu đồ hội tụ."""

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.algorithms.base_solver import SolverResult


def extract_run_metrics(
    problem_name: str,
    dimension: int,
    algorithm_name: str,
    result: SolverResult,
) -> dict[str, Any]:
    return {
        "problem": problem_name,
        "dimension": int(dimension),
        "algorithm": algorithm_name,
        "status": result.status,
        "converged": bool(result.converged_to_tol),
        "iterations": int(result.iterations),
        "elapsed_wall_s": round(float(result.elapsed_wall_s), 6),
        "final_error": float(result.final_error),
        "operator_calls": int(result.operator_calls),
        "projection_calls": int(result.projection_calls),
        "final_violation": float(result.final_violation),
        "stop_reason": result.stop_reason,
    }


def save_summary_csv(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def format_summary_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(Không có dữ liệu thực nghiệm)"

    headers = ["Dim n", "Algorithm", "Status", "Iterations", "Time (s)", "Final Error", "Op Calls", "Proj Calls"]
    table_rows = [
        [
            str(r["dimension"]),
            str(r["algorithm"]),
            str(r["status"]),
            f"{int(r['iterations']):,}",
            f"{float(r['elapsed_wall_s']):.4f}",
            f"{float(r['final_error']):.4e}",
            f"{int(r['operator_calls']):,}",
            f"{int(r['projection_calls']):,}",
        ]
        for r in rows
    ]

    widths = [
        max(len(headers[col]), max(len(row[col]) for row in table_rows))
        for col in range(len(headers))
    ]
    sep = "-+-".join("-" * w for w in widths)
    lines = [
        " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        sep,
    ]
    for row in table_rows:
        lines.append(" | ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def plot_convergence_curves(
    results_by_alg: dict[str, SolverResult],
    output_path: str | Path,
    title: str,
    x_key: str = "iteration",
    x_label: str = "Iteration k",
    y_transform: str = "log",
    tol: float | None = None,
    legend_mode: str = "iter",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = [
        {"color": "#0033cc", "linestyle": "-", "linewidth": 1.8},
        {"color": "#d62728", "linestyle": "--", "linewidth": 1.8},
        {"color": "#1ca61c", "linestyle": "-.", "linewidth": 1.8},
        {"color": "#bf00bf", "linestyle": ":", "linewidth": 1.8},
        {"color": "#ff7f0e", "linestyle": "-", "linewidth": 1.5},
        {"color": "#17becf", "linestyle": "--", "linewidth": 1.5},
    ]

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)

    for idx, (alg_label, res) in enumerate(results_by_alg.items()):
        xs: list[float] = []
        ys: list[float] = []
        for entry in res.history:
            err = float(entry.get("error_l2", float("nan")))
            x_val = float(entry.get(x_key, float("nan")))
            if not (math.isfinite(err) and math.isfinite(x_val)) or err <= 0.0:
                continue
            xs.append(x_val)
            ys.append(math.log(err) if y_transform == "log" else err)

        if not xs:
            continue

        if legend_mode == "iter":
            label = f"{alg_label} (k* = {res.iterations})"
        elif legend_mode == "time":
            label = f"{alg_label} ({res.elapsed_wall_s:.3f} s)"
        else:
            label = alg_label

        style = styles[idx % len(styles)]
        ax.plot(xs, ys, label=label, **style)

    if tol is not None and tol > 0.0:
        tol_y = math.log(tol) if y_transform == "log" else tol
        ax.axhline(
            y=tol_y,
            color="0.35",
            linestyle=":",
            linewidth=1.2,
            label=f"tolerance = {tol:.0e}",
        )

    if y_transform != "log":
        ax.set_yscale("log")
        ax.set_ylabel(r"$\|u_k - u^*\|$")
    else:
        ax.set_ylabel(r"$\log \|u_k - u^*\|$")

    ax.set_xlabel(x_label)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path