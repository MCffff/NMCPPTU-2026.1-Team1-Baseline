"""Kịch bản thực nghiệm Example 4.5"""

import argparse
import pandas as pd
from typing import Any

from experiments.run_example_4_4 import (
    discover_available_solvers,
    invoke_discovered_solver,
    load_yaml_flat_or_nested,
    merge_solver_config,
)
from src.algorithms.base_solver import SolverResult
from src.problems.example_4_5 import build_example_4_5_data
from src.utils.metrics import (
    extract_run_metrics,
    format_summary_table,
    plot_convergence_curves,
    save_summary_csv,
)


def run_experiment(
    config_path: str = "configs/problems/example_4_5.yaml",
    selected_algorithms: set[str] | None = None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    cfg = load_yaml_flat_or_nested(config_path)

    dimensions = [20] if quick else [int(d) for d in cfg.get("dimensions", [100, 200, 500, 1500])]
    plot_dim = 20 if quick else int(cfg.get("plot_dimension", 100))
    tol = 1.0e-3 if quick else float(cfg.get("tol", 1.0e-5))
    default_max_iter = 2000 if quick else int(cfg.get("max_iter", 100000))
    raw_max_by_dim = cfg.get("max_iter_by_dim", {}) or {}
    max_iter_by_dim = {int(k): int(v) for k, v in raw_max_by_dim.items()}
    overrides = cfg.get("algorithm_overrides", {}) or {}

    solvers = discover_available_solvers(selected_algorithms)
    if not solvers:
        raise RuntimeError("Không tìm thấy thuật toán nào khả dụng để chạy thực nghiệm.")

    summary_rows: list[dict[str, Any]] = []
    plot_histories: dict[str, SolverResult] = {}

    for dim in dimensions:
        dim_max_iter = default_max_iter if quick else max_iter_by_dim.get(dim, default_max_iter)
        ex_data = build_example_4_5_data(
            n=dim,
            simplex_scale_factor=float(cfg.get("simplex_scale_factor", 1.0)),
            s_diag_start=float(cfg.get("s_diag_start", 3.0)),
            s_diag_end=float(cfg.get("s_diag_end", 1.0)),
            a_offdiag=float(cfg.get("a_offdiag", 8.0)),
            x_star_value=float(cfg.get("x_star_value", 0.45)),
            x0_first_coeff=float(cfg.get("x0_first_coeff", 0.95)),
            x0_second_coeff=float(cfg.get("x0_second_coeff", 0.02)),
        )

        for spec, mod in solvers:
            alg_cfg = merge_solver_config(
                spec=spec,
                problem_overrides=overrides,
                tol=tol,
                max_iter=dim_max_iter,
                lipschitz_est=ex_data.lipschitz_estimate,
            )
            print(f"[RUN] Example 4.5 (n={dim}, max_iter={dim_max_iter}) | {spec.label} ...")
            result = invoke_discovered_solver(
                module=mod,
                spec=spec,
                problem=ex_data.problem,
                config=alg_cfg,
                tol=tol,
                max_iter=dim_max_iter,
                lipschitz_est=ex_data.lipschitz_estimate,
            )

            pd.DataFrame(result.history).to_csv(
                f"results/tables/history_{spec.key}_n{dim}.csv", index=False
            )

            row = extract_run_metrics(
                problem_name=ex_data.problem.name,
                dimension=dim,
                algorithm_name=spec.label,
                result=result,
            )
            summary_rows.append(row)
            if dim == plot_dim:
                plot_histories[spec.label] = result

    table_path = save_summary_csv(
        summary_rows,
        cfg.get("output_table", "results/tables/table4_ex45.csv"),
    )
    print("\n=== KẾT QUẢ TỔNG HỢP EXAMPLE 4.5 ===")
    print(format_summary_table(summary_rows))
    print(f"\nĐã lưu bảng số liệu: {table_path}")

    if plot_histories:
        title = f"Comparison of {len(plot_histories)} algorithm(s) | n={plot_dim}"
        fig_iter = plot_convergence_curves(
            results_by_alg=plot_histories,
            output_path=cfg.get("output_fig_iter", "results/figures/fig8_ex45.png"),
            title=title,
            x_key="iteration",
            x_label="Iteration k",
            y_transform="log10",
            tol=tol,
            legend_mode="plain",
        )
        fig_time = plot_convergence_curves(
            results_by_alg=plot_histories,
            output_path=cfg.get("output_fig_time", "results/figures/fig9_ex45.png"),
            title=title,
            x_key="elapsed_wall_s",
            x_label="Wall time (s)",
            y_transform="log10",
            tol=tol,
            legend_mode="plain",
        )
        print(f"Đã lưu biểu đồ: {fig_iter} và {fig_time}")

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Example 4.5 (CNSNS 2026).")
    parser.add_argument(
        "--config",
        default="configs/problems/example_4_5.yaml",
        help="Đường dẫn tệp cấu hình bài toán YAML.",
    )
    parser.add_argument(
        "--algorithms",
        default="all",
        help="Danh sách khóa thuật toán cách nhau bởi dấu phẩy (vd: yan_3_1,yan_3_2) hoặc 'all'.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Chạy kiểm thử nhanh với kích thước nhỏ.",
    )
    args = parser.parse_args()
    selected = None if args.algorithms.strip().lower() == "all" else {
        k.strip() for k in args.algorithms.split(",") if k.strip()
    }
    run_experiment(config_path=args.config, selected_algorithms=selected, quick=args.quick)


if __name__ == "__main__":
    main()