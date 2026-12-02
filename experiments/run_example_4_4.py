"""Kịch bản thực nghiệm Example 4.4"""

import argparse
import importlib
import inspect
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.algorithms.base_solver import SolverResult
from src.problems.base_vip import Problem
from src.problems.example_4_4 import build_example_4_4_data
from src.utils.metrics import (
    extract_run_metrics,
    format_summary_table,
    plot_convergence_curves,
    save_summary_csv,
)


def load_yaml_flat_or_nested(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    text = file_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ModuleNotFoundError:
        return _minimal_yaml_load(text)


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in {"", "null", "None", "~"}:
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        if any(c in val for c in [".", "e", "E"]):
            return float(val)
        return int(val)
    except ValueError:
        return val


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        clean = raw_line.split("#", 1)[0].rstrip()
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        stripped = clean.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if rest == "":
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(rest)
    return root


@dataclass(frozen=True)
class SolverSpec:
    key: str
    label: str
    module_path: str
    func_candidates: tuple[str, ...]
    class_candidates: tuple[str, ...]
    config_path: str
    fallback_defaults: dict[str, Any]

SOLVER_REGISTRY: tuple[SolverSpec, ...] = (
    SolverSpec(
        key="fw_single",
        label="Algorithm 1",
        module_path="src.algorithms.fw_single",
        func_candidates=("solve_fw_single", "solve"),
        class_candidates=("SingleDirectionFW", "FWAlgorithm1"),
        config_path="configs/algorithms/fw_single.yaml",
        fallback_defaults={"gamma": 1.0},
    ),
    SolverSpec(
        key="fw_boosted",
        label="Algorithm 2",
        module_path="src.algorithms.fw_boosted",
        func_candidates=("solve_fw_boosted", "solve"),
        class_candidates=("DirectionEnhancedFW", "FWAlgorithm2"),
        config_path="configs/algorithms/fw_boosted.yaml",
        fallback_defaults={"gamma": 1.0, "K": 5, "tau": 0.9},
    ),
    SolverSpec(
        key="yan_3_1",
        label="Yan Alg. 3.1",
        module_path="src.algorithms.yan_alg_3_1",
        func_candidates=("solve_yan_3_1",),
        class_candidates=("YanAlg31",),
        config_path="configs/algorithms/yan_3_1.yaml",
        fallback_defaults={
            "theta0": 0.1,
            "tau": 0.2,
            "l": 0.7,
            "mu": 0.91,
            "gamma_F": 1.7,
            "f_contraction": 0.125,
            "F_type": "identity",
            "theta_inertial": 0.6,
            "inertial_exponent": 1.1,
            "rho_a": 20.0,
            "rho_b": 5.0,
            "use_inertia": True,
            "step_size_mode": "combined",
            "max_linesearch_steps": 50,
            "stopping_criterion": "error_l2",
        },
    ),
    SolverSpec(
        key="yan_3_2",
        label="Yan Alg. 3.2",
        module_path="src.algorithms.yan_alg_3_2",
        func_candidates=("solve_yan_3_2",),
        class_candidates=("YanAlg32",),
        config_path="configs/algorithms/yan_3_2.yaml",
        fallback_defaults={
            "theta0": 0.3,
            "tau": 0.2,
            "l": 0.1,
            "mu": 0.70,
            "gamma_F": 1.7,
            "f_contraction": 0.125,
            "F_type": "identity",
            "theta_inertial": 0.6,
            "inertial_exponent": 1.1,
            "rho_a": 20.0,
            "rho_b": 5.0,
            "use_inertia": True,
            "step_size_mode": "combined",
            "max_linesearch_steps": 50,
            "stopping_criterion": "error_l2",
        },
    ),
)


def merge_solver_config(
    spec: SolverSpec,
    problem_overrides: dict[str, Any],
    tol: float,
    max_iter: int,
    lipschitz_est: float,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(spec.fallback_defaults)

    raw_alg_cfg = load_yaml_flat_or_nested(spec.config_path)
    if "algorithm" in raw_alg_cfg and isinstance(raw_alg_cfg["algorithm"], dict):
        raw_alg_cfg = raw_alg_cfg["algorithm"]
    for k, v in raw_alg_cfg.items():
        if v is not None:
            merged[k] = v

    for k, v in problem_overrides.get(spec.key, {}).items():
        if v is not None:
            merged[k] = v

    merged["tol"] = float(tol)
    merged["max_iter"] = int(max_iter)
    merged.setdefault("lipschitz", float(lipschitz_est))
    merged.setdefault("L", float(lipschitz_est))
    return merged


def invoke_discovered_solver(
    module: Any,
    spec: SolverSpec,
    problem: Problem,
    config: dict[str, Any],
    tol: float,
    max_iter: int,
    lipschitz_est: float,
) -> SolverResult:
    extra_kwargs = {"tol": tol, "max_iter": max_iter, "L": lipschitz_est, "lipschitz": lipschitz_est}

    for fn_name in spec.func_candidates:
        fn = getattr(module, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            call_kwargs = {k: v for k, v in extra_kwargs.items() if k in sig.parameters}
            return fn(problem=problem, config=config, **call_kwargs)

    for cls_name in spec.class_candidates:
        cls = getattr(module, cls_name, None)
        if cls is not None:
            init_sig = inspect.signature(cls.__init__)
            init_kwargs = {k: v for k, v in extra_kwargs.items() if k in init_sig.parameters}
            solver = cls(problem=problem, config=config, **init_kwargs)
            solve_sig = inspect.signature(solver.solve)
            solve_kwargs = {k: v for k, v in extra_kwargs.items() if k in solve_sig.parameters}
            return solver.solve(**solve_kwargs)

    raise AttributeError(f"Không tìm thấy hàm hoặc lớp giải trong module {spec.module_path}.")


def discover_available_solvers(selected_keys: set[str] | None = None) -> list[tuple[SolverSpec, Any]]:
    available: list[tuple[SolverSpec, Any]] = []
    for spec in SOLVER_REGISTRY:
        if selected_keys is not None and spec.key not in selected_keys:
            continue
        try:
            mod = importlib.import_module(spec.module_path)
            available.append((spec, mod))
        except ImportError:
            print(f"[SKIP] {spec.label} ({spec.module_path} chưa có trong repo)")
    return available


def run_experiment(
    config_path: str = "configs/problems/example_4_4.yaml",
    selected_algorithms: set[str] | None = None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    cfg = load_yaml_flat_or_nested(config_path)

    dimensions = [50] if quick else [int(d) for d in cfg.get("dimensions", [1000])]
    plot_dim = 50 if quick else int(cfg.get("plot_dimension", dimensions[0]))
    tol = 1.0e-3 if quick else float(cfg.get("tol", 1.0e-6))
    max_iter = 2000 if quick else int(cfg.get("max_iter", 500000))
    overrides = cfg.get("algorithm_overrides", {}) or {}

    solvers = discover_available_solvers(selected_algorithms)
    if not solvers:
        raise RuntimeError("Không tìm thấy thuật toán nào khả dụng để chạy thực nghiệm.")

    summary_rows: list[dict[str, Any]] = []
    plot_histories: dict[str, SolverResult] = {}

    for dim in dimensions:
        ex_data = build_example_4_4_data(
            n=dim,
            seed=int(cfg.get("seed", 42)),
            box_lower=float(cfg.get("box_lower", -0.5)),
            box_upper=float(cfg.get("box_upper", 0.5)),
            skew_norm=float(cfg.get("skew_norm", 5.0)),
            diag_shift=float(cfg.get("diag_shift", 0.1)),
            x0_value=float(cfg.get("x0_value", 0.5)),
            x_star_value=float(cfg.get("x_star_value", 0.0)),
        )

        for spec, mod in solvers:
            alg_cfg = merge_solver_config(
                spec=spec,
                problem_overrides=overrides,
                tol=tol,
                max_iter=max_iter,
                lipschitz_est=ex_data.lipschitz_estimate,
            )
            print(f"[RUN] Example 4.4 (n={dim}) | {spec.label} ...")
            result = invoke_discovered_solver(
                module=mod,
                spec=spec,
                problem=ex_data.problem,
                config=alg_cfg,
                tol=tol,
                max_iter=max_iter,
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
        cfg.get("output_table", "results/tables/table3_ex44.csv"),
    )
    print("\n=== KẾT QUẢ TỔNG HỢP EXAMPLE 4.4 ===")
    print(format_summary_table(summary_rows))
    print(f"\nĐã lưu bảng số liệu: {table_path}")

    if plot_histories:
        title = f"{', '.join(plot_histories.keys())} | n={plot_dim}"
        fig_iter = plot_convergence_curves(
            results_by_alg=plot_histories,
            output_path=cfg.get("output_fig_iter", "results/figures/fig6_ex44.png"),
            title=title,
            x_key="iteration",
            x_label="Iteration k",
            y_transform="log",
            tol=tol,
            legend_mode="iter",
        )
        fig_time = plot_convergence_curves(
            results_by_alg=plot_histories,
            output_path=cfg.get("output_fig_time", "results/figures/fig7_ex44.png"),
            title=title,
            x_key="elapsed_wall_s",
            x_label="Time (s)",
            y_transform="log",
            tol=tol,
            legend_mode="time",
        )
        print(f"Đã lưu biểu đồ: {fig_iter} và {fig_time}")

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Example 4.4 (CNSNS 2026).")
    parser.add_argument(
        "--config",
        default="configs/problems/example_4_4.yaml",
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