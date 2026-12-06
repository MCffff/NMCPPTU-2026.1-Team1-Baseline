import csv
import inspect
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def read_config(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(prefix, factory, dimensions, solvers, *, repeats=1, root=ROOT):
    """solvers maps names to (solve, config). observe(k) is optional."""
    summary, history = [], []
    dimensions = tuple(dimensions)
    if not dimensions or not solvers or repeats < 1:
        raise ValueError("At least one dimension, solver and repetition required")
    methods = list(solvers.items())
    for n in dimensions:
        for trial in range(repeats):
            shift = trial % len(methods)
            for label, (solver, config) in methods[shift:] + methods[:shift]:
                problem = factory(n)
                cpu = {}

                def observe(k):
                    cpu[k] = time.process_time() - start

                options = {"observe": observe} if "observe" in inspect.signature(solver).parameters else {}
                start = time.process_time()
                result = solver(problem, config, **options)
                duration = time.process_time() - start
                key = dict(problem=problem.name, dimension=n, solver=label, trial=trial+1)
                for row in result.history:
                    history.append(dict(key, **row, elapsed_cpu_s=cpu.get(row["iteration"])))
                last = result.history[-1] if result.history else {}
                summary.append(dict(key, status=result.status, stop_reason=result.stop_reason,
                                    iterations=last.get("iteration", 0), final_error=last.get("error_l2"),
                                    elapsed_wall_s=result.elapsed_wall_s, elapsed_cpu_s=duration,
                                    operator_calls=result.operator_calls, projection_calls=result.projection_calls,
                                    final_violation=result.final_violation))
    folder = Path(root) / "results/tables"
    save_rows(folder / f"{prefix}_summary.csv", summary)
    if history:
        save_rows(folder / f"{prefix}_history.csv", history)
    else:
        folder.joinpath(f"{prefix}_history.csv").write_text(
            "problem,dimension,solver,trial,iteration,error_l2,elapsed_wall_s,elapsed_cpu_s\n",
            encoding="utf-8")
    return summary, history