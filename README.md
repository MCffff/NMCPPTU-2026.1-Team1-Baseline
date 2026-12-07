# NMCPPTU 2026.1 Team 1 Baseline

## Classical Extragradient

`src/algorithms/extragradient.py` implements Eq. (1) of Hai, Doan and Manh (2026). It computes \(y_k=P_U(x_k-\alpha G(x_k))\) and \(x_{k+1}=P_U(x_k-\alpha G(y_k))\). The Example 4.2 runner uses the deterministic tridiagonal box problem with \(n=100,200,500,1000\), CPU float64, \(\alpha=0.18\), and absolute L2 tolerance \(10^{-6}\). [Source paper](https://doi.org/10.1016/j.cnsns.2026.110854).

The runner uses NumPy, PyYAML, and Matplotlib from `requirements.txt`. Tests use pytest. Run from the repository root in an environment with these dependencies.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.run_example_4_2
```

The runner reads [solver settings](configs/algorithms/extragradient.yaml) and the [Example 4.2 dimensions and references](configs/problems/example_4_2.yaml). Use `--output-dir` to write a separate copy of the results. It records one timed run per dimension. Wall time includes solver operations, stopping checks, and in-memory history, and excludes instance setup and file output.

All four sizes matched the published iteration counts (108, 112, 116, and 119) and rounded final errors. Every update used two operator calls and two projections. The [results table](results/tables/eg_example42.csv) includes measured and published values. The [convergence history](results/tables/eg_example42_history.csv) has the initial point and one row per completed update by dimension. The figures use the same history. [Error by iteration](results/figures/eg_example42_error_vs_iteration.png) · [Error by wall time](results/figures/eg_example42_error_vs_time.png).

## Konnov Method 1.5

The baseline follows Konnov (2001), p. 47, Eqs. (1.94)–(1.96), with $T_k=0$, $\alpha=\beta=0.5$, $\tilde\theta=1$, $\gamma=1$, and Euclidean box projection. The authors’ exact implementation is unavailable. [Method 1.5](https://books.google.com.vn/books?id=VuY-O4YPtk8C&pg=PA47) · [Solver settings](configs/algorithms/konnov_2001.yaml).

Set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OMP_NUM_THREADS=1` before starting Python. For new measurements, use a separate output directory to preserve the recorded times.

```sh
python -m experiments.run_example_4_2 --method konnov --output-dir ../baseline-check
python -m experiments.run_example_4_2 --benchmark --output-dir ../baseline-check
python -m experiments.run_example_4_3 --output-dir ../baseline-check
```

- **Example 4.2.** At tolerance $10^{-6}$, Konnov reached **33, 32, 36, 36** updates across dimensions 100, 200, 500, 1000. Table 1 reports **12, 12, 12, 13**. The projection audit found zero displacement in the measured Konnov runs. Under the stated affine problem, initialization, Armijo rule, correction, projection inequality, and completed-update counting, the lower bound requires at least **17, 17, 18, 18** updates. The authors’ implementation remains unresolved. The proof and audit are preserved at research commit `87cf8d5`. [Results](results/tables/konnov_example42.csv) · [Histories](results/tables/konnov_example42_history.csv) · [Source article](https://doi.org/10.1016/j.cnsns.2026.110854).
- **Example 4.3.** At $n=1000$, the independent seed-42 instance took **8,242** updates at the Table 2 tolerance of $10^{-5}$, compared with **165,108** in the paper. The supplementary run took **9,687** updates at $10^{-6}$, the tolerance in the text. Seed 42 and $\gamma=1$ are reproduction choices. The runner keeps the PCG64 draw order, normalizes the matrix to spectral norm 10, and checks its hash. Exact regeneration was verified with NumPy 2.4.6 and single-threaded OpenBLAS on Windows. Matrix bytes can vary across BLAS builds. [Instance settings](configs/problems/example_4_3.yaml) · [Results](results/tables/konnov_example43.csv) · [Histories](results/tables/konnov_example43_history.csv).

### Benchmark and report figures

The recorded Example 4.2 benchmark uses float64, two warm-ups and ten timed calls per configuration, with rotating method order and one shared instance per dimension. Full solver-call wall time includes line search and logging. It excludes instance creation and file output. The recorded environment was CPython 3.11.0, NumPy 2.4.6 and OpenBLAS 0.3.31.188.0 (one verified thread), on Windows with an Intel Core i7-13620H. The retained repetitions keep their original positions, including gaps in the original run order. The plots use unscaled timestamps from the recorded run closest to each method’s median. Example 4.3 times are individual runs. [Summary](results/tables/example42_benchmark.csv) · [Measured runs](results/tables/example42_benchmark_runs.csv) · [Representative histories](results/tables/example42_benchmark_history.csv).

Regenerate the four 600 DPI PNGs from the saved histories.

```sh
python -m experiments.run_example_4_2 --benchmark --plot-only
python -m experiments.run_example_4_3 --plot-only
```

- **Example 4.2, n = 500.** EG and Konnov (2001), tolerance $10^{-6}$, with absolute Euclidean error on a log axis. [By iteration](results/figures/example42_benchmark_n500_error_vs_iteration.png) · [By wall time](results/figures/example42_benchmark_n500_error_vs_time.png).
- **Example 4.3, n = 1000.** Konnov (2001), primary tolerance $10^{-5}$, with the natural log of the error on a linear axis. [By iteration](results/figures/konnov_example43_error_vs_iteration.png) · [By wall time](results/figures/konnov_example43_error_vs_time.png).
