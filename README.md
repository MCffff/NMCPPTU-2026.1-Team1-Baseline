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

The strict baseline uses Konnov (2001), p. 47, Eqs. (1.94)–(1.96), with `alpha = beta = 0.5`, `theta_bar = gamma = 1`, `T_k = 0`, and Euclidean box projection. The supplementary calibrated configuration changes only `beta` to 0.775 and `gamma` to 1.575. [Method 1.5](https://books.google.com.vn/books?id=VuY-O4YPtk8C&pg=PA47) · [Solver settings](configs/algorithms/konnov_2001.yaml).

Set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OMP_NUM_THREADS=1` in the shell before starting Python. Run from the repository root.

```sh
python -m pytest -q
python -m experiments.run_example_4_2 --method konnov
python -m experiments.run_example_4_2 --benchmark
python -m experiments.run_example_4_3
```

Use `--output-dir` to keep new outputs separate. Example 4.2 accepts `--variant strict`, `--variant calibrated`, or `--variant over-relaxed` (gamma = 1.95) for a single Konnov configuration.

- **Example 4.2.** At tolerance 1e-6, strict Konnov takes **33, 32, 36, 36** updates across dimensions 100, 200, 500, 1000. Table 1 reports **12, 12, 12, 13**. The calibrated run matches those counts but gives different final errors and a different Figure 2 trajectory. [Results](results/tables/konnov_example42.csv) · [Histories](results/tables/konnov_example42_history.csv).
- **Example 4.3.** The independent seed-42 instance takes **8,242** updates at the Table 2 tolerance of 1e-5 and **9,687** at the supplementary tolerance of 1e-6. These runs assume gamma = 1 because the paper omits it. The runner regenerates the matrix from PCG64 draws and scales its spectral norm to 10. It checks the configured hash, verified with NumPy 2.4.6 and single-threaded OpenBLAS on Windows. Matrix bits may vary by BLAS build. [Instance settings](configs/problems/example_4_3.yaml) · [Results](results/tables/konnov_example43.csv) · [History](results/tables/konnov_example43_history.csv) · [By update](results/figures/konnov_example43_error_vs_iteration.png) · [By time](results/figures/konnov_example43_error_vs_time.png).

The Example 4.2 projection audit found zero displacement at every strict correction. The lower bound applies to any exact LMO minimizer, including ties. For the stated affine operator \(G(u)=Q(u-u^*)\), initialization, strict update rules, and a projection that does not increase distance to feasible points, the bound is

$$
\|u_{k+1}-u^*\|_2 \ge
\big[1-\gamma(1-\alpha)\sqrt{\lambda_{\max}(Q)/\lambda_{\min}(Q)}\big]\|u_k-u^*\|_2.
$$

The spectral enclosure [3.64, 4.86] implies at least **17, 17, 18, 18** completed corrections to reach 1e-6. Under those assumptions and that counting convention, the published endpoints are incompatible with strict Method 1.5. The authors’ implementation remains unresolved. The full investigation is preserved at research commit `87cf8d5`. [Source article](https://doi.org/10.1016/j.cnsns.2026.110854).

### Controlled Example 4.2 benchmark

The CPU float64 benchmark uses one shared instance per dimension, rotates method order, and measures ten solver calls per configuration after two warm-ups. It reports median and inclusive quartiles. Timing includes line search and per-update logging and excludes instance creation and file output. The recorded run used CPython 3.11.0 and NumPy 2.4.6 on Windows (Intel Core i7-13620H), with one OpenBLAS 0.3.31.188.0 thread verified by `threadpoolctl`. [Summary](results/tables/example42_benchmark.csv) · [All measured runs](results/tables/example42_benchmark_runs.csv).

The figures for n = 500 use unscaled timestamps from the measured run nearest each method’s median. The summary records the full solver-call time and last plotted timestamp separately. [Representative histories](results/tables/example42_benchmark_history.csv) · [By iteration](results/figures/example42_benchmark_n500_error_vs_iteration.png) · [By time](results/figures/example42_benchmark_n500_error_vs_time.png).

```sh
python -m experiments.run_example_4_2 --benchmark --plot-only
python -m experiments.run_example_4_3 --plot-only
```
