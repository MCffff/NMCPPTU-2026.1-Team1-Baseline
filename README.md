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

The strict CPU float64 baseline implements Konnov (2001), p. 47, Eqs. (1.94)–(1.96) with alpha = beta = 0.5, theta_bar = gamma = 1, T_k = 0, and Euclidean box projection. The solver counts completed corrections and checks the absolute L2 error at every update. The Example 4.3 history saves every 50 updates and always keeps the initial and final records. Wall time uses the same scope as EG. [Method 1.5](https://books.google.com.vn/books?id=VuY-O4YPtk8C&pg=PA47) · [Book](https://doi.org/10.1007/978-3-642-56886-2).

From the repository root, use an environment with the dependencies above. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before running the timed commands to match the recorded CPU runs.

```sh
python -m pytest -q
python -m experiments.run_example_4_2 --method konnov
python -m experiments.run_example_4_3
```

The Example 4.2 runner defaults to EG. With `--method konnov` it records both Konnov configurations. Add `--variant strict`, `--variant calibrated`, or `--variant over-relaxed` (gamma = 1.95) for an isolated run. With `--output-dir`, the combined plot uses the EG history in that directory when available and the committed EG history otherwise. [Konnov settings](configs/algorithms/konnov_2001.yaml).

Use the plot-only commands to refresh the figures from the saved histories.

```sh
python -m experiments.run_example_4_2 --benchmark --plot-only
python -m experiments.run_example_4_3 --plot-only
```

- **Example 4.2.** At tolerance 1e-6, strict Konnov takes **33, 32, 36, 36** updates at dimensions 100, 200, 500, 1000. Table 1 reports **12, 12, 12, 13**. The calibrated setting (beta = 0.775, gamma = 1.575) matches those counts but gives different final errors and does not recover the Figure 2 trajectory. The controlled benchmark below compares EG, Konnov (2001), and Konnov (calibrated) on semilog axes for n = 500. [Comparison table](results/tables/konnov_example42.csv) · [Both Konnov histories](results/tables/konnov_example42_history.csv).
- **Example 4.3.** The independent 1,000-dimensional seed-42 instance takes **8,242** updates at the Table 2 tolerance of 1e-5 and **9,687** at the prose tolerance of 1e-6. The authors’ matrix and Konnov relaxation are unspecified. These runs assume gamma = 1. The [setup](configs/problems/example_4_3.yaml) pins the matrix SHA-256. Regeneration draws N and R with independent standard normal entries and D with uniform [1, 3] diagonal entries from NumPy's PCG64 seed 42. It forms N Nᵀ + (R − Rᵀ)/2 + D and scales its spectral norm to 10. Regeneration matched the archive byte for byte with NumPy 2.4.6 and single-threaded OpenBLAS. If your build produces a different hash, pass `--instance <path-to-example43_n1000_seed42.npz>` to load the verified research archive. Both figures plot the natural log of L2 error. The main curve uses 1e-5 and the supplementary curve uses 1e-6. [Strict table](results/tables/konnov_example43.csv) · [Strict history](results/tables/konnov_example43_history.csv) · [By update](results/figures/konnov_example43_error_vs_iteration.png) · [By time](results/figures/konnov_example43_error_vs_time.png).

The earlier Example 4.2 audit found no projection displacement at any correction. A mapping satisfying the distance inequality to all feasible points fixes a feasible input, so changing that mapping alone cannot explain these runs. The lower-bound argument also applies to any exact LMO minimizer, including ties. For the stated affine operator G(u) = Q(u − u*), initialization, strict Armijo and correction equations, and a projection that does not increase distance to any feasible point, each completed correction satisfies

$$
\|u_{k+1}-u^*\|_2 \ge
\big[1-\gamma(1-\alpha)\sqrt{\lambda_{\max}(Q)/\lambda_{\min}(Q)}\big]\|u_k-u^*\|_2.
$$

The spectral enclosure [3.64, 4.86] gives a factor of at least 0.42225 and at least **17, 17, 18, 18** completed updates to reach 1e-6. Under those assumptions and that counting convention, the published endpoints are incompatible with strict Method 1.5. The authors’ implementation details remain unresolved. The proof and detailed audit are preserved at research commit `87cf8d5`. [Source article](https://doi.org/10.1016/j.cnsns.2026.110854).

## Controlled Example 4.2 benchmark

Run from the repository root. Set the thread limits in the shell before starting Python.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m experiments.run_example_4_2 --benchmark
```

The runner shares one float64 problem per dimension across EG and both Konnov configurations. It rotates their order each round in one process, with two warm-ups and ten measured runs per configuration. Every solver records the initial point and each completed update. Timing wraps each solver call in `time.perf_counter()`, including line search and logging. Instance construction, validation across runs, printing, CSV output, and plotting happen outside the timed calls. The runner checks identical numerical results across all runs and reports the median and inclusive, linearly interpolated quartiles for the ten measured samples.

The committed benchmark used CPython 3.11.0 and NumPy 2.4.6 on Windows with an Intel Core i7-13620H. The runner verified OpenBLAS 0.3.31.188.0 was using one thread with `threadpoolctl`. If `threadpoolctl` is unavailable, the runner checks the shell limits and reports that live verification is unavailable.

Each n = 500 curve uses one actual measured run whose full-call time is closest to that configuration's median. The plot uses the original per-update timestamps. The final plotted timestamp measures through the last recorded update, and the representative run's full-call time also includes solver setup and return work. [Timing summary](results/tables/example42_benchmark.csv) · [All 120 measured samples](results/tables/example42_benchmark_runs.csv) · [Representative histories](results/tables/example42_benchmark_history.csv) · [Error by iteration](results/figures/example42_benchmark_n500_error_vs_iteration.png) · [Error by elapsed time](results/figures/example42_benchmark_n500_error_vs_time.png).
