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
