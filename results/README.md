# Results

Raw outputs of the experiments reported in the paper. Coverage values are percentages of
(significant) mesh-triangle area; `coverage_cos>=X` means a triangle counts as covered only if
some camera sees it with viewing-angle cosine of at least X.

| File | Produced by | Contents |
|---|---|---|
| `study_full.csv` | `experiments/run_study.py` | One row per (mesh, method): planner variants, ablations and baselines on 400 ModelNet40 meshes (10 per class) |
| `fixed_budgets.csv` | `experiments/run_fixed_budgets.py` | Fibonacci / FPS at fixed camera counts (plus a dense ceiling) |
| `fixed_budgets_curve.csv` | `experiments/run_fixed_budgets.py --summarize` | Mean coverage vs. budget |
| `fixed_budgets_vs_planner.csv` | `experiments/run_fixed_budgets.py --summarize` | Planner variants vs. fixed-budget baselines (interpolated) |
| `batch_results.csv` / `.xlsx` | `experiments/batch_compare.py` | Three-way comparison (dual-ring, Fibonacci, two-stage NBV) |
| `max_coverage_by_class.csv` | `experiments/summarise.py` | Best mean coverage per class |
