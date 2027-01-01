# Results

> **These files are not the paper's final numbers.** They cover the first 10 meshes of each
> ModelNet40 class. The paper uses a random sample of 10 per class (seed 42), so the averages
> differ: GeoMVP (`proposed_area_floor`) has 47.9 cameras and 75.4% coverage at cos ≥ 0.70 here,
> against 48.6 cameras and 76.7% in the paper.

Raw outputs of our experiments. The scripts named below aren't released yet. Coverage values are percentages of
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
