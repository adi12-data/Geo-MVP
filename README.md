<p align="center">
  <img src="docs/banner.svg" alt="GeoMVP" width="720">
</p>

<p align="center">
  <b>Plan a small set of camera views that see the whole surface of a 3D mesh, and see it well.</b><br>
  Open source · MIT · runs on your computer, CPU only
</p>

<p align="center">
  <a href="#method-in-brief">Method</a> ·
  <a href="#reproducing-the-papers-results">Reproduce</a> ·
  <a href="results/README.md">Results</a> ·
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="open3d" src="https://img.shields.io/badge/Open3D-ray%20casting-blue">
  <img alt="demo" src="https://img.shields.io/badge/demo-Streamlit-ff4b4b?logo=streamlit&logoColor=white">
  <img alt="dataset" src="https://img.shields.io/badge/dataset-ModelNet40-orange">
</p>


> Companion code for the paper **"GeoMVP: Geometry-Guided Model-Based View Planning for 3D Surface Coverage"**. All results in `results/` can be regenerated with the scripts in `experiments/`.

<p align="center">
  <img src="docs/preview_plan.png" alt="Planned cameras on a sample mesh" width="46%">
  <img src="docs/preview_results.png" alt="Coverage vs camera budget" width="52%">
</p>

Given a 3D mesh, the planner chooses a compact set of camera poses so that as much surface as
possible is seen **from a good viewing angle**, then compares against fixed-rig baselines
(Fibonacci sphere, farthest-point sampling, dual-ring, random sphere, six orthographic views).

**Highlights**
- 🎯 Curvature-guided seeding plus a two-stage next-best-view loop (coverage first, then quality)
- ✂️ Backward-elimination pruning to drop redundant cameras
- ⚖️ One shared ray-casting evaluator for every method, so comparisons are apples-to-apples
- 🧪 Ablations, fixed-budget curves and paired/equivalence statistics included
- 🖱️ Interactive 3D demo, no GPU or desktop window required

---

## Method in brief

1. **Curvature-guided seeding** — initial cameras are placed from an axis/diagonal grid plus
   locally sampled views weighted by vertex curvature.
2. **Stage 1: coverage loop** — greedy next-best-view steps until a target fraction of surface
   area is seen above a cheap viewing-angle bar (`coverage_cos_threshold`).
3. **Stage 2: quality loop** — more NBV steps that push already-seen area above a stricter
   viewing-angle bar (`quality_cos_threshold`).
4. **Backward-elimination pruning** — removes redundant cameras without dropping coverage below
   what Stages 1–2 achieved.

Every method is scored by the *same* ray-casting evaluator (Open3D `RaycastingScene`), so
comparisons are apples-to-apples. A triangle counts as covered at threshold *X* if some camera
sees it with viewing-angle cosine ≥ *X* (`coverage_cos>=0.00` is plain "any ray hit").

## Repository layout

```
.
├── geomvp/                    # Core library
│   ├── planner.py             # Two-stage curvature-seeded NBV planner (CLI + run_pipeline)
│   ├── baseline.py            # Dual-ring baseline rig
│   └── compare_methods.py     # Equal-budget comparison on a single mesh
│
├── experiments/               # Scripts to reproduce the paper's results
│   ├── run_study.py           # Planner variants, ablations and baselines over a dataset
│   ├── run_fixed_budgets.py   # Fibonacci / FPS at fixed camera counts
│   ├── batch_compare.py       # Three-way comparison over multiple meshes (CSV + Excel)
│   ├── analyze_study.py       # Paired tests, TOST equivalence, tables and plots
│   └── summarise.py           # Per-class aggregation of batch comparison results
│
├── results/                   # CSVs from the paper's experimental runs
│   └── README.md              # Description of experimental results
│
├── demo/                      # Interactive Streamlit app and static page builder
│
└── docs/
    └── index.html             # Standalone interactive page (GitHub Pages ready)
```

## Installation

Python 3.10+ (developed and tested with 3.11–3.12).

```bash
git clone https://github.com/adi12-data/GeoMVP.git
cd GeoMVP
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start (single mesh)

```bash
# Run the planner and open an Open3D viewer (needs a display)
python -m geomvp.planner path/to/mesh.off

# Compare dual-ring vs Fibonacci vs two-stage NBV on one mesh (no display needed)
python -m geomvp.compare_methods demo/samples/torus.ply
```

Supported mesh formats: `.off`, `.obj`, `.stl`, `.ply`. Planner parameters live in the `CONFIG`
dictionary at the bottom of `geomvp/planner.py`.

## Interactive demo

```bash
streamlit run demo/app.py
```

* **Plan cameras on a mesh** — pick a built-in sample or upload your own mesh, adjust the
  planner settings, and inspect the result in 3D (rotate, zoom, hover cameras).
* **Explore paper results** — coverage-vs-cameras curves, method comparison bars and a
  per-class heatmap built from `results/`.

The demo calls the unmodified planner; it only intercepts the desktop viewer window.
For a no-install version open `docs/index.html` in a browser (regenerate with
`python demo/build_static_page.py`).

## Reproducing the paper's results

Download ModelNet40 (the experiments used the manifold OFF version) and point `--root` at it.
The expected layout is `<root>/<class>/<train|test>/*.off`.

```bash
# 1. Main study: planner variants + baselines, 10 meshes per class (long-running; use --workers)
python experiments/run_study.py --root /path/to/ModelNet40 --per-class 10 \
    --sample-mode first --workers 4 --csv-out results/study_full.csv

# 2. Fixed-budget baselines, then summarise against the planner
python experiments/run_fixed_budgets.py --root /path/to/ModelNet40 --per-class 10 \
    --sample-mode first --workers 3 --csv-out results/fixed_budgets.csv
python experiments/run_fixed_budgets.py --summarize results/fixed_budgets.csv \
    --study-csv results/study_full.csv

# 3. Statistics, tables and plots
python experiments/analyze_study.py --csv results/study_full.csv --out-dir results

# Optional: three-way comparison across many meshes
python experiments/batch_compare.py --root /path/to/ModelNet40 --classes all --per-class 3
```

Seeding ablations: re-run step 1 with `--seed-mode uniform` / `--seed-mode nogrid` and a
different `--csv-out`, then pass those files to `analyze_study.py` via `--csv-uniform` / `--csv-nogrid`.

Note: FPS, random-sphere, ortho6 and dual_ring_e30 baselines are implemented in
`experiments/run_study.py` from the definitions in the paper.


## License

MIT, see [LICENSE](LICENSE).
