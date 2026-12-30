#!/usr/bin/env python3
"""
fig10_ablation_scatter.py
-------------------------
Figure 10 (Poster): Camera budget vs. strict-angle coverage (cos >= 0.70)
ablation scatter plot across all 7 GeoMVP pipeline configurations, styled
for the #101B2D dark-navy poster theme.

Defaults to the final camera-ready numbers reported in main.pdf (400 ModelNet40
meshes: Table 1, Table 2, Sect. 4, Sect. 5.1-5.2, and Fig. 3 right).
Optionally supports `--source csv` if you want to regenerate directly from the
matching final-run CSV files.

Usage (from repo root):
  python poster_figs/fig10_ablation_scatter.py
  python poster_figs/fig10_ablation_scatter.py --compact
  python poster_figs/fig10_ablation_scatter.py --show-matched
  python poster_figs/fig10_ablation_scatter.py --source csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── Poster Palette (matches Powerpoint_Poster_draft.pdf & Figs 8–9) ──────────
BG       = "#101B2D"
PANEL    = "#142238"
GRID     = "#243550"
SPINE    = "#334866"
TEXT     = "#F1F5F9"
MUTED    = "#94A3B8"
MINT     = "#84E291"   # Final GeoMVP (area-weighted floor)
CYAN     = "#7DD3FC"   # Fixed-budget Fibonacci reference curve
VIOLET   = "#C084FC"   # Pipeline build-up stages (Seeds -> Stage 1 -> Unpruned)
CORAL    = "#FB7185"   # Over-aggressive count-based pruning variants
CEIL_COL = "#CBD5E1"   # 300-camera Fibonacci ceiling

# ── Camera-ready paper numbers (main.pdf: Table 1, Table 2, Sect. 5.1-5.2, Fig. 3) ──
# All 7 ablation variants at cos >= 0.70 (Table 2, 400 ModelNet40 meshes):
PAPER_PTS = {
    "init":  (16.4, 64.9),   # Initial floor (count, Phase 2 only)
    "flip":  (21.2, 67.2),   # Flipped tau_overlap
    "fprot": (28.0, 68.3),   # Floor in both phases (count)
    "seeds": (33.6, 71.3),   # Seeds only
    "s1":    (46.9, 75.0),   # Stage 1 only
    "area":  (48.6, 76.7),   # GeoMVP (area floor, both phases)
    "nopr":  (56.9, 76.7),   # No pruning (Stages 1 + 2)
}

# 300-camera Fibonacci reference ceiling at cos >= 0.70 (Sect. 5.1 & 5.2)
PAPER_CEILING = 78.2

# Fixed-budget Fibonacci curve at cos >= 0.70 across the 9 paper budgets (Sect. 4)
# Digitized at sub-pixel precision from main.pdf Fig. 3 (right) and cross-verified
# against Sect. 5.2 (budget 26 -> 71.0%) and Table 2 col (b) (GeoMVP -> +3.0 pp):
PAPER_FIB_CURVE = pd.DataFrame({
    "budget": [8, 12, 16, 20, 24, 26, 41, 53, 63],
    "coverage_cos>=0.70": [59.05, 65.31, 68.21, 69.57, 70.68, 70.98, 73.05, 74.13, 74.65],
})

# Per-mesh matched Fibonacci coverage at cos >= 0.70 (Table 1, Table 2 col (a), Sect. 5.2)
PAPER_MATCHED_FIB = [
    (16.4, 65.6),   # init:  64.9 - (-0.7)
    (21.2, 66.7),   # flip:  67.2 - (+0.5)
    (28.0, 67.1),   # fprot: explicitly 67.1% in Sect. 5.2
    (46.9, 73.9),   # s1:    75.0 - (+1.1)
    (48.6, 73.9),   # area:  explicitly 73.9% in Table 1
    (56.9, 74.7),   # nopr:  76.7 - (+2.0)
]


def resolve_csv(explicit_path, filename):
    for p in (explicit_path, os.path.join("results", filename), filename):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find '{filename}' in results/ or current directory.")


def load_paper_data():
    cov = "coverage_cos>=0.70"
    return dict(PAPER_PTS), PAPER_FIB_CURVE.copy(), PAPER_CEILING, list(PAPER_MATCHED_FIB), cov


def load_ablation_data_from_csv(study_csv, curve_csv, fixed_csv):
    sf = pd.read_csv(study_csv)
    curve = pd.read_csv(curve_csv)
    fb = pd.read_csv(fixed_csv)

    cov = "coverage_cos>=0.70"
    fib = curve[curve["method"] == "fibonacci"].sort_values("budget").reset_index(drop=True)
    ceil_rows = fb[fb["method"] == "fibonacci_ceiling"]
    ceiling = float(ceil_rows[cov].mean()) if len(ceil_rows) else None

    def get_pt(method):
        sub = sf[(sf["method"] == method) & (sf["budget_tag"] == "self")]
        return float(sub["n_cameras"].mean()), float(sub[cov].mean())

    pts = {
        "init":  get_pt("proposed_full"),
        "flip":  get_pt("proposed_tau_flipped"),
        "fprot": get_pt("proposed_floor_protected"),
        "seeds": get_pt("seeds_only"),
        "s1":    get_pt("ablation_stage1_only"),
        "area":  get_pt("proposed_area_floor"),
        "nopr":  get_pt("ablation_no_pruning"),
    }

    # Optional per-mesh matched Fibonacci points for each variant
    tag_map = {"init": "N", "flip": "tf", "fprot": "fp", "s1": "s1", "area": "af", "nopr": "np"}
    matched_fib = []
    for key, tag in tag_map.items():
        sub = sf[(sf["method"] == "fibonacci") & (sf["budget_tag"] == tag)]
        if len(sub):
            matched_fib.append((float(sub["n_cameras"].mean()), float(sub[cov].mean())))

    return pts, fib, ceiling, matched_fib, cov


def plot_ablation_scatter(pts, fib, ceiling, matched_fib, cov_col, out_path,
                          compact=False, show_matched=False):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 1.0,
    })

    # 11.5 x 4.5 in matches the exact 2.56:1 wide landscape box in the draft poster
    figsize = (9.0, 5.2) if compact else (11.5, 4.5)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Derived summary deltas
    fib_at_area = float(np.interp(pts["area"][0], fib["budget"].values, fib[cov_col].values))
    gain_area = pts["area"][1] - fib_at_area
    cut_area_pct = 100.0 * (1.0 - pts["area"][0] / pts["nopr"][0])
    loss_area = pts["area"][1] - pts["nopr"][1]
    loss_init = pts["init"][1] - pts["nopr"][1]
    ratio_init = pts["nopr"][0] / pts["init"][0]

    # 1. 300-camera Fibonacci ceiling
    if ceiling is not None:
        ax.axhline(ceiling, color=CEIL_COL, linestyle="--", lw=1.25, alpha=0.80, zorder=1)
        ax.text(
            64.5, ceiling + 0.42,
            f"300-cam Fibonacci ceiling ({ceiling:.1f}%)",
            color=CEIL_COL, fontsize=8.4, ha="right", va="bottom", fontweight="semibold", zorder=2,
        )

    # 2. Fixed-budget Fibonacci baseline curve
    ax.plot(fib["budget"], fib[cov_col], "-", color=CYAN, lw=2.1, alpha=0.88, zorder=2)
    ax.scatter(fib["budget"], fib[cov_col], s=28, facecolors=BG, edgecolors=CYAN, lw=1.4, zorder=3)

    if show_matched and matched_fib:
        mx, my = zip(*matched_fib)
        ax.scatter(mx, my, s=42, facecolors="none", edgecolors=CYAN, lw=1.2, alpha=0.65, zorder=3)

    # 3. Pipeline progression arrows: Seeds -> Stage 1 -> No pruning
    ax.annotate(
        "", xy=pts["s1"], xytext=pts["seeds"],
        arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.5, ls="--",
                        shrinkA=8, shrinkB=8, alpha=0.88, mutation_scale=12),
        zorder=4,
    )
    ax.annotate(
        "", xy=pts["nopr"], xytext=pts["s1"],
        arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.5, ls="--",
                        shrinkA=8, shrinkB=8, alpha=0.88, mutation_scale=12),
        zorder=4,
    )

    # 4. Area-floor pruning shift: No pruning -> GeoMVP (area floor)
    ax.annotate(
        "", xy=(pts["area"][0] + 1.35, pts["area"][1]), xytext=(pts["nopr"][0] - 1.0, pts["nopr"][1]),
        arrowprops=dict(arrowstyle="-|>", color=MINT, lw=2.1, mutation_scale=13),
        zorder=5,
    )

    # 5. Scatter markers by component role
    for k in ("init", "flip", "fprot"):
        ax.scatter([pts[k][0]], [pts[k][1]], s=96, marker="D", color=CORAL,
                   edgecolors=BG, lw=1.0, zorder=6)
    for k in ("seeds", "s1", "nopr"):
        ax.scatter([pts[k][0]], [pts[k][1]], s=108, marker="o", color=VIOLET,
                   edgecolors=BG, lw=1.0, zorder=6)
    ax.scatter([pts["area"][0]], [pts["area"][1]], s=340, marker="*", color=MINT,
               edgecolors="#0B1320", lw=0.9, zorder=8)

    # 6. Non-overlapping direct labels (tuned for the 57.8–80.7% paper y-range)
    ax.annotate(
        f"Initial count floor\n({pts['init'][0]:.1f}, {pts['init'][1]:.1f}%)",
        xy=pts["init"], xytext=(12.2, 60.8),
        fontsize=8.2, color=CORAL, fontweight="semibold", ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.9, alpha=0.75),
        zorder=7,
    )
    ax.annotate(
        f"Flipped τ_overlap\n({pts['flip'][0]:.1f}, {pts['flip'][1]:.1f}%)",
        xy=pts["flip"], xytext=(23.8, 63.1),
        fontsize=8.0, color=CORAL, ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.9, alpha=0.75),
        zorder=7,
    )
    ax.annotate(
        f"Count floor (Ph. 1+2)\n({pts['fprot'][0]:.1f}, {pts['fprot'][1]:.1f}%)",
        xy=pts["fprot"], xytext=(34.8, 65.4),
        fontsize=8.0, color=CORAL, ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.9, alpha=0.75),
        zorder=7,
    )
    ax.annotate(
        f"Seeds only\n({pts['seeds'][0]:.1f}, {pts['seeds'][1]:.1f}%)",
        xy=pts["seeds"], xytext=(39.6, 69.5),
        fontsize=8.2, color=VIOLET, fontweight="semibold", ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=VIOLET, lw=0.9, alpha=0.75),
        zorder=7,
    )
    ax.annotate(
        f"Stage 1 only\n({pts['s1'][0]:.1f}, {pts['s1'][1]:.1f}%)",
        xy=pts["s1"], xytext=(36.8, 75.4),
        fontsize=8.2, color=VIOLET, fontweight="semibold", ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color=VIOLET, lw=0.9, alpha=0.80),
        zorder=7,
    )
    ax.annotate(
        f"GeoMVP (area floor)\n{pts['area'][0]:.1f} cams · {pts['area'][1]:.1f}% (+{gain_area:.1f} pp vs curve)",
        xy=(pts["area"][0] - 0.5, pts["area"][1] + 0.25), xytext=(21.0, 76.3),
        fontsize=8.5, color=MINT, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#0E2841", edgecolor=MINT, lw=1.25),
        arrowprops=dict(arrowstyle="->", color=MINT, lw=1.35, connectionstyle="arc3,rad=-0.05"),
        zorder=9,
    )
    ax.annotate(
        f"No pruning (Stages 1+2)\n({pts['nopr'][0]:.1f} cams, {pts['nopr'][1]:.1f}%)",
        xy=pts["nopr"], xytext=(58.8, 72.7),
        fontsize=8.2, color=VIOLET, fontweight="semibold", ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=VIOLET, lw=0.9, alpha=0.80),
        zorder=7,
    )

    # 7. Pruning takeaway callouts
    ax.text(
        (pts["area"][0] + pts["nopr"][0]) / 2.0, pts["nopr"][1] + 0.42,
        f"−{cut_area_pct:.1f}% cams · {abs(loss_area):.1f} pp loss",
        color=MINT, fontsize=7.9, fontweight="bold", ha="center", va="bottom", zorder=7,
    )
    ax.text(
        50.5, 62.2,
        f"Count-based floor: {ratio_init:.1f}× fewer cams,\n"
        f"but {loss_init:.1f} pp loss (drops below uniform)",
        color=CORAL, fontsize=8.0, style="italic", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PANEL, edgecolor=CORAL, alpha=0.90, lw=0.9),
        zorder=7,
    )

    # 8. Axes, ticks & grid
    ax.set_xlim(6, 65.5)
    ax.set_ylim(57.8, 80.7)
    ax.set_xticks([8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_xticklabels([str(x) for x in [8, 16, 24, 32, 40, 48, 56, 64]], fontsize=9.5, color=MUTED)
    ax.set_yticks(range(60, 81, 5))
    ax.set_yticklabels([f"{y}%" for y in range(60, 81, 5)], fontsize=9.5, color=MUTED)

    ax.set_xlabel("Mean Camera Count per Mesh", fontsize=10.5, fontweight="bold", color=TEXT, labelpad=7)
    ax.set_ylabel("Strict-Angle Coverage at cos ≥ 0.70 (%)", fontsize=10.2, fontweight="bold", color=TEXT, labelpad=8)

    ax.grid(True, color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(colors=MUTED, length=4)

    # 9. Title & subtitle
    ax.set_title("Ablation Study: Camera Budget vs. Strict-Angle Coverage",
                 fontsize=13.2, fontweight="bold", color=TEXT, loc="left", pad=21)
    ax.text(
        0.0, 1.024,
        "Component build-up (Seeds → Stage 1 → Stage 2) and pruning-floor trade-off across 400 ModelNet40 meshes",
        transform=ax.transAxes, fontsize=8.8, color=MUTED, ha="left", va="bottom",
    )

    # 10. Clean bottom legend
    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=MINT,
               markeredgecolor="#0B1320", markersize=12, label="GeoMVP (area floor)"),
        Line2D([0], [0], marker="o", color=VIOLET, linestyle="--", lw=1.3,
               markerfacecolor=VIOLET, markeredgecolor=BG, markersize=7.5, label="Pipeline stages (unpruned)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=CORAL,
               markeredgecolor=BG, markersize=7, label="Count-floor pruning variants"),
        Line2D([0], [0], color=CYAN, lw=2.0, marker="o", markerfacecolor=BG,
               markeredgecolor=CYAN, markersize=5.5, label="Fibonacci (fixed budget)"),
    ]
    if show_matched:
        handles.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                   markeredgecolor=CYAN, markersize=6, label="Fibonacci (matched per mesh)")
        )

    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, -0.27),
        ncol=len(handles) if not compact else 2, frameon=False, fontsize=8.7,
        labelcolor=TEXT, handlelength=1.8, columnspacing=1.4,
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"[+] Saved Figure 10 -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Figure 10: Ablation scatter plot (cos >= 0.70)")
    ap.add_argument("--source", choices=("paper", "csv"), default="paper",
                    help="Use 'paper' (main.pdf camera-ready numbers, default) or 'csv' (local results/*.csv)")
    ap.add_argument("--study-csv", default=None)
    ap.add_argument("--curve-csv", default=None)
    ap.add_argument("--fixed-csv", default=None)
    ap.add_argument("--compact", action="store_true", help="Use taller 9.0x5.2 layout instead of 11.5x4.5")
    ap.add_argument("--show-matched", action="store_true", help="Also plot hollow circles for per-mesh matched Fibonacci")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig10_ablation_scatter.png"))
    args = ap.parse_args()

    if args.source == "paper":
        pts, fib, ceiling, matched_fib, cov_col = load_paper_data()
        print("\n[Fig 10] Loaded camera-ready paper numbers (main.pdf, 400 ModelNet40 meshes, cos >= 0.70):")
    else:
        study_csv = resolve_csv(args.study_csv, "study_full.csv")
        curve_csv = resolve_csv(args.curve_csv, "fixed_budgets_curve.csv")
        fixed_csv = resolve_csv(args.fixed_csv, "fixed_budgets.csv")
        pts, fib, ceiling, matched_fib, cov_col = load_ablation_data_from_csv(study_csv, curve_csv, fixed_csv)
        print("\n[Fig 10] Loaded local CSV numbers (cos >= 0.70):")

    for k, (x, y) in pts.items():
        print(f"  {k:6s}: {x:5.1f} cams -> {y:5.1f}%")

    plot_ablation_scatter(
        pts, fib, ceiling, matched_fib, cov_col, args.out,
        compact=args.compact, show_matched=args.show_matched,
    )


if __name__ == "__main__":
    main()