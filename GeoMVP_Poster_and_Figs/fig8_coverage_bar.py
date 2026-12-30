#!/usr/bin/env python3
"""
fig8_coverage_bar.py
--------------------
Figure 8 (Poster): Strict-angle surface coverage (cos >= 0.70) bar chart —
GeoMVP vs. budget-matched baselines, styled for the #101B2D dark-navy poster theme.

Sources:
  --source paper  (default) Exact Table 1 values from the final paper (400 ModelNet40
                  meshes, seed 42; matches poster KPI boxes: 76.7%, +2.8 pp, 48.6 cams).
  --source csv    Computes means directly from results/study_full.csv (strictly
                  budget-matched `af` peers at 47.9 cams + fixed 6-view + 300-cam ceiling).

Usage (from repo root):
  python poster_figs/fig8_coverage_bar.py
  python poster_figs/fig8_coverage_bar.py --source csv --out poster_figs/fig8_coverage_bar_csv.png
  python poster_figs/fig8_coverage_bar.py --wide
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ── Poster Palette (extracted from Powerpoint_Poster_draft.pdf) ──────────────
BG       = "#101B2D"
PANEL    = "#142238"
GRID     = "#243550"
SPINE    = "#334866"
TEXT     = "#F1F5F9"
MUTED    = "#94A3B8"
MINT     = "#84E291"   # GeoMVP highlight (exact poster accent)
CYAN     = "#7DD3FC"   # Strong uniform baselines (Fibonacci, FPS)
SLATE    = "#4F6785"   # Weaker spherical / ring baselines
AMBER    = "#FBBF24"   # Fixed low-budget reference (Six-view)
CEIL_COL = "#CBD5E1"   # 300-camera Fibonacci ceiling


def load_paper_table1():
    """Exact Table 1 strict-angle coverage (cos >= 0.70) across 400 ModelNet40 meshes."""
    rows = [
        # (label, mean_cams, cov_70, role)
        ("GeoMVP (ours)",    48.6, 76.7, "ours"),
        ("Fibonacci",        48.6, 73.9, "peer"),
        ("FPS",              48.6, 73.6, "peer"),
        ("Random sphere",    48.6, 71.5, "weak"),
        ("Dual ring (±30°)", 49.2, 63.2, "weak"),
        ("Six-view (fixed)",  6.0, 53.1, "fixed"),
        ("Dual ring (±60°)", 49.2, 37.3, "weak"),
    ]
    ceiling = 78.2  # 300-cam Fibonacci reference (Section 5.1)
    delta_fib = 76.7 - 73.9
    subtitle = "Mean across 400 ModelNet40 meshes  |  Matched camera budgets (Table 1)"
    return rows, ceiling, delta_fib, subtitle


def load_csv_data(study_csv, fixed_csv):
    """Loads strictly budget-matched (af) methods directly from results/study_full.csv."""
    df = pd.read_csv(study_csv)
    cov = "coverage_cos>=0.70"

    def mean_pair(method, tag):
        sub = df[(df["method"] == method) & (df["budget_tag"] == tag)]
        per_mesh = sub.groupby(["class", "mesh_file"])[[cov, "n_cameras"]].mean()
        return float(per_mesh["n_cameras"].mean()), float(per_mesh[cov].mean())

    geo_n, geo_c = mean_pair("proposed_area_floor", "self")
    fib_n, fib_c = mean_pair("fibonacci", "af")
    fps_n, fps_c = mean_pair("fps", "af")
    ort_n, ort_c = mean_pair("ortho6", "N")

    rows = [
        ("GeoMVP (ours)",    geo_n, geo_c, "ours"),
        ("Fibonacci",        fib_n, fib_c, "peer"),
        ("FPS",              fps_n, fps_c, "peer"),
        ("Six-view (fixed)", ort_n, ort_c, "fixed"),
    ]

    ceiling = None
    if fixed_csv and os.path.exists(fixed_csv):
        fb = pd.read_csv(fixed_csv)
        csub = fb[fb["method"] == "fibonacci_ceiling"]
        if len(csub):
            ceiling = float(csub[cov].mean())

    delta_fib = geo_c - fib_c
    subtitle = f"Mean across 400 ModelNet40 meshes (local CSV)  |  Matched at {geo_n:.1f} cams"
    return rows, ceiling, delta_fib, subtitle


def plot_coverage_bar(rows, ceiling, delta_fib, subtitle, out_path, wide=False):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 1.0,
    })

    # Default 7.2 x 6.3 in matches the exact 1.14:1 box in Experimental Evaluation
    figsize = (9.2, 5.4) if wide else (7.2, 6.3)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Reverse order so highest-performing method (GeoMVP) sits at the top
    rows_plot = rows[::-1]
    labels = [f"{r[0]}\n({r[1]:.1f} cams)" if r[3] != "fixed" else f"{r[0]}\n(6 cams)" for r in rows_plot]
    vals = [r[2] for r in rows_plot]
    roles = [r[3] for r in rows_plot]

    color_map = {"ours": MINT, "peer": CYAN, "weak": SLATE, "fixed": AMBER}
    bar_colors = [color_map[role] for role in roles]

    y = np.arange(len(rows_plot))
    bar_h = 0.58 if len(rows_plot) >= 6 else 0.48
    bars = ax.barh(y, vals, height=bar_h, color=bar_colors, edgecolor="none", zorder=3)

    # Subtle glow outline around GeoMVP bar
    ours_idx = len(rows_plot) - 1
    bars[ours_idx].set_edgecolor("#D1FAE5")
    bars[ours_idx].set_linewidth(1.3)

    # 300-camera Fibonacci ceiling reference line
    if ceiling is not None:
        ax.axvline(ceiling, color=CEIL_COL, linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)
        ax.text(
            ceiling - 0.8, 0.08,
            f"300-cam Fibonacci\nceiling ({ceiling:.1f}%)",
            color=CEIL_COL, fontsize=8.8, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=PANEL, edgecolor=SPINE, alpha=0.92),
            zorder=4,
        )

    # Direct value annotations to the right of every bar
    for idx, (bar, val, role) in enumerate(zip(bars, vals, roles)):
        is_ours = (role == "ours")
        txt = f"{val:.1f}%"
        ax.text(
            val + 1.1, bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center", ha="left",
            fontsize=11.0 if is_ours else 9.8,
            fontweight="bold" if is_ours else "semibold",
            color=MINT if is_ours else TEXT,
            zorder=5,
        )

    # Callout pill highlighting the paired gain over matched Fibonacci
    ax.annotate(
        f"+{delta_fib:.1f} pp vs. Fibonacci\n(paired Wilcoxon, p < 10⁻²⁶)" if delta_fib >= 2.7
        else f"+{delta_fib:.1f} pp vs. Fibonacci",
        xy=(vals[ours_idx], y[ours_idx]),
        xytext=(58.0, y[ours_idx] - 1.35 if len(rows_plot) >= 6 else y[ours_idx] - 0.85),
        fontsize=8.8, fontweight="bold", color=MINT, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#0E2841", edgecolor=MINT, linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=MINT, lw=1.3, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    # Axes styling
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8, color=TEXT)
    ax.get_yticklabels()[ours_idx].set_fontweight("bold")
    ax.get_yticklabels()[ours_idx].set_color(MINT)

    ax.set_xlim(0, 92)
    ax.set_xticks(range(0, 91, 15))
    ax.set_xticklabels([f"{x}%" for x in range(0, 91, 15)], fontsize=9.5, color=MUTED)
    ax.set_xlabel("Area-Weighted Surface Coverage at Viewing Cosine ≥ 0.70 (%)",
                  fontsize=10.5, fontweight="bold", color=TEXT, labelpad=8)

    ax.xaxis.grid(True, color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", colors=MUTED, length=4)

    # Title & subtitle
    ax.set_title("Strict-Angle Surface Coverage (cos ≥ 0.70)",
                 fontsize=13.5, fontweight="bold", color=TEXT, loc="left", pad=22)
    ax.text(0.0, 1.022, subtitle, transform=ax.transAxes,
            fontsize=8.9, color=MUTED, ha="left", va="bottom")

    # Compact legend at bottom
    legend_handles = [
        Patch(facecolor=MINT, edgecolor="#D1FAE5", label="GeoMVP (ours)"),
        Patch(facecolor=CYAN, label="Uniform sphere peers"),
    ]
    if any(r == "weak" for r in roles):
        legend_handles.append(Patch(facecolor=SLATE, label="Random / Ring rigs"))
    legend_handles.append(Patch(facecolor=AMBER, label="Fixed 6-view"))

    ax.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.48, -0.22),
        ncol=len(legend_handles), frameon=False, fontsize=8.8,
        labelcolor=TEXT, handlelength=1.2, columnspacing=1.2,
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[+] Saved Figure 8 -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Figure 8: Coverage bar chart at cos >= 0.70")
    ap.add_argument("--source", choices=["paper", "csv"], default="paper",
                    help="paper = Table 1 values matching poster KPIs; csv = local results/study_full.csv")
    ap.add_argument("--study-csv", default=os.path.join("results", "study_full.csv"))
    ap.add_argument("--fixed-csv", default=os.path.join("results", "fixed_budgets.csv"))
    ap.add_argument("--wide", action="store_true", help="Use wider 16:10 landscape aspect ratio")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig8_coverage_bar.png"))
    args = ap.parse_args()

    if args.source == "paper":
        rows, ceiling, delta_fib, subtitle = load_paper_table1()
    else:
        rows, ceiling, delta_fib, subtitle = load_csv_data(args.study_csv, args.fixed_csv)

    print(f"\n[Fig 8] Source: {args.source} | Gain vs Fibonacci: +{delta_fib:.2f} pp")
    for lbl, cams, val, _ in rows:
        print(f"  {lbl:20s} ({cams:4.1f} cams): {val:5.2f}%")

    plot_coverage_bar(rows, ceiling, delta_fib, subtitle, args.out, wide=args.wide)


if __name__ == "__main__":
    main()