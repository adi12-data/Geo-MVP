#!/usr/bin/env python3
"""
fig9_budget_vs_coverage.py
--------------------------
Figure 9 (Poster): Camera budget vs. strict-angle surface coverage (cos >= 0.70),
styled for the #101B2D dark-navy poster theme.

Reads directly from your local results CSVs:
  - results/fixed_budgets_curve.csv
  - results/fixed_budgets_vs_planner.csv
  - results/fixed_budgets.csv  (for the 300-camera Fibonacci ceiling)

Key visual message:
  Higher strict-angle coverage does not require proportionally more cameras —
  uniform sampling hits steep diminishing returns after ~24 cameras, whereas
  GeoMVP reaches 98% of the 300-camera ceiling at 47.9 cameras (beating 64-cam
  Fibonacci with 25% fewer views) and prunes 15.6% of views with 0.0 pp loss.

Usage (from repo root):
  python poster_figs/fig9_budget_vs_coverage.py
  python poster_figs/fig9_budget_vs_coverage.py --wide
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Poster Palette (matches Powerpoint_Poster_draft.pdf & Fig 8) ─────────────
BG       = "#101B2D"
PANEL    = "#142238"
SHADE    = "#172842"
GRID     = "#243550"
SPINE    = "#334866"
TEXT     = "#F1F5F9"
MUTED    = "#94A3B8"
MINT     = "#84E291"   # GeoMVP highlight
CYAN     = "#7DD3FC"   # Fixed-budget Fibonacci curve
FPS_COL  = "#94A3B8"   # Fixed-budget FPS curve
AMBER    = "#FBBF24"   # Unpruned -> Pruned shift
CEIL_COL = "#CBD5E1"   # 300-camera Fibonacci ceiling


def resolve_csv(explicit_path, filename):
    for p in (explicit_path, os.path.join("results", filename), filename):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find '{filename}' in results/ or current directory.")


def load_data(curve_csv, vsp_csv, fixed_csv):
    curve = pd.read_csv(curve_csv)
    vsp = pd.read_csv(vsp_csv)
    fb = pd.read_csv(fixed_csv)

    cov_col = "coverage_cos>=0.70"
    fib = curve[curve["method"] == "fibonacci"].sort_values("budget").reset_index(drop=True)
    fps = curve[curve["method"] == "fps"].sort_values("budget").reset_index(drop=True)

    ceil_rows = fb[fb["method"] == "fibonacci_ceiling"]
    ceiling = float(ceil_rows[cov_col].mean()) if len(ceil_rows) else None

    geo_row = vsp[vsp["planner_variant"] == "proposed_area_floor"].iloc[0]
    unp_row = vsp[vsp["planner_variant"] == "ablation_no_pruning"].iloc[0]

    geo = (float(geo_row["mean_cams"]), float(geo_row["cos>=0.70"]))
    unp = (float(unp_row["mean_cams"]), float(unp_row["cos>=0.70"]))

    return fib, fps, ceiling, geo, unp, cov_col


def plot_budget_vs_coverage(fib, fps, ceiling, geo, unp, cov_col, out_path, wide=False):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 1.0,
    })

    # Matches Fig 8's exact 1.14:1 box in Experimental Evaluation
    figsize = (9.2, 5.4) if wide else (7.2, 6.3)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    geo_x, geo_y = geo
    unp_x, unp_y = unp
    fib_at_geo = float(np.interp(geo_x, fib["budget"].values, fib[cov_col].values))
    fib24 = float(fib[fib["budget"] == 24][cov_col].iloc[0])
    fib64 = float(fib[fib["budget"] == 64][cov_col].iloc[0])
    dim_gain = fib64 - fib24
    cam_cut_pct = 100.0 * (1.0 - geo_x / unp_x)
    less_than_64_pct = 100.0 * (1.0 - geo_x / 64.0)

    # 1. Shaded diminishing-returns zone (24 -> 64 cameras)
    ax.axvspan(24, 66.5, color=SHADE, alpha=0.60, zorder=0)
    ax.text(
        45.2, 58.2,
        f"Uniform diminishing returns\n24 → 64 cams (+40 cams): only +{dim_gain:.1f} pp",
        color=MUTED, fontsize=8.5, ha="center", va="bottom", style="italic", zorder=2,
    )

    # 2. 300-camera dense Fibonacci ceiling
    if ceiling is not None:
        ax.axhline(ceiling, color=CEIL_COL, linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)
        ax.text(
            65.5, ceiling + 0.35,
            f"300-cam Fibonacci ceiling ({ceiling:.1f}%)",
            color=CEIL_COL, fontsize=8.6, ha="right", va="bottom", fontweight="semibold", zorder=3,
        )

    # 3. Fixed-budget uniform baseline curves
    ax.plot(
        fib["budget"], fib[cov_col], "-o", color=CYAN, lw=2.4, ms=5.8,
        mfc=BG, mew=1.8, label="Fibonacci (fixed budget)", zorder=3,
    )
    ax.plot(
        fps["budget"], fps[cov_col], "--s", color=FPS_COL, lw=1.7, ms=4.5,
        mfc=BG, mew=1.4, alpha=0.85, label="FPS (fixed budget)", zorder=3,
    )

    # 4. Vertical gain bracket from interpolated Fibonacci curve to GeoMVP
    ax.vlines(geo_x, fib_at_geo, geo_y, color=MINT, linestyles=":", lw=1.7, zorder=4)
    ax.text(
        geo_x + 1.1, (fib_at_geo + geo_y) / 2.0 - 0.15,
        f"+{geo_y - fib_at_geo:.1f} pp",
        color=MINT, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=5,
    )

    # 5. Horizontal pruning arrow: Unpruned -> Area-Floor GeoMVP (same coverage, fewer cams)
    ax.annotate(
        "", xy=(geo_x + 1.5, geo_y), xytext=(unp_x - 1.3, unp_y),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.8, mutation_scale=13),
        zorder=5,
    )
    ax.text(
        (geo_x + unp_x) / 2.0 + 1.8, unp_y + 0.42,
        f"−{cam_cut_pct:.1f}% cams, 0.0 pp loss",
        color=AMBER, fontsize=8.2, fontweight="bold", ha="center", va="bottom", zorder=6,
    )

    # 6. Highlight points: Unpruned GeoMVP & Final Area-Floor GeoMVP
    ax.scatter(
        [unp_x], [unp_y], s=95, facecolors=BG, edgecolors=AMBER, linewidths=2.1,
        label=f"GeoMVP unpruned ({unp_x:.1f} cams)", zorder=6,
    )
    ax.scatter(
        [geo_x], [geo_y], s=290, marker="*", color=MINT, edgecolors="#0B1320", linewidths=0.9,
        label=f"GeoMVP ({geo_x:.1f} cams)", zorder=7,
    )

    # 7. Hero callout pill driving the non-proportional scaling message
    pct_ceil = 100.0 * geo_y / ceiling if ceiling else 0.0
    factor_ceil = 300.0 / geo_x
    callout_lines = [
        f"GeoMVP: {geo_y:.1f}% at {geo_x:.1f} cams",
        f"{pct_ceil:.0f}% of 300-cam ceiling ({factor_ceil:.1f}× fewer cams)" if ceiling else "",
        f"Beats 64-cam Fibonacci with {less_than_64_pct:.0f}% fewer cams",
    ]
    callout_text = "\n".join(line for line in callout_lines if line)
    ax.annotate(
        callout_text,
        xy=(geo_x - 0.9, geo_y + 0.05),
        xytext=(21.8, 74.7),
        fontsize=8.3, fontweight="bold", color=MINT, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0E2841", edgecolor=MINT, lw=1.25),
        arrowprops=dict(arrowstyle="->", color=MINT, lw=1.35, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    # 8. Axes, ticks & grid
    ax.set_xlim(5.5, 66.5)
    ax.set_ylim(57.2, 79.4)
    ax.set_xticks([8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_xticklabels([str(x) for x in [8, 16, 24, 32, 40, 48, 56, 64]], fontsize=9.5, color=MUTED)
    ax.set_yticks(range(60, 80, 5))
    ax.set_yticklabels([f"{y}%" for y in range(60, 80, 5)], fontsize=9.5, color=MUTED)

    ax.set_xlabel("Mean Camera Budget per Mesh", fontsize=10.5, fontweight="bold", color=TEXT, labelpad=8)
    ax.set_ylabel("Strict-Angle Coverage at cos ≥ 0.70 (%)", fontsize=10.5, fontweight="bold", color=TEXT, labelpad=8)

    ax.grid(True, color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(colors=MUTED, length=4)

    # 9. Title & subtitle
    ax.set_title("Camera Budget vs. Strict-Angle Coverage",
                 fontsize=13.5, fontweight="bold", color=TEXT, loc="left", pad=22)
    ax.text(
        0.0, 1.022,
        "Higher coverage does not require proportionally more cameras (400 ModelNet40 meshes)",
        transform=ax.transAxes, fontsize=8.8, color=MUTED, ha="left", va="bottom",
    )

    # 10. Clean bottom legend (matches Fig 8 styling)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.48, -0.24),
        ncol=2, frameon=False, fontsize=8.8,
        labelcolor=TEXT, handlelength=1.8, columnspacing=1.5,
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[+] Saved Figure 9 -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Figure 9: Camera budget vs. surface coverage (cos >= 0.70)")
    ap.add_argument("--curve-csv", default=None)
    ap.add_argument("--vsp-csv", default=None)
    ap.add_argument("--fixed-csv", default=None)
    ap.add_argument("--wide", action="store_true", help="Use wider 16:10 landscape aspect ratio")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig9_budget_vs_coverage.png"))
    args = ap.parse_args()

    curve_csv = resolve_csv(args.curve_csv, "fixed_budgets_curve.csv")
    vsp_csv   = resolve_csv(args.vsp_csv,   "fixed_budgets_vs_planner.csv")
    fixed_csv = resolve_csv(args.fixed_csv, "fixed_budgets.csv")

    fib, fps, ceiling, geo, unp, cov_col = load_data(curve_csv, vsp_csv, fixed_csv)

    print(f"\n[Fig 9] Loaded local CSVs (400 ModelNet40 meshes, cos >= 0.70):")
    print(f"  GeoMVP (area_floor) : {geo[0]:.2f} cams -> {geo[1]:.2f}%")
    print(f"  GeoMVP (unpruned)   : {unp[0]:.2f} cams -> {unp[1]:.2f}% (pruning saves {(1 - geo[0]/unp[0])*100:.1f}% cams)")
    print(f"  Fibonacci @ 64 cams : {float(fib[fib['budget']==64][cov_col].iloc[0]):.2f}%")
    if ceiling is not None:
        print(f"  Fibonacci @ 300 cams: {ceiling:.2f}% (GeoMVP reaches {100*geo[1]/ceiling:.1f}% of ceiling)")

    plot_budget_vs_coverage(fib, fps, ceiling, geo, unp, cov_col, args.out, wide=args.wide)


if __name__ == "__main__":
    main()