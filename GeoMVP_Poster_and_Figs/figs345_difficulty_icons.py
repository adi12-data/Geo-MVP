#!/usr/bin/env python3
"""
figs345_difficulty_icons.py
---------------------------
Figures 3, 4 & 5 (Poster): Three matching icon-scale vector illustrations for
the "Why is view planning difficult?" panel, styled for the #101B2D dark-navy
poster background.

Outputs (300 DPI PNGs in poster_figs/):
  - fig3_geometry_blind.png   (Geometry-blind uniform distribution)
  - fig4_grazing_angle.png    (Grazing-angle observations)
  - fig5_redundant_views.png  (Redundant viewpoints)

Usage (from repo root):
  python poster_figs/figs345_difficulty_icons.py
  python poster_figs/figs345_difficulty_icons.py --square
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Arc

# ── Poster Palette (matches Powerpoint_Poster_draft.pdf & Figs 1–10) ─────────
BG      = "#101B2D"
PILL_BG = "#0E2841"
MESH_F  = "#2A3F5F"
MESH_E  = "#94A3B8"
TEXT    = "#F1F5F9"
CYAN    = "#7DD3FC"
MINT    = "#84E291"
ORANGE  = "#F97316"
AMBER   = "#FBBF24"
RED     = "#EF4444"
CORAL   = "#FB7185"
VIOLET  = "#C084FC"


def _configure_fonts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    })


def draw_camera_wedge(ax, pos, target, color, size=0.18, half_angle_deg=22,
                      alpha_fill=0.14, draw_fov=True, fov_len=0.65):
    """Minimalist camera frustum glyph + soft FOV cone pointing toward target."""
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    d = target - pos
    dist = float(np.linalg.norm(d))
    if dist < 1e-8:
        return
    u = d / dist
    n = np.array([-u[1], u[0]])

    if draw_fov:
        rad = np.radians(half_angle_deg)
        w_half = fov_len * np.tan(rad)
        p_l = pos + u * fov_len + n * w_half
        p_r = pos + u * fov_len - n * w_half
        cone = Polygon([pos, p_l, p_r], closed=True,
                       facecolor=color, edgecolor="none", alpha=alpha_fill, zorder=2)
        ax.add_patch(cone)
        ax.plot([pos[0], p_l[0]], [pos[1], p_l[1]], color=color, lw=0.9, alpha=0.45, zorder=2)
        ax.plot([pos[0], p_r[0]], [pos[1], p_r[1]], color=color, lw=0.9, alpha=0.45, zorder=2)

    base_c = pos + u * size
    hw = size * 0.62
    tri = Polygon([pos, base_c + n * hw, base_c - n * hw], closed=True,
                  facecolor=color, edgecolor=BG, linewidth=0.9, zorder=6)
    ax.add_patch(tri)
    dot = Circle(pos, radius=size * 0.24, facecolor=TEXT, edgecolor=color, linewidth=1.2, zorder=7)
    ax.add_patch(dot)


def save_icon(fig, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[+] Saved -> {out_path}")


def render_fig3_geometry_blind(out_path, square=False):
    """Fig 3: Uniform ring ignores local concavity -> missed inner cavity."""
    figsize = (3.6, 3.6) if square else (4.2, 3.0)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Concave U-shaped object with an internal recess
    obj_pts = np.array([
        [-0.48, -0.42],
        [ 0.48, -0.42],
        [ 0.48,  0.38],
        [ 0.26,  0.38],
        [ 0.20, -0.10],
        [-0.20, -0.10],
        [-0.26,  0.38],
        [-0.48,  0.38],
    ])
    ax.add_patch(Polygon(obj_pts, closed=True, facecolor=MESH_F, edgecolor=MESH_E, lw=1.8, zorder=3))

    # Highlight occluded concave walls in red
    ax.plot([-0.26, -0.20, 0.20, 0.26], [0.36, -0.10, -0.10, 0.36],
            color=RED, lw=3.8, solid_capstyle="round", zorder=4)
    ax.text(0.0, 0.08, "Missed\ncavity", color=CORAL, fontsize=9.2,
            fontweight="bold", ha="center", va="center", zorder=5)

    # Dashed uniform circular rig
    R = 1.02
    ax.add_patch(Circle((0.0, 0.0), R, facecolor="none", edgecolor=CYAN,
                        lw=1.25, ls="--", alpha=0.55, zorder=1))

    # 8 evenly spaced uniform cameras (offset so none looks directly down the cavity)
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False) + np.pi / 8.0
    for a in angles:
        pos = np.array([R * np.cos(a), R * np.sin(a)])
        draw_camera_wedge(ax, pos, np.array([0.0, 0.0]), CYAN,
                          size=0.16, half_angle_deg=18, alpha_fill=0.09, draw_fov=True, fov_len=0.52)

    ax.set_aspect("equal")
    if square:
        ax.set_xlim(-1.32, 1.32)
        ax.set_ylim(-1.32, 1.32)
    else:
        ax.set_xlim(-1.62, 1.62)
        ax.set_ylim(-1.16, 1.16)
    ax.axis("off")
    save_icon(fig, out_path)


def render_fig4_grazing_angle(out_path, square=False):
    """Fig 4: Oblique viewing ray vs. surface normal -> large theta, low cos(theta)."""
    figsize = (3.6, 3.6) if square else (4.2, 3.0)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Curved surface silhouette
    xs = np.linspace(-1.15, 1.15, 120)
    ys = -0.42 - 0.10 * (xs ** 2)
    ax.fill_between(xs, ys - 0.30, ys, color=MESH_F, alpha=0.95, zorder=2)
    ax.plot(xs, ys, color=MESH_E, lw=2.2, zorder=3)

    # Highlighted grazing patch around contact point
    px = np.linspace(-0.38, 0.38, 40)
    py = -0.42 - 0.10 * (px ** 2)
    ax.plot(px, py, color=ORANGE, lw=4.5, solid_capstyle="round", zorder=4)

    hit = np.array([0.0, -0.42])
    ax.scatter([hit[0]], [hit[1]], s=48, color=ORANGE, edgecolor=TEXT, lw=1.0, zorder=8)

    # Surface normal arrow (mint)
    normal_end = hit + np.array([0.0, 1.14])
    ax.annotate("", xy=normal_end, xytext=hit,
                arrowprops=dict(arrowstyle="-|>", color=MINT, lw=2.4, mutation_scale=15), zorder=6)
    ax.text(hit[0] - 0.08, normal_end[1] - 0.05, "n̂", color=MINT, fontsize=13.0,
            fontweight="bold", ha="right", va="top")

    # Oblique viewing camera at 70 deg from normal
    theta_deg = 70.0
    theta_rad = np.radians(theta_deg)
    cam_pos = hit + 1.26 * np.array([np.sin(theta_rad), np.cos(theta_rad)])

    ax.annotate("", xy=hit + 0.07 * np.array([np.sin(theta_rad), np.cos(theta_rad)]),
                xytext=cam_pos,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.1, ls="--", mutation_scale=14),
                zorder=5)
    draw_camera_wedge(ax, cam_pos, hit, ORANGE, size=0.22,
                      half_angle_deg=15, alpha_fill=0.14, draw_fov=True, fov_len=0.72)

    # Angle arc between normal (90 deg) and oblique ray (20 deg)
    ax.add_patch(Arc(hit, width=0.78, height=0.78, angle=0.0,
                     theta1=90.0 - theta_deg, theta2=90.0, color=AMBER, lw=2.2, zorder=5))
    mid_a = np.radians(90.0 - theta_deg / 2.0)
    ax.text(hit[0] + 0.56 * np.cos(mid_a), hit[1] + 0.56 * np.sin(mid_a),
            "θ", color=AMBER, fontsize=12.5, fontweight="bold", ha="center", va="center")

    # Quality badge
    ax.text(-1.26, 0.78, "cos θ < 0.40\nLow quality", color=ORANGE, fontsize=9.6,
            fontweight="bold", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PILL_BG, edgecolor=ORANGE, lw=1.15))

    ax.set_aspect("equal")
    if square:
        ax.set_xlim(-1.38, 1.44)
        ax.set_ylim(-1.12, 1.18)
    else:
        ax.set_xlim(-1.42, 1.46)
        ax.set_ylim(-0.86, 0.98)
    ax.axis("off")
    save_icon(fig, out_path)


def render_fig5_redundant_views(out_path, square=False):
    """Fig 5: Clustered views overlap on one patch while the far side stays poorly observed."""
    figsize = (3.6, 3.6) if square else (4.2, 3.0)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Organic closed object silhouette
    th = np.linspace(0, 2 * np.pi, 160)
    r = 0.47 + 0.06 * np.cos(2 * th) + 0.04 * np.sin(3 * th)
    ox = r * np.cos(th)
    oy = -0.05 + r * np.sin(th)
    ax.add_patch(Polygon(np.column_stack([ox, oy]), closed=True,
                         facecolor=MESH_F, edgecolor=MESH_E, lw=1.8, zorder=3))

    # Over-covered left surface patch (cyan glow)
    m_over = (th >= np.radians(105)) & (th <= np.radians(215))
    ax.plot(ox[m_over], oy[m_over], color=CYAN, lw=4.5, solid_capstyle="round", zorder=4)

    # Under-observed right surface patch (red glow)
    for m_miss in (th <= np.radians(35), th >= np.radians(285)):
        ax.plot(ox[m_miss], oy[m_miss], color=RED, lw=4.2, solid_capstyle="round", zorder=4)

    # Three clustered cameras all viewing the same left patch
    target_patch = np.array([-0.34, -0.05])
    for a_deg, col in ((132, CYAN), (160, VIOLET), (188, CYAN)):
        a = np.radians(a_deg)
        pos = np.array([1.14 * np.cos(a), -0.05 + 1.02 * np.sin(a)])
        draw_camera_wedge(ax, pos, target_patch, col, size=0.18,
                          half_angle_deg=24, alpha_fill=0.22, draw_fov=True, fov_len=0.94)

    # Compact status pills
    ax.text(-0.92, 0.88, "3× overlap", color=CYAN, fontsize=9.5, fontweight="bold",
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=PILL_BG, edgecolor=CYAN, lw=1.05))
    ax.text(0.94, -0.05, "Poorly\nobserved", color=CORAL, fontsize=9.3, fontweight="bold",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=PILL_BG, edgecolor=RED, lw=1.05))

    ax.set_aspect("equal")
    if square:
        ax.set_xlim(-1.42, 1.42)
        ax.set_ylim(-1.42, 1.42)
    else:
        ax.set_xlim(-1.52, 1.52)
        ax.set_ylim(-1.08, 1.08)
    ax.axis("off")
    save_icon(fig, out_path)


def main():
    ap = argparse.ArgumentParser(description="Figures 3, 4 & 5: View-planning difficulty icons")
    ap.add_argument("--square", action="store_true", help="Output 1:1 square (3.6x3.6 in) instead of 1.40:1 box ratio")
    ap.add_argument("--out-dir", default="poster_figs")
    args = ap.parse_args()

    _configure_fonts()
    render_fig3_geometry_blind(os.path.join(args.out_dir, "fig3_geometry_blind.png"), square=args.square)
    render_fig4_grazing_angle(os.path.join(args.out_dir, "fig4_grazing_angle.png"), square=args.square)
    render_fig5_redundant_views(os.path.join(args.out_dir, "fig5_redundant_views.png"), square=args.square)
    print("\n[+] All three difficulty icons generated.")


if __name__ == "__main__":
    main()