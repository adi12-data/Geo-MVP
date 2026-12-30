#!/usr/bin/env python3
"""
fig6_curvature_heatmap.py
-------------------------
Figure 6 (Poster): Full-object vertex curvature / normal-variation proxy (kappa_v)
heatmap on flower_pot_0003.off, styled for the #101B2D dark-navy poster theme.

Usage (from repo root):
  python poster_figs/fig6_curvature_heatmap.py
"""

import os
import json
import argparse
import importlib.util
import numpy as np
import open3d as o3d
import matplotlib
from PIL import Image, ImageDraw, ImageFont

# ── Poster Palette (#101B2D navy from Powerpoint_Poster_draft.pdf) ───────────
BG_RGB_01 = np.array([16, 27, 45], dtype=np.float64) / 255.0

DEFAULT_VIEW = {
    "front": [0.72, -0.52, 0.46],
    "lookat": [0.0, 0.0, 0.0],
    "up": [0.0, 0.0, 1.0],
    "zoom": 0.92,
}

CMAP_RANGE = {
    "plasma":  (0.16, 0.98),
    "inferno": (0.22, 0.96),
    "magma":   (0.22, 0.96),
    "viridis": (0.14, 0.98),
}


def load_local_module(candidates, mod_name):
    for p in candidates:
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location(mod_name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find {mod_name} in: {candidates}")


def sample_colormap(values: np.ndarray, cmap_name: str = "plasma", gamma: float = 1.0) -> np.ndarray:
    lo, hi = CMAP_RANGE.get(cmap_name, (0.15, 0.98))
    cmap = matplotlib.colormaps[cmap_name]
    v = np.clip(values, 0.0, 1.0)
    if gamma != 1.0:
        v = np.power(v, gamma)
    mapped = lo + v * (hi - lo)
    return cmap(mapped)[:, :3].astype(np.float64)


def build_curvature_mesh(mesh: o3d.geometry.TriangleMesh, vertex_curv: np.ndarray,
                         cmap_name: str, gamma: float) -> o3d.geometry.TriangleMesh:
    vis_mesh = o3d.geometry.TriangleMesh(mesh)
    vis_mesh.compute_vertex_normals()
    colors = sample_colormap(vertex_curv, cmap_name=cmap_name, gamma=gamma)
    vis_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    return vis_mesh


def compute_framed_view(mesh, base_view, zoom, shift_left=0.14, shift_down=0.04):
    """Centers the entire mesh with comfortable padding, nudged clear of the colorbar & pill."""
    center = np.asarray(mesh.get_axis_aligned_bounding_box().get_center(), dtype=float)
    front = np.asarray(base_view["front"], dtype=float)
    front /= np.linalg.norm(front)

    up = np.asarray(base_view["up"], dtype=float)
    up /= np.linalg.norm(up)

    right = np.cross(up, front)
    rlen = np.linalg.norm(right)
    if rlen < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= rlen
    true_up = np.cross(front, right)
    true_up /= np.linalg.norm(true_up)

    lookat = center + shift_left * right + shift_down * true_up
    return {
        "front": front.tolist(),
        "lookat": lookat.tolist(),
        "up": true_up.tolist(),
        "zoom": float(zoom),
    }


def render_to_png(geoms, out_path, width, height, view):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="GeoMVP Fig 6 Curvature Heatmap", width=width, height=height, visible=True)
    for g in geoms:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.background_color = BG_RGB_01
    opt.mesh_show_back_face = True
    opt.light_on = True

    ctr = vis.get_view_control()
    ctr.set_lookat(view["lookat"])
    ctr.set_front(view["front"])
    ctr.set_up(view["up"])
    ctr.set_zoom(view["zoom"])

    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(out_path, do_render=True)
    vis.destroy_window()


def add_heatmap_overlay(img_path, mean_curv, tau_overlap, cmap_name, gamma):
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def load_font(size, bold=True):
        candidates = (
            ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arial.ttf")
            if bold else
            ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf")
        )
        for fname in candidates:
            try:
                return ImageFont.truetype(fname, size)
            except OSError:
                continue
        return ImageFont.load_default()

    font_badge = load_font(max(20, int(H * 0.025)), bold=True)
    font_cb_title = load_font(max(19, int(H * 0.024)), bold=True)
    font_cb_tick = load_font(max(17, int(H * 0.021)), bold=False)

    # ── Top-left stat pill ────────────────────────────────────────────────────
    badge_text = f"Mean κ̄ = {mean_curv:.3f}   |   τ_overlap = {tau_overlap:.2f}"
    pad_x, pad_y = 18, 11
    bb = draw.textbbox((0, 0), badge_text, font=font_badge)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle(
        [24, 22, 24 + tw + 2 * pad_x, 22 + th + 2 * pad_y],
        radius=12, fill=(14, 40, 65, 228), outline=(251, 191, 36, 185), width=2,
    )
    draw.text((24 + pad_x, 22 + pad_y - 2), badge_text, fill=(241, 245, 249, 255), font=font_badge)

    # ── Vertical colorbar on the right ────────────────────────────────────────
    cb_w = max(24, int(W * 0.024))
    cb_h = int(H * 0.56)
    cb_x0 = W - int(W * 0.135)
    cb_y0 = (H - cb_h) // 2 + int(H * 0.03)
    cb_x1 = cb_x0 + cb_w
    cb_y1 = cb_y0 + cb_h

    card_pad_l, card_pad_r = 18, int(W * 0.095)
    card_pad_t, card_pad_b = 46, 26
    draw.rounded_rectangle(
        [cb_x0 - card_pad_l, cb_y0 - card_pad_t, cb_x1 + card_pad_r, cb_y1 + card_pad_b],
        radius=14, fill=(12, 21, 36, 200), outline=(51, 65, 85, 140), width=1,
    )

    cb_title = "κᵥ" if gamma == 1.0 else f"κᵥ (γ={gamma:g})"
    tbb = draw.textbbox((0, 0), cb_title, font=font_cb_title)
    draw.text(
        (cb_x0 + (cb_w - (tbb[2] - tbb[0])) // 2, cb_y0 - (tbb[3] - tbb[1]) - 16),
        cb_title, fill=(241, 245, 249, 255), font=font_cb_title,
    )

    vals = np.linspace(1.0, 0.0, cb_h)
    rgbs = (sample_colormap(vals, cmap_name=cmap_name, gamma=gamma) * 255.0).astype(np.uint8)
    for row_idx in range(cb_h):
        r, g, b = int(rgbs[row_idx, 0]), int(rgbs[row_idx, 1]), int(rgbs[row_idx, 2])
        draw.line([(cb_x0, cb_y0 + row_idx), (cb_x1, cb_y0 + row_idx)], fill=(r, g, b, 255))

    draw.rectangle([cb_x0, cb_y0, cb_x1, cb_y1], outline=(148, 163, 184, 180), width=1)

    ticks = [
        (1.00, "1.0  Sharp"),
        (0.75, "0.75"),
        (0.50, "0.50"),
        (0.25, "0.25"),
        (0.00, "0.0  Flat"),
    ]
    for val, lbl in ticks:
        ty = int(cb_y0 + (1.0 - val) * (cb_h - 1))
        draw.line([(cb_x1, ty), (cb_x1 + 7, ty)], fill=(203, 213, 225, 230), width=2)
        lbb = draw.textbbox((0, 0), lbl, font=font_cb_tick)
        lh = lbb[3] - lbb[1]
        draw.text((cb_x1 + 12, ty - lh // 2 - 2), lbl, fill=(226, 232, 240, 255), font=font_cb_tick)

    Image.alpha_composite(img, overlay).convert("RGB").save(img_path)


def main():
    ap = argparse.ArgumentParser(description="Figure 6: Full-object curvature heatmap (kappa_v)")
    ap.add_argument("--mesh", default=os.path.join("ModelNet40", "flower_pot", "train", "flower_pot_0003.off"))
    ap.add_argument("--cmap", choices=list(CMAP_RANGE.keys()), default="plasma")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1500)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--portrait", action="store_true")
    ap.add_argument("--view-file", default="poster_view.json")
    ap.add_argument("--zoom", type=float, default=0.92,
                    help="Direct Open3D zoom for full-mesh framing (larger = further back)")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig6_curvature_heatmap.png"))
    ap.add_argument("--planner-path", default=None)
    args = ap.parse_args()

    if args.portrait:
        args.width, args.height = 1100, 1400

    ts = load_local_module([args.planner_path, "geomvp/planner.py", "planner.py"], "planner")

    mesh, _ = ts.load_mesh(args.mesh, check_self_intersections=False, aggressive_cleanup=False)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    mesh = ts.normalize_mesh(mesh)

    vertex_curv = ts.compute_vertex_curvature(mesh)
    mean_curv = float(np.mean(vertex_curv))
    tau_overlap = float(np.clip(0.95 - 0.5 * mean_curv, 0.70, 0.95))

    print(f"\n[Fig 6] Mesh: {args.mesh}")
    print(f"  mean(kappa_v) = {mean_curv:.4f}  ->  tau_overlap = {tau_overlap:.4f}")

    curv_mesh = build_curvature_mesh(mesh, vertex_curv, cmap_name=args.cmap, gamma=args.gamma)

    if os.path.exists(args.view_file):
        with open(args.view_file, "r") as f:
            base_view = json.load(f)
    else:
        base_view = dict(DEFAULT_VIEW)

    shift_left = 0.0 if args.no_overlay else 0.14
    shift_down = 0.0 if args.no_overlay else 0.04
    view = compute_framed_view(curv_mesh, base_view, zoom=args.zoom,
                               shift_left=shift_left, shift_down=shift_down)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    render_to_png([curv_mesh], args.out, args.width, args.height, view)
    if not args.no_overlay:
        add_heatmap_overlay(args.out, mean_curv, tau_overlap, cmap_name=args.cmap, gamma=args.gamma)

    print(f"[+] Saved Figure 6 -> {args.out}\n")


if __name__ == "__main__":
    main()