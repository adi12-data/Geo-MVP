#!/usr/bin/env python3
"""
fig1_uniform_render.py
----------------------
Figure 1 (Poster): Equal-budget Uniform Fibonacci render on flower_pot_0003.off.
Automatically reads GeoMVP's exact camera count N from the Fig 2 plan cache so
Fig 1 and Fig 2 are strictly budget-matched (N == N).

Run order (from repo root):
  1) python poster_figs/fig2_geomvp_render.py --plan-only
  2) python poster_figs/fig1_uniform_render.py --calibrate
  3) python poster_figs/fig2_geomvp_render.py
"""

import os
import json
import argparse
import importlib.util
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

# ── Poster Palette (#101B2D navy from Powerpoint_Poster_draft.pdf) ───────────
BG_RGB_01 = np.array([16, 27, 45], dtype=np.float64) / 255.0

TIER_COLORS = {
    -1: [0.278, 0.333, 0.412],  # Insignificant (#475569)
     0: [0.937, 0.267, 0.267],  # Missed: cos == 0          (#EF4444)
     1: [0.976, 0.451, 0.086],  # Grazing: 0 < cos < 0.60   (#F97316)
     2: [0.984, 0.749, 0.141],  # Acceptable: 0.60..0.70    (#FBBF24)
     3: [0.204, 0.827, 0.600],  # High quality: cos >= 0.70 (#34D399)
}

UNIFORM_CAM_COLOR = [0.490, 0.827, 0.988]   # Ice-cyan (#7DD3FC)
FRUSTUM_EDGE_COLOR = [0.340, 0.620, 0.820]  # Softer cyan

DEFAULT_VIEW = {
    "front": [0.72, -0.52, 0.46],
    "lookat": [0.0, 0.0, 0.0],
    "up": [0.0, 0.0, 1.0],
    "zoom": 0.64,
}


def load_local_module(candidates, mod_name):
    for p in candidates:
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location(mod_name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find {mod_name} in: {candidates}")


def fib_dirs(n: int) -> np.ndarray:
    i = np.arange(n, dtype=float)
    y = 1.0 - (i / float(max(n - 1, 1))) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    th = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.stack([np.cos(th) * r, y, np.sin(th) * r], axis=1)


def build_uniform_cameras(ts, bl, mode: str, n_cameras: int, radius: float):
    look_at = np.zeros(3)
    cams = []
    if mode == "fibonacci":
        for d in fib_dirs(n_cameras):
            eye = look_at + radius * d
            fwd = look_at - eye
            fwd /= np.linalg.norm(fwd)
            cams.append(ts.Camera(eye=eye, look_at=look_at, up=ts._safe_up(fwd), label="fibonacci"))
    elif mode == "dual_ring":
        per_ring = max(1, (n_cameras + 1) // 2)
        positions = bl.generate_dual_camera_rings(
            num_cameras_per_ring=per_ring, sphere_radius=radius, elevation_deg=60.0
        )
        for pos in positions:
            eye = np.asarray(pos, dtype=float)
            fwd = look_at - eye
            fwd /= np.linalg.norm(fwd)
            cams.append(ts.Camera(eye=eye, look_at=look_at, up=ts._safe_up(fwd), label="dual_ring"))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return cams


def evaluate_per_triangle(ts, scene, mesh, cameras, areas, sig_set, fov_deg, width_px, height_px, min_reach, max_vision):
    n_tris = len(mesh.triangles)
    best_cos = np.zeros(n_tris, dtype=np.float32)
    hit_counts = np.zeros(n_tris, dtype=np.int32)

    for cam in cameras:
        vis = ts.get_visible_triangles_with_quality(
            scene, mesh, cam, fov_deg, width_px, height_px,
            min_reach=min_reach, max_reach=max_vision,
        )
        if not vis:
            continue
        idx = np.fromiter(vis.keys(), dtype=np.int64, count=len(vis))
        val = np.fromiter(vis.values(), dtype=np.float32, count=len(vis))
        np.add.at(hit_counts, idx, 1)
        np.maximum.at(best_cos, idx, val)

    sig_arr = np.array(sorted(sig_set), dtype=np.int64)
    sig_areas = areas[sig_arr]
    total_area = float(sig_areas.sum())
    seen = hit_counts[sig_arr] > 0
    cs = best_cos[sig_arr]

    metrics = {}
    for thr in (0.0, 0.4, 0.6, 0.7):
        mask = seen if thr <= 0.0 else (seen & (cs >= thr))
        metrics[thr] = 100.0 * float(sig_areas[mask].sum()) / total_area if total_area > 0 else 0.0

    return best_cos, hit_counts, metrics


def build_flat_tier_mesh(mesh, best_cos, hit_counts, sig_set):
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    n_tris = len(tris)

    flat_verts = verts[tris.reshape(-1)]
    flat_tris = np.arange(len(flat_verts), dtype=np.int32).reshape(-1, 3)

    tiers = np.full(n_tris, -1, dtype=np.int32)
    sig_mask = np.zeros(n_tris, dtype=bool)
    sig_mask[list(sig_set)] = True

    seen = hit_counts > 0
    tiers[sig_mask & (~seen)] = 0
    tiers[sig_mask & seen & (best_cos < 0.60)] = 1
    tiers[sig_mask & seen & (best_cos >= 0.60) & (best_cos < 0.70)] = 2
    tiers[sig_mask & seen & (best_cos >= 0.70)] = 3

    face_colors = np.array([TIER_COLORS[t] for t in tiers], dtype=np.float64)
    vert_colors = np.repeat(face_colors, 3, axis=0)

    vis_mesh = o3d.geometry.TriangleMesh()
    vis_mesh.vertices = o3d.utility.Vector3dVector(flat_verts)
    vis_mesh.triangles = o3d.utility.Vector3iVector(flat_tris)
    vis_mesh.vertex_colors = o3d.utility.Vector3dVector(vert_colors)
    vis_mesh.compute_vertex_normals()
    return vis_mesh


def _cylinder_between(p0, p1, radius, color, resolution=6):
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if length < 1e-8:
        return None
    axis = v / length
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, axis)
    dot = float(np.clip(np.dot(z, axis), -1.0, 1.0))

    if np.linalg.norm(cross) < 1e-8:
        R = np.diag([1.0, -1.0, -1.0]) if dot < 0 else np.eye(3)
    else:
        k = cross / np.linalg.norm(cross)
        angle = np.arccos(dot)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=resolution, split=1)
    cyl.rotate(R, center=(0.0, 0.0, 0.0))
    cyl.translate((p0 + p1) * 0.5)
    cyl.paint_uniform_color(color)
    return cyl


def build_camera_rig_mesh(cameras, fov_deg=60.0, aspect=640 / 480, frustum_depth=0.14,
                          dot_radius=0.028, edge_radius=0.0042):
    combined = o3d.geometry.TriangleMesh()
    fov_rad = np.radians(fov_deg)
    half_h = frustum_depth * np.tan(fov_rad / 2.0)
    half_w = half_h * aspect

    for cam in cameras:
        eye = np.asarray(cam.eye, dtype=float)
        look_at = np.asarray(cam.look_at, dtype=float)
        up = np.asarray(cam.up, dtype=float)

        sph = o3d.geometry.TriangleMesh.create_sphere(radius=dot_radius, resolution=10)
        sph.translate(eye)
        sph.paint_uniform_color(UNIFORM_CAM_COLOR)
        combined += sph

        fwd = look_at - eye
        flen = np.linalg.norm(fwd)
        if flen < 1e-8:
            continue
        fwd /= flen
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-8:
            right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        right /= np.linalg.norm(right)
        true_up = np.cross(right, fwd)

        c = eye + fwd * frustum_depth
        tl = c - right * half_w + true_up * half_h
        tr = c + right * half_w + true_up * half_h
        br = c + right * half_w - true_up * half_h
        bl = c - right * half_w - true_up * half_h

        for a, b in ((eye, tl), (eye, tr), (eye, br), (eye, bl),
                     (tl, tr), (tr, br), (br, bl), (bl, tl)):
            cyl = _cylinder_between(a, b, edge_radius, FRUSTUM_EDGE_COLOR)
            if cyl is not None:
                combined += cyl

    combined.compute_vertex_normals()
    return combined


def calibrate_and_save_view(geoms, width, height, view_file):
    print("\n[CALIBRATE] Orbit/zoom so the orange/yellow grazing bands face you clearly, then press Q / close window.")
    vis = o3d.visualization.Visualizer()
    vis.create_window("Calibrate Poster View — Close window when ready", width=width, height=height)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = BG_RGB_01
    opt.mesh_show_back_face = True
    opt.light_on = True

    ctr = vis.get_view_control()
    ctr.set_front(DEFAULT_VIEW["front"])
    ctr.set_lookat(DEFAULT_VIEW["lookat"])
    ctr.set_up(DEFAULT_VIEW["up"])
    ctr.set_zoom(DEFAULT_VIEW["zoom"])

    vis.run()

    params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    E = params.extrinsic
    R = E[:3, :3]
    front = (-R[2, :]).tolist()
    up = (-R[1, :]).tolist()
    cam_pos = (-R.T @ E[:3, 3])
    dist = float(np.linalg.norm(cam_pos))
    zoom = float(np.clip(dist / 6.2, 0.30, 1.30))

    view = {"front": front, "lookat": [0.0, 0.0, 0.0], "up": up, "zoom": zoom}
    with open(view_file, "w") as f:
        json.dump(view, f, indent=2)
    vis.destroy_window()
    print(f"[+] Saved shared camera view -> {view_file}")
    return view


def render_to_png(geoms, out_path, width, height, view):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="GeoMVP Fig 1 Render", width=width, height=height, visible=True)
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


def add_poster_overlay(img_path, n_cams, cov70, mode_label):
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def load_font(size):
        for fname in ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
            try:
                return ImageFont.truetype(fname, size)
            except OSError:
                continue
        return ImageFont.load_default()

    font_badge = load_font(max(22, int(H * 0.026)))
    font_leg = load_font(max(19, int(H * 0.022)))

    badge_text = f"{mode_label}  |  {n_cams} cams  |  cos ≥ 0.70: {cov70:.1f}%"
    pad_x, pad_y = 20, 12
    bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle(
        [24, 22, 24 + tw + 2 * pad_x, 22 + th + 2 * pad_y],
        radius=12, fill=(14, 40, 65, 225), outline=(125, 211, 252, 175), width=2
    )
    draw.text((24 + pad_x, 22 + pad_y - 2), badge_text, fill=(241, 245, 249, 255), font=font_badge)

    legend_items = [
        ((52, 211, 153, 255), "High (≥0.70)"),
        ((251, 191, 36, 255), "Acceptable (0.60–0.70)"),
        ((249, 115, 22, 255), "Grazing (<0.60)"),
        ((239, 68, 68, 255),  "Missed"),
        ((125, 211, 252, 255), "Uniform camera"),
    ]
    bar_h = int(H * 0.068)
    draw.rectangle([0, H - bar_h, W, H], fill=(12, 21, 36, 235))

    dot_r = max(7, int(bar_h * 0.14))
    gap_item = int(W * 0.026)
    widths = []
    for _, lbl in legend_items:
        bb = draw.textbbox((0, 0), lbl, font=font_leg)
        widths.append(2 * dot_r + 10 + (bb[2] - bb[0]))
    total_w = sum(widths) + gap_item * (len(legend_items) - 1)
    x = (W - total_w) // 2
    cy = H - bar_h // 2

    for (col, lbl), iw in zip(legend_items, widths):
        draw.ellipse([x, cy - dot_r, x + 2 * dot_r, cy + dot_r], fill=col)
        bb = draw.textbbox((0, 0), lbl, font=font_leg)
        lh = bb[3] - bb[1]
        draw.text((x + 2 * dot_r + 10, cy - lh // 2 - 2), lbl, fill=(226, 232, 240, 255), font=font_leg)
        x += iw + gap_item

    Image.alpha_composite(img, overlay).convert("RGB").save(img_path)


def main():
    ap = argparse.ArgumentParser(description="Figure 1: Equal-budget uniform viewpoint sampling render")
    ap.add_argument("--mesh", default=os.path.join("ModelNet40", "flower_pot", "train", "flower_pot_0003.off"))
    ap.add_argument("--cache", default=os.path.join("poster_figs", "flower_pot_0003_plan_cache.json"),
                    help="Reads GeoMVP's exact camera count N from this cache when --n-cameras is omitted")
    ap.add_argument("--mode", choices=["fibonacci", "dual_ring"], default="fibonacci")
    ap.add_argument("--n-cameras", type=int, default=None, help="Override camera budget (default: auto-match cache)")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1120)
    ap.add_argument("--view-file", default="poster_view.json")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig1_uniform_sampling.png"))
    ap.add_argument("--planner-path", default=None)
    ap.add_argument("--baseline-path", default=None)
    args = ap.parse_args()

    # Auto-match GeoMVP's exact camera count from cache
    if args.n_cameras is None:
        if os.path.exists(args.cache):
            with open(args.cache, "r") as f:
                args.n_cameras = len(json.load(f)["proposed_area_floor"])
            print(f"[*] Matched camera budget from cache ({args.cache}): N = {args.n_cameras}")
        else:
            args.n_cameras = 27
            print(f"[!] Cache {args.cache} not found — defaulting to N = {args.n_cameras}. "
                  "Run fig2_geomvp_render.py --plan-only first for guaranteed exact match.")

    ts = load_local_module([args.planner_path, "geomvp/planner.py", "planner.py"], "planner")
    bl = load_local_module([args.baseline_path, "geomvp/baseline.py", "baseline.py"], "baseline")
    cfg = dict(ts.CONFIG)

    mesh, _ = ts.load_mesh(args.mesh, check_self_intersections=False, aggressive_cleanup=False)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    mesh = ts.normalize_mesh(mesh)

    aabb = mesh.get_axis_aligned_bounding_box()
    max_extent = float(np.asarray(aabb.get_extent()).max())
    fov_deg, w_px, h_px = cfg["fov_deg"], cfg["width_px"], cfg["height_px"]
    fov_rad = np.radians(fov_deg)
    aabb_standoff = (max_extent / 2.0) / np.tan(fov_rad / 2.0)
    max_place = (max_extent / 2.0) + aabb_standoff * 1.1
    min_reach = 0.02 * max_extent
    max_vision = max_place + max_extent

    areas = ts.compute_triangle_areas(mesh)
    dyn_min = max(float(np.sum(areas)) * 1e-7, 1e-12)
    avg_standoff = (min_reach + max_place) / 2.0
    pixel_size = (2.0 * avg_standoff * np.tan(fov_rad / 2.0)) / h_px
    resolvable = (areas / pixel_size ** 2) >= cfg["min_projected_pixels"]
    sig = {t for t in ts.get_significant_triangles(areas, dyn_min) if resolvable[t]}

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    cameras = build_uniform_cameras(ts, bl, args.mode, args.n_cameras, max_place)
    best_cos, hit_counts, metrics = evaluate_per_triangle(
        ts, scene, mesh, cameras, areas, sig, fov_deg, w_px, h_px, min_reach, max_vision
    )

    print(f"\n[Fig 1] Mesh: {args.mesh} | Mode: {args.mode} | Cameras: {len(cameras)}")
    for thr, val in metrics.items():
        print(f"  coverage_cos>={thr:.2f}: {val:.2f}%")

    vis_mesh = build_flat_tier_mesh(mesh, best_cos, hit_counts, sig)
    rig_mesh = build_camera_rig_mesh(cameras, fov_deg=fov_deg)
    geoms = [vis_mesh, rig_mesh]

    if args.calibrate:
        view = calibrate_and_save_view(geoms, args.width, args.height, args.view_file)
    elif os.path.exists(args.view_file):
        with open(args.view_file, "r") as f:
            view = json.load(f)
    else:
        view = DEFAULT_VIEW

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    render_to_png(geoms, args.out, args.width, args.height, view)
    if not args.no_overlay:
        label = "Uniform Fibonacci" if args.mode == "fibonacci" else "Dual-Ring (±60°)"
        add_poster_overlay(args.out, len(cameras), metrics[0.7], label)

    print(f"[+] Saved Figure 1 -> {args.out}\n")


if __name__ == "__main__":
    main()