#!/usr/bin/env python3
"""
fig2_geomvp_render.py
---------------------
Figure 2 (Poster): GeoMVP (area-weighted floor) 3D render on flower_pot_0003.off.
Includes --plan-only to precompute & cache the exact camera set (and 1e-9 float-safe
area-floor pruning guard) before calibrating Fig 1.

Run order (from repo root):
  1) python poster_figs/fig2_geomvp_render.py --plan-only
  2) python poster_figs/fig1_uniform_render.py --calibrate
  3) python poster_figs/fig2_geomvp_render.py
"""

import os
import json
import time
import contextlib
import io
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

SEED_CAM_COLOR = [0.518, 0.886, 0.569]      # Poster mint (#84E291)
SEED_EDGE_COLOR = [0.350, 0.660, 0.410]     # Muted mint wireframe
NBV_CAM_COLOR = [0.753, 0.518, 0.988]       # Electric violet (#C084FC)
NBV_EDGE_COLOR = [0.580, 0.380, 0.820]      # Muted violet wireframe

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


def serialize_cams(cams):
    return [
        {
            "eye": np.asarray(c.eye, dtype=float).tolist(),
            "look_at": np.asarray(c.look_at, dtype=float).tolist(),
            "up": np.asarray(c.up, dtype=float).tolist(),
            "label": str(getattr(c, "label", "nbv")),
            "quality_score": float(getattr(c, "quality_score", 0.0)),
        }
        for c in cams
    ]


def deserialize_cams(ts, cam_dicts):
    return [
        ts.Camera(
            eye=np.asarray(d["eye"], dtype=float),
            look_at=np.asarray(d["look_at"], dtype=float),
            up=np.asarray(d["up"], dtype=float),
            label=d.get("label", "nbv"),
            quality_score=float(d.get("quality_score", 0.0)),
        )
        for d in cam_dicts
    ]


def prune_area_floor_safe(cams, vis_cache, sig_set, areas, achieved_area, q, tau):
    """Exact Phase 1 + Phase 2 area-weighted floor pruning with 1e-9 float-rounding guard."""
    sig_list = sorted(sig_set)
    lut = {t: i for i, t in enumerate(sig_list)}
    nsig = len(sig_list)
    n = len(cams)
    sa = areas[sig_list]
    total_area = float(sa.sum())
    target = total_area * achieved_area * (1.0 - 1e-9)

    B = np.zeros((n, nsig), dtype=bool)
    cov = np.zeros((n, nsig), dtype=np.float32)
    for ci, vis in enumerate(vis_cache):
        for t, c in vis.items():
            col = lut.get(t)
            if col is not None and c >= q:
                B[ci, col] = True
                cov[ci, col] = max(cov[ci, col], c)
    W = B * sa
    area_c = W.sum(axis=1)
    inter = W @ B.T.astype(np.float64)

    def covered(mask):
        return float(sa[B[mask].any(axis=0)].sum()) if mask.any() else 0.0

    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i] or not B[i].any():
            continue
        for j in range(i + 1, n):
            if not keep[j] or not B[j].any():
                continue
            mn = min(area_c[i], area_c[j])
            if mn > 0 and inter[i, j] / mn > tau:
                drop = j if cams[i].quality_score >= cams[j].quality_score else i
                trial = keep.copy()
                trial[drop] = False
                if covered(trial) < target:
                    continue
                keep[drop] = False
                if drop == i:
                    break

    remaining = [i for i in range(n) if keep[i]]
    order = sorted(remaining, key=lambda i: cams[i].quality_score)
    keep_set = set(remaining)
    mask = keep.copy()
    for idx in order:
        if idx not in keep_set:
            continue
        mask[idx] = False
        row_max = cov[mask].max(axis=0) if mask.any() else np.zeros(nsig, np.float32)
        if float(sa[row_max > 0].sum()) >= target:
            keep_set.discard(idx)
        else:
            mask[idx] = True

    kept = sorted(keep_set)
    return [cams[i] for i in kept], [vis_cache[i] for i in kept]


def build_eval_context(ts, mesh_path, cfg):
    mesh, _ = ts.load_mesh(mesh_path, check_self_intersections=False, aggressive_cleanup=False)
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

    return dict(
        mesh=mesh, scene=scene, areas=areas, sig=sig,
        fov_deg=fov_deg, width_px=w_px, height_px=h_px,
        min_reach=min_reach, max_place=max_place, max_vision=max_vision,
    )


def load_or_run_plan(ts, bl, rs, mesh_path, cfg, cache_path, force_replan=False):
    if os.path.exists(cache_path) and not force_replan:
        print(f"[*] Loading cached GeoMVP plan from: {cache_path}")
        with open(cache_path, "r") as f:
            return json.load(f)

    print(f"[*] Running exact GeoMVP planner (run_study.plan_mesh) on {mesh_path}...")
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        ctx, variants, meta = rs.plan_mesh(ts, bl, mesh_path, cfg, seed_mode="full")
    elapsed = time.time() - t0
    print(f"[+] Planning finished in {elapsed:.1f}s.")

    unpruned = variants["ablation_no_pruning"][0]
    area_floor = variants["proposed_area_floor"][0]

    # Guard against 1-ULP float rounding blocking pruning when achieved_area == 1.0
    if len(area_floor) == len(unpruned):
        print("[*] Applying 1e-9 float-tolerance guard to area-weighted floor pruning...")
        vis_cache = [
            ts.get_visible_triangles_with_quality(
                ctx["scene"], ctx["mesh"], cam, ctx["fov_deg"], ctx["width_px"], ctx["height_px"],
                min_reach=ctx["min_reach"], max_reach=ctx["max_vision_reach"],
            )
            for cam in unpruned
        ]
        sig_set = set(ctx["sig_arr"].tolist())
        area_floor, _ = prune_area_floor_safe(
            unpruned, vis_cache, sig_set, ctx["triangle_areas"],
            meta["floor_area_frac"], cfg["quality_cos_threshold"], meta["tau_orig"],
        )

    kept_eyes = {tuple(np.round(c.eye, 6)) for c in area_floor}
    pruned = [c for c in unpruned if tuple(np.round(c.eye, 6)) not in kept_eyes]

    cache_data = {
        "mesh_path": mesh_path,
        "meta": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in meta.items()},
        "seeds_only": serialize_cams(variants["seeds_only"][0]),
        "ablation_stage1_only": serialize_cams(variants["ablation_stage1_only"][0]),
        "ablation_no_pruning": serialize_cams(unpruned),
        "proposed_area_floor": serialize_cams(area_floor),
        "pruned_by_area_floor": serialize_cams(pruned),
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache_data, f, indent=2)
    print(f"[+] Saved plan cache -> {cache_path} "
          f"(unpruned={len(unpruned)}, area_floor={len(area_floor)}, pruned={len(pruned)})")
    return cache_data


def evaluate_per_triangle(ts, ctx, cameras):
    mesh = ctx["mesh"]
    n_tris = len(mesh.triangles)
    best_cos = np.zeros(n_tris, dtype=np.float32)
    hit_counts = np.zeros(n_tris, dtype=np.int32)

    for cam in cameras:
        vis = ts.get_visible_triangles_with_quality(
            ctx["scene"], mesh, cam, ctx["fov_deg"], ctx["width_px"], ctx["height_px"],
            min_reach=ctx["min_reach"], max_reach=ctx["max_vision"],
        )
        if not vis:
            continue
        idx = np.fromiter(vis.keys(), dtype=np.int64, count=len(vis))
        val = np.fromiter(vis.values(), dtype=np.float32, count=len(vis))
        np.add.at(hit_counts, idx, 1)
        np.maximum.at(best_cos, idx, val)

    sig_arr = np.array(sorted(ctx["sig"]), dtype=np.int64)
    sig_areas = ctx["areas"][sig_arr]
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


def build_geomvp_rig_mesh(cameras, fov_deg=60.0, aspect=640 / 480, frustum_depth=0.14,
                          dot_radius=0.028, edge_radius=0.0042, single_color=False):
    combined = o3d.geometry.TriangleMesh()
    fov_rad = np.radians(fov_deg)
    half_h = frustum_depth * np.tan(fov_rad / 2.0)
    half_w = half_h * aspect

    for cam in cameras:
        eye = np.asarray(cam.eye, dtype=float)
        look_at = np.asarray(cam.look_at, dtype=float)
        up = np.asarray(cam.up, dtype=float)
        is_seed = (getattr(cam, "label", "nbv") == "seed")

        if single_color or is_seed:
            dot_col, edge_col = SEED_CAM_COLOR, SEED_EDGE_COLOR
        else:
            dot_col, edge_col = NBV_CAM_COLOR, NBV_EDGE_COLOR

        sph = o3d.geometry.TriangleMesh.create_sphere(radius=dot_radius, resolution=10)
        sph.translate(eye)
        sph.paint_uniform_color(dot_col)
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
            cyl = _cylinder_between(a, b, edge_radius, edge_col)
            if cyl is not None:
                combined += cyl

    combined.compute_vertex_normals()
    return combined


def render_to_png(geoms, out_path, width, height, view):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="GeoMVP Fig 2 Render", width=width, height=height, visible=True)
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


def add_poster_overlay(img_path, n_total, n_seed, n_nbv, cov70, single_color=False):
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
    font_leg = load_font(max(18, int(H * 0.021)))

    badge_text = f"GeoMVP  |  {n_total} cams ({n_seed} seed + {n_nbv} greedy)  |  cos ≥ 0.70: {cov70:.1f}%"
    pad_x, pad_y = 20, 12
    bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle(
        [24, 22, 24 + tw + 2 * pad_x, 22 + th + 2 * pad_y],
        radius=12, fill=(14, 40, 65, 228), outline=(132, 226, 145, 200), width=2
    )
    draw.text((24 + pad_x, 22 + pad_y - 2), badge_text, fill=(241, 245, 249, 255), font=font_badge)

    legend_items = [
        ((52, 211, 153, 255), "High (≥0.70)"),
        ((251, 191, 36, 255), "Acceptable (0.60–0.70)"),
        ((249, 115, 22, 255), "Grazing (<0.60)"),
        ((239, 68, 68, 255),  "Missed"),
    ]
    if single_color:
        legend_items.append(((132, 226, 145, 255), "GeoMVP camera"))
    else:
        legend_items.append(((132, 226, 145, 255), "Seed cam"))
        legend_items.append(((192, 132, 252, 255), "Greedy NBV cam"))

    bar_h = int(H * 0.068)
    draw.rectangle([0, H - bar_h, W, H], fill=(12, 21, 36, 235))

    dot_r = max(7, int(bar_h * 0.14))
    gap_item = int(W * 0.020)
    widths = []
    for _, lbl in legend_items:
        bb = draw.textbbox((0, 0), lbl, font=font_leg)
        widths.append(2 * dot_r + 8 + (bb[2] - bb[0]))
    total_w = sum(widths) + gap_item * (len(legend_items) - 1)
    x = max(16, (W - total_w) // 2)
    cy = H - bar_h // 2

    for (col, lbl), iw in zip(legend_items, widths):
        draw.ellipse([x, cy - dot_r, x + 2 * dot_r, cy + dot_r], fill=col)
        bb = draw.textbbox((0, 0), lbl, font=font_leg)
        lh = bb[3] - bb[1]
        draw.text((x + 2 * dot_r + 8, cy - lh // 2 - 2), lbl, fill=(226, 232, 240, 255), font=font_leg)
        x += iw + gap_item

    Image.alpha_composite(img, overlay).convert("RGB").save(img_path)


def main():
    ap = argparse.ArgumentParser(description="Figure 2: GeoMVP (area-floor) 3D render")
    ap.add_argument("--mesh", default=os.path.join("ModelNet40", "flower_pot", "train", "flower_pot_0003.off"))
    ap.add_argument("--cache", default=os.path.join("poster_figs", "flower_pot_0003_plan_cache.json"))
    ap.add_argument("--plan-only", action="store_true", help="Only run/cache planning and exit (step 1)")
    ap.add_argument("--replan", action="store_true", help="Ignore cache and re-run planner")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1120)
    ap.add_argument("--view-file", default="poster_view.json")
    ap.add_argument("--single-cam-color", action="store_true")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--out", default=os.path.join("poster_figs", "fig2_geomvp.png"))
    ap.add_argument("--planner-path", default=None)
    ap.add_argument("--baseline-path", default=None)
    ap.add_argument("--study-path", default=None)
    args = ap.parse_args()

    ts = load_local_module([args.planner_path, "geomvp/planner.py", "planner.py"], "planner")
    bl = load_local_module([args.baseline_path, "geomvp/baseline.py", "baseline.py"], "baseline")
    rs = load_local_module([args.study_path, "experiments/run_study.py", "run_study.py"], "run_study")
    cfg = dict(ts.CONFIG)

    cache = load_or_run_plan(ts, bl, rs, args.mesh, cfg, args.cache, force_replan=args.replan)
    cameras = deserialize_cams(ts, cache["proposed_area_floor"])
    n_seed = sum(1 for c in cameras if c.label == "seed")
    n_nbv = sum(1 for c in cameras if c.label != "seed")

    if args.plan_only:
        print(f"[+] Plan ready: N = {len(cameras)} ({n_seed} seed + {n_nbv} greedy, "
              f"pruned from {len(cache['ablation_no_pruning'])}). Now run fig1_uniform_render.py --calibrate.")
        return

    ctx = build_eval_context(ts, args.mesh, cfg)
    best_cos, hit_counts, metrics = evaluate_per_triangle(ts, ctx, cameras)

    print(f"\n[Fig 2] Mesh: {args.mesh} | Method: GeoMVP (proposed_area_floor)")
    print(f"  Cameras: {len(cameras)} ({n_seed} seed + {n_nbv} greedy; pruned from {len(cache['ablation_no_pruning'])})")
    for thr, val in metrics.items():
        print(f"  coverage_cos>={thr:.2f}: {val:.2f}%")

    vis_mesh = build_flat_tier_mesh(ctx["mesh"], best_cos, hit_counts, ctx["sig"])
    rig_mesh = build_geomvp_rig_mesh(cameras, fov_deg=ctx["fov_deg"], single_color=args.single_cam_color)
    geoms = [vis_mesh, rig_mesh]

    if os.path.exists(args.view_file):
        with open(args.view_file, "r") as f:
            view = json.load(f)
    else:
        print(f"[!] {args.view_file} not found — using DEFAULT_VIEW.")
        view = DEFAULT_VIEW

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    render_to_png(geoms, args.out, args.width, args.height, view)
    if not args.no_overlay:
        add_poster_overlay(args.out, len(cameras), n_seed, n_nbv, metrics[0.7], single_color=args.single_cam_color)

    print(f"[+] Saved Figure 2 -> {args.out}\n")


if __name__ == "__main__":
    main()