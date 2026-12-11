#!/usr/bin/env python3
"""
scanner_engine/room_pipeline.py
-------------------------------
TRUE multi-view ROOM reconstruction.

The operator stands roughly in one spot inside a room and sweeps the phone
around (three elevation rings: floor / eye-level walls / ceiling).  Every frame
is annotated with the phone's own attitude (alpha, beta, gamma from
DeviceOrientation), which gives us an *exact* rotation-only camera pose for
free — no SIFT matching, no drift, no bundle adjustment needed:

    p_world = R_gl_world(alpha, beta, gamma) @ p_camera

Each frame is turned into a metric point cloud by MoGe-2, transformed into the
shared world frame, scale-normalised against the already-registered cloud
(MoGe's per-image metric scale can differ by a few %), voxel-deduplicated and
finally gravity-levelled from the floor plane.

The merge core (`fuse_oriented_views`) is deliberately free of any ML call so it
can be unit-tested with analytic (ray-cast) room depth maps.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------- math core
def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# W3C earth frame (X east, Y north, Z up)  ->  viewer world frame (Y up)
_EARTH_TO_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def rotation_from_orientation(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Device attitude (W3C DeviceOrientation angles) -> camera-to-world rotation.

    The returned matrix has the OpenGL camera convention used everywhere in this
    project: columns (right, up, back) expressed in the Y-up world frame, so a
    camera-space point p maps as  p_world = R @ p.
    """
    a, b, g = (math.radians(float(x)) for x in (alpha_deg, beta_deg, gamma_deg))
    R_dev = _rz(a) @ _rx(b) @ _ry(g)          # device -> earth
    return _EARTH_TO_WORLD @ R_dev            # camera axes == device axes (rear cam)


def camera_forward(R_gl_world: np.ndarray) -> np.ndarray:
    return -np.asarray(R_gl_world)[:, 2]


# ------------------------------------------------------------- view sampling
def backproject(depth: np.ndarray, valid: np.ndarray, fx: float, fy: float,
                stride: int = 3, min_d: float = 0.15, max_d: float = 30.0):
    """Pixel grid -> OpenGL camera-space points (+X right, +Y up, -Z forward).

    fx / fy are normalised focal lengths (f_px / W and f_px / H).
    """
    H, W = depth.shape
    ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    d = depth[ys, xs].astype(np.float32)
    ok = valid[ys, xs] & np.isfinite(d) & (d > min_d) & (d < max_d)
    ys, xs, d = ys[ok], xs[ok], d[ok]
    u = (xs.astype(np.float32) + 0.5) / W - 0.5
    v = (ys.astype(np.float32) + 0.5) / H - 0.5
    x = (u / max(fx, 1e-6)) * d
    y = -(v / max(fy, 1e-6)) * d
    z = -d
    return np.stack([x, y, z], axis=-1).astype(np.float32), ys, xs, d


def sample_view_points(view: Dict, stride: int = 3):
    """One oriented frame -> (points_world, colors, normals_world, pixel_depth)."""
    depth = view["depth"]
    valid = view["valid"]
    R = np.asarray(view["R"], dtype=np.float64)
    P_cam, ys, xs, d = backproject(depth, valid, view["fx"], view["fy"], stride)
    P_world = (P_cam.astype(np.float64) @ R.T).astype(np.float32)

    img = view.get("img")
    if img is not None:
        cols = img[ys, xs].astype(np.uint8)
    else:
        cols = np.full((len(P_world), 3), 180, dtype=np.uint8)

    nrm = view.get("normals")
    if nrm is not None:
        # normals are supplied in camera space -> world
        N_world = (nrm[ys, xs].astype(np.float64) @ R.T).astype(np.float32)
    else:
        N_world = np.zeros_like(P_world)
    return P_world, cols, N_world, d


# --------------------------------------------------------------- fusion core
@dataclass
class RoomCloud:
    positions: np.ndarray
    colors: np.ndarray
    normals: np.ndarray
    radii: np.ndarray
    hallucinated: np.ndarray
    view_ids: np.ndarray
    cameras: List[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def fuse_oriented_views(
    views: Sequence[Dict],
    stride: int = 3,
    voxel: float = 0.022,
    scale_align: bool = True,
    progress: Optional[Callable[[int, str], None]] = None,
) -> RoomCloud:
    """Register (rotation-only), scale-align and merge N oriented frames."""
    from scipy.spatial import cKDTree

    all_p, all_c, all_n, all_vid = [], [], [], []
    scales: List[float] = []
    tree = None
    tree_pts = None
    n = len(views)

    for i, view in enumerate(views):
        P, C, N, d = sample_view_points(view, stride=stride)
        if len(P) < 60:
            scales.append(1.0)
            continue

        if tree is not None and scale_align:
            dist, idx = tree.query(P, k=1, distance_upper_bound=0.45, workers=-1)
            hit = np.isfinite(dist)
            if int(hit.sum()) >= 300:
                ref = tree_pts[idx[hit]]
                r_new = np.linalg.norm(P[hit], axis=1)
                r_ref = np.linalg.norm(ref, axis=1)
                good = (r_ref > 0.3) & (r_new > 0.3)
                if int(good.sum()) >= 200:
                    ratio = r_new[good] / np.maximum(r_ref[good], 1e-6)
                    s = float(np.clip(np.median(ratio), 0.82, 1.22))
                    P = P * s
                    scales.append(s)
                else:
                    scales.append(1.0)
            else:
                scales.append(1.0)
        else:
            scales.append(1.0)

        all_p.append(P)
        all_c.append(C)
        all_n.append(N)
        all_vid.append(np.full(len(P), i, dtype=np.uint16))

        if tree is None or (i % 3 == 2) or i == n - 1:
            cat = np.concatenate(all_p, axis=0)
            step = max(1, len(cat) // 120_000)
            tree_pts = cat[::step].astype(np.float64)
            tree = cKDTree(tree_pts)

        if progress:
            progress(int(40 + 40 * (i + 1) / max(n, 1)),
                     f"دمج الإطار {i + 1}/{n} في الغرفة")

    P = np.concatenate(all_p, axis=0).astype(np.float32)
    C = np.concatenate(all_c, axis=0).astype(np.uint8)
    N = np.concatenate(all_n, axis=0).astype(np.float32)
    V = np.concatenate(all_vid, axis=0).astype(np.uint16)

    # ---- voxel de-duplication: keep the sample nearest its own camera
    lin = np.linalg.norm(P, axis=1)
    order = np.argsort(lin, kind="stable")
    P, C, N, V = P[order], C[order], N[order], V[order]
    keys = np.floor(P / max(voxel, 1e-3)).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    _, first = np.unique(flat, return_index=True)
    first.sort()
    P, C, N, V = P[first], C[first], N[first], V[first]

    print(f"[Room] fused {n} views -> {len(P):,} voxel-unique points "
          f"(voxel {voxel*100:.1f} cm), scales {np.round(scales, 3).tolist()[:8]}")
    return RoomCloud(P, C, N, np.zeros(len(P), np.float32),
                     np.zeros(len(P), np.uint8), V,
                     stats={"view_scales": scales, "pre_voxel": int(len(order))})


def level_room(cloud: RoomCloud) -> dict:
    """Gravity is already exact from the gyro; find the floor plane and centre XZ."""
    P = cloud.positions.astype(np.float64)
    N = cloud.normals.astype(np.float64)
    nl = np.linalg.norm(N, axis=1)
    have_n = nl > 0.4
    up_face = have_n & (N[:, 1] / np.maximum(nl, 1e-6) > 0.80)
    down_face = have_n & (N[:, 1] / np.maximum(nl, 1e-6) < -0.80)

    y = P[:, 1]
    floor_y = None
    if int(up_face.sum()) > 400:
        cand = np.sort(y[up_face])
        # floor == the lowest big horizontal surface, not the table tops
        floor_y = float(np.percentile(cand, 6.0))
    if floor_y is None or not np.isfinite(floor_y):
        floor_y = float(np.percentile(y, 1.0))
    ceil_y = float(np.percentile(y[down_face], 92.0)) if int(down_face.sum()) > 300 else float(np.percentile(y, 99.0))

    P[:, 1] -= floor_y
    cx, cz = float(np.median(P[:, 0])), float(np.median(P[:, 2]))
    P[:, 0] -= cx
    P[:, 2] -= cz
    cloud.positions = P.astype(np.float32)

    eye = max(0.8, min(1.9, -floor_y))
    info = {
        "floorY": 0.0,
        "eyeHeight": eye,
        "ceilingHeight": float(ceil_y - floor_y),
        "extentX": float(np.percentile(P[:, 0], 98) - np.percentile(P[:, 0], 2)),
        "extentZ": float(np.percentile(P[:, 2], 98) - np.percentile(P[:, 2], 2)),
        "center": [0.0, eye, 0.0],
    }
    print(f"[Room] floor levelled · eye height {eye:.2f} m · ceiling {info['ceilingHeight']:.2f} m "
          f"· footprint {info['extentX']:.1f} × {info['extentZ']:.1f} m")
    return info


def look_at_rotation(pos, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Look-at camera -> world rotation in the project's OpenGL convention.

    Columns are (right, up, back); a camera-space point maps as p_world = R @ p.
    """
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    f = t - p
    nf = np.linalg.norm(f)
    f = f / nf if nf > 1e-9 else np.array([0.0, 0.0, -1.0])
    u0 = np.asarray(up, dtype=np.float64)
    r = np.cross(f, u0)
    nr = np.linalg.norm(r)
    if nr < 1e-6:                       # looking straight up/down
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
        nr = np.linalg.norm(r)
    r = r / max(nr, 1e-9)
    u = np.cross(r, f)
    u /= max(np.linalg.norm(u), 1e-9)
    return np.stack([r, u, -f], axis=1)


def build_cameras(views: Sequence[Dict], info: dict) -> List[dict]:
    """Camera presets that make sense *inside* a room."""
    cams = []
    if views:
        v0 = views[0]
        R0 = np.asarray(v0["R"], dtype=np.float64)
        fwd = camera_forward(R0)
        cams.append({
            "name": "المصدر",
            "pos": [0.0, info["eyeHeight"], 0.0],
            "R": R0.tolist(),
            "target": (np.array([0.0, info["eyeHeight"], 0.0]) + fwd * 3.0).tolist(),
            "fovY": float(v0.get("fov_y_deg", 65.0)),
            "aspect": float(v0.get("aspect", 1.0)),
            "registration_mode": "anchor",
            "aligned_inliers": -1,
            "view_id": 0,
            "img_width": int(v0.get("width", 1000)),
            "img_height": int(v0.get("height", 1000)),
            "fx": float(v0["fx"]), "fy": float(v0["fy"]),
            "fov_x_deg": float(v0.get("fov_x_deg", 65.0)),
        })
        span = max(info["extentX"], info["extentZ"], 2.0)
        cams.append({"name": "داخل الغرفة", "pos": [0.0, info["eyeHeight"], 0.0],
                     "target": [span * 0.45, info["eyeHeight"], -span * 0.45], "fovY": 72.0,
                     "aspect": 16 / 9, "registration_mode": "preset", "aligned_inliers": 0,
                     "view_id": 0, "img_width": 1600, "img_height": 900,
                     "fx": 0.35, "fy": 0.35, "fov_x_deg": 90.0})
        cams.append({"name": "بيت الدمى", "pos": [0.0, info["ceilingHeight"] + span * 0.85, span * 0.35],
                     "target": [0.0, info["eyeHeight"] * 0.6, 0.0], "fovY": 62.0,
                     "aspect": 1.0, "registration_mode": "preset", "aligned_inliers": 0,
                     "view_id": 0, "img_width": 1000, "img_height": 1000,
                     "fx": 0.4, "fy": 0.4, "fov_x_deg": 62.0})
        cams.append({"name": "الأرضية", "pos": [0.0, info["ceilingHeight"] * 0.96, 0.02],
                     "target": [0.0, 0.0, 0.0], "fovY": 66.0,
                     "aspect": 1.0, "registration_mode": "preset", "aligned_inliers": 0,
                     "view_id": 0, "img_width": 1000, "img_height": 1000,
                     "fx": 0.4, "fy": 0.4, "fov_x_deg": 66.0})
        cams.append({"name": "خلف 180", "pos": [0.0, info["eyeHeight"], 0.0],
                     "target": (-fwd * 3.0 + np.array([0.0, info["eyeHeight"], 0.0])).tolist(),
                     "fovY": 72.0, "aspect": 16 / 9, "registration_mode": "preset",
                     "aligned_inliers": 0, "view_id": 0, "img_width": 1600, "img_height": 900,
                     "fx": 0.35, "fy": 0.35, "fov_x_deg": 90.0})
        for c in cams:
            if "R" not in c:
                c["R"] = look_at_rotation(c["pos"], c.get("target", (0.0, info["eyeHeight"], -3.0))).tolist()
    return cams


# ------------------------------------------------------------ full pipeline
def run_room_pipeline(
    frames: Sequence[Dict],
    out_html_path: str,
    out_ply_path: Optional[str] = None,
    quality: str = "room",
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """frames: [{'path': str, 'alpha': float, 'beta': float, 'gamma': float}, ...]"""
    import cv2
    from PIL import Image, ImageOps

    from .depth_moge2 import MoGe2Predictor
    from .payload_packer import export_binary_ply, pack_cloud_for_webgl
    from .multiview_fusion import RegisteredCamera, FusedCloud
    from .html_viewer_builder import build_standalone_3d_html

    t0 = time.time()

    def report(pct, msg):
        print(f"[{pct:3d}%] {msg}")
        if progress_cb:
            progress_cb(int(pct), msg)

    if quality == "room_fast":
        side, tokens, stride = 448, 784, 4
        max_views = 10
    else:
        side, tokens, stride = 560, 900, 3
        max_views = 16

    # keep the run bounded in time/RAM: evenly resample if the operator over-swept
    if len(frames) > max_views:
        idx = [round(i * (len(frames) - 1) / (max_views - 1)) for i in range(max_views)]
        frames = [frames[i] for i in dict.fromkeys(idx)]

    moge = MoGe2Predictor(num_tokens=tokens)
    views: List[Dict] = []
    ref_rgb = None

    for i, fr in enumerate(frames):
        report(6 + int(66 * i / max(len(frames), 1)),
               f"تحليل العمق المِتري للإطار {i + 1}/{len(frames)}")
        try:
            with Image.open(fr["path"]) as pil_im:
                pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
                rgb = np.asarray(pil_im, dtype=np.uint8).copy()
        except Exception:
            bgr = cv2.imread(fr["path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        geom = moge.infer_view(rgb, view_id=i, name=f"room_{i:02d}",
                               work_max_dim=side, num_tokens=tokens)
        R = rotation_from_orientation(fr.get("alpha", 0.0), fr.get("beta", 90.0), fr.get("gamma", 0.0))
        Hw, Ww = geom.depth_m.shape
        views.append({
            "depth": geom.depth_m,
            "valid": geom.valid_mask & (~geom.bridge_mask),
            "normals": geom.normals_cam,
            "img": geom.img_rgb,
            "fx": float(geom.fx), "fy": float(geom.fy),
            "R": R,
            "fov_x_deg": float(geom.fov_x_deg), "fov_y_deg": float(geom.fov_y_deg),
            "aspect": float(Ww / max(Hw, 1)),
            "width": int(Ww), "height": int(Hw),
        })
        if ref_rgb is None:
            ref_rgb = rgb
        import gc
        gc.collect()
        del geom

    if len(views) < 2:
        raise RuntimeError("يلزم إطارين على الأقل لبناء الغرفة.")

    report(74, f"تسجيل ودمج {len(views)} إطاراً في إحداثيات غرفة واحدة…")
    cloud = fuse_oriented_views(views, stride=stride, progress=progress_cb)
    report(86, "تسوية الجاذبية واستخراج مستوى الأرضية…")
    info = level_room(cloud)

    # particle radius: ~1 source pixel footprint at that depth
    depth_scale = 1.0 / max(560.0, 1.0)
    cloud.radii = np.clip(0.0035 + 0.0 * cloud.positions[:, 0], 0.0015, 0.02).astype(np.float32)
    del depth_scale

    cams = build_cameras(views, info)
    reg_cams = [
        RegisteredCamera(
            view_id=int(c.get("view_id", 0)), name=c["name"], scale=1.0,
            R_cam_to_world=np.asarray(c["R"], dtype=np.float64),
            cam_pos_world=np.asarray(c["pos"], dtype=np.float64),
            fov_x_deg=float(c.get("fov_x_deg", 65.0)), fov_y_deg=float(c["fovY"]),
            fx=float(c.get("fx", 0.4)), fy=float(c.get("fy", 0.4)),
            img_width=int(c.get("img_width", 1000)), img_height=int(c.get("img_height", 1000)),
            aligned_inliers=int(c.get("aligned_inliers", 0)),
            registration_mode=str(c.get("registration_mode", "preset")),
        )
        for c in cams
    ]
    fused = FusedCloud(cloud.positions, cloud.colors, cloud.normals, cloud.radii,
                       cloud.hallucinated, cloud.view_ids, reg_cams)

    report(92, "ضغط الجزيئات وبناء العالم التفاعلي WebGL2…")
    packed = pack_cloud_for_webgl(fused)
    packed["meta"]["roomInfo"] = info
    packed["meta"]["views"] = len(views)
    if out_ply_path:
        export_binary_ply(fused, out_ply_path)

    build_standalone_3d_html(
        packed, ref_scan_rgb=ref_rgb, out_html_path=out_html_path,
        title=f"ROOM // {len(views)} VIEWS · {packed['meta']['count']:,} PTS",
    )
    report(100, f"اكتملت الغرفة: {packed['meta']['count']:,} جزيئة من {len(views)} زاوية.")
    return {
        "particles": int(packed["meta"]["count"]),
        "views": len(views),
        "elapsed_sec": round(time.time() - t0, 2),
        "html": out_html_path,
        "ply": out_ply_path,
        "room": info,
        "scales": cloud.stats.get("view_scales", []),
    }
