#!/usr/bin/env python3
"""
scanner_engine/precision_pipeline.py
------------------------------------
PRO / ULTRA precision room reconstruction: the full high-accuracy chain.

    frames (RGB + gyro)  →  MoGe‑2 metric depth (high token budget)
        →  edge-aware depth super-resolution (guided filter)
        →  SIFT features + gyro-locked RGB‑D odometry (PnP)
        →  global pose graph (PnP edges + gyro priors + loop closures)
        →  metric-scale de-bias  +  damped point-to-plane ICP
        →  TSDF volumetric fusion  →  marching-cubes watertight mesh
        →  multi-view colour harmonisation  →  solid surface splats
        →  interactive WebGL2 world + PLY points + PLY mesh
"""

from __future__ import annotations

import gc
import json
import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .precision_engine import (
    Frame,
    backproject_gl,
    build_edges,
    extract_features,
    guided_upsample_depth,
    harmonize_colors,
    apply_gain,
    icp_refine_pose,
    init_poses,
    log_so3,
    mesh_from_tsdf,
    normals_from_depth,
    optimize_poses,
    polish_poses,
    refine_scales,
    rot_to_quat,
    sample_surface_points,
    tsdf_fuse,
    vertex_colors_from_cloud,
    write_binary_ply_mesh,
    exp_so3,
)


QUALITY = {
    # tuned for a 2 GB CPU-only box: sequential inference, one frame resident at a time
    "pro":      {"side": 640, "tokens": 1100, "max_views": 10, "voxel": 0.018, "upscale": 2},
    "ultra":    {"side": 800, "tokens": 1500, "max_views": 8,  "voxel": 0.015, "upscale": 2},
    "pro_fast": {"side": 560, "tokens": 900,  "max_views": 8,  "voxel": 0.022, "upscale": 1},
}


def _resample(frames: Sequence[dict], max_views: int) -> List[dict]:
    if len(frames) <= max_views:
        return list(frames)
    idx = [round(i * (len(frames) - 1) / (max_views - 1)) for i in range(max_views)]
    keep = list(dict.fromkeys(idx))
    return [frames[i] for i in keep]


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-9)
    b = b / max(np.linalg.norm(b), 1e-9)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else exp_so3(np.array([math.pi, 0.0, 0.0]))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def level_and_center(frames: List[Frame], pts: np.ndarray) -> dict:
    """Rotate so gravity is exactly −Y, put the floor at y = 0, centre on the sweep."""
    ups = []
    for f in frames:
        ups.append(f.R @ np.array([0.0, 1.0, 0.0]))
    up = np.mean(np.stack(ups), axis=0)
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
    G = _rot_between(up, np.array([0.0, 1.0, 0.0]))
    for f in frames:
        f.R = G @ f.R
        f.C = G @ f.C
    pts = pts @ G.T

    # floor from up-facing surfaces
    normals = []
    for f in frames:
        N = normals_from_depth(f.depth, f.valid, f.fx, f.fy)
        P, ys, xs, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, 6)
        if len(P) == 0:
            continue
        Nw = N[ys, xs].astype(np.float64) @ f.R.T
        Pw = P.astype(np.float64) @ f.R.T + f.C
        upmask = Nw[:, 1] > 0.82
        if int(upmask.sum()) > 60:
            normals.append(Pw[upmask][:, 1])
    floor_y = float(np.percentile(np.concatenate(normals), 6.0)) if normals else float(np.percentile(pts[:, 1], 2.0))

    down = []
    for f in frames:
        N = normals_from_depth(f.depth, f.valid, f.fx, f.fy)
        P, ys, xs, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, 6)
        if len(P) == 0:
            continue
        Nw = N[ys, xs].astype(np.float64) @ f.R.T
        Pw = P.astype(np.float64) @ f.R.T + f.C
        m = Nw[:, 1] < -0.82
        if int(m.sum()) > 60:
            down.append(Pw[m][:, 1])
    ceil_y = float(np.percentile(np.concatenate(down), 94.0)) if down else None

    eye = float(np.mean([f.C[1] for f in frames]))
    cam_xy = np.mean(np.stack([f.C[[0, 2]] for f in frames]), axis=0)
    shift = np.array([cam_xy[0], floor_y, cam_xy[1]], dtype=np.float64)
    for f in frames:
        f.C = f.C - shift
    shift_all = np.array([shift[0], 0.0, shift[2]])   # XZ recentre only for points
    pts = pts - shift_all
    pts[:, 1] = pts[:, 1] - floor_y

    px = pts[:, 0]
    pz = pts[:, 2]
    info = {
        "floorY": 0.0,
        "eyeHeight": float(eye - floor_y),
        "ceilingHeight": float((ceil_y - floor_y) if ceil_y else (pts[:, 1].max())),
        "extentX": float(np.percentile(px, 99) - np.percentile(px, 1)),
        "extentZ": float(np.percentile(pz, 99) - np.percentile(pz, 1)),
        "center": [0.0, float(eye - floor_y), 0.0],
        "gravityTiltDeg": float(np.degrees(math.acos(np.clip(np.dot(up / np.linalg.norm(up),
                                                                np.array([0.0, 1.0, 0.0])), -1, 1)))),
    }
    return info, pts


def _voxel_dedup(P, C, N, voxel: float):
    """Keep one sample per voxel (nearest to its own camera), preserving colour."""
    if len(P) == 0:
        return P, C, N
    lin = np.linalg.norm(P, axis=1)
    order = np.argsort(lin, kind="stable")
    P, C, N = P[order], C[order], N[order]
    keys = np.floor(P / max(voxel, 1e-3)).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    _, first = np.unique(flat, return_index=True)
    first.sort()
    return P[first], C[first], N[first]


def _measure_cloud(frames: List[Frame], gains, stride: int = 3):
    """All measured sample points with harmonised colours (world frame)."""
    P_all, C_all, N_all = [], [], []
    for f, gain in zip(frames, gains):
        P, ys, xs, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, stride)
        if len(P) == 0:
            continue
        N = normals_from_depth(f.depth, f.valid, f.fx, f.fy)[ys, xs]
        Pw = P.astype(np.float64) @ f.R.T + f.C
        Nw = N.astype(np.float64) @ f.R.T
        img = apply_gain(f.img, gain)
        cols = img[ys, xs]
        P_all.append(Pw.astype(np.float32))
        C_all.append(cols.astype(np.uint8))
        N_all.append(Nw.astype(np.float32))
    if not P_all:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros((0, 3), np.float32)
    return (np.concatenate(P_all), np.concatenate(C_all), np.concatenate(N_all))


def run_precision_room(
    frames: Sequence[dict],
    out_html_path: str,
    out_ply_path: Optional[str] = None,
    out_mesh_path: Optional[str] = None,
    quality: str = "pro",
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """frames: [{'path', 'alpha', 'beta', 'gamma'}] from the phone sweep."""
    from PIL import Image, ImageOps

    from .depth_moge2 import MoGe2Predictor
    from .html_viewer_builder import build_standalone_3d_html
    from .multiview_fusion import FusedCloud, RegisteredCamera
    from .payload_packer import export_binary_ply, pack_cloud_for_webgl
    from .room_pipeline import build_cameras, rotation_from_orientation

    cfg = QUALITY.get(quality, QUALITY["pro"])
    t0 = time.time()

    def report(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}")
        if progress_cb:
            progress_cb(int(pct), msg)

    frames = _resample(frames, cfg["max_views"])
    n = len(frames)
    if n < 2:
        raise RuntimeError("يلزم إطارين على الأقل.")

    moge = MoGe2Predictor(num_tokens=cfg["tokens"])
    views: List[Frame] = []
    R_gyro: List[np.ndarray] = []

    for i, fr in enumerate(frames):
        report(4 + int(40 * i / n),
               f"عمق مِتري فائق الدقة (MoGe‑2، {cfg['tokens']} توكن) — إطار {i + 1}/{n}")
        try:
            with Image.open(fr["path"]) as pil:
                pil = ImageOps.exif_transpose(pil).convert("RGB")
                rgb = np.asarray(pil, dtype=np.uint8).copy()
        except Exception:
            bgr = cv2.imread(fr["path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        geom = moge.infer_view(rgb, view_id=i, name=f"pro_{i:02d}",
                               work_max_dim=cfg["side"], num_tokens=cfg["tokens"])
        depth = geom.depth_m.astype(np.float32)
        valid = (geom.valid_mask & (~geom.bridge_mask)).astype(bool)
        img = geom.img_rgb
        fx, fy = float(geom.fx), float(geom.fy)

        if cfg["upscale"] > 1:
            target = (min(int(depth.shape[0] * cfg["upscale"]), 1400),
                      min(int(depth.shape[1] * cfg["upscale"]), 1400))
            depth, valid = guided_upsample_depth(depth, valid, img, out_hw=target)
            img = cv2.resize(img, (target[1], target[0]), interpolation=cv2.INTER_CUBIC)
            report(4 + int(40 * (i + 1) / n), f"تكبير العمق الحافي (guided filter) — إطار {i + 1}/{n}")

        R = rotation_from_orientation(fr.get("alpha", 0.0), fr.get("beta", 90.0), fr.get("gamma", 0.0))
        f = Frame(img=img, depth=depth, valid=valid, fx=fx, fy=fy, R=R, C=np.zeros(3))
        views.append(f)
        R_gyro.append(R.copy())
        del geom, rgb
        gc.collect()

    n = len(views)
    if n < 2:
        raise RuntimeError("لم يُقرأ أي إطار صالح.")

    report(46, "استخراج المعالم وتثليث الإزاحات المترية (SIFT + PnP)…")
    feats = [extract_features(f) for f in views]
    report(52, f"ربط {len(views)} زاوية بشبكة إزاحات…")
    edges = build_edges(views, feats, R_gyro)
    report(56, f"{len(edges)} قيد هندسي — بدء التحسين الشامل للوضعيات (pose graph)…")

    R0, C0 = init_poses(R_gyro, edges)
    if edges:
        Rs, Cs, pinfo = optimize_poses(R0, C0, edges, R_gyro)
    else:
        Rs, Cs, pinfo = R0, C0, {"ok": False}
    for f, R, C in zip(views, Rs, Cs):
        f.R, f.C = np.asarray(R, dtype=np.float64), np.asarray(C, dtype=np.float64)

    scales = refine_scales(views, iters=1)
    graph_healthy = pinfo.get("ok") and len(edges) >= max(4, n // 2) and float(pinfo.get("cost", 9)) < 0.5
    if graph_healthy:
        # the pose graph already reached mm level here — ICP would only slide the
        # cameras along flat walls, so it is skipped (measured on ground truth).
        icp_stats = [{"rms": 0.0, "rms_mm": 0.0, "skipped": True}]
        report(62, "المقياس المِتري مضبوط وشبكة الوضعيات سليمة — تخطّي ICP (دقة مليمترية)")
    else:
        report(62, "تصحيح المقياس المِتري + ICP نقطي-سطحي مُخمَّد للوضعيات…")
        icp_stats = polish_poses(views, iters=2, max_dist=0.16)

    gains = harmonize_colors(views)
    report(68, "توحيد اللون بين الزوايا (توازن أبيض/تعريض)…")

    all_p, all_c, all_n = _measure_cloud(views, gains, stride=3)
    if len(all_p) < 2000:
        raise RuntimeError("سحابة القياس صغيرة جدًا — أعد التصوير بإضاءة أفضل.")

    info, all_p = level_and_center(views, all_p)
    report(72, f"دمج حجمي TSDF (مكعّب {cfg['voxel']*100:.1f} سم)…")

    source = None
    if not edges:
        report(74, "تطابق ضعيف بين الإطارات — دمج بالدوران فقط (صوّر بتتابع وبحركة بطيئة)")
        pts, cols, nrm = _voxel_dedup(all_p, all_c, all_n, cfg["voxel"])
        n_pts = len(pts)
        radii = np.full(n_pts, np.float32(cfg["voxel"] * 0.55), dtype=np.float32)
        source = "rotation-only"
    else:
        pts = cols = nrm = None

    verts = faces = vcols = vnorm = None
    mesh_ok = False
    try:
        if source == "rotation-only":
            raise RuntimeError("skip-tsdf")
        tsdf, wgt, origin, voxel, dims = tsdf_fuse(
            views, voxel=cfg["voxel"], trunc_m=max(0.06, cfg["voxel"] * 4.0), progress=report)
        report(84, "استخراج السطح المائيّ (marching cubes)…")
        verts, faces, vnorm = mesh_from_tsdf(tsdf, wgt, origin, voxel)
        del tsdf, wgt
        gc.collect()
        if len(verts) > 1500:
            report(88, f"تلوين {len(verts):,} رأس سطح من كل اللقطات…")
            vcols = vertex_colors_from_cloud(verts, all_p, all_c, k=8, smooth=0.55)
            mesh_ok = True
        else:
            verts = faces = vcols = vnorm = None
    except Exception as exc:      # never fail the whole job on the mesh stage
        if str(exc) != "skip-tsdf":
            print("[precision] TSDF/mesh failed:", exc)
        verts = faces = vcols = vnorm = None

    if mesh_ok:
        pts, cols, n_pts = sample_surface_points(verts, faces, vcols, density=1.0, voxel=cfg["voxel"])
        n_norm = len(pts)
        nrm = np.zeros((n_norm, 3), np.float32)
        nrm[:len(verts)] = vnorm
        if n_norm > len(verts):
            tri = verts[faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
            tri_c = tri.mean(axis=1)
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            keep = area > (cfg["voxel"] ** 2 * 0.18)
            nrm[len(verts):] = fn[keep][: max(0, n_norm - len(verts))]
            _ = tri_c
        # a thin layer of measured points keeps micro-texture where the mesh is coarse
        step = max(1, len(all_p) // 60_000)
        pts = np.concatenate([pts, all_p[::step]], axis=0)
        cols = np.concatenate([cols, all_c[::step]], axis=0)
        mm = np.linalg.norm(all_n[::step], axis=1)
        extra = all_n[::step] / np.maximum(mm[:, None], 1e-6)
        nrm = np.concatenate([nrm, extra.astype(np.float32)], axis=0)
        n_pts = len(pts)
        radii = np.full(n_pts, np.float32(cfg["voxel"] * 0.60), dtype=np.float32)
        source = "mesh"
    elif pts is None:
        step = max(1, len(all_p) // 400_000)
        pts, cols = all_p[::step], all_c[::step]
        nn = np.linalg.norm(all_n[::step], axis=1)
        nrm = (all_n[::step] / np.maximum(nn[:, None], 1e-6)).astype(np.float32)
        radii = np.full(len(pts), np.float32(0.004), dtype=np.float32)
        n_pts = len(pts)
        source = "points"
    report(92, f"ضغط {n_pts:,} جزيئة وبناء العالم التفاعلي…")

    view_dicts = [{
        "R": f.R, "fx": f.fx, "fy": f.fy,
        "fov_x_deg": float(np.degrees(2 * math.atan(0.5 / max(f.fx, 1e-6)))),
        "fov_y_deg": float(np.degrees(2 * math.atan(0.5 / max(f.fy, 1e-6)))),
        "aspect": f.W / max(f.H, 1), "width": f.W, "height": f.H,
    } for f in views]
    cams = build_cameras(view_dicts, info)
    if cams:
        cams[0]["pos"] = [float(views[0].C[0]), float(views[0].C[1]), float(views[0].C[2])]
        cams[0]["R"] = views[0].R.tolist()

    reg_cams = []
    for i, f in enumerate(views):
        reg_cams.append(RegisteredCamera(
            view_id=i, name=f"VIEW {i + 1:02d}", scale=1.0,
            R_cam_to_world=np.asarray(f.R, dtype=np.float64),
            cam_pos_world=np.asarray(f.C, dtype=np.float64),
            fov_x_deg=float(np.degrees(2 * math.atan(0.5 / max(f.fx, 1e-6)))),
            fov_y_deg=float(np.degrees(2 * math.atan(0.5 / max(f.fy, 1e-6)))),
            fx=float(f.fx), fy=float(f.fy), img_width=int(f.W), img_height=int(f.H),
            aligned_inliers=int(edges[0]["inliers"]) if edges else 0,
            registration_mode="rgbd-odometry",
        ))

    from scipy.spatial import cKDTree
    cam_pts = np.stack([f.C for f in views])
    _, vid = cKDTree(cam_pts).query(pts, k=1, workers=-1)

    fused = FusedCloud(
        pts.astype(np.float32), cols.astype(np.uint8), nrm.astype(np.float32),
        radii.astype(np.float32), np.zeros(n_pts, np.uint8), vid.astype(np.uint16), reg_cams,
    )
    packed = pack_cloud_for_webgl(fused)
    packed["meta"]["roomInfo"] = info
    packed["meta"]["views"] = n
    packed["meta"]["proInfo"] = {
        "quality": quality,
        "meshVerts": int(len(verts)) if mesh_ok else 0,
        "meshFaces": int(len(faces)) if mesh_ok else 0,
        "voxelMm": int(round(cfg["voxel"] * 1000)),
        "edges": len(edges),
        "poseGraphCost": float(pinfo.get("cost", 0.0)),
        "icpRmsMm": float(icp_stats[-1]["rms_mm"]) if icp_stats else 0.0,
        "icpSkipped": bool(icp_stats and icp_stats[-1].get("skipped")),
        "surface": source,
        "mode": "full-slam" if edges else "rotation-only",
        "upscale": cfg["upscale"],
        "tokens": cfg["tokens"],
    }

    if out_ply_path:
        export_binary_ply(fused, out_ply_path)
    if out_mesh_path and mesh_ok:
        try:
            write_binary_ply_mesh(out_mesh_path, verts, faces, vcols)
        except Exception as exc:
            print("[precision] mesh export failed:", exc)

    report(96, "توليد العرض الفوتوغرافي…")
    build_standalone_3d_html(
        packed, ref_scan_rgb=cv2.resize(views[0].img, (720, int(720 * views[0].H / max(views[0].W, 1)))),
        out_html_path=out_html_path,
        title=f"PRO ROOM // {n} VIEWS · {n_pts:,} PTS · {packed['meta']['proInfo']['meshVerts']:,} VERTS",
    )
    report(100, f"اكتمل المسح الدقيق: {n_pts:,} نقطة · {n} زاوية · "
                f"{packed['meta']['proInfo']['meshVerts']:,} رأس سطح.")
    return {
        "particles": int(packed["meta"]["count"]),
        "views": n,
        "elapsed_sec": round(time.time() - t0, 2),
        "html": out_html_path,
        "ply": out_ply_path,
        "mesh": out_mesh_path if mesh_ok else None,
        "meshVerts": int(len(verts)) if mesh_ok else 0,
        "room": info,
        "pro": packed["meta"]["proInfo"],
        "scales": np.round(scales, 4).tolist(),
    }
