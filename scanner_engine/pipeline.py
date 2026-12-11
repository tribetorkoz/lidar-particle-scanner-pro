#!/usr/bin/env python3
"""
scanner_engine/pipeline.py
--------------------------
End-to-End Orchestrator for Single-Image & Multi-View 3D LiDAR Particle Scanning.
"""

from __future__ import annotations
import gc
import os
import time
from dataclasses import dataclass
from typing import Callable, List, Optional
import cv2
import numpy as np
from PIL import Image, ImageOps

from .depth_moge2 import MoGe2Predictor
from .lidar_stylizer import generate_lidar_style
from .multiview_fusion import fuse_multiview_point_clouds, FusedCloud
from .gap_completion import complete_3d_gaps_and_surroundings
from .payload_packer import export_binary_ply, pack_cloud_for_webgl
from .html_viewer_builder import build_standalone_3d_html


@dataclass
class ScanResult:
    html_path: str
    ply_path: Optional[str]
    scan_2d_paths: List[str]
    total_particles: int
    orig_particles: int
    hallucinated_particles: int
    num_views: int
    elapsed_sec: float
    camera_summaries: List[dict]


def run_particle_scanner_pipeline(
    image_paths: List[str],
    out_html_path: str,
    out_ply_path: Optional[str] = None,
    out_scan_2d_dir: Optional[str] = None,
    style_mode: str = "lidar_cyan",       # "lidar_cyan" | "hybrid_cyber" | "true_rgb"
    gap_mode: str = "full_360",           # "full_360" | "smart_fill" | "none"
    quality: str = "balanced",            # "fast" | "balanced" | "ultra"
    manual_yaw_deg: Optional[List[float]] = None,
    predictor: Optional[MoGe2Predictor] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> ScanResult:
    """
    Runs the complete 2D->3D LiDAR Particle Scanner on 1 or N images of a place.
    """
    t0 = time.time()
    if not image_paths:
        raise ValueError("At least one input image path is required.")

    def report(pct: int, msg: str):
        print(f"[{pct:3d}%] {msg}")
        if progress_cb is not None:
            progress_cb(pct, msg)

    if quality == "pocket":
        # phone-capture tier: one keyframe, ~1 GB peak RAM, sub-40 s on a small CPU.
        # POCKET_QUALITY=low shrinks it further for very small devices / CI boxes.
        work_max_dim, num_tokens, sub_step, max_pts = 640, 1024, 1, 320_000
        _lq = os.environ.get("POCKET_QUALITY", "").lower()
        if _lq in ("low", "lite", "min"):
            work_max_dim, num_tokens, sub_step, max_pts = 448, 784, 1, 190_000
    elif quality == "fast":
        work_max_dim, num_tokens, sub_step, max_pts = 720, 1200, 1, 550_000
    elif quality == "ultra":
        work_max_dim, num_tokens, sub_step, max_pts = 1280, 1800, 1, 1_450_000
    else:
        work_max_dim, num_tokens, sub_step, max_pts = 960, 1500, 1, 1_050_000

    # Scale per-view pixel step automatically when fusing many views so RAM stays smooth
    n_views = len(image_paths)
    if n_views >= 6 and sub_step == 1:
        sub_step = 2

    moge = predictor or MoGe2Predictor(num_tokens=num_tokens)

    geoms = []
    styled_list = []
    scan_2d_paths: List[str] = []
    if out_scan_2d_dir:
        os.makedirs(out_scan_2d_dir, exist_ok=True)

    for idx, p in enumerate(image_paths):
        pct_base = 8 + int(45 * (idx / max(n_views, 1)))
        base_name = os.path.splitext(os.path.basename(p))[0]
        report(pct_base, f"تحليل العمق الهندسي ثلاثي الأبعاد للصورة ({idx + 1}/{n_views}): {base_name}")

        try:
            with Image.open(p) as pil_im:
                pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
                rgb = np.asarray(pil_im, dtype=np.uint8).copy()
        except Exception:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Cannot read image: {p}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        geom = moge.infer_view(
            rgb,
            view_id=idx,
            name=base_name,
            work_max_dim=work_max_dim,
            num_tokens=num_tokens,
        )
        dense_rgb, stipple_rgb, active_mask = generate_lidar_style(geom, style_mode=style_mode)

        if out_scan_2d_dir:
            s2d_path = os.path.join(out_scan_2d_dir, f"{base_name}_lidar_scan.png")
            cv2.imwrite(s2d_path, cv2.cvtColor(stipple_rgb, cv2.COLOR_RGB2BGR))
            scan_2d_paths.append(s2d_path)

        geoms.append(geom)
        styled_list.append((dense_rgb, stipple_rgb, active_mask))

    if predictor is None:
        del moge
        gc.collect()

    report(58, f"دمج ومطابقة الزوايا ثلاثية الأبعاد ({n_views} صورة) عبر خوارزمية Sim(3) RANSAC + ICP...")
    fused: FusedCloud = fuse_multiview_point_clouds(
        geoms=geoms,
        styled_outputs=styled_list,
        fill_dark_surfaces=(gap_mode != "none"),
        densify_grazing=(gap_mode != "none"),
        subsample_step=sub_step,
        manual_yaw_deg=manual_yaw_deg,
    )

    if gap_mode != "none":
        report(74, "ملء الفراغات وتخيّل الأسطح المحجوبة والمحيط ثلاثي الأبعاد تلقائياً...")
        fused = complete_3d_gaps_and_surroundings(
            cloud=fused,
            geoms=geoms,
            mode=gap_mode,
            max_total_particles=max_pts,
        )

    if out_ply_path:
        report(86, f"تصدير ملف السحابة المترية ثلاثي الأبعاد (.PLY): {os.path.basename(out_ply_path)}")
        os.makedirs(os.path.dirname(os.path.abspath(out_ply_path)), exist_ok=True)
        export_binary_ply(fused, out_ply_path)

    report(92, "ضغط الجزيئات بترميز Morton 3D وبناء ملف العالم التفاعلي المستقل WebGL2 HTML...")
    packed = pack_cloud_for_webgl(fused)
    os.makedirs(os.path.dirname(os.path.abspath(out_html_path)), exist_ok=True)
    build_standalone_3d_html(
        packed=packed,
        ref_scan_rgb=styled_list[0][1],
        out_html_path=out_html_path,
    )

    elapsed = time.time() - t0
    report(100, f"اكتمل البناء بنجاح في {elapsed:.1f} ثانية! ({packed['meta']['count']:,} جزيئة)")

    return ScanResult(
        html_path=out_html_path,
        ply_path=out_ply_path,
        scan_2d_paths=scan_2d_paths,
        total_particles=packed["meta"]["count"],
        orig_particles=packed["meta"]["origScanCount"],
        hallucinated_particles=packed["meta"]["hallucinatedCount"],
        num_views=n_views,
        elapsed_sec=elapsed,
        camera_summaries=packed["meta"]["cameras"],
    )
