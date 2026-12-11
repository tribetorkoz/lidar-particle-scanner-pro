#!/usr/bin/env python3
"""
scanner_engine/lidar_stylizer.py
--------------------------------
Transforms ANY ordinary RGB photo into an authentic 3D LiDAR Laser Particle Scan:
  - Pitch-black infinite sky void (#000000) with silhouette laser dispersion wisps & crisp stars
  - Glowing electric-cyan architectural wireframe ridges (fused RGB edges + 3D normal creases + depth silhouettes)
  - Authentic laser reflectance ramp (cool cyan-slate ground, silver-ice walls, subtle warm material memory)
  - Halftone / blue-noise laser stipple mask for crisp 2D PNG & porous 3D LiDAR rendering
  - Auto-detection if an uploaded image is already a pre-stylized dark particle scan
"""

from __future__ import annotations
from typing import Tuple
import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from .depth_moge2 import ViewGeometry


def is_already_particle_scan(img_rgb: np.ndarray) -> bool:
    """Detect whether an image is already a dark-void stippled LiDAR particle scan."""
    max_c = img_rgb.max(axis=-1)
    black_ratio = float((max_c <= 14).mean())
    bright_ratio = float((max_c >= 150).mean())
    # High-contrast stipple on pure black background: >35% near-black pixels yet crisp bright particles
    gx = np.abs(np.diff(max_c.astype(np.int16), axis=1)).mean()
    return (black_ratio > 0.34) and (bright_ratio > 0.015) and (gx > 14.0)


def generate_lidar_style(
    geom: ViewGeometry,
    style_mode: str = "lidar_cyan",
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Given a ViewGeometry, produces:
      1. dense_lidar_rgb:   (H, W, 3) uint8 continuous LiDAR-styled RGB for all surfaces (used for gap-free 3D!)
      2. stipple_scan_rgb:  (H, W, 3) uint8 porous stippled 2D LiDAR particle-scan image on #000000 background!
      3. active_mask:       (H, W) bool mask of primary particles (before dark-fill / gap-fill)
    style_mode in {"lidar_cyan", "hybrid_cyber", "true_rgb"}
    """
    rng = np.random.default_rng(seed + geom.view_id * 97)
    img_rgb = geom.img_rgb
    H, W = img_rgb.shape[:2]

    if style_mode == "true_rgb":
        active = geom.valid_mask & (~geom.bridge_mask)
        preview = np.where(geom.valid_mask[..., None], img_rgb, 0).astype(np.uint8)
        return img_rgb.copy(), preview, active

    # If input image is ALREADY a particle scan (e.g. world_particle_scan.png), preserve its exact pixels!
    if is_already_particle_scan(img_rgb) and style_mode == "lidar_cyan":
        max_c = img_rgb.max(axis=-1)
        has_dot = max_c > 14
        # Synthesize dense surface colors for dark shadow areas from local neighborhood dilatation + normal shading
        dilated = cv2.dilate(img_rgb, np.ones((7, 7), np.uint8))
        nrm_world = (geom.normals_cam @ geom.R_cam_to_world.T).astype(np.float32)
        horiz = np.clip(np.abs(nrm_world[:, :, 1]), 0.0, 1.0)
        fallback = np.stack([
            38.0 + 30.0 * (1.0 - horiz),
            68.0 + 28.0 * horiz,
            82.0 + 34.0 * horiz,
        ], axis=-1)
        dense_col = np.where(
            (dilated.max(axis=-1) > 22)[..., None],
            np.clip(dilated.astype(np.float32) * 0.72, 22, 245),
            fallback,
        ).astype(np.uint8)
        dense_col = np.where(has_dot[..., None], img_rgb, dense_col)
        sky_wisp = (~geom.valid_mask) & has_dot & (geom.dist_to_sky <= 16.0) & (geom.depth_m < 14.0)
        local_star = (~geom.valid_mask) & has_dot & (geom.dist_to_sky > 42.0) & (max_c == maximum_filter(max_c, size=9)) & (max_c > 35)
        active = ((geom.valid_mask & has_dot) | sky_wisp | local_star) & (~geom.bridge_mask)
        return dense_col, img_rgb.copy(), active

    # -------------------------------------------------------------------------
    # Full Procedural LiDAR Particle-Scan Synthesis for ANY Ordinary Photo!
    # -------------------------------------------------------------------------
    f_rgb = img_rgb.astype(np.float32) / 255.0
    gray_u8 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    eq_u8 = clahe.apply(gray_u8)
    eq_f = eq_u8.astype(np.float32) / 255.0

    # 1. Multi-Cue 3D + Photometric Structural Edge Ridge Detector
    gx_rgb = cv2.Sobel(eq_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_rgb = cv2.Sobel(eq_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_rgb = np.hypot(gx_rgb, gy_rgb)
    grad_rgb = np.clip(grad_rgb / (np.percentile(grad_rgb, 96) + 1e-5), 0.0, 1.0)

    canny_fine = cv2.Canny(eq_u8, 55, 145).astype(np.float32) / 255.0
    canny_soft = cv2.GaussianBlur(canny_fine, (3, 3), 0.7)

    # 3D Normal Creases (captures real architectural corners!)
    nx_dx = cv2.Sobel(geom.normals_cam[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    ny_dy = cv2.Sobel(geom.normals_cam[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)
    nz_dz = np.hypot(
        cv2.Sobel(geom.normals_cam[:, :, 2], cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(geom.normals_cam[:, :, 2], cv2.CV_32F, 0, 1, ksize=3),
    )
    grad_nrm = np.clip((np.abs(nx_dx) + np.abs(ny_dy) + nz_dz) * 0.45, 0.0, 1.0)

    # 3D Log-Depth Silhouettes
    log_d = np.log(np.clip(geom.depth_m, 0.12, 250.0))
    grad_d = np.hypot(
        cv2.Sobel(log_d, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(log_d, cv2.CV_32F, 0, 1, ksize=3),
    )
    grad_d = np.clip(grad_d * 2.2, 0.0, 1.0)

    ridge = np.clip(0.45 * grad_rgb + 0.42 * canny_soft + 0.35 * grad_nrm + 0.45 * grad_d, 0.0, 1.0)
    ridge *= geom.valid_mask.astype(np.float32)

    # 2. Laser Reflectance Color Carrier
    nrm_world = (geom.normals_cam @ geom.R_cam_to_world.T).astype(np.float32)
    horiz = np.clip(np.abs(nrm_world[:, :, 1]), 0.0, 1.0)

    luma = 0.299 * f_rgb[:, :, 0] + 0.587 * f_rgb[:, :, 1] + 0.114 * f_rgb[:, :, 2]
    refl = 0.18 + 0.72 * np.power(np.clip(0.55 * eq_f + 0.45 * luma, 0.02, 1.0), 0.78)

    if style_mode == "hybrid_cyber":
        color_mix = 0.48
    else:
        color_mix = 0.20

    # Cool cyan-slate on horizontal planes, bright silver-ice on vertical structures + electric cyan ridges
    carrier_r = refl * (0.56 * horiz + 0.88 * (1.0 - horiz))
    carrier_g = refl * (0.94 * horiz + 0.96 * (1.0 - horiz))
    carrier_b = refl * (1.08 * horiz + 1.00 * (1.0 - horiz))

    out_r = (1.0 - color_mix) * carrier_r + color_mix * f_rgb[:, :, 0] + 0.42 * ridge
    out_g = (1.0 - color_mix) * carrier_g + color_mix * f_rgb[:, :, 1] + 0.82 * ridge
    out_b = (1.0 - color_mix) * carrier_b + color_mix * f_rgb[:, :, 2] + 0.92 * ridge

    # Laser speckle micro-scintillation
    speckle = rng.choice(
        [0.74, 0.92, 1.05, 1.24, 1.46],
        size=(H, W),
        p=[0.18, 0.32, 0.27, 0.16, 0.07],
    ).astype(np.float32)

    dense_f = np.stack([out_r * speckle, out_g * speckle, out_b * speckle], axis=-1) * 232.0
    dense_lidar_rgb = np.clip(dense_f, 18, 255).astype(np.uint8)

    # 3. Stippled 2D Particle Scan Image (on #000000 void with silhouette wisps & stars)
    # Probability of a bright laser dot increases on ridges and brighter surfaces
    dot_prob = np.clip(0.24 + 0.44 * eq_f + 0.58 * ridge, 0.18, 0.97)
    # 2x2 structured jittered sub-cell stippling so dots look crisp & discrete like real LiDAR!
    rand_map = rng.random((H, W), dtype=np.float32)
    stipple_keep = geom.valid_mask & (~geom.bridge_mask) & (rand_map < dot_prob)

    # Delicate upward laser dispersion wisps along upper silhouettes bordering sky
    wisp_band = (~geom.valid_mask) & (geom.dist_to_sky > 0.5) & (geom.dist_to_sky <= 15.0) & (geom.depth_m < 18.0)
    wisp_prob = np.exp(-geom.dist_to_sky / 5.5) * 0.22
    wisps = wisp_band & (rng.random((H, W)) < wisp_prob)

    # Crisp sparse sky star pinpoints
    star_cand = (~geom.valid_mask) & (geom.dist_to_sky > 36.0) & (rng.random((H, W)) < 0.0012)

    stipple_scan_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    stipple_scan_rgb[stipple_keep] = dense_lidar_rgb[stipple_keep]
    if np.any(wisps):
        stipple_scan_rgb[wisps] = np.clip(
            dense_lidar_rgb[wisps].astype(np.float32) * 1.15 + np.array([25.0, 75.0, 90.0]),
            60, 255,
        ).astype(np.uint8)
    if np.any(star_cand):
        n_s = int(star_cand.sum())
        s_val = rng.integers(135, 245, size=(n_s, 1), dtype=np.uint8)
        stipple_scan_rgb[star_cand] = np.concatenate([
            (s_val * 0.82).astype(np.uint8),
            (s_val * 0.96).astype(np.uint8),
            s_val,
        ], axis=-1)

    active_mask = stipple_keep | wisps | star_cand
    return dense_lidar_rgb, stipple_scan_rgb, active_mask
