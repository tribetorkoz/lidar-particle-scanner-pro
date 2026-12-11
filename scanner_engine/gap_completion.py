#!/usr/bin/env python3
"""
scanner_engine/gap_completion.py
--------------------------------
Universal Automatic 3D Gap-Filler & Occluded Blind-Spot Hallucinator (Zero Scene Hardcoding!):
  1. Multi-Camera Free-Space Ray-Carving Filter (guarantees zero hallucinated points block real views!)
  2. Automatic Sloped Ground / Floor Plane Fitting & Shadow/Surround Completion
  3. Sequential RANSAC Dominant Architectural Wall/Facade Plane Extraction & De-Occlusion
  4. Nearest-Neighbor Local Palette Transfer (cKDTree) + Authentic LiDAR Scintillation
  5. Optional 360° Observer Backdrop & Night-Sky Star Pinpoints
"""

from __future__ import annotations
from typing import List, Tuple
import numpy as np
from scipy.spatial import cKDTree
from .depth_moge2 import ViewGeometry
from .multiview_fusion import FusedCloud, RegisteredCamera


def complete_3d_gaps_and_surroundings(
    cloud: FusedCloud,
    geoms: List[ViewGeometry],
    mode: str = "full_360",
    max_total_particles: int = 1_150_000,
    seed: int = 20261129,
) -> FusedCloud:
    """
    Fills occlusion holes, floor/road shadows, hidden wall extensions, and optional 360° surroundings.
    mode in {"none", "smart_fill", "full_360"}
    """
    if mode == "none" or len(cloud.positions) < 200:
        return cloud

    rng = np.random.default_rng(seed)
    P_real = cloud.positions
    C_real = cloud.colors
    N_real = cloud.normals
    cams = cloud.cameras

    # Scene bounding box (robust 2nd..98th percentile to ignore distant star pinpoints)
    p_lo = np.percentile(P_real, 2.0, axis=0)
    p_hi = np.percentile(P_real, 98.0, axis=0)
    span_xz = float(max(p_hi[0] - p_lo[0], p_hi[2] - p_lo[2], 3.0))
    is_outdoor = bool((~geoms[0].valid_mask).mean() > 0.03 or span_xz > 18.0)

    spacing_base = float(np.clip(span_xz / 340.0, 0.045, 0.16))
    vox_size = spacing_base * 0.92

    def vox_hash(pts: np.ndarray) -> np.ndarray:
        q = np.floor(pts / vox_size).astype(np.int64)
        qx = (q[:, 0] + 1000000) & 0x1FFFFF
        qy = (q[:, 1] + 1000000) & 0x1FFFFF
        qz = (q[:, 2] + 1000000) & 0x1FFFFF
        return (qx << 42) | (qy << 21) | qz

    occupied = set(vox_hash(P_real).tolist())

    # Fast cKDTree on subsampled real surface points for local LiDAR color transfer
    real_surf_mask = np.linalg.norm(P_real - cams[0].cam_pos_world.astype(np.float32)[None, :], axis=-1) < 48.0
    P_surf = P_real[real_surf_mask] if real_surf_mask.sum() > 100 else P_real
    C_surf = C_real[real_surf_mask] if real_surf_mask.sum() > 100 else C_real
    sub_tree_idx = rng.choice(len(P_surf), size=min(35000, len(P_surf)), replace=False)
    color_tree = cKDTree(P_surf[sub_tree_idx])
    tree_colors = C_surf[sub_tree_idx].astype(np.float32)

    # Precompute world-to-camera transforms for Multi-Camera Free-Space Carving
    cam_checks = []
    for cam, geom in zip(cams, geoms):
        R_w2c = cam.R_cam_to_world.T
        pos_w = cam.cam_pos_world.astype(np.float32)
        H_g, W_g = geom.depth_m.shape
        cam_checks.append((R_w2c, pos_w, float(cam.scale), geom.fx, geom.fy, W_g, H_g, geom.depth_m, geom.valid_mask))

    def filter_ray_consistent(
        cand_p: np.ndarray,
        cand_n: np.ndarray,
        is_ground: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(cand_p) == 0:
            return cand_p, cand_n
        keys = vox_hash(cand_p)
        keep = np.fromiter((int(k) not in occupied for k in keys), dtype=bool, count=len(keys))
        if not np.any(keep):
            return cand_p[:0], cand_n[:0]

        cand_p, cand_n, keys = cand_p[keep], cand_n[keep], keys[keep]
        ok_all_cams = np.ones(len(cand_p), dtype=bool)

        for R_w2c, pos_w, s_cam, fx, fy, W_g, H_g, depth_g, valid_g in cam_checks:
            rel = (cand_p - pos_w[None, :]) / max(s_cam, 1e-4)
            pc = rel @ R_w2c.T
            zc = -pc[:, 2]
            in_front = zc > 0.22
            if not np.any(in_front):
                continue
            u = np.zeros(len(cand_p), dtype=np.float32)
            v = np.zeros(len(cand_p), dtype=np.float32)
            u[in_front] = (pc[in_front, 0] / zc[in_front]) * fx + 0.5
            v[in_front] = -(pc[in_front, 1] / zc[in_front]) * fy + 0.5
            in_frust = in_front & (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
            if np.any(in_frust):
                ix = np.clip((u[in_frust] * W_g).astype(np.int32), 0, W_g - 1)
                iy = np.clip((v[in_frust] * H_g).astype(np.int32), 0, H_g - 1)
                obs_z = depth_g[iy, ix]
                obs_val = valid_g[iy, ix]
                tol = -0.10 if is_ground else 0.16
                # Point must NOT appear in front of observed solid surfaces or inside clear sky!
                ok_cam = obs_val & (zc[in_frust] > obs_z + tol)
                ok_all_cams[in_frust] &= ok_cam

        cand_p = cand_p[ok_all_cams]
        cand_n = cand_n[ok_all_cams]
        for k in keys[ok_all_cams]:
            occupied.add(int(k))
        return cand_p, cand_n

    def colorize_from_scene(pts: np.ndarray, cyan_boost: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        if len(pts) == 0:
            return np.zeros((0, 3), np.uint8), np.zeros(0, np.float32)
        _, nn = color_tree.query(pts, k=3)
        base_c = tree_colors[nn].mean(axis=1)
        if cyan_boost > 0.0:
            base_c = base_c + cyan_boost * np.array([[22.0, 58.0, 72.0]], dtype=np.float32)
        sparkle = rng.choice(
            [0.74, 0.92, 1.04, 1.24, 1.44],
            size=(len(pts), 1),
            p=[0.18, 0.32, 0.28, 0.15, 0.07],
        ).astype(np.float32)
        cols = np.clip(base_c * sparkle, 18, 250).astype(np.uint8)
        d_home = np.linalg.norm(pts - cams[0].cam_pos_world.astype(np.float32)[None, :], axis=-1)
        rads = np.clip(0.004 + 0.0012 * d_home, 0.0045, 0.036).astype(np.float32)
        return cols, rads

    synth_P, synth_C, synth_N, synth_R = [], [], [], []

    # =========================================================================
    # 1. Automatic Sloped Ground / Floor Plane Detection & Occlusion Completion
    # =========================================================================
    y_cut = p_lo[1] + 0.32 * (p_hi[1] - p_lo[1])
    floor_mask = (N_real[:, 1] > 0.72) & (P_real[:, 1] <= y_cut)
    if floor_mask.sum() >= 80:
        pf = P_real[floor_mask]
        # Fit robust plane y = a*x + b*z + c using median-trimmed least squares
        y_med = np.median(pf[:, 1])
        inl_f = np.abs(pf[:, 1] - y_med) < max(0.45, 0.08 * span_xz)
        pf_in = pf[inl_f] if inl_f.sum() >= 40 else pf
        A_f = np.column_stack([pf_in[:, 0], pf_in[:, 2], np.ones(len(pf_in), dtype=np.float32)])
        coef, _, _, _ = np.linalg.lstsq(A_f, pf_in[:, 1], rcond=None)
        ax_s = float(np.clip(coef[0], -0.06, 0.06))
        az_s = float(np.clip(coef[1], -0.06, 0.06))
        c_f = float(coef[2])

        pad_g = 0.35 * span_xz if mode == "full_360" else 0.08 * span_xz
        gx0, gx1 = float(p_lo[0] - pad_g), float(p_hi[0] + pad_g)
        gz0, gz1 = float(p_lo[2] - pad_g), float(min(p_hi[2] + pad_g, cams[0].cam_pos_world[2] + pad_g))

        nx_g = max(8, min(420, int((gx1 - gx0) / spacing_base)))
        nz_g = max(8, min(420, int((gz1 - gz0) / spacing_base)))
        xs_g = np.linspace(gx0, gx1, nx_g, dtype=np.float32)
        zs_g = np.linspace(gz0, gz1, nz_g, dtype=np.float32)
        XG, ZG = np.meshgrid(xs_g, zs_g, indexing="xy")
        XG = XG.ravel() + rng.uniform(-0.38 * spacing_base, 0.38 * spacing_base, size=XG.size).astype(np.float32)
        ZG = ZG.ravel() + rng.uniform(-0.38 * spacing_base, 0.38 * spacing_base, size=ZG.size).astype(np.float32)
        YG = ax_s * XG + az_s * ZG + c_f + rng.normal(0.0, 0.01, size=XG.size).astype(np.float32)

        cand_floor = np.stack([XG, YG, ZG], axis=-1)
        n_floor_vec = np.array([-ax_s, 1.0, -az_s], dtype=np.float32)
        n_floor_vec /= np.linalg.norm(n_floor_vec)
        cand_fn = np.broadcast_to(n_floor_vec, cand_floor.shape).copy()

        fp, fn = filter_ray_consistent(cand_floor, cand_fn, is_ground=True)
        if len(fp) > 0:
            fc, fr = colorize_from_scene(fp, cyan_boost=0.12)
            synth_P.append(fp); synth_C.append(fc); synth_N.append(fn); synth_R.append(fr)

    # =========================================================================
    # 2. Sequential RANSAC Dominant Architectural Wall Planes (De-Occlusion!)
    # =========================================================================
    wall_cand_mask = (np.abs(N_real[:, 1]) < 0.30) & real_surf_mask
    if wall_cand_mask.sum() >= 300:
        pw_rem = P_real[wall_cand_mask].copy()
        nw_rem = N_real[wall_cand_mask].copy()
        plane_tol = max(0.08, spacing_base * 1.3)

        for _ in range(5):
            if len(pw_rem) < 220:
                break
            # Sample 180 random wall point-normal pairs as RANSAC plane hypotheses
            h_idx = rng.integers(0, len(pw_rem), size=min(180, len(pw_rem)))
            hyp_p = pw_rem[h_idx]
            hyp_n = nw_rem[h_idx].copy()
            hyp_n[:, 1] = 0.0  # crisp vertical architectural walls
            n_len = np.linalg.norm(hyp_n, axis=1, keepdims=True)
            valid_h = (n_len[:, 0] > 0.5)
            if not np.any(valid_h):
                break
            hyp_p, hyp_n = hyp_p[valid_h], hyp_n[valid_h] / n_len[valid_h]

            # Evaluate inliers
            sub_eval = rng.choice(len(pw_rem), size=min(5000, len(pw_rem)), replace=False)
            pe, ne = pw_rem[sub_eval], nw_rem[sub_eval]
            # dist: (H, E)
            dists = np.abs(np.matmul(hyp_n, pe.T) - np.sum(hyp_p * hyp_n, axis=1, keepdims=True))
            ang_ok = np.matmul(hyp_n, ne.T) > 0.78
            inl_mat = (dists < plane_tol) & ang_ok
            counts = inl_mat.sum(axis=1)
            best_h = int(np.argmax(counts))
            if counts[best_h] < 90:
                break

            n_plane = hyp_n[best_h]
            p0_plane = hyp_p[best_h]
            full_inl = (
                (np.abs((pw_rem - p0_plane[None, :]) @ n_plane) < plane_tol * 1.25)
                & ((nw_rem @ n_plane) > 0.72)
            )
            pts_pl = pw_rem[full_inl]
            pw_rem = pw_rem[~full_inl]
            nw_rem = nw_rem[~full_inl]

            # Tangent basis (u_vec horizontal along wall, v_vec = +Y up)
            u_vec = np.array([-n_plane[2], 0.0, n_plane[0]], dtype=np.float32)
            u_vec /= max(np.linalg.norm(u_vec), 1e-6)
            v_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            center_pl = np.median(pts_pl, axis=0)

            u_coords = (pts_pl - center_pl[None, :]) @ u_vec
            v_coords = pts_pl[:, 1]
            u_min, u_max = float(np.percentile(u_coords, 2)), float(np.percentile(u_coords, 98))
            v_min, v_max = float(min(0.0, np.percentile(v_coords, 3))), float(np.percentile(v_coords, 98))

            ext_u = (0.30 if mode == "full_360" else 0.12) * max(u_max - u_min, 2.5)
            u0, u1 = u_min - ext_u, u_max + ext_u
            nu = max(6, min(320, int((u1 - u0) / (spacing_base * 1.1))))
            nv = max(6, min(200, int((v_max - v_min) / (spacing_base * 1.1))))

            uu, vv = np.meshgrid(
                np.linspace(u0, u1, nu, dtype=np.float32),
                np.linspace(v_min, v_max, nv, dtype=np.float32),
                indexing="xy",
            )
            uu = uu.ravel() + rng.uniform(-0.36 * spacing_base, 0.36 * spacing_base, size=uu.size).astype(np.float32)
            vv = vv.ravel() + rng.uniform(-0.36 * spacing_base, 0.36 * spacing_base, size=vv.size).astype(np.float32)
            nn_j = rng.normal(0.0, 0.012, size=uu.size).astype(np.float32)

            origin_u = center_pl - np.array([0.0, center_pl[1], 0.0], dtype=np.float32)
            cand_w = origin_u[None, :] + uu[:, None] * u_vec[None, :] + vv[:, None] * v_vec[None, :] + nn_j[:, None] * n_plane[None, :]
            cand_wn = np.broadcast_to(n_plane, cand_w.shape).copy()

            wp, wn = filter_ray_consistent(cand_w, cand_wn, is_ground=False)
            if len(wp) > 0:
                wc, wr = colorize_from_scene(wp, cyan_boost=0.16)
                synth_P.append(wp); synth_C.append(wc); synth_N.append(wn); synth_R.append(wr)

    # =========================================================================
    # 3. Clean 360° Night-Sky Star Pinpoints (when mode == "full_360" & outdoor)
    # =========================================================================
    if mode == "full_360" and is_outdoor:
        c0_pos = cams[0].cam_pos_world.astype(np.float32)
        n_stars = 650
        th = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
        ph = rng.uniform(0.20, 1.42, size=n_stars)
        rd = rng.uniform(48.0, 74.0, size=n_stars)
        sp_pts = np.stack([
            c0_pos[0] + rd * np.cos(ph) * np.cos(th),
            max(6.0, p_hi[1]) + rd * np.sin(ph),
            c0_pos[2] + rd * np.cos(ph) * np.sin(th),
        ], axis=-1).astype(np.float32)
        sp_nrm = np.broadcast_to(np.array([0.0, -1.0, 0.0], dtype=np.float32), sp_pts.shape).copy()
        sp_pts, sp_nrm = filter_ray_consistent(sp_pts, sp_nrm, is_ground=False)
        if len(sp_pts) > 0:
            sc = rng.integers(120, 240, size=(len(sp_pts), 3), dtype=np.uint8)
            sr = np.full(len(sp_pts), 0.052, dtype=np.float32)
            synth_P.append(sp_pts); synth_C.append(sc); synth_N.append(sp_nrm); synth_R.append(sr)

    if not synth_P:
        return cloud

    P_add = np.concatenate(synth_P, axis=0)
    C_add = np.concatenate(synth_C, axis=0)
    N_add = np.concatenate(synth_N, axis=0)
    R_add = np.concatenate(synth_R, axis=0)

    # Cap total budget gracefully if huge multi-view cloud
    budget_rem = max(20_000, max_total_particles - len(P_real))
    if len(P_add) > budget_rem:
        keep_sub = rng.choice(len(P_add), size=budget_rem, replace=False)
        P_add, C_add, N_add, R_add = P_add[keep_sub], C_add[keep_sub], N_add[keep_sub], R_add[keep_sub]

    H_add = np.ones(len(P_add), dtype=np.uint8)
    V_add = np.full(len(P_add), 65535, dtype=np.uint16)

    print(f"[Gap-Completion] Added {len(P_add):,} de-occluded & 360° surround particles (Total: {len(P_real) + len(P_add):,})")
    return FusedCloud(
        positions=np.concatenate([P_real, P_add], axis=0),
        colors=np.concatenate([C_real, C_add], axis=0),
        normals=np.concatenate([N_real, N_add], axis=0),
        radii=np.concatenate([R_real := cloud.radii, R_add], axis=0),
        hallucinated=np.concatenate([cloud.hallucinated, H_add], axis=0),
        view_ids=np.concatenate([cloud.view_ids, V_add], axis=0),
        cameras=cams,
    )
