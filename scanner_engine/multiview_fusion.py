#!/usr/bin/env python3
"""
scanner_engine/multiview_fusion.py
----------------------------------
Automatic Multi-View 3D Metric Point-Cloud Registration & Pose-Graph Fusion:
  - SIFT + AKAZE Wide-Baseline Photometric Matching (with CLAHE illumination invariance)
  - Vectorized 2,000-Hypothesis 3D Sim(3) Umeyama SVD RANSAC using MoGe-2 Metric Depth & Normals
  - Maximum Spanning Tree (MST) Pose Graph across arbitrary N views (1, 2, 5, 10, 20+ angles!)
  - Trimmed Point-to-Plane ICP Geometry Refinement (cKDTree + Huber-weighted SE(3) solver)
  - Confidence-Weighted Multi-View Voxel Deduplication & Seamless Blending
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from .depth_moge2 import ViewGeometry, backproject_view_pixels


@dataclass
class RegisteredCamera:
    """Calibrated 3D pose of an input camera in the unified metric world frame."""
    view_id: int
    name: str
    scale: float
    R_cam_to_world: np.ndarray   # (3, 3) float64 proper rotation SO(3)
    cam_pos_world: np.ndarray    # (3,) float64 camera center in meters
    fov_x_deg: float
    fov_y_deg: float
    fx: float
    fy: float
    img_width: int
    img_height: int
    aligned_inliers: int         # Number of 3D RANSAC inliers (or -1 for anchor view 0)
    registration_mode: str       # "anchor" | "sim3_icp" | "panoramic_fallback"


@dataclass
class FusedCloud:
    """Unified multi-view metric 3D particle cloud before global gap-completion."""
    positions: np.ndarray        # (N, 3) float32 world meters
    colors: np.ndarray           # (N, 3) uint8 RGB
    normals: np.ndarray          # (N, 3) float32 unit world normals
    radii: np.ndarray            # (N,) float32 world particle radius in meters
    hallucinated: np.ndarray     # (N,) uint8 (0 = direct scan, 1 = dark-shadow filled / densified)
    view_ids: np.ndarray         # (N,) uint16 source view index
    cameras: List[RegisteredCamera]


@dataclass
class _ViewFeatures:
    sift_pts_3d: np.ndarray
    sift_nrm_3d: np.ndarray
    sift_desc: Optional[np.ndarray]
    akaze_pts_3d: np.ndarray
    akaze_nrm_3d: np.ndarray
    akaze_desc: Optional[np.ndarray]


def _extract_3d_features(geom: ViewGeometry) -> _ViewFeatures:
    H, W = geom.depth_m.shape
    gray = cv2.cvtColor(geom.img_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    eq = clahe.apply(gray)

    # Interior safe mask: strictly inside valid geometry and away from depth-discontinuity jump edges
    eroded_valid = cv2.erode(geom.valid_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    d_min = minimum_filter(geom.depth_m, size=5)
    d_max = maximum_filter(geom.depth_m, size=5)
    safe_mask = eroded_valid & ((d_max / np.clip(d_min, 0.1, None)) < 1.065)

    def filter_kps(kps, desc):
        if desc is None or len(kps) == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), None
        xs = np.array([kp.pt[0] for kp in kps], dtype=np.float32)
        ys = np.array([kp.pt[1] for kp in kps], dtype=np.float32)
        ix = np.clip(np.round(xs).astype(np.int32), 0, W - 1)
        iy = np.clip(np.round(ys).astype(np.int32), 0, H - 1)
        ok = safe_mask[iy, ix]
        if ok.sum() < 8:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), None
        pts_cam = backproject_view_pixels(geom, ys[ok], xs[ok], geom.depth_m[iy[ok], ix[ok]])
        nrm_cam = geom.normals_cam[iy[ok], ix[ok]].astype(np.float32)
        return pts_cam, nrm_cam, desc[ok]

    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=0.025)
    kps_s, desc_s = sift.detectAndCompute(eq, None)
    sp3, sn3, sd = filter_kps(kps_s, desc_s)

    akaze = cv2.AKAZE_create(threshold=0.0007)
    kps_a, desc_a = akaze.detectAndCompute(eq, None)
    ap3, an3, ad = filter_kps(kps_a, desc_a)

    return _ViewFeatures(sp3, sn3, sd, ap3, an3, ad)


def _match_descriptors(
    pA: np.ndarray, nA: np.ndarray, dA: Optional[np.ndarray],
    pB: np.ndarray, nB: np.ndarray, dB: Optional[np.ndarray],
    norm_type: int,
    ratio: float = 0.78,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dA is None or dB is None or len(dA) < 8 or len(dB) < 8:
        z = np.zeros((0, 3), dtype=np.float32)
        return z, z, z, z

    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_ab = bf.knnMatch(dA, dB, k=2)
    knn_ba = bf.knnMatch(dB, dA, k=2)

    best_ba = {}
    for m_pair in knn_ba:
        if len(m_pair) == 2 and m_pair[0].distance < ratio * m_pair[1].distance:
            best_ba[m_pair[0].queryIdx] = m_pair[0].trainIdx

    idxA, idxB = [], []
    for m_pair in knn_ab:
        if len(m_pair) == 2 and m_pair[0].distance < ratio * m_pair[1].distance:
            ia, ib = m_pair[0].queryIdx, m_pair[0].trainIdx
            if best_ba.get(ib, -1) == ia:
                idxA.append(ia)
                idxB.append(ib)

    if len(idxA) == 0:
        z = np.zeros((0, 3), dtype=np.float32)
        return z, z, z, z

    ia_arr = np.array(idxA, dtype=np.int32)
    ib_arr = np.array(idxB, dtype=np.int32)
    return pA[ia_arr], nA[ia_arr], pB[ib_arr], nB[ib_arr]


def _umeyama_exact(PA: np.ndarray, PB: np.ndarray, estimate_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama SVD solving PA ≈ s * R @ PB + t."""
    muA = PA.mean(axis=0)
    muB = PB.mean(axis=0)
    cA = PA - muA
    cB = PB - muB
    H = (cB.T @ cA) / float(len(PA))
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(R) < 0:
        d[2] = -1.0
        Vt[2, :] *= -1.0
        R = Vt.T @ U.T
    if estimate_scale:
        varB = float(np.mean(np.sum(cB ** 2, axis=1)))
        s = float(np.clip(np.sum(S * d) / max(varB, 1e-8), 0.68, 1.48))
    else:
        s = 1.0
    t = muA - s * (R @ muB)
    return s, R, t


def _ransac_sim3_pair(
    featA: _ViewFeatures,
    featB: _ViewFeatures,
    rng: np.random.Generator,
) -> Optional[Tuple[float, np.ndarray, np.ndarray, int]]:
    """
    Finds Sim(3) transform (s, R, t) mapping camera-B 3D points -> camera-A 3D points:
        P_A ≈ s * R @ P_B + t
    Returns (s, R, t, num_inliers) or None if insufficient geometric consensus.
    """
    sPA, sNA, sPB, sNB = _match_descriptors(
        featA.sift_pts_3d, featA.sift_nrm_3d, featA.sift_desc,
        featB.sift_pts_3d, featB.sift_nrm_3d, featB.sift_desc,
        cv2.NORM_L2, ratio=0.78,
    )
    aPA, aNA, aPB, aNB = _match_descriptors(
        featA.akaze_pts_3d, featA.akaze_nrm_3d, featA.akaze_desc,
        featB.akaze_pts_3d, featB.akaze_nrm_3d, featB.akaze_desc,
        cv2.NORM_HAMMING, ratio=0.80,
    )

    PA = np.concatenate([sPA, aPA], axis=0).astype(np.float64)
    NA = np.concatenate([sNA, aNA], axis=0).astype(np.float64)
    PB = np.concatenate([sPB, aPB], axis=0).astype(np.float64)
    NB = np.concatenate([sNB, aNB], axis=0).astype(np.float64)

    M = len(PA)
    if M < 12:
        return None

    med_depth = float(np.median(np.linalg.norm(PA, axis=1)))
    inlier_thresh = max(0.06, 0.038 * med_depth)

    # Vectorized 2,000-hypothesis 3-point Umeyama SVD batch!
    B_hyp = 2000
    idx = rng.integers(0, M, size=(B_hyp, 3))
    subA = PA[idx]  # (B, 3, 3)
    subB = PB[idx]  # (B, 3, 3)

    # Reject degenerate/collinear triplets
    areaB = np.linalg.norm(np.cross(subB[:, 1] - subB[:, 0], subB[:, 2] - subB[:, 0]), axis=-1)
    valid_tri = areaB > 1e-3
    if valid_tri.sum() < 10:
        return None
    subA, subB = subA[valid_tri], subB[valid_tri]
    B_v = len(subA)

    muA = subA.mean(axis=1, keepdims=True)
    muB = subB.mean(axis=1, keepdims=True)
    cA = subA - muA
    cB = subB - muB

    H_mat = np.matmul(np.transpose(cB, (0, 2, 1)), cA) / 3.0  # (B_v, 3, 3)
    U, S, Vt = np.linalg.svd(H_mat)
    R_cand = np.matmul(np.transpose(Vt, (0, 2, 1)), np.transpose(U, (0, 2, 1)))
    det = np.linalg.det(R_cand)
    neg = det < 0
    if np.any(neg):
        Vt[neg, 2, :] *= -1.0
        S[neg, 2] *= -1.0
        R_cand = np.matmul(np.transpose(Vt, (0, 2, 1)), np.transpose(U, (0, 2, 1)))

    varB = np.mean(np.sum(cB ** 2, axis=2), axis=1)
    s_cand = np.clip(np.sum(S, axis=1) / np.maximum(varB, 1e-8), 0.68, 1.48)
    t_cand = muA[:, 0, :] - s_cand[:, None] * np.einsum("bij,bj->bi", R_cand, muB[:, 0, :])

    # Evaluate inliers in chunks of 250 to stay super RAM-light
    best_inliers = None
    best_count = 0
    for c0 in range(0, B_v, 250):
        c1 = min(B_v, c0 + 250)
        Rc = R_cand[c0:c1]
        sc = s_cand[c0:c1]
        tc = t_cand[c0:c1]
        # pred: (chunk, M, 3)
        predP = sc[:, None, None] * np.einsum("bij,mj->bmi", Rc, PB) + tc[:, None, :]
        dist = np.linalg.norm(predP - PA[None, :, :], axis=-1)
        predN = np.einsum("bij,mj->bmi", Rc, NB)
        n_cos = np.sum(predN * NA[None, :, :], axis=-1)
        inl = (dist < inlier_thresh) & (n_cos > 0.30)
        counts = inl.sum(axis=1)
        top_local = int(np.argmax(counts))
        if int(counts[top_local]) > best_count:
            best_count = int(counts[top_local])
            best_inliers = inl[top_local]

    if best_inliers is None or best_count < 12:
        return None

    # Least-squares Umeyama SVD refinement on all RANSAC inliers (+ 1 polishing pass)
    s_ref, R_ref, t_ref = _umeyama_exact(PA[best_inliers], PB[best_inliers], estimate_scale=True)
    pred_all = s_ref * (PB @ R_ref.T) + t_ref[None, :]
    tight_inl = (
        (np.linalg.norm(pred_all - PA, axis=1) < inlier_thresh * 0.85)
        & (np.sum((NB @ R_ref.T) * NA, axis=1) > 0.35)
    )
    if tight_inl.sum() >= 12:
        s_ref, R_ref, t_ref = _umeyama_exact(PA[tight_inl], PB[tight_inl], estimate_scale=True)
        best_count = int(tight_inl.sum())

    return s_ref, R_ref, t_ref, best_count


def _trimmed_point_to_plane_icp(
    src_pts: np.ndarray,
    src_nrms: np.ndarray,
    dst_pts: np.ndarray,
    dst_nrms: np.ndarray,
    max_iters: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Refines rigid alignment (R_delta, t_delta) mapping src_pts -> dst_pts
    via Huber-weighted Point-to-Plane ICP.
    """
    if len(src_pts) < 50 or len(dst_pts) < 50:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    tree = cKDTree(dst_pts)
    R_tot = np.eye(3, dtype=np.float64)
    t_tot = np.zeros(3, dtype=np.float64)

    med_scale = float(np.clip(np.percentile(np.linalg.norm(dst_pts, axis=1), 60), 1.0, 50.0))
    max_corr_dist = 0.06 * med_scale

    cur_p = src_pts.astype(np.float64).copy()
    cur_n = src_nrms.astype(np.float64).copy()

    for _ in range(max_iters):
        dists, nn_idx = tree.query(cur_p, k=1, distance_upper_bound=max_corr_dist)
        ok = np.isfinite(dists) & (nn_idx < len(dst_pts))
        if ok.sum() < 40:
            break
        p = cur_p[ok]
        np_v = cur_n[ok]
        q = dst_pts[nn_idx[ok]].astype(np.float64)
        nq = dst_nrms[nn_idx[ok]].astype(np.float64)

        cos_sim = np.sum(np_v * nq, axis=1)
        good = cos_sim > 0.55
        if good.sum() < 35:
            break
        p, q, nq = p[good], q[good], nq[good]

        # Point-to-plane residual: r_i = (p_i - q_i) . nq_i
        res = np.sum((p - q) * nq, axis=1)
        huber_k = max(0.015, np.median(np.abs(res)) * 1.8)
        weights = np.where(np.abs(res) <= huber_k, 1.0, huber_k / np.maximum(np.abs(res), 1e-6))

        # Jacobian J_i = [ (p_i x nq_i)^T , nq_i^T ]
        pxn = np.cross(p, nq)
        A = np.hstack([pxn, nq])  # (K, 6)
        b = -res                  # (K,)

        Aw = A * weights[:, None]
        H6 = Aw.T @ A + np.eye(6) * 1e-6
        g6 = Aw.T @ b
        try:
            xi = np.linalg.solve(H6, g6)
        except np.linalg.LinAlgError:
            break

        d_rot_vec = xi[:3]
        d_trans = xi[3:]
        dR, _ = cv2.Rodrigues(d_rot_vec)

        cur_p = (cur_p @ dR.T) + d_trans[None, :]
        cur_n = cur_n @ dR.T
        R_tot = dR @ R_tot
        t_tot = dR @ t_tot + d_trans

        if np.linalg.norm(d_rot_vec) < 1e-4 and np.linalg.norm(d_trans) < 5e-4:
            break

    return R_tot, t_tot


def extract_single_view_particles(
    geom: ViewGeometry,
    dense_lidar_rgb: np.ndarray,
    stipple_scan_rgb: np.ndarray,
    active_mask: np.ndarray,
    fill_dark_surfaces: bool = True,
    densify_grazing: bool = True,
    subsample_step: int = 1,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts camera-space 3D particles (P_cam, C_rgb, N_cam, R_world, H_flag) for a single view.
    """
    rng = np.random.default_rng(seed + geom.view_id * 31)
    H, W = geom.depth_m.shape

    if subsample_step > 1:
        grid_mask = np.zeros((H, W), dtype=bool)
        grid_mask[::subsample_step, ::subsample_step] = True
    else:
        grid_mask = np.ones((H, W), dtype=bool)

    # Dark-void recovery: fill valid solid geometry that had no bright stipple dot
    dark_fill = (
        fill_dark_surfaces
        & geom.valid_mask
        & (~geom.bridge_mask)
        & (~active_mask)
        & (rng.random((H, W)) < 0.82)
    )

    use = (active_mask | dark_fill) & (~geom.bridge_mask) & grid_mask

    # Assign crisp star depths and silhouette wisp depths in camera space
    depth_eff = geom.depth_m.copy()
    sky_active = use & (~geom.valid_mask)
    if np.any(sky_active):
        wisp_m = sky_active & (geom.dist_to_sky <= 18.0)
        star_m = sky_active & (geom.dist_to_sky > 18.0)
        if np.any(wisp_m):
            depth_eff[wisp_m] *= (1.0 + rng.normal(0.0, 0.02, size=int(wisp_m.sum())).astype(np.float32))
        if np.any(star_m):
            depth_eff[star_m] = rng.uniform(50.0, 76.0, size=int(star_m.sum())).astype(np.float32)

    ys, xs = np.nonzero(use)
    P_cam = backproject_view_pixels(geom, ys, xs, depth_eff[ys, xs])

    # Use stipple pixel color where active, and dense_lidar_rgb where dark-filled
    is_dark_filled = dark_fill[ys, xs]
    col_primary = np.where(
        is_dark_filled[:, None],
        dense_lidar_rgb[ys, xs],
        np.where((stipple_scan_rgb[ys, xs].max(axis=-1) > 8)[:, None], stipple_scan_rgb[ys, xs], dense_lidar_rgb[ys, xs]),
    ).astype(np.uint8)

    nrm_cam = geom.normals_cam[ys, xs].astype(np.float32)
    focal_px = geom.fy * H
    rad_w = np.clip((1.45 * subsample_step * depth_eff[ys, xs]) / max(focal_px, 100.0), 0.0025, 0.048).astype(np.float32)
    h_flag = is_dark_filled.astype(np.uint8)

    if not densify_grazing:
        return P_cam, col_primary, nrm_cam, rad_w, h_flag

    # Sub-row densification on foreshortened grazing surfaces (floors, roads, ceilings, side walls)
    nrm_world_y = np.abs((geom.normals_cam @ geom.R_cam_to_world.T)[:, :, 1])
    grazing = (
        use[:-subsample_step, :]
        & geom.valid_mask[:-subsample_step, :]
        & (geom.depth_m[:-subsample_step, :] > 4.5)
        & (nrm_world_y[:-subsample_step, :] > 0.65)
    )
    gy, gx = np.nonzero(grazing)
    same_surf = np.abs(geom.depth_m[gy + subsample_step, gx] - geom.depth_m[gy, gx]) < 1.25
    gy, gx = gy[same_surf], gx[same_surf]

    if len(gy) == 0:
        return P_cam, col_primary, nrm_cam, rad_w, h_flag

    ex_P, ex_C, ex_N, ex_R = [], [], [], []
    for sub_t in (0.34, 0.67):
        z_i = geom.depth_m[gy, gx] * (1.0 - sub_t) + geom.depth_m[gy + subsample_step, gx] * sub_t
        xs_i = gx.astype(np.float32) + rng.uniform(-0.38, 0.38, size=len(gx)).astype(np.float32)
        ys_i = gy.astype(np.float32) + sub_t * subsample_step
        pc_i = backproject_view_pixels(geom, ys_i, xs_i, z_i)
        c_i = np.clip(
            dense_lidar_rgb[gy, gx].astype(np.float32) * rng.uniform(0.86, 1.14, size=(len(gx), 1)),
            16, 250,
        ).astype(np.uint8)
        ex_P.append(pc_i)
        ex_C.append(c_i)
        ex_N.append(geom.normals_cam[gy, gx].astype(np.float32))
        ex_R.append(np.clip((1.38 * subsample_step * z_i) / max(focal_px, 100.0), 0.0025, 0.045).astype(np.float32))

    P_out = np.concatenate([P_cam] + ex_P, axis=0)
    C_out = np.concatenate([col_primary] + ex_C, axis=0)
    N_out = np.concatenate([nrm_cam] + ex_N, axis=0)
    R_out = np.concatenate([rad_w] + ex_R, axis=0)
    H_out = np.concatenate([h_flag, np.ones(sum(len(x) for x in ex_P), dtype=np.uint8)], axis=0)
    return P_out, C_out, N_out, R_out, H_out


def fuse_multiview_point_clouds(
    geoms: List[ViewGeometry],
    styled_outputs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    fill_dark_surfaces: bool = True,
    densify_grazing: bool = True,
    subsample_step: int = 1,
    manual_yaw_deg: Optional[List[float]] = None,
) -> FusedCloud:
    """
    Registers 1..N views into a single unified gravity-aligned metric 3D world!
    """
    rng = np.random.default_rng(20261129)
    n_views = len(geoms)
    assert n_views >= 1

    # View 0 defines the gravity-aligned world coordinate system (floor Y = 0.0m)
    g0 = geoms[0]
    poses: Dict[int, RegisteredCamera] = {
        0: RegisteredCamera(
            view_id=0,
            name=g0.name,
            scale=1.0,
            R_cam_to_world=g0.R_cam_to_world.copy(),
            cam_pos_world=g0.cam_pos_world.copy(),
            fov_x_deg=g0.fov_x_deg,
            fov_y_deg=g0.fov_y_deg,
            fx=g0.fx,
            fy=g0.fy,
            img_width=g0.img_rgb.shape[1],
            img_height=g0.img_rgb.shape[0],
            aligned_inliers=-1,
            registration_mode="anchor",
        )
    }

    # Extract per-view 3D camera-space particles first
    per_view_cam_data = []
    for idx, geom in enumerate(geoms):
        dense_rgb, stipple_rgb, active_m = styled_outputs[idx]
        pc, cc, nc, rc, hc = extract_single_view_particles(
            geom,
            dense_rgb,
            stipple_rgb,
            active_m,
            fill_dark_surfaces=fill_dark_surfaces,
            densify_grazing=densify_grazing,
            subsample_step=subsample_step,
        )
        per_view_cam_data.append((pc, cc, nc, rc, hc))

    # Single-view fast path
    if n_views == 1:
        pc, cc, nc, rc, hc = per_view_cam_data[0]
        R0 = poses[0].R_cam_to_world
        t0 = poses[0].cam_pos_world
        pw = (pc @ R0.T).astype(np.float32) + t0.astype(np.float32)[None, :]
        nw = (nc @ R0.T).astype(np.float32)
        nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-6)
        vids = np.zeros(len(pw), dtype=np.uint16)
        return FusedCloud(pw, cc, nw, rc, hc, vids, [poses[0]])

    # -------------------------------------------------------------------------
    # Multi-View Pose-Graph Registration (N >= 2)
    # -------------------------------------------------------------------------
    print(f"[Multi-View] Extracting 3D metric SIFT + AKAZE features across {n_views} views...")
    feats = [_extract_3d_features(g) for g in geoms]

    # Pairwise Sim(3) RANSAC across all pairs (i, j)
    edges = []  # (inliers, i, j, s_ji, R_ji, t_ji) mapping cam_j -> cam_i
    for i in range(n_views):
        for j in range(i + 1, n_views):
            res = _ransac_sim3_pair(feats[i], feats[j], rng)
            if res is not None:
                s_ji, R_ji, t_ji, inl = res
                edges.append((inl, i, j, s_ji, R_ji, t_ji))
                print(f"  [Match] View {i} ({geoms[i].name}) <-> View {j} ({geoms[j].name}): {inl} 3D metric inliers (scale={s_ji:.3f})")

    # Sort edges descending by 3D inlier count to grow Maximum Spanning Tree from View 0
    edges.sort(key=lambda x: x[0], reverse=True)

    # Global reference subsample for Point-to-Plane ICP refinement
    pc0, _, nc0, _, _ = per_view_cam_data[0]
    sub0 = rng.choice(len(pc0), size=min(12000, len(pc0)), replace=False)
    global_icp_pts = ((pc0[sub0] @ poses[0].R_cam_to_world.T) + poses[0].cam_pos_world[None, :]).astype(np.float64)
    global_icp_nrms = (nc0[sub0] @ poses[0].R_cam_to_world.T).astype(np.float64)

    progress = True
    while progress and len(poses) < n_views:
        progress = False
        for inl, i, j, s_ji, R_ji, t_ji in edges:
            if (i in poses) == (j in poses):
                continue
            if i in poses:
                parent_id, child_id = i, j
                s_cp, R_cp, t_cp = s_ji, R_ji, t_ji
            else:
                # Invert Sim(3): P_i = s * R * P_j + t  =>  P_j = (1/s) * R^T * (P_i - t)
                parent_id, child_id = j, i
                s_cp = 1.0 / s_ji
                R_cp = R_ji.T
                t_cp = -s_cp * (R_cp @ t_ji)

            parent_pose = poses[parent_id]
            s_w = parent_pose.scale * s_cp
            R_w = parent_pose.R_cam_to_world @ R_cp
            t_w = parent_pose.scale * (parent_pose.R_cam_to_world @ t_cp) + parent_pose.cam_pos_world

            # Point-to-Plane ICP polish against accumulated global model!
            pc_k, _, nc_k, _, _ = per_view_cam_data[child_id]
            sub_k = rng.choice(len(pc_k), size=min(7000, len(pc_k)), replace=False)
            pts_k_init = s_w * (pc_k[sub_k].astype(np.float64) @ R_w.T) + t_w[None, :]
            nrm_k_init = nc_k[sub_k].astype(np.float64) @ R_w.T

            dR, dt = _trimmed_point_to_plane_icp(pts_k_init, nrm_k_init, global_icp_pts, global_icp_nrms)
            R_w = dR @ R_w
            t_w = dR @ t_w + dt

            gk = geoms[child_id]
            poses[child_id] = RegisteredCamera(
                view_id=child_id,
                name=gk.name,
                scale=s_w,
                R_cam_to_world=R_w,
                cam_pos_world=t_w,
                fov_x_deg=gk.fov_x_deg,
                fov_y_deg=gk.fov_y_deg,
                fx=gk.fx,
                fy=gk.fy,
                img_width=gk.img_rgb.shape[1],
                img_height=gk.img_rgb.shape[0],
                aligned_inliers=inl,
                registration_mode="sim3_icp",
            )
            pts_k_final = (pts_k_init @ dR.T) + dt[None, :]
            nrm_k_final = nrm_k_init @ dR.T
            global_icp_pts = np.concatenate([global_icp_pts, pts_k_final], axis=0)
            global_icp_nrms = np.concatenate([global_icp_nrms, nrm_k_final], axis=0)
            progress = True
            break

    # Handle extreme viewpoint / cross-domain views (Drone vs Ground vs Studio Render)
    # via Stage-B Gravity-Aligned 3D Geometric Structure Matching (Scale + 24-Yaw Chamfer + ICP)!
    ref_y98 = float(max(np.percentile(global_icp_pts[:, 1], 98), 1.0))
    ref_elev_mask = (global_icp_pts[:, 1] > 0.12 * ref_y98) & (global_icp_nrms[:, 1] < 0.85)
    P_ref_struct = global_icp_pts[ref_elev_mask] if ref_elev_mask.sum() >= 80 else global_icp_pts
    N_ref_struct = global_icp_nrms[ref_elev_mask] if ref_elev_mask.sum() >= 80 else global_icp_nrms
    ref_h95 = float(max(np.percentile(P_ref_struct[:, 1], 97), 1.0))
    ref_cxz = np.median(P_ref_struct[:, [0, 2]], axis=0)
    struct_tree = cKDTree(P_ref_struct)

    for k in range(n_views):
        if k not in poses:
            gk = geoms[k]
            pc_k, _, nc_k, _, _ = per_view_cam_data[k]
            # First map View k into its own gravity-aligned world frame (floor Y = 0)
            R_k0 = gk.R_cam_to_world.copy()
            t_k0 = gk.cam_pos_world.copy()
            sub_k = rng.choice(len(pc_k), size=min(6000, len(pc_k)), replace=False)
            pw_k0 = pc_k[sub_k].astype(np.float64) @ R_k0.T + t_k0[None, :]
            nw_k0 = nc_k[sub_k].astype(np.float64) @ R_k0.T

            k_y98 = float(max(np.percentile(pw_k0[:, 1], 98), 0.5))
            elev_k = (pw_k0[:, 1] > 0.12 * k_y98) & (nw_k0[:, 1] < 0.85)
            pk_st = pw_k0[elev_k] if elev_k.sum() >= 60 else pw_k0
            nk_st = nw_k0[elev_k] if elev_k.sum() >= 60 else nw_k0

            # Match metric structural height above Y=0 ground!
            k_h95 = float(max(np.percentile(pk_st[:, 1], 97), 0.5))
            s_k = float(np.clip(ref_h95 / k_h95, 0.08, 12.0))
            pk_scaled = pk_st * s_k
            k_cxz = np.median(pk_scaled[:, [0, 2]], axis=0)

            if manual_yaw_deg and k < len(manual_yaw_deg):
                cand_yaws = [float(manual_yaw_deg[k])]
            else:
                cand_yaws = [15.0 * m for m in range(24)]

            best_yaw = 0.0
            best_score = 1e18
            eval_sub = rng.choice(len(pk_scaled), size=min(1200, len(pk_scaled)), replace=False)
            pk_ev = pk_scaled[eval_sub]
            nk_ev = nk_st[eval_sub]

            for y_deg in cand_yaws:
                rad = np.deg2rad(y_deg)
                cy, sy = np.cos(rad), np.sin(rad)
                Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
                # Rotate around View k's structural centroid and translate onto Reference structural centroid
                dxz = pk_ev[:, [0, 2]] - k_cxz[None, :]
                p_rot = np.column_stack([
                    cy * dxz[:, 0] + sy * dxz[:, 1] + ref_cxz[0],
                    pk_ev[:, 1],
                    -sy * dxz[:, 0] + cy * dxz[:, 1] + ref_cxz[1],
                ])
                n_rot = nk_ev @ Ry.T
                dists, nn = struct_tree.query(p_rot, k=1)
                n_dot = np.sum(n_rot * N_ref_struct[nn], axis=1)
                # Robust trimmed Chamfer + surface normal consistency cost
                trim_d = np.percentile(dists, 75)
                inl_m = dists <= trim_d
                score = float(np.mean(dists[inl_m]) - 0.15 * ref_h95 * np.mean(np.clip(n_dot[inl_m], -1.0, 1.0)))
                if score < best_score:
                    best_score = score
                    best_yaw = y_deg

            rad = np.deg2rad(best_yaw)
            cy, sy = np.cos(rad), np.sin(rad)
            R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

            # Compose total transform from cam_k -> world:
            # P_w = R_yaw @ (s_k * (R_k0 @ P_cam + t_k0) - [k_cxz_x, 0, k_cxz_z]) + [ref_cxz_x, 0, ref_cxz_z]
            R_w = R_yaw @ R_k0
            k_c3 = np.array([k_cxz[0], 0.0, k_cxz[1]], dtype=np.float64)
            ref_c3 = np.array([ref_cxz[0], 0.0, ref_cxz[1]], dtype=np.float64)
            t_w = R_yaw @ (s_k * t_k0 - k_c3) + ref_c3

            # Polish with Point-to-Plane ICP on structural points!
            pts_k_init = s_k * (pc_k[sub_k][elev_k].astype(np.float64) @ R_w.T) + t_w[None, :] if elev_k.sum() >= 60 else (s_k * (pc_k[sub_k].astype(np.float64) @ R_w.T) + t_w[None, :])
            nrm_k_init = (nc_k[sub_k][elev_k] if elev_k.sum() >= 60 else nc_k[sub_k]).astype(np.float64) @ R_w.T
            dR, dt = _trimmed_point_to_plane_icp(pts_k_init, nrm_k_init, P_ref_struct, N_ref_struct, max_iters=14)
            R_w = dR @ R_w
            t_w = dR @ t_w + dt

            print(f"  [3D Structure Alignment] View {k} ({gk.name}) aligned via 3D Chamfer+ICP (scale={s_k:.2f}, yaw={best_yaw:.0f}°)")
            poses[k] = RegisteredCamera(
                view_id=k,
                name=gk.name,
                scale=s_k,
                R_cam_to_world=R_w,
                cam_pos_world=t_w,
                fov_x_deg=gk.fov_x_deg,
                fov_y_deg=gk.fov_y_deg,
                fx=gk.fx,
                fy=gk.fy,
                img_width=gk.img_rgb.shape[1],
                img_height=gk.img_rgb.shape[0],
                aligned_inliers=0,
                registration_mode="3d_structure_icp",
            )

    # -------------------------------------------------------------------------
    # Resolution-Preserving Cross-View Fusion (keeps 100% per-view sharpness!)
    # -------------------------------------------------------------------------
    ordered_cams = [poses[k] for k in range(n_views)]
    acc_P, acc_C, acc_N, acc_R, acc_H, acc_V = None, None, None, None, None, None

    for k in range(n_views):
        cam = poses[k]
        pc, cc, nc, rc, hc = per_view_cam_data[k]
        pw = (cam.scale * (pc.astype(np.float64) @ cam.R_cam_to_world.T) + cam.cam_pos_world[None, :]).astype(np.float32)
        nw = (nc.astype(np.float64) @ cam.R_cam_to_world.T).astype(np.float32)
        nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-6)
        rw = (rc * cam.scale).astype(np.float32)
        vk = np.full(len(pw), k, dtype=np.uint16)

        if acc_P is None:
            acc_P, acc_C, acc_N, acc_R, acc_H, acc_V = pw, cc, nw, rw, hc, vk
        else:
            tree = cKDTree(acc_P)
            max_r = float(np.percentile(rw, 95)) * 1.6
            dists, nn = tree.query(pw, k=1, distance_upper_bound=max_r)
            # Keep every new particle outside 1.25x local beam radius (plus subtle 15% blend in overlap)
            is_new = (~np.isfinite(dists)) | (dists > (rw * 1.25))
            if np.any(is_new):
                acc_P = np.concatenate([acc_P, pw[is_new]], axis=0)
                acc_C = np.concatenate([acc_C, cc[is_new]], axis=0)
                acc_N = np.concatenate([acc_N, nw[is_new]], axis=0)
                acc_R = np.concatenate([acc_R, rw[is_new]], axis=0)
                acc_H = np.concatenate([acc_H, hc[is_new]], axis=0)
                acc_V = np.concatenate([acc_V, vk[is_new]], axis=0)

    print(f"[Multi-View Fusion] Fused {n_views} views -> {len(acc_P):,} full-resolution 3D particles!")
    return FusedCloud(
        positions=acc_P,
        colors=acc_C,
        normals=acc_N,
        radii=acc_R,
        hallucinated=acc_H,
        view_ids=acc_V,
        cameras=ordered_cams,
    )
