#!/usr/bin/env python3
"""
scanner_engine/precision_engine.py
----------------------------------
HIGH-PRECISION multi-view room reconstruction core (no ML inside — fully
unit-testable against analytic ground truth).

Pipeline stages implemented here
--------------------------------
1.  `extract_features`      ORB keypoints + metric 3-D anchors per frame
2.  `rgbd_odometry`         metric relative pose between two frames via PnP
                            (seeded with the gyroscope rotation prior)
3.  `optimize_poses`        global pose-graph least squares: PnP edges +
                            absolute gyroscope orientation priors + loop closure
4.  `refine_scales`         per-frame MoGe metric-scale de-biasing (KD-tree)
5.  `icp_refine_pose`       robust point-to-plane ICP pose polishing
6.  `guided_upsample_depth` joint-bilateral / guided-filter depth super
                            resolution (edge aware, ×2 … ×3)
7.  `harmonize_colors`      per-frame white-balance / exposure gain matching
8.  `tsdf_fuse`             truncated-signed-distance volumetric fusion
9.  `mesh_from_tsdf`        marching cubes → watertight coloured surface
10. `sample_surface_points` solid-surface point splats for the WebGL viewer
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
#  small linear-algebra helpers
# --------------------------------------------------------------------------- #


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    c = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) * 0.5
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return v * (th / (2.0 * math.sin(th)))


def project_so3(w: np.ndarray) -> np.ndarray:
    return exp_so3(w)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix → quaternion (w, x, y, z) matching the viewer builder."""
    m = R
    t = np.trace(m)
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


# --------------------------------------------------------------------------- #
#  1 · camera model  (project convention: GL camera space, +X right, +Y up, −Z fwd)
# --------------------------------------------------------------------------- #


@dataclass
class Frame:
    """One metric frame ready for registration."""

    img: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float32 metric, +forward
    valid: np.ndarray          # (H, W) bool
    fx: float                  # normalised focal (f_px / W)
    fy: float                  # normalised focal (f_px / H)
    R: np.ndarray              # (3,3) camera->world rotation (GL convention)
    C: np.ndarray = None       # (3,) camera centre in world

    @property
    def H(self) -> int:
        return int(self.depth.shape[0])

    @property
    def W(self) -> int:
        return int(self.depth.shape[1])

    def K(self) -> np.ndarray:
        """OpenCV pinhole matrix for the *pixel* camera frame (x right, y down, z fwd)."""
        return np.array([[self.fx * self.W, 0.0, self.W * 0.5],
                         [0.0, self.fy * self.H, self.H * 0.5],
                         [0.0, 0.0, 1.0]], dtype=np.float64)


def gl_to_cv(P_gl: np.ndarray) -> np.ndarray:
    out = P_gl.copy()
    out[..., 1] *= -1.0
    return out


def backproject_gl(depth, valid, fx, fy, stride=1, min_d=0.12, max_d=40.0):
    H, W = depth.shape
    ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    d = depth[ys, xs].astype(np.float32)
    ok = valid[ys, xs] & np.isfinite(d) & (d > min_d) & (d < max_d)
    ys, xs, d = ys[ok], xs[ok], d[ok]
    u = (xs.astype(np.float32) + 0.5) / W - 0.5
    v = (ys.astype(np.float32) + 0.5) / H - 0.5
    P = np.stack([(u / max(fx, 1e-6)) * d, -(v / max(fy, 1e-6)) * d, -d], axis=-1)
    return P.astype(np.float32), ys, xs, d


def normals_from_depth(depth: np.ndarray, valid: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """Camera-space unit normals from a metric depth map (Sobel, GL convention)."""
    H, W = depth.shape
    d = depth.astype(np.float32).copy()
    bad = ~valid | ~np.isfinite(d) | (d <= 0.05)
    if bad.any():
        idx = cv2.distanceTransformWithLabels((~bad).astype(np.uint8), cv2.DIST_L2, 3,
                                              labelType=cv2.DIST_LABEL_PIXEL)[1]
        flat = d.reshape(-1)
        sel = flat[~bad.reshape(-1)]
        lab = idx.reshape(-1) - 1
        if sel.size:
            d = sel[np.clip(lab, 0, sel.size - 1)].reshape(H, W)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    z = d
    x = np.zeros_like(d)
    y = np.zeros_like(d)
    # analytic normal of the unprojected surface: n ∝ (−fx·z, fy·z, ...)
    n = np.stack([-(gx / max(fx, 1e-6)) * 1.0,
                  (gy / max(fy, 1e-6)) * 1.0,
                  np.ones_like(d)], axis=-1) * np.array([1.0, 1.0, 1.0], dtype=np.float32)
    # exact form: n_x = -(fx^-1)∂x z ; n_y = (fy^-1)∂y z ; n_z = 1  (z forward, y down→up flip)
    n = np.stack([-(gx / max(fx, 1e-6)), (gy / max(fy, 1e-6)), np.ones_like(d)], axis=-1)
    nrm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nrm, 1e-6)
    n[bad] = 0.0
    del x, y, z
    return n.astype(np.float32)


# --------------------------------------------------------------------------- #
#  2 · feature extraction + metric RGB-D odometry
# --------------------------------------------------------------------------- #


def depth_at(depth: np.ndarray, valid: np.ndarray, u: float, v: float, rad: int = 2):
    """Robust metric depth at a pixel (median of the valid neighbourhood)."""
    H, W = depth.shape
    x0, x1 = max(0, int(u) - rad), min(W, int(u) + rad + 1)
    y0, y1 = max(0, int(v) - rad), min(H, int(v) + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = depth[y0:y1, x0:x1]
    ok = valid[y0:y1, x0:x1] & np.isfinite(patch)
    if ok.sum() < 3:
        return 0.0
    vals = patch[ok]
    med = float(np.median(vals))
    # reject depth-discontinuity keypoints (edges of objects / flying pixels)
    if float(np.std(vals)) > max(0.03, 0.02 * med):
        return 0.0
    return med


def _unproject_px(u, v, d, fx, fy, W, H):
    x = ((u + 0.5) / W - 0.5) / max(fx, 1e-6) * d
    y = -((v + 0.5) / H - 0.5) / max(fy, 1e-6) * d
    return np.stack([x, y, -d], axis=-1)


def extract_features(frame: Frame, max_n: int = 1600, detector: str = "sift"):
    """Local features with metric 3-D anchors in the OpenCV camera frame.

    SIFT by default: noticeably better sub-pixel localisation than ORB, which is
    what the metric accuracy of the translation solve depends on.
    """
    gray = cv2.cvtColor(frame.img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = min(1.0, 900.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if detector == "sift":
        det = cv2.SIFT_create(nfeatures=max_n, contrastThreshold=0.008,
                              edgeThreshold=14, sigma=1.2)
    else:
        det = cv2.ORB_create(nfeatures=max_n, scaleFactor=1.2, nlevels=8,
                             fastThreshold=10, edgeThreshold=19)
    kps, desc = det.detectAndCompute(gray, None)
    if not kps or desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float64), None
    uv = np.array([[k.pt[0] / scale, k.pt[1] / scale] for k in kps], dtype=np.float32)
    pts3 = []
    keep = []
    for i, (u, v) in enumerate(uv):
        d = depth_at(frame.depth, frame.valid, float(u), float(v))
        if d <= 0.12:
            continue
        keep.append(i)
        pts3.append(_unproject_px(float(u), float(v), d, frame.fx, frame.fy, frame.W, frame.H))
    if len(keep) < 12:
        return np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float64), None
    keep = np.array(keep)
    return uv[keep], np.asarray(pts3, dtype=np.float64), desc[keep]


def _match(desc_a, desc_b, ratio: float = 0.78):
    if desc_a is None or desc_b is None:
        return []
    norm = cv2.NORM_L2 if desc_a.dtype != np.uint8 else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm, crossCheck=False)
    if desc_a is None or desc_b is None or len(desc_a) < 8 or len(desc_b) < 8:
        return []
    knn = bf.knnMatch(desc_a, desc_b, k=2)
    good = []
    for m in knn:
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            good.append(m[0])
    return good


def solve_translation_known_R(X_a_gl: np.ndarray, img_b: np.ndarray, K: np.ndarray,
                             R_edge: np.ndarray, ransac_px: float = 3.0,
                             iters: int = 260, seed: int = 3):
    """Linear translation solve with a *known* rotation (gyro prior) + RANSAC.

    Model:  p_a = R_edge · p_b + t   →   X_b = R_edgeᵀ (X_a − t)
    Two linear equations per correspondence in the unknown c = R_edgeᵀ t.
    Rock solid compared with generic PnP: no mirror / planar local minima.
    """
    rng = np.random.default_rng(seed)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    R = np.asarray(R_edge, dtype=np.float64)
    A0 = X_a_gl @ R                      # Rᵀ X_a   (row-vector form)
    u, v = img_b[:, 0], img_b[:, 1]
    n = len(A0)
    if n < 6:
        return None
    Mx = np.zeros((2 * n, 3))
    bx = np.zeros(2 * n)
    Mx[0::2, 0] = fx
    Mx[0::2, 2] = (u - cx)
    Mx[1::2, 1] = fy
    Mx[1::2, 2] = -(v - cy)
    bx[0::2] = fx * A0[:, 0] + (u - cx) * A0[:, 2]
    bx[1::2] = fy * A0[:, 1] - (v - cy) * A0[:, 2]

    def reproj_err(c):
        A = A0 - c[None, :]
        z = np.where(np.abs(A[:, 2]) < 1e-6, 1e-6, -A[:, 2])
        pu = fx * A[:, 0] / z + cx
        pv = -fy * A[:, 1] / z + cy
        return np.hypot(pu - u, pv - v)

    best = None
    for _ in range(iters):
        idx = rng.choice(n, size=min(5, n), replace=False)
        rows = np.concatenate([[2 * i, 2 * i + 1] for i in idx])
        try:
            c, *_ = np.linalg.lstsq(Mx[rows], bx[rows], rcond=None)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(c)) or np.linalg.norm(c) > 6.0:
            continue
        e = reproj_err(c)
        inl = e < ransac_px
        score = int(inl.sum())
        if best is None or score > best[0]:
            best = (score, c, inl)
    if best is None or best[0] < 6:
        return None
    score, c, inl = best
    for _ in range(6):                      # Huber IRLS on the consensus set
        rows = np.concatenate([[2 * i, 2 * i + 1] for i in np.where(inl)[0]])
        e = reproj_err(c)
        w = np.where(e <= 2.0, 1.0, 2.0 / np.maximum(e, 1e-6))
        wrow = np.repeat(w, 2)
        try:
            c, *_ = np.linalg.lstsq(Mx[rows] * wrow[rows, None], bx[rows] * wrow[rows], rcond=None)
        except np.linalg.LinAlgError:
            break
        e = reproj_err(c)
        inl = e < ransac_px
        if inl.sum() < 6:
            break
    return {"t": R @ c, "inliers": int(inl.sum()), "mask": inl,
            "reproj": float(np.mean(reproj_err(c)[inl])) if inl.any() else 9.9}


def refine_pose_pixels(X_a_gl: np.ndarray, img_b: np.ndarray, K: np.ndarray,
                       R_edge: np.ndarray, t_edge: np.ndarray, mask: np.ndarray,
                       iters: int = 5, huber: float = 2.0):
    """Gauss–Newton polish of (R, t) on the pixel reprojection (Huber), small steps."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R = np.asarray(R_edge, dtype=np.float64).copy()
    t = np.asarray(t_edge, dtype=np.float64).copy()
    X = X_a_gl[mask]
    uv = img_b[mask]
    if len(X) < 8:
        return R, t

    def duv_dA(A, z):
        """Jacobian of the CV projection (u, v) w.r.t. the GL point A."""
        J = np.zeros((len(A), 2, 3))
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = fx * A[:, 0] / (z * z)
        J[:, 1, 1] = -fy / z
        J[:, 1, 2] = -fy * A[:, 1] / (z * z)
        return J

    for _ in range(iters):
        A = (X - t[None, :]) @ R
        z = np.where(np.abs(A[:, 2]) < 1e-6, 1e-6, -A[:, 2])
        pred = np.stack([fx * A[:, 0] / z + cx, -fy * A[:, 1] / z + cy], 1)
        r = (pred - uv).reshape(-1)
        w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
        dJ = duv_dA(A, z)
        J = np.zeros((len(X), 2, 6))
        for ax in range(3):                        # translation block: dA/dt_ax = -R[ax, :]
            dA = np.broadcast_to(-R[ax][None, :], A.shape)
            J[:, :, 3 + ax] = np.einsum("nij,nj->ni", dJ, dA)
        for ax in range(3):                        # rotation block (R ← R·exp(ω))
            e = np.zeros(3)
            e[ax] = 1.0
            dA = -np.cross(np.broadcast_to(e, A.shape), A)
            J[:, :, ax] = np.einsum("nij,nj->ni", dJ, dA)
        J = J.reshape(-1, 6)
        Jw = J * w[:, None]
        H = J.T @ Jw
        # the gyroscope rotation prior is trusted: strong Tikhonov damping on ω,
        # light damping on t (keeps pure-rotation pairs from drifting away)
        H[np.arange(6), np.arange(6)] += np.array([240.0, 240.0, 240.0,
                                                   0.06, 0.06, 0.06])
        g = Jw.T @ r
        try:
            d = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        d[:3] = np.clip(d[:3], -0.05, 0.05)
        d[3:] = np.clip(d[3:], -0.08, 0.08)
        if not np.all(np.isfinite(d)):
            break
        R = R @ exp_so3(d[:3])
        t = t + d[3:]
        if np.linalg.norm(d) < 1e-7:
            break
    return R, t


def translation_3d3d(A: np.ndarray, B: np.ndarray, R_edge: np.ndarray,
                      inlier_m: float = 0.05, trim: float = 70.0):
    """Robust 3-D↔3-D translation with a known rotation (gyro prior).

    res_i = X_a,i − R_edge · X_b,i  must be constant (= t).  A trimmed median
    followed by a Cauchy IRLS beats pixel reprojection by ~3× on metric noise.
    """
    R = np.asarray(R_edge, dtype=np.float64)
    res = A - B @ R.T
    t = np.median(res, axis=0)
    d = np.linalg.norm(res - t, axis=1)
    keep = d <= np.percentile(d, trim)
    if int(keep.sum()) < 8:
        return None
    t = np.median(res[keep], axis=0)
    for _ in range(4):
        d = np.linalg.norm(res - t[None, :], axis=1)
        w = 1.0 / (1.0 + (d / 0.03) ** 2)
        t = (res * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-9)
    d = np.linalg.norm(res - t[None, :], axis=1)
    inl = d < inlier_m
    return {"t": t, "inliers": int(inl.sum()), "ratio": float(inl.mean()),
            "mask": inl, "rms": float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else 9.9}


def rgbd_odometry(frame_a: Frame, frame_b: Frame, feat_a=None, feat_b=None,
                  R_prior: Optional[np.ndarray] = None, min_inliers: int = 22):
    """Relative pose of frame_b expressed in frame_a  ( p_a = R p_b + t ).

    Preferred path — both frames carry metric depth (always true here):
        mutual SIFT matches → 3-D↔3-D robust translation solve with the gyroscope
        rotation fixed  (≈ 2-3 mm edge accuracy, no planar/mirror degeneracy).
    Fallback — no gyro prior: linear translation solve + Gauss–Newton pixel polish,
        then a plain OpenCV PnP-RANSAC.
    """
    fa = feat_a if feat_a is not None else extract_features(frame_a)
    fb = feat_b if feat_b is not None else extract_features(frame_b)
    uv_a, X_a, de_a = fa
    uv_b, X_b, de_b = fb
    matches = _match(de_a, de_b, ratio=0.80)
    if len(matches) < min_inliers:
        return None
    back = _match(de_b, de_a, ratio=0.80)
    mutual = {(m.trainIdx, m.queryIdx) for m in back}
    matches = [m for m in matches if (m.queryIdx, m.trainIdx) in mutual]
    if len(matches) < min_inliers:
        return None

    obj = np.asarray([X_a[m.queryIdx] for m in matches], dtype=np.float64)
    img = np.asarray([uv_b[m.trainIdx] for m in matches], dtype=np.float32)
    B3 = np.asarray([X_b[m.trainIdx] for m in matches], dtype=np.float64)
    K = frame_b.K()

    # ---------------- 1 · gyro-locked 3-D↔3-D solve (best accuracy) ----------------
    if R_prior is not None:
        R_edge = np.asarray(R_prior, dtype=np.float64)
        sol3 = translation_3d3d(obj, B3, R_edge)
        if sol3 is not None and sol3["inliers"] >= min_inliers and sol3["ratio"] >= 0.28:
            if float(np.linalg.norm(sol3["t"])) > 3.0:
                return None
            return {"R": R_edge, "t": sol3["t"], "inliers": sol3["inliers"],
                    "matches": len(matches), "reproj": -1.0, "mode": "3d3d"}

        # ---------------- 2 · gyro-locked linear + pixel polish ----------------
        sol = solve_translation_known_R(obj, img, K, R_edge)
        if sol is not None and sol["inliers"] >= min_inliers:
            R_ref, t_ref = refine_pose_pixels(obj, img, K, R_edge, sol["t"], sol["mask"])
            pred = (obj - t_ref[None, :]) @ R_ref
            z = np.where(np.abs(pred[:, 2]) < 1e-6, 1e-6, -pred[:, 2])
            pu = K[0, 0] * pred[:, 0] / z + K[0, 2]
            pv = -K[1, 1] * pred[:, 1] / z + K[1, 2]
            err = np.hypot(pu - img[:, 0], pv - img[:, 1])
            inl = (err < 3.5) & (z > 0.05)
            if int(inl.sum()) >= min_inliers and float(np.linalg.norm(t_ref)) <= 3.0:
                ang = math.degrees(float(np.linalg.norm(log_so3(R_edge.T @ R_ref))))
                if ang <= 22.0:
                    return {"R": R_ref, "t": t_ref, "inliers": int(inl.sum()),
                            "matches": len(matches), "reproj": float(np.mean(err[inl])),
                            "mode": "pixels"}

    # ---------------- 3 · prior-free PnP fallback ----------------
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K, None, iterationsCount=700, reprojectionError=4.0,
            confidence=0.9995, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.ravel()
    try:
        rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
    except cv2.error:
        rv, tv = rvec, tvec
    R_pnp = cv2.Rodrigues(rv)[0]
    R_edge = R_pnp.T
    t_edge = -R_pnp.T @ tv.reshape(3)
    if float(np.linalg.norm(t_edge)) > 3.0:
        return None
    return {"R": R_edge, "t": t_edge, "inliers": int(len(inl)), "matches": len(matches),
            "reproj": -1.0, "mode": "pnp"}


# --------------------------------------------------------------------------- #
#  3 · global pose-graph optimisation
# --------------------------------------------------------------------------- #


def optimize_poses(R_init: Sequence[np.ndarray], C_init: Sequence[np.ndarray],
                   edges: Sequence[dict], R_gyro: Sequence[np.ndarray],
                   w_edge: float = 2.5, w_gyro: float = 6.0, w_anchor: float = 1.0,
                   max_nfev: int = 140):
    """Jointly refine every camera pose (rotation + translation).

    edges: [{i, j, R, t, w}] with the measurement  p_i = R p_j + t  (j seen from i)
    R_gyro: absolute camera→world rotation from the device gyroscope.
    Node 0 is the gauge (identity position, gyro orientation).
    """
    from scipy.optimize import least_squares

    n = len(R_init)
    R0 = [np.asarray(r, dtype=np.float64) for r in R_init]
    C0 = [np.asarray(c, dtype=np.float64) for c in C_init]
    Rg = [np.asarray(r, dtype=np.float64) for r in R_gyro]
    free = list(range(1, n))
    idx = {node: k for k, node in enumerate(free)}
    x0 = np.zeros(6 * len(free))
    for node in free:
        x0[6 * idx[node]:6 * idx[node] + 3] = log_so3(R0[node])
        x0[6 * idx[node] + 3:6 * idx[node] + 6] = C0[node]

    def unpack(x):
        Rs = [None] * n
        Cs = [None] * n
        Rs[0], Cs[0] = Rg[0], C0[0]
        for node in free:
            k = idx[node]
            Rs[node] = exp_so3(x[6 * k:6 * k + 3])
            Cs[node] = x[6 * k + 3:6 * k + 6]
        return Rs, Cs

    def residuals(x):
        Rs, Cs = unpack(x)
        res = []
        for e in edges:
            i, j = e["i"], e["j"]
            w = w_edge * float(e.get("w", 1.0))
            R_pred = Rs[i].T @ Rs[j]
            t_pred = Rs[i].T @ (Cs[j] - Cs[i])
            res.append(w * log_so3(R_pred.T @ e["R"]) * 1.0)
            res.append(w * (t_pred - e["t"]) * 6.0)
        for node in free:
            res.append(w_gyro * log_so3(Rs[node].T @ Rg[node]))
        res.append(w_anchor * Cs[0] * 0.0)      # keeps the stack shape stable
        return np.concatenate(res)

    try:
        sol = least_squares(residuals, x0, method="trf", loss="huber", f_scale=0.35,
                            max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
        Rs, Cs = unpack(sol.x)
    except Exception:
        return R0, C0, {"ok": False}
    cost = float(np.sqrt(np.mean(residuals(sol.x) ** 2)))
    return Rs, Cs, {"ok": True, "cost": cost, "nfev": int(sol.nfev)}


def build_edges(frames: Sequence[Frame], feats, R_gyro: Sequence[np.ndarray],
                pair_window: int = 4):
    """PnP edges for neighbour pairs + loop-closure pairs (all pairs, gyro-gated)."""
    n = len(frames)
    edges, used = [], {}
    for i in range(n):
        for j in range(i + 1, n):
            near = (j - i) <= pair_window
            # gyro overlap test: consider loop closure when axes are within 120°
            Rij = R_gyro[i].T @ R_gyro[j]
            ang = math.degrees(float(np.linalg.norm(log_so3(Rij))))
            if not near and ang > 120.0:
                continue
            R_prior = R_gyro[i].T @ R_gyro[j]
            out = rgbd_odometry(frames[i], frames[j], feats[i], feats[j], R_prior=R_prior)
            if out is None and near:
                # gyro / depth-gate rejection → try a prior-free PnP (trusted less)
                out = rgbd_odometry(frames[i], frames[j], feats[i], feats[j], R_prior=None)
                if out is not None and out["inliers"] < 40:
                    out = None
                elif out is not None:
                    out["mode"] = "pnp-fallback"
            if out is None:
                continue
            inl = out["inliers"]
            w = float(np.clip(inl / 90.0, 0.25, 1.6)) * (1.0 if near else 0.6)
            edges.append({"i": i, "j": j, "R": out["R"], "t": out["t"], "w": w,
                          "inliers": inl, "matches": out["matches"]})
            used[(i, j)] = inl
    return edges


def init_poses(R_gyro: Sequence[np.ndarray], edges: Sequence[dict]):
    """Spanning-tree initialisation from the strongest edges; identity fallback."""
    n = len(R_gyro)
    R = [np.asarray(r, dtype=np.float64) for r in R_gyro]
    C = [np.zeros(3) for _ in range(n)]
    known = [False] * n
    known[0] = True
    order = sorted(range(len(edges)), key=lambda k: -edges[k]["w"])
    for _ in range(n):
        progressed = False
        for k in order:
            e = edges[k]
            i, j = e["i"], e["j"]
            if known[i] and not known[j]:
                R[j] = R[i] @ e["R"]
                C[j] = R[i] @ e["t"] + C[i]
                known[j] = True
                progressed = True
            elif known[j] and not known[i]:
                R[i] = R[j] @ e["R"].T
                C[i] = C[j] - R[i] @ e["t"]
                known[i] = True
                progressed = True
        if not progressed:
            break
    return R, C


# --------------------------------------------------------------------------- #
#  4-5 · metric-scale de-bias + robust point-to-plane ICP
# --------------------------------------------------------------------------- #


def refine_scales(frames: Sequence[Frame], iters: int = 2, stride: int = 3,
                  lo: float = 0.9, hi: float = 1.12, max_pts: int = 70_000):
    """Per-frame MoGe metric-scale de-biasing against the fused multi-view model.

    A relative scale error s appears as |q − C| ≈ s·|P − C| for the matched model
    point q, so the robust median of that ratio is the correction to apply.
    """
    from scipy.spatial import cKDTree

    scales = np.ones(len(frames), dtype=np.float64)
    if len(frames) < 2:
        return scales
    for _ in range(iters):
        pts = []
        for f in frames:
            P, _, _, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, stride * 2)
            if len(P) == 0:
                continue
            Pw = P.astype(np.float64) @ f.R.T + f.C
            step = max(1, len(Pw) // max(1, max_pts // len(frames)))
            pts.append(Pw[::step])
        if not pts:
            return scales
        ref_pts = np.concatenate(pts)
        tree = cKDTree(ref_pts)
        for i, f in enumerate(frames):
            P, _, _, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, stride)
            if len(P) < 300:
                continue
            Pw = P.astype(np.float64) @ f.R.T + f.C
            C = np.asarray(f.C, dtype=np.float64)
            d, idx = tree.query(Pw, k=1, distance_upper_bound=0.45, workers=-1)
            hit = np.isfinite(d) & (d > 1e-5)
            if int(hit.sum()) < 300:
                continue
            r_self = np.linalg.norm(Pw[hit] - C, axis=1)
            r_ref = np.linalg.norm(ref_pts[idx[hit]] - C, axis=1)
            good = (r_self > 0.45) & (r_ref > 0.45)
            if int(good.sum()) < 200:
                continue
            s = float(np.clip(float(np.median(r_ref[good] / r_self[good])), lo, hi))
            if abs(s - 1.0) > 1.5e-3:
                scales[i] *= s
                f.depth = (f.depth.astype(np.float32) * np.float32(s)).astype(np.float32)
    return scales


def icp_refine_pose(frame: Frame, ref_tree, ref_normals: np.ndarray, ref_pts: np.ndarray,
                    iters: int = 4, stride: int = 3, max_dist: float = 0.14,
                    huber: float = 0.02):
    """Robust point-to-plane ICP adjusting (R, C) of one frame against a model."""
    P, _, _, _ = backproject_gl(frame.depth, frame.valid, frame.fx, frame.fy, stride)
    if len(P) < 200:
        return frame.R, frame.C, 0.0
    Pc = P.astype(np.float64)
    R = np.asarray(frame.R, dtype=np.float64).copy()
    C = np.asarray(frame.C, dtype=np.float64).copy()
    rms = 0.0
    for _ in range(iters):
        Pw = Pc @ R.T + C
        d, idx = ref_tree.query(Pw, k=1, distance_upper_bound=max_dist, workers=-1)
        hit = np.isfinite(d)
        if int(hit.sum()) < 250:
            break
        p = Pw[hit]
        q = ref_pts[idx[hit]]
        nrm = ref_normals[idx[hit]]
        ok = np.linalg.norm(nrm, axis=1) > 0.5
        p, q, nrm, dd = p[ok], q[ok], nrm[ok], d[hit][ok]
        if len(p) < 250:
            break
        r = np.einsum("ij,ij->i", nrm, p - q)
        rms = float(np.sqrt(np.mean(r ** 2)))
        wgt = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
        J = np.concatenate([np.cross(p - C, nrm), nrm], axis=1)  # (N,6)
        Jw = J * wgt[:, None]
        H = J.T @ Jw
        # Tikhonov damping toward the incoming pose: planarity degeneracy in rooms
        # (sliding along walls) is otherwise unconstrained — ICP may only fine-tune.
        lam_r = 0.30 * float(np.trace(H[:3, :3])) / 3.0 + 1e-6
        lam_t = 0.20 * float(np.trace(H[3:, 3:])) / 3.0 + 1e-6
        H[np.arange(6), np.arange(6)] += np.array([lam_r] * 3 + [lam_t] * 3)
        g = Jw.T @ r
        try:
            delta = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(delta)):
            break
        delta[:3] = np.clip(delta[:3], -0.012, 0.012)
        delta[3:] = np.clip(delta[3:], -0.03, 0.03)
        w_rot, dt = delta[:3], delta[3:]
        # p_w' = exp(ω)·R·p_c + C + dt  ≡  R' = exp(ω)·R, C' = C + dt
        R = exp_so3(w_rot) @ R
        C = C + dt
        if np.linalg.norm(delta) < 1e-5:
            break
    return R, C, rms


def polish_poses(frames: Sequence[Frame], iters: int = 2, max_dist: float = 0.14,
                 stride: int = 4):
    """Leave-one-out ICP: every frame is polished against the *other* frames."""
    from scipy.spatial import cKDTree

    stats = []
    for _ in range(iters):
        cloud_p, cloud_n, cloud_owner = [], [], []
        for i, f in enumerate(frames):
            P, ys, xs, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, stride)
            if len(P) == 0:
                continue
            N = normals_from_depth(f.depth, f.valid, f.fx, f.fy)[ys, xs]
            Pw = P.astype(np.float64) @ f.R.T + f.C
            Nw = N.astype(np.float64) @ f.R.T
            step = max(1, len(Pw) // 45_000)
            cloud_p.append(Pw[::step])
            cloud_n.append(Nw[::step])
            cloud_owner.append(np.full(len(Pw[::step]), i))
        if not cloud_p:
            return stats
        allp = np.concatenate(cloud_p)
        alln = np.concatenate(cloud_n)
        owner = np.concatenate(cloud_owner)
        rms_all = []
        for i, f in enumerate(frames):
            m = owner != i
            if int(m.sum()) < 800:
                continue
            sub_p, sub_n = allp[m], alln[m]
            tree = cKDTree(sub_p)
            R, C, rms = icp_refine_pose(f, tree, sub_n, sub_p, iters=3,
                                        max_dist=max_dist, stride=stride)
            f.R, f.C = R, C
            if np.isfinite(rms):
                rms_all.append(rms)
        stats.append({"rms": float(np.mean(rms_all)) if rms_all else 0.0,
                      "rms_mm": float(np.mean(rms_all) * 1000) if rms_all else 0.0})
    return stats


# --------------------------------------------------------------------------- #
#  6 · edge-aware depth super-resolution
# --------------------------------------------------------------------------- #


def _box(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    return cv2.boxFilter(x, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_upsample_depth(depth: np.ndarray, valid: np.ndarray, img: np.ndarray,
                          out_hw: Optional[Tuple[int, int]] = None,
                          radius: int = 6, eps: float = 2.5e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Joint-bilateral (guided-filter) depth super-resolution guided by the RGB image."""
    H, W = depth.shape
    out_h, out_w = out_hw if out_hw else (H * 2, W * 2)
    out_h, out_w = int(out_h), int(out_w)

    # fill small invalid holes so the filter has no bleeding
    d = depth.astype(np.float32).copy()
    filled = d.copy()
    bad = ~valid | ~np.isfinite(d) | (d <= 0.05)
    if bad.any() and (~bad).any():
        _, labels = cv2.distanceTransformWithLabels((~bad).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        src = filled[~bad]
        lab = labels.reshape(-1)
        filled = src[np.clip(lab, 0, len(src) - 1)].reshape(H, W)
    filled[bad] = 0.0 if (~bad).sum() == 0 else filled[bad]

    up_d = cv2.resize(filled, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    up_v = cv2.resize(valid.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
    guide = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (out_w, out_h), interpolation=cv2.INTER_AREA)
    I = guide.astype(np.float32) / 255.0

    mean_I = _box(I, radius)
    mean_p = _box(up_d, radius)
    corr_I = _box(I * I, radius)
    corr_Ip = _box(I * up_d, radius)
    var_I = np.maximum(corr_I - mean_I * mean_I, 1e-6)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    q = _box(a, radius) * I + _box(b, radius)
    good = up_v & np.isfinite(q) & (q > 0.08)
    out = np.where(good, q, up_d).astype(np.float32)
    # erode the validity mask a little (guided filter smears across edges)
    er = cv2.erode(up_v.astype(np.uint8), np.ones((3, 3), np.uint8))
    out_valid = (er > 0) & good
    return out, out_valid


# --------------------------------------------------------------------------- #
#  7 · colour harmonisation (per-frame exposure / white balance)
# --------------------------------------------------------------------------- #


def harmonize_colors(frames: Sequence[Frame], stride: int = 4) -> List[np.ndarray]:
    """Per-frame per-channel gain so every sweep contributes the same 'print'."""
    meds = []
    for f in frames:
        cols = f.img[::stride, ::stride][f.valid[::stride, ::stride]].astype(np.float32)
        cols = cols[np.median(cols, axis=1) > 12]
        meds.append(np.median(cols, axis=0) if len(cols) > 50 else None)
    valid_meds = [m for m in meds if m is not None]
    if not valid_meds:
        return [np.ones(3, np.float32) for _ in frames]
    target = np.median(np.stack(valid_meds), axis=0)
    gains = []
    for m in meds:
        if m is None:
            gains.append(np.ones(3, np.float32)); continue
        g = np.clip(target / np.maximum(m, 8.0), 0.86, 1.16)
        gains.append(g.astype(np.float32))
    return gains


def apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32) * gain[None, None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  8 · TSDF volumetric fusion
# --------------------------------------------------------------------------- #


def tsdf_fuse(frames: Sequence[Frame], voxel: float = 0.02, trunc_m: float = 0.09,
              max_voxels: float = 7.0e6, bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None,
              progress=None):
    """Volumetric TSDF integration of every metric depth frame.

    Returns (tsdf float32 [X,Y,Z] in [−1,1], weight, origin (min corner), voxel).
    """
    pts_min = np.array([np.inf] * 3)
    pts_max = np.array([-np.inf] * 3)
    for f in frames:
        P, _, _, _ = backproject_gl(f.depth, f.valid, f.fx, f.fy, 5)
        if len(P) == 0:
            continue
        Pw = P.astype(np.float64) @ f.R.T + f.C
        lo = np.percentile(Pw, 0.4, axis=0)
        hi = np.percentile(Pw, 99.6, axis=0)
        pts_min = np.minimum(pts_min, lo)
        pts_max = np.maximum(pts_max, hi)
    if not np.all(np.isfinite(pts_min)):
        raise RuntimeError("لا توجد نقاط صالحة لبناء الحجم.")
    if bbox is not None:
        pts_min, pts_max = np.asarray(bbox[0]), np.asarray(bbox[1])
    margin = 0.06
    pts_min = pts_min - margin
    pts_max = pts_max + margin
    span = np.maximum(pts_max - pts_min, 0.4)
    # keep the volume bounded in RAM
    vol = float(np.prod(np.ceil(span / voxel)))
    if vol > max_voxels:
        voxel = float((float(np.prod(span)) / max_voxels) ** (1.0 / 3.0))
        voxel = max(voxel, 0.012)
    dims = np.maximum(np.ceil(span / voxel).astype(int), 4)
    tsdf = np.ones(tuple(dims), dtype=np.float32)
    wgt = np.zeros(tuple(dims), dtype=np.float32)

    gx = pts_min[0] + (np.arange(dims[0]) + 0.5) * voxel
    gy = pts_min[1] + (np.arange(dims[1]) + 0.5) * voxel
    gz = pts_min[2] + (np.arange(dims[2]) + 0.5) * voxel
    Y, Z = np.meshgrid(gy, gz, indexing="ij")
    # iterate in slabs along X to bound the temporary memory
    slab = max(1, int(min(dims[0], 12)))
    for f_i, f in enumerate(frames):
        R = np.asarray(f.R, dtype=np.float64)
        Rt = R.T
        Cw = np.asarray(f.C, dtype=np.float64)
        H, W = f.depth.shape
        fxp, fyp = f.fx * W, f.fy * H
        dmap = f.depth
        vmap = f.valid
        for x0 in range(0, dims[0], slab):
            x1 = min(dims[0], x0 + slab)
            Xs = gx[x0:x1]
            shape = (len(Xs), Y.shape[0], Y.shape[1])
            Gx = np.broadcast_to(Xs[:, None, None], shape)
            G = np.stack([Gx, np.broadcast_to(Y[None, :, :], shape),
                          np.broadcast_to(Z[None, :, :], shape)], axis=-1)  # (s,ny,nz,3)
            Pc = (G - Cw) @ Rt.T                                            # world→cam (GL)
            zfwd = -Pc[..., 2]
            okz = zfwd > 0.1
            if not okz.any():
                continue
            u = (Pc[..., 0] / np.maximum(zfwd, 1e-6)) * fxp + (W - 1) * 0.5
            v = -(Pc[..., 1] / np.maximum(zfwd, 1e-6)) * fyp + (H - 1) * 0.5
            ok = okz & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            if not ok.any():
                continue
            ui = np.clip(np.nan_to_num(u, nan=-1.0).astype(np.int32), 0, W - 1)
            vi = np.clip(np.nan_to_num(v, nan=-1.0).astype(np.int32), 0, H - 1)
            dval = dmap[vi, ui]
            vok = vmap[vi, ui] & ok & (dval > 0.1)
            sdf = dval - zfwd
            inside = vok & (np.abs(sdf) < trunc_m)
            if not inside.any():
                continue
            val = np.clip(sdf / trunc_m, -1.0, 1.0).astype(np.float32)
            w_new = (1.0 / np.maximum(zfwd, 0.5) ** 2).astype(np.float32)
            sub_t = tsdf[x0:x1]
            sub_w = wgt[x0:x1]
            m = inside
            new_w = sub_w[m] + w_new[m]
            sub_t[m] = (sub_t[m] * sub_w[m] + val[m] * w_new[m]) / np.maximum(new_w, 1e-9)
            sub_w[m] = new_w
        if progress:
            progress(int(20 + 46 * (f_i + 1) / max(len(frames), 1)),
                     f"دمج حجمي TSDF — إطار {f_i + 1}/{len(frames)}")
    return tsdf, wgt, pts_min.astype(np.float64), float(voxel), tuple(dims)


def mesh_from_tsdf(tsdf: np.ndarray, wgt: np.ndarray, origin: np.ndarray, voxel: float,
                   min_weight: float = 0.6):
    """Marching cubes over the TSDF → (vertices world, faces, normals)."""
    from skimage import measure

    vol = tsdf.astype(np.float32).copy()
    empty = wgt < min_weight
    vol[empty] = 1.0                      # unobserved stays outside → no phantom surface
    if not np.any(vol < 0.0) or not np.any(vol > 0.0):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros((0, 3))
    verts, faces, normals, _ = measure.marching_cubes(
        vol, level=0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
    verts = verts + origin[None, :]
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros((0, 3))
    # orient triangles away from the volume centre (consistent outward winding)
    ctr = np.median(verts, axis=0)
    tri = verts[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", face_n, tri.mean(axis=1) - ctr[None, :]) < 0
    faces[flip] = faces[flip][:, ::-1]
    return verts.astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)


def vertex_colors_from_cloud(verts: np.ndarray, cloud_p: np.ndarray, cloud_c: np.ndarray,
                             k: int = 8, smooth: float = 0.65):
    """Per-vertex colour = distance-weighted mean of the k nearest measured points."""
    from scipy.spatial import cKDTree

    if len(verts) == 0:
        return np.zeros((0, 3), np.uint8)
    tree = cKDTree(cloud_p)
    dist, idx = tree.query(verts, k=k, workers=-1, distance_upper_bound=0.25)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)
    cols = np.zeros((len(verts), 3), np.float32)
    wsum = np.zeros(len(verts), np.float32)
    for j in range(dist.shape[1]):
        dj = dist[:, j]
        ij = idx[:, j]
        ok = np.isfinite(dj) & (ij < len(cloud_c))
        w = np.where(ok, 1.0 / (np.where(ok, dj, 1.0) ** 2 + 1e-4), 0.0).astype(np.float32)
        cj = cloud_c[np.clip(ij, 0, len(cloud_c) - 1)].astype(np.float32)
        cols += cj * w[:, None]
        wsum += w
    out = cols / np.maximum(wsum[:, None], 1e-6)
    miss = wsum <= 1e-6
    if miss.any():
        out[miss] = np.array([168.0, 165.0, 152.0], np.float32)
    # spatial smoothing removes the multi-view colour patchwork
    if smooth > 0 and len(verts) > 5000:
        vt = cKDTree(verts)
        dd, ii = vt.query(verts, k=5, workers=-1)
        near = out[ii].mean(axis=1)
        out = (1.0 - smooth) * out + smooth * near
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_surface_points(verts: np.ndarray, faces: np.ndarray, colors: np.ndarray,
                          density: float = 1.0, voxel: float = 0.02):
    """Dense point splats covering the mesh surface (viewer-friendly)."""
    if len(verts) == 0:
        return verts, colors, len(verts)
    # triangle centroids + area-weighted subsampling give even coverage
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tri_c = tri.mean(axis=1)
    tri_col = colors[faces].mean(axis=1)
    keep = area > (voxel * voxel * 0.18) / max(density, 1e-6)
    pts = np.concatenate([verts, tri_c[keep]], axis=0)
    cols = np.concatenate([colors, np.clip(tri_col[keep], 0, 255).astype(np.uint8)], axis=0)
    return pts, cols, int(len(pts))


# --------------------------------------------------------------------------- #
#  10 · export helpers
# --------------------------------------------------------------------------- #


def write_binary_ply_mesh(path: str, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray):
    """Binary little-endian PLY with faces + vertex colours (opens in any viewer)."""
    n_v, n_f = len(verts), len(faces)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {n_f}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rec = np.empty(n_v, dtype=vdt)
        rec["x"], rec["y"], rec["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
        rec["red"], rec["green"], rec["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
        fh.write(rec.tobytes())
        fdt = np.dtype([("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
        frec = np.empty(n_f, dtype=fdt)
        frec["n"] = 3
        frec["a"], frec["b"], frec["c"] = faces[:, 0], faces[:, 1], faces[:, 2]
        fh.write(frec.tobytes())
