#!/usr/bin/env python3
"""
scanner_engine/depth_moge2.py
-----------------------------
Universal Metric 3D Geometry, Camera Intrinsics, and Surface Normal Extractor
powered by Microsoft MoGe-2 (ONNX Runtime — CPU / CUDA / CoreML).
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter


DEFAULT_MOGE2_REPO = "Ruicheng/moge-2-vitb-normal-onnx"

# ---------------------------------------------------------------------------
# مصادر النموذج — مرتّبة.
# في 2026-12-11 حُذفت أوزان ONNX من فرع main في مستودع Ruicheng مع رسالة
# «Remove ONNX weights and redirect to microsoft/moge-2-vitb-normal»، فصار كل
# مسح يفشل بصمت عند 0 نقطة. نُثبّت المراجعة التي ما زالت تحمل الملف، ونضيف
# النسخة الصغيرة (vits) كمصدر أخير أخفّ.
# ---------------------------------------------------------------------------
MOGE_SOURCES = (
    ("Ruicheng/moge-2-vitb-normal-onnx", None),                                   # main
    ("Ruicheng/moge-2-vitb-normal-onnx",
     "2d247a122ada42ce700fe59273cd62e076da1f32"),                                 # آخر مراجعة تحمل model.onnx (419 MB)
    ("Ruicheng/moge-2-vits-normal-onnx",
     "e50ffda41565591092adea54c6ac83d6212e1e23"),                                 # نسخة صغيرة (134 MB)
)


def moge_cache_dir() -> str:
    """مجلّد ثابت للنموذج (يبقى بين التشغيلات داخل الجهاز)."""
    d = os.environ.get("MOGE_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "moge2")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return d


class DepthModelUnavailable(RuntimeError):
    """نموذج العمق غير متوفّر — رسالة عربية واضحة للواجهة."""

    def __init__(self, detail: str = ""):
        self.detail = detail
        super().__init__(
            "نموذج العمق (MoGe-2) غير متوفّر على هذا الجهاز ولم نتمكّن من تنزيله. "
            "المسح يحتاج النموذج: شغّل `python3 tools/fetch_model.py` مرة واحدة "
            "(أو أعد المحاولة عند توفر الشبكة)." + (f" | {detail}" if detail else ""))


def model_error_text(exc: Exception) -> str:
    """يحوّل أي خطأ في النموذج إلى نص عربي مفهوم بدل 404 إنجليزي خام."""
    if isinstance(exc, DepthModelUnavailable):
        return str(exc)
    t = str(exc)
    if ("model.onnx" in t) or ("Entry Not Found" in t) or ("404" in t) or \
       ("huggingface" in t.lower()):
        return str(DepthModelUnavailable(t[:160]))
    return t[:180]


@dataclass
class ViewGeometry:
    """Metric 3D geometry and calibrated pinhole intrinsics for a single view."""
    view_id: int
    name: str
    img_rgb: np.ndarray          # (H, W, 3) uint8 original RGB
    depth_m: np.ndarray          # (H, W) float32 sharp metric depth in meters
    normals_cam: np.ndarray      # (H, W, 3) float32 unit normals in OpenGL camera space (+X right, +Y up, -Z fwd)
    valid_mask: np.ndarray       # (H, W) bool (True = solid geometry, False = sky / infinite void)
    bridge_mask: np.ndarray      # (H, W) bool (True = flying-pixel occlusion jump edge to discard)
    dist_to_sky: np.ndarray      # (H, W) float32 pixel distance to nearest valid pixel
    fx: float                    # Normalized horizontal focal length (f_px / W)
    fy: float                    # Normalized vertical focal length (f_px / H)
    fov_x_deg: float
    fov_y_deg: float
    metric_scale: float
    R_cam_to_world: np.ndarray   # (3, 3) float64 camera-to-world rotation
    cam_pos_world: np.ndarray    # (3,) float64 camera center in metric world coordinates (meters)


def normalized_view_plane_uv(width: int, height: int) -> np.ndarray:
    """Exact MoGe-2 normalized diagonal view-plane UV grid."""
    aspect = width / height
    span_x = aspect / ((1.0 + aspect ** 2) ** 0.5)
    span_y = 1.0 / ((1.0 + aspect ** 2) ** 0.5)
    u = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=np.float32)
    v = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=np.float32)
    return np.stack(np.meshgrid(u, v, indexing="xy"), axis=-1)


class MoGe2Predictor:
    """Lazy-loaded, memory-safe ONNX Runtime wrapper for Microsoft MoGe-2."""

    def __init__(
        self,
        repo_id: str = DEFAULT_MOGE2_REPO,
        model_path: Optional[str] = None,
        num_tokens: int = 1500,
    ):
        self.repo_id = repo_id
        self.model_path = model_path
        self.num_tokens = int(np.clip(num_tokens, 1000, 3600))
        self._session = None

    def _resolve_model_path(self) -> str:
        # 1) مسار صريح من المستدعي أو من البيئة
        if self.model_path and os.path.isfile(self.model_path):
            return self.model_path
        env_path = os.environ.get("MOGE2_ONNX_PATH", "")
        if env_path and os.path.isfile(env_path):
            return env_path
        # 2) نسخة محفوظة في مجلّد النموذج الثابت
        cached = os.path.join(moge_cache_dir(), "model.onnx")
        if os.path.isfile(cached) and os.path.getsize(cached) > 50 * 1024 * 1024:
            return cached

        from huggingface_hub import hf_hub_download
        sources = [(self.repo_id, None)] + [s for s in MOGE_SOURCES]
        seen, tried = set(), []
        # 3) من الكاش المحلي أولاً (بدون شبكة)
        for repo, rev in sources:
            if (repo, rev) in seen:
                continue
            seen.add((repo, rev))
            try:
                return hf_hub_download(repo_id=repo, filename="model.onnx",
                                       revision=rev, local_files_only=True)
            except Exception:
                pass
        # 4) تنزيل فعلي — بأول مصدر يعمل
        import shutil
        for repo, rev in sources:
            if (repo, rev) in tried:
                continue
            tried.append((repo, rev))
            tag = f"{repo}@{rev[:8] if rev else 'main'}"
            try:
                print(f"[MoGe-2] fetching {tag}/model.onnx ...", flush=True)
                p = hf_hub_download(repo_id=repo, filename="model.onnx", revision=rev)
                try:
                    if os.path.getsize(p) > 50 * 1024 * 1024:
                        shutil.copyfile(p, cached)
                        return cached
                except Exception:
                    pass
                return p
            except Exception as exc:
                print(f"[MoGe-2] source failed ({tag}): {str(exc)[:140]}", flush=True)
        raise DepthModelUnavailable(", ".join(t[:80] for t in
                                              [f"{r}@{v[:8] if v else 'main'}" for r, v in tried]))

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        import onnxruntime as ort

        onnx_file = self._resolve_model_path()
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        lowmem = os.environ.get("MOGE_LOWMEM", "") == "1"
        # MOGE_THREADS lets a caller reserve a core for the HTTP/UI thread
        # (the live worker runs single-threaded so frames keep flowing while a
        # keyframe is being inferred)
        try:
            nthr = int(os.environ.get("MOGE_THREADS", "0"))
        except ValueError:
            nthr = 0
        if nthr <= 0:
            nthr = 2 if lowmem else min(4, max(1, (os.cpu_count() or 2)))
        opts.intra_op_num_threads = nthr
        # ORT_ENABLE_ALL constant-folds and layout-converts the 419 MB of
        # transformer weights, i.e. it keeps a second copy in RSS. On a 2 GB
        # box that copy is the difference between "fits" and an OOM kill, so
        # the live worker runs with optimisations off (1.3 s slower per
        # keyframe, ~250 MB cheaper).
        opts.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                                         if lowmem else
                                         ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

        avail = ort.get_available_providers()
        providers = []
        for pref in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
            if pref in avail:
                providers.append(pref)
        if not providers:
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(onnx_file, sess_options=opts, providers=providers)
        return self._session

    def infer_view(
        self,
        img_rgb: np.ndarray,
        view_id: int = 0,
        name: str = "view_0",
        work_max_dim: int = 960,
        num_tokens: Optional[int] = None,
    ) -> ViewGeometry:
        """
        Predict calibrated intrinsics, sharp metric depth, 3D normals, and gravity alignment
        from any RGB image (indoor, outdoor, object, street, room).
        """
        sess = self._ensure_session()
        tokens = int(np.clip(num_tokens if num_tokens is not None else self.num_tokens, 1000, 3600))
        H0, W0 = img_rgb.shape[:2]

        # Resize to even working resolution if needed while keeping exact aspect ratio
        scale_work = min(1.0, float(work_max_dim) / float(max(H0, W0)))
        Hw = max(64, int(round(H0 * scale_work / 2.0) * 2))
        Ww = max(64, int(round(W0 * scale_work / 2.0) * 2))
        img_work = (
            cv2.resize(img_rgb, (Ww, Hw), interpolation=cv2.INTER_AREA)
            if (Hw != H0 or Ww != W0)
            else img_rgb.copy()
        )

        # MoGe-2 inference dimension aligned to ViT patch multiple of 14
        ar = Ww / Hw
        base_area = float(tokens) * (14.0 ** 2)
        Wi = max(280, int(round(((base_area * ar) ** 0.5) / 14.0) * 14))
        Hi = max(280, int(round(((base_area / ar) ** 0.5) / 14.0) * 14))

        inp = cv2.resize(img_work, (Wi, Hi), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp_chw = np.transpose(inp, (2, 0, 1))[None, ...]

        out_names = [o.name for o in sess.get_outputs()]
        raw_outs = sess.run(
            out_names,
            {"image": inp_chw, "num_tokens": np.array(tokens, dtype=np.int64)},
        )
        out_map = dict(zip(out_names, raw_outs))

        pts = out_map["points"][0]
        nrm = out_map["normal"][0]
        msk = out_map["mask"][0]
        metric_scale = float(np.ravel(out_map["scale"])[0]) if "scale" in out_map else 1.0

        # Recover exact pinhole focal length & Z-shift
        mask_bin = msk > 0.5
        if mask_bin.sum() < 64:
            mask_bin = msk > 0.15
        uv = normalized_view_plane_uv(Wi, Hi)
        step = max(2, min(Hi, Wi) // 80)
        sub = mask_bin[::step, ::step]
        if sub.sum() < 32:
            sub = np.ones_like(sub, dtype=bool)
        uv_lr = uv[::step, ::step][sub]
        pts_lr = pts[::step, ::step][sub]
        xy, z = pts_lr[:, :2], np.clip(pts_lr[:, 2], 1e-3, None)

        def residual(s_arr):
            s = float(s_arr[0])
            denom = np.clip(z + s, 1e-3, None)[:, None]
            xy_proj = xy / denom
            f = float((xy_proj * uv_lr).sum() / max(float(np.square(xy_proj).sum()), 1e-8))
            return (f * xy_proj - uv_lr).ravel()

        sol = least_squares(residual, x0=[0.0], bounds=([-0.95 * float(z.min()), 50.0]), ftol=1e-5)
        shift = float(sol.x[0])
        xy_proj = xy / np.clip(z + shift, 1e-3, None)[:, None]
        focal = float((xy_proj * uv_lr).sum() / max(float(np.square(xy_proj).sum()), 1e-8))

        ar_i = Wi / Hi
        diag_f = (1.0 + ar_i ** 2) ** 0.5
        fx = focal / 2.0 * diag_f / ar_i
        fy = focal / 2.0 * diag_f
        fov_x_deg = float(np.rad2deg(2.0 * np.arctan(0.5 / max(fx, 1e-4))))
        fov_y_deg = float(np.rad2deg(2.0 * np.arctan(0.5 / max(fy, 1e-4))))

        depth_raw = np.clip((pts[:, :, 2] + shift) * metric_scale, 0.08, 250.0).astype(np.float32)
        valid_hi = mask_bin & (depth_raw > 0.09)

        # Auto-detect & mask uniform solid studio/render backgrounds connected to image borders
        img_u8_hi = np.clip(inp * 255.0, 0, 255).astype(np.uint8)
        gray_hi = cv2.cvtColor(img_u8_hi, cv2.COLOR_RGB2GRAY)
        grad_hi = np.hypot(
            cv2.Sobel(gray_hi, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray_hi, cv2.CV_32F, 0, 1, ksize=3),
        )
        # Check if top corners have ultra-smooth solid studio backdrop
        corner_patches = [gray_hi[:16, :16], gray_hi[:16, -16:]]
        if min(float(p.std()) for p in corner_patches) < 2.2:
            bg_ref = np.median(np.concatenate([img_u8_hi[:12, :, :].reshape(-1, 3), img_u8_hi[:60, :8, :].reshape(-1, 3)], axis=0), axis=0)
            col_diff = np.linalg.norm(img_u8_hi.astype(np.float32) - bg_ref[None, None, :], axis=-1)
            smooth_bg = ((col_diff < 16.0) & (grad_hi < 8.5)).astype(np.uint8)
            num_lbl, lbls = cv2.connectedComponents(smooth_bg)
            border_lbls = set(np.unique(np.concatenate([lbls[0, :], lbls[:, 0], lbls[:, -1]]))) - {0}
            if border_lbls:
                studio_bg = np.isin(lbls, list(border_lbls))
                if 0.05 < float(studio_bg.mean()) < 0.88:
                    valid_hi = valid_hi & (~studio_bg)

        # Convert OpenCV camera normals (+X right, +Y down, +Z fwd) -> OpenGL camera normals (+X right, +Y up, -Z fwd)
        nrm_gl = np.stack([nrm[:, :, 0], -nrm[:, :, 1], -nrm[:, :, 2]], axis=-1).astype(np.float32)
        nrm_gl /= np.maximum(np.linalg.norm(nrm_gl, axis=-1, keepdims=True), 1e-6)

        # Fill invalid sky regions via nearest-valid Euclidean distance transform
        dist_invalid, nearest_idx = distance_transform_edt(~valid_hi, return_indices=True)
        depth_filled = depth_raw[nearest_idx[0], nearest_idx[1]].copy()
        nrm_filled = nrm_gl[nearest_idx[0], nearest_idx[1]].copy()

        # RGB-guided 3-pass depth discontinuity edge sharpener (eliminates flying pixels!)
        img_hi_f = (inp * 255.0).astype(np.float32)
        depth_sharp = depth_filled.copy()
        for _ in range(3):
            d_min = minimum_filter(depth_sharp, size=5)
            d_max = maximum_filter(depth_sharp, size=5)
            edge_zone = (d_max / np.clip(d_min, 0.1, None)) > 1.085
            if not np.any(edge_zone):
                break
            best_d = depth_sharp.copy()
            best_cost = np.full((Hi, Wi), 1e12, dtype=np.float32)
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    ys = np.clip(np.arange(Hi) + dy, 0, Hi - 1)
                    xs = np.clip(np.arange(Wi) + dx, 0, Wi - 1)
                    cand_d = depth_sharp[np.ix_(ys, xs)]
                    cand_rgb = img_hi_f[np.ix_(ys, xs)]
                    extrema_dist = np.minimum(np.abs(cand_d - d_min), np.abs(cand_d - d_max)) / np.clip(d_max - d_min, 1e-4, None)
                    rgb_dist = np.sum((cand_rgb - img_hi_f) ** 2, axis=-1) / (255.0 ** 2)
                    cost = rgb_dist + 0.45 * extrema_dist
                    better = edge_zone & (cost < best_cost)
                    best_cost[better] = cost[better]
                    best_d[better] = cand_d[better]
            depth_sharp = best_d

        # Estimate universal gravity & floor alignment
        R_c2w, cam_pos = estimate_gravity_and_floor(depth_sharp, nrm_gl, valid_hi, fx, fy)

        # Upsample cleanly to working resolution (Hw, Ww)
        d_min3 = minimum_filter(depth_sharp, size=3)
        d_max3 = maximum_filter(depth_sharp, size=3)
        jump_hi = (d_max3 / np.clip(d_min3, 0.1, None)).astype(np.float32)

        depth_cub = cv2.resize(depth_sharp, (Ww, Hw), interpolation=cv2.INTER_CUBIC)
        depth_nn = cv2.resize(depth_sharp, (Ww, Hw), interpolation=cv2.INTER_NEAREST)
        jump_w = cv2.resize(jump_hi, (Ww, Hw), interpolation=cv2.INTER_LINEAR)
        depth_w = np.where(jump_w > 1.06, depth_nn, depth_cub).astype(np.float32)

        valid_w = cv2.resize(valid_hi.astype(np.uint8), (Ww, Hw), interpolation=cv2.INTER_NEAREST) > 0
        valid_eroded = cv2.erode(valid_w.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        dist_sky_w = cv2.resize(dist_invalid.astype(np.float32), (Ww, Hw), interpolation=cv2.INTER_LINEAR) * (Hw / Hi)

        nrm_w = cv2.resize(nrm_filled, (Ww, Hw), interpolation=cv2.INTER_NEAREST)
        nrm_w /= np.maximum(np.linalg.norm(nrm_w, axis=-1, keepdims=True), 1e-6)

        f_min = minimum_filter(depth_w, size=3)
        f_max = maximum_filter(depth_w, size=3)
        bridge_w = (
            valid_eroded
            & ((f_max / np.clip(f_min, 0.1, None)) > 1.075)
            & (depth_w > f_min * 1.02)
            & (depth_w < f_max * 0.98)
        )

        return ViewGeometry(
            view_id=view_id,
            name=name,
            img_rgb=img_work,
            depth_m=depth_w,
            normals_cam=nrm_w,
            valid_mask=valid_w,
            bridge_mask=bridge_w,
            dist_to_sky=dist_sky_w,
            fx=fx,
            fy=fy,
            fov_x_deg=fov_x_deg,
            fov_y_deg=fov_y_deg,
            metric_scale=metric_scale,
            R_cam_to_world=R_c2w,
            cam_pos_world=cam_pos,
        )


def estimate_gravity_and_floor(
    depth_m: np.ndarray,
    normals_gl: np.ndarray,
    valid_mask: np.ndarray,
    fx: float,
    fy: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Universal gravity-vector and floor-plane estimator supporting Eye-Level, Indoor,
    Balcony, AND Steep Aerial / Drone shots (up to 78° downward pitch!).
    """
    H, W = depth_m.shape
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    # Any horizontal ground/floor viewed from pitch in [-15°, +78°] has n_y > 0.20 and n_z > -0.30
    cand = (
        valid_mask
        & (normals_gl[:, :, 1] > 0.22)
        & (normals_gl[:, :, 2] > -0.30)
        & (np.abs(normals_gl[:, :, 0]) < 0.48)
    )
    # Prefer lower-half candidates when abundant, otherwise use full image (for high drone views!)
    cand_low = cand & (yy > int(H * 0.30))
    use_cand = cand_low if cand_low.sum() >= 300 else cand

    floor_inliers = None
    if use_cand.sum() >= 120:
        n_pool = normals_gl[use_cand].astype(np.float64)
        # Find dominant normal mode via 2D histogram on (nx, ny) -> robust against buildings/walls!
        rng = np.random.default_rng(42)
        sub_n = n_pool[rng.choice(len(n_pool), size=min(4000, len(n_pool)), replace=False)]
        # Pairwise cosine similarity against 120 random seeds to find sharpest planar mode
        seeds = sub_n[rng.choice(len(sub_n), size=min(120, len(sub_n)), replace=False)]
        dots = seeds @ sub_n.T  # (S, M)
        counts = (dots > 0.965).sum(axis=1)
        best_seed = seeds[int(np.argmax(counts))]
        mode_mask = (n_pool @ best_seed) > 0.955
        up_cam = np.median(n_pool[mode_mask], axis=0) if mode_mask.sum() >= 40 else best_seed
        up_cam /= max(np.linalg.norm(up_cam), 1e-6)
        if up_cam[1] < 0:
            up_cam = -up_cam

        # Full-image ground inlier mask matching up_cam
        cos_up = np.sum(normals_gl * up_cam.astype(np.float32)[None, None, :], axis=-1)
        floor_inliers = valid_mask & (cos_up > 0.92)
    else:
        up_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    world_north = cam_fwd - np.dot(cam_fwd, up_cam) * up_cam
    if np.linalg.norm(world_north) < 1e-4:
        world_north = np.array([0.0, 1.0, 0.0], dtype=np.float64) - np.dot([0.0, 1.0, 0.0], up_cam) * up_cam
    world_north /= np.linalg.norm(world_north)
    world_back = -world_north
    world_right = np.cross(up_cam, world_back)
    world_right /= np.linalg.norm(world_right)
    R_cam_to_world = np.vstack([world_right, up_cam, world_back])

    if floor_inliers is not None and floor_inliers.sum() >= 80:
        u = (xx[floor_inliers].astype(np.float64) + 0.5) / W - 0.5
        v = (yy[floor_inliers].astype(np.float64) + 0.5) / H - 0.5
        d = depth_m[floor_inliers].astype(np.float64)
        P_cam = np.stack([(u / fx) * d, -(v / fy) * d, -d], axis=-1)
        heights = -(P_cam @ up_cam)
        cam_height_m = float(np.clip(np.median(heights), 0.25, 180.0))
    else:
        if valid_mask.any():
            u = (xx[valid_mask].astype(np.float64) + 0.5) / W - 0.5
            v = (yy[valid_mask].astype(np.float64) + 0.5) / H - 0.5
            d = depth_m[valid_mask].astype(np.float64)
            P_cam = np.stack([(u / fx) * d, -(v / fy) * d, -d], axis=-1)
            y_rel = P_cam @ up_cam
            cam_height_m = float(np.clip(-np.percentile(y_rel, 6), 0.3, 180.0))
        else:
            cam_height_m = 1.65

    cam_pos_world = np.array([0.0, cam_height_m, 0.0], dtype=np.float64)
    return R_cam_to_world, cam_pos_world


def backproject_view_pixels(
    geom: ViewGeometry,
    ys: np.ndarray,
    xs: np.ndarray,
    depths_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Back-project pixel coordinates (ys, xs) into OpenGL camera-space 3D points (N, 3) in meters."""
    H, W = geom.depth_m.shape
    u = (xs.astype(np.float32) + 0.5) / W - 0.5
    v = (ys.astype(np.float32) + 0.5) / H - 0.5
    z = depths_override if depths_override is not None else geom.depth_m[ys, xs]
    xc = (u / geom.fx) * z
    yc = -(v / geom.fy) * z
    zc = -z
    return np.stack([xc, yc, zc], axis=-1).astype(np.float32)
