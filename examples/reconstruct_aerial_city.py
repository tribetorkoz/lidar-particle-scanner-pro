#!/usr/bin/env python3
"""
Guelmim Aerial City  ->  True 3D LiDAR Point Cloud
--------------------------------------------------
Pipeline:
  1. Microsoft MoGe-2 (ViT-Base + normals) ONNX metric monocular geometry on the aerial oblique photo.
  2. Pinhole intrinsics recovery from the metric point map (robust median of tan-angle ratios).
  3. RANSAC ground-plane detection -> gravity leveling so ground = Y 0 (real metres).
  4. LiDAR elevation-ramp restyling (navy -> cyan -> moss -> yellow -> ember) + normal shading.
  5. Sub-pixel surface densification to ~1.6M particles, Morton (3D) sort.
  6. Binary PLY export + packed WebGL2 standalone HTML world (Archival HUD).

Outputs:
  /home/user/guelmim_lidar_3d.html
  /home/user/guelmim_lidar_guelmim_city.ply
  /home/user/_guelmim_moge.npz        (cached geometry)
  /home/user/_guelmim_payload.json    (packed payload)
  /home/user/_diag_guelmim_views.jpg  (diagnostic renders)
"""
import os
import sys
import json
import time
import zlib
import base64
import numpy as np
import cv2

SRC = "/home/user/uploads/ai_lidar_3d_guelmim.png"
CACHE = "/home/user/_guelmim_moge.npz"
HTML_OUT = "/home/user/guelmim_lidar_3d.html"
PLY_OUT = "/home/user/guelmim_city_lidar.ply"
NUM_TOKENS = 2500
SIDE = 812  # 58 * 14, square (source is 2048x2048) -- peak RAM ~1.5 GB on 2 GB box

t0 = time.time()


# ---------------------------------------------------------------- 1. MoGe-2
def run_moge():
    bgr = cv2.imread(SRC, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("cannot read " + SRC)
    H0, W0 = bgr.shape[:2]
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        print(f"[MoGe-2] cache hit {d['pts'].shape}")
        return d["pts"], d["nrm"], d["msk"], float(d["scl"][0]), bgr

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    print("[MoGe-2] downloading / loading ViT-Base normal ONNX ...")
    onnx_path = hf_hub_download(repo_id="Ruicheng/moge-2-vitb-normal-onnx", filename="model.onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(2, (os.cpu_count() or 4) - 1)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    rgb = cv2.cvtColor(cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    inp = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    print(f"[MoGe-2] inference {SIDE}x{SIDE}, num_tokens={NUM_TOKENS} ...")
    ts = time.time()
    pts, nrm, msk, scl = sess.run(None, {"image": inp, "num_tokens": np.array(NUM_TOKENS, dtype=np.int64)})
    print(f"[MoGe-2] done in {time.time()-ts:.1f}s  pts={pts.shape} metric_scale={float(scl[0]):.4f}")
    np.savez_compressed(
        CACHE,
        pts=pts[0].astype(np.float32),
        nrm=nrm[0].astype(np.float32),
        msk=msk[0].astype(np.float32),
        scl=np.array([float(scl[0])], dtype=np.float32),
    )
    return pts[0].astype(np.float32), nrm[0].astype(np.float32), msk[0].astype(np.float32), float(scl[0]), bgr


# ------------------------------------------------- 2. intrinsics from points
def recover_intrinsics(pts, msk, W, H):
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ok = (msk > 0.5) & (np.abs(pts[..., 2]) > 1e-6)
    rz = pts[..., 2]
    rx = np.where(ok, pts[..., 0] / rz, 0.0)
    ry = np.where(ok, pts[..., 1] / rz, 0.0)
    mx = ok & (np.abs(rx) > 0.08) & (np.abs(rx) < 1.6)
    my = ok & (np.abs(ry) > 0.08) & (np.abs(ry) < 1.6)
    fx = float(np.median((u[mx] - cx) / rx[mx]))
    fy = float(np.median((v[my] - cy) / ry[my]))
    # symmetric sanity snap: principal point is the image centre, keep both axes close
    f = float(np.median([fx, fy])) if abs(fx - fy) / max(fx, fy) < 0.25 else fx
    return f, f, cx, cy


# ---------------------------------------------------------- 3. ground plane
def ransac_ground(P, iters=900, seed=3):
    rng = np.random.default_rng(seed)
    n = len(P)
    idx = rng.choice(n, size=min(n, 260_000), replace=False)
    S = P[idx]
    diag = float(np.linalg.norm(S.max(0) - S.min(0)))
    thr = diag * 0.004
    best = (0, None)
    for _ in range(iters):
        tri = S[rng.choice(len(S), 3, replace=False)]
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = -float(nrm @ tri[0])
        cnt = int(np.count_nonzero(np.abs(S @ nrm + d) < thr))
        if cnt > best[0]:
            best = (cnt, (nrm, d))
    nrm, d = best[1]
    print(f"[Ground] RANSAC inliers {best[0]/len(S)*100:.1f}%  plane n={np.round(nrm,3)} d={d:.3f} (diag {diag:.2f} m)")
    # least-squares refine on full-res inliers (subsampled)
    inl = np.abs(S @ nrm + d) < thr * 1.4
    Q = S[inl]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    nrm = vt[2] / np.linalg.norm(vt[2])
    d = -float(nrm @ c)
    # point the normal "up" (towards the camera / sky)
    if nrm @ (-P.mean(0)) < 0:
        nrm, d = -nrm, -d
    return nrm, d, diag


def align_to_up(P, nrm):
    up = np.array([0.0, 1.0, 0.0])
    a = nrm / np.linalg.norm(nrm)
    v = np.cross(a, up)
    s = np.linalg.norm(v)
    c = float(a @ up)
    if s < 1e-8:
        return np.eye(3, dtype=np.float64) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


# ------------------------------------------------------ 3b. DTM (ground)
def fit_dtm(Pr, ground_mask=None, cell=7.0, pct=3.0):
    """Robust quadratic digital terrain model.

    Ground samples come from the street/road pixels (in an elevation-coloured
    LiDAR frame the streets are the deepest-blue pixels) and, when those are
    scarce, from a low-percentile grid opening.  Solved with 8 Huber IRLS passes.
    """
    if ground_mask is None or int(ground_mask.sum()) < 5000:
        N = len(Pr)
        gx, gz, gy = [], [], []
        if ground_mask is not None and ground_mask.sum() >= 200:
            gx = list(Pr[ground_mask, 0]); gz = list(Pr[ground_mask, 2]); gy = list(Pr[ground_mask, 1])
        xz = Pr[:, [0, 2]]
        mn, mx = xz.min(0), xz.max(0)
        nx = int(np.ceil((mx[0] - mn[0]) / cell)) + 1
        nz = int(np.ceil((mx[1] - mn[1]) / cell)) + 1
        ix = np.clip(((xz[:, 0] - mn[0]) / cell).astype(np.int64), 0, nx - 1)
        iz = np.clip(((xz[:, 1] - mn[1]) / cell).astype(np.int64), 0, nz - 1)
        key = ix * nz + iz
        order = np.argsort(key, kind="stable")
        ks, ys, xs, zs = key[order], Pr[order, 1], Pr[order, 0], Pr[order, 2]
        uniq, start = np.unique(ks, return_index=True)
        ends = np.append(start[1:], len(ks))
        for u, s0, e0 in zip(uniq, start, ends):
            if e0 - s0 >= 10:
                gx.append(np.mean(xs[s0:e0])); gz.append(np.mean(zs[s0:e0]))
                gy.append(np.percentile(ys[s0:e0], pct))
        gx, gz, gy = np.array(gx), np.array(gz), np.array(gy)
    else:
        gx, gz, gy = Pr[ground_mask, 0], Pr[ground_mask, 2], Pr[ground_mask, 1]

    A = np.stack([np.ones_like(gx), gx, gz, gx * gx, gx * gz, gz * gz], axis=1)
    w = np.ones(len(gy))
    coef = np.linalg.lstsq(A * w[:, None], gy * w, rcond=None)[0]
    for _ in range(8):
        r = gy - A @ coef
        sdev = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1.0 / np.sqrt(1.0 + (r / (1.6 * sdev)) ** 2)
        coef = np.linalg.lstsq(A * w[:, None], gy * w, rcond=None)[0]
    r = gy - A @ coef
    print(f"[DTM] {len(gy)} ground samples | residual rms {np.sqrt(np.mean(r**2)):.3f} m "
          f"| inliers {np.mean(np.abs(r) < 1.0)*100:.1f}%")

    def eval_dtm(x, z):
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        return (coef[0] + coef[1] * x + coef[2] * z + coef[3] * x * x
                + coef[4] * x * z + coef[5] * z * z)

    return eval_dtm, coef


# ------------------------------------------------------- 4. LiDAR colormap
def lidar_ramp(t):
    stops = np.array([
        [0.00, 0.016, 0.063, 0.180],
        [0.08, 0.043, 0.220, 0.470],
        [0.20, 0.030, 0.500, 0.720],
        [0.34, 0.090, 0.760, 0.560],
        [0.48, 0.380, 0.820, 0.240],
        [0.62, 0.840, 0.870, 0.130],
        [0.76, 0.960, 0.640, 0.090],
        [0.88, 0.870, 0.290, 0.060],
        [1.00, 0.450, 0.040, 0.050],
    ], dtype=np.float32)
    t = np.clip(t, 0.0, 1.0)
    out = np.empty((t.shape[0], 3), dtype=np.float32)
    for ch in range(3):
        out[:, ch] = np.interp(t, stops[:, 0], stops[:, ch + 1])
    return out


def morton3d_order(P):
    mn, mx = P.min(0), P.max(0)
    span = np.maximum(mx - mn, 1e-9)
    q = np.clip(((P - mn) / span * 1023.0).astype(np.uint32), 0, 1023)
    x, y, z = q[:, 0], q[:, 1], q[:, 2]

    def part1by2(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        n = (n | (n << 2)) & 0x09249249
        return n

    code = part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)
    return np.argsort(code, kind="stable")


# ------------------------------------------------------------------- main
def main():
    pts_c, nrm_c, msk, scl, bgr = run_moge()
    H, W = msk.shape
    H0, W0 = bgr.shape[:2]
    P = pts_c.reshape(-1, 3).astype(np.float64) * scl
    N = nrm_c.reshape(-1, 3).astype(np.float64)
    valid = msk.reshape(-1) > 0.5

    fx, fy, cx, cy = recover_intrinsics(pts_c, msk, W, H)
    fov_x = 2 * np.degrees(np.arctan((W * 0.5) / fx))
    fov_y = 2 * np.degrees(np.arctan((H * 0.5) / fy))
    print(f"[Intrinsics] fx={fx:.1f} fy={fy:.1f}  fovX={fov_x:.2f}deg fovY={fov_y:.2f}deg")

    Pv, Nv = P[valid], N[valid]
    nrm, d, diag = ransac_ground(Pv)
    R_align = align_to_up(Pv, nrm)

    # ---- gravity frame (Y up), then a robust DTM so every street sits at Y = 0
    hsv = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].reshape(-1)[valid].astype(np.float32)   # deep blue == street level
    street = hue > 85.0

    # align the survey's dominant street bearing with the world axes (PCA of the roads)
    Pa = Pv @ R_align.T
    road = Pa[street]
    cov = np.cov(np.stack([road[:, 0], road[:, 2]]))
    theta = 0.5 * np.arctan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1])
    ct, st = np.cos(-theta), np.sin(-theta)
    Ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    M = Ry @ R_align
    print(f"[Align] street-grid bearing {np.degrees(theta):+.1f} deg -> world axes")
    Pr = Pv @ M.T
    dtm, _coef = fit_dtm(Pr, ground_mask=street)
    y_local = Pr[:, 1] - dtm(Pr[:, 0], Pr[:, 2])
    med_x, med_z = float(np.median(Pr[:, 0])), float(np.median(Pr[:, 2]))
    Pw = np.stack([Pr[:, 0] - med_x, y_local, Pr[:, 2] - med_z], axis=1)

    # absolute elevation (for the classic LiDAR elevation ramp, keeps the ridge ember-red)
    y_min = float(np.percentile(Pr[:, 1], 0.3))
    y_span = max(float(np.percentile(Pr[:, 1], 99.5)) - y_min, 1e-3)
    elev = (Pr[:, 1] - y_min) / y_span

    span = Pw.max(0) - Pw.min(0)
    ground_mask = y_local < 0.60
    print(f"[World] extent X={span[0]:.1f} m  Z={span[2]:.1f} m  relief={span[1]:.1f} m")
    print(f"[World] ground coverage {ground_mask.mean()*100:.1f}%  |  structure height "
          f"p50/p90/p99/max = {np.percentile(y_local[~ground_mask],50):.1f}/"
          f"{np.percentile(y_local[~ground_mask],90):.1f}/"
          f"{np.percentile(y_local[~ground_mask],99):.1f}/{y_local.max():.1f} m")

    # ---------------------------------------------------------- colours
    Nw = Nv @ M.T
    Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-9)
    ramp = lidar_ramp(np.clip(elev.astype(np.float32), 0, 1))
    light = np.array([0.42, 0.86, 0.30])
    light /= np.linalg.norm(light)
    lam = np.clip(Nw @ light, 0.0, 1.0).astype(np.float32)

    # crisp radiometry: sample the FULL-RES source frame at each pixel's own coordinate
    uu_f, vv_f = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x = (uu_f * (W0 - 1) / max(W - 1, 1)).astype(np.float32)
    map_y = (vv_f * (H0 - 1) / max(H - 1, 1)).astype(np.float32)
    hi_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    samp = cv2.remap(hi_rgb, map_x, map_y, cv2.INTER_LINEAR).reshape(-1, 3)
    src_samp = (samp[valid] / 255.0).astype(np.float32)

    # the source frame already carries the LiDAR elevation palette -> keep it dominant,
    # re-unify it with the same ramp and add surface-normal relief shading
    col = 0.86 * src_samp + 0.14 * ramp
    shade = (0.80 + 0.40 * np.power(lam, 0.75)).astype(np.float32)[:, None]
    col = np.clip(col * shade, 0.0, 1.0)
    rgb8 = (col * 255.0).astype(np.uint8)

    # ------------------------------------------------------- densify
    rng = np.random.default_rng(7)
    uu = np.tile(np.arange(W, dtype=np.int32), H)
    vv = np.repeat(np.arange(H, dtype=np.int32), W)
    uu, vv = uu[valid], vv[valid]
    full_to_sub = -np.ones(H * W, dtype=np.int64)
    full_to_sub[np.where(valid)[0]] = np.arange(int(valid.sum()))
    pick = np.where((uu < W - 1) & (vv < H - 1))[0]
    sel = rng.choice(len(pick), size=int(len(pick) * 0.85), replace=False)
    base = pick[sel]
    go_right = rng.random(len(base)) < 0.5
    nb_full = np.where(go_right, vv[base] * W + np.minimum(uu[base] + 1, W - 1),
                       np.minimum(vv[base] + 1, H - 1) * W + uu[base])
    nb_sub = full_to_sub[nb_full]
    good = nb_sub >= 0
    base, nb_sub = base[good], nb_sub[good]
    tt = rng.random(len(base))
    Pn = Pw[base] + (Pw[nb_sub] - Pw[base]) * tt[:, None]
    flat = np.abs(Pn[:, 1] - Pw[base][:, 1]) < 0.20  # never smear across a facade edge
    Pn, base_f = Pn[flat], base[flat]
    Cn = rgb8[base_f]
    Nn_dense = Nw[base_f]

    Pall = np.vstack([Pw, Pn])
    Call = np.vstack([rgb8, Cn])
    Nall = np.vstack([Nw, Nn_dense])
    Pall = Pall + rng.normal(0.0, 0.014, Pall.shape)  # scan micro-noise
    order = morton3d_order(Pall)
    Pall, Call, Nall = Pall[order], Call[order], Nall[order]
    Ntot = len(Pall)
    print(f"[Cloud] {Ntot:,} particles ({len(Pw):,} pixel core + {len(Pn):,} surface densified)")

    # ----------------------------------------------------------- camera
    R_gl = M @ np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    cam_xz_plane = float(np.median(dtm(Pr[:, 0], Pr[:, 2])))
    cam_world = np.array([-med_x, -cam_xz_plane, -med_z])
    scene_c = np.array([0.0, float(np.percentile(y_local, 75)), 0.0])
    dir_center = R_gl @ np.array([0.0, 0.0, -1.0])
    dist = float(np.linalg.norm(scene_c - cam_world))
    cam_target = cam_world + dir_center * dist
    if float((cam_target - cam_world) @ (scene_c - cam_world)) <= 0:
        dir_center = R_gl @ np.array([0.0, 0.0, 1.0])
        cam_target = cam_world + dir_center * dist

    # ------------------------------------------------------------- PLY
    pmin, pmax = Pall.min(0) - 0.05, Pall.max(0) + 0.05
    pspan = pmax - pmin
    ply_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                          ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    pa = np.empty(Ntot, dtype=ply_dtype)
    pa["x"], pa["y"], pa["z"] = Pall[:, 0], Pall[:, 1], Pall[:, 2]
    pa["nx"], pa["ny"], pa["nz"] = Nall[:, 0], Nall[:, 1], Nall[:, 2]
    pa["red"], pa["green"], pa["blue"] = Call[:, 0], Call[:, 1], Call[:, 2]
    hdr = (f"ply\nformat binary_little_endian 1.0\n"
           f"comment GUELMIM AERIAL CITY :: metric 3D LiDAR point cloud "
           f"({Ntot} pts, MoGe-2 geometry, Y-up, ground=0)\n"
           f"element vertex {Ntot}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(PLY_OUT, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(pa.tobytes())
    print(f"[PLY] {PLY_OUT}  {os.path.getsize(PLY_OUT)/1e6:.1f} MB")

    # -------------------------------------------------------- pack payload
    def q(v, lo, sp_):
        return np.clip(np.round((v - lo) / sp_ * 65535.0), 0, 65535).astype(np.uint16)

    qx, qy, qz = (q(Pall[:, 0], pmin[0], pspan[0]),
                  q(Pall[:, 1], pmin[1], pspan[1]),
                  q(Pall[:, 2], pmin[2], pspan[2]))

    def delta_u16(arr):
        dd = np.empty_like(arr)
        dd[0] = arr[0]
        dd[1:] = (arr[1:].astype(np.int32) - arr[:-1].astype(np.int32)) & 0xFFFF
        return (dd & 0xFF).astype(np.uint8), (dd >> 8).astype(np.uint8)

    dxl, dxh = delta_u16(qx)
    dyl, dyh = delta_u16(qy)
    dzl, dzh = delta_u16(qz)

    r_log_min, r_log_max = np.log(0.020), np.log(1.20)
    mpp = float(np.mean([span[0], span[2]]) / 812.0)   # metres per source pixel
    rad = max(0.10, mpp * 0.62) * (0.70 + 0.62 * rng.random(Ntot))
    r_q7 = np.clip(np.round((np.log(np.clip(rad, 0.020, 1.20)) - r_log_min) / (r_log_max - r_log_min) * 127.0), 0, 127).astype(np.uint8)

    sx = Nall[:, 0] / (np.abs(Nall[:, 0]) + np.abs(Nall[:, 1]) + np.abs(Nall[:, 2]) + 1e-9)
    sy = Nall[:, 1] / (np.abs(Nall[:, 0]) + np.abs(Nall[:, 1]) + np.abs(Nall[:, 2]) + 1e-9)
    neg = Nall[:, 2] < 0
    sx2 = np.where(neg, (1 - np.abs(sy)) * np.sign(sx + 1e-12), sx)
    sy2 = np.where(neg, (1 - np.abs(sx)) * np.sign(sy + 1e-12), sy)
    onx = np.clip(np.round(sx2 * 127), -127, 127).astype(np.int8)
    ony = np.clip(np.round(sy2 * 127), -127, 127).astype(np.int8)

    raw = b"".join([dxl.tobytes(), dxh.tobytes(), dyl.tobytes(), dyh.tobytes(),
                    dzl.tobytes(), dzh.tobytes(),
                    Call[:, 0].tobytes(), Call[:, 1].tobytes(), Call[:, 2].tobytes(),
                    r_q7.tobytes(), onx.view("u1").tobytes(), ony.view("u1").tobytes()])
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    defl = co.compress(raw) + co.flush()
    b64 = base64.b64encode(defl).decode("ascii")
    print(f"[Pack] raw {len(raw)/1e6:.2f} MB -> deflate {len(defl)/1e6:.2f} MB -> b64 {len(b64)/1e6:.2f} MB")

    sp = float(max(span))
    # a street-level anchor for the ground camera
    near_ground = (y_local < 0.5) & (y_local > -0.5) & (np.abs(Pw[:, 0]) < sp * 0.18)
    anchor = Pw[near_ground]
    if len(anchor) < 50:
        anchor = Pw[np.argsort(np.abs(Pw[:, 1]))[:200]]
    ax_, az_ = float(np.median(anchor[:, 0])), float(np.median(anchor[:, 2]))

    cams = [
        {"label": "منظور المصدر 1:1", "pos": [float(v) for v in cam_world],
         "R": [[float(v) for v in row] for row in R_gl],
         "target": [float(v) for v in cam_target],
         "fovY": float(fov_y), "aspect": 1.0},
        {"label": "درون 3/4", "pos": [sp * 0.50, sp * 0.55, sp * 0.60],
         "target": [0.0, 4.0, 0.0], "fovY": 62.0, "aspect": 1.6},
        {"label": "مخطط علوي", "pos": [0.0, sp * 0.98, sp * 0.02],
         "target": [0.0, 0.0, 0.0], "fovY": 56.0, "aspect": 1.0},
        {"label": "مستوى الشارع", "pos": [ax_, 1.75, az_ + sp * 0.16],
         "target": [ax_ - sp * 0.02, 6.5, az_ - sp * 0.10], "fovY": 76.0, "aspect": 1.6},
    ]

    meta = {
        "count": int(Ntot),
        "origScanCount": int(Ntot - len(Pn)),
        "hallucinatedCount": int(len(Pn)),
        "rawBytes": int(len(raw)),
        "imgWidth": int(W), "imgHeight": int(H),
        "fx": float(fx), "fy": float(fy),
        "fovX": float(fov_x), "fovY": float(fov_y),
        "pMin": [float(v) for v in pmin],
        "pSpan": [float(v) for v in pspan],
        "rLogMin": float(r_log_min), "rLogMax": float(r_log_max),
        "camHomePos": [float(v) for v in cam_world],
        "R_cam_to_world": [[float(v) for v in row] for row in R_gl],
        "sceneCenter": [0.0, float(np.percentile(y_local, 75)), 0.0],
        "sceneSpan": sp,
        "cameras": cams,
    }
    with open("/home/user/_guelmim_payload.json", "w") as f:
        json.dump({"meta": meta, "b64": b64}, f)

    # ------------------------------------------------------------- HTML
    sys.path.insert(0, "/home/user/lidar_particle_scanner_pro")
    from scanner_engine.html_viewer_builder import build_standalone_3d_html
    build_standalone_3d_html(
        {"meta": meta, "b64": b64},
        ref_scan_rgb=cv2.cvtColor(cv2.resize(bgr, (1000, 1000), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB),
        out_html_path=HTML_OUT,
        title="GUELMIM // AERIAL LIDAR CITY 3D",
    )
    print(f"[HTML] {HTML_OUT}  {os.path.getsize(HTML_OUT)/1e6:.2f} MB")

    # ------------------------------------------------- diagnostics render
    def render(cam_pos, look_at, fov_deg, ow, oh):
        fwd = np.asarray(look_at, float) - np.asarray(cam_pos, float)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1.0, 0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rel = Pall - np.asarray(cam_pos, float)[None]
        a, b, c = rel @ right, rel @ up, rel @ fwd
        v = c > 0.3
        a, b, c, cc = a[v], b[v], c[v], Call[v]
        o = np.argsort(-c)
        a, b, c, cc = a[o], b[o], c[o], cc[o]
        f_px = (oh * 0.5) / np.tan(np.deg2rad(fov_deg * 0.5))
        xx = np.round(ow * 0.5 + (a / c) * f_px).astype(np.int32)
        yy = np.round(oh * 0.5 - (b / c) * f_px).astype(np.int32)
        ib = (xx >= 0) & (xx < ow) & (yy >= 0) & (yy < oh)
        im = np.zeros((oh, ow, 3), np.uint8)
        im[yy[ib], xx[ib]] = cc[ib][:, ::-1]
        return im

    S = 512
    src_sq = cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)
    v1 = render(cam_world, cam_target, fov_y, S, S)
    v2 = render([sp * 0.52, sp * 0.62, sp * 0.62], [0, 6, 0], 62, S, S)
    v3 = render([0.02, sp * 1.02, 0.02], [0, 0, 0], 56, S, S)
    v4 = render([ax_, 1.75, az_ + sp * 0.16], [ax_ - sp * 0.02, 6.5, az_ - sp * 0.10], 76, S, S)
    cv2.imwrite("/home/user/_diag_guelmim_views.jpg",
                np.vstack([np.hstack([src_sq, v1]), np.hstack([v2, v3])]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite("/home/user/_diag_guelmim_street.jpg", v4, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
