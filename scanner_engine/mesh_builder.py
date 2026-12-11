#!/usr/bin/env python3
"""
scanner_engine/mesh_builder.py
------------------------------
سطحٌ صلب من خريطة العمق: مثلّثات ملوّنة من الصورة نفسها.

لماذا؟
------
النقاط المفردة تظهر «ضجيجاً» في الفضاء: لا جدار ولا أرضية، فقط ذرّات. المكان
الحقيقي سطحٌ متّصل، وأي كاميرا تعطي خريطة عمق تعطي — بالضرورة — سطحاً يمكن
تثليثه. هذا الملف يبني ذلك السطح مباشرة من الشبكة البكسلية.

الأسس العلمية (انظر README):
  * MoGe-2 نفسه يُصدّر mesh.glTF عبر «triangulating the depth map in image
    space» ثم حذف المثلّثات عند انقطاع العمق.
  * Fuhrmann & Goesele (2011), *Fusion of Depth Maps with Multiple Scales*:
    يُحذف المثلّث إذا تجاوز فرق العمق على أي حرف ρ·F◦ حيث F◦ هو «بصمة البكسل»
    (عرض مربّع أمامي موازٍ للصورة عند تلك النقطة) و ρ≈5.
  * «Flying pixels» تُزال بقاعدة نسبية: قفزة عمق > ~3% لكل بكسل، وتآكل القناع
    بكسل واحد (ممارسة MoGe/Depth-Pro الشائعة).
  * TSDF Fusion يمتزج جيداً فقط عندما تتّفق الأوضاع على موضع السطح نفسه؛
    متوسط أوضاع غير متّسقة يجعل الجدار «أسمك وأضبب» (KinectFusion/Curless-Levoy).
    لذلك: نُثلّث كل عرضٍ على حِدَته، ولا ندمج إلا بما نثق به.
"""

from __future__ import annotations

import base64
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
#  بناء المثلّثات
# --------------------------------------------------------------------------- #
def default_uv(H: int, W: int):
    """إحداثيات المستوى الطبيعي للصورة كاملة (نفس اصطلاح MoGe)."""
    u = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5)
    v = ((np.arange(H, dtype=np.float32) + 0.5) / H - 0.5)
    return u, v


def _cam_points(depth: np.ndarray, fx: float, fy: float,
                u: Optional[np.ndarray] = None,
                v: Optional[np.ndarray] = None) -> np.ndarray:
    """شبكة نقاط الكاميرا (H,W,3) بنفس اصطلاح MoGe: x يمين، y أعلى، z إلى الأمام سالب."""
    H, W = depth.shape
    if u is None or v is None:
        u0, v0 = default_uv(H, W)
        u = u0 if u is None else u
        v = v0 if v is None else v
    u = np.asarray(u, np.float32)[None, :]
    v = np.asarray(v, np.float32)[:, None]
    d = depth.astype(np.float32)
    X = (u / max(fx, 1e-6)) * d
    Y = -(v / max(fy, 1e-6)) * d
    Z = -d
    return np.stack([np.broadcast_to(X, (H, W)),
                     np.broadcast_to(Y, (H, W)),
                     Z], axis=-1)


def normals_from_points(P: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """نواظم هندسية من خريطة النقاط نفسها (حاصل ضرب المماسّين) — بلا غموض إشارة."""
    Tu = np.zeros_like(P)
    Tv = np.zeros_like(P)
    Tu[:, 1:-1] = P[:, 2:] - P[:, :-2]
    Tv[1:-1, :] = P[2:, :] - P[:-2, :]
    n = np.cross(Tu, Tv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    flip = np.sum(n * P, axis=-1) > 0
    n[flip] *= -1.0
    n[(ln[..., 0] < 1e-9) | (~valid)] = 0.0
    return n.astype(np.float32)


def _footprint(depth: np.ndarray, fx: float, fy: float,
               u: Optional[np.ndarray] = None,
               v: Optional[np.ndarray] = None) -> np.ndarray:
    """بصمة البكسل بالأمتار: عرض السطح الذي يغطّيه بكسل واحد على تلك المسافة."""
    H, W = depth.shape
    H_, W_ = H, W
    du = 1.0 / max(W_ - 1, 1) if u is None else float(np.median(np.abs(np.diff(u))))
    dv = 1.0 / max(H_ - 1, 1) if v is None else float(np.median(np.abs(np.diff(v))))
    fp_x = depth * du / max(fx, 1e-6)
    fp_y = depth * dv / max(fy, 1e-6)
    return np.maximum(fp_x, fp_y)


def depth_to_mesh(depth: np.ndarray,
                  valid: np.ndarray,
                  rgb: np.ndarray,
                  normals: Optional[np.ndarray] = None,
                  fx: float = 0.78,
                  fy: float = 0.78,
                  rho: float = 4.0,
                  rel_jump: float = 0.035,
                  erode: int = 1,
                  stride: int = 1,
                  u: Optional[np.ndarray] = None,
                  v: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """يحوّل خريطة عمق مترية إلى (verts, colors, normals, faces) في فضاء الكاميرا.

    ``rho``       : سماحية انقطاع العمق كمضاعف لبصمة البكسل (5 كما في الورقة).
    ``rel_jump``  : قاعدة النسبة لإزالة flying pixels (3.5%).
    ``stride``    : تباعد أخذ العيّنات على الشبكة (1 = كل بكسل).
    """
    d = np.asarray(depth, np.float32)
    m = np.asarray(valid, bool).copy()
    if erode > 0:
        k = np.ones((3, 3), np.uint8)
        m = cv2.erode(m.astype(np.uint8), k, iterations=int(erode)).astype(bool)
    uu = None if u is None else np.asarray(u, np.float32)
    vv = None if v is None else np.asarray(v, np.float32)
    if stride > 1:
        d = d[::stride, ::stride]
        m = m[::stride, ::stride]
        rgb = rgb[::stride, ::stride]
        if normals is not None:
            normals = normals[::stride, ::stride]
        if uu is not None:
            uu = uu[::stride]
        if vv is not None:
            vv = vv[::stride]

    H, W = d.shape
    P = _cam_points(d, fx, fy, uu, vv)
    fp = _footprint(d, fx, fy, uu, vv)

    idx = np.arange(H * W, dtype=np.int64).reshape(H, W)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    e = idx[1:, :-1].ravel()

    z = P[..., 2]
    z00, z01 = z[:-1, :-1], z[:-1, 1:]
    z11, z10 = z[1:, 1:], z[1:, :-1]
    # الحدّ المسموح لكل حرف: ρ × بصمة البكسل الأقرب
    lim01 = rho * np.maximum(fp[:-1, :-1], fp[:-1, 1:])
    lim12 = rho * np.maximum(fp[:-1, 1:], fp[1:, 1:])
    lim23 = rho * np.maximum(fp[1:, 1:], fp[1:, :-1])
    lim30 = rho * np.maximum(fp[1:, :-1], fp[:-1, :-1])
    d01 = np.abs(z01 - z00)
    d12 = np.abs(z11 - z01)
    d23 = np.abs(z10 - z11)
    d30 = np.abs(z00 - z10)
    smooth = (d01 < lim01) & (d12 < lim12) & (d23 < lim23) & (d30 < lim30)

    # قاعدة نسبية إضافية ضد flying pixels: القفزة تُقاس مقابل عمق السطح الأقرب
    near = np.maximum(np.minimum(np.abs(z00), np.abs(z11)), 0.05)
    rel_ok = np.maximum(np.maximum(d01, d12), np.maximum(d23, d30)) < rel_jump * near
    ok = (m[:-1, :-1] & m[:-1, 1:] & m[1:, 1:] & m[1:, :-1]) & smooth & rel_ok
    ok = ok.ravel()

    F = np.concatenate([np.stack([a, b, c], 1)[ok],
                        np.stack([a, c, e], 1)[ok]], axis=0)
    if len(F) == 0:
        return {"verts": np.zeros((0, 3), np.float32), "colors": np.zeros((0, 3), np.uint8),
                "normals": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int64),
                "verts_all": 0}

    V = P.reshape(-1, 3).astype(np.float32)
    C = np.asarray(rgb, np.uint8).reshape(-1, 3)
    Ngeo = normals_from_points(P, m)          # دائماً من الهندسة: أوضح وأدقّ
    N = Ngeo.reshape(-1, 3)
    if normals is not None:
        # نُبقي نواظم النموذج فقط للخلايا التي فشلت الهندسة فيها
        Nm = np.asarray(normals, np.float32).reshape(-1, 3)
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        weak = (ln[:, 0] < 0.5)
        if weak.any():
            nn = np.linalg.norm(Nm, axis=1, keepdims=True)
            N[weak] = np.where(nn[weak] > 1e-6, Nm[weak] / np.maximum(nn[weak], 1e-6), 0.0)

    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(int(used.sum()))
    return {"verts": V[used], "colors": C[used], "normals": N[used],
            "faces": remap[F], "verts_all": int(len(V))}


# --------------------------------------------------------------------------- #
#  تحويل إلى العالم + حزم
# --------------------------------------------------------------------------- #
def transform_mesh(mesh: Dict[str, np.ndarray], R: np.ndarray, C: np.ndarray,
                   G: Optional[np.ndarray] = None, scale: float = 1.0) -> Dict[str, np.ndarray]:
    """كاميرا ← عالم، ثم (اختياري) مصفوفة الجلسة G والمقياس — نفس مسار النقاط."""
    V = np.asarray(mesh["verts"], np.float64)
    N = np.asarray(mesh["normals"], np.float64)
    R = np.asarray(R, np.float64)
    C = np.asarray(C, np.float64).reshape(3)
    Vw = V @ R.T + C[None, :]
    Nw = N @ R.T
    if G is not None:
        G = np.asarray(G, np.float64)
        Vw = Vw @ G.T
        Nw = Nw @ G.T
    Vw = Vw * float(scale)
    return {"verts": Vw.astype(np.float32), "colors": mesh["colors"],
            "normals": Nw.astype(np.float32), "faces": mesh["faces"]}


def simplify(mesh: Dict[str, np.ndarray], max_verts: int = 60000) -> Dict[str, np.ndarray]:
    """تقليل المثلّثات بأخذ كل k مثلّث (بلا حساب) — يحفظ الشكل ويخفض حجم الملف."""
    F = mesh["faces"]
    nv = len(mesh["verts"])
    if nv <= max_verts:
        return mesh
    keep_faces = max(1, len(F) // int(np.ceil(nv / float(max_verts))) )
    step = max(1, len(F) // keep_faces)
    F2 = F[::step]
    used = np.zeros(nv, bool)
    used[F2.ravel()] = True
    remap = -np.ones(nv, np.int64)
    remap[used] = np.arange(int(used.sum()))
    return {"verts": mesh["verts"][used], "colors": mesh["colors"][used],
            "normals": mesh["normals"][used], "faces": remap[F2],
            "verts_all": mesh.get("verts_all", nv)}


def pack_mesh(mesh: Dict[str, np.ndarray]) -> Dict:
    """حزمة ثنائية: int16 مم + RGB + int8 نواظم + uint16/uint32 مثلّثات."""
    V = np.asarray(mesh["verts"], np.float32)
    if len(V) == 0:
        return {}
    C = np.asarray(mesh["colors"], np.uint8)
    N = np.asarray(mesh["normals"], np.float32)
    F = np.asarray(mesh["faces"], np.int64)
    # ---- تنظيف السطح: بقع سوداء = رؤوس بلا لون + مثلّثات مشدودة ----------
    pruned = 0
    if len(F):
        inten = C.astype(np.int32).sum(1)
        dark = inten < 12
        if dark.any() and (~dark).sum() > 8:
            med_c = np.median(C[~dark], axis=0).astype(np.uint8)
            C = C.copy()
            C[dark] = med_c                      # لا بقع سوداء في المشهد
        e = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
        e = np.maximum(e, np.linalg.norm(V[F[:, 1]] - V[F[:, 2]], axis=1))
        e = np.maximum(e, np.linalg.norm(V[F[:, 2]] - V[F[:, 0]], axis=1))
        med = float(np.median(e)) if len(e) else 0.02
        stretched = e > max(0.12, 6.0 * med)
        f_dark = dark[F].any(1)
        keep = ~(stretched | f_dark)
        if keep.sum() >= 0.5 * len(F) and (~keep).any():
            pruned = int((~keep).sum())
            F = F[keep]
    origin = np.median(V, axis=0).astype(np.float32)
    q = np.clip(np.round((V - origin[None, :]) * 1000.0), -32000, 32000).astype(np.int16)
    nn = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(nn > 1e-6, N / np.maximum(nn, 1e-6), np.array([0, 1, 0], np.float32))
    n8 = np.clip(np.round(N * 127.0), -127, 127).astype(np.int8)
    nv = len(q)
    idx_dtype = np.uint16 if nv < 65535 else np.uint32
    idx = F.ravel().astype(idx_dtype)
    head = bytearray()
    head += origin.astype(np.float32).tobytes()
    head += np.array([nv, len(F)], np.uint32).tobytes()
    head += np.array([1 if idx_dtype is np.uint16 else 2], np.uint8).tobytes()
    head += b"\x00\x00\x00"
    buf = bytes(head) + q.tobytes() + C.tobytes() + n8.tobytes() + idx.tobytes()
    return {"nv": int(nv), "nf": int(len(F)), "b64": base64.b64encode(buf).decode("ascii"),
            "origin": [float(v) for v in origin], "idx16": bool(idx_dtype is np.uint16),
            "pruned": int(pruned)}


def mesh_from_view(geom, stride: int = 1, rho: float = 4.0,
                   max_verts: int = 60000) -> Dict[str, np.ndarray]:
    """من ViewGeometry إلى سطحٍ في فضاء الكاميرا (مع تقليل تلقائي عند الحاجة)."""
    H, W = geom.depth_m.shape
    st = max(1, int(stride))
    # كثافة الشبكة: نختار تباعداً يجعل عدد الرؤوس ≈ max_verts (تفاصيل كافية + ملف أخفّ)
    while (H // st) * (W // st) > max_verts and st < 8:
        st += 1
    return depth_to_mesh(geom.depth_m, geom.valid_mask & (~geom.bridge_mask),
                         geom.img_rgb, geom.normals_cam,
                         fx=float(geom.fx), fy=float(geom.fy),
                         rho=rho, stride=st)


# --------------------------------------------------------------------------- #
#  حزمة العرض المحفوظة في الجلسة (≈1 MB) — يستخدمها المحرّك والتصدير
# --------------------------------------------------------------------------- #
def view_pack(depth: np.ndarray, valid: np.ndarray, img: np.ndarray,
              fx: float, fy: float, R: np.ndarray, C: np.ndarray,
              u: Optional[np.ndarray] = None,
              v: Optional[np.ndarray] = None) -> Dict:
    """يحفظ ما يلزم لبناء السطح: العمق (float16)، القناع، الصورة، الإحداثيات، الوضع."""
    return {
        "depth": np.asarray(depth, np.float32).astype(np.float16),
        "valid": np.asarray(valid, bool),
        "img": np.asarray(img, np.uint8),
        "fx": float(fx), "fy": float(fy),
        "R": np.asarray(R, np.float64).copy(),
        "C": np.asarray(C, np.float64).reshape(3).copy(),
        "u": None if u is None else np.asarray(u, np.float32),
        "v": None if v is None else np.asarray(v, np.float32),
        "area": int(np.asarray(valid).sum()),
    }


def mesh_from_pack(pack: Dict, max_verts: int = 45000, rho: float = 4.0,
                   rel_jump: float = 0.035) -> Dict[str, np.ndarray]:
    dep = np.asarray(pack["depth"], np.float32)
    H, W = dep.shape
    st = 1
    while (H // st) * (W // st) > max_verts and st < 8:
        st += 1
    return depth_to_mesh(dep, pack["valid"], pack["img"], None,
                         fx=float(pack["fx"]), fy=float(pack["fy"]),
                         rho=rho, rel_jump=rel_jump, stride=st,
                         u=pack.get("u"), v=pack.get("v"))


# --------------------------------------------------------------------------- #
#  دمج عروض متعدّدة: TSDF (KinectFusion) + Marching Cubes
# --------------------------------------------------------------------------- #
def _pack_points_world(pack: Dict, G: np.ndarray, scale: float, step: int = 7) -> np.ndarray:
    dep = np.asarray(pack["depth"], np.float32)[::step, ::step]
    val = np.asarray(pack["valid"], bool)[::step, ::step]
    u = pack.get("u")
    v = pack.get("v")
    P = _cam_points(dep, float(pack["fx"]), float(pack["fy"]),
                    None if u is None else np.asarray(u)[::step],
                    None if v is None else np.asarray(v)[::step])
    pts = P[val]
    R = np.asarray(pack["R"], np.float64)
    C = np.asarray(pack["C"], np.float64).reshape(3)
    W = pts.astype(np.float64) @ R.T + C[None, :]
    W = (np.asarray(G, np.float64) @ W.T).T * float(scale)
    return W


def _proj_to_pack(Pw: np.ndarray, pack: Dict, G: np.ndarray, scale: float):
    """نقاط عالم → (عمق متوقّع، فهرس العمود، فهرس الصف، صلاحية) داخل هذا العرض."""
    R = np.asarray(pack["R"], np.float64)
    C = np.asarray(pack["C"], np.float64).reshape(3)
    G = np.asarray(G, np.float64)
    A = (Pw / float(scale)) @ np.linalg.inv(G).T - C[None, :]
    Vc = A @ R                                   # كاميرا: x يمين، y أعلى، z خلفي
    d = -Vc[:, 2]
    fx, fy = float(pack["fx"]), float(pack["fy"])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (Vc[:, 0] * fx) / np.maximum(d, 1e-6)
        v = (-Vc[:, 1] * fy) / np.maximum(d, 1e-6)
    uu = pack.get("u")
    vv = pack.get("v")
    dep = pack["depth"]
    H, W = dep.shape
    if uu is None:
        ci = np.round((u + 0.5) * W - 0.5)
    else:
        ci = np.searchsorted(np.asarray(uu, np.float32), u)
    if vv is None:
        ri = np.round((v + 0.5) * H - 0.5)
    else:
        ri = np.searchsorted(np.asarray(vv, np.float32), v)
    ci = np.clip(ci, 0, W - 1).astype(np.int64)
    ri = np.clip(ri, 0, H - 1).astype(np.int64)
    ok = (d > 0.05) & (d < 60.0)
    if uu is not None:
        ok &= (u >= float(uu[0])) & (u <= float(uu[-1]))
    else:
        ok &= (np.abs(u) < 0.5)
    if vv is not None:
        ok &= (v >= float(vv[0])) & (v <= float(vv[-1]))
    else:
        ok &= (np.abs(v) < 0.5)
    dz = np.asarray(dep, np.float32)[ri, ci]
    ok &= np.asarray(pack["valid"], bool)[ri, ci] & (dz > 0.05)
    return d, ci, ri, dz, ok


def tsdf_fuse(packs, G, scale: float, vox: float = 0.028, trunc: float = 0.09,
              max_voxels: int = 3_000_000, color_packs: Optional[list] = None) -> Optional[Dict]:
    """دمج عدة عروض في حجم TSDF ثم استخراج سطح واحد بـ Marching Cubes.

    هذا هو أسلوب KinectFusion: كل عرض يصوّت بمسافة موقّعة، والمتوسط يزيل
    الضجيج تلقائياً — بشرط أن تكون الأوضاع متّسقة (وهو ما يمنحه المحرّك).
    """
    from skimage import measure as _measure

    packs = [p for p in packs if p and p.get("depth") is not None]
    if len(packs) < 2:
        return None
    pts = np.vstack([_pack_points_world(p, G, scale) for p in packs])
    if len(pts) < 500:
        return None
    lo = np.percentile(pts, 1, axis=0) - 0.25
    hi = np.percentile(pts, 99, axis=0) + 0.25
    dims = ((hi - lo) / vox).astype(int) + 1
    while int(np.prod(dims)) > max_voxels:
        vox *= 1.25
        dims = ((hi - lo) / vox).astype(int) + 1
    nx, ny, nz = [int(v) for v in dims]
    if min(nx, ny, nz) < 4:
        return None
    xs = lo[0] + (np.arange(nx) + 0.5) * vox
    ys = lo[1] + (np.arange(ny) + 0.5) * vox
    zs = lo[2] + (np.arange(nz) + 0.5) * vox
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    Vw = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)

    tsdf = np.zeros(len(Vw), np.float32)
    wsum = np.zeros(len(Vw), np.float32)
    Csum = np.zeros((len(Vw), 3), np.float32)
    cw = np.zeros(len(Vw), np.float32)
    dep_all = np.stack([np.asarray(p["depth"], np.float32) for p in packs])
    rgb_all = np.stack([np.asarray(p["img"], np.uint8) for p in packs])

    for vi, p in enumerate(packs):
        d, ci, ri, dz, ok = _proj_to_pack(Vw, p, G, scale)
        sdf = dz - d                                  # موجب = أمام السطح
        m = ok & (sdf > -trunc) & (sdf < trunc)
        if not m.any():
            continue
        w = (1.0 - np.abs(sdf[m]) / trunc).astype(np.float32)
        tsdf[m] = (tsdf[m] * wsum[m] + (sdf[m] / trunc) * w) / (wsum[m] + w)
        wsum[m] += w
        cols = rgb_all[vi][ri[m], ci[m]].astype(np.float32)
        Csum[m] = (Csum[m] * cw[m, None] + cols * w[:, None]) / (cw[m] + w)[:, None]
        cw[m] += w
    if float(wsum.max()) <= 0:
        return None

    vol = np.where(wsum > 0, tsdf, 1.0).reshape(nx, ny, nz).astype(np.float32)
    try:
        verts, faces, normals, _ = _measure.marching_cubes(vol, level=0.0, spacing=(vox, vox, vox))
    except Exception:
        return None
    if len(verts) == 0:
        return None
    Vw2 = np.stack([lo[0] + verts[:, 0], lo[1] + verts[:, 1], lo[2] + verts[:, 2]], axis=1)
    # ألوان القمم: من أفضل عرض يراها (أصغر فرق عمق)
    colors = np.zeros((len(Vw2), 3), np.float32)
    best = np.full(len(Vw2), 1e9, np.float32)
    filled = np.zeros(len(Vw2), bool)
    for vi, p in enumerate(packs):
        d, ci, ri, dz, ok = _proj_to_pack(Vw2, p, G, scale)
        err = np.abs(dz - d)
        ok = ok & (err < 0.30)
        sel = ok & (err < best)
        if not sel.any():
            continue
        colors[sel] = rgb_all[vi][ri[sel], ci[sel]].astype(np.float32)
        best[sel] = err[sel]
        filled[sel] = True
    if filled.any():
        colors[~filled] = np.median(colors[filled], axis=0)
    return {"verts": Vw2.astype(np.float32), "colors": np.clip(colors, 0, 255).astype(np.uint8),
            "normals": np.asarray(normals, np.float32), "faces": np.asarray(faces, np.int64),
            "vox": vox, "views": len(packs)}
