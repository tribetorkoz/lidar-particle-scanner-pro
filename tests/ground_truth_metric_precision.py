#!/usr/bin/env python3
"""
tests/ground_truth_metric_precision.py
--------------------------------------
قياس دقة **حقيقية** بمقارنة مع أرضية معروفة (ground truth) لا بالحدس.

نبني غرفة اصطناعية بأبعاد معلومة بالمليمتر (مثلاً 6.000 × 4.500 × 3.000 م)،
ونُصوّرها من كاميرا داخلية بزاوية معروفة عبر تتبّع أشعّة تحليلي (بدون أي تعلّم)،
ثم نُضيف ضجيجاً يشبه الواقع (غاوسي نسبي + قمم شاذة + حواف مهتزّة)، ونطلب من
النظام أن يقيس. الفرق بين المقيس والحقيقي = الخطأ بالسنتيمتر.

القاعدة المرجعية للدقة في مسوح المباني الداخلية: خطأ وسيط ≈ 2.4 سم وChamfer
2.6 سم (MDPI 2025, as-built BIM) — نطمح لأفضل من ذلك على بيانات معروفة.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scanner_engine.mesh_builder import (depth_to_mesh, transform_mesh,  # noqa: E402
                                         pack_mesh)
from scanner_engine.room_solver import solve_room, snap_mesh_to_layout  # noqa: E402
from scanner_engine.depth_filter import clean_depth  # noqa: E402


# --------------------------------------------------------------------------- #
#  غرفة تحليلية: تتبّع أشعّة على ستّة مستويات
# --------------------------------------------------------------------------- #
def render_room_depth(W: float, D: float, H: float,
                      cam=(0.0, 0.0, 0.0), yaw_deg: float = 0.0,
                      pitch_deg: float = 0.0, fx: float = 0.78,
                      w: int = 512, h: int = 384,
                      noise: float = 0.0, spikes: float = 0.0,
                      seed: int = 0, boxes=()):
    """يُرجع (depth, valid, uv-grid) لغرفة مستطيلة داخلية بقياس دقيق.

    الغرفة: x ∈ [-W/2, W/2]، y ∈ [0, H]، z ∈ [-D/2, D/2]؛ الكاميرا بالداخل.
    """
    rng = np.random.default_rng(seed)
    u = ((np.arange(w) + 0.5) / w - 0.5).astype(np.float64)
    v = ((np.arange(h) + 0.5) / h - 0.5).astype(np.float64)
    uu, vv = np.meshgrid(u, v)
    # اتجاهات في إطار الكاميرا (x يمين، y أعلى، z للأمام سالب كما في MoGe)
    dx = uu / fx
    dy = -vv / fx
    dz = -np.ones_like(uu)
    d = np.stack([dx, dy, dz], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)

    ay, ap = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ap), -np.sin(ap)], [0, np.sin(ap), np.cos(ap)]])
    Rw = Ry @ Rx
    dw = d @ Rw.T
    C = np.asarray(cam, float)

    x0, x1 = -W / 2, W / 2
    y0, y1 = 0.0, H
    z0, z1 = -D / 2, D / 2
    best_t = np.full(uu.shape, np.inf)
    best_n = np.zeros(uu.shape + (3,))

    planes = [((x0, x1, y0, y1, z0, z1), 0, x0, +1), ((x0, x1, y0, y1, z0, z1), 0, x1, -1),
              ((x0, x1, y0, y1, z0, z1), 1, y0, +1), ((x0, x1, y0, y1, z0, z1), 1, y1, -1),
              ((x0, x1, y0, y1, z0, z1), 2, z0, +1), ((x0, x1, y0, y1, z0, z1), 2, z1, -1)]
    for _, ax, val, sgn in planes:
        denom = dw[..., ax]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - C[ax]) / denom
        ok = np.isfinite(t) & (t > 0.05) & (t < best_t)
        if not ok.any():
            continue
        P = C[None, None, :] + t[..., None] * dw
        # تحقّق أن نقطة التقاطع داخل حدود المستوى
        inside = np.ones(uu.shape, bool)
        for ax2 in (0, 1, 2):
            if ax2 == ax:
                continue
            lo, hi = (x0, x1) if ax2 == 0 else ((y0, y1) if ax2 == 1 else (z0, z1))
            inside &= (P[..., ax2] > lo - 1e-9) & (P[..., ax2] < hi + 1e-9)
        ok &= inside
        if not ok.any():
            continue
        best_t = np.where(ok, t, best_t)
        nrm = np.zeros(3)
        nrm[ax] = sgn
        best_n[ok] = nrm

    # ---- أثاث: صناديق محاذية للمحاور تُحجب الجدران خلفها ----
    for (bx0, by0, bz0, bx1, by1, bz1) in boxes or ():
        lo = np.array([bx0, by0, bz0], float)
        hi = np.array([bx1, by1, bz1], float)
        for ax in range(3):
            for val, sgn in ((lo[ax], +1.0), (hi[ax], -1.0)):
                den = dw[..., ax]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (val - C[ax]) / den
                ok = np.isfinite(t) & (t > 0.05) & (t < best_t)
                if not ok.any():
                    continue
                P = C[None, None, :] + t[..., None] * dw
                inside = np.ones(uu.shape, bool)
                for ax2 in range(3):
                    if ax2 == ax:
                        continue
                    inside &= (P[..., ax2] > lo[ax2] - 1e-9) & (P[..., ax2] < hi[ax2] + 1e-9)
                ok &= inside
                if not ok.any():
                    continue
                best_t = np.where(ok, t, best_t)
                nrm = np.zeros(3)
                nrm[ax] = sgn
                best_n[ok] = nrm

    # نحوّل طول الشعاع (t) إلى **عمق مستوٍ (z-depth)** كما تفعل كاميرا الثقب:
    # P_world = C + t·dw  ⇒  z_cam = −(P_world−C)·R_w[:,2]
    valid = np.isfinite(best_t) & (best_t > 0.05)
    Pw = C[None, None, :] + np.where(valid, best_t, 0.0)[..., None] * dw
    zaxis = Rw[:, 2]
    depth = -((Pw - C[None, None, :]) @ zaxis)
    depth = np.where(valid, np.clip(depth, 0.05, None), 0.0)

    if noise > 0:
        depth = depth * (1.0 + rng.normal(0.0, noise, depth.shape))
    if spikes > 0:
        m = rng.random(depth.shape) < spikes
        depth[m] = depth[m] * (1.0 + rng.normal(0.0, 0.08, int(m.sum())))
    depth = np.clip(depth, 0.05, None).astype(np.float32)
    return depth, valid, (u, v), Rw, C


# --------------------------------------------------------------------------- #
#  التشغيل
# --------------------------------------------------------------------------- #
def run_case(W=6.0, D=4.5, H=3.0, noise=0.006, spikes=0.004, seed=0, boxes=(),
             views=(0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0),
             cam=None, verbose=True):
    """يُحاكي مسحاً: 4 عروض بدوران 90° من نفس الموضع (كما يفعل المستخدم بالهاتف)."""
    fx = 0.78
    if cam is None:                      # كاميرا في وسط الغرفة (كما يمسح المستخدم)
        cam = (0.12 * W, 1.55, 0.10 * D)
    pooled_raw, pooled_cl = [], []
    for i, yaw in enumerate(views):
        depth, valid, (u, v), Rw, Cw = render_room_depth(
            W, D, H, cam=cam, yaw_deg=yaw, pitch_deg=-4.0, fx=fx, w=512, h=384,
            noise=noise, spikes=spikes, seed=seed * 17 + i, boxes=boxes)
        rgb = np.zeros(depth.shape + (3,), np.uint8)
        rgb[..., 0] = np.clip(255 * depth / max(float(depth.max()), 1e-6), 0, 255).astype(np.uint8)

        m_raw = depth_to_mesh(depth, valid, rgb, None, fx=fx, fy=fx, rho=4.0, rel_jump=0.035)
        w_raw = transform_mesh(m_raw, Rw, Cw)
        pooled_raw.append(w_raw)

        dep2, val2 = clean_depth(depth, valid, rgb, rel_thr=0.05, median_win=5, bilateral=True)
        m_cl = depth_to_mesh(dep2, val2, rgb, None, fx=fx, fy=fx, rho=4.0, rel_jump=0.035)
        pooled_cl.append(transform_mesh(m_cl, Rw, Cw))

    def _pool(meshes, step=3):
        V = np.vstack([m["verts"][::step] for m in meshes])
        N = np.vstack([m["normals"][::step] for m in meshes])
        return V, N

    out = {}
    V, N = _pool(pooled_raw)
    out["raw"] = solve_room(V, N)

    V, N = _pool(pooled_cl)
    out["clean"] = solve_room(V, N)

    if out["clean"].get("ok"):
        sn, info = snap_mesh_to_layout({"verts": V, "normals": N}, out["clean"], tol=0.03)
        out["snap"] = solve_room(sn["verts"], sn["normals"])
        out["snapInfo"] = info
        out["snapMesh"] = sn
        out["cleanV"] = V

    if verbose:
        extra = f" · {len(boxes)} جسم" if boxes else ""
        print(f"\n=== غرفة معروفة: {W:.3f} × {D:.3f} × {H:.3f} م "
              f"(ضجيج {noise*100:.1f}% · شواذ {spikes*100:.1f}%){extra} ===")
        for k in ("raw", "clean", "snap"):
            r = out.get(k)
            if not r or not r.get("ok"):
                print(f"  {k:6s}: فشل — {r.get('reason') if r else '—'}")
                continue
            w = r["width"] if r["width"] is not None else float('nan')
            d = r["depth"] if r["depth"] is not None else float('nan')
            ew, ed, eh = (w - W) * 100, (d - D) * 100, (r["height"] - H) * 100
            rms_txt = "—" if r["rms"] is None else f"{r['rms']*100:.2f} سم"
            print(f"  {k:6s}: {w:.3f}×{d:.3f}×{r['height']:.3f} م · "
                  f"خطأ {ew:+.2f}/{ed:+.2f}/{eh:+.2f} سم · RMS {rms_txt} · "
                  f"تقدير {r['score']['grade']} · {r['score']['label']}"
                  f"{'' if r.get('closed') else ' · غير مغلقة'}")
    return out


def main():
    ok = True
    cases = [
        dict(W=6.0, D=4.5, H=3.0, noise=0.004, spikes=0.002, seed=0),
        dict(W=4.2, D=3.4, H=2.7, noise=0.010, spikes=0.010, seed=1),
        dict(W=8.0, D=5.5, H=3.4, noise=0.006, spikes=0.005, seed=2),
        # أثاث: طاولة في الوسط + خزانة ملتصقة بجدار — يجب ألّا تُغيّر أبعاد الغرفة
        dict(W=6.0, D=4.5, H=3.0, noise=0.006, spikes=0.004, seed=3,
             boxes=[(-0.6, 0.0, -0.5, 0.6, 0.75, 0.3),      # طاولة 1.2×0.8×0.75
                    (2.0, 0.0, 1.2, 2.6, 2.05, 2.25)]),     # خزانة على الجدار
    ]
    for i, c in enumerate(cases):
        r = run_case(**c)
        best = r.get("snap") or r.get("clean") or r.get("raw") or {}
        if not best.get("ok"):
            print(f"  ✗ حالة {i+1}: فشل الحل")
            ok = False
            continue
        ew = abs(best["width"] - c["W"]) * 100
        ed = abs(best["depth"] - c["D"]) * 100
        eh = abs(best["height"] - c["H"]) * 100
        worst = max(ew, ed, eh)
        print(f"  → حالة {i+1}: أسوأ خطأ {worst:.2f} سم")
        if worst > 2.0:
            print(f"  ✗ حالة {i+1}: تجاوز 2 سم")
            ok = False
    print("\n" + ("ALL METRIC PRECISION CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
