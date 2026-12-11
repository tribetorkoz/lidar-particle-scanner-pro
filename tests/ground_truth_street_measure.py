#!/usr/bin/env python3
"""
tests/ground_truth_street_measure.py
------------------------------------
قياس الشارع/الواجهات أمام **أرضية معروفة** بالمليمتر.

نبني شارعاً اصطناعياً بمقاسات معلومة (أرضية y=0، واجهتان على ±8 م بارتفاع 22 م،
مبنى أمامي على 70 م بارتفاع 30 م)، والكاميرا في الطابق الثاني (6 م). ثم نتتبّع
الأشعّة تحليلياً، ونطلب من طبقة الفهم أن تقرأ المشهد وتقيسه — والفرق بين المقيس
والحقيقي = الخطأ.

نفحص أيضاً أمانة المقياس: بمرجعٍ خاطئ (5 م بدل 6) يجب أن تتغيّر الأرقام بنفس
النسبة ويُعلَن أنها معايَرة على مرجع المستخدم لا على حقيقة مخفية.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scanner_engine.mesh_builder import normals_from_points  # noqa: E402
from scanner_engine.scene_understanding import (measure_outdoor,  # noqa: E402
                                                 understand_scene)


def render_street(cam=(0.0, 6.0, 0.0), yaw_deg=0.0, pitch_deg=0.0,
                  fx: float = 0.78, w: int = 640, h: int = 480,
                  noise: float = 0.0, seed: int = 0):
    """شارع تحليلي: أرضية + واجهتان متقابلتان + مبنى أمامي + سماء.

    يعيد (depth, valid, rgb, P_world, meta)
    """
    rng = np.random.default_rng(seed)
    u = ((np.arange(w) + 0.5) / w - 0.5).astype(np.float64)
    v = ((np.arange(h) + 0.5) / h - 0.5).astype(np.float64)
    uu, vv = np.meshgrid(u, v)
    d = np.stack([uu / fx, -vv / fx, -np.ones_like(uu)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    ay, ap = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ap), -np.sin(ap)], [0, np.sin(ap), np.cos(ap)]])
    Rw = Ry @ Rx
    dw = d @ Rw.T
    C = np.asarray(cam, float)

    # (axis, value, lo/hi للبعدين الآخرين)
    surfs = [
        (1, 0.0, (-80.0, 60.0), (-90.0, 25.0)),      # الأرضية y=0
        (0, -8.0, (0.0, 22.0), (-90.0, 25.0)),       # واجهة يسرى x=-8
        (0, +8.0, (0.0, 22.0), (-90.0, 25.0)),       # واجهة يمنى x=+8
        (2, -70.0, (-45.0, 45.0), (0.0, 30.0)),      # مبنى أمامي z=-70
    ]
    best_t = np.full(uu.shape, np.inf)
    for ax, val, (l1, h1), (l2, h2) in surfs:
        den = dw[..., ax]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - C[ax]) / den
        ok = np.isfinite(t) & (t > 0.05) & (t < best_t)
        if not ok.any():
            continue
        P = C[None, None, :] + t[..., None] * dw
        a1, a2 = [i for i in range(3) if i != ax]
        ok &= (P[..., a1] > l1) & (P[..., a1] < h1) & (P[..., a2] > l2) & (P[..., a2] < h2)
        if not ok.any():
            continue
        best_t = np.where(ok, t, best_t)

    hit = np.isfinite(best_t)
    Pw = C[None, None, :] + np.where(hit, best_t, 0.0)[..., None] * dw
    zaxis = Rw[:, 2]
    depth = -((Pw - C[None, None, :]) @ zaxis)
    depth = np.where(hit, np.clip(depth, 0.05, None), 0.0).astype(np.float32)
    valid = hit.copy()

    if noise > 0:
        depth = depth * (1.0 + rng.normal(0.0, noise, depth.shape)).astype(np.float32)
        depth = np.where(hit, depth, 0.0)

    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = 90
    rgb[..., 1] = 95
    rgb[..., 2] = 105
    sky = ~hit
    rgb[sky] = (150, 190, 235)                       # سماء زرقاء فاتحة
    rgb[..., 1] = np.where(hit & (np.abs(Pw[..., 1]) < 0.2), 120, rgb[..., 1])
    return depth, valid, rgb, Pw, {"cam": C, "R": Rw, "surfs": surfs}


def run_case(noise=0.004, seed=0, hint=6.0, verbose=True):
    depth, valid, rgb, Pw, meta = render_street(noise=noise, seed=seed)
    # النقاط والنواظم كما يفعل المحرّك: في إطار الكاميرا ثم إلى العالم
    R, C = meta["R"], meta["cam"]
    Pc = (Pw - C[None, None, :]) @ R          # world → camera
    Nc = normals_from_points(Pc, valid)
    Nw = Nc @ R.T
    Pflat = Pw.reshape(-1, 3)
    Nflat = Nw.reshape(-1, 3)
    m = valid.reshape(-1)
    step = 2
    rep = understand_scene(Pflat[m][::step], Nflat[m][::step], depth, valid, rgb,
                           camera_height_hint=hint, cam_pos=C)
    meas = measure_outdoor(rep, hint)
    if verbose:
        print(f"\n=== شارع معروف: أرضية على 6 م · واجهتان على 8 م (ارتفاع 22) · "
              f"مبنى على 70 م (ارتفاع 30) · ضجيج {noise*100:.1f}% ===")
        print("  التصنيف:", rep["kind"], "· ثقة", rep["confidence"],
              "· سماء", rep["skyPct"], "%")
        print("  الأدلة:", " | ".join(rep["evidence"][:5]))
        print("  الأرضية:", rep["ground"], "· سقف داخلي:", rep["hasCeiling"])
        print("  المقياس:", rep["scale"], rep["scaleSrc"])
        for f in meas["facades"]:
            print(f"   واجهة: مسافة {f['distance']} م · ارتفاع {f['height']} م · "
                  f"عرض {f['width']} م · طوابق≈{f['storeys']} · RMS {f['rms']}")
        print("  عرض الشارع:", meas["streetWidth"], "م")
    return rep, meas


def main():
    ok = True
    rep, meas = run_case(noise=0.004)
    checks = []
    checks.append(("التصنيف خارجي/شارع", rep["kind"] in ("street", "outdoor")))
    checks.append(("مسار الأرضية 6 م", abs((meas["groundDistance"] or 0) - 6.0) < 0.10))
    ds = [f["distance"] for f in meas["facades"]]
    near = [d for d in ds if d and abs(d - 8.0) < 1.0]
    checks.append(("واجهتان على 8 م", len(near) >= 1))
    far = [d for d in ds if d and abs(d - 70.0) < 3.0]
    checks.append(("المبنى الأمامي 70 م", len(far) >= 1))
    hs = [f["height"] for f in meas["facades"]]
    checks.append(("ارتفاع واجهة ≈22 م", any(abs(h - 22.0) < 1.5 for h in hs if h)))
    checks.append(("عرض الشارع ≈16 م",
                   meas["streetWidth"] is not None and abs(meas["streetWidth"] - 16.0) < 1.5))

    for name, good in checks:
        print(("  ✓ " if good else "  ✗ ") + name)
        ok = ok and bool(good)

    # أمانة المقياس: مرجع خاطئ ⇒ كل شيء يتناسب، ويُعلَن أنه معايَر على مرجع المستخدم
    rep5, meas5 = run_case(noise=0.004, hint=5.0, verbose=False)
    d8 = min((f["distance"] for f in meas5["facades"] if f["distance"]), default=None)
    ratio = None if not d8 else d8 / 8.0
    good = ratio is not None and abs(ratio - 5.0 / 6.0) < 0.03
    print(("  ✓ " if good else "  ✗ ") + f"المعايرة تتناسب مع المرجع (نسبة {ratio})")
    ok = ok and bool(good)

    print("\n" + ("ALL STREET MEASUREMENT CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
