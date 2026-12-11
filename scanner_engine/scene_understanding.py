#!/usr/bin/env python3
"""
scanner_engine/scene_understanding.py
-------------------------------------
«يفهم قبل أن يسحب»: قراءة المشهد وتصنيفه ثم قياسه بالنموذج المناسب.

لماذا؟
------
المسح الداخلي يفترض: أرضية قريبة (≈1.5 م تحت الكاميرا) + سقف + أربعة جدران.
لكن حين تُصوّر **الشارع والمباني من النافذة** تنهار هذه الفرضيات: الأرض على
بضع أمتار أو عشرات، والسماء ليست سطحاً، والمباني واجهات رأسية بعيدة. لو
طبّقنا حلّال الغرفة هنا لأعطى هراءً «مقنعاً» — وهذا بالضبط ما نرفضه.

فالترتيب الصحيح: **فهم ⇒ تصنيف ⇒ نموذج قياس ⇒ رقم + ثقة**.

المكوّنات (كلها هندسية، بلا تعلّم، وقابلة للتحقق بأرضية معروفة):
  1. `sky_mask`        — فصل السماء (ليست جسماً): عمق أقصى + انعدام بنية + سطوع.
  2. `fit_plane_along` — تركيب مستوى متين (وسيط + قصّ) في اتجاه الجاذبية.
  3. `facade_families` — عناقيد اتجاهات النواظم الأفقية ⇒ عائلات واجهات
                         (جداران متقابلان في شارع، أو واجهة أمامية).
  4. `facades`         — لكل عائلة: قمم الإزاحة ⇒ مباني منفصلة بمسافاتها
                         وارتفاعها واتساعها وتغطيتها.
  5. `understand_scene`— يجمعها ويعيد تصنيفاً (indoor / outdoor / street)
                         مع الأدلة، ومقياساً معيّراً إن توفّر مرجع.
  6. `measure_outdoor` — المسافات والارتفاعات بالمتر بعد المعايرة.

المعايرة (مفتاح الصدق):
  * داخل النافذة لا يُعرف ارتفاع الكاميرا عن الشارع إلا من المستخدم (الطابق).
    `scale = H_true / h_measured`. وإن غاب المرجع نُعيد الأرقام بوحدة المشهد
    ونُعلن «غير معايَر» — لا نُخمّن أمتاراً.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

UP = np.array([0.0, 1.0, 0.0])


def _unit(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-12)


# --------------------------------------------------------------------------- #
#  1) السماء
# --------------------------------------------------------------------------- #
def sky_mask(depth: np.ndarray, valid: np.ndarray,
             rgb: Optional[np.ndarray] = None) -> np.ndarray:
    """السماء: ليست جسماً — لا نقيس عليها ولا نبني عليها هندسة.

    ثلاث أدلّة متكاملة (لا يكفي أحدها):
      أ) **بلا عمق صالح** في النصف الأعلى (كثير من النماذج لا تُعطي عمقاً للسماء).
      ب) **أبعد 3%** من العمق + سطح مستوٍ (تدرّج ≈ 0 بعد وسيط 5×5) + سطوع عالٍ.
      ج) اللون الأزرق/الفاتح كتأكيد إضافي حين تتوفّر الصورة.

    التمييز عن «مبنى بعيد مسطّح»: السطوع (سماؤنا 183 مقابل مبنى 95) والفارق
    الأزرق (B−R) — لأن مبنى بعيداً بنفس المسافة ليس سماءً.
    """
    d = np.asarray(depth, np.float32)
    m = np.asarray(valid, bool) & np.isfinite(d) & (d > 0)
    out = np.zeros(d.shape, bool)
    if int(m.sum()) < 100:
        return out
    import cv2
    h, w = d.shape
    upper = np.zeros_like(m)
    upper[: int(h * 0.80), :] = True

    # (أ) لا عمق ⇒ سماء (إن كانت مساحة معتبرة)
    inv = (~m) & upper
    frac_inv = float(inv.sum()) / max(1.0, float(upper.sum()))
    if frac_inv > 0.03:
        out |= inv

    # (ب) الأبعد + مسطّح
    far = float(np.percentile(d[m], 97.0))
    band = m & (d >= far)
    med = float(np.median(d[m]))
    d_s = cv2.medianBlur(np.where(m, d, med).astype(np.float32), 5)
    gx = np.abs(np.gradient(d_s, axis=1))
    gy = np.abs(np.gradient(d_s, axis=0))
    flat = (gx + gy) <= max(1e-4, 0.008 * med)
    cand = band & flat & upper
    if rgb is not None and cand.any():
        R = np.asarray(rgb, np.float32)[..., 0]
        G = np.asarray(rgb, np.float32)[..., 1]
        B = np.asarray(rgb, np.float32)[..., 2]
        lum = 0.299 * R + 0.587 * G + 0.114 * B
        bright = lum > 140.0
        bluish = (B - R) > 20.0
        lum_ref = float(np.median(lum[m]))
        cand = cand & ((bright | bluish) if lum_ref < 130.0 else np.ones_like(cand))
    out |= cand

    # تنقية: إبقاء المكوّنات المتصلة المعتبرة (≥ 1.5% من الصورة)
    try:
        from scipy.ndimage import binary_closing, label
        out = binary_closing(out, np.ones((5, 5)))
        lab, n = label(out)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            keep = np.zeros_like(out)
            min_sz = int(0.015 * h * w)
            for k in range(1, n + 1):
                if sizes[k] >= min_sz:
                    keep |= (lab == k)
            out = keep if keep.any() else out
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- #
#  2) مستوى متين في اتجاه
# --------------------------------------------------------------------------- #
def fit_plane_along(P: np.ndarray, axis: np.ndarray, iters: int = 5,
                    keep: float = 0.85) -> Dict:
    """إزاحة مستوى عمودية على `axis` (وسيط + قصّ) مع RMS ونسبة داخليين."""
    a = _unit(np.asarray(axis, np.float64))
    d = np.asarray(P, np.float64) @ a
    if len(d) == 0:
        return {"offset": None, "rms": None, "inliers": 0, "n": 0, "inlierPct": 0.0}
    sel = np.ones(len(d), bool)
    for _ in range(max(1, iters)):
        if int(sel.sum()) < 12:
            break
        off = float(np.median(d[sel]))
        res = np.abs(d - off)
        thr = float(np.quantile(res[sel], keep))
        sel = res <= max(thr, 1e-4)
    off = float(np.median(d[sel])) if sel.any() else float(np.median(d))
    res = d - off
    rms = float(np.sqrt(np.mean(np.square(res[sel])))) if sel.any() else None
    return {"offset": off, "rms": rms, "inliers": int(sel.sum()), "n": int(len(d)),
            "inlierPct": round(100.0 * float(sel.sum()) / max(1, len(d)), 1)}


# --------------------------------------------------------------------------- #
#  3-4) الواجهات
# --------------------------------------------------------------------------- #
def _peaks(vals: np.ndarray, bin_w: float, min_frac: float = 0.06,
           min_sep: float = 0.8) -> List[Dict]:
    if len(vals) < 40:
        return []
    lo, hi = float(np.percentile(vals, 0.2)), float(np.percentile(vals, 99.8))
    if hi - lo < bin_w:
        # كل النقاط في مستوى واحد (واجهة مسطّحة تماماً) ⇒ قمة واحدة لا صفر
        return [{"pos": float(np.median(vals)), "mass": float(len(vals))}]
    nb = max(8, int(round((hi - lo) / bin_w)))
    hist, edges = np.histogram(vals, bins=nb, range=(lo, hi))
    hp = np.concatenate([[hist[0]], hist, [hist[-1]]]).astype(np.float64)
    thr = float(hp.max()) * min_frac
    out = []
    for i in range(1, len(hp) - 1):
        if hp[i] >= thr and hp[i] >= hp[i - 1] and hp[i] >= hp[i + 1]:
            pos = 0.5 * (edges[i - 1] + edges[i])
            out.append({"pos": float(pos), "mass": float(hp[i])})
    out.sort(key=lambda d: -d["mass"])
    kept: List[Dict] = []
    for pk in out:
        if all(abs(pk["pos"] - k["pos"]) >= min_sep for k in kept):
            kept.append(pk)
    kept.sort(key=lambda d: d["pos"])
    return kept


def facade_families(N: np.ndarray, mask: np.ndarray, step_deg: float = 3.0,
                    tol_deg: float = 12.0, min_share: float = 0.05) -> List[Dict]:
    """عائلات اتجاهات الواجهات: قمم محليّة في زاوية الناظم الأفقي (mod 180°).

    القمم تُختار محليّاً (لا بعتبة نسبة من الأقوى) كي لا تُهمَل واجهة بعيدة
    أصغر مساحةً من واجهة قريبة — وهذا خطأ كلّفنا «مبنى مفقوداً» في اختبار
    الأرضية المعروفة.
    """
    if int(mask.sum()) < 200:
        return []
    nx, nz = N[:, 0], N[:, 2]
    ang_all = np.degrees(np.arctan2(nx, nz)) % 180.0
    ang = ang_all[mask]
    nb = int(round(180 / step_deg))
    hist, edges = np.histogram(ang, bins=nb, range=(0, 180))
    if hist.max() <= 0:
        return []
    # تنعيم دائري ثم قمم محليّة
    ker = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    pad = np.concatenate([hist[-2:], hist, hist[:2]]).astype(np.float64)
    sm = np.convolve(pad, ker / ker.sum(), mode="same")[2:-2]
    thr = sm.max() * 0.10
    fams = []
    for i in range(nb):
        left, right = sm[(i - 1) % nb], sm[(i + 1) % nb]
        if sm[i] >= thr and sm[i] >= left and sm[i] >= right:
            fams.append({"angle": float(0.5 * (edges[i] + edges[i + 1])), "mass": int(hist[i])})
    fams.sort(key=lambda d: -d["mass"])
    kept: List[Dict] = []
    for f in fams:
        if all(min(abs(f["angle"] - k["angle"]), 180 - abs(f["angle"] - k["angle"])) >= tol_deg
               for k in kept):
            kept.append(f)
    tot = float(mask.sum())
    for f in kept:
        sel = mask & (np.abs(((ang_all - f["angle"] + 90) % 180) - 90) <= tol_deg)
        f["share"] = float(sel.sum()) / tot
        a0 = np.array([np.sin(np.radians(f["angle"])), 0.0,
                       np.cos(np.radians(f["angle"]))])
        # **تشديد المحور**: متوسط نواظم العائلة (بعد توحيد الإشارة) — خانة
        # الهيستوغرام وحدها تُزيح المحور نصف خانة (1.5° هنا) فتُشوّه المسافة.
        if int(sel.sum()) > 50:
            nv = N[sel][:, [0, 2]].astype(np.float64)
            nv = nv / np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
            flip = (nv @ np.array([a0[0], a0[2]])) < 0
            nv[flip] *= -1.0
            m_dir = np.median(nv, axis=0)
            if np.linalg.norm(m_dir) > 1e-6:
                m_dir = m_dir / np.linalg.norm(m_dir)
                a0 = np.array([m_dir[0], 0.0, m_dir[1]])
                f["angle"] = float(np.degrees(np.arctan2(a0[0], a0[2])) % 180.0)
        f["dir"] = a0
        f["tangent"] = np.array([a0[2], 0.0, -a0[0]])
    kept = [f for f in kept if f["share"] >= min_share][:3]
    return kept


def facades(P: np.ndarray, N: np.ndarray, mask: np.ndarray, up_dir: np.ndarray,
            ground_y: float, families: Sequence[Dict],
            bin_w: float = 0.5, min_pts: int = 400,
            min_height: float = 2.0,
            cam_pos: Optional[Sequence[float]] = None) -> List[Dict]:
    """لكل عائلة اتجاه: قمم الإزاحة **على محور العائلة** ⇒ واجهات منفصلة.

    نستعمل محور العائلة (لا ناظم كل نقطة) لأن الجدارين المتقابلين في شارع
    لهما الناظم نفسه بمودولو 180°، لكنهما على جانبين متعاكسين — وعلى المحور
    نفسه يظهران قمتين (‎-8 و‎+8) وهذا ما يعطينا عرض الشارع.
    """
    out: List[Dict] = []
    P = np.asarray(P, np.float64)
    cam = np.zeros(3) if cam_pos is None else np.asarray(cam_pos, np.float64).reshape(3)
    ang = np.degrees(np.arctan2(N[:, 0], N[:, 2])) % 180.0
    for fi, fam in enumerate(families):
        a = np.asarray(fam["dir"], np.float64)
        t = np.asarray(fam["tangent"], np.float64)
        aa = np.asarray(fam["dir"], np.float64)
        cosang = (N[:, 0] * aa[0] + N[:, 2] * aa[2]) / \
            np.maximum(np.linalg.norm(N[:, [0, 2]], axis=1), 1e-9)
        sel = mask & (np.abs(cosang) >= np.cos(np.radians(12.0)))
        if int(sel.sum()) < min_pts:
            continue
        d_ax = P[sel] @ a
        peaks = _peaks(d_ax, bin_w=bin_w, min_frac=0.05, min_sep=1.2)
        for pk in peaks[:4]:
            # نافذة أولى واسعة (خانة الهيستوغرام تُزيح القمة نصف خانة)
            m2 = sel & (np.abs(P @ a - pk["pos"]) < max(0.9, 2.0 * bin_w))
            if int(m2.sum()) < min_pts:
                continue
            pts = P[m2]
            fit = fit_plane_along(pts, a)
            off = float(fit["offset"])
            # تشديد: نُعيد القصّ حول الإزاحة نفسها (يزيل تحيّز خانة الهيستوغرام)
            for _ in range(2):
                mm = m2 & (np.abs(P @ a - off) < 0.30)
                if int(mm.sum()) < min_pts:
                    break
                fit2 = fit_plane_along(P[mm], a)
                if fit2["offset"] is None or abs(float(fit2["offset"]) - off) > 0.5:
                    break
                off = float(fit2["offset"])
                fit = fit2
                m2 = mm
                pts = P[m2]
            h = pts[:, 1]
            height = float(np.percentile(h, 99.9) - ground_y)
            if height < min_height:
                continue
            along = pts @ t
            width = float(np.percentile(along, 99.5) - np.percentile(along, 0.5))
            out.append({
                "family": fi,
                "angle": round(float(fam["angle"]), 1),
                "axis": [round(float(v), 3) for v in a],
                "offset": round(off, 3),
                "signed": round(off - float(cam @ a), 3),
                "distance": round(abs(off - float(cam @ a)), 3),
                "height": round(height, 2),
                "width": round(width, 2),
                "points": int(m2.sum()),
                "rms": None if fit["rms"] is None else round(float(fit["rms"]), 3),
                "inlierPct": fit["inlierPct"],
            })
    dedup: List[Dict] = []
    for f in sorted(out, key=lambda d: -d["points"]):
        if all(abs(f["signed"] - k["signed"]) > 0.8 or
               min(abs(f["angle"] - k["angle"]), 180 - abs(f["angle"] - k["angle"])) > 20
               for k in dedup):
            dedup.append(f)
    dedup.sort(key=lambda d: d["distance"])
    return dedup


# --------------------------------------------------------------------------- #
#  5) الفهم والتصنيف
# --------------------------------------------------------------------------- #
def understand_scene(P: np.ndarray, N: np.ndarray, depth: np.ndarray,
                     valid: np.ndarray, rgb: Optional[np.ndarray] = None,
                     up: Optional[np.ndarray] = None,
                     camera_height_hint: Optional[float] = None,
                     cam_pos: Optional[Sequence[float]] = None) -> Dict:
    """يقرأ المشهد ويصنّفه ويعيد أدلته ومقاييسه (بوحدة المشهد أو بالمتر).

    `camera_height_hint` = ارتفاع الكاميرا الحقيقي عن الأرض بالمتر (من المستخدم:
    الطابق × 3 م). إن وُجد صار المقياس معايَراً.
    """
    P = np.asarray(P, np.float64)
    Nn = _unit(np.asarray(N, np.float64))
    up_dir = UP if up is None else _unit(np.asarray(up, np.float64))

    sky = sky_mask(depth, valid, rgb)
    # نقاط السماء الفعلية (من خريطة العمق) لاستثنائها
    skyPct = float(100.0 * sky.mean())

    ground_sel = (np.abs(Nn @ up_dir) > 0.72) & ((Nn @ up_dir) > 0)
    ground_fit = fit_plane_along(P[ground_sel], up_dir) if int(ground_sel.sum()) > 200 else \
        {"offset": None, "rms": None, "inliers": 0, "n": 0, "inlierPct": 0.0}
    cam = np.zeros(3) if cam_pos is None else np.asarray(cam_pos, np.float64).reshape(3)
    cam_up = float(cam @ up_dir)
    # المسافة الحقيقية = بُعد الكاميرا عن مستوى الأرض (لا إزاحة المستوى عن الأصل)
    h_cam = None if ground_fit["offset"] is None else abs(float(ground_fit["offset"]) - cam_up)

    # سقف داخلي؟ مستوى أفقي فوق الكاميرا بناظم لأسفل
    ceil_sel = (Nn @ up_dir) < -0.72
    ceil_fit = fit_plane_along(P[ceil_sel], up_dir) if int(ceil_sel.sum()) > 200 else \
        {"offset": None}
    has_ceiling = bool(ceil_fit.get("offset") is not None and
                       float(ceil_fit["offset"]) > cam_up + 0.3)

    # رأسيات = واجهات/أعمدة/أجسام
    vert = np.abs(Nn @ up_dir) < 0.28
    fams = facade_families(Nn, vert)
    fl = facades(P, Nn, vert, up_dir,
                 float(ground_fit["offset"]) if ground_fit["offset"] is not None else 0.0,
                 fams, cam_pos=cam if "cam" in dir() else None)

    tall = [f for f in fl if f["height"] >= 6.0]
    street_pair = None
    # عرض الشارع: واجهات على محور واحد، على جانبَي الكاميرا
    for fi in range(4):
        same = [f for f in fl if f["family"] == fi]
        pos = [f for f in same if f["signed"] > 1.0]
        neg = [f for f in same if f["signed"] < -1.0]
        if pos and neg:
            w = min(f["offset"] for f in pos) - max(f["offset"] for f in neg)
            street_pair = {"width": round(abs(float(w)), 2),
                           "a": round(min(f["distance"] for f in pos), 2),
                           "b": round(min(f["distance"] for f in neg), 2)}
            break

    # ---- التصنيف بالأدلة ----
    ev = []
    score_out = 0.0
    score_in = 0.0
    if h_cam is not None:
        ev.append(f"أرضية على {h_cam:.2f} وحدة أسفل الكاميرا")
        if h_cam > 2.6:
            score_out += 2.0
            ev.append("أبعد من متناول الغرفة ⇒ مشهد خارجي")
        elif 0.7 <= h_cam <= 2.4:
            score_in += 2.0
            ev.append("ضمن ارتفاع الغرفة ⇒ مشهد داخلي")
    if skyPct > 3.0:
        score_out += min(2.0, skyPct / 8.0)
        ev.append(f"سماء مرئية {skyPct:.1f}%")
    if has_ceiling:
        score_in += 1.5
        ev.append("سقف داخلي فوق الكاميرا")
    # كاميرا منخفضة فوق أرضية قريبة + أسطح حولها = سياق غرفة، لا شارع
    try:
        _hc = None if h_cam is None else float(h_cam)
    except Exception:
        _hc = None
    if _hc is not None and _hc <= 2.2 and len(fl or []) >= 2:
        score_in += 1.5
        ev.append("كاميرا على %.2f م فوق أرضية قريبة و%d سطح حولها ⇒ سياق داخلي"
                  % (_hc, len(fl)))
    if tall:
        score_out += min(2.5, 0.5 * len(tall))
        ev.append(f"{len(tall)} واجهة عالية (≥6 وحدات)")
    if street_pair:
        score_out += 1.0
        ev.append(f"واجهتان متقابلتان بينهما {street_pair['width']:.1f} وحدة")

    if score_out >= score_in + 0.5:
        kind = "street" if street_pair else "outdoor"
    elif score_in > score_out:
        kind = "indoor"
    else:
        kind = "mixed"
    conf = 0.0
    tot = score_out + score_in
    if tot > 0:
        conf = round(max(score_out, score_in) / tot, 2)

    scale = None
    scale_src = "none"
    if camera_height_hint and h_cam:
        scale = float(camera_height_hint) / h_cam
        scale_src = "camera-height"

    return {
        "kind": kind, "confidence": conf, "evidence": ev,
        "skyPct": round(skyPct, 1),
        "ground": {"distance": None if h_cam is None else round(h_cam, 3),
                   "rms": None if ground_fit["rms"] is None else round(ground_fit["rms"], 3),
                   "inlierPct": ground_fit["inlierPct"]},
        "hasCeiling": has_ceiling,
        "facades": fl,
        "street": street_pair,
        "scale": None if scale is None else round(scale, 5),
        "scaleSrc": scale_src,
        "scores": {"outdoor": round(score_out, 2), "indoor": round(score_in, 2)},
    }


def measure_outdoor(rep: Dict, camera_height_hint: Optional[float] = None) -> Dict:
    """قياسات بالمتر (بعد المعايرة) أو بوحدة المشهد (مع إعلان عدم المعايرة)."""
    s = rep.get("scale")
    cal = s is not None
    k = float(s) if cal else 1.0

    def m(v):
        return None if v is None else round(float(v) * k, 2)

    out = {
        "calibrated": cal,
        "unit": "م" if cal else "وحدة مشهد",
        "scale": s,
        "skyPct": rep.get("skyPct"),
        "kind": rep.get("kind"),
        "groundDistance": m((rep.get("ground") or {}).get("distance")),
        "facades": [{"distance": m(f["distance"]), "height": m(f["height"]),
                     "width": m(f["width"]), "rms": m(f["rms"]),
                     "storeys": None if f["height"] <= 0 else
                     int(round(float(m(f["height"]) or 0) / 2.9))}
                    for f in rep.get("facades", [])],
        "streetWidth": m((rep.get("street") or {}).get("width")),
    }
    if cal and out["streetWidth"]:
        out["streetWidth"] = round(float(out["streetWidth"]), 2)
    return out
