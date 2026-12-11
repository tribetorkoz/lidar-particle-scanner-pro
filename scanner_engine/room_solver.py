#!/usr/bin/env python3
"""
scanner_engine/room_solver.py
-----------------------------
حلّال هندسة الغرفة: من سطحٍ (نقاط/مثلّثات) إلى **مخطط معياري** بخطأ مُقاس.

المبدأ: المكان الداخلي ليس سحابة عشوائية، بل **عالم منهاتن** (Manhattan World):
أرضية وسقف أفقيان، وجدران رأسية في اتجاهين متعامدين. فبدل الاعتماد على عتبات
هيستوغرامية هشّة، نُسقط النقاط على النموذج ونحلّ بارامتراته بأقلّ مربعات متينة
(trimmed least squares) مع تقرير جودة لكل مستوى.

الأسس العلمية (انظر README):
  * **Entropy Compass** — اختيار الاتجاه بالمفردات: الدوران الذي يقلّل إنتروبيا
    توزيع النقاط المسقطة هو الاتجاه المعماري (Wong et al., *Simultaneous
    Localization and Layout Model Selection in Manhattan Worlds*, 2018).
  * **RANSAC/trimmed fit + تقييم point-to-plane**: يُقاس الخطأ بالمسافة العمودية
    (mean/median/RMS) كما في *Thinking Outside the Box* (2019) وتقارير as-built
    BIM (خطأ وسيط 2.4 سم · Chamfer 2.6 سم) — MDPI 2025.
  * **فتحات الأبواب/النوافذ**: تُكتشف كفراغات في تغطية الجدار (histogram
    refinement) كما في خطّ أنابيب إعادة بناء BIM الداخلي نفسه.

المخرجات تُستخدم في ثلاث وظائف:
  1. **إعلان الفيزياء** (أرضية/سقف/جدران/ارتفاع) بدلاً من قيم مُخمّنة.
  2. **تثبيت السطح** (snap) على المخطط ⇒ أسطح مستوية هندسياً بلا تموّج.
  3. **خريطة النقص**: نسبة تغطية كل جدار ⇒ «ما زال يحتاج مسحاً».
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

UP = np.array([0.0, 1.0, 0.0])

# حدود معقولة للمكان الداخلي (متر) — ما خرج عنها ليس غرفة
MIN_DIM, MAX_DIM = 1.0, 40.0
MIN_H, MAX_H = 1.8, 8.0


# --------------------------------------------------------------------------- #
#  أدوات صغيرة
# --------------------------------------------------------------------------- #
def _unit(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-12)


def _trimmed_plane_offset(P: np.ndarray, n: np.ndarray, iters: int = 5,
                          keep: float = 0.85) -> Tuple[float, np.ndarray, Dict]:
    """متوسط متين للمسافة العمودية (median + trimming) → إزاحة المستوى."""
    d = np.asarray(P, np.float64) @ np.asarray(n, np.float64)
    if len(d) == 0:
        return float("nan"), np.zeros(0), {"inliers": 0, "n": 0, "rms": None}
    sel = np.ones(len(d), bool)
    for _ in range(max(1, iters)):
        if sel.sum() < 12:
            break
        off = float(np.median(d[sel]))
        res = np.abs(d - off)
        thr = float(np.quantile(res[sel], keep))
        sel = res <= max(thr, 1e-4)
    off = float(np.median(d[sel])) if sel.any() else float(np.median(d))
    res = d - off
    rms = float(np.sqrt(np.mean(np.square(res[sel])))) if sel.any() else None
    stats = {"offset": off, "inliers": int(sel.sum()), "n": int(len(d)),
             "rms": rms,
             "median": float(np.median(np.abs(res[sel]))) if sel.any() else None}
    return off, res, stats


def _angle_entropy(uv: np.ndarray, bins: int = 64) -> float:
    if len(uv) < 32:
        return 1e9
    h, _ = np.histogram(uv, bins=bins)
    p = h.astype(np.float64)
    s = p.sum()
    if s <= 0:
        return 1e9
    p = p / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def entropy_yaw(P: np.ndarray, N: Optional[np.ndarray] = None,
                coarse_deg: float = 1.0, fine_deg: float = 0.05,
                max_pts: int = 60000) -> Dict:
    """«بوصلة الإنتروبيا»: الزاوية التي تجعل الجدران تتكدّس في قمم حادّة."""
    P = np.asarray(P, np.float64)
    if len(P) > max_pts:
        step = max(1, len(P) // max_pts)
        P = P[::step]
        N = None if N is None else np.asarray(N, np.float64)[::step]
    if N is not None:
        nn = _unit(np.asarray(N, np.float64))
        horiz = np.abs(nn[:, 1]) < 0.35            # الجدران فقط
        Pw = P[horiz] if int(horiz.sum()) > 200 else P
    else:
        Pw = P
    xz = Pw[:, [0, 2]]

    def score(deg: float) -> float:
        a = np.radians(deg)
        ca, sa = np.cos(a), np.sin(a)
        u = xz[:, 0] * ca + xz[:, 1] * sa
        v = -xz[:, 0] * sa + xz[:, 1] * ca
        return _angle_entropy(u) + _angle_entropy(v)

    best, best_val = 0.0, 1e18
    for deg in np.arange(0.0, 90.0, coarse_deg):
        s = score(float(deg))
        if s < best_val:
            best_val, best = s, float(deg)
    for deg in np.arange(best - coarse_deg, best + coarse_deg + 1e-9, fine_deg):
        s = score(float(deg))
        if s < best_val:
            best_val, best = s, float(deg)
    return {"yaw": float(best % 90.0), "entropy": float(best_val)}


def _peaks_1d(vals: np.ndarray, weights: Optional[np.ndarray] = None,
              bin_w: float = 0.02, min_frac: float = 0.25,
              min_sep: float = 0.5) -> List[Dict]:
    """قمم في توزيع أحادي (مواضع الجدران) مع استيفاء قطعي مكافئ."""
    vals = np.asarray(vals, np.float64)
    if len(vals) < 40:
        return []
    lo, hi = float(np.percentile(vals, 0.2)), float(np.percentile(vals, 99.8))
    if hi - lo < 0.3:
        return []
    nb = max(8, int(round((hi - lo) / bin_w)))
    hist, edges = np.histogram(vals, bins=nb, range=(lo, hi), weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if hist.max() <= 0:
        return []
    thr = float(hist.max()) * float(min_frac)
    # نمدّ الحافّتين بقيمة الحافة نفسها كي لا تُهمَل الجدران الواقعة في أول/آخر خانة
    hp = np.concatenate([[hist[0]], hist, [hist[-1]]]).astype(np.float64)
    out: List[Dict] = []
    for i in range(1, len(hp) - 1):
        if hp[i] >= thr and hp[i] >= hp[i - 1] and hp[i] >= hp[i + 1]:
            y0, y1, y2 = float(hp[i - 1]), float(hp[i]), float(hp[i + 1])
            den = (y0 - 2 * y1 + y2)
            delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            pos = float(centers[i - 1] + delta * (edges[1] - edges[0]))
            out.append({"pos": pos, "mass": y1})
    out.sort(key=lambda d: -d["mass"])
    kept: List[Dict] = []
    for pk in out:
        if all(abs(pk["pos"] - k["pos"]) >= min_sep for k in kept):
            kept.append(pk)
    kept.sort(key=lambda d: d["pos"])
    return kept


def _fit_near(coord: np.ndarray, seed: float, half: float = 0.06,
              min_pts: int = 80) -> Optional[Dict]:
    """يُثبّت إزاحة المستوى بقصّ النقاط حول البذرة ثم متوسط متين."""
    m = np.abs(coord - seed) < half
    if int(m.sum()) < min_pts:
        # توسيع تدريجي مرة واحدة
        m = np.abs(coord - seed) < 2 * half
        if int(m.sum()) < min_pts:
            return None
    off, _res, st = _trimmed_plane_offset(coord[m][:, None], np.array([1.0]))
    m2 = np.abs(coord - off) < half
    if int(m2.sum()) >= min_pts:
        off2, _res2, st2 = _trimmed_plane_offset(coord[m2][:, None], np.array([1.0]))
        if abs(off2 - off) < 0.12:
            off, st = off2, st2
    return {"offset": float(off), "rms": st["rms"],
            "inliers": int(st["inliers"]), "n": int(st["n"])}


def plane_coverage(coord_a: np.ndarray, coord_h: np.ndarray,
                   res: float = 0.10) -> Dict:
    """نسبة تغطية مستوٍ من شبكته (خلايا 10 سم) — أساس «ما ينقص» والفتحات."""
    if len(coord_a) < 30:
        return {"coverage": 0.0, "grid": None}
    a0, a1 = float(np.percentile(coord_a, 0.5)), float(np.percentile(coord_a, 99.5))
    h0, h1 = float(np.percentile(coord_h, 0.5)), float(np.percentile(coord_h, 99.5))
    na = max(2, int(round(max(a1 - a0, res) / res)))
    nh = max(2, int(round(max(h1 - h0, res) / res)))
    ia = np.clip(((coord_a - a0) / res).astype(np.int64), 0, na - 1)
    ih = np.clip(((coord_h - h0) / res).astype(np.int64), 0, nh - 1)
    grid = np.zeros((nh, na), np.int32)
    np.add.at(grid, (ih, ia), 1)
    filled = grid > 0
    # تمديد: خلية تُعدّ مغطاة إذا كانت مجاورة لخلية مليئة (ضجيج الحدود)
    from scipy.ndimage import binary_closing, binary_dilation
    dil = binary_closing(binary_dilation(filled, np.ones((3, 3))), np.ones((3, 3)))
    cov = float(filled.mean())
    return {"coverage": cov, "grid": filled, "gridDil": dil,
            "a0": a0, "h0": h0, "res": res, "na": na, "nh": nh}


def _openings_from_grid(cov: Dict, wall_name: str, min_w: float = 0.45,
                        min_h: float = 0.35, floor: float = 0.0,
                        max_w: float = 3.6, max_h: float = 2.45,
                        max_frac: float = 0.35) -> List[Dict]:
    """فتحات = مكوّنات فراغ كبيرة داخل شبكة الجدار المغطّاة."""
    grid = cov.get("gridDil")
    if grid is None:
        return []
    from scipy.ndimage import label
    holes = ~grid
    lab, n = label(holes)
    if n == 0:
        return []
    out = []
    res, a0, h0 = cov["res"], cov["a0"], cov["h0"]
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        if len(xs) < 6:
            continue
        w = (xs.max() - xs.min() + 1) * res
        h = (ys.max() - ys.min() + 1) * res
        # نتجاهل الفراغات الملتصقة بحدود الشبكة (نقص مسح، لا فتحة)
        touches = (xs.min() == 0 or ys.min() == 0 or
                   xs.max() == grid.shape[1] - 1 or ys.max() == grid.shape[0] - 1)
        if touches:
            continue
        # باب/نافذة لا يغطّي ثلث الجدار ولا يتجاوز مقاسات فتحة واقعية؛
        # ما خرج عن ذلك «نقص مسح» لا «فتحة» (لا نُخترع معماراً)
        frac = float(len(xs)) / max(1.0, float(grid.size))
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        if frac > max_frac:
            continue
        out.append({"wall": wall_name,
                        "along": [round(a0 + xs.min() * res, 2),
                                  round(a0 + (xs.max() + 1) * res, 2)],
                        "sill": round(h0 + ys.min() * res - floor, 2),
                        "width": round(float(w), 2), "height": round(float(h), 2)})
    return out


# --------------------------------------------------------------------------- #
#  الحلّال الرئيسي
# --------------------------------------------------------------------------- #
def solve_room(V: np.ndarray, N: Optional[np.ndarray] = None,
               floor_hint: Optional[float] = None,
               ceil_hint: Optional[float] = None,
               bin_w: float = 0.02, bootstrap: int = 24,
               rng_seed: int = 3, yaw_hint: Optional[float] = None) -> Dict:
    """يحلّ هندسة الغرفة من رؤوس السطح (إحداثيات عالمية، متر).

    يعيد قاموساً: الأبعاد، الإزاحة، الارتفاع، المستويات (مع RMS)، الفتحات،
    التغطية، وفاصل ثقة لكل بُعد عبر bootstrap.
    """
    V = np.asarray(V, np.float64)
    if len(V) < 200:
        return {"ok": False, "reason": "نقاط قليلة"}
    Nn = None if N is None else _unit(np.asarray(N, np.float64))
    y = V[:, 1]

    # ---- 1) الأرضية والسقف: قمم الارتفاع ثم تثبيت ----
    ypk = _peaks_1d(y, bin_w=0.02, min_frac=0.05, min_sep=0.40)
    floor_y = ceil_y = None
    if len(ypk) >= 2:
        flo = _fit_near(y, ypk[0]["pos"], half=0.05)
        cei = _fit_near(y, ypk[-1]["pos"], half=0.05)
        if flo and cei and (cei["offset"] - flo["offset"]) > MIN_H * 0.9:
            floor_y, ceil_y = flo["offset"], cei["offset"]
            floor_stats, ceil_stats = flo, cei
    if floor_y is None:
        # احتياط: وسيط أدنى/أعلى 8% (يعمل حتى مع تغطية جزئية)
        lo_y, hi_y = np.percentile(y, [2.0, 98.0])
        flo = _fit_near(y, float(lo_y), half=0.08)
        cei = _fit_near(y, float(hi_y), half=0.08)
        if flo is None or cei is None:
            return {"ok": False, "reason": "لم تُعرف الأرضية/السقف"}
        floor_y, ceil_y = flo["offset"], cei["offset"]
        floor_stats, ceil_stats = flo, cei
    if floor_hint is not None and abs(floor_y - floor_hint) > 0.6:
        floor_y = float(floor_hint)
    if ceil_hint is not None and abs(ceil_y - ceil_hint) > 0.6:
        ceil_y = float(ceil_hint)
    height = float(ceil_y - floor_y)
    if not (MIN_H <= height <= MAX_H):
        return {"ok": False, "reason": "ارتفاع غير معقول"}

    # ---- 2) اتجاه الجدران: بوصلة الإنتروبيا ----
    if yaw_hint is not None:
        yaw_info = {"yaw": float(yaw_hint) % 90.0, "entropy": None}
    else:
        yaw_info = entropy_yaw(V, Nn)
    yaw = float(yaw_info["yaw"])
    a = np.radians(yaw)
    ca, sa = np.cos(a), np.sin(a)
    u = V[:, 0] * ca + V[:, 2] * sa
    v = -V[:, 0] * sa + V[:, 2] * ca

    # ---- 3) الجدران: نقاط الشريط الرأسي، قمم، ثم تثبيت ----
    band = (y > floor_y + 0.12) & (y < ceil_y - 0.12)
    if int(band.sum()) < 300:
        band = np.ones(len(V), bool)
    hcoord = y[band]

    def _plane_ok(st: Dict, coord: np.ndarray, along: np.ndarray) -> bool:
        """تحقّق أن المرشّح جدارٌ حقيقي: امتداد رأسي عالٍ وأفقي واسع."""
        if st is None:
            return False
        m = np.abs(coord - st["offset"]) < 0.06
        if int(m.sum()) < 300:
            return False
        hh = y[m]
        span_h = float(np.percentile(hh, 98) - np.percentile(hh, 2))
        aa = along[m]
        span_a = float(np.percentile(aa, 98) - np.percentile(aa, 2))
        if span_h < 0.45 * height or span_a < 1.0:
            return False
        # تغطية كافية: شريحة رقيقة ليست جداراً
        cov = plane_coverage(aa, hh)["coverage"]
        st["coverage"] = float(cov)
        return cov >= 0.12

    def _walls(coord_band: np.ndarray, coord_all: np.ndarray,
               along: np.ndarray, tag: str):
        pk = _peaks_1d(coord_band, bin_w=bin_w, min_frac=0.05, min_sep=0.5)
        if len(pk) >= 2:
            seeds = [p["pos"] for p in pk]
        else:
            # لا قمم واضحة: بذرتان من امتداد السحابة نفسها
            lo_p, hi_p = np.percentile(coord_all, [0.5, 99.5])
            seeds = [float(lo_p), float(hi_p)]
        lo = hi = None
        for sd in seeds[:4]:
            st = _fit_near(coord_all, sd, half=0.06)
            if _plane_ok(st, coord_all, along):
                lo = st
                break
        for sd in reversed(seeds[-4:]):
            st = _fit_near(coord_all, sd, half=0.06)
            if _plane_ok(st, coord_all, along):
                hi = st
                break
        if lo is not None and hi is not None:
            if hi["offset"] - lo["offset"] < MIN_DIM * 0.5:
                return None, None, pk
        return lo, hi, pk

    u_lo, u_hi, u_pk = _walls(u[band], u, v, "u")
    v_lo, v_hi, v_pk = _walls(v[band], v, u, "v")

    span_u = None if (u_lo is None or u_hi is None) else float(u_hi["offset"] - u_lo["offset"])
    span_v = None if (v_lo is None or v_hi is None) else float(v_hi["offset"] - v_lo["offset"])
    if span_u is None and span_v is None:
        return {"ok": False, "reason": "لم يُعثر على جدارين متعاكسين",
                "yaw": yaw, "floorY": floor_y, "ceilY": ceil_y}

    # ---- 3b) محوران قانونيان: العرض هو الضلع الأكبر ----
    if span_u is not None and (span_v is None or span_u >= span_v):
        main = ("u", span_u, u_lo, u_hi, u)
        sec = ("v", span_v, v_lo, v_hi, v)
    else:
        main = ("v", span_v, v_lo, v_hi, v)
        sec = ("u", span_u, u_lo, u_hi, u)
    width = main[1]
    depth = sec[1]
    closed = (width is not None) and (depth is not None)

    # ---- 4) فاصل الثقة: bootstrap على نقاط الجدران ----
    rng = np.random.default_rng(rng_seed)
    b_w, b_d, b_h = [], [], []
    def _boot_span(lo_stats, hi_stats, coord):
        if lo_stats is None or hi_stats is None:
            return
        m_lo = np.abs(coord - lo_stats["offset"]) < 0.06
        m_hi = np.abs(coord - hi_stats["offset"]) < 0.06
        if m_lo.sum() < 30 or m_hi.sum() < 30:
            return
        a1 = np.median(coord[m_lo][rng.integers(0, int(m_lo.sum()), int(m_lo.sum()))])
        b1 = np.median(coord[m_hi][rng.integers(0, int(m_hi.sum()), int(m_hi.sum()))])
        return abs(float(b1 - a1))

    for _ in range(max(0, bootstrap)):
        if width is not None:
            s = _boot_span(main[2], main[3], main[4])
            if s is not None:
                b_w.append(s)
        if depth is not None:
            s = _boot_span(sec[2], sec[3], sec[4])
            if s is not None:
                b_d.append(s)
        iy = rng.integers(0, len(y), min(len(y), 20000))
        yy = y[iy]
        b_h.append(float(np.quantile(yy, 0.98) - np.quantile(yy, 0.02)))
    ci_w = float(np.std(b_w)) if len(b_w) >= 8 else None
    ci_d = float(np.std(b_d)) if len(b_d) >= 8 else None
    ci_h = float(np.std(b_h)) if len(b_h) >= 8 else None

    # ---- 5) المركز ----
    def _off(stats, fallback_coord):
        return float(stats["offset"]) if stats is not None else float(np.median(fallback_coord))

    u_center = 0.5 * (_off(u_lo, u) + _off(u_hi, u))
    v_center = 0.5 * (_off(v_lo, v) + _off(v_hi, v))
    cx = u_center * ca - v_center * sa
    cz = u_center * sa + v_center * ca

    # ---- 6) الفتحات + التغطية لكل جدار ----
    walls_info = []
    openings: List[Dict] = []
    for tag, lo_st, hi_st, coord in (("wall_u-", u_lo, None, u), ("wall_u+", None, u_hi, u),
                                     ("wall_v-", v_lo, None, v), ("wall_v+", None, v_hi, v)):
        st = lo_st if lo_st is not None else hi_st
        if st is None:
            continue
        m = np.abs(coord - st["offset"]) < 0.05
        if int(m.sum()) < 60:
            continue
        along = (v[m] if coord is u else u[m])
        cov = plane_coverage(along, hcoord[m] if len(hcoord) == len(coord) else y[m])
        walls_info.append({"wall": tag, "offset": round(st["offset"], 3),
                           "coverage": round(float(cov["coverage"]), 3),
                           "rms": None if st.get("rms") is None else round(float(st["rms"]), 4),
                           "points": int(m.sum())})
        if float(cov["coverage"]) >= 0.65:
            openings.extend(_openings_from_grid(cov, tag, floor=floor_y))

    # إزالة الفتحات المتداخلة المتكرّرة
    openings = _dedupe_openings(openings)

    # ---- 7) تقرير الجودة ----
    planes = [dict(floor_stats, axis="floor", offset=floor_y),
              dict(ceil_stats, axis="ceiling", offset=ceil_y)]
    for tag, st in (("wall_u-", u_lo), ("wall_u+", u_hi), ("wall_v-", v_lo), ("wall_v+", v_hi)):
        if st is not None:
            planes.append(dict(st, axis=tag))
    for p in planes:
        p["offset"] = round(float(p["offset"]), 4)
        r = p.get("rms")
        p["rms"] = None if r is None or not np.isfinite(r) else round(float(r), 4)
        p["inlierPct"] = round(100.0 * p.get("inliers", 0) / max(1, p.get("n", 1)), 1)
    rms_vals = [p["rms"] for p in planes if p["rms"] is not None]
    rms_all = float(np.sqrt(np.mean(np.square(rms_vals)))) if rms_vals else None

    return {
        "ok": True,
        "closed": bool(closed),
        "width": None if width is None else round(float(width), 4),
        "depth": None if depth is None else round(float(depth), 4),
        "height": round(height, 4),
        "area": None if not closed else round(float(width) * float(depth), 3),
        "volume": None if not closed else round(float(width) * float(depth) * height, 2),
        "floorY": round(float(floor_y), 4), "ceilY": round(float(ceil_y), 4),
        "axisYaw": round(yaw, 3),
        "center": [round(float(cx), 4), round(float(cz), 4)],
        "planes": planes,
        "walls": walls_info,
        "openings": openings,
        "ci": {"width": None if ci_w is None else round(ci_w, 4),
               "depth": None if ci_d is None else round(ci_d, 4),
               "height": None if ci_h is None else round(ci_h, 4)},
        "rms": None if rms_all is None else round(rms_all, 4),
        "manhattan": True,
        "score": _grade(rms_all, ci_w, ci_d),
    }


def _dedupe_openings(ops: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for o in sorted(ops, key=lambda d: (d["wall"], d["along"][0])):
        dup = False
        for k in out:
            if k["wall"] != o["wall"]:
                continue
            if not (o["along"][1] <= k["along"][0] + 0.05 or o["along"][0] >= k["along"][1] - 0.05):
                dup = True
                break
        if not dup:
            out.append(o)
    return out


def _grade(rms: Optional[float], ci_w: Optional[float], ci_d: Optional[float]) -> Dict:
    """تقدير جودة واقعي: يعتمد على RMS للمستويات وعدم يقين البُعد."""
    if rms is None:
        return {"grade": "—", "label": "غير مُقاس"}
    worst_ci = max([c for c in (ci_w, ci_d) if c is not None] or [0.0])
    if rms <= 0.010 and worst_ci <= 0.010:
        return {"grade": "A+", "label": "دقة سنتيمترية"}
    if rms <= 0.020 and worst_ci <= 0.025:
        return {"grade": "A", "label": "دقة عالية"}
    if rms <= 0.035 and worst_ci <= 0.05:
        return {"grade": "B", "label": "دقة جيدة"}
    return {"grade": "C", "label": "دقة متوسطة — أعد المسح"}


# --------------------------------------------------------------------------- #
#  تنعيم السطح على المخطط (هندسة أنظف من الواقع)
# --------------------------------------------------------------------------- #
def snap_mesh_to_layout(mesh: Dict[str, np.ndarray], layout: Dict,
                        tol: float = 0.03) -> Tuple[Dict[str, np.ndarray], Dict]:
    """يُسقط رؤوس السطح على المستويات المحلولة داخل سماحية (افتراضياً 3 سم).

    النتيجة: جدران مستوية تماماً وأرضية/سقف أفقيان — «أنظف من الواقع» مع
    الحفاظ على الأجسام الداخلية التي تبعد أكثر من السماحية.
    """
    if not layout or not layout.get("ok"):
        return mesh, {"snapped": 0, "pct": 0.0, "counts": {}}
    V = np.asarray(mesh["verts"], np.float64).copy()
    yaw = np.radians(float(layout.get("axisYaw") or 0.0))
    ca, sa = np.cos(yaw), np.sin(yaw)
    u = V[:, 0] * ca + V[:, 2] * sa
    v = -V[:, 0] * sa + V[:, 2] * ca
    y = V[:, 1]

    fy, cy = float(layout["floorY"]), float(layout["ceilY"])
    w, d = layout.get("width"), layout.get("depth")
    cx, cz = layout.get("center", [0.0, 0.0])
    u_c = cx * ca + cz * sa
    v_c = -cx * sa + cz * ca

    moved = np.zeros(len(V), bool)
    counts = {"floor": 0, "ceiling": 0, "wall_u": 0, "wall_v": 0}

    m = (~moved) & (np.abs(y - fy) < tol)
    y[m] = fy; moved |= m; counts["floor"] = int(m.sum())
    m = (~moved) & (np.abs(y - cy) < tol)
    y[m] = cy; moved |= m; counts["ceiling"] = int(m.sum())

    if w is not None:
        for off in (u_c - w / 2, u_c + w / 2):
            m = (~moved) & (np.abs(u - off) < tol)
            u[m] = off; moved |= m; counts["wall_u"] += int(m.sum())
    if d is not None:
        for off in (v_c - d / 2, v_c + d / 2):
            m = (~moved) & (np.abs(v - off) < tol)
            v[m] = off; moved |= m; counts["wall_v"] += int(m.sum())

    # عودة إلى العالم (x, z) — y كما هو
    x = u * ca - v * sa
    z = u * sa + v * ca
    V2 = np.stack([x, y, z], -1).astype(np.float32)
    out = dict(mesh)
    out["verts"] = V2
    return out, {"snapped": int(moved.sum()), "pct": round(100.0 * moved.mean(), 1),
                 "counts": counts, "tol": tol}
