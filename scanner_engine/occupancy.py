#!/usr/bin/env python3
"""
scanner_engine/occupancy.py
---------------------------
فهم الفراغ (Free-space understanding) وتنظيف النقاط العائمة.

الفكرة الفيزيائية:
  * كل شعاع من الكاميرا إلى نقطة يمرّ عبر **فراغ** (لا شيء فيه) قبل أن يصطدم
    بالسطح → تُحفر خلايا الفراغ على طول الشعاع (space carving).
  * خلية النقطة نفسها = **سطح/جسم** (occupied).
  * كل خلية داخل المكان لم يرها أي شعاع = **مجهولة** (ما زال يجب مسحه).

ويُستخدم ذلك في:
  1. **إزالة النقاط العائمة**: نقطة لا تملك جيراناً كافيين في محيطها (3×3×3)
     وتقع في خلية لا يجاورها سطح = ضجيج/شبح (انزلاق عمق) → تُحذف.
  2. **قصّ خارج المكان**: أي نقطة خارج صندوق المكان المقيس + هامش = شبح خارجي.
  3. **إحصاء الفراغ**: نسبة الفراغ المؤكد/الأسطح/المجهول لعرضها ولبناء خريطة
     «ما يجب مسحه».
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

BASE = 4096                                  # تباعد مفاتيح الفوكسل
BASE2 = BASE * BASE
OFF = BASE // 2


def _keys(P: np.ndarray, vox: float) -> np.ndarray:
    k = np.floor(np.asarray(P, np.float64) / vox).astype(np.int64) + OFF
    k = np.clip(k, 0, BASE - 1)
    return (k[:, 0] * BASE + k[:, 1]) * BASE + k[:, 2]


_DELTAS = np.array([dx * BASE2 + dy * BASE + dz
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    if not (dx == 0 and dy == 0 and dz == 0)], np.int64)


def support_counts(P: np.ndarray, vox: float = 0.06) -> np.ndarray:
    """عدد الخلايا المجاورة (26) التي تحتوي نقاطاً — لكل نقطة."""
    h = _keys(P, vox)
    uniq = np.unique(h)
    out = np.zeros(len(h), np.int32)
    for d in _DELTAS:
        q = h + d
        idx = np.searchsorted(uniq, q)
        idx = np.clip(idx, 0, len(uniq) - 1)
        out += (uniq[idx] == q).astype(np.int32)
    return out


def clean_cloud(P: np.ndarray, C: np.ndarray, N: np.ndarray,
                box: Optional[Dict] = None, vox: float = 0.06,
                min_support: int = 2, margin: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """إزالة النقاط العائمة فقط (نقطة بلا أي سطح حولها) — الفراغ يجب أن يبقى خالياً.

    **لا نحذف نقطة لأنها خارج صندوق القياس**: الصندوق قد يقصّر (زاوية واحدة، جزء
    غير ممسوح) والحذف كان يمحو أسطحاً حقيقية. الخارج يُعدّ ويُبلَّغ عنه فقط.
    يعيد (P, C, N, stats).
    """
    P = np.asarray(P, np.float32)
    C = np.asarray(C)
    N = np.asarray(N)
    n0 = len(P)
    keep = np.isfinite(P).all(axis=1)
    bad_nan = int((~keep).sum())
    outside = 0
    if box and box.get("w", 0) > 0.5 and box.get("d", 0) > 0.5:
        a = np.radians(box.get("yaw", 0.0))
        ca, sa = np.cos(a), np.sin(a)
        cx, cz = box.get("cx", 0.0), box.get("cz", 0.0)
        dx = P[:, 0] - cx
        dz = P[:, 2] - cz
        u = dx * ca + dz * sa
        v = -dx * sa + dz * ca
        inside = (np.abs(u) < box["w"] / 2 + margin) & (np.abs(v) < box["d"] / 2 + margin)
        if box.get("floorY") is not None:
            inside &= P[:, 1] > box["floorY"] - margin
        if box.get("ceilY") is not None:
            inside &= P[:, 1] < box["ceilY"] + margin
        outside = int((~inside).sum())       # للنِسبة فقط — لا حذف
    flt = 0
    idx = np.where(keep)[0]
    if len(idx) > 300:
        sup = support_counts(P[idx], vox=vox)
        bad = sup < min_support
        flt = int(bad.sum())
        keep[idx[bad]] = False
    P2, C2, N2 = P[keep], C[keep], N[keep]
    stats = {"points": int(len(P2)), "removed": int(n0 - len(P2)),
             "floaters": flt, "outside": outside, "nan": bad_nan}
    return P2, C2, N2, stats


def build_grid(P: np.ndarray, cam, box: Dict, vox: float = 0.15,
               max_rays: int = 6000) -> Dict:
    """خريطة إشغال داخل صندوق المكان:
    فراغ محفور بالأشعة · أسطح ممسوحة · خلايا مجهولة تحتاج مسحاً.
    كل الخلايا تُقاس على شبكة الصندوق نفسها، فلا شيء خارج المكان يلوّث النسب."""
    P = np.asarray(P, np.float32)
    if len(P) < 200:
        return {}
    cams = [np.asarray(c, np.float64) for c in (cam if isinstance(cam, (list, tuple)) else [cam])]
    cams = [c for c in cams if np.isfinite(c).all()]
    if not cams:
        cams = [np.asarray(P.mean(axis=0), np.float64)]
    step = vox * 0.45
    free = set()
    per = max(200, int(max_rays / len(cams)))
    sel = P[:: max(1, len(P) // per)]
    for cam in cams:                      # حفر الفراغ من كل موضع كاميرا معروف
        for p in sel:
            d = p.astype(np.float64) - cam        # من الكاميرا إلى النقطة
            dist = float(np.linalg.norm(d))
            if dist < 3 * step:
                continue
            ts = np.arange(step, dist - step, step) / dist
            pts = cam[None, :] + d[None, :] * ts[:, None]
            kk = np.floor(pts / vox).astype(np.int64) + OFF
            np.clip(kk, 0, BASE - 1, out=kk)
            for a, b, c in kk:
                free.add((int(a), int(b), int(c)))
    occ = set()
    kk = np.floor(P / vox).astype(np.int64) + OFF
    kk = np.clip(kk, 0, BASE - 1)
    for a, b, c in kk:
        occ.add((int(a), int(b), int(c)))
    free -= occ

    def sample(cells, limit):
        if not cells:
            return []
        arr = np.array(sorted(cells), np.int64)
        if len(arr) > limit:
            arr = arr[:: max(1, len(arr) // limit)]
        # الخلية تُعاد كمركزها
        out = (arr - OFF + 0.5).astype(np.float64) * vox
        return [[round(float(v), 2) for v in row] for row in out]

    fy, cyy = box.get("floorY"), box.get("ceilY")
    if not (box.get("w", 0) > 0.5 and fy is not None and cyy is not None):
        tot = max(1, len(free) + len(occ))
        return {"vox": vox, "freeCells": len(free), "occupiedCells": len(occ),
                "unknownCells": 0, "freePct": round(100.0 * len(free) / tot, 1),
                "occupiedPct": round(100.0 * len(occ) / tot, 1), "unknownPct": 0.0,
                "freeSamples": sample(free, 700), "unknownSamples": [],
                "boxCells": tot}

    a = np.radians(box.get("yaw", 0.0))
    ca, sa = np.cos(a), np.sin(a)
    cx, cz = box.get("cx", 0.0), box.get("cz", 0.0)
    # شبكة الصندوق: نمرّ على خلايا العالم ونتحقق إن كان مركزها داخل المستطيل
    hw, hd = box["w"] / 2, box["d"] / 2
    xs = np.arange(np.floor((cx - hw - hd) / vox), np.ceil((cx + hw + hd) / vox) + 1)
    zs = np.arange(np.floor((cz - hw - hd) / vox), np.ceil((cz + hw + hd) / vox) + 1)
    ys = np.arange(np.floor(fy / vox), np.ceil(cyy / vox) + 1)
    box_cells = set()
    for ix in xs:
        x = (ix + 0.5) * vox
        for iz in zs:
            z = (iz + 0.5) * vox
            u, v = (x - cx) * ca + (z - cz) * sa, -(x - cx) * sa + (z - cz) * ca
            if abs(u) > hw or abs(v) > hd:
                continue
            for iy in ys:
                y = (iy + 0.5) * vox
                if y < fy or y > cyy:
                    continue
                box_cells.add((int(ix) + OFF, int(iy) + OFF, int(iz) + OFF))
    box_occ = box_cells & occ
    box_free = box_cells & free
    box_unk = box_cells - occ - free
    tot = max(1, len(box_cells))
    return {
        "vox": vox,
        "freeCells": len(box_free), "occupiedCells": len(box_occ),
        "unknownCells": len(box_unk), "boxCells": len(box_cells),
        "freeOutside": len(free - box_cells),
        "freePct": round(100.0 * len(box_free) / tot, 1),
        "occupiedPct": round(100.0 * len(box_occ) / tot, 1),
        "unknownPct": round(100.0 * len(box_unk) / tot, 1),
        "freeSamples": sample(box_free, 700),
        "unknownSamples": sample(box_unk, 500),
    }
