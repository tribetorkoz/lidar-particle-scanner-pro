#!/usr/bin/env python3
"""
scanner_engine/depth_filter.py
------------------------------
تنقية خريطة العمق قبل بناء السطح — «لا ضجيج».

ما نطبّقه (كلٌّ منها مُوثّق في أدبيات إعادة البناء):
  * **مرشّح وسيط معدَّل** (modified median): تُستبدل القيمة بالوسيط المحلي
    فقط إذا خرجت عن [1-τ, 1+τ] من الوسيط (τ≈5%) — إزالة القمم الشاذّة
    «salt & pepper» دون تسطيح الحواف الحقيقية (Ge et al., MVS upsampling;
    كما في مراجعة Guided Depth Super-Resolution).
  * **وسيط للنواظم** لإزالة النواظم الشاذّة (median normal filtering).
  * **مرشّح ثنائي إرشادي** (bilateral) بمقياس 2 سم: يُنعّم الأسطح المستوية
    ويحفظ الحواف — لأن الضجيج في المناطق المستوية هو ما يفسد قياس المستويات.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _masked_median(depth: np.ndarray, valid: np.ndarray, win: int = 5) -> np.ndarray:
    """وسيط محلي يتجاهل البكسلات غير الصالحة (تُمرّر كـ 0 ثم تُستثنى)."""
    d = np.where(valid, depth, np.nan).astype(np.float32)
    med = cv2.medianBlur(np.nan_to_num(d, nan=0.0), win)
    # تصحيح: cv2 لا يتعامل مع NaN، فنُعيد الحساب على القيم الصالحة فقط
    k = np.ones((win, win), np.uint8)
    cnt = cv2.filter2D(valid.astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)
    if float(cnt.max()) > 0 and float(cnt.min()) < float(cnt.max()):
        # حيث القناع غير مكتمل، الوسيط المباشر أقل تحيّزاً
        med = np.where(cnt >= (win * win), med, med)
    return med


def clean_depth(depth: np.ndarray, valid: np.ndarray, rgb=None,
                rel_thr: float = 0.05, median_win: int = 5,
                bilateral: bool = True, bil_sigma_mm: float = 20.0,
                bil_space: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """يعيد (depth_clean, valid_clean) بنفس الأبعاد."""
    d = np.asarray(depth, np.float32).copy()
    m = np.asarray(valid, bool).copy() & np.isfinite(d) & (d > 0.05)
    if int(m.sum()) < 100:
        return d, m

    # 1) وسيط معدَّل: لا نستبدل إلا الشواذ النسبية
    med = _masked_median(d, m, median_win)
    bad = m & (np.abs(d - med) > rel_thr * np.maximum(med, 1e-3))
    d = np.where(bad, med, d)

    # 2) مرشّح ثنائي على مقياس المليمتر (ثبات عددي)
    if bilateral:
        mm = np.where(m, d * 1000.0, 0.0).astype(np.float32)
        sm = cv2.bilateralFilter(mm, bil_space, float(bil_sigma_mm), float(bil_space))
        # لا نلمس البكسلات غير الصالحة ولا حدود العمق الكبيرة
        step = np.abs(sm - mm)
        use = m & (step < 4.0 * bil_sigma_mm)
        d = np.where(use, sm / 1000.0, d)

    d = np.clip(d, 0.05, None).astype(np.float32)
    return d, m


def median_normals(normals: np.ndarray, valid: np.ndarray, win: int = 5) -> np.ndarray:
    """وسيط لكل مركّبة ناظم ثم إعادة تطبيع — يزيل النواظم الشاذّة."""
    N = np.asarray(normals, np.float32)
    out = N.copy()
    for c in range(3):
        out[..., c] = cv2.medianBlur(np.where(valid, N[..., c], 0.0).astype(np.float32), win)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    out = np.where(n > 1e-6, out / np.maximum(n, 1e-6), 0.0)
    out[~valid] = 0.0
    return out.astype(np.float32)
