#!/usr/bin/env python3
"""
scanner_engine/sweep_engine.py
------------------------------
SWEEP  —  «المسح الثابت»: كاميرا مثبّتة في مكان واحد، والمحرّك يتوسّع في المشهد.

الفكرة: تضع الهاتف على حامل/طاولة (بلا تحريك)، يثبّت المحرّك وضعية الكاميرا
(pose anchor) من حسّاس الحركة، ثم يبدأ **مسحاً متوسّعاً** للمنظر الذي تراه
الكاميرا فقط:

  level 1  →  2×2 مربّعات (المنظر كاملاً بتفصيل أعلى من مرور واحد)
  level 2  →  3×3 مربّعات (تفصيل ~3× لكل جزء)
  level 3  →  4×4 مربّعات (اختياري — زر «توسيع» في الواجهة)

كل مربّع يُقصّ من الإطار الكامل ويُمرَّر على MoGe‑2 بحجم عمل ثابت، أي أن
الدقة الفعلية للعمق تتضاعف مع كل مستوى: هذه هي «التوسّع حتى يصل لكل مكان
في المشهد».  النقاط تُبثّ إلى الهاتف أثناء ذلك (``added``) فتظهر تدريجياً.

المحرّك يراقب ثبات الكاميرا بـ Lukas–Kanade على شبكة نقاط؛ فإذا تحرّك الهاتف
يوقف المسح ويطلب تثبيته من جديد (وإذا استمرّ التحريك يُعاد الإرساء من الصفر
بدل أن يُبنى عالم مشوّه).

كل شيء هنا يرث LiveSession، فيُعاد استخدام: خريطة النقاط، قانون مانهاتن
لتفسير الغرفة (أرضية/سقف/جدران/أجسام)، معايرة المقياس بارتفاع الهاتف،
والتصدير (live_export) كما هو.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Dict, List

import cv2
import numpy as np

from .live_engine import (
    LiveSession,
    RoomModel,
    _mem_available_mb,
    _normals_cam,
)
from .room_pipeline import rotation_from_orientation


class SweepSession(LiveSession):
    """Fixed-camera expanding scan (see module docstring)."""

    # level 0 = the whole frame in one pass (it also fixes the metric reference
    # that every finer square is aligned to), then 2×2, 3×3, 4×4
    LEVELS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    AUTO_LEVELS = 4              # 1+4+9+16 = 30 مربّعاً آلياً (تغطية كاملة + تفاصيل)
    MAP_VOXEL = 0.011            # كثافة أعلى: كاميرا ثابتة تتحمّل التفاصيل الدقيقة
    ZONE_DIM = 480               # دقّة عمل MoGe لكل مربّع (كانت 336 → تفاصيل ناقصة)
    ZONE_TOKENS = 900            # رموز أكثر = هندسة أدقّ لكل مربّع
    ZONE_OVERLAP = 0.14          # 14 % تداخل كي لا تبقى دروز
    STABLE_PX = 1.30             # median LK motion that still counts as "still"
    MOVE_RESET = 6               # consecutive moving frames → re-anchor
    WORK_W = 1280                # عرض العمل من إطار الهاتف (كانت 640)
    ZONE_MAX_PTS = 120000        # سقف نقاط المربّع الواحد (كان 26 ألفاً)

    # ------------------------------------------------------------------ setup
    def __init__(self, quality: str = "fast", moge_factory=None,
                 cam_height_m: float = None):
        super().__init__(quality=quality, moge_factory=moge_factory,
                         cam_height_m=cam_height_m)
        self.sweep = True
        self.R0 = None
        self.C0 = np.zeros(3, np.float64)
        self.anchored = False
        self.level = 0
        self.zones: List[Dict] = []
        self.zones_total = 0
        self.zones_done = 0
        self.zone_busy = False
        self._zprev = None
        self.stable_n = 0
        self.move_n = 0
        self.last_motion = 0.0
        self.reset_flag = False
        self.finished = False
        self.scan_started = 0.0
        self.ref_depth = None
        self.scene = {}        # full-frame depth (alignment reference)
        self.level_stats = []        # [منجَز, إجمالي] لكل مستوى (تغطية تراكمية)
        self.vis = {}                # visible-extent stats (fixed camera)
        self.planes = []             # measured wall planes (Manhattan frame)
        self.floor_raw = None        # الأرضية (وحدات الخريطة) عند قفل المقياس
        self.rect_base = None        # مستطيل الأرضية الأساسي (من المسحة الكاملة)
        self.ceil_raw = None         # أول سقف موثوق (كي لا يرتفع مع كل تحديث)
        self._build_zones(0)

    def _build_zones(self, level: int) -> None:
        cols, rows = self.LEVELS[level]
        ov = self.ZONE_OVERLAP
        zs = []
        for r in range(rows):
            for c in range(cols):
                zs.append({
                    "x0": max(0.0, c / cols - ov / (2 * cols)),
                    "y0": max(0.0, r / rows - ov / (2 * rows)),
                    "x1": min(1.0, (c + 1) / cols + ov / (2 * cols)),
                    "y1": min(1.0, (r + 1) / rows + ov / (2 * rows)),
                    "state": 0,          # 0 pending · 1 running · 2 done
                })
        self.zones = zs
        self.level = level
        self.zones_total = len(zs)
        self.zones_done = 0          # تقدّم هذا المستوى (يبدأ من صفر لكل مستوى)
        # عدّاد تراكمي: التغطية لا تنقص أبداً عند الانتقال لمستوى أدقّ
        if not hasattr(self, "level_stats") or self.level_stats is None:
            self.level_stats = []
        self.level_stats = self.level_stats[:level] + [[0, len(zs)]]

    # ------------------------------------------------------------------ state
    def _clear_map(self) -> None:
        self.map_p = np.zeros((0, 3), np.float32)
        self.map_c = np.zeros((0, 3), np.uint8)
        self.map_n_vec = np.zeros((0, 3), np.float32)
        self.map_n = 0
        self.voxels = {}
        self.support = set()
        self.pending = []
        self.room = type(self.room)() if self.room is not None else None
        self.scale = 1.0
        self.scale_locked = False
        self.floor_raw = None
        self.rect_base = None
        self.ceil_raw = None
        self.levelled = False
        self.G = np.eye(3)
        self.origin = np.zeros(3)
        self.ref_depth = None
        self.level_stats = [[0, len(self.zones)]] if getattr(self, "zones", None) else []

    # --------------------------------------------------------------- motion
    def _motion(self, gray: np.ndarray) -> float:
        """Median LK displacement (px, 320-wide grid) between the last two frames."""
        h = max(1, int(320 * gray.shape[0] / gray.shape[1]))
        g = cv2.resize(gray, (320, h), interpolation=cv2.INTER_AREA)
        if self._zprev is None or self._zprev.shape != g.shape:
            self._zprev = g
            return 0.0
        ys, xs = np.mgrid[24:g.shape[0] - 24:32, 24:g.shape[1] - 24:32]
        p0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
        if len(p0) < 8:
            self._zprev = g
            return 0.0
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self._zprev, g, p0, None,
                                             winSize=(21, 21), maxLevel=3)
        self._zprev = g
        if p1 is None:
            return 0.0
        ok = st.reshape(-1) > 0
        if ok.sum() < 6:
            return 0.0
        d = np.linalg.norm(p1.reshape(-1, 2)[ok] - p0.reshape(-1, 2)[ok], axis=1)
        return float(np.median(d))

    # ----------------------------------------------------------------- ingest
    def ingest(self, jpeg: bytes, alpha: float, beta: float, gamma: float) -> Dict:
        t_frame = time.time()
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "error": "تعذّر فك الإطار"}
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if w > self.WORK_W:
            img = cv2.resize(img, (self.WORK_W, int(round(h * self.WORK_W / w))),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        if self.w == 0:
            self.w, self.h = w, h
            self.fx = 0.78                      # ~66° hfov, same prior as LIVE
            self.fy = self.fx * self.w / self.h
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        motion = self._motion(gray)

        with self.lock:
            self.frames_in += 1
            dt = max(1e-3, t_frame - self.last_frame_t) if self.last_frame_t else 0.0
            self.last_frame_t = t_frame
            self.last_motion = motion
            if motion <= self.STABLE_PX:
                self.stable_n += 1
                self.move_n = 0
            else:
                self.move_n += 1
                self.stable_n = 0

            status = "waiting"
            if not self.anchored:
                # two still frames are enough to fix the camera in place
                if self.stable_n >= 2:
                    self.R0 = rotation_from_orientation(alpha, beta, gamma)
                    self.C0 = np.zeros(3, np.float64)
                    self.anchored = True
                    self.scan_started = time.time()
                    self._build_zones(0)
                    self._clear_map()
                    self._note("تم تثبيت الكاميرا — بدأ المسح المتوسّع")
                    status = "anchored"
                else:
                    status = "stabilising"
            else:
                status = "scanning"

            if self.anchored and self.move_n >= self.MOVE_RESET:
                # the camera was moved while scanning → the anchor is worthless
                self.anchored = False
                self.reset_flag = True
                self._clear_map()
                self._build_zones(0)
                self.kf_error = "تحرّك الهاتف — أعد تثبيته في مكانه ليبدأ المسح من جديد"
                self._note("إعادة إرساء: تحرّك الهاتف")
                status = "reanchor"

            # one square at a time, in a background thread
            if (self.anchored and not self.zone_busy and self.move_n < 2
                    and self.stable_n >= 1):
                zi = next((i for i, z in enumerate(self.zones) if z["state"] == 0), None)
                if zi is not None:
                    self.zones[zi]["state"] = 1
                    self.zone_busy = True
                    threading.Thread(target=self._zone_job, args=(zi, img.copy()),
                                     daemon=True).start()
                    status = "scanning"
                elif self.anchored and not self.finished:
                    self.finished = True
                    self._note("اكتمل المسح — كل مربّعات المشهد ممسوحة")
                    status = "done"

            room = self.room.as_dict() if self.room is not None else {}
            if self.vis:
                room = dict(room)
                room.update({
                    "ok": bool(self.vis.get("ok")),
                    "width": self.vis.get("width", room.get("width", 0.0)),
                    "depth": self.vis.get("depth", room.get("depth", 0.0)),
                    "height": self.vis.get("height") or room.get("height", 0.0),
                    "walls": self.vis.get("walls", 0),
                    "area": self.vis.get("area", 0.0),
                })
            out = {
                "ok": True,
                "mode": "sweep",
                "status": status,
                "anchored": bool(self.anchored),
                "motion": round(float(motion), 2),
                "map": self.map_n,
                "level": int(self.level),
                "zones": [dict(z) for z in self.zones],
                "zonesDone": int(self.zones_done),
                "zonesTotal": int(self.zones_total),
                "coverage": round(100.0 * sum(a for a, _ in self.level_stats)
                                  / max(1, sum(b for _, b in self.level_stats)), 1),
                "zonesAllDone": int(sum(a for a, _ in self.level_stats)),
                "zonesAllTotal": int(sum(b for _, b in self.level_stats)),
                "room": room,
                # الأبعاد تُعرَض فقط إذا جاءت من مستويات جدران حقيقية
                # (وإلا يظهر «المدى الممسوح» بصدق بدل أرقام مُلفَّقة)
                "roomTrusted": bool((self.vis or {}).get("ok")),
                "vis": self.vis,
                "scale": round(float(self.scale), 3),
                "pose": [round(float(v), 3) for v in (self.G @ self.C0) * self.scale],
                "fwd": [round(float(v), 3) for v in (-(self.G @ self.R0)[:, 2])] if self.R0 is not None else [0, 0, -1],
                "added": self._take_pending(),
                "reset": bool(self.reset_flag),
                "elapsed": round(time.time() - self.started, 1),
                "log": self.log[-3:],
                "err": self.kf_error or None,
            }
            self.reset_flag = False
        return out

    # ------------------------------------------------ plane-accurate measuring
    def _room_from_measure(self) -> None:
        """حوّل نتائج القياس إلى RoomModel (يستخدمه التصدير والواجهة)."""
        v = self.vis or {}
        rm = self.room
        if rm is None:
            rm = self.room = RoomModel()
        rm.floor_y = v.get("floor") if v.get("floor") is not None else rm.floor_y
        rm.ceil_y = v.get("ceil") if v.get("ceil") is not None else rm.ceil_y
        rm.width = float(v.get("width") or 0.0)      # مضروبة بالمقياس مسبقاً
        rm.depth = float(v.get("depth") or 0.0)
        rm.walls = int(v.get("walls") or 0)
        rm.area = float(v.get("area") or 0.0)
        rm.perimeter = 2.0 * (rm.width + rm.depth)
        rm.center_x = float((v.get("center") or [0, 0])[0])
        rm.center_z = float((v.get("center") or [0, 0])[1])
        rm.axis_yaw = float(v.get("axisYaw") or 0.0)
        rm.coverage = float(min(1.0, (v.get("quality") or {}).get("floorInlierPct", 0) / 100.0 * 2.0))
        rm.ok = bool(v.get("ok"))

    def _measure(self) -> Dict:
        """قياس هندسي دقيق: مستويات الأرضية/السقف/الجدران ثم الأبعاد الحقيقية.

        الطريقة (كما في أدبيات معايرة العمق الأحادي):
          1. تسوية الجاذبية (G) من أنظمة النقاط.
          2. **الأرضية/السقف**: المود (bin=2سم) في توزيع ارتفاعات النقاط الأفقية،
             مع أولوية «الأرضية = أخفض مستوى قوي».
          3. **المقياس المترِي**: α = ارتفاع الكاميرا ÷ |مسافة مستوى الأرضية|
             (وهو نفس قانون معايرة المستوى المستخدم في MonoPP/DepthP+P).
          4. **الجدران**: طيّ اتجاهات النواظم على 0..90° → محور المكان، ثم مود
             للإزاحات (bin=2سم) لكل محور → مستويات جدران منفصلة.
          5. الأبعاد من **مسافات المستويات** لا من امتداد السحابة (أدق وأنظف)،
             والمساحة/المحيط منها، مع مؤشرات جودة (دعم كل مستوى ورمزي RMS).
        """
        with self.lock:
            if self.map_n < 800:
                return {}
            G = self.G
            P = self.map_p.astype(np.float64) @ G.T
            N = self.map_n_vec.astype(np.float64) @ G.T
        # نقاط شاذّة (سماء/نافذة/انزلاق عمق) تُفسد كل القياسات → تُقصى أولاً
        r = np.linalg.norm(P, axis=1)
        lim = max(6.0, float(np.percentile(r, 97)) * 2.5)
        keep = (r < lim) & (np.abs(P[:, 1]) < 40.0)
        if int(keep.sum()) > 800 and not keep.all():
            P, N = P[keep], N[keep]
        n = len(P)
        nn = np.linalg.norm(N, axis=1)
        hn = nn > 0.5
        up = np.zeros(n)
        up[hn] = N[hn, 1] / nn[hn]
        horiz = np.abs(up) > 0.80
        vert = np.abs(up) < 0.30

        def _mode(vals, lo=None, hi=None, bin_w=0.02):
            """أقوى مود في توزيع قيم (مع حدّ اختياري)."""
            v = vals
            if lo is not None:
                v = v[v >= lo]
            if hi is not None:
                v = v[v <= hi]
            if len(v) < 40:
                return None, 0
            e = np.arange(v.min(), v.max() + bin_w, bin_w)
            if len(e) < 3:
                return float(np.median(v)), len(v)
            h, edges = np.histogram(v, e)
            i = int(np.argmax(h))
            sel = v[(v >= edges[i]) & (v <= edges[i + 1])]
            return float(np.median(sel)) if len(sel) else None, int(h[i])

        # ---- 1. الأرضية والسقف من مدرّج الارتفاعات (بعد تسوية الجاذبية) ----
        # الجدران تُوزَّع على مدى الارتفاع، أما الأرضية والسقف فتصنعان قمتين
        # حادّتين في مدرّج y — لذلك تُستخرجان من *المواضع* لا من النواظم
        # (نواظم خريطة عمق أحادية مشوّشة وغير موثوقة).
        floor_y = ceil_y = None
        floor_sup = ceil_sup = 0
        ys_all = P[:, 1]
        y_lo, y_hi = float(ys_all.min()), float(ys_all.max())
        if y_hi - y_lo > 0.25 and len(ys_all) > 600:
            bw = 0.02
            nb = max(6, int((y_hi - y_lo) / bw) + 1)
            hist, edges = np.histogram(ys_all, bins=nb, range=(y_lo, y_hi))
            hist = hist.astype(np.float64)
            sm = np.convolve(hist, np.ones(3) / 3.0, mode="same")
            thr = max(0.035 * len(ys_all), 30.0)
            peaks = [(sm[i], 0.5 * (edges[i] + edges[i + 1])) for i in range(1, len(sm) - 1)
                     if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= thr]
            peaks.sort(key=lambda t: t[1])
            if peaks:
                # الأرضية: أخفض قمة قوية. بعد قفل المقياس نُثبّتها على القيمة
                # التي قُفل بها (كي لا تتحرّك الأبعاد بين تحديثين).
                if self.scale_locked and self.floor_raw is not None:
                    floor_y = self.floor_raw
                    floor_sup = int(peaks[0][0])
                else:
                    floor_y = float(peaks[0][1]); floor_sup = int(peaks[0][0])
                    if floor_y > -0.10:                 # الكاميرا فوق الأرضية
                        floor_y, floor_sup = None, 0
                # السقف: أعلى قمة تبعد عن الأرضية مسافة ارتفاع منطقية
                cand_ceil = [p for p in peaks if floor_y is not None
                             and p[1] - floor_y > 0.55 * abs(floor_y)]
                if cand_ceil:
                    ceil_y = float(cand_ceil[-1][1]); ceil_sup = int(cand_ceil[-1][0])
                elif floor_y is not None and len(ys_all) > 2000:
                    hi_p = float(np.percentile(ys_all, 99.5))
                    if hi_p - floor_y > 0.55 * abs(floor_y):
                        ceil_y = hi_p; ceil_sup = 0

                # تثبيت السقف: أول قياس موثوق يبقى، وما بعده يُصحّح ±15% فقط
        if ceil_y is not None:
            if self.ceil_raw is None:
                if floor_y is not None:
                    self.ceil_raw = float(ceil_y)
            else:
                ceil_y = float(min(max(ceil_y, 0.85 * self.ceil_raw), 1.15 * self.ceil_raw))

        # ---- 2. المقياس المترِي: α = ارتفاع الكاميرا ÷ مسافة الأرضية -------
        locked_now = False
        if not self.scale_locked:
            # القفل يحتاج خريطة ناضجة وأرضية موثوقة (دعم ≥ 8% من النقاط)
            if (floor_y is not None and self.cam_height_m
                    and -3.0 < floor_y < -0.30
                    and floor_sup >= max(400, 0.05 * n) and self.map_n >= 3000):
                k = float(self.cam_height_m) / (-floor_y)
                if 0.25 < k < 8.0:
                    self.scale = k
                    self.scale_locked = True
                    self.floor_raw = float(floor_y)
                    locked_now = True
                    self.reset_flag = True
                    self._note("معايرة المقياس: ×%.3f (الأرضية %.2f م · حامل %.2f م)"
                               % (self.scale, floor_y, self.cam_height_m))
        sc = float(self.scale)
        Pw = P * sc

        # ---- 3. محور المكان + مستويات الجدران -----------------------------
        # النواظم من خريطة عمق أحادية مشوّشة، لذا نستخرج اتجاه الجدران من
        # *مواضع* النقاط: تدوير الأرضية بزاوية θ وجعل المدرّج (3 سم) أحدّ ما
        # يمكن = الجدران متوازية مع المحور (تحويل هيو مبسّط). أدق بكثير من
        # الاعتماد على النواظم وحدها.
        axis_yaw = 0.0
        wall_planes: List[Dict] = []
        # نقاط «الجدران»: فوق الأرضية وتحتها بمسافة معقولة (نستثني الأرضية/السقف)
        if floor_y is not None:
            top = (ceil_y - 0.15) if ceil_y is not None else (floor_y + 1.8 * abs(floor_y))
            band = (P[:, 1] > floor_y + 0.18) & (P[:, 1] < top)
        else:
            band = np.abs(up) < 0.55 if int(horiz.sum()) > 200 else np.ones(n, bool)
        body_idx = np.where(band)[0]
        planes_ok = False
        if len(body_idx) > 600:
            xz = P[body_idx][:, [0, 2]]
            best = (-1.0, 0.0)
            bin_w = 0.03
            for deg in np.arange(0.0, 90.0, 1.5):
                a = math.radians(deg)
                ca, sa = math.cos(a), math.sin(a)
                u = xz[:, 0] * ca + xz[:, 1] * sa
                v = -xz[:, 0] * sa + xz[:, 1] * ca
                sh = []
                for arr in (u, v):
                    lo, hi = arr.min(), arr.max()
                    if hi - lo < 0.3:
                        sh.append(0.0)
                        continue
                    h = np.histogram(arr, bins=int((hi - lo) / bin_w) + 1)[0].astype(np.float64)
                    p_ = h / max(1.0, h.sum())
                    sh.append(float((p_ ** 2).sum()))     # حدّة التوزيع
                # المحوران معاً يجب أن يكونا حادّين (وإلا انقسم جدار واحد لقمتين)
                score = min(sh)
                if score > best[0]:
                    best = (score, deg)
            axis_yaw = math.radians(best[1])
            planes_ok = True

        if planes_ok:
            ca, sa = math.cos(-axis_yaw), math.sin(-axis_yaw)
            Pm = P[body_idx][:, [0, 2]] @ np.array([[ca, -sa], [sa, ca]]).T
            yh_all = P[body_idx][:, 1]
            for ax in (0, 1):
                vals = Pm[:, ax]
                lo, hi = np.percentile(vals, 0.5), np.percentile(vals, 99.5)
                nb = max(4, int((hi - lo) / 0.03) + 1)
                hist, edges = np.histogram(vals, bins=nb, range=(lo, hi))
                hist = hist.astype(np.float64)
                smooth = np.convolve(hist, np.ones(3) / 3.0, mode="same")
                thr = max(6.0, 0.10 * float(smooth.max()))
                cand = []
                for i in range(2, len(smooth) - 2):
                    if smooth[i] == smooth[i - 2:i + 3].max() and smooth[i] > thr:
                        off = 0.5 * (edges[i] + edges[i + 1])
                        sel = np.abs(vals - off) < 0.10
                        if sel.sum() < 80:
                            continue
                        lat = Pm[sel, 1 - ax]
                        span = float(np.percentile(lat, 98) - np.percentile(lat, 2))
                        ycv = yh_all[sel]
                        vspan = float(np.percentile(ycv, 95) - np.percentile(ycv, 5))
                        # طول الجدار يجب أن يكون أكبر من ارتفاعه المعتاد
                        if span < 0.5 or vspan < 0.35:
                            continue
                        if not (np.percentile(vals, 1) - 0.15 < off < np.percentile(vals, 99) + 0.15):
                            continue
                        cand.append({
                            "axis": int(ax),
                            "offset": float(off),
                            "sign": float(np.sign(np.median(Pm[sel, ax] - 0) or 1.0)),
                            "lo": float(np.percentile(lat, 2)),
                            "hi": float(np.percentile(lat, 98)),
                            "y0": float(np.percentile(ycv, 2)),
                            "y1": float(np.percentile(ycv, 98)),
                            "length": span, "height": vspan,
                            "points": int(sel.sum()),
                            "support": int(hist[max(0, i - 1):i + 2].sum()),
                        })
                # أقوى مستويين متباعدين على هذا المحور
                cand.sort(key=lambda w: -w["points"])
                keep: List[Dict] = []
                for w in cand:
                    if all(abs(w["offset"] - k["offset"]) > 0.35 for k in keep):
                        keep.append(w)
                    if len(keep) == 2:
                        break
                wall_planes.extend(keep)
        # ---- 4. مستطيل الأرضية (أدقّ وأصدق من الجدران عند تشوّه العمق) ------
        xz = (Pw[band][:, [0, 2]] if (floor_y is not None and int(band.sum()) > 400)
              else Pw[:, [0, 2]])
        rect = None
        if len(xz) > 400:
            best = None
            for deg in np.arange(0.0, 90.0, 1.0):
                a = math.radians(deg)
                ca, sa = math.cos(a), math.sin(a)
                u = xz[:, 0] * ca + xz[:, 1] * sa
                v = -xz[:, 0] * sa + xz[:, 1] * ca
                u0, u1 = np.percentile(u, 1), np.percentile(u, 99)
                v0, v1 = np.percentile(v, 1), np.percentile(v, 99)
                area = max(0.0, (u1 - u0)) * max(0.0, (v1 - v0))
                if best is None or area < best[0]:
                    best = (area, deg)
            _, deg = best
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            u = xz[:, 0] * ca + xz[:, 1] * sa
            v = -xz[:, 0] * sa + xz[:, 1] * ca
            u0, u1 = float(np.percentile(u, 1)), float(np.percentile(u, 99))
            v0, v1 = float(np.percentile(v, 1)), float(np.percentile(v, 99))
            cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            rect = {
                "w": round(u1 - u0, 2), "d": round(v1 - v0, 2),
                "cx": round(cu * ca - cv * sa, 2), "cz": round(cu * sa + cv * ca, 2),
                "yaw": round(deg, 1),
            }
            # المسحة الكاملة (المستوى 1) هي الأدقّ: نثبّتها ونتيح تحسيناً محدوداً
            # فقط، كي لا تتضخّم الأبعاد عند إضافة مربّعات ضعيفة العمق.
            if self.rect_base is None and self.level <= 0:
                self.rect_base = dict(rect)
            elif self.rect_base is not None:
                b = self.rect_base
                rect["w"] = round(min(max(rect["w"], 0.85 * b["w"]), 1.20 * b["w"]), 2)
                rect["d"] = round(min(max(rect["d"], 0.85 * b["d"]), 1.20 * b["d"]), 2)

        # المسافات بين مستويات الجدران (تُستخدم إن كانت متوافقة مع المستطيل)
        def _span(ax):
            offs = [w["offset"] for w in wall_planes if w["axis"] == ax]
            if len(offs) >= 2:
                a_, b_ = min(offs), max(offs)
                if b_ - a_ > 0.8:
                    return float(b_ - a_), len(offs)
            return None, len(offs)

        span_x, n_x = _span(0)
        span_z, n_z = _span(1)
        width = float(span_x) * sc if span_x else 0.0
        depth = float(span_z) * sc if span_z else 0.0
        if rect:
            # الجدران المقيسة تُقبل فقط إذا وافقت مستطيل الأرضية (±25%)
            if width and abs(width - rect["w"]) > 0.25 * rect["w"]:
                width = 0.0
            if depth and abs(depth - rect["d"]) > 0.25 * rect["d"]:
                depth = 0.0
        height = float(ceil_y - floor_y) * sc if (floor_y is not None and ceil_y is not None) else 0.0

        # المسافة من الكاميرا إلى الجدران المقيسة (قياس حقيقي دائماً)
        cam_to = {}
        for ax, axis_name in ((0, "x"), (1, "z")):
            offs = [w["offset"] for w in wall_planes if w["axis"] == ax]
            if offs:
                cam_to[axis_name] = round(min(abs(o) for o in offs) * sc, 2)

        # ---- 5. visible extent + camera-side centre -----------------------
        G2 = Pw[:, [0, 2]]
        c2 = G2.mean(axis=0)
        Q = G2 - c2
        try:
            wv, V = np.linalg.eigh(Q.T @ Q)
            o = np.argsort(wv)[::-1]
            eu = float(np.percentile(Q @ V[:, o[0]], 98) - np.percentile(Q @ V[:, o[0]], 2))
            ev = float(np.percentile(Q @ V[:, o[1]], 98) - np.percentile(Q @ V[:, o[1]], 2))
        except Exception:
            eu = ev = 0.0
        far = float(np.percentile(np.linalg.norm(Q, axis=1), 98)) if len(Q) else 0.0

        # عدد اتجاهات الجدران المكتشفة (لا أكثر من محورين عموديين)
        wall_dirs = len({w["axis"] for w in wall_planes})

        self.planes = wall_planes
        # «مقيس وموثوق» = أرضية + سقف + ارتفاع منطقي + محور واحد على الأقل بين
        # جدارين متوازيين. المحور الذي لا يرى الجدار المقابل يبقى «مدى مرئي».
        ok = bool(floor_y is not None and ceil_y is not None and 1.2 < height < 6.0
                  and rect is not None and rect["w"] > 1.0 and rect["d"] > 1.0)
        return {
            "extent": [round(max(eu, ev), 2), round(min(eu, ev), 2)],
            "floor": None if floor_y is None else round(floor_y * sc, 3),
            "ceil": None if ceil_y is None else round(ceil_y * sc, 3),
            "height": round(height, 3) if height else None,
            "width": round(rect["w"], 3) if rect else round(width, 3),
            "depth": round(rect["d"], 3) if rect else round(depth, 3),
            "spanX": round(width, 3) if width else None,
            "spanZ": round(depth, 3) if depth else None,
            "rect": rect,
            "area": round((rect["w"] * rect["d"]) if rect else width * depth, 2),
            "camToWall": cam_to,
            "walls": int(len(wall_planes)), "wallDirs": int(wall_dirs),
            "far": round(far, 2),
            "center": [rect["cx"] if rect else round(float(c2[0]), 2),
                       rect["cz"] if rect else round(float(c2[1]), 2)],
            "axisYaw": round(math.degrees(axis_yaw), 2),
            "src": ["planes" if span_x else "rect", "planes" if span_z else "rect"],
            "axisWalls": [int(n_x), int(n_z)],
            "quality": {
                "floorSupport": int(floor_sup), "ceilSupport": int(ceil_sup),
                "planes": len(wall_planes),
                "floorInlierPct": round(100.0 * floor_sup / max(1, int(horiz.sum())), 1),
            },
            "ok": ok, "points": int(self.map_n), "scale": round(sc, 4),
            # دقة مقياس أحادي الكاميرا ≈ ±25% قبل المعايرة اليدوية
            "uncertainty": (0.25 if sc != 1.0 else 0.35),
            "locked": bool(locked_now),
        }

    # ------------------------------------------------------- معايرة بمرجع حقيقي
    def calibrate_reference(self, p1, p2, real_m: float) -> Dict:
        """معايرة المقياس المترِي بمرجع حقيقي واحد (أدبيات العمق الأحادي:

        «طول معروف واحد يصحّح معظم الإخفاقات» — لأن 79% من أخطاء النماذج
        المتريّة خطأ في المقياس العام لا في البنية). المدخل: نقرتان على
        الصورة بإحداثيات مُعيَّرة [0..1] + الطول الحقيقي بينهما بالأمتار.
        """
        try:
            u1, v1 = float(p1[0]), float(p1[1])
            u2, v2 = float(p2[0]), float(p2[1])
            real_m = float(real_m)
        except Exception:
            return {"ok": False, "error": "إدخال غير صالح"}
        if not (0.0 <= u1 <= 1.0 and 0.0 <= v1 <= 1.0
                and 0.0 <= u2 <= 1.0 and 0.0 <= v2 <= 1.0):
            return {"ok": False, "error": "النقاط خارج الإطار"}
        if not (0.05 <= real_m <= 200.0):
            return {"ok": False, "error": "الطول المرجعي غير منطقي"}
        with self.lock:
            depth = getattr(self, "ref_depth", None)
            if depth is None or not self.w or not self.h:
                return {"ok": False, "error": "لا توجد خريطة عمق بعد — امسح لحظة أولاً"}
            W, H = int(self.w), int(self.h)

            def _pix(u_n, v_n):
                x = int(round(np.clip(u_n, 0.0, 1.0) * (W - 1)))
                y = int(round(np.clip(v_n, 0.0, 1.0) * (H - 1)))
                # نأخذ أعمق/أقرب قيمة سليمة حول النقرة (5×5) لتجاوز الحدود
                win = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                win = win[np.isfinite(win) & (win > 0.05)]
                if win.size == 0:
                    return None
                Z = float(np.median(win))
                uu = (x + 0.5) / W - 0.5
                vv = (y + 0.5) / H - 0.5
                return np.array([uu / float(self.fx) * Z,
                                 -vv / float(self.fy) * Z, -Z], np.float64)

            a, b = _pix(u1, v1), _pix(u2, v2)
            if a is None or b is None:
                return {"ok": False, "error": "إحدى النقطتين بلا عمق صالح (سماء/زجاج؟)"}
            R0 = np.asarray(self.R0, np.float64)
            dist_scene = float(np.linalg.norm(R0 @ (b - a)))
            if dist_scene < 1e-6:
                return {"ok": False, "error": "النقطتان متطابقتان — اختر نقطتين متباعدتين"}
            measured_m = dist_scene * float(self.scale)
            factor = real_m / max(measured_m, 1e-6)
            if not (0.45 <= factor <= 2.2):
                return {"ok": False,
                        "error": "الفرق كبير جداً (×%.2f) — تأكد من المرجع أو اختر "
                                 "نقطتين أوضح" % factor}
            old_scale = float(self.scale)
            self.scale = old_scale * factor
            self.scale_src = "reference"
            # المستطيل المخزَّن مُقيَّم بالمتر قبل التصحيح ⇒ نُعيد تقييمه، وإلا
            # قيّدت هامشُ [0.85..1.20] الأبعادَ على المقياس القديم.
            if isinstance(getattr(self, "rect_base", None), dict):
                b = dict(self.rect_base)
                for k in ("w", "d", "cx", "cz"):
                    if isinstance(b.get(k), (int, float)):
                        b[k] = round(float(b[k]) * factor, 3)
                self.rect_base = b
            self.calib = {"measured": round(measured_m, 4), "real": round(real_m, 4),
                          "factor": round(factor, 4),
                          "scale": round(float(self.scale), 5)}
            self._note("معايرة بمرجع %.2f م: قياس النموذج كان %.2f م ⇒ تصحيح ×%.3f"
                       % (real_m, measured_m, factor))
            self.vis = self._measure()
            self._room_from_measure()
            return dict(self.calib, ok=True)

    # ---------------------------------------------------------------- expand
    def expand(self) -> Dict:
        """Go one level finer (2×2 → 3×3 → 4×4) on demand."""
        with self.lock:
            if self.level + 1 >= len(self.LEVELS):
                return {"ok": False, "error": "وصلت لأقصى مستوى تفصيل", "level": self.level}
            self._build_zones(self.level + 1)
            self.finished = False
            self._note("توسيع التفصيل إلى المستوى %d (%d×%d)"
                       % (self.level + 1, self.LEVELS[self.level][0], self.LEVELS[self.level][1]))
            return {"ok": True, "level": self.level, "zones": len(self.zones)}

    # ------------------------------------------------------------- zone job
    def _zone_job(self, zi: int, img: np.ndarray) -> None:
        t0 = time.time()
        try:
            z = self.zones[zi]
            H, W = img.shape[:2]
            x0 = int(z["x0"] * W); x1 = int(math.ceil(z["x1"] * W))
            y0 = int(z["y0"] * H); y1 = int(math.ceil(z["y1"] * H))
            x1 = min(W, max(x0 + 16, x1)); y1 = min(H, max(y0 + 16, y1))
            crop = img[y0:y1, x0:x1]

            pred = self._moge_predictor()
            loaded = (bool(self._moge_ran)
                      or getattr(pred, "_session", None) is not None)
            need = self.MEM_FLOOR_WARM_MB if loaded else self.MEM_FLOOR_MB
            zdim, ztok = self.ZONE_DIM, self.ZONE_TOKENS
            avail = _mem_available_mb()
            if avail < need:
                import gc as _gc
                _gc.collect()
                avail = _mem_available_mb()
            if avail < need:
                # تراجعٌ متدرّج بدل التجاهل: مربّع بدقّة أقلّ خير من صفر نتيجة
                if avail >= max(90.0, 0.35 * need):
                    zdim = max(224, int(self.ZONE_DIM * 0.65))
                    ztok = max(420, int(self.ZONE_TOKENS * 0.6))
                    self._note("ذاكرة ضيّقة (%.0f م.ب) — هذا المربّع بدقّة مخفّضة"
                               % avail)
                else:
                    z["state"] = 0
                    self.kf_retry_after = time.time() + 1.5
                    self.kf_error = "الذاكرة ضيّقة — تأجيل مربّع من المشهد"
                    return

            geom = pred.infer_view(crop, view_id=self.kf_count,
                                   work_max_dim=zdim,
                                   num_tokens=ztok)
            self._moge_ran = True
            depth = geom.depth_m.astype(np.float32)
            valid = (geom.valid_mask & (~geom.bridge_mask))
            if int(valid.sum()) < 400:
                z["state"] = 2
                self._note(f"مربّع {zi + 1}: لا عمق صالح")
                return
            hh, ww = depth.shape
            # ---- align this square to the full-frame pass ------------------
            # every crop is inferred on its own, so MoGe returns a slightly
            # different metric scale per square; the overlap with the global
            # depth map fixes that with one median ratio (no seams, and the
            # Manhattan fit of the room stays clean).
            full_pass = (x0 <= 1 and y0 <= 1 and x1 >= W - 1 and y1 >= H - 1)
            if not full_pass and self.ref_depth is not None:
                xi = np.clip(x0 + ((np.arange(ww, dtype=np.float32) + 0.5)
                                   * (x1 - x0) / ww).astype(np.int32), 0, W - 1)
                yi = np.clip(y0 + ((np.arange(hh, dtype=np.float32) + 0.5)
                                   * (y1 - y0) / hh).astype(np.int32), 0, H - 1)
                ref = self.ref_depth[np.ix_(yi, xi)]
                okm = valid & np.isfinite(ref) & (ref > 0.2) & (depth > 0.2)
                if int(okm.sum()) > 200:
                    ratio = float(np.median(ref[okm] / depth[okm]))
                    if 0.65 < ratio < 1.55:
                        depth = depth * ratio
            elif full_pass:
                rd = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
                rv = cv2.resize(valid.astype(np.uint8), (W, H),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                rd[~rv] = 0.0
                self.ref_depth = rd
            # MoGe's focal is normalised by *this crop's* width → back to the
            # full-frame normalisation used by the rest of the engine
            if geom.fx and geom.fx > 0.2:
                fx_full = float(geom.fx) * ww / max(1, (x1 - x0))
                if 0.35 < fx_full < 1.6:
                    self.fx = 0.7 * self.fx + 0.3 * fx_full
                    self.fy = self.fx * self.w / max(1, self.h)
            fx, fy = float(self.fx), float(self.fy)

            # exact back-projection: crop pixel → full-frame normalised ray
            uu = ((x0 + (np.arange(ww, dtype=np.float32) + 0.5) * (x1 - x0) / ww) / W) - 0.5
            vv = ((y0 + (np.arange(hh, dtype=np.float32) + 0.5) * (y1 - y0) / hh) / H) - 0.5
            PM = np.stack([np.broadcast_to(uu[None, :] / fx * depth, (hh, ww)),
                           np.broadcast_to(-vv[:, None] / fy * depth, (hh, ww)),
                           -depth], axis=-1).astype(np.float32)
            Nrm = _normals_cam(PM, valid)[valid]
            P = PM[valid]
            ys, xs = np.nonzero(valid)
            cols = geom.img_rgb[ys, xs]
            step = max(1, len(P) // int(getattr(self, "ZONE_MAX_PTS", 60000)))
            P, cols, Nrm = P[::step], cols[::step], Nrm[::step]

            R0 = np.asarray(self.R0, np.float64)
            C0 = np.asarray(self.C0, np.float64)
            # نحفظ هذا العرض (بعده عن الصورة كاملة) لبناء السطح الصلب عند التصدير
            try:
                from .mesh_builder import view_pack
                self._store_mesh_view(view_pack(depth, valid, geom.img_rgb,
                                                fx, fy, R0, C0, u=uu, v=vv))
            except Exception:
                pass
            Pw = P.astype(np.float64) @ R0.T + C0
            Nw = Nrm.astype(np.float64) @ R0.T
            # ---- «يفهم قبل أن يسحب»: قراءة المشهد وتصنيفه (داخلي/شارع/خارجي) ----
            try:
                from .scene_understanding import understand_scene
                self.scene = understand_scene(
                    Pw, Nw, depth, valid, geom.img_rgb,
                    camera_height_hint=None, cam_pos=C0)
                if not self.scene.get("ok", True):
                    pass
            except Exception as _e:
                self.scene = {"kind": "unknown", "error": str(_e)[:120]}
            added = self._add_points(Pw, cols, Nw)
            del P, PM, Nrm
            sup = np.floor(Pw / 0.10).astype(np.int64)
            for i in range(0, len(sup), 3):
                self.support.add((int(sup[i, 0]), int(sup[i, 1]), int(sup[i, 2])))
            with self.lock:
                self.pending.append({"P": Pw.astype(np.float32), "C": cols})
                z["state"] = 2
                self.zones_done += 1
                try:
                    if self.level < len(self.level_stats):
                        self.level_stats[self.level][0] += 1
                except Exception:
                    pass
                self.kf_count += 1
                self.kf_error = ""
                self.vis = self._measure()
                self._room_from_measure()
                self._note(f"مربّع {zi + 1}/{len(self.zones)} (L{self.level + 1}): "
                           f"+{added:,} نقطة · {time.time() - t0:.1f}ث")
                print(f"[sweep] zone {zi + 1}/{len(self.zones)} L{self.level + 1}: "
                      f"+{added:,} pts in {time.time() - t0:.1f}s", flush=True)
                # level finished → move to a finer grid
                if all(zz["state"] == 2 for zz in self.zones):
                    if self.level + 1 < min(len(self.LEVELS), self.AUTO_LEVELS):
                        self._build_zones(self.level + 1)
                        self._note(f"توسيع التفصيل إلى المستوى {self.level + 1} "
                                   f"({self.LEVELS[self.level][0]}×{self.LEVELS[self.level][1]})")
                    else:
                        self.finished = True
                        self._note("اكتمل المسح — كل مربّعات المشهد ممسوحة")
                import gc
                gc.collect()
        except Exception as exc:                       # never kill the stream
            from .depth_moge2 import model_error_text
            self.kf_error = model_error_text(exc)
            self.kf_retry_after = time.time() + 1.5
            try:
                self.zones[zi]["state"] = 0
            except Exception:
                pass
            self._note(f"خطأ مربّع: {model_error_text(exc)}")
            print("[sweep] zone error:", exc, flush=True)
        finally:
            self.zone_busy = False
