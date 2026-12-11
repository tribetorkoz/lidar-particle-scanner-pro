#!/usr/bin/env python3
"""
scanner_engine/live_engine.py
-----------------------------
LIVE video reconstruction & scene understanding ("the room builds itself in
front of you").

Design follows the state of the art for CPU/phone deployments:

  * **Sparse keypoint localisation on every video frame** (fast frontend):
    the incoming frame is localised against the *metric map* built from
    keyframes — not chained frame-to-frame — which is what keeps drift down
    (see monocular-rgb-slam, SLAM-MER "sparse 3D-2D localization").
  * **Feed-forward metric depth only on keyframes** (backend thread):
    MoGe-2 runs ~2–3 s per keyframe in a worker thread while tracking keeps
    running at video rate (SLAM-MER / Mobile3DRecon hybrid design).
  * **Metric triangulation between keyframes** so the world keeps growing on
    every frame, not only every keyframe.
  * **Manhattan-world room interpretation**: gravity-aligned plane detection
    classifies floor / ceiling / walls / clutter and returns metric room
    dimensions, area and object boxes (Indoor Scan2BIM, Cambridge MW pipeline).

Everything here is testable without a camera: drive it with synthetic frames
(see tests/ground_truth_live.py).
"""

from __future__ import annotations

import base64
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .precision_engine import (
    backproject_gl,
    log_so3,
    solve_translation_known_R,
    normals_from_depth,
    exp_so3,
)
from .room_pipeline import rotation_from_orientation


# --------------------------------------------------------------------------- #
#  small helpers
# --------------------------------------------------------------------------- #
def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-9)
    b = b / max(np.linalg.norm(b), 1e-9)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else exp_so3(np.array([math.pi, 0.0, 0.0]))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _mem_available_mb() -> float:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 4096.0


def _k_of(w: int, h: int, fx: float, fy: float) -> np.ndarray:
    return np.array([[fx * w, 0.0, w * 0.5], [0.0, fy * h, h * 0.5], [0.0, 0.0, 1.0]])


def _quantize_points(P: np.ndarray, C: np.ndarray, origin: np.ndarray) -> Dict:
    """int16 millimetre delta encoding (compact enough for a phone link)."""
    q = np.round((P - origin[None, :]) * 1000.0).astype(np.int32)
    q = np.clip(q, -32000, 32000).astype(np.int16)
    buf = bytearray()
    buf += origin.astype(np.float32).tobytes()
    buf += q.tobytes()
    buf += C.astype(np.uint8).tobytes()
    return {"n": int(len(P)), "b64": base64.b64encode(bytes(buf)).decode("ascii")}



def _normals_cam(Pcam: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Normals straight from the point map (exact, no sign ambiguity).

    Pcam is the (H,W,3) GL camera-space point map; the normal is the cross
    product of the two screen-space tangents, oriented toward the camera.
    """
    H, W = valid.shape
    Tu = np.zeros_like(Pcam)
    Tv = np.zeros_like(Pcam)
    Tu[:, 1:-1] = Pcam[:, 2:] - Pcam[:, :-2]
    Tv[1:-1, :] = Pcam[2:, :] - Pcam[:-2, :]
    n = np.cross(Tu, Tv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    flip = np.sum(n * Pcam, axis=-1) > 0            # point it at the camera
    n[flip] *= -1.0
    n[(ln[..., 0] < 1e-9) | (~valid)] = 0.0
    return n.astype(np.float32)


def _point_map(depth: np.ndarray, fx: float, fy: float) -> np.ndarray:
    H, W = depth.shape
    u = (np.arange(W, dtype=np.float32) + 0.5) / W - 0.5
    v = (np.arange(H, dtype=np.float32) + 0.5) / H - 0.5
    uu, vv = np.meshgrid(u, v)
    d = depth.astype(np.float32)
    return np.stack([(uu / max(fx, 1e-6)) * d,
                     -(vv / max(fy, 1e-6)) * d,
                     -d], axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Manhattan-world scene interpretation
# --------------------------------------------------------------------------- #
@dataclass
class RoomModel:
    floor_y: float = 0.0
    ceil_y: float = 2.7
    width: float = 0.0
    depth: float = 0.0
    area: float = 0.0
    walls: int = 0
    axis_yaw: float = 0.0
    objects: List[Dict] = field(default_factory=list)
    coverage: float = 0.0
    perimeter: float = 0.0
    center_x: float = 0.0
    center_z: float = 0.0
    wall_list: List[Dict] = field(default_factory=list)
    ok: bool = False

    def as_dict(self) -> Dict:
        return {
            "floorY": round(self.floor_y, 3),
            "ceilY": round(self.ceil_y, 3),
            "height": round(max(0.0, self.ceil_y - self.floor_y), 3),
            "width": round(self.width, 3),
            "depth": round(self.depth, 3),
            "area": round(self.area, 2),
            "walls": int(self.walls),
            "axisYaw": round(math.degrees(self.axis_yaw), 1),
            "objects": self.objects,
            "coverage": round(self.coverage, 3),
            "perimeter": round(self.perimeter, 2),
            "center": [round(self.center_x, 3), round(self.center_z, 3)],
            "wallList": self.wall_list,
            "ok": bool(self.ok),
        }


def estimate_room(P: np.ndarray, N: np.ndarray, min_pts: int = 1200) -> RoomModel:
    """Gravity-aligned Manhattan interpretation of the live metric map.

    P, N : world points and normals (+Y is up; normals may be zero when they
           could not be observed — those points still count for geometry).
    Returns floor/ceiling height, room width & depth, wall list, area and the
    bounding boxes of clutter that is not part of the structure.
    """
    m = RoomModel()
    if len(P) < min_pts:
        return m
    nn = np.linalg.norm(N, axis=1)
    has_n = nn > 0.5
    if int(has_n.sum()) < 300:
        return m
    Pn = P[has_n].astype(np.float64)
    Nn = (N[has_n] / nn[has_n, None]).astype(np.float64)
    up = Nn[:, 1]
    horiz = np.abs(up) > 0.75
    vert = np.abs(up) < 0.35
    if int(horiz.sum()) < 120 or int(vert.sum()) < 120:
        return m

    # ---- floor & ceiling: the two dominant horizontal levels ----
    ys = Pn[horiz, 1]
    lo_q, hi_q = np.percentile(ys, 3), np.percentile(ys, 97)
    mid = 0.5 * (lo_q + hi_q)
    fl, ce = ys[ys < mid], ys[ys >= mid]
    if len(fl) < 40 or len(ce) < 40:
        return m
    floor_y = float(np.median(fl))
    ceil_y = float(np.median(ce))
    if ceil_y - floor_y < 0.7:
        return m
    m.floor_y, m.ceil_y = floor_y, ceil_y
    height = ceil_y - floor_y

    # ---- Manhattan axes from the vertical normals (full-length arrays!) ----
    nv = Nn[vert][:, [0, 2]]
    ang = np.arctan2(nv[:, 0], nv[:, 1])                  # -pi..pi
    hist, edges = np.histogram(((ang + np.pi) % np.pi), bins=72, range=(0, np.pi))
    if hist.sum() == 0:
        return m
    peak = (edges[int(np.argmax(hist))] + edges[1] / 2)
    axis = float(peak % (np.pi / 2.0))
    m.axis_yaw = axis
    ca, sa = math.cos(-axis), math.sin(-axis)
    Rz = np.array([[ca, -sa], [sa, ca]])
    Pm = P[:, [0, 2]].astype(np.float64) @ Rz.T            # ALL points, Manhattan frame
    Nmf = np.zeros((len(P), 2), np.float64)
    Nmf[has_n] = Nn[:, [0, 2]] @ Rz.T                      # known normals only
    vertf = np.zeros(len(P), bool)
    vertf[has_n] = vert

    # ---- walls: clusters of signed offsets along each axis ----
    walls = []
    for ax in (0, 1):
        sel = vertf & (np.abs(Nmf[:, ax]) > 0.86)
        if int(sel.sum()) < 120:
            continue
        off = Pm[sel, ax]
        sgn = np.sign(Nmf[sel, ax])
        for sgn_v in (1.0, -1.0):
            idx0 = np.where(sel)[0][sgn == sgn_v]
            if len(idx0) < 120:
                continue
            vals = np.sort(off[sgn == sgn_v])
            cuts = np.where(np.diff(vals) > 0.40)[0]
            for g in np.split(vals, cuts + 1):
                if len(g) < 120:
                    continue
                med = float(np.median(g))
                idx = idx0[np.abs(Pm[idx0, ax] - med) < 0.12]
                if len(idx) < 100:
                    continue
                lat = Pm[idx, 1 - ax]
                yh = P[idx, 1]
                walls.append({
                    "axis": int(ax), "side": "+" if sgn_v > 0 else "-",
                    "offset": med, "sign": float(sgn_v),
                    "length": float(np.percentile(lat, 98) - np.percentile(lat, 2)),
                    "height": float(np.percentile(yh, 95) - np.percentile(yh, 5)),
                    "points": int(len(idx)),
                })
    big = [w for w in walls if w["length"] > 0.55 and w["height"] > 0.45 * height]
    m.walls = len(big)

    # ---- room span per axis from the extreme wall planes ----
    for ax in (0, 1):
        offs = [w["offset"] for w in big if w["axis"] == ax]
        if len(offs) >= 2 and max(offs) - min(offs) > 0.6:
            span = max(offs) - min(offs)
        else:                                              # fall back on the cloud
            body = Pm[vertf, ax]
            span = float(np.percentile(body, 99) - np.percentile(body, 1))
        if ax == 0:
            m.width = float(span)
        else:
            m.depth = float(span)
    if m.width <= 0.3 or m.depth <= 0.3:
        return m
    m.width = float(min(m.width, 40.0))
    m.depth = float(min(m.depth, 40.0))
    m.area = m.width * m.depth
    m.perimeter = 2.0 * (m.width + m.depth)
    # room centre, back in the (gauged) world frame
    c_man = []
    for ax in (0, 1):
        offs = [w["offset"] for w in big if w["axis"] == ax]
        if offs:
            c_man.append(0.5 * (max(offs) + min(offs)))
        else:
            c_man.append(float(np.median(Pm[:, ax])))
    cw = np.array(c_man) @ Rz
    m.center_x, m.center_z = float(cw[0]), float(cw[1])

    # ---- what is structure and what is clutter ----
    structural = np.zeros(len(P), bool)
    structural |= (np.abs(P[:, 1] - m.floor_y) < 0.14) | (np.abs(P[:, 1] - m.ceil_y) < 0.14)
    for w in big:
        ax = w["axis"]
        structural |= np.abs(Pm[:, ax] - w["offset"]) < 0.16
    inside = (P[:, 1] > m.floor_y + 0.09) & (P[:, 1] < m.ceil_y - 0.09)
    clutter = inside & (~structural)
    if int(clutter.sum()) > 800:
        m.objects = _cluster_objects(P[clutter], P[clutter][:, 1])

    # ---- coverage: how much of the horizon has actually been seen ----
    cx = np.median(Pm[:, 0]); cz = np.median(Pm[:, 1])
    az = np.arctan2(Pm[:, 0] - cx, Pm[:, 1] - cz)
    bins = np.unique(((az + np.pi) / (2 * np.pi) * 12).astype(int) % 12)
    m.coverage = float(len(bins)) / 12.0

    m.wall_list = [{"len": round(w["length"], 2), "h": round(w["height"], 2),
                    "pts": w["points"]} for w in sorted(big, key=lambda w: -w["points"])[:8]]
    m.ok = m.walls >= 2
    return m


def _cluster_objects(Pc: np.ndarray, heights: np.ndarray, cell: float = 0.12,
                     min_cells: int = 24, max_objects: int = 12) -> List[Dict]:
    """Voxel connected components → bounding boxes of significant clutter."""
    if len(Pc) < 200:
        return []
    keys = np.floor(Pc / cell).astype(np.int64)
    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    lut = {tuple(k): i for i, k in enumerate(uniq)}
    n = len(uniq)
    label = -np.ones(n, dtype=np.int32)
    cur = 0
    from collections import deque
    for i in range(n):
        if label[i] >= 0:
            continue
        q = deque([i])
        label[i] = cur
        while q:
            j = q.popleft()
            cx, cy, cz = uniq[j]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        k = lut.get((cx + dx, cy + dy, cz + dz))
                        if k is not None and label[k] < 0:
                            label[k] = cur
                            q.append(k)
        cur += 1
    out = []
    cells_per = np.bincount(label, minlength=cur)
    for lab in np.argsort(-cells_per)[:max_objects]:
        if cells_per[lab] < min_cells:
            break
        sel = label[inv] == lab
        pts = Pc[sel]
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        dims = np.maximum(hi - lo, 0.02)
        if np.prod(dims) < 0.004 or np.max(dims) > 3.0:
            continue
        if int(pts.shape[0]) < 500:
            continue
        out.append({
            "box": [round(float(v), 3) for v in (lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])],
            "size": [round(float(d), 3) for d in dims],
            "points": int(sel.sum()),
        })
    out.sort(key=lambda o: -o["points"])
    return out[:8]


def _scale_room(m: RoomModel, k: float) -> RoomModel:
    """Return a copy of the room model in real metres."""
    if abs(k - 1.0) < 1e-6:
        return m
    return RoomModel(
        floor_y=m.floor_y * k, ceil_y=m.ceil_y * k,
        width=m.width * k, depth=m.depth * k, area=m.area * k * k,
        walls=m.walls, axis_yaw=m.axis_yaw,
        objects=[{"box": [round(v * k, 3) for v in o["box"]],
                  "size": [round(v * k, 3) for v in o["size"]],
                  "points": o["points"]} for o in m.objects],
        coverage=m.coverage, perimeter=m.perimeter * k,
        center_x=m.center_x * k, center_z=m.center_z * k,
        wall_list=[{"len": round(w["len"] * k, 2), "h": round(w["h"] * k, 2),
                    "pts": w["pts"]} for w in m.wall_list],
        ok=m.ok)


# --------------------------------------------------------------------------- #
#  the live session
# --------------------------------------------------------------------------- #
class LiveSession:
    """One phone stream. Everything is guarded by a single lock (short critical
    sections only — MoGe runs outside the lock in a background thread)."""

    KEYFRAME_ERR_PX = 42        # inliers needed to keep tracking a keyframe
    KEYFRAME_SHIFT = 0.25       # m  — promote a keyframe after this translation
    KEYFRAME_TURN = 12.0        # deg — …or this rotation
    # the worker now runs with swap available, so the floor only has to keep us
    # away from a hard OOM: cold = load + one inference, warm = activations only
    MEM_FLOOR_MB = 380          # cold start (model load included)
    MEM_FLOOR_WARM_MB = 90      # already-loaded session (arena reuse)
    KF_DIM = 336                # MoGe working size for a keyframe
    KF_TOKENS = 600
    # the very first keyframe runs while the phone is still "empty", so it uses
    # a cheaper pass: the map must light up within ~2-3 s, the metric quality
    # comes from the following keyframes (and from the PRO pass at /finish)
    KF_DIM_FIRST = 256
    KF_TOKENS_FIRST = 384
    KF_DB = 12                  # keyframes kept for relocalisation
    KF_COOLDOWN = 0.55          # s — minimum gap between keyframes
    MAP_VOXEL = 0.035           # m
    MAX_MAP = 900_000

    def __init__(self, quality: str = "fast", moge_factory=None,
                 cam_height_m: float = None):
        self.lock = threading.RLock()
        self.quality = quality
        self.w = 0
        self.h = 0
        self.fx = 0.9
        self.fy = 0.9

        self.pts: List[np.ndarray] = []
        self.cols: List[np.ndarray] = []
        self.nrms: List[np.ndarray] = []
        self.voxels: Dict[Tuple[int, int, int], int] = {}
        # 0.1 m support grid of *measured* (depth) points; triangulated points
        # far from any measured surface are floaters and are thrown away
        self.support: set = set()
        self.map_n = 0
        self.map_p = np.zeros((0, 3), np.float32)
        self.map_c = np.zeros((0, 3), np.uint8)
        self.map_n_vec = np.zeros((0, 3), np.float32)

        self.origin = np.zeros(3, np.float64)
        self.gravity_up = np.array([0.0, 1.0, 0.0])
        # gauge rotation (raw tracker frame → gravity-aligned world). The gyro
        # already gives an absolute frame, so this only trims a residual tilt;
        # it is applied on *read* so stored points/poses never disagree.
        self.G = np.eye(3)

        self.prev = None            # {gray, uv, R, C, t}
        self.prev2 = None
        self.kf = None              # newest keyframe (metric depth)
        self.kf_db: List[Dict] = [] # relocalisation database (last N keyframes)
        self.tracks: Optional[np.ndarray] = None   # world anchors tracked by LK
        self.kf_busy = False
        self.frames_in = 0
        self.kf_count = 0
        self.lost = 0
        self.started = time.time()
        self.last_frame_t = 0.0
        self.fps = 0.0
        self.room = RoomModel()
        # monocular metric depth has a small global scale error; the one number
        # a user always knows is how high they hold the phone, so the floor
        # distance fixes the scale (classic metric-scale prior)
        self.cam_height_m = float(cam_height_m) if cam_height_m else None
        self._moge_ran = False
        self.kf_retry_after = 0.0
        self.kf_error = ""
        self.kf_attempts = 0
        self.scale = 1.0
        self.scale_locked = False
        self.levelled = False
        self.kf_miss = 0
        self.kf_last = 0.0
        self.last_pose = None
        self.pending: List[Dict] = []   # point batches not yet shipped to the phone
        self.log: List[str] = []
        self.detector = cv2.ORB_create(nfeatures=700, scaleFactor=1.25, nlevels=6,
                                       fastThreshold=12, edgeThreshold=16)
        self.moge = None
        self._moge_factory = moge_factory

    # ------------------------------------------------------------------ utils
    def _note(self, msg: str) -> None:
        self.log.append(msg)
        self.log = self.log[-40:]

    def _moge_predictor(self):
        if self.moge is None:
            if self._moge_factory is not None:
                self.moge = self._moge_factory()
            else:
                from .depth_moge2 import MoGe2Predictor
                self.moge = MoGe2Predictor(num_tokens=1000)
        return self.moge

    def _add_points(self, Pw: np.ndarray, C: np.ndarray, Nw: np.ndarray,
                    max_new: int = 24_000) -> int:
        """Voxel-deduplicated insertion; returns how many points were added."""
        if len(Pw) == 0:
            return 0
        step = max(1, len(Pw) // max_new)
        Pw, C, Nw = Pw[::step], C[::step], Nw[::step]
        key = np.floor(Pw / self.MAP_VOXEL).astype(np.int64)
        newP, newC, newN = [], [], []
        vox = self.voxels
        for i in range(len(Pw)):
            k = (int(key[i, 0]), int(key[i, 1]), int(key[i, 2]))
            if k in vox:
                continue
            vox[k] = self.map_n + len(newP)
            newP.append(Pw[i]); newC.append(C[i]); newN.append(Nw[i])
        if not newP:
            return 0
        newP = np.asarray(newP, np.float32)
        self.map_p = np.concatenate([self.map_p, newP], axis=0)
        self.map_c = np.concatenate([self.map_c, np.asarray(newC, np.uint8)], axis=0)
        self.map_n_vec = np.concatenate([self.map_n_vec, np.asarray(newN, np.float32)], axis=0)
        self.map_n = len(self.map_p)
        if self.map_n > self.MAX_MAP:
            # **لا يُحذف أي جزء من المشهد**: تُخفَّض الكثافة نصفين بشكل منتظم
            # (ترتيب مكاني ثم أخذ نقطة من كل اثنتين) — النقاط القديمة تبقى
            # ممثَّلة، فلا يختفي ما مسحته سابقاً عند التوسّع أو التقدّم.
            kk = np.floor(self.map_p / self.MAP_VOXEL).astype(np.int64)
            order = np.lexsort((kk[:, 2], kk[:, 1], kk[:, 0]))
            keep = np.sort(order[::2])
            self.map_p = self.map_p[keep]
            self.map_c = self.map_c[keep]
            self.map_n_vec = self.map_n_vec[keep]
            self.voxels = {}
            for i, idx in enumerate(keep):
                self.voxels[(int(kk[idx, 0]), int(kk[idx, 1]), int(kk[idx, 2]))] = i
            self.map_n = len(self.map_p)
        return len(newP)

    # ------------------------------------------------------------------ ingest
    def ingest(self, jpeg: bytes, alpha: float, beta: float, gamma: float) -> Dict:
        t_frame = time.time()
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "error": "frame decode failed"}
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # working resolution: fast frontend
        h, w = img.shape[:2]
        tw = 480
        if w > tw:
            img = cv2.resize(img, (tw, int(round(h * tw / w))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        if self.w == 0:
            self.w, self.h = w, h
            self.fx = 0.78                                   # ~66° hfov guess
            self.fy = self.fx * self.w / self.h
        R_wc = rotation_from_orientation(alpha, beta, gamma)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        uv, desc = self._detect(gray)

        with self.lock:
            self.frames_in += 1
            dt = max(1e-3, t_frame - self.last_frame_t) if self.last_frame_t else 0.0
            self.last_frame_t = t_frame
            if dt > 0:
                self.fps = 0.85 * self.fps + 0.15 * (1.0 / dt) if self.fps else 1.0 / dt

            pose = None
            inl = 0
            status = "initialising"
            new_pts = 0

            # ---- localise against the metric map ----
            if self.tracks is not None and self.prev is not None:
                pose, inl = self._track(gray, R_wc)
                if pose is not None:
                    status = "tracking"
            if pose is None and len(self.kf_db) and len(uv) > 20:
                pose, inl = self._localise(uv, desc, R_wc)
                if pose is not None:
                    status = "relocalised"
            if pose is None and self.kf_db:
                self.lost += 1
                status = "relocating"
            # ---- relative fallback: constant-velocity extrapolation ----
            if pose is None and self.prev is not None:
                Cp = np.asarray(self.prev["C"], np.float64)
                v = np.zeros(3)
                if self.prev2 is not None:
                    v = np.clip(Cp - np.asarray(self.prev2["C"], np.float64), -0.25, 0.25)
                pose = (R_wc, Cp + v)
                status = "coasting"

            C = np.zeros(3) if pose is None else np.asarray(pose[1], np.float64)
            R = R_wc if pose is None else np.asarray(pose[0], np.float64)

            # ---- metric triangulation between consecutive frames ----
            if status == "tracking" and len(uv) > 10 and self.map_n > 500:
                new_pts += self._triangulate(img, gray, uv, desc, R, C, R_wc)

            # ---- keyframe promotion ----
            # Promote only when the viewpoint really moved (or when tracking has
            # been weak for a while) *and* the previous keyframe had time to
            # finish — otherwise the depth queue backs up and tracking starves.
            self.kf_miss = 0 if inl >= 45 else self.kf_miss + 1
            need_kf = self.kf is None
            if not need_kf and not self.kf_busy:
                dC = float(np.linalg.norm(C - np.asarray(self.kf["C"])))
                dR = math.degrees(float(np.linalg.norm(log_so3(np.asarray(self.kf["R"]).T @ R))))
                cool = (time.time() - self.kf_last) > self.KF_COOLDOWN
                moved = dC > self.KEYFRAME_SHIFT or dR > self.KEYFRAME_TURN
                weak = self.kf_miss >= 5
                need_kf = cool and (moved or weak)
            if need_kf and not self.kf_busy and time.time() >= self.kf_retry_after:
                self.kf_busy = True
                snap = {"img": img.copy(), "R": R.copy(), "C": C.copy(),
                        "alpha": alpha, "beta": beta, "gamma": gamma,
                        "frame": int(self.frames_in)}
                if self.kf is None:
                    status = "initialising"
                # ALWAYS asynchronous: the phone must keep its video rate even
                # while the first depth layer is being computed
                threading.Thread(target=self._keyframe_job, args=(snap,),
                                 daemon=True).start()

            self.prev2 = self.prev
            self.prev = {"gray": gray, "uv": uv, "desc": desc,
                         "R": R.copy(), "C": C.copy(), "t": t_frame}
            if pose is not None:
                self.last_pose = (R.copy(), C.copy())

            out = {
                "ok": True,
                "status": status,
                "inliers": int(inl),
                "pose": [round(float(v), 3) for v in (self.G @ C) * self.scale],
                "yaw": round(math.degrees(math.atan2(-(self.G @ R)[0, 2], -(self.G @ R)[2, 2])), 1),
                "fwd": [round(float(v), 3) for v in (-(self.G @ R)[:, 2])],
                "map": self.map_n,
                "kf": self.kf_count,
                "fps": round(self.fps, 1),
                "room": self.room.as_dict(),
                "newPoints": int(new_pts),
                "added": self._take_pending(),
                "log": self.log[-3:],
                "err": self.kf_error or None,
                "boot": bool(self.kf is None),
                "attempts": int(self.kf_attempts),
            }
        return out

    def _take_pending(self) -> Optional[Dict]:
        if not self.pending:
            return None
        P = np.concatenate([b["P"] for b in self.pending], axis=0)
        Cc = np.concatenate([b["C"] for b in self.pending], axis=0)
        self.pending = []
        if len(P) > 12_000:                      # keep the link light
            step = max(1, len(P) // 12_000)
            P, Cc = P[::step], Cc[::step]
        if self.map_n and len(P):
            self.origin = np.percentile(self.map_p[:, :3], 1, axis=0).astype(np.float64)
        P = (P.astype(np.float64) @ self.G.T) * self.scale
        return _quantize_points(P.astype(np.float32), Cc.astype(np.uint8),
                                (self.G @ self.origin) * self.scale)

    def _detect(self, gray):
        kps, desc = self.detector.detectAndCompute(gray, mask=None)
        if not kps:
            return np.zeros((0, 2), np.float32), None
        uv = np.array([k.pt for k in kps], np.float32)
        return uv, desc

    def _project(self, P: np.ndarray, R: np.ndarray, C: np.ndarray):
        """World points → frontend pixels (GL projection), with a visibility mask."""
        # row-vector convention: p_w = p_c Rᵀ + C  ⇒  p_c = (p_w − C) R
        Xc = (np.asarray(P, np.float64) - C[None, :]) @ np.asarray(R, np.float64)
        front = Xc[:, 2] < -0.08
        z = np.where(front, -Xc[:, 2], 1.0)
        u = self.fx * self.w * (Xc[:, 0] / z) + 0.5 * self.w
        v = -self.fy * self.h * (Xc[:, 1] / z) + 0.5 * self.h
        vis = front & (u > -1) & (u < self.w + 1) & (v > -1) & (v < self.h + 1)
        return np.stack([u, v], axis=1).astype(np.float32), vis

    def _rot_warp(self, R_prev: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
        """Pure-rotation homography from the previous image to the current one.

        Used to pre-warp the previous frame before LK so that only the (small)
        translation parallax is left to estimate — this is what lets a ~3 s
        depth-keyframe budget still track a turning phone.
        """
        F = np.diag([1.0, -1.0, -1.0])
        K = np.array([[self.fx * self.w, 0.0, 0.5 * self.w],
                      [0.0, self.fy * self.h, 0.5 * self.h],
                      [0.0, 0.0, 1.0]])
        M = F @ np.asarray(R_cur, np.float64).T @ np.asarray(R_prev, np.float64) @ F
        return K @ M @ np.linalg.inv(K)

    def _track(self, gray, R_wc: np.ndarray):
        """Predictive Lukas–Kanade tracking of the keyframe's metric anchors.

        Every video frame is localised *against the map*, not chained to the
        previous frame: the anchor projections are predicted with the exact
        gyroscope rotation (previous frame warped by the rotation homography),
        LK refines them sub-pixel, and the translation is solved with the
        rotation known.  That is the sparse 3D-2D localisation frontend of
        SLAM-MER / Mobile3DRecon, and it is what keeps the stream alive
        between the (slow) depth keyframes.
        """
        if self.tracks is None or len(self.tracks) < 20 or self.prev is None:
            return None, 0
        C_prev = np.asarray(self.prev["C"], np.float64)
        R_prev = np.asarray(self.prev["R"], np.float64)
        p0, vis = self._project(self.tracks, R_prev, C_prev)
        if int(vis.sum()) < 20:
            return None, 0
        p0 = p0[vis]
        try:
            H = self._rot_warp(R_prev, R_wc)
            warped = cv2.warpPerspective(self.prev["gray"], H, (self.w, self.h),
                                         flags=cv2.INTER_LINEAR)
            ph = np.concatenate([p0, np.ones((len(p0), 1), np.float32)], axis=1) @ H.T
            ph = (ph[:, :2] / np.maximum(ph[:, 2:3], 1e-6)).astype(np.float32)
            inb = np.isfinite(ph).all(axis=1) & (ph[:, 0] > 1) & (ph[:, 0] < self.w - 1) \
                & (ph[:, 1] > 1) & (ph[:, 1] < self.h - 1)
            if int(inb.sum()) < 20:
                return None, 0
            p0, ph = p0[inb], ph[inb]
            vis_idx = np.where(vis)[0][inb]
        except cv2.error:
            return None, 0
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.005)
        pin = np.ascontiguousarray(ph.reshape(-1, 1, 2), dtype=np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            warped, gray, pin, pin.copy(), winSize=(31, 31), maxLevel=4,
            criteria=crit, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if p1 is None:
            return None, 0
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(
            gray, warped, p1, None, winSize=(31, 31), maxLevel=4, criteria=crit)
        if pb is None:
            return None, 0
        p1 = p1.reshape(-1, 2)
        fb = np.linalg.norm(pb.reshape(-1, 2) - pin.reshape(-1, 2), axis=1)
        good = (st1.reshape(-1) > 0) & (st2.reshape(-1) > 0) & (fb < 1.2)
        # the LK result must stay close to the rotation prediction
        dev = np.linalg.norm(p1 - pin.reshape(-1, 2), axis=1)
        good &= dev < 42.0
        if int(good.sum()) < 20:
            return None, 0
        P = self.tracks[vis_idx[good]].astype(np.float64)
        img = p1[good].astype(np.float32)
        K = _k_of(self.w, self.h, self.fx, self.fy)
        sol = solve_translation_known_R(P, img, K, R_wc, iters=170)
        if sol is None or sol["inliers"] < 20:
            return None, 0 if sol is None else int(sol["inliers"])
        return (R_wc, np.asarray(sol["t"], np.float64)), int(sol["inliers"])

    def _localise(self, uv: np.ndarray, desc, R_wc: np.ndarray):
        """Sparse 3D-2D localisation against the metric keyframe map.

        Several keyframes are tried (nearest in view first, then the rest), which
        is the relocalisation step that keeps the stream alive after a fast turn
        — exactly the sparse-localisation frontend of SLAM-MER / Mobile3DRecon.
        """
        if desc is None or not self.kf_db:
            return None, 0
        K = _k_of(self.w, self.h, self.fx, self.fy)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        ref_R = None
        if self.last_pose is not None:
            ref_R = np.asarray(self.last_pose[0], np.float64)
        elif self.kf is not None:
            ref_R = np.asarray(self.kf["R"], np.float64)
        # order: newest first, then by view similarity to the last known pose
        order = list(range(len(self.kf_db) - 1, -1, -1))
        if ref_R is not None:
            def score(i):
                Rk = np.asarray(self.kf_db[i]["R"], np.float64)
                return float(np.linalg.norm(log_so3(Rk.T @ ref_R)))
            order.sort(key=score)
            order = order[:5]
        best = (0, None)
        for i in order:
            kf = self.kf_db[i]
            if kf.get("desc") is None:
                continue
            m = bf.match(desc, kf["desc"])
            if len(m) < 18:
                continue
            obj = np.asarray([kf["pts3"][x.trainIdx] for x in m], dtype=np.float64)
            img = np.asarray([uv[x.queryIdx] for x in m], dtype=np.float32)
            sol = solve_translation_known_R(obj, img, K, R_wc, iters=140)
            if sol is None:
                continue
            inl = int(sol["inliers"])
            if inl > best[0]:
                best = (inl, np.asarray(sol["t"], np.float64))
            if inl >= 60:                      # good enough, stop early
                break
        if best[0] < 20:
            return None, best[0]
        return (R_wc, best[1]), best[0]

    def _triangulate(self, img, gray, uv_cur, desc_cur, R, C, R_wc) -> int:
        """Metric triangulation between the previous frame and this one.

        Both poses are metric (localised against the keyframe map), so the
        triangulated points are metric — the world grows on *every* frame.
        """
        prev = self.prev
        if prev is None or prev["desc"] is None or desc_cur is None or len(uv_cur) < 20:
            return 0
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        m = bf.match(prev["desc"], desc_cur)
        if len(m) < 12:
            return 0
        K = _k_of(self.w, self.h, self.fx, self.fy)
        uv_p = np.asarray([prev["uv"][x.queryIdx] for x in m], np.float32)
        uv_c = np.asarray([uv_cur[x.trainIdx] for x in m], np.float32)
        Rc = np.asarray(R, np.float64)
        Cp = np.asarray(prev["C"], np.float64)
        Rp = np.asarray(prev["R"], np.float64)
        base = float(np.linalg.norm(C - Cp))
        if base < 0.004:                     # no baseline → no triangulation
            return 0
        dirp = self._rays(uv_p, Rp)
        dirc = self._rays(uv_c, Rc)
        # midpoint triangulation
        A = np.einsum("ij,ij->i", dirp, dirp)
        B = np.einsum("ij,ij->i", dirp, dirc)
        Cc = np.einsum("ij,ij->i", dirc, dirc)
        D = np.einsum("ij,ij->i", dirp, Cp[None, :] - C[None, :])
        E = np.einsum("ij,ij->i", dirc, Cp[None, :] - C[None, :])
        den = A * Cc - B * B
        ok = np.abs(den) > 1e-9
        sp = np.zeros(len(m)); sc = np.zeros(len(m))
        sp[ok] = (B[ok] * E[ok] - Cc[ok] * D[ok]) / den[ok]
        sc[ok] = (A[ok] * E[ok] - B[ok] * D[ok]) / den[ok]
        Pp = Cp[None, :] + sp[:, None] * dirp
        Pc = np.asarray(C)[None, :] + sc[:, None] * dirc
        dist = np.linalg.norm(Pp - Pc, axis=1)
        ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", dirp, dirc), -1, 1)))
        good = ok & (sp > 0.15) & (sp < 14.0) & (sc > 0.15) & (sc < 14.0) & (dist < 0.035) & (ang > 0.7)
        if int(good.sum()) < 8:
            return 0
        P3 = 0.5 * (Pp[good] + Pc[good])
        cols = img[np.clip(uv_c[good][:, 1].astype(int), 0, self.h - 1),
                   np.clip(uv_c[good][:, 0].astype(int), 0, self.w - 1)]
        # keep only points that land next to a measured surface (no floaters)
        if self.support:
            key = np.floor(P3 / 0.10).astype(np.int64)
            keep = np.zeros(len(P3), bool)
            sup = self.support
            for i in range(len(key)):
                kx, ky, kz = int(key[i, 0]), int(key[i, 1]), int(key[i, 2])
                hit = False
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if (kx + dx, ky + dy, kz + dz) in sup:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
                keep[i] = hit
            P3, cols = P3[keep], cols[keep]
            if len(P3) < 8:
                return 0
        # no normal can be observed on a single triangulated point → zero, the
        # room interpreter then uses them for geometry only
        Nw = np.zeros_like(P3, np.float32)
        added = self._add_points(P3.astype(np.float32), cols, Nw, max_new=6000)
        # ship the new surface to the phone on *this* frame: this is what makes
        # the world grow continuously instead of every keyframe
        if added and self.pending is not None:
            step = max(1, len(P3) // 1400)
            self.pending.append({"P": P3[::step].astype(np.float32),
                                 "C": cols[::step].astype(np.uint8)})
        return added

    def _dir_gl(self, uv: np.ndarray, R: np.ndarray, w: int = None, h: int = None) -> np.ndarray:
        """Unnormalised GL ray directions in the world frame (|z| = 1, so
        ``C + depth * dir`` is the metric back-projection)."""
        w = self.w if w is None else w
        h = self.h if h is None else h
        u = (uv[:, 0].astype(np.float64) + 0.5) / w - 0.5
        v = (uv[:, 1].astype(np.float64) + 0.5) / h - 0.5
        d = np.stack([u / max(self.fx, 1e-6), -v / max(self.fy, 1e-6), -np.ones_like(u)], axis=1)
        return d @ np.asarray(R, np.float64).T

    def _rays(self, uv: np.ndarray, R: np.ndarray) -> np.ndarray:
        d = self._dir_gl(uv, R)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    # ------------------------------------------------------------- keyframing
    def _store_mesh_view(self, pack: Dict) -> None:
        """يحفظ حتى 4 عروض (الأكبر مساحةً والأبعد موضعاً) لبناء سطح صلب مدموج."""
        try:
            C = np.asarray(pack["C"], np.float64).reshape(3)
            with self.lock:
                views = list(getattr(self, "mesh_views", None) or [])
                for i, v in enumerate(views):
                    if float(np.linalg.norm(np.asarray(v["C"], np.float64).reshape(3) - C)) < 0.25:
                        if int(pack["area"]) > int(v["area"]):
                            views[i] = pack
                        break
                else:
                    views.append(pack)
                views.sort(key=lambda q: -int(q.get("area", 0)))
                self.mesh_views = views[:4]
                self.mesh_view = self.mesh_views[0]
        except Exception:
            pass

    def _keyframe_job(self, snap: Dict) -> None:
        try:
            t0 = time.time()
            # First MoGe run also *loads* the 420 MB model (≈1.2 GB peak); once
            # it is resident a keyframe only needs the activations (~0.5 GB).
            self.kf_attempts += 1
            pred = self._moge_predictor()          # cheap; reports if the model is resident
            loaded = (bool(self._moge_ran)
                      or getattr(pred, "_session", None) is not None)
            need = self.MEM_FLOOR_WARM_MB if loaded else self.MEM_FLOOR_MB
            if _mem_available_mb() < need:
                self.kf_retry_after = time.time() + 1.2
                self.kf_error = "الخادم مضغوط الذاكرة — تأجيل طبقة العمق"
                self._note("الذاكرة ضيّقة — تأجيل إطار العمق")
                return
            first = (self.kf_count == 0)
            geom = pred.infer_view(snap["img"], view_id=self.kf_count,
                                   work_max_dim=(self.KF_DIM_FIRST if first else self.KF_DIM),
                                   num_tokens=(self.KF_TOKENS_FIRST if first else self.KF_TOKENS))
            self._moge_ran = True
            depth = geom.depth_m.astype(np.float32)
            valid = (geom.valid_mask & (~geom.bridge_mask))
            img_g = geom.img_rgb                                  # MoGe working res
            hh, ww = depth.shape
            fx, fy = float(geom.fx), float(geom.fy)
            # MoGe's focal is normalised by the image width, so it is valid for
            # the frontend grid as well — adopt it as the live intrinsics
            if fx > 0.2:
                self.fx, self.fy = fx, fy
            P, ys, xs, _ = backproject_gl(depth, valid, fx, fy, 3)
            if len(P) == 0:
                self._note("إطار مفتاحي بلا عمق صالح")
                return
            R = np.asarray(snap["R"], np.float64)
            C = np.asarray(snap["C"], np.float64)
            N = _normals_cam(_point_map(depth, fx, fy), valid)[ys, xs]
            Pw = P.astype(np.float64) @ R.T + C
            Nw = N.astype(np.float64) @ R.T
            # «يفهم قبل أن يسحب»: تصنيف المشهد من هذا الإطار المفتاحي
            try:
                from .scene_understanding import understand_scene
                self.scene = understand_scene(Pw, Nw, depth, valid, geom.img_rgb,
                                              camera_height_hint=None, cam_pos=C)
            except Exception as _e:
                self.scene = {"kind": "unknown", "error": str(_e)[:120]}
            cols = img_g[ys, xs]
            # نحفظ هندسة العرض (عمق + قناع + صورة) ليبني التصدير منها سطحاً
            # صلباً بالمثلّثات — نقاط صامتة لا تكفي. نُبقي أكبر إطار مساحةً.
            try:
                from .mesh_builder import view_pack
                self._store_mesh_view(view_pack(depth, valid, img_g, fx, fy, R, C))
            except Exception:
                pass
            added = self._add_points(Pw, cols, Nw)
            del P, geom
            import gc
            gc.collect()
            sup = np.floor(Pw / 0.10).astype(np.int64)
            for i in range(len(sup)):
                self.support.add((int(sup[i, 0]), int(sup[i, 1]), int(sup[i, 2])))
            # features are extracted on the keyframe image resampled to the
            # FRONTEND grid, so descriptors are directly comparable with the
            # live frame; depth is sampled bilinearly at the same spots
            gray_fe = cv2.cvtColor(cv2.resize(img_g, (self.w, self.h),
                                              interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_RGB2GRAY)
            kps, desc = self.detector.detectAndCompute(gray_fe, None)
            kf_new = None
            if kps:
                uvk = np.array([k.pt for k in kps], np.float32)
                mx = (uvk[:, 0] * (ww / max(self.w, 1)) - 0.5).astype(np.float32)[None, :]
                my = (uvk[:, 1] * (hh / max(self.h, 1)) - 0.5).astype(np.float32)[None, :]
                # median-filter the depth and reject features sitting on a depth
                # discontinuity (flying pixels at object edges) — this is what
                # keeps the metric anchors clean (same rule as ``depth_at``)
                # a feature is only trusted when its depth agrees with the 5x5
                # median — that drops edge / flying pixels but keeps slanted
                # surfaces (which a plain variance test would throw away)
                dmed = cv2.medianBlur(depth, 5)
                draw = cv2.remap(depth, mx, my, cv2.INTER_LINEAR)[0]
                dk = cv2.remap(dmed, mx, my, cv2.INTER_LINEAR)[0]
                vk = cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST)[0].astype(bool)
                ok = (vk & np.isfinite(dk) & (dk > 0.12) & (dk < 14.0)
                      & (np.abs(draw - dk) < np.maximum(0.045, 0.035 * dk)))
                if int(ok.sum()) > 40:
                    dirs = self._dir_gl(uvk[ok], R)               # unnormalised, |z| = 1
                    pts3 = C[None, :] + dk[ok][:, None] * dirs
                    kf_new = {"R": R, "C": C, "pts3": pts3,
                              "desc": desc[ok], "t0": time.time(),
                              "frame": int(snap.get("frame", 0)),
                              # kept so /finish can hand the true views to the
                              # full PRO engine (mm precision) afterwards
                              "img": cv2.resize(img_g, (self.w, self.h)),
                              "alpha": float(snap.get("alpha", 0.0)),
                              "beta": float(snap.get("beta", 90.0)),
                              "gamma": float(snap.get("gamma", 0.0))}
                    self.tracks = np.vstack([pts3])
            if kf_new is None:
                self.kf_error = "لم يُعثر على معالم كافية في هذا الإطار — حرّك الهاتف قليلاً"
                self.kf_retry_after = time.time() + 1.0
            with self.lock:
                self.kf_count += 1
                if kf_new is not None:
                    self.kf = kf_new
                    self.kf_error = ""
                    self.kf_db.append(kf_new)
                    if len(self.kf_db) > self.KF_DB:
                        self.kf_db = self.kf_db[-self.KF_DB:]
                self.kf_last = time.time()
                self._update_room()
                self.pending.append({"P": Pw.astype(np.float32), "C": cols})
                self._note(f"إطار مفتاحي #{self.kf_count}: +{added:,} نقطة · {time.time()-t0:.1f}s")
                print(f"[live] keyframe #{self.kf_count}: +{added:,} pts in "
                      f"{time.time()-t0:.1f}s ({ww}x{hh})", flush=True)
        except Exception as exc:                     # never kill the stream
            self.kf_error = str(exc)[:180]
            self.kf_retry_after = time.time() + 1.5
            from .depth_moge2 import model_error_text
            self._note(f"خطأ الإطار المفتاحي: {model_error_text(exc)}")
            print("[live] keyframe error:", exc)
        finally:
            self.kf_busy = False

    # ------------------------------------------------------------ room update
    def _update_room(self) -> None:
        if self.map_n < 1200:
            return
        P = self.map_p
        N = self.map_n_vec
        # ---- once: measure the residual tilt and lock the gauge ----
        if not self.levelled:
            nn = np.linalg.norm(N, axis=1)
            hn = nn > 0.5
            if int(hn.sum()) >= 300:
                nu = N[hn] / nn[hn, None]
                up = np.abs(nu[:, 1])[:, None] * nu            # floor & ceiling both count as "up"
                upm = up.mean(axis=0)
                if np.linalg.norm(upm) > 1e-3:
                    ang = math.degrees(math.acos(float(np.clip(upm[1] / np.linalg.norm(upm), -1, 1))))
                    if 0.15 < ang < 20.0:
                        self.G = _rot_between(upm, np.array([0.0, 1.0, 0.0]))
                self.levelled = True
        G = self.G
        step = max(1, self.map_n // 120_000)
        Pg = (P[::step].astype(np.float64) @ G.T)
        Ng = (N[::step].astype(np.float64) @ G.T)
        try:
            room = estimate_room(Pg, Ng)
        except Exception as exc:
            self._note(f"فشل تفسير الغرفة: {exc}")
            return
        # ---- metric scale from the (known) phone height above the floor ----
        if (self.cam_height_m and not self.scale_locked and room.ok
                and room.floor_y < -0.25):
            k = self.cam_height_m / (-room.floor_y)
            self.scale = float(min(max(k, 0.70), 1.60))
            self.scale_locked = True
            self._note(f"معايرة المقياس: ×{self.scale:.3f} (ارتفاع الهاتف "
                       f"{self.cam_height_m:.2f} م)")
        self.room = _scale_room(room, self.scale)

    # ------------------------------------------------------------------- stop
    def snapshot_map(self) -> Dict:
        with self.lock:
            G = self.G
            P = ((self.map_p.astype(np.float64) @ G.T) * self.scale).astype(np.float32)
            C = self.map_c.copy()
            N = (self.map_n_vec.astype(np.float64) @ G.T).astype(np.float32)
            room = self.room.as_dict()
        # drop points far below the floor (noise) and outliers
        if len(P) > 1000:
            lo = np.percentile(P, 1, axis=0)
            hi = np.percentile(P, 99, axis=0)
            keep = np.all((P >= lo - 0.5) & (P <= hi + 0.5), axis=1)
            P, C, N = P[keep], C[keep], N[keep]
        return {"P": P, "C": C, "N": N, "room": room}

    def keyframe_poses(self) -> List[Dict]:
        with self.lock:
            return [{"frame": k.get("frame", -1),
                     "C": [round(float(v), 4) for v in (self.G @ np.asarray(k["C"]))],
                     "R": (self.G @ np.asarray(k["R"])).tolist()} for k in self.kf_db]

    def stats(self) -> Dict:
        with self.lock:
            return {"frames": self.frames_in, "keyframes": self.kf_count, "map": self.map_n,
                    "scale": round(self.scale, 3),
                    "fps": round(self.fps, 1), "room": self.room.as_dict(),
                    "elapsed": round(time.time() - self.started, 1), "lost": self.lost}
