"""Ground-truth test for the LIVE engine (live_engine.py).

A textured 4.0 x 4.8 m box room (2.6 m high) is rendered as a synthetic video:
the camera orbits inside it while slowly turning, exactly like a phone sweep.
A *fake* MoGe returns the analytic metric depth (so the test isolates tracking +
Manhattan interpretation, not the network).

    python tests/ground_truth_live.py
"""
import os, sys, math, time, json, hashlib
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner_engine.live_engine as le

ROOM = dict(x=2.0, z=2.4, floor=-1.5, ceil=1.1)       # camera-eye y=0, height 2.6
# one piece of furniture: 0.7 x 0.9 x 0.7 m box standing in a corner
OBJ = dict(x=(-1.95, -1.20), y=(-1.5, -0.60), z=(1.45, 2.15))
W, H = 640, 480
FX = 0.62
FY = FX * W / H * H / W                                # normalized fy
FY = FX * W / H * (H / W)                              # = FX  (square pixels)
f_px = FX * W
FY = f_px / H

# world-locked random cell texture (corner-rich, like the precision test)
CELL, NB = 0.034, 128
_rb = np.random.default_rng(11)
GRID = (_rb.integers(0, 5, size=(NB, NB, NB, 1)) * 60 +
        _rb.integers(0, 3, size=(NB, NB, NB, 3)) * 40).astype(np.float32)
GRID = np.clip(GRID + 22, 0, 255)


def tex(pts):
    idx = np.floor(np.asarray(pts) / CELL).astype(np.int64) % NB
    return GRID[idx[..., 0], idx[..., 1], idx[..., 2]] / 255.0


def render(R, C, w=W, h=H):
    u = (np.arange(w) + 0.5) / w - 0.5
    v = (np.arange(h) + 0.5) / h - 0.5
    uu, vv = np.meshgrid(u, v)
    d = np.stack([uu / FX, -vv / FY, -np.ones_like(uu)], -1) @ R.T
    with np.errstate(divide='ignore', invalid='ignore'):
        T = np.stack([(ROOM['x'] - C[0]) / d[..., 0], (-ROOM['x'] - C[0]) / d[..., 0],
                      (ROOM['z'] - C[2]) / d[..., 2], (-ROOM['z'] - C[2]) / d[..., 2],
                      (ROOM['floor'] - C[1]) / d[..., 1], (ROOM['ceil'] - C[1]) / d[..., 1]], -1)
    T = np.where(T > 0, T, np.inf)
    # the furniture box (slab test) — nearest entry face
    tn, tf = -np.inf, np.inf
    for k, (lo, hi) in enumerate(((OBJ['x'][0], OBJ['x'][1]),
                                  (OBJ['y'][0], OBJ['y'][1]),
                                  (OBJ['z'][0], OBJ['z'][1]))):
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (lo - C[k]) / d[..., k]
            t2 = (hi - C[k]) / d[..., k]
        tn = np.maximum(tn, np.minimum(t1, t2))
        tf = np.minimum(tf, np.maximum(t1, t2))
    tbox = np.where((tn > 0) & (tf > tn), tn, np.inf)
    T = np.concatenate([T, tbox[..., None]], -1)
    best = np.argmin(T, -1)
    t = np.take_along_axis(T, best[..., None], -1)[..., 0]
    P = C[None, None, :] + d * t[..., None]
    return t.astype(np.float32), np.isfinite(t), (tex(P) * 255).astype(np.uint8)


def R_yaw_pitch(yaw, pitch=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = math.cos(pitch), math.sin(pitch)
    return Ry @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])


class FakeGeom:
    def __init__(self, depth, valid, img, fx, fy):
        self.depth_m = depth
        self.valid_mask = valid
        self.bridge_mask = np.zeros_like(valid)
        self.img_rgb = img
        self.fx = fx
        self.fy = fy


class FakeMoGe:
    """Analytic depth, looked up by the *content* of the image it is handed.

    The backend thread may run a keyframe job seconds after the frame arrived,
    so the fake cannot count calls — it fingerprints the pixels instead.
    """

    def __init__(self, table):
        self.sigs = np.asarray([v[0] for v in table], np.float32)
        self.geoms = [v[1] for v in table]
        self.calls = 0

    @staticmethod
    def signature(img_rgb):
        g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
        return cv2.resize(g, (12, 9), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()

    def infer_view(self, img_rgb, view_id=0, name="", work_max_dim=448, num_tokens=1000):
        self.calls += 1
        sig = self.signature(img_rgb)
        d = np.abs(self.sigs - sig[None, :]).mean(axis=1)
        j = int(np.argmin(d))
        depth, valid = self.geoms[j]
        h, w = img_rgb.shape[:2]
        return FakeGeom(depth, valid, img_rgb, FX, FX * w / h)


def frame_of(k, poses, size=(480, 360)):
    R, C = poses[k]
    _, valid, img = render(R, C)
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    depth, valid_s, _ = render(R, C, w, h)
    sig = FakeMoGe.signature(small)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    return sig, (depth, valid_s), buf.tobytes(), small


def main():
    n = 144
    poses = []
    for k in range(n):
        a = 2 * math.pi * k / n
        C = np.array([0.75 * math.cos(a), 0.0, 0.75 * math.sin(a)])
        yaw = a + math.pi / 2 + 0.35 * math.sin(3 * a)
        poses.append((R_yaw_pitch(yaw, 0.04 * math.sin(2 * a)), C))

    table, frames = [], []
    for k in range(n):
        sig, geom, jpg, _ = frame_of(k, poses)
        table.append((sig, geom))
        frames.append(jpg)

    sess = le.LiveSession(quality="fast", moge_factory=lambda: FakeMoGe(table))
    cur = {"i": 0}
    le.rotation_from_orientation = lambda a, b, g: poses[cur["i"]][0]

    t0 = time.time()
    for k in range(n):
        cur["i"] = k
        out = sess.ingest(frames[k], 0.0, 90.0, 0.0)
        if k % 12 == 0 or k == n - 1:
            r = out["room"]
            print(f"f{k:03d} {out['status']:12s} inl {out['inliers']:3d} map {out['map']:6d} "
                  f"kf {out['kf']} fps {out['fps']:4.1f} | room {r['width']:.2f}x{r['depth']:.2f} "
                  f"H{r['height']:.2f} walls {r['walls']} area {r['area']:.1f} obj {len(r['objects'])}")
    time.sleep(4.0)          # let the last keyframe finish

    snap = sess.snapshot_map()
    room = snap["room"]
    print("\nfinal stats:", json.dumps(sess.stats(), ensure_ascii=False)[:400])
    gt = {"width": ROOM['x'] * 2, "depth": ROOM['z'] * 2,
          "height": ROOM['ceil'] - ROOM['floor'], "area": ROOM['x'] * 2 * ROOM['z'] * 2}
    print("\n== GROUND TRUTH vs LIVE ENGINE ==")
    for k in ("width", "depth", "height"):
        print(f"  {k:6s} {room[k]:.2f} m   (GT {gt[k]:.2f})   err {abs(room[k]-gt[k])*100:.1f} cm")
    print(f"  area   {room['area']:.2f} m^2 (GT {gt['area']:.2f})   err {abs(room['area']-gt['area']):.2f} m^2")
    for o in room["objects"]:
        print(f"  object: size {o['size']} m  pts {o['points']}")
    print(f"  walls {room['walls']} · objects {len(room['objects'])} · coverage {room['coverage']} · points {len(snap['P']):,} · "
          f"runtime {time.time()-t0:.1f}s")
    json.dump({"room": room, "gt": gt, "points": int(len(snap['P']))},
              open("/tmp/live_gt_report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
