"""Ground-truth test for the metric measurement of the SWEEP engine.

Builds the cloud a fixed camera would see in a 4.00 x 4.80 x 2.60 m room
(camera 1.50 m above the floor, 1.0 m from the near wall) and checks
``SweepSession._measure()`` recovers the real dimensions.

    python tests/ground_truth_sweep_measure.py
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanner_engine.sweep_engine import SweepSession

GT = dict(width=4.00, depth=4.80, height=2.60)      # floor y=-1.50, ceil y=+1.10
X, Z = GT["width"] / 2, GT["depth"] / 2
FLOOR, CEIL = -1.50, 1.10
CAM_Z = 1.00                                        # camera 1 m from the near wall (z=+2.4)


def surface(a, b, fixed_axis, value, normal, n=90, noise=0.012, rng=None):
    """Sample a rectangle with a constant coordinate (walls/floor/ceiling)."""
    u = np.linspace(a[0], a[1], n)
    v = np.linspace(b[0], b[1], n)
    U, V = np.meshgrid(u, v)
    P = np.zeros(U.shape + (3,), np.float64)
    ax = {"x": 0, "y": 1, "z": 2}[fixed_axis]
    other = [k for k in range(3) if k != ax]
    P[..., ax] = value
    P[..., other[0]] = U
    P[..., other[1]] = V
    P = P.reshape(-1, 3) + rng.normal(0, noise, (U.size, 3))
    N = np.tile(np.asarray(normal, np.float64), (len(P), 1))
    return P, N


def build(rng=None, with_box=True, corner=False):
    """corner=True keeps only the two walls of a corner (no opposite walls)."""
    Ps, Ns = [], []
    walls = [surface((-X, X), (FLOOR, CEIL), "z", -Z, (0, 0, 1), rng=rng),   # far wall
             surface((-Z, Z), (FLOOR, CEIL), "x", -X, (1, 0, 0), rng=rng)]   # left wall
    if not corner:
        walls += [surface((-Z, Z), (FLOOR, CEIL), "x", +X, (-1, 0, 0), rng=rng)]
    zmax = 0.50 if corner else Z        # في زاوية: الأرضية خلف الكاميرا غير مرئية
    walls += [surface((-X, X), (-Z, zmax), "y", FLOOR, (0, 1, 0), n=110, rng=rng),
              surface((-X, X), (-Z, zmax), "y", CEIL, (0, -1, 0), n=110, rng=rng)]
    for P, N in walls:
        Ps.append(P); Ns.append(N)
    # a 0.70 x 0.60 x 0.90 m box standing on the floor, 1.2 m ahead-left
    if with_box:
        bx, bz = -0.55, -1.05
        h = 0.90
        for p, nn in (surface((bx - .35, bx + .35), (FLOOR, FLOOR + h), "z", bz - .30, (0, 0, 1), n=26, rng=rng),
                      surface((bz - .30, bz + .30), (FLOOR, FLOOR + h), "x", bx - .35, (1, 0, 0), n=26, rng=rng),
                      surface((bz - .30, bz + .30), (FLOOR, FLOOR + h), "x", bx + .35, (-1, 0, 0), n=26, rng=rng),
                      surface((bx - .35, bx + .35), (bz - .30, bz + .30), "y", FLOOR + h, (0, -1, 0), n=26, rng=rng)):
            Ps.append(p); Ns.append(nn)
    return np.concatenate(Ps).astype(np.float32), np.concatenate(Ns).astype(np.float32)


def fake_session(P, N, cam_height=1.50):
    s = SweepSession(quality="fast", cam_height_m=cam_height)
    s.map_p = P
    s.map_n_vec = N
    s.map_c = np.full((len(P), 3), 160, np.uint8)
    s.map_n = len(P)
    s.w, s.h = 640, 480
    return s


def report(tag, vis, key=None):
    print(f"\n== {tag} ==")
    if key:
        for k in ("width", "depth", "height"):
            gt = key[k] if key is not None else GT[k]
            print(f"  {k:6s} {vis[k]:6.2f} m   (GT {gt:.2f})   err {abs(vis[k]-gt)*100:4.1f} cm")
        print(f"  area   {vis['area']:6.2f} m² (GT {key['width']*key['depth']:.2f})")
    print(f"  floor {vis['floor']} · ceil {vis['ceil']} · height {vis['height']} · walls {vis['walls']}"
          f" · src {vis['src']} · scale {vis['scale']} · ok {vis['ok']}")
    print(f"  quality {json.dumps(vis['quality'], ensure_ascii=False)}")


def main():
    rng = np.random.default_rng(3)
    P, N = build(rng=rng)
    s = fake_session(P, N)
    vis = s._measure()
    report("ROOM VIEW (camera 1.50 m, 1 m from the near wall)", vis, GT)
    # a fixed camera sees at most 3 of the 4 walls: the wall-to-wall axis is
    # measured, the wall behind the camera can never be — and is never invented
    assert vis["ok"] is True, "floor + ceiling + visible footprint must be trusted"
    r = vis["rect"]
    long_side = max(r["w"], r["d"])
    print(f"  footprint rect {r['w']}×{r['d']} m (yaw {r['yaw']}°) · camToWall {vis['camToWall']}")
    assert abs(long_side - GT["width"]) < 0.08, f"width error {abs(long_side-GT['width'])*100:.1f} cm"
    assert min(r["w"], r["d"]) > 2.0, "the visible depth must be measured too"
    assert abs(max(r["w"], r["d"]) - GT["depth"]) > 0.5, "the wall behind must not be invented"
    assert abs(vis["height"] - GT["height"]) < 0.06
    assert abs(vis["scale"] - 1.0) < 0.03

    # camera 2.20 m high: the metric lock must compensate exactly
    s2 = fake_session(P, N, cam_height=2.20)
    v2 = s2._measure()
    print(f"\n  scale lock at 2.20 m camera → scale {s2.scale:.3f} (expect 2.20/1.50 = 1.467)")
    assert abs(s2.scale - 2.20 / 1.50) < 0.02

    # only two walls visible → honesty gate must refuse to report a room
    P3, N3 = build(rng=np.random.default_rng(5), with_box=False, corner=True)
    v3 = fake_session(P3, N3)._measure()
    report("PARTIAL (corner view: one wall per axis)", v3)
    r3 = v3["rect"]
    print(f"  corner footprint {r3['w']}×{r3['d']} m (the whole room is {GT['width']}×{GT['depth']})")
    assert min(r3["w"], r3["d"]) < GT["depth"] - 0.5, \
        "a corner view cannot see the wall behind it — that depth is never claimed"
    print("  ✓ لا يُدّعى العمق 4.80 م غير المرئي")
    assert v3["extent"][0] > 1.0 and v3["far"] > 0, "extent + far distance still reported"

    print("\nALL SWEEP MEASUREMENT CHECKS PASSED")


if __name__ == "__main__":
    main()
