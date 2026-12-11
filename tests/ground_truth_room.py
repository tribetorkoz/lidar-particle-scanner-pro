"""Ground-truth validation of the PRECISION engine against an analytic textured room.

A 4.0 × 4.8 m box room, 2.6 m high, painted with a world-locked random-cell
texture is ray-cast from 16 known camera poses (2 stations = real translation).
The engine must recover (a) every camera pose, (b) the metric surface.

    python tests/ground_truth_room.py

Nothing here touches MoGe / the network: pure geometry, so the numbers below are
an upper bound on what the real pipeline can achieve.
"""
import os, sys, math, json, time
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanner_engine.precision_engine import (Frame, extract_features, build_edges, init_poses,
    optimize_poses, refine_scales, polish_poses, tsdf_fuse, mesh_from_tsdf,
    vertex_colors_from_cloud, exp_so3, log_so3, backproject_gl)

# ---------------- analytic room ----------------
ROOM = dict(x=2.0, z=2.4, floor=-1.5, ceil=1.1)          # camera eye at origin
W, H = 640, 480
FX = 0.55; FY = 0.55*W/H*H/W                               # normalized (fy = f_px/H)
f_px = FX*W
FY = f_px/H

# world-locked random cell texture (corners everywhere -> ORB-galvanised test scene)
CELL = 0.034
NB = 128
_rb = np.random.default_rng(11)
GRID = (_rb.integers(0, 5, size=(NB, NB, NB, 1)) * 60 + _rb.integers(0, 3, size=(NB, NB, NB, 3)) * 40).astype(np.float32)
GRID = np.clip(GRID + 22, 0, 255)
def tex(pts):
    idx = np.floor(np.asarray(pts) / CELL).astype(np.int64) % NB
    return GRID[idx[..., 0], idx[..., 1], idx[..., 2]] / 255.0

def render(R, C):
    u = (np.arange(W)+0.5)/W - 0.5
    v = (np.arange(H)+0.5)/H - 0.5
    uu, vv = np.meshgrid(u, v)
    dz = -np.ones_like(uu)
    dirs_cam = np.stack([uu/FX, -vv/FY, dz], -1)
    d = dirs_cam @ R.T
    with np.errstate(divide='ignore', invalid='ignore'):
        T = np.stack([(  ROOM['x'] - C[0])/d[...,0], (-ROOM['x'] - C[0])/d[...,0],
                      (  ROOM['z'] - C[2])/d[...,2], (-ROOM['z'] - C[2])/d[...,2],
                      (ROOM['floor']-C[1])/d[...,1], (ROOM['ceil'] - C[1])/d[...,1]], -1)
    T = np.where(T > 0, T, np.inf)
    best = np.argmin(T, -1)
    t = np.take_along_axis(T, best[...,None], -1)[...,0]
    P = C[None,None,:] + d * t[...,None]
    depth = t
    valid = np.isfinite(depth)
    img = (tex(P)*255).astype(np.uint8)
    return depth.astype(np.float32), valid, img

def R_from_yaw_pitch(yaw, pitch=0.0, roll=0.0):
    # camera GL: -Z forward. yaw about world Y, pitch about camera X
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])
    return Ry @ Rx

# 2 camera stations (real translation) × 8 yaws @45° = 16 overlapping views
stations = [(0.0, 0.0, 0.0, 0.0), (0.62, 0.04, 0.38, -0.06)]
poses = []
for si, (cx, cy, cz, pit) in enumerate(stations):
    for k in range(8):
        yaw = k * math.radians(45.0) + si * math.radians(12.0)
        poses.append((R_from_yaw_pitch(yaw, pit), np.array([cx, cy, cz], float)))

frames, gt_R, gt_C = [], [], []
t0=time.time()
for i,(R,C) in enumerate(poses):
    depth, valid, img = render(R, C)
    frames.append(Frame(img=img, depth=depth, valid=valid, fx=FX, fy=FY, R=R.copy(), C=C.copy()))
    gt_R.append(R.copy()); gt_C.append(C.copy())
print(f"rendered {len(frames)} views in {time.time()-t0:.1f}s")

# ---------------- odometry + pose graph ----------------
feats = [extract_features(f) for f in frames]
print("features per view:", [len(f[0]) for f in feats])
edges = build_edges(frames, feats, gt_R)
print(f"PnP edges: {len(edges)}  inliers: {sorted([e['inliers'] for e in edges], reverse=True)[:8]}")

# true relative translation error of the raw PnP edges
terr=[]
for e in edges:
    i,j = e['i'], e['j']
    t_true = gt_R[i].T @ (gt_C[j]-gt_C[i])
    terr.append(np.linalg.norm(e['t']-t_true)*1000)
print(f"edge translation error median {np.median(terr):.1f} mm  max {np.max(terr):.1f} mm")

R0,C0 = init_poses(gt_R, edges)
print("init translation error (mm):", [round(float(np.linalg.norm((C0[i]-C0[0])-(gt_C[i]-gt_C[0]))*1000),1) for i in range(len(frames))])
Rs,Cs,info = optimize_poses(R0,C0,edges,gt_R)
print("pose-graph:", info)
errs = [float(np.linalg.norm((Cs[i]-Cs[0])-(gt_C[i]-gt_C[0]))*1000) for i in range(len(frames))]
rerr = [math.degrees(float(np.linalg.norm(log_so3(Rs[i].T@gt_R[i])))) for i in range(len(frames))]
print(f"AFTER POSE GRAPH  translation err: med {np.median(errs):.1f} mm max {np.max(errs):.1f} mm | rot err med {np.median(rerr):.2f}°")

for i,f in enumerate(frames):
    f.R = Rs[i].copy(); f.C = Cs[i].copy()
sc = refine_scales(frames, iters=2)
print("scale correction:", np.round(sc,4))
# ICP is only needed when the graph is not healthy (mirrors the pipeline decision)
graph_healthy = len(edges) >= max(4, len(frames)//2) and info.get("cost", 9) < 0.5
if graph_healthy:
    print("pose graph healthy -> ICP skipped (would slide along flat walls)")
    st = []
else:
    st = polish_poses(frames, iters=2)
    print("ICP rms:", [round(s['rms']*1000,2) for s in st], "mm")
errs2 = [float(np.linalg.norm((frames[i].C-frames[0].C)-(gt_C[i]-gt_C[0]))*1000) for i in range(len(frames))]
print(f"AFTER ICP  translation err: med {np.median(errs2):.1f} mm max {np.max(errs2):.1f} mm")

# ---------------- TSDF + mesh ----------------
t0=time.time()
tsdf, wgt, origin, voxel, dims = tsdf_fuse(frames, voxel=0.02, trunc_m=0.09)
print(f"TSDF {dims} voxel {voxel*100:.1f}cm in {time.time()-t0:.1f}s, observed {100*(wgt>0.5).mean():.1f}%")
verts, faces, normals = mesh_from_tsdf(tsdf, wgt, origin, voxel)
print("mesh:", len(verts), "verts /", len(faces), "faces")
def dist_to_box(P):
    dx = np.abs(np.abs(P[:,0]) - ROOM['x']); dz = np.abs(np.abs(P[:,2]) - ROOM['z'])
    dy = np.minimum(np.abs(P[:,1]-ROOM['floor']), np.abs(P[:,1]-ROOM['ceil']))
    return np.minimum(np.minimum(dx,dz),dy)
dd = dist_to_box(verts.astype(np.float64))*1000
print(f"MESH surface error vs analytic room: mean {dd.mean():.1f} mm, p95 {np.percentile(dd,95):.1f} mm, max {dd.max():.1f} mm")
# flatness of each wall (std along normal)
for name, mask, axis, val in [("wall +X", np.abs(verts[:,0]-ROOM['x'])<0.1, 0, ROOM['x']),
                              ("wall -Z", np.abs(verts[:,2]+ROOM['z'])<0.1, 2, -ROOM['z']),
                              ("floor",  np.abs(verts[:,1]-ROOM['floor'])<0.1, 1, ROOM['floor']),
                              ("ceil",   np.abs(verts[:,1]-ROOM['ceil'])<0.1, 1, ROOM['ceil'])]:
    if mask.sum()>50:
        e = (verts[mask][:,axis]-val)*1000
        print(f"   {name}: {mask.sum():6d} verts  bias {e.mean():+.1f} mm  rms {e.std():.1f} mm")
np.save("/tmp/gt_verts.npy", verts)  # artefact for inspection
report = {
    "pose_translation_err_med_mm": float(np.median(errs2)),
    "pose_translation_err_max_mm": float(np.max(errs2)),
    "mesh_surface_mean_mm": float(dd.mean()),
    "mesh_surface_p95_mm": float(np.percentile(dd, 95)),
    "verts": int(len(verts)), "faces": int(len(faces)),
    "room": {"x": ROOM["x"], "z": ROOM["z"],
             "height": ROOM["ceil"] - ROOM["floor"]},
    "views": len(frames), "edges": len(edges),
}
json.dump(report, open("/tmp/gt_report.json", "w"), indent=2)
print("\n== GROUND TRUTH REPORT ==")
print(json.dumps(report, indent=2, ensure_ascii=False))
