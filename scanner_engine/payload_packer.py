#!/usr/bin/env python3
"""
scanner_engine/payload_packer.py
--------------------------------
Packs arbitrary single-view or multi-view 3D LiDAR point clouds into:
  1. Binary Little-Endian Metric .PLY (for Blender / Unreal / CloudCompare / MeshLab)
  2. Ultra-compact 3D Morton Z-Order 16-bit Delta SoA + RFC-1951 Raw DEFLATE payload
     (decompresses 1,000,000+ particles in ~0.22s in pure browser JS!)
"""

from __future__ import annotations
import base64
import zlib
from typing import Any, Dict
import numpy as np
from .multiview_fusion import FusedCloud


def encode_oct_normal(normals: np.ndarray) -> np.ndarray:
    """Octahedral normal encoding from unit (N, 3) float32 -> (N, 2) int8."""
    l1 = np.maximum(np.sum(np.abs(normals), axis=-1, keepdims=True), 1e-6)
    p = normals[:, :2] / l1
    neg_z = normals[:, 2] < 0.0
    if np.any(neg_z):
        px, py = p[neg_z, 0], p[neg_z, 1]
        sx = np.where(px >= 0.0, 1.0, -1.0)
        sy = np.where(py >= 0.0, 1.0, -1.0)
        p[neg_z, 0] = (1.0 - np.abs(py)) * sx
        p[neg_z, 1] = (1.0 - np.abs(px)) * sy
    return np.clip(np.round(p * 127.0), -127, 127).astype(np.int8)


def morton3d_sort_indices(pts: np.ndarray) -> np.ndarray:
    mins = pts.min(axis=0)
    spans = np.maximum(pts.max(axis=0) - mins, 1e-4)
    q = np.clip(((pts - mins) / spans * 1023.0).astype(np.uint32), 0, 1023)

    def part1by2(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        n = (n | (n << 2)) & 0x09249249
        return n

    morton = part1by2(q[:, 0]) | (part1by2(q[:, 1]) << 1) | (part1by2(q[:, 2]) << 2)
    return np.argsort(morton, kind="stable")


def export_binary_ply(cloud: FusedCloud, out_ply_path: str) -> None:
    """Exports metric 3D point cloud with normals and RGB colors as binary little-endian PLY."""
    N = len(cloud.positions)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    arr = np.empty(N, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = cloud.positions[:, 0], cloud.positions[:, 1], cloud.positions[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = cloud.normals[:, 0], cloud.normals[:, 1], cloud.normals[:, 2]
    arr["red"], arr["green"], arr["blue"] = cloud.colors[:, 0], cloud.colors[:, 1], cloud.colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment LiDAR Particle Scanner Pro ({len(cloud.cameras)} calibrated view(s))\n"
        f"element vertex {N}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    with open(out_ply_path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def pack_cloud_for_webgl(cloud: FusedCloud) -> Dict[str, Any]:
    """
    Morton-sorts and packs a FusedCloud into `{meta, b64}` ready for the standalone WebGL2 HTML viewer.
    """
    order = morton3d_sort_indices(cloud.positions)
    P = cloud.positions[order]
    C = cloud.colors[order]
    N = cloud.normals[order]
    R = cloud.radii[order]
    H = (cloud.hallucinated[order] > 0).astype(np.uint8)

    N_tot = len(P)
    p_min = P.min(axis=0) - 0.05
    p_max = P.max(axis=0) + 0.05
    p_span = np.maximum(p_max - p_min, 1e-3)

    qx = np.clip(np.round((P[:, 0] - p_min[0]) / p_span[0] * 65535.0), 0, 65535).astype(np.uint16)
    qy = np.clip(np.round((P[:, 1] - p_min[1]) / p_span[1] * 65535.0), 0, 65535).astype(np.uint16)
    qz = np.clip(np.round((P[:, 2] - p_min[2]) / p_span[2] * 65535.0), 0, 65535).astype(np.uint16)

    def delta_u16(arr: np.ndarray):
        d = np.empty_like(arr)
        d[0] = arr[0]
        d[1:] = (arr[1:].astype(np.int32) - arr[:-1].astype(np.int32)) & 0xFFFF
        return (d & 0xFF).astype(np.uint8), (d >> 8).astype(np.uint8)

    dx_lo, dx_hi = delta_u16(qx)
    dy_lo, dy_hi = delta_u16(qy)
    dz_lo, dz_hi = delta_u16(qz)

    r_log_min, r_log_max = float(np.log(0.0012)), float(np.log(0.24))
    r_q7 = np.clip(
        np.round((np.log(np.clip(R, 0.0012, 0.24)) - r_log_min) / (r_log_max - r_log_min) * 127.0),
        0, 127,
    ).astype(np.uint8)
    rad_flag = (r_q7 | (H << 7)).astype(np.uint8)
    oct_n = encode_oct_normal(N)

    raw_stream = b"".join([
        dx_lo.tobytes(), dx_hi.tobytes(),
        dy_lo.tobytes(), dy_hi.tobytes(),
        dz_lo.tobytes(), dz_hi.tobytes(),
        C[:, 0].tobytes(), C[:, 1].tobytes(), C[:, 2].tobytes(),
        rad_flag.tobytes(),
        oct_n[:, 0].view("u1").tobytes(),
        oct_n[:, 1].view("u1").tobytes(),
    ])

    comp = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    deflated = comp.compress(raw_stream) + comp.flush()
    b64_str = base64.b64encode(deflated).decode("ascii")

    # Compute scene-adaptive focus & smart navigation presets for ANY scene scale!
    real_p = P[H == 0] if np.any(H == 0) else P
    bbox_lo = np.percentile(real_p, 5.0, axis=0)
    bbox_hi = np.percentile(real_p, 95.0, axis=0)
    center = np.median(real_p, axis=0)
    span_horiz = float(max(bbox_hi[0] - bbox_lo[0], bbox_hi[2] - bbox_lo[2], 2.5))

    cam_entries = []
    for c in cloud.cameras:
        fwd = -c.R_cam_to_world[:, 2]
        target = c.cam_pos_world + fwd * max(3.0, span_horiz * 0.35)
        cam_entries.append({
            "id": int(c.view_id),
            "name": str(c.name),
            "pos": [round(float(v), 5) for v in c.cam_pos_world],
            "R": [[round(float(v), 6) for v in row] for row in c.R_cam_to_world],
            "target": [round(float(v), 4) for v in target],
            "fovY": round(float(c.fov_y_deg), 3),
            "fovX": round(float(c.fov_x_deg), 3),
            "aspect": round(float(c.img_width / max(c.img_height, 1)), 5),
            "mode": c.registration_mode,
            "inliers": int(c.aligned_inliers),
        })

    c0 = cloud.cameras[0]
    meta = {
        "count": int(N_tot),
        "origScanCount": int((H == 0).sum()),
        "hallucinatedCount": int((H == 1).sum()),
        "rawBytes": int(len(raw_stream)),
        "imgWidth": int(c0.img_width),
        "imgHeight": int(c0.img_height),
        "fx": float(c0.fx),
        "fy": float(c0.fy),
        "fovX": float(c0.fov_x_deg),
        "fovY": float(c0.fov_y_deg),
        "pMin": [float(v) for v in p_min],
        "pSpan": [float(v) for v in p_span],
        "rLogMin": r_log_min,
        "rLogMax": r_log_max,
        "camHomePos": [round(float(v), 5) for v in c0.cam_pos_world],
        "R_cam_to_world": [[float(v) for v in row] for row in c0.R_cam_to_world],
        "sceneCenter": [round(float(v), 3) for v in center],
        "sceneSpan": round(span_horiz, 3),
        "cameras": cam_entries,
    }
    return {"meta": meta, "b64": b64_str}
