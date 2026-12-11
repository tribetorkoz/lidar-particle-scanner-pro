#!/usr/bin/env python3
"""Record a real LIVE session (ground-truth room) into live_demo.json.

The page /live?demo=1 replays this exactly like a live stream: point batches,
poses, and the room model the engine understood frame by frame.

    python tools/make_live_demo.py
"""
import base64
import json
import math
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import ground_truth_live as G          # noqa: E402  (synthetic room + fake depth)
import scanner_engine.live_engine as le  # noqa: E402


def shrink(batch, step=6, cap=4500):
    """Decode an int16-mm batch, keep every `step`-th point, re-encode."""
    if not batch:
        return None
    raw = base64.b64decode(batch["b64"])
    n = struct.unpack("<3f", raw[:12])
    q = np.frombuffer(raw[12:12 + 6 * batch["n"]], dtype=np.int16).reshape(-1, 3)[::step]
    c = np.frombuffer(raw[12 + 6 * batch["n"]:], dtype=np.uint8).reshape(-1, 3)[::step]
    q, c = q[:cap], c[:cap]
    buf = struct.pack("<3f", *n) + q.astype(np.int16).tobytes() + c.tobytes()
    return {"n": int(len(q)), "b64": base64.b64encode(buf).decode("ascii")}


def main():
    n = 144
    poses = []
    for k in range(n):
        a = 2 * math.pi * k / n
        poses.append((G.R_yaw_pitch(a + math.pi / 2 + 0.35 * math.sin(3 * a),
                                    0.04 * math.sin(2 * a)),
                      np.array([0.75 * math.cos(a), 0.0, 0.75 * math.sin(a)])))
    table, frames = [], []
    for k in range(n):
        sig, geom, jpg, _ = G.frame_of(k, poses)
        table.append((sig, geom))
        frames.append(jpg)

    sess = le.LiveSession(quality="fast", moge_factory=lambda: G.FakeMoGe(table))
    cur = {"i": 0}
    le.rotation_from_orientation = lambda a, b, g: poses[cur["i"]][0]

    steps = []
    for k in range(n):
        cur["i"] = k
        out = sess.ingest(frames[k], 0.0, 90.0, 0.0)
        add = shrink(out.get("added"))
        if add is None and len(steps) and k % 3:
            steps[-1].update({"room": out["room"], "pose": out["pose"], "status": out["status"]})
            continue
        steps.append({
            "status": out["status"], "pose": out["pose"], "yaw": out["yaw"],
            "room": out["room"], "kf": out["kf"], "inliers": out["inliers"],
            "map": out["map"], "added": add,
        })
    time.sleep(4.0)
    snap = sess.snapshot_map()
    room = snap["room"]
    doc = {
        "title": "غرفة 4.0 × 4.8 م — مسح فيديو مباشر",
        "room": room,
        "points": int(len(snap["P"])),
        "frames": n,
        "steps": steps,
    }
    out_p = os.path.join(ROOT, "live_demo.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{out_p}: {len(steps)} steps · {os.path.getsize(out_p)/1024:.0f} kB")
    print("room:", room["width"], room["depth"], room["height"], "walls", room["walls"])


if __name__ == "__main__":
    main()
