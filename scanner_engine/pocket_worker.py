#!/usr/bin/env python3
"""
scanner_engine/pocket_worker.py
-------------------------------
Short-lived subprocess that reconstructs ONE phone keyframe into a metric 3D
LiDAR world.  Running the ONNX geometry in its own process keeps the long-lived
studio server's RAM footprint flat: the ~1.2 GB inference peak is released the
moment the child exits, so a phone can fire scan after scan without creeping
towards the OOM killer.

Usage (invoked by web_studio.py, not by hand):
    python -m scanner_engine.pocket_worker <frame.jpg> <out.html> <out.ply> <progress.json> [scan2d_dir]
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback


def _atomic_write_json(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> int:
    if len(sys.argv) < 5:
        print("usage: pocket_worker <frame> <out_html> <out_ply> <progress_json> [scan2d_dir]")
        return 2

    frame, out_html, out_ply, progress_json = sys.argv[1:5]
    scan2d_dir = sys.argv[5] if len(sys.argv) > 5 else None
    t0 = time.time()

    def report(pct: int, msg: str) -> None:
        _atomic_write_json(progress_json, {
            "progress": int(pct),
            "message": msg,
            "elapsed": round(time.time() - t0, 1),
        })

    report(3, "تهيئة محرّك MoGe‑2 المِتري داخل نواة معالجة مستقلة…")

    try:
        # keep the child's thread count modest so a phone-sized box never thrashes
        os.environ.setdefault("OMP_NUM_THREADS", "2")

        from .pipeline import run_particle_scanner_pipeline

        res = run_particle_scanner_pipeline(
            [frame],
            out_html_path=out_html,
            out_ply_path=out_ply,
            out_scan_2d_dir=scan2d_dir,
            style_mode="lidar_cyan",
            gap_mode="smart_fill",
            quality="pocket",
            progress_cb=report,
        )
        _atomic_write_json(progress_json, {
            "progress": 100,
            "message": f"اكتمل بناء السحابة: {res.total_particles:,} جزيئة مترية.",
            "elapsed": round(time.time() - t0, 1),
            "particles": int(res.total_particles),
            "elapsed_sec": float(res.elapsed_sec),
            "done": True,
            "ok": True,
        })
        print(f"[pocket_worker] done in {time.time()-t0:.1f}s -> {res.total_particles} particles")
        return 0
    except Exception as exc:  # pragma: no cover - defensive
        traceback.print_exc()
        _atomic_write_json(progress_json, {
            "progress": 100,
            "message": f"فشل التحليل: {exc}",
            "elapsed": round(time.time() - t0, 1),
            "done": True,
            "ok": False,
            "error": str(exc),
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
