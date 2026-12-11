#!/usr/bin/env python3
"""
scanner_engine/room_worker.py
-----------------------------
Subprocess entry point for ROOM reconstruction: reads a job manifest
(frames + their DeviceOrientation attitudes), fuses every view into one metric
room point cloud, writes progress JSON, and emits the interactive world + PLY.

Usage (invoked by web_studio.py):
    python -m scanner_engine.room_worker <job.json> <progress.json>
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback


def _write(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: room_worker <job.json> <progress.json>")
        return 2

    job_path, progress_path = sys.argv[1], sys.argv[2]
    t0 = time.time()

    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    frames = job["frames"]
    out_html = job["out_html"]
    out_ply = job.get("out_ply")

    def report(pct: int, msg: str) -> None:
        _write(progress_path, {
            "progress": int(pct), "message": msg,
            "elapsed": round(time.time() - t0, 1),
        })

    report(3, "تهيئة محرّك الغرفة متعددة الزوايا…")
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        from .room_pipeline import run_room_pipeline

        res = run_room_pipeline(
            frames, out_html, out_ply,
            quality=job.get("quality", "room"),
            progress_cb=report,
        )
        _write(progress_path, {
            "progress": 100,
            "message": f"اكتملت الغرفة: {res['particles']:,} جزيئة من {res['views']} زاوية.",
            "elapsed": round(time.time() - t0, 1),
            "done": True, "ok": True,
            "particles": res["particles"],
            "views": res["views"],
            "elapsed_sec": res["elapsed_sec"],
            "room": res.get("room", {}),
        })
        print(f"[room_worker] done in {time.time()-t0:.1f}s -> {res['particles']} pts / {res['views']} views")
        return 0
    except Exception as exc:
        traceback.print_exc()
        _write(progress_path, {
            "progress": 100, "message": f"فشل بناء الغرفة: {exc}",
            "elapsed": round(time.time() - t0, 1),
            "done": True, "ok": False, "error": str(exc),
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
