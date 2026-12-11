#!/usr/bin/env python3
"""
scanner_engine/precision_worker.py
----------------------------------
Subprocess entry point for the PRO/ULTRA precision reconstruction.

    python -m scanner_engine.precision_worker <job.json> <progress.json>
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
        print("usage: precision_worker <job.json> <progress.json>")
        return 2
    job_path, progress_path = sys.argv[1], sys.argv[2]
    t0 = time.time()
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    def report(pct: int, msg: str) -> None:
        _write(progress_path, {"progress": int(pct), "message": msg,
                               "elapsed": round(time.time() - t0, 1)})

    report(2, "تهيئة محرّك الدقة الفائقة…")
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        from .precision_pipeline import run_precision_room

        res = run_precision_room(
            job["frames"], job["out_html"],
            job.get("out_ply"), job.get("out_mesh"),
            quality=job.get("quality", "pro"),
            progress_cb=report,
        )
        _write(progress_path, {
            "progress": 100,
            "message": f"اكتمل المسح الدقيق: {res['particles']:,} نقطة · {res['views']} زاوية · {res['meshVerts']:,} رأس سطح.",
            "elapsed": round(time.time() - t0, 1),
            "done": True, "ok": True,
            "particles": res["particles"],
            "views": res["views"],
            "meshVerts": res["meshVerts"],
            "elapsed_sec": res["elapsed_sec"],
            "room": res.get("room", {}),
            "pro": res.get("pro", {}),
        })
        print(f"[precision_worker] done in {time.time()-t0:.1f}s")
        return 0
    except Exception as exc:
        traceback.print_exc()
        _write(progress_path, {
            "progress": 100, "message": f"فشل المسح الدقيق: {exc}",
            "elapsed": round(time.time() - t0, 1),
            "done": True, "ok": False, "error": str(exc),
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
