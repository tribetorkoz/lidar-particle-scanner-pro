#!/usr/bin/env python3
"""
scanner_engine/live_worker.py
-----------------------------
Standalone process that owns the LIVE reconstruction engine.

Why a separate process: MoGe-2 peaks around 1.3 GB of RSS on this class of
machine, and the studio itself already holds the job state. Running the live
session in-process risks an OOM kill of the whole studio; here the worker can
die and be restarted without losing the UI. The studio simply proxies
`/api/live/*` to this process (see web_studio._live_proxy).

    python -m scanner_engine.live_worker --port 8181
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

os.environ.setdefault("MOGE_THREADS", "2")   # both cores when idle…

import cv2          # noqa: F401  (kept warm for the first frame)
import numpy as np

from .live_export import export_live_world
from .live_engine import LiveSession

SESSIONS: dict = {}
LOCK = threading.RLock()
STARTED = {"t": 0.0}
LAST_REQ = {"t": time.time()}
IDLE_EXIT_S = float(os.environ.get("LIVE_IDLE_EXIT", "600"))

# ---- ONE MoGe-2 instance for the whole process -------------------------------
# Loading it costs ~760 MB, so it is created once, warmed at boot, reused by
# every session, and serialised (ORT Run is not re-entrant here).
_PRED = {"p": None, "lock": threading.RLock()}   # re-entrant: infer_view → _predictor()


def _mem_avail() -> str:
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                return str(int(l.split()[1]) // 1024)
    except Exception:
        pass
    return "?"


def _nice(level: int = 5) -> None:
    """Lower this thread's priority so video frames always win over inference.

    ORT creates its thread pool inside the calling thread, and the pool
    inherits that thread's nice value — which is why the depth inference has
    to be *created* from a niced thread: the keyframe then runs at nice 5
    while the HTTP/frame threads stay at 0 and preempt it instantly.
    """
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), level)
    except Exception:
        pass


def _predictor():
    with _PRED["lock"]:
        if _PRED["p"] is None:
            _nice(5)
            from .depth_moge2 import MoGe2Predictor
            _PRED["p"] = MoGe2Predictor(num_tokens=700)
        return _PRED["p"]


class SharedMoGe:
    """Thread-safe singleton facade handed to LiveSession."""

    @property
    def _session(self):
        return getattr(_PRED["p"], "_session", None)

    def infer_view(self, *a, **k):
        with _PRED["lock"]:
            return _predictor().infer_view(*a, **k)


def _warm_model():
    """Load the network before the first keyframe arrives (≈1.3 s of the 5 s).

    Runs in a daemon thread so the HTTP port is up immediately; the first
    keyframe simply waits on `_PRED["lock"]` until the weights are resident.
    """
    if os.environ.get("LIVE_WARM", "1") == "0":
        return
    try:
        t0 = time.time()
        p = _predictor()                     # creates the ORT pool at nice 5
        p._ensure_session()
        print("[live-worker] MoGe-2 session warm (%.1fs, %s MB avail)"
              % (time.time() - t0, _mem_avail()), flush=True)
    except Exception as exc:                     # pragma: no cover
        print("[live-worker] warm-up failed:", exc, flush=True)


def _new_session(quality: str = "fast", cam_height_m=None, kind: str = "live"):
    if kind == "sweep":
        from .sweep_engine import SweepSession
        sess = SweepSession(quality=quality, cam_height_m=cam_height_m,
                            moge_factory=SharedMoGe)
    else:
        sess = LiveSession(quality=quality, cam_height_m=cam_height_m,
                           moge_factory=SharedMoGe)
    sid = uuid.uuid4().hex[:10]
    with LOCK:
        SESSIONS[sid] = sess
        while len(SESSIONS) > 1:
            SESSIONS.pop(next(iter(SESSIONS)), None)
    return sid, sess


class LiveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LidarLive/1.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/health", "/"):
            self._json(200, {"ok": True, "sessions": len(SESSIONS)})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        LAST_REQ["t"] = time.time()
        path = urlparse(self.path).path.lstrip("/")
        length = int(self.headers.get("Content-Length", "0"))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception:
            data = {}

        api = path.split("/")[1] if path.startswith("api/") else ""
        op = path.rsplit("/", 1)[-1]
        if api not in ("live", "sweep"):
            self._json(404, {"error": "unknown endpoint"})
            return

        if op == "ping":
            # warming hook: the UI calls this when the page opens, so the
            # ~1.3 s model load overlaps with the user granting camera access
            p = _PRED["p"]
            self._json(200, {"ok": True,
                             "warm": bool(p is not None and getattr(p, "_session", None) is not None),
                             "avail": _mem_avail(), "sessions": len(SESSIONS)})
            return

        if op == "start":
            ch = data.get("camHeight")
            sid, _ = _new_session(str(data.get("quality", "fast")),
                                  float(ch) if ch else None, api)
            self._json(200, {"ok": True, "sessionId": sid,
                             "camHeight": float(ch) if ch else None})
            return

        sid = str(data.get("session", ""))
        sess = SESSIONS.get(sid)
        if sess is None:
            self._json(404, {"error": "الجلسة غير موجودة — ابدأ من جديد."})
            return

        if op == "frame":
            durl = str(data.get("image", ""))
            b64 = durl.split(",", 1)[1] if "," in durl else durl
            try:
                raw = base64.b64decode(b64)
            except Exception:
                self._json(400, {"error": "إطار غير صالح"})
                return
            try:
                out = sess.ingest(raw, float(data.get("alpha", 0.0)),
                                  float(data.get("beta", 90.0)),
                                  float(data.get("gamma", 0.0)))
            except Exception as exc:
                traceback.print_exc()
                self._json(500, {"error": f"فشل معالجة الإطار: {exc}"})
                return
            self._json(200, out)
            return

        if op == "calibrate":
            fn = getattr(sess, "calibrate_reference", None)
            if fn is None:
                self._json(400, {"error": "هذه الجلسة ليست مسحاً ثابتاً"})
                return
            try:
                out = fn(data.get("p1") or [0, 0], data.get("p2") or [0, 0],
                         float(data.get("meters") or 0.0))
            except Exception as exc:
                traceback.print_exc()
                self._json(500, {"error": f"فشل المعايرة: {exc}"})
                return
            self._json(200 if out.get("ok") else 400, out)
            return

        if op == "expand":
            fn = getattr(sess, "expand", None)
            if fn is None:
                self._json(400, {"error": "هذه الجلسة ليست مسحاً ثابتاً"})
                return
            try:
                self._json(200, fn())
            except Exception as exc:
                self._json(500, {"error": f"فشل التوسيع: {exc}"})
            return

        if op == "reset":
            with LOCK:
                SESSIONS.pop(sid, None)
            self._json(200, {"ok": True})
            return

        if op == "finish":
            try:
                out = export_live_world(sess, sid)
            except Exception as exc:
                traceback.print_exc()
                self._json(500, {"error": f"فشل حفظ العالم: {exc}"})
                return
            self._json(200, out)
            return

        self._json(404, {"error": "unknown endpoint"})


def _idle_watchdog():
    """Free the ~1.1 GB of MoGe weights once nobody is streaming.

    A PRO/room scan runs in the studio process, so an idle live worker holding
    the model would starve it.  The studio restarts the worker on demand.
    """
    while True:
        time.sleep(15)
        idle = time.time() - max(LAST_REQ["t"], STARTED["t"])
        busy = any(getattr(s, "kf_busy", False) for s in list(SESSIONS.values()))
        if idle > IDLE_EXIT_S and not busy:
            print("[live-worker] idle for %ds — exiting to free memory" % idle, flush=True)
            os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8181)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    threading.Thread(target=_warm_model, daemon=True).start()
    threading.Thread(target=_idle_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), LiveHandler)
    srv.daemon_threads = True
    print(f"[live-worker] listening on {args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
