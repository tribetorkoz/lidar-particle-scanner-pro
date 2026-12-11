#!/usr/bin/env python3
"""مسحٌ بلا متصفّح: يقرأ فيديو y4m ويغذّي محرّك SWEEP مباشرة، ثم يُصدّر.

الهدف: تشخيص الفرق بين هندسة السحابة وهندسة السطح (المقياس/الإزاحة) دون
الاعتماد على المتصفّح، ومقارنة قياس المحلّل بالقياس القديم.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanner_engine.live_export import export_live_world  # noqa: E402
from scanner_engine.sweep_engine import SweepSession  # noqa: E402


def y4m_frames(path, stride=6, max_frames=40):
    with open(path, "rb") as f:
        header = f.readline().decode()
        toks = {}
        for t in header.split()[1:]:
            if "=" in t:
                k, val = t.split("=", 1)
            elif len(t) > 1:
                k, val = t[0], t[1:]
            else:
                continue
            toks[k] = val
        w, h = int(toks["W"]), int(toks["H"])
        cw, ch = (w + 1) // 2, (h + 1) // 2
        n = w * h + 2 * cw * ch
        i = 0
        while len(out := []) == 0:
            line = f.readline()
            if not line:
                return
            buf = f.read(n)
            if len(buf) < n:
                return
            if i % stride == 0:
                y = np.frombuffer(buf[:w * h], np.uint8).reshape(h, w)
                u = np.frombuffer(buf[w * h:w * h + cw * ch], np.uint8).reshape(ch, cw)
                v = np.frombuffer(buf[w * h + cw * ch:], np.uint8).reshape(ch, cw)
                i420 = np.vstack([y, np.hstack([u, v])])      # Y ثم U|V جنباً إلى جنب
                bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
                yield bgr
                if i // stride + 1 >= max_frames:
                    return
            i += 1


def main(path="/tmp/sweep_room.y4m", sid="headless01"):
    s = SweepSession(quality="fast", cam_height_m=1.5)
    fed = 0
    for bgr in y4m_frames(path, stride=6, max_frames=int(sys.argv[1]) if len(sys.argv) > 1 else 22):
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            continue
        s.ingest(buf.tobytes(), 300.0, 90.0, 0.0)
        fed += 1
        time.sleep(1.1)
        p = len(s.snapshot_map()["P"])
        print(f"  frame {fed}: P={p} zones={s.zones_done if hasattr(s,'zones_done') else '?'}", flush=True)
    for k in range(40):
        time.sleep(2)
        if len(s.snapshot_map()["P"]) > 3000:
            break
    snap = s.snapshot_map()
    P = snap["P"]
    print("P", len(P), "views", len(getattr(s, "mesh_views", []) or []))
    if len(P):
        print("P bb", np.round(np.vstack([P.min(0), P.max(0)]), 2).tolist())
    out = export_live_world(s, sid)
    print("out", {k: out.get(k) for k in ("ok", "points", "worldUrl")})
    js = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "saved", f"sweep_{sid}.json")))
    print("mesh", json.dumps(js.get("mesh"), ensure_ascii=False))
    print("pointBB", js.get("pointBB"))
    print("room", json.dumps(js.get("room"), ensure_ascii=False)[:900])
    print("vis", json.dumps({k: js["vis"].get(k) for k in
                             ("floor", "ceil", "height", "width", "depth", "extent")}, ensure_ascii=False))
    print("physics", json.dumps(js.get("physics"), ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
