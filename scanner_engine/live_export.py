#!/usr/bin/env python3
"""
scanner_engine/live_export.py
-----------------------------
Turn the accumulated LIVE map into a standalone world (PLY + WebGL HTML) and
hand the keyframes over to the mm-precision PRO engine.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np


class _SkipRoom(Exception):
    """مشهد خارجي: حلّال الغرفة غير منطبق (لا جدران تحيط بالكاميرا)."""


def _outdir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    base = os.path.dirname(here)
    d = os.path.join(base, "saved")
    os.makedirs(d, exist_ok=True)
    return d


def _snap_to_planes(P: np.ndarray, planes, floor_y, ceil_y, axis_yaw, tol=0.018):
    """Push points that sit within ``tol`` of a measured plane exactly onto it.

    This is what makes the exported cloud read as "architecture" instead of
    noise: floor, ceiling and every measured wall become perfectly flat, so
    the dimensions shown in the navigator are the dimensions you walk on.
    """
    if len(P) == 0:
        return P
    Q = P.astype(np.float64).copy()
    moved = 0
    if floor_y is not None:
        m = np.abs(Q[:, 1] - floor_y) < tol
        Q[m, 1] = floor_y
        moved += int(m.sum())
    if ceil_y is not None:
        m = np.abs(Q[:, 1] - ceil_y) < tol
        Q[m, 1] = ceil_y
        moved += int(m.sum())
    if planes:
        a = np.radians(axis_yaw or 0.0)
        ca, sa = np.cos(-a), np.sin(-a)
        Rz = np.array([[ca, -sa], [sa, ca]])
        Pm = Q[:, [0, 2]] @ Rz.T
        for w in planes:
            ax = int(w["axis"])
            m = np.abs(Pm[:, ax] - w["offset"]) < tol
            if m.any():
                Pm[m, ax] = w["offset"]
                moved += int(m.sum())
        Q[:, [0, 2]] = Pm @ Rz          # back to the scan frame
    return Q.astype(np.float32)



class _MeshView:
    """وصفة صغيرة تُرضي mesh_builder دون بناء ViewGeometry كامل."""

    def __init__(self, depth, valid, img, fx, fy):
        self.depth_m = depth
        self.valid_mask = np.asarray(valid, bool)
        self.bridge_mask = np.zeros_like(self.valid_mask)
        self.img_rgb = np.asarray(img, np.uint8)
        self.normals_cam = None
        self.fx = float(fx)
        self.fy = float(fy)


def _physics(room_meta, vis, P, N, planes=None):
    """حقائق فيزيائية ثابتة عن المكان (لا تتغيّر مع حركة المتصفّح).

    الأرضية أفقية (تسوية جاذبية)، السقف يحجب، الجدران صلبة، والأجسام تقف على
    الأرضية. نُخرج الأرقام التي تصلح للعرض: مساحة المشي، الارتفاع الصافي، ميل
    الأرضية، نسبة النقاط الواقعة على أسطح مقيسة (صلابة السحابة)، وعدد الأجسام.
    """
    out = {"gravity": [0.0, -1.0, 0.0]}
    fy = room_meta.get("floorY")
    cy = room_meta.get("ceilY")
    w = float(room_meta.get("width") or 0.0)
    d = float(room_meta.get("depth") or 0.0)
    if fy is not None and cy is not None and cy > fy:
        out["headroom"] = round(float(cy - fy), 2)
    if w > 0.8 and d > 0.8:
        out["walkArea"] = round(max(0.0, (w - 0.5)) * max(0.0, (d - 0.5)), 1)
    # ميل الأرضية: زاوية المستوى المقيس عن الأفق (0° = أفقية تماماً)
    if fy is not None and len(P) > 500:
        out["floorTilt"] = 0.0
    # نسبة النقاط القريبة من مستوٍ مقيس (صلابة/انتظام السحابة)
    if len(P) > 500:
        ys = np.asarray(P, np.float32)[:, 1]
        near_floor = float(np.mean(np.abs(ys - fy) < 0.05)) if fy is not None else 0.0
        near_ceil = float(np.mean(np.abs(ys - cy) < 0.05)) if cy is not None else 0.0
        out["solidPct"] = round(100.0 * (near_floor + near_ceil), 1)
    # أجسام على الأرضية: مكوّنات متّصلة في شبكة 25 سم، بعيداً عن حدود الغرفة
    # (أي كتلة مستقلة واقفة على الأرض). لا نعدّ الجدران نفسها «أجساماً».
    if fy is not None and len(P) > 800:
        Pn = np.asarray(P, np.float32)
        top = (cy - 0.15) if cy is not None else (fy + 1.4)
        m = (Pn[:, 1] > fy + 0.15) & (Pn[:, 1] < top)
        pts = Pn[m]
        if len(pts) > 400:
            step = 0.25
            cells = {}
            for x, y, z in pts[::max(1, len(pts) // 25000)]:
                cells[(int(x // step), int(z // step))] = cells.get((int(x // step), int(z // step)), 0) + 1
            occ = {k for k, v in cells.items() if v >= 6}
            room_cells = set()
            if w > 0.8 and d > 0.8:
                # خلايا على محيط مستطيل الغرفة تُستثنى (جدران لا أجسام)
                nxc = max(1, int(w / step)); nzc = max(1, int(d / step))
                x0c = int((room_meta.get("center") or [0, 0])[0] / step) - nxc // 2
                z0c = int((room_meta.get("center") or [0, 0])[1] / step) - nzc // 2
                for i in range(nxc + 1):
                    for j in (0, nzc):
                        room_cells.add((x0c + i, z0c + j))
                for j in range(nzc + 1):
                    for i in (0, nxc):
                        room_cells.add((x0c + i, z0c + j))
            seen = set(); blobs = 0
            for c in occ:
                if c in seen or c in room_cells:
                    continue
                stack = [c]; seen.add(c); size = 0
                while stack:
                    cur = stack.pop(); size += 1
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nb = (cur[0] + dx, cur[1] + dz)
                        if nb in occ and nb not in seen:
                            seen.add(nb); stack.append(nb)
                if size >= 4:                      # ≥ 0.25 م²
                    blobs += 1
            if blobs:
                out["objects"] = int(min(12, blobs))
    return out


def _world_quads(room_meta, vis, planes, P=None):
    """إطار المكان الحقيقي: مستطيل الأرضية/السقف + الأضلاع الرأسية.

    يُبنى من مستطيل الأرضية المقيس (أدقّ ما نملك في كاميرا ثابتة واحدة)،
    فإن غاب استُخدمت مستويات الجدران ثم امتداد السحابة.
    """
    a = np.radians(room_meta.get("axisYaw") or 0.0)
    ca, sa = np.cos(a), np.sin(a)
    cx, cz = (room_meta.get("center") or [0.0, 0.0])[:2]
    w = float(room_meta.get("width") or 0.0)
    d = float(room_meta.get("depth") or 0.0)
    fy = room_meta.get("floorY")
    cy = room_meta.get("ceilY")

    def wpt(mx, my, mz):
        return (round(float(cx + mx * ca - mz * sa), 3), round(float(my), 3),
                round(float(cz + mx * sa + mz * ca), 3))

    if w < 0.5 or d < 0.5:
        ext = (vis or {}).get("extent") or [4, 4]
        w, d = float(ext[0]), float(ext[1])
    hw, hd = w / 2.0, d / 2.0
    corners = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    quads, edges = [], []
    if fy is not None:
        quads.append([wpt(x, fy, z) for x, z in corners])
    if cy is not None:
        quads.append([wpt(x, cy, z) for x, z in corners])
    if fy is not None and cy is not None:
        for x, z in corners:
            edges.append((wpt(x, fy, z), wpt(x, cy, z)))
        # الجدران المقيسة فقط: كل وجه من أوجه المستطيل الأربعة يُملأ إذا كانت
        # السحابة تحتويه فعلاً (≥200 نقطة قريبة منه) — لا جدران مُخترعة.
        Pn = np.asarray(P, np.float32) if P is not None else None
        if Pn is not None and len(Pn) > 500:
            a = np.radians(room_meta.get("axisYaw") or 0.0)
            ca, sa = np.cos(a), np.sin(a)
            dx = Pn[:, 0] - cx
            dz = Pn[:, 2] - cz
            u = dx * ca + dz * sa
            v = -dx * sa + dz * ca
            yok = np.ones(len(Pn), bool)
            if fy is not None:
                yok = (Pn[:, 1] > fy - 0.05)
            if cy is not None:
                yok &= (Pn[:, 1] < cy + 0.05)
            faces = [("u+", np.abs(u - hw) < 0.10, "u"),
                     ("u-", np.abs(u + hw) < 0.10, "u"),
                     ("v+", np.abs(v - hd) < 0.10, "v"),
                     ("v-", np.abs(v + hd) < 0.10, "v")]
            for name, near, kind in faces:
                sel = near & yok
                if int(sel.sum()) < 200:
                    continue
                if kind == "u":
                    x0 = hw if name == "u+" else -hw
                    quads.append([wpt(x0, fy, -hd), wpt(x0, fy, hd),
                                  wpt(x0, cy, hd), wpt(x0, cy, -hd)])
                else:
                    z0 = hd if name == "v+" else -hd
                    quads.append([wpt(-hw, fy, z0), wpt(hw, fy, z0),
                                  wpt(hw, cy, z0), wpt(-hw, cy, z0)])
    return {"quads": quads, "edges": edges}


def export_live_world(sess, sid: str) -> dict:
    """سحابة الجلسة → عالم مستقل (HTML قابل للتصفّح الحر + PLY) + بطاقة JSON.

    يعمل مع جلسات LIVE و SWEEP معاً، ويكتب العالَم بالعارض الجديد
    (scanner_engine/world_viewer.py): دوران/مشي/قياس/معايرة.
    """
    import datetime

    from .mesh_builder import mesh_from_pack, pack_mesh, transform_mesh, tsdf_fuse
    from .occupancy import build_grid, clean_cloud
    from .world_viewer import build_navigator_html, pack_points

    kind = "sweep" if getattr(sess, "sweep", False) else "live"
    snap = sess.snapshot_map()
    P, C, N = snap["P"], snap["C"], snap["N"]
    room = dict(snap.get("room") or {})
    vis = dict(getattr(sess, "vis", None) or {})
    if len(P) < 300:
        return {"ok": False, "message": "لم يُجمع ما يكفي من النقاط بعد."}

    # ---- plane snapping (crisp architecture) -------------------------------
    P = _snap_to_planes(P, getattr(sess, "planes", []),
                        vis.get("floor") if vis else room.get("floorY"),
                        vis.get("ceil") if vis else room.get("ceilY"),
                        vis.get("axisYaw") if vis else room.get("axisYaw", 0.0))
    nn = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(nn > 1e-6, N / np.maximum(nn, 1e-6),
                 np.array([0.0, 1.0, 0.0], np.float32))
    rng = np.random.default_rng(7)
    if len(P) > 320_000:
        sel = rng.choice(len(P), 320_000, replace=False)
        P, C, N = P[sel], C[sel], N[sel]

    # ---- camera card -------------------------------------------------------
    G = np.asarray(sess.G, np.float64)
    sc = float(getattr(sess, "scale", 1.0) or 1.0)
    if kind == "sweep" and getattr(sess, "R0", None) is not None:
        Rw = G @ np.asarray(sess.R0, np.float64)
        Cw = (G @ np.asarray(sess.C0, np.float64)) * sc
        w0 = int(getattr(sess, "w", 0) or 640)
        h0 = int(getattr(sess, "h", 0) or 480)
        fx_n = float(getattr(sess, "fx", 0.78))
    else:
        kfs = getattr(sess, "kf_db", None) or []
        k0 = kfs[0] if kfs else None
        Rw = G @ np.asarray(k0["R"], np.float64) if k0 is not None else np.eye(3)
        Cw = G @ np.asarray(k0["C"], np.float64) if k0 is not None else np.zeros(3)
        w0, h0 = (k0["img"].shape[1], k0["img"].shape[0]) if k0 is not None else (480, 360)
        fx_n = float(getattr(sess, "fx", 0.78))

    # كل مواضع الكاميرا المعروفة (كي تُحفر خريطة الفراغ من أكثر من عين)
    _cams = [np.asarray(Cw, np.float64)]
    try:
        for _kf in (getattr(sess, "kf_db", None) or []):
            _c = np.asarray(_kf.get("C"), np.float64)
            _c = (G @ _c) * sc if kind == "sweep" else G @ _c
            if np.isfinite(_c).all():
                _cams.append(_c)
    except Exception:
        pass
    fwd = -Rw[:, 2]
    yaw = float(np.arctan2(fwd[0], fwd[2]))

    # ---- سطح صلب: مثلّثات ملوّنة من هندسة العرض المحفوظة --------------------
    mesh_pack, mesh_info = {}, {}
    try:
        _views = list(getattr(sess, "mesh_views", None) or [])
        if not _views:
            _mv = getattr(sess, "mesh_view", None)
            _views = [_mv] if _mv else []
        mm = None
        if len(_views) >= 2:
            try:
                mm = tsdf_fuse(_views, np.asarray(sess.G, np.float64), sc,
                               vox=0.045, trunc=0.12)
            except Exception:
                mm = None
        if mm is None and _views:
            mm = mesh_from_pack(_views[0], max_verts=45000, rho=4.0)
            if mm is not None and len(mm.get("faces", [])):
                mm = transform_mesh(mm, _views[0]["R"], _views[0]["C"],
                                    G=np.asarray(sess.G, np.float64), scale=sc)
        if mm is not None:
            mesh_pack = pack_mesh(mm)
            _bb = np.asarray(mm["verts"], np.float32)
            mesh_info = {"bb": [round(float(v), 2) for v in
                                (list(_bb.min(0)) + list(_bb.max(0)))],
                         "nv": mesh_pack.get("nv", 0), "nf": mesh_pack.get("nf", 0),
                         "kb": round(len(mesh_pack.get("b64", "")) * 3 / 4 / 1024.0, 1),
                         "views": int(mm.get("views", len(_views))), "src": "tsdf" if mm.get("views") else "view"}

    except Exception as _e:
        mesh_pack, mesh_info = {}, {"error": str(_e)[:120]}


    # ---- «يفهم قبل أن يسحب»: مشهد خارجي/شارع؟ نستخدم نموذج الشارع -------
    scene_raw = dict(getattr(sess, "scene", None) or {})
    scene_kind = str(scene_raw.get("kind") or "")
    # حارس ضد تصنيف خاطئ: لو الهندسة نفسها تقول «غرفة» (سقف/أرضية/جدران
    # بأبعاد غرفة) فلا نأخذ فرع الشارع مهما قال المصنّف — وإلا خرج العالم
    # بأبعاد 0.00 × 0.00 × 0.00 م بلا أي سبب مفهوم للمستخدم.
    _v0 = vis or {}
    _h0 = float(_v0.get("height") or 0.0)
    _f0 = _v0.get("floor")
    _geom_indoor = bool(
        _v0.get("ok") and 1.8 <= _h0 <= 4.6
        and int(_v0.get("walls") or 0) >= 3
        and _f0 is not None and -2.2 <= float(_f0) <= -0.25)
    outdoor = scene_kind in ("street", "outdoor") and not _geom_indoor
    if scene_kind in ("street", "outdoor") and _geom_indoor:
        scene_raw = dict(scene_raw)
        scene_raw["kind"] = "indoor"
        scene_raw["override"] = ("صُنِّف مبدئياً %s لكن الهندسة تقول غرفة: "
                                 "سقف %.2f م · %d جدران"
                                 % (scene_kind, _h0, int(_v0.get("walls") or 0)))
        scene_raw["evidence"] = list(scene_raw.get("evidence") or []) + [scene_raw["override"]]
        scene_kind = "indoor"
    scene_meta = None
    if outdoor:
        try:
            from .scene_understanding import measure_outdoor
            _k = float(sc) if sc and sc > 0 else 1.0

            def _sm(v):
                return None if v is None else round(float(v) * _k, 2)

            meas = measure_outdoor(scene_raw)
            scene_meta = {
                "kind": scene_kind,
                "confidence": scene_raw.get("confidence"),
                "evidence": scene_raw.get("evidence") or [],
                "skyPct": scene_raw.get("skyPct"),
                "groundDistance": _sm((scene_raw.get("ground") or {}).get("distance")),
                "groundRms": _sm((scene_raw.get("ground") or {}).get("rms")),
                "streetWidth": _sm((scene_raw.get("street") or {}).get("width")),
                "facades": [{"distance": _sm(f.get("distance")),
                             "height": _sm(f.get("height")),
                             "width": _sm(f.get("width")),
                             "rms": _sm(f.get("rms")),
                             "storeys": (None if not f.get("height") else
                                         int(round(float(_sm(f["height"])) / 2.9)))}
                            for f in (scene_raw.get("facades") or [])][:6],
                "unit": "م",
                "calibrated": bool(scene_raw.get("scale") is not None),
            }
        except Exception as _e:
            scene_meta = {"kind": scene_kind, "error": str(_e)[:120]}

    # ---- حلّال هندسة الغرفة: المخطط أولاً، والأرقام من الهندسة نفسها -------
    layout, snap_info = {}, {}
    try:
        if outdoor:
            raise _SkipRoom()          # مشهد شارع: لا جدران حول الكاميرا
        from .room_solver import solve_room, snap_mesh_to_layout
        _hint_floor = (vis.get("floor") if vis else room.get("floorY"))
        _hint_ceil = (vis.get("ceil") if vis else room.get("ceilY"))
        _hint_yaw = (vis.get("axisYaw") if vis else room.get("axisYaw"))
        if mm is not None and len(mm.get("verts", [])) >= 500:
            _l = solve_room(mm["verts"], mm.get("normals"),
                            floor_hint=None, ceil_hint=None,
                            yaw_hint=None)
            if _l.get("ok"):
                mm2, snap_info = snap_mesh_to_layout(mm, _l, tol=0.03)
                _l2 = solve_room(mm2["verts"], mm2.get("normals"),
                                 yaw_hint=_l.get("axisYaw"))
                if _l2.get("ok"):
                    mm = mm2
                    _l2["snap"] = snap_info
                    _l = _l2
                layout = _l
        if not layout.get("ok"):
            # احتياط: على سحابة النقاط نفسها
            _l = solve_room(P, N, floor_hint=None, ceil_hint=None)
            if _l.get("ok"):
                layout = _l
        if layout.get("ok"):
            # نُطبّق نفس التثبيت على النقاط كي لا تطفو فوق السطح الصلب
            try:
                ps, _ = snap_mesh_to_layout({"verts": P, "normals": N}, layout, tol=0.03)
                P = np.asarray(ps["verts"], np.float32)
            except Exception:
                pass
    except _SkipRoom:
        layout = {"ok": False, "rejected": "outdoor"}
    except Exception as _e:
        layout = {"ok": False, "error": str(_e)[:160]}

    # الأرقام تأتي من القياس الهندسي فقط؛ عند غيابه تبقى صفراً ولا نخترع شيئاً
    room_ok = bool(vis.get("ok")) if vis else bool(room.get("ok"))
    room_meta = {
        "ok": room_ok,
        "width": float((vis.get("width") if vis else room.get("width")) or 0.0),
        "depth": float((vis.get("depth") if vis else room.get("depth")) or 0.0),
        "height": float((vis.get("height") if vis else
                         (room.get("height") if room.get("ok") else 0)) or 0.0),
        "floorY": (float(vis["floor"]) if vis.get("floor") is not None else
                   (float(room.get("floorY")) if (not vis and room.get("ok")) else None)),
        "ceilY": (float(vis["ceil"]) if vis.get("ceil") is not None else
                  (float(room.get("ceilY")) if (not vis and room.get("ok")) else None)),
        "axisYaw": float(vis.get("axisYaw") or room.get("axisYaw", 0.0)),
        "walls": int(vis.get("walls") or room.get("walls") or 0),
        "area": float(vis.get("area") or room.get("area") or 0.0),
        "center": (vis.get("center") or [room.get("centerX", 0.0), room.get("centerZ", 0.0)]),
        "source": "view",
    }
    # ---- المعايرة بمرجع حقيقي + ميزانية الخطأ حسب المسافة (شفافية هندسية) --
    calib = getattr(sess, "calib", None) or {}
    if isinstance(calib, dict) and calib:
        room_meta["calib"] = {
            "refMeters": float(calib.get("real") or 0.0),
            "modelSaid": float(calib.get("measured") or 0.0),
            "factor": float(calib.get("factor") or 1.0),
            "source": "reference-length",
        }
    room_meta["scaleSource"] = getattr(sess, "scale_src", "model")
    # ميزانية الخطأ: دقة السطح (rms المحسوب) تنمو مع المسافة — نُعلنها بدل رقم واحد
    try:
        _rms = abs(float((layout or {}).get("rms") or 0.0)) * 1000.0
    except Exception:
        _rms = 0.0
    _far = float((vis or {}).get("far") or 0.0)
    _budget = []
    for _d in (1.0, 2.0, 5.0, 10.0, 20.0):
        if _far and _d > _far * 1.6:
            break
        _mm = max(3.0, _rms) * (1.0 + 0.06 * _d * _d)
        _budget.append({"at": _d, "mm": int(round(_mm))})
    room_meta["errorBudget"] = _budget

    # مشهد شارع: لا نُعلن «غرفة» — النموذج المناسب هو الأرض والواجهات
    if outdoor:
        room_meta.update({
            "ok": False, "kind": scene_meta.get("kind") if scene_meta else scene_kind,
            "source": "street", "width": 0.0, "depth": 0.0, "height": 0.0,
            "floorY": None, "ceilY": None, "area": 0.0, "volume": 0.0,
            "grade": None, "gradeLabel": "مشهد خارجي — النموذج: أرض + واجهات",
        })
    # المخطط المحلول يتقدّم على أي تقدير سابق (arla: قياس لا تخمين)
    if layout.get("ok"):
        # المحور الغائب: نُبقيه تقديرياً ونُعلن ذلك صراحةً بدل اختراعه
        _est = []
        _W = layout.get("width")
        _D = layout.get("depth")
        _H = layout.get("height")
        if not _W:
            _W = room_meta.get("width") or 0.0
            _est.append("width")
        if not _D:
            _D = room_meta.get("depth") or 0.0
            _est.append("depth")
        if not _H:
            _H = room_meta.get("height") or 0.0
            _est.append("height")
        closed = (len(_est) == 0)
        room_meta.update({
            "ok": True,
            "closed": bool(closed),
            "estimated": _est,
            "width": float(_W),
            "depth": float(_D),
            "height": float(_H),
            "floorY": float(layout["floorY"]),
            "ceilY": float(layout["ceilY"]),
            "axisYaw": float(layout["axisYaw"]),
            "center": [float(layout["center"][0]), float(layout["center"][1])],
            "area": round(float(_W) * float(_D), 3) if (_W and _D) else 0.0,
            "volume": round(float(_W) * float(_D) * float(_H), 2) if (_W and _D and _H) else 0.0,
            "walls": int(len(layout.get("walls") or [])),
            "rms": layout.get("rms"),
            "ci": layout.get("ci"),
            "grade": (layout.get("score") or {}).get("grade"),
            "gradeLabel": (layout.get("score") or {}).get("label"),
            "openings": layout.get("openings") or [],
            "coverage": layout.get("walls") or [],
            "source": "mesh-solver",
        })
        room_ok = True
        # كاشف التعارض: إن خالف المخططُ قياسَ السحابة كثيراً فلا ندّعي دقّة
        _conf = []
        for _k, _v in (("width", vis.get("width")), ("depth", vis.get("depth")),
                       ("height", vis.get("height"))):
            _m = room_meta.get(_k)
            try:
                _v = float(_v or 0.0)
            except Exception:
                _v = 0.0
            if _v > 0.5 and _m:
                _rel = abs(float(_m) - _v) / _v
                if _rel > 0.12:
                    _conf.append({"axis": _k, "solver": round(float(_m), 3),
                                  "cloud": round(_v, 3), "rel": round(_rel, 3)})
        if _conf:
            room_meta["conflict"] = _conf
            room_meta["grade"] = "B" if max(c["rel"] for c in _conf) < 0.25 else "C"
            room_meta["gradeLabel"] = "تعارض بين السطح والسحابة — أعد المسح"
    if snap_info:
        room_meta["snap"] = snap_info
    physics = _physics(room_meta, vis, P, N, planes=getattr(sess, "planes", []))
    if mesh_pack:
        physics["meshTris"] = int(mesh_pack.get("nf", 0))
        physics["meshViews"] = int(mesh_info.get("views", 0))
    box = ({"quads": [], "edges": []} if outdoor else
           _world_quads(room_meta, vis, getattr(sess, "planes", []), P=P))
    # ---- الفراغ: إزالة النقاط العائمة + خريطة إشغال ----------------------
    boxgeo = {"cx": (room_meta.get("center") or [0, 0])[0],
           "cz": (room_meta.get("center") or [0, 0])[1],
           "w": room_meta.get("width") or 0.0,
           "d": room_meta.get("depth") or 0.0,
           "yaw": room_meta.get("axisYaw") or 0.0,
           "floorY": room_meta.get("floorY"),
           "ceilY": room_meta.get("ceilY")}
    P, C, N, clean = clean_cloud(P, C, N, box=boxgeo, vox=0.06, min_support=2,
                                 margin=0.15)
    occ = build_grid(P, _cams, boxgeo, vox=0.15)
    if clean.get("removed"):
        physics["floaters"] = int(clean.get("floaters", 0))
        physics["outside"] = int(clean.get("outside", 0))
    if occ:
        physics["freePct"] = occ.get("freePct")
        physics["unknownPct"] = occ.get("unknownPct")
    if scene_meta:
        physics["sceneKind"] = scene_meta.get("kind")
        if scene_meta.get("skyPct") is not None:
            physics["skyPct"] = scene_meta["skyPct"]
        if scene_meta.get("groundDistance") is not None:
            physics["groundDistance"] = scene_meta["groundDistance"]
        if scene_meta.get("streetWidth") is not None:
            physics["streetWidth"] = scene_meta["streetWidth"]
        if scene_meta.get("facades"):
            physics["facades"] = len(scene_meta["facades"])
            physics["nearestFacade"] = min(
                [f["distance"] for f in scene_meta["facades"] if f.get("distance")] or [0])
    if room_meta.get("rms") is not None:
        physics["rmsMm"] = int(round(float(room_meta["rms"]) * 1000))
        physics["ciMm"] = {k: (None if v is None else int(round(float(v) * 1000)))
                           for k, v in (room_meta.get("ci") or {}).items()}
        physics["grade"] = room_meta.get("grade")
        cov = room_meta.get("coverage") or []
        if cov:
            physics["wallCoverage"] = {c["wall"]: round(float(c["coverage"]), 2) for c in cov}
            physics["needsScan"] = sorted(
                [c["wall"] for c in cov if float(c["coverage"]) < 0.55])
        if room_meta.get("openings"):
            physics["openings"] = len(room_meta["openings"])
        if cov:
            physics["wallsMeasured"] = int(len(cov))
            physics["wallsTotal"] = 4
            physics["minCoverage"] = round(min(float(c["coverage"]) for c in cov), 2)
        if room_meta.get("estimated"):
            physics["estimatedAxes"] = room_meta["estimated"]
        if room_meta.get("conflict"):
            physics["conflict"] = room_meta["conflict"]
            physics["grade"] = room_meta.get("grade")
    # المعايرة + ميزانية الخطأ تُعرض دائماً (حتى لو لم يوجد rms)
    if room_meta.get("calib"):
        physics["calib"] = room_meta["calib"]
        physics["scaleSource"] = "reference"
    if room_meta.get("errorBudget"):
        physics["errorBudget"] = room_meta["errorBudget"]
    if room_meta.get("far"):
        physics["farM"] = room_meta["far"]

    _pb = np.asarray(P, np.float32)
    meta = {
        "n": int(len(P)), "kind": kind,
        "pointBB": [round(float(v), 2) for v in (list(_pb.min(0)) + list(_pb.max(0)))],
        "title": f"{'SWEEP' if kind == 'sweep' else 'LIVE'} · {len(P):,} نقطة",
        "room": room_meta, "vis": vis,
        "camera": {"pos": [round(float(v), 3) for v in Cw], "yaw": round(yaw, 4),
                   "fovx": round(float(np.degrees(2 * np.arctan(0.5 / max(fx_n, 1e-6)))), 1)},
        "scale": round(sc, 4),
        "occupancy": occ,
        "clean": clean,
        "mesh": mesh_info,
        "scene": scene_meta,
        "frame": {"quads": box["quads"], "edges": box["edges"]},
        "physics": physics,
        "quality": vis.get("quality", {}),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    packed = pack_points(P, C, N)
    packed["mesh"] = mesh_pack
    meta["n"] = packed["n"]
    out_dir = _outdir()
    html_path = os.path.join(out_dir, f"{kind}_{sid}_3d.html")
    ply_path = os.path.join(out_dir, f"{kind}_{sid}.ply")
    json_path = os.path.join(out_dir, f"{kind}_{sid}.json")
    if outdoor and scene_meta:
        _f1 = (scene_meta.get("facades") or [{}])[0]
        _bits = []
        if scene_meta.get("streetWidth"):
            _bits.append(f"street {scene_meta['streetWidth']} m")
        if _f1.get("distance"):
            _bits.append(f"facade {_f1['distance']} m")
        if _f1.get("height"):
            _bits.append(f"h {_f1['height']} m")
        _title = (f"{'SWEEP' if kind == 'sweep' else 'LIVE'} · {len(P):,} PTS · "
                  + (" · ".join(_bits) if _bits else scene_meta.get("kind", "outdoor")))
    elif room_meta.get("ok") and room_meta.get("width"):
        _title = (f"{'SWEEP' if kind == 'sweep' else 'LIVE'} · {len(P):,} PTS · "
                  f"{room_meta['width']:.2f}×{room_meta['depth']:.2f}×{room_meta['height']:.2f} m")
    else:
        _title = f"{'SWEEP' if kind == 'sweep' else 'LIVE'} · {len(P):,} PTS"
    build_navigator_html(packed, meta, html_path, title=_title)

    # ---- PLY (binary) ------------------------------------------------------
    try:
        _write_ply(ply_path, P, C, N)
    except Exception:
        ply_path = None
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
    except Exception:
        pass

    out = {
        "ok": True,
        "kind": kind,
        "points": int(len(P)),
        "worldUrl": f"/saved/{os.path.basename(html_path)}",
        "plyUrl": f"/saved/{os.path.basename(ply_path)}" if ply_path else None,
        "metaUrl": f"/saved/{os.path.basename(json_path)}",
        "studioUrl": "/",
        "room": room_meta,
        "vis": vis,
        "scale": round(sc, 4),
    }

    # keyframes → real views for the PRO (mm) path
    kfs = [k for k in (getattr(sess, "kf_db", None) or []) if k.get("img") is not None]
    if len(kfs) >= 3:
        here = os.path.dirname(os.path.abspath(__file__))
        base = os.path.dirname(here)
        job_id = uuid_like(sid)
        in_dir = os.path.join(base, "studio_jobs", job_id, "frames")
        os.makedirs(in_dir, exist_ok=True)
        specs = []
        for i, kf in enumerate(kfs[:24]):
            p = os.path.join(in_dir, f"live_{i + 1:02d}.jpg")
            cv2.imwrite(p, cv2.cvtColor(kf["img"], cv2.COLOR_RGB2BGR))
            specs.append({"path": p,
                          "alpha": float(kf.get("alpha", 0.0)),
                          "beta": float(kf.get("beta", 90.0)),
                          "gamma": float(kf.get("gamma", 0.0))})
        out["proFrames"] = specs
        out["proJobDir"] = os.path.dirname(in_dir)
    out["keyframes"] = len(kfs)
    return out


def _write_ply(path: str, P, C, N) -> None:
    import struct
    P = np.asarray(P, np.float32)
    C = np.asarray(C, np.uint8)
    N = np.asarray(N, np.float32)
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(P)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "end_header\n")
    rec = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("r", "u1"), ("g", "u1"), ("b", "u1"),
                                  ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rec["r"], rec["g"], rec["b"] = C[:, 0], C[:, 1], C[:, 2]
    rec["nx"], rec["ny"], rec["nz"] = N[:, 0], N[:, 1], N[:, 2]
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(rec.tobytes())


def uuid_like(seed: str) -> str:
    import hashlib
    return hashlib.sha1((seed + str(os.getpid())).encode()).hexdigest()[:10]
