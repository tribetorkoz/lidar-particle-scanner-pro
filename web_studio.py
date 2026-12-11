#!/usr/bin/env python3
"""
web_studio.py — Interactive Local & Cloud Web Studio for LiDAR Particle Scanner Pro
===================================================================================
Archival Dot-Matrix / Perforated Tractor-Feed / Diagnostic Telemetry Edition.

Run with:
    python web_studio.py --port 8080
    python web_studio.py --port 8080 --share
"""

from __future__ import annotations
import argparse
import base64
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# Windows consoles default to cp1252; the studio prints Arabic text and emoji,
# which would raise UnicodeEncodeError before the server starts listening.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np

from scanner_engine.pipeline import run_particle_scanner_pipeline
from scanner_engine.live_ui import LIVE_HTML
from scanner_engine.sweep_ui import SWEEP_HTML
from scanner_engine.pocket_ui import (
    POCKET_HTML,
    POCKET_ICON_SVG,
    POCKET_MANIFEST,
    POCKET_SERVICE_WORKER,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "studio_jobs")

def _list_worlds(limit: int = 24):
    """العوالم الممسوحة المحفوظة (SWEEP/LIVE) — الأحدث أولاً.

    كل تصدير يكتب ``<kind>_<id>_3d.html`` + بطاقة ``<kind>_<id>.json``؛
    البطاقة تحمل الأبعاد المقيسة والمقياس، فنعرضها في الاستوديو مباشرة.
    """
    import glob
    import json as _json
    out = []
    for card in sorted(glob.glob(os.path.join(BASE_DIR, "saved", "*.json")),
                       key=os.path.getmtime, reverse=True):
        try:
            with open(card, "r", encoding="utf-8") as f:
                meta = _json.load(f)
        except Exception:
            continue
        html = card[:-5] + "_3d.html"
        if not os.path.isfile(html):
            continue
        ply = card[:-5] + ".ply"
        room = meta.get("room") or {}
        occ = meta.get("occupancy") or {}
        cln = meta.get("clean") or {}
        out.append({
            "file": os.path.basename(html),
            "url": "/saved/" + os.path.basename(html),
            "plyUrl": "/saved/" + os.path.basename(ply) if os.path.isfile(ply) else None,
            "kind": meta.get("kind", "live"),
            "points": int(meta.get("n") or 0),
            "scale": meta.get("scale", 1.0),
            "created": meta.get("created", ""),
            "room": room,
            "scene": {k: (meta.get("scene") or {}).get(k) for k in
                      ("kind", "confidence", "streetWidth", "groundDistance")}
            | {"facade": ((meta.get("scene") or {}).get("facades") or [{}])[0]},
            "freePct": occ.get("freePct"),
            "unknownPct": occ.get("unknownPct"),
            "floaters": int(cln.get("floaters") or 0),
            "mtime": os.path.getmtime(html),
        })
        if len(out) >= limit:
            break
    return out


os.makedirs(JOBS_DIR, exist_ok=True)

PREDICTOR_LOCK = threading.Lock()
# ---------------------------------------------------------------- LIVE state
# (the engine itself runs in scanner_engine.live_worker — see _live_proxy)

JOBS_STATE: dict = {}
_TUNNEL_PROC = None
PUBLIC_URL = os.environ.get("LIDAR_PUBLIC_URL") or None   # يُمرَّر بنف خارجي أو يُملأ عبر --share
_PUB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved", ".public_url")


def _public_url():
    """الرابط العام: من المتغيّر، أو من ملف يكتبه مشرف النفق (يعيش أطول من العملية)."""
    if PUBLIC_URL:
        return PUBLIC_URL
    try:
        with open(_PUB_FILE, "r", encoding="utf-8") as f:
            u = f.read().strip()
        return u or None
    except Exception:
        return None


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LIDAR PARTICLE SCANNER // استوديو المسح الجزيئي ثلاثي الأبعاد</title>
<style>
  :root {
    --mat-bg: #191816;
    --mat-accent: #272521;
    --paper: #e6e3d8;
    --paper-hi: #f0ede3;
    --paper-dim: #dad6c8;
    --ink: #1b1d18;
    --ink-soft: #4e5344;
    --olive: #5b6246;
    --olive-hi: #3c432a;
    --sprocket-bg: #191816;
    --font-mono: ui-monospace, "JetBrains Mono", "SFMono-Regular", "Cascadia Mono", "Courier New", monospace;
    --font-ar: system-ui, -apple-system, "Segoe UI", "Noto Sans Arabic", Tahoma, sans-serif;
    --paper-grain: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.68' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='200' height='200' filter='url(%23g)' opacity='0.58'/%3E%3C/svg%3E");
  }

  /* Optional Night-Phosphor Archival Inversion */
  body.phosphor-theme {
    --mat-bg: #080907;
    --mat-accent: #10120e;
    --paper: #151813;
    --paper-hi: #1c2019;
    --paper-dim: #10130e;
    --ink: #d8dcc8;
    --ink-soft: #969e82;
    --olive: #95a46c;
    --olive-hi: #b8c989;
    --sprocket-bg: #070806;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    min-height: 100vh;
    background:
      radial-gradient(ellipse at 18% 12%, rgba(92, 88, 76, 0.28) 0%, transparent 52%),
      radial-gradient(ellipse at 85% 88%, rgba(70, 74, 58, 0.24) 0%, transparent 50%),
      linear-gradient(160deg, var(--mat-accent) 0%, var(--mat-bg) 100%);
    color: var(--ink);
    font-family: var(--font-ar);
    padding: 22px 14px 54px;
  }

  /* Continuous Tractor-Feed Fanfold Sheet */
  .fanfoldSheet {
    max-width: 1320px;
    margin: 0 auto;
    background-color: var(--paper);
    background-image: var(--paper-grain);
    background-blend-mode: multiply;
    border: 1.5px solid var(--ink);
    box-shadow:
      0 28px 70px rgba(0, 0, 0, 0.68),
      0 4px 14px rgba(0, 0, 0, 0.42),
      4px 4px 0 rgba(0, 0, 0, 0.35);
    display: grid;
    grid-template-columns: 44px 1fr 30px;
    position: relative;
  }
  body.phosphor-theme .fanfoldSheet {
    background-blend-mode: soft-light;
  }

  /* Left Tractor-Feed Punched Margin */
  .tractorRail {
    border-left: 1px dotted var(--ink);
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 12px 0;
    background: rgba(0, 0, 0, 0.025);
    gap: 18px;
  }
  .punchIndexBox {
    width: 28px;
    border: 1px solid var(--ink);
    font-family: var(--font-mono);
    font-size: 8px;
    font-weight: 700;
    line-height: 12px;
    text-align: center;
    position: relative;
    background: var(--paper-hi);
    margin-bottom: 4px;
    direction: ltr;
  }
  .punchIndexBox div { border-bottom: 1px solid var(--ink); }
  .punchIndexBox div:last-child { border-bottom: none; }
  .punchIndexDot {
    width: 11px; height: 11px; border-radius: 50%;
    background: var(--ink);
    position: absolute; right: -5px; top: 12px;
  }
  .sprocketTrack {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    padding: 4px 0;
  }
  .sprocketHole {
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: var(--sprocket-bg);
    box-shadow:
      inset 0 2px 4px rgba(0, 0, 0, 0.85),
      inset 0 0 0 1px rgba(0, 0, 0, 0.55),
      0 1px 0 rgba(255, 255, 255, 0.55);
  }

  /* Right Vertical Rotated Section Numbers (1/3, 2/3, 3/3) */
  .sectionIndexRail {
    border-right: 1px dotted var(--ink);
    display: grid;
    grid-template-rows: auto 1fr auto;
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    color: var(--ink-soft);
    background: rgba(0, 0, 0, 0.02);
  }
  .secIdxCell {
    writing-mode: vertical-rl;
    display: flex;
    align-items: center;
    justify-content: center;
    letter-spacing: 0.2em;
    padding: 18px 0;
    border-bottom: 1px dotted var(--ink);
    direction: ltr;
  }
  .secIdxCell:last-child { border-bottom: none; }

  /* Center Sheet Content */
  .sheetCenter {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }

  /* Crisp 1px Perforated Dotted Tear Rules */
  .perfH {
    height: 1px;
    width: 100%;
    background-image: repeating-linear-gradient(to right, var(--ink) 0, var(--ink) 2px, transparent 2px, transparent 5px);
    opacity: 0.72;
  }

  .mono {
    font-family: var(--font-mono);
    direction: ltr;
    unicode-bidi: embed;
  }

  /* ================= SECTION 1/3: DOT-MATRIX MASTHEAD ================= */
  .masthead {
    padding: 16px 22px 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .mastTopMeta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-family: var(--font-mono);
    font-size: 10.5px;
    letter-spacing: 0.09em;
    color: var(--ink-soft);
    direction: ltr;
  }
  .metaPills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .tagBox {
    border: 1px solid var(--ink);
    padding: 2px 8px;
    background: var(--paper-hi);
    color: var(--ink);
    font-weight: 700;
    font-size: 10px;
  }
  .tagBox.olive {
    background: var(--olive);
    color: var(--paper-hi);
  }
  .themeSwitchBtn {
    appearance: none;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    padding: 3px 10px;
    cursor: pointer;
    letter-spacing: 0.06em;
  }
  .themeSwitchBtn:hover {
    background: var(--ink);
    color: var(--paper-hi);
  }

  .mastMainRow {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 20px;
    align-items: center;
  }
  .dotMatrixWrap {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  #dotMatrixSvgWrap {
    width: 100%;
    overflow: hidden;
    direction: ltr;
    text-align: left;
  }
  #dotMatrixSvgWrap svg {
    max-width: 100%;
    height: auto;
    display: block;
  }
  .arHeadlineRow {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }
  .arHeadlineRow h1 {
    font-size: 20px;
    font-weight: 900;
    color: var(--ink);
    letter-spacing: -0.01em;
  }
  .arSub {
    font-size: 12.5px;
    color: var(--ink-soft);
    line-height: 1.55;
  }

  /* 4x3 Concave Astroid Star Matrix (Reference Image 5) */
  .astroidClusterBox {
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    padding: 8px 12px;
    display: flex;
    align-items: center;
    gap: 12px;
    direction: ltr;
  }
  .astroidGrid {
    display: grid;
    grid-template-columns: repeat(4, 16px);
    grid-template-rows: repeat(3, 16px);
    gap: 3px;
    align-items: center;
    justify-items: center;
  }
  .astNode {
    width: 14px;
    height: 14px;
     transition: transform 0.25s ease, opacity 0.2s ease;
  }
  .astNode.dim { opacity: 0.28; }
  .astNode.pulse { transform: scale(1.22) rotate(45deg); }
  .rpyMiniTable {
    border-left: 1px dotted var(--ink);
    padding-left: 10px;
    font-family: var(--font-mono);
    font-size: 10px;
    line-height: 1.45;
    color: var(--ink);
  }
  .rpyMiniTable div { display: flex; justify-content: space-between; gap: 10px; border-bottom: 1px solid rgba(27,29,24,0.18); }
  .rpyMiniTable div:last-child { border-bottom: none; }

  /* ================= SECTION 2/3: MAIN TECHNICAL WORKBENCH ================= */
  .workbenchGrid {
    display: grid;
    grid-template-columns: 405px 1fr;
    min-height: 690px;
  }
  .leftControlDeck {
    border-left: 1px dotted var(--ink);
    display: flex;
    flex-direction: column;
  }
  .deckModule {
    padding: 14px 18px;
    border-bottom: 1px dotted var(--ink);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .deckModule:last-child { border-bottom: none; }

  .modHeader {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 800;
    color: var(--ink);
  }
  .modCode {
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    color: var(--olive-hi);
    direction: ltr;
  }

  /* Tactile Dropzone */
  #dropZone {
    border: 1.5px dashed var(--ink);
    background: var(--paper-hi);
    padding: 15px 14px;
    text-align: center;
    cursor: pointer;
    position: relative;
    transition: all 0.16s ease;
  }
  #dropZone:hover, #dropZone.dragover {
    background: var(--paper-dim);
    box-shadow: inset 0 0 0 1px var(--ink);
  }
  #dropZone .dzTitle {
    font-size: 13.5px;
    font-weight: 800;
    color: var(--ink);
    margin-bottom: 4px;
  }
  #dropZone .dzSub {
    font-size: 11.5px;
    color: var(--ink-soft);
    line-height: 1.5;
  }

  /* Live Client-Side ASCII / Halftone Matrix Pre-Scanner (Images 3 & 4!) */
  .asciiMatrixCard {
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    display: flex;
    flex-direction: column;
  }
  .asciiToolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 8px;
    border-bottom: 1px dotted var(--ink);
    font-family: var(--font-mono);
    font-size: 9.5px;
    direction: ltr;
  }
  .asciiModeBtns { display: flex; gap: 4px; }
  .miniTab {
    appearance: none;
    border: 1px solid var(--ink);
    background: transparent;
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 9px;
    font-weight: 700;
    padding: 1px 6px;
    cursor: pointer;
  }
  .miniTab.active {
    background: var(--ink);
    color: var(--paper-hi);
  }
  .asciiStage {
    position: relative;
    height: 168px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--paper);
    direction: ltr;
  }
  #asciiPre {
    font-family: var(--font-mono);
    font-size: 5.2px;
    line-height: 5.2px;
    letter-spacing: 0.4px;
    color: var(--ink);
    white-space: pre;
    text-align: center;
    font-weight: 700;
    user-select: none;
  }
  #halftoneCanvas {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: none;
  }
  #rawPreviewImg {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: none;
    filter: contrast(1.04);
  }
  .asciiFooterStats {
    padding: 4px 8px;
    border-top: 1px dotted var(--ink);
    font-family: var(--font-mono);
    font-size: 9.5px;
    color: var(--ink-soft);
    display: flex;
    justify-content: space-between;
    direction: ltr;
  }

  /* Archival Contact-Sheet Thumbnails */
  #thumbList {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(68px, 1fr));
    gap: 6px;
  }
  .thumbItem {
    position: relative;
    aspect-ratio: 1;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    padding: 3px;
    cursor: pointer;
  }
  .thumbItem.selected {
    box-shadow: 2px 2px 0 var(--ink);
    background: var(--ink);
  }
  .thumbItem img { width: 100%; height: 100%; object-fit: cover; filter: grayscale(25%) contrast(1.06); }
  .thumbIdx {
    position: absolute;
    bottom: 3px;
    right: 3px;
    background: var(--paper);
    color: var(--ink);
    border: 1px solid var(--ink);
    font-family: var(--font-mono);
    font-size: 9px;
    font-weight: 800;
    padding: 0 4px;
    direction: ltr;
  }
  .thumbDel {
    position: absolute;
    top: 3px;
    left: 3px;
    width: 17px;
    height: 17px;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 900;
    cursor: pointer;
    line-height: 14px;
  }
  .thumbDel:hover { background: var(--ink); color: var(--paper-hi); }

  /* Engineering Parameter Controls */
  .specFieldGrid {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  label.fld {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 11.5px;
    font-weight: 800;
    color: var(--ink);
  }
  select {
    appearance: none;
    background-color: var(--paper-hi);
    color: var(--ink);
    border: 1px solid var(--ink);
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 700;
    font-family: var(--font-ar);
    cursor: pointer;
    box-shadow: 2px 2px 0 rgba(27, 29, 24, 0.16);
  }
  select:focus { outline: none; box-shadow: 2px 2px 0 var(--ink); }

  button.primaryScanBtn {
    margin-top: 4px;
    appearance: none;
    border: 1.5px solid var(--ink);
    background: var(--ink);
    color: var(--paper-hi);
    padding: 12px 16px;
    font-size: 13.5px;
    font-weight: 800;
    font-family: var(--font-ar);
    cursor: pointer;
    box-shadow: 3px 3px 0 var(--olive);
    transition: transform 0.12s ease, box-shadow 0.12s ease, opacity 0.15s ease;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }
  button.primaryScanBtn:hover:not(:disabled) {
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0 var(--olive);
  }
  button.primaryScanBtn:disabled {
    opacity: 0.42;
    cursor: not-allowed;
    box-shadow: none;
  }

  /* Diagnostic Telemetry Module: Sliced Waveform + Gooey Metaball Core (Image 5!) */
  .diagTelemetryGrid {
    display: grid;
    grid-template-columns: 1fr 124px;
    gap: 10px;
    align-items: stretch;
  }
  .waveformBox {
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 6px;
  }
  .sliceWaveStack {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 3px 0;
  }
  .waveBand {
    height: 4px;
    background: var(--olive);
    transition: width 0.25s ease, background 0.2s ease;
  }
  .waveBand.active { background: var(--ink); }
  #progMsg {
    font-size: 11px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.4;
  }

  .metaballCard {
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    padding: 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    position: relative;
    isolation: isolate;
  }
  .metaballLabel {
    font-family: var(--font-mono);
    font-size: 8.5px;
    font-weight: 700;
    color: var(--ink-soft);
    direction: ltr;
    width: 100%;
    display: flex;
    justify-content: space-between;
  }

  /* Right Interactive 3D Viewport Column */
  .rightViewportCol {
    display: flex;
    flex-direction: column;
    padding: 14px 18px;
    gap: 12px;
    min-width: 0;
  }

  /* Pre-Built Saved 3D Worlds Perforated Ticket Rack */
  .savedTicketsBar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding-bottom: 10px;
    border-bottom: 1px dotted var(--ink);
  }
  .savedButtonsWrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .worldTicketBtn {
    appearance: none;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    color: var(--ink);
    padding: 6px 11px;
    font-size: 11.5px;
    font-weight: 800;
    font-family: var(--font-ar);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    transition: all 0.12s ease;
  }
  .worldTicketBtn:hover {
    background: var(--paper-dim);
    transform: translate(-1px, -1px);
    box-shadow: 2px 2px 0 var(--ink);
  }
  .worldTicketBtn.active {
    background: var(--ink);
    color: var(--paper-hi);
  }
  .ticketCode {
    font-family: var(--font-mono);
    font-size: 9.5px;
    padding: 1px 5px;
    border: 1px solid currentColor;
    direction: ltr;
  }

  /* Framed Registration Viewport */
  .viewportFrameOuter {
    position: relative;
    flex: 1;
    min-height: 540px;
    border: 1.5px solid var(--ink);
    background: #080908;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
    display: flex;
    flex-direction: column;
  }
  .regCorner {
    position: absolute;
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    color: var(--paper);
    background: rgba(27, 29, 24, 0.82);
    padding: 2px 6px;
    z-index: 6;
    pointer-events: none;
    direction: ltr;
  }
  .regCorner.tl { top: 6px; left: 6px; }
  .regCorner.bl { bottom: 6px; left: 6px; }

  #previewFrame {
    width: 100%;
    height: 100%;
    min-height: 540px;
    border: none;
    display: none;
    flex: 1;
  }

  #emptyState {
    flex: 1;
    min-height: 540px;
    background-color: var(--paper-hi);
    background-image: var(--paper-grain);
    background-blend-mode: multiply;
    color: var(--ink);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 28px;
    text-align: center;
    gap: 16px;
  }
  .emptySchematic {
    max-width: 520px;
    border: 1px dotted var(--ink);
    padding: 20px 22px;
    background: var(--paper);
    display: flex;
    flex-direction: column;
    gap: 10px;
    align-items: center;
  }

  /* Export & Telemetry Ticket Strip */
  #dlBar {
    display: none;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    padding: 10px 12px;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
  }
  a.dlBtn {
    text-decoration: none;
    padding: 6px 11px;
    border: 1px solid var(--ink);
    background: var(--paper);
    color: var(--ink);
    font-size: 11.5px;
    font-weight: 800;
    transition: all 0.12s ease;
  }
  a.dlBtn:hover {
    background: var(--ink);
    color: var(--paper-hi);
  }

  /* ================= SECTION 3/3: BARCODE & WIREFRAME GLOBE MANIFEST ================= */
  .manifestFooter {
    padding: 14px 22px;
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 20px;
    align-items: center;
    direction: ltr;
  }
  .globeBadgeWrap {
    display: flex;
    align-items: center;
    gap: 12px;
    border-right: 1px dotted var(--ink);
    padding-right: 18px;
  }
  .specIndexTable {
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--ink);
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px 18px;
  }
  .specRow {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px dotted rgba(27, 29, 24, 0.35);
    padding-bottom: 2px;
  }
  .barcodeBlock {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 3px;
  }
  .barcodeCaption {
    font-family: var(--font-mono);
    font-size: 9px;
    letter-spacing: 0.18em;
    color: var(--ink-soft);
  }

  @media (max-width: 980px) {
    .fanfoldSheet { grid-template-columns: 32px 1fr 22px; }
    .mastMainRow { grid-template-columns: 1fr; }
    .workbenchGrid { grid-template-columns: 1fr; }
    .leftControlDeck { border-left: none; border-bottom: 1px dotted var(--ink); }
    .manifestFooter { grid-template-columns: 1fr; }
    .specIndexTable { grid-template-columns: 1fr; }
    .globeBadgeWrap { border-right: none; padding-right: 0; }
    .barcodeBlock { align-items: flex-start; }
  }
</style>
</head>
<body>

<!-- Hidden SVG Gooey Filter for Diagnostic Metaballs (Image 5 technique) -->
<svg width="0" height="0" style="position:absolute; pointer-events:none;" aria-hidden="true">
  <defs>
    <filter id="gooMetaball">
      <feGaussianBlur in="SourceGraphic" stdDeviation="6.2" result="blur" />
      <feColorMatrix in="blur" mode="matrix" values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 19 -8" result="goo" />
    </filter>
  </defs>
</svg>

<div class="fanfoldSheet">
  <!-- LEFT TRACTOR-FEED SPROCKET COLUMN (Image 6) -->
  <aside class="tractorRail" aria-hidden="true">
    <div class="punchIndexBox">
      <div>1</div><div>2</div><div>3</div>
      <span class="punchIndexDot"></span>
    </div>
    <div class="sprocketTrack" id="sprocketTrack"></div>
  </aside>

  <!-- CENTER CONTINUOUS ARCHIVAL SHEET -->
  <main class="sheetCenter">

    <!-- SECTION 1 / 3: DOT-MATRIX MASTHEAD & ASTROID TELEMETRY -->
    <header class="masthead">
      <div class="mastTopMeta">
        <div class="metaPills">
          <span class="tagBox olive">MCC-H // REV 4.2</span>
          <span class="tagBox" id="relayStatusTag">RELAY LINK: ACTIVE</span>
          <span>ENGINE: MOGE-2 METRIC VIT-B // ALIGN: SIM(3)+ICP</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <span id="clockReadout">SYS_UPTIME // 00:00:00</span>
          <a class="themeSwitchBtn" href="/scan" style="text-decoration:none; display:inline-flex; align-items:center; gap:6px;">📱 مسح غرفة كاملة 360° بالهاتف</a>
          <button class="themeSwitchBtn" id="themeSwitchBtn">[ PAPER // CARBON ]</button>
        </div>
      </div>

      <div id="shareBar" style="display:none; margin:8px 0 4px; padding:7px 11px; border:1px dashed #5b6246; border-radius:5px; font-size:12.5px; direction:rtl; align-items:center; gap:8px; flex-wrap:wrap;">
        <span id="shareLabel">🔗 رابط للهاتف:</span>
        <a id="shareLink" href="#" target="_blank" rel="noopener" style="word-break:break-all; font-family:var(--font-mono); direction:ltr;"></a>
        <button id="shareCopy" class="themeSwitchBtn" style="padding:2px 8px;">نسخ</button>
        <span id="shareNote" style="opacity:.72;"></span>
      </div>

      <div class="perfH"></div>

      <div class="mastMainRow">
        <div class="dotMatrixWrap">
          <!-- Crisp Pure-JS 5x7 Circular Dot-Matrix SVG Headline (Image 4 & Image 6) -->
          <div id="dotMatrixSvgWrap" aria-label="LIDAR SCANNER // 360"></div>
          <div class="arHeadlineRow">
            <h1>استوديو المسح الجزيئي ثلاثي الأبعاد — متعدد الزوايا</h1>
            <span class="arSub">ارفع صورة واحدة أو عدة صور لنفس المعلم لبناء عالم جزيئات 3D متري قابل للتجول بزاوية 360°</span>
          </div>
        </div>

        <!-- 4x3 Concave Astroid Star Grid + R/P/Y Spec Table (Image 4 & Image 5) -->
        <div class="astroidClusterBox">
          <div class="astroidGrid" id="astroidGrid"></div>
          <div class="rpyMiniTable">
            <div><span>R</span><b id="rpyR">204</b></div>
            <div><span>P</span><b id="rpyP">262</b></div>
            <div><span>Y</span><b id="rpyY">000</b></div>
            <div><span>UNIT</span><b>MTR</b></div>
          </div>
        </div>
      </div>
    </header>

    <div class="perfH"></div>

    <!-- SECTION 2 / 3: DUAL-COLUMN INSTRUMENT WORKBENCH -->
    <section class="workbenchGrid">

      <!-- CONTROL & LIVE ASCII PRE-SCANNER COLUMN -->
      <div class="leftControlDeck">

        <!-- Module A: Dropzone + Contact Sheet -->
        <div class="deckModule">
          <div class="modHeader">
            <span>1. إدخال الصور والزوايا (1 إلى N)</span>
            <span class="modCode">[INPUT_ARRAY]</span>
          </div>

          <div id="dropZone">
            <div class="dzTitle">✦ اسحب الصور هنا أو انقر للاختيار</div>
            <div class="dzSub">يدعم صورة واحدة (تكميل 360° ذكي) أو عدة زوايا متفرقة (دمج هندسي ثلاثي الأبعاد تلقائي)</div>
            <input type="file" id="fileInput" accept="image/*" multiple style="display:none;" />
          </div>

          <div id="thumbList"></div>
        </div>

        <!-- Module B: Live Client-Side ASCII / Halftone Matrix Pre-Scanner (Image 3 & Image 4) -->
        <div class="deckModule">
          <div class="modHeader">
            <span>معاينة المصفوفة النقطية الفورية</span>
            <span class="modCode">[ASCII // MATRIX]</span>
          </div>

          <div class="asciiMatrixCard">
            <div class="asciiToolbar">
              <span id="asciiSourceLabel">SRC: ARCHIVAL_EMBLEM_3D</span>
              <div class="asciiModeBtns">
                <button class="miniTab active" data-pmode="ascii">ASCII</button>
                <button class="miniTab" data-pmode="dots">DOTS</button>
                <button class="miniTab" data-pmode="raw">RAW</button>
              </div>
            </div>
            <div class="asciiStage">
              <pre id="asciiPre"></pre>
              <canvas id="halftoneCanvas" width="320" height="168"></canvas>
              <img id="rawPreviewImg" alt="Raw Preview" />
            </div>
            <div class="asciiFooterStats">
              <span id="asciiResStat">GRID: 72×30 CHARS</span>
              <span id="asciiLumaStat">DENSITY: @#8&%*+=-:.</span>
            </div>
          </div>
        </div>

        <!-- Module C: Scanner Calibration & Execution -->
        <div class="deckModule">
          <div class="modHeader">
            <span>2. إعدادات المحرك الهندسي</span>
            <span class="modCode">[CORE_PARAMS]</span>
          </div>

          <div class="specFieldGrid">
            <label class="fld">
              <span>الطابع البصري للجزيئات (Shader Profile)</span>
              <select id="styleSelect">
                <option value="lidar_cyan">ليزر سيان + وضع الطباعة الأرشيفية المدمج (موصى به)</option>
                <option value="hybrid">هجين سينمائي (ألوان حقيقية + حواف ليدار)</option>
                <option value="true_color">ألوان فوتوغرافية طبيعية 100%</option>
              </select>
            </label>

            <label class="fld">
              <span>إكمال الفراغات والمحيط الخلفي 360°</span>
              <select id="gapSelect">
                <option value="full_360">إكمال شامل (ملء خلف الأجسام + قبة 360°)</option>
                <option value="inpaint_only">ملء فراغات الظل فقط</option>
                <option value="none">المسح الخام فقط بدون إكمال</option>
              </select>
            </label>

            <label class="fld">
              <span>كثافة مصفوفة الجزيئات</span>
              <select id="qualitySelect">
                <option value="balanced">متوازن وعالي السلاسة (~1.1 مليون جزيئة)</option>
                <option value="ultra">فائق الدقة (~1.6 مليون جزيئة)</option>
                <option value="fast">سريع وخفيف (~650 ألف جزيئة)</option>
              </select>
            </label>

            <button class="primaryScanBtn" id="startBtn" disabled>
              <span>✦</span>
              <span>بدء المسح وبناء العالم ثلاثي الأبعاد</span>
            </button>
          </div>
        </div>

        <!-- Module D: Sliced Scanline Waveform + Gooey Metaball Core (Image 5) -->
        <div class="deckModule">
          <div class="modHeader">
            <span>تشخيص النواة وحالة المعالجة</span>
            <span class="modCode">[(CORE_FUNCTION)]</span>
          </div>

          <div class="diagTelemetryGrid">
            <div class="waveformBox">
              <div style="display:flex; justify-content:space-between; font-family:var(--font-mono); font-size:9.5px; color:var(--ink-soft); direction:ltr;">
                <span>TARGET: DEPTH_UNIT</span>
                <b id="progPctTxt" style="color:var(--ink);">READY // 00%</b>
              </div>
              <div class="sliceWaveStack" id="sliceWaveStack"></div>
              <div id="progMsg">في انتظار اختيار الصور أو فتح عالم جاهز...</div>
            </div>

            <div class="metaballCard">
              <div class="metaballLabel"><span>⊕ CORE</span><span id="coreStateTag">IDLE</span></div>
              <svg width="108" height="68" viewBox="0 0 108 68" aria-hidden="true">
                <g filter="url(#gooMetaball)" fill="var(--olive)">
                  <circle id="mb1" cx="38" cy="36" r="15" />
                  <circle id="mb2" cx="58" cy="30" r="13" />
                  <circle id="mb3" cx="72" cy="40" r="11" />
                </g>
                <!-- Crisp technical crosshair & leader callouts over metaball -->
                <g stroke="var(--paper-hi)" stroke-width="1" fill="none">
                  <circle cx="56" cy="33" r="5" />
                  <line x1="50" y1="33" x2="62" y2="33" />
                  <line x1="56" y1="27" x2="56" y2="39" />
                </g>
                <line x1="72" y1="40" x2="100" y2="54" stroke="var(--ink)" stroke-width="1" />
              </svg>
              <div class="metaballLabel"><span>MEM: OPT</span><span>60Hz</span></div>
            </div>
          </div>
        </div>

      </div>

      <!-- RIGHT VIEWPORT & ARCHIVAL WORLD TICKETS -->
      <div class="rightViewportCol">

        <div class="savedTicketsBar" style="align-items:center;">
          <div style="display:flex; gap:11px; align-items:center;">
            <a href="/scan" style="flex:none; display:block; border:1.6px solid var(--ink); padding:4px; background:#e6e3d8;">
              <img src="/scan/qr.png" alt="QR" width="72" height="72" style="display:block; image-rendering:pixelated;" />
            </a>
            <div>
              <div style="font-size:12.5px; font-weight:800;">📱 امسح بالهاتف</div>
              <div class="mono" style="font-size:9.5px; color:var(--ink-soft); line-height:1.5;">صوّر غرفة كاملة 360°<br/>LIDAR POCKET · /scan</div>
            </div>
          </div>
          <div style="display:flex; gap:9px; align-items:center; margin-top:8px;">
            <a href="/live" style="flex:none; display:block; border:1.6px solid var(--ink); padding:4px; background:#0d1116;">
              <img src="/live/qr.png" alt="QR" width="72" height="72" style="display:block; image-rendering:pixelated;" />
            </a>
            <div>
              <div style="font-size:12.5px; font-weight:800;">● البث المباشر — المكان يتشكّل أمامك</div>
              <div class="mono" style="font-size:9.5px; color:var(--ink-soft); line-height:1.5;">فيديو مباشر + فهم الغرفة (أبعاد، جدران، أجسام)<br/>LIDAR LIVE · /live</div>
            </div>
          </div>
          <div style="display:flex; gap:9px; align-items:center; margin-top:8px;">
            <a href="/sweep" style="flex:none; display:block; border:1.6px solid var(--ink); padding:4px; background:#0d1116;">
              <img src="/sweep/qr.png" alt="QR" width="72" height="72" style="display:block; image-rendering:pixelated;" />
            </a>
            <div>
              <div style="font-size:12.5px; font-weight:800;">▣ المسح الثابت المتوسّع — ثبّت الهاتف واتركه يمسح</div>
              <div class="mono" style="font-size:9.5px; color:var(--ink-soft); line-height:1.5;">كاميرا مثبّتة · مسح مربّعاً مربّعاً حتى يغطّي المشهد كاملاً<br/>LIDAR SWEEP · /sweep</div>
            </div>
          </div>
          <div>
            <div style="font-size:12.5px; font-weight:800;">العوالم ثلاثية الأبعاد الجاهزة للمعاينة الفورية</div>
            <div class="mono" style="font-size:10px; color:var(--ink-soft);">INSTANT ARCHIVE ACCESS // ZERO-WAIT WEBGL2 STREAM</div>
          </div>
          <div class="savedButtonsWrap" id="savedButtonsWrap">
            <button class="worldTicketBtn" data-world="saved/guelmim_lidar_3d.html" data-label="GUELMIM_AERIAL // 1.21M NODES">
              <span class="ticketCode">01</span>
              <span>مدينة كلميم الجوية — LiDAR ثلاثي الأبعاد</span>
            </button>
            <button class="worldTicketBtn" data-world="scan" data-label="LIDAR POCKET // LIVE CAMERA SCAN">
              <span class="ticketCode">02</span>
              <span>📱 امسح مكانك الآن بكاميرا الجوال</span>
            </button>
          </div>
        </div>

        <div class="viewportFrameOuter">
          <div class="regCorner tl" id="vpTopTag">VIEWPORT // STANDBY</div>
          <div class="regCorner bl">WEBGL2 // MORTON-3D + ARCHIVAL SHADER</div>

          <div id="emptyState">
            <div class="emptySchematic">
              <div class="mono" style="font-size:10.5px; color:var(--olive-hi); font-weight:700;">✦ DISTRIBUTED METRIC POINT-CLOUD ENGINE ✦</div>
              <svg width="110" height="110" viewBox="0 0 120 120" aria-hidden="true">
                <g stroke="var(--ink)" stroke-width="1" fill="none">
                  <circle cx="60" cy="60" r="46" stroke-dasharray="2 3" />
                  <circle cx="60" cy="60" r="32" />
                  <ellipse cx="60" cy="60" rx="32" ry="12" />
                  <ellipse cx="60" cy="60" rx="12" ry="32" />
                  <line x1="8" y1="60" x2="112" y2="60" stroke-dasharray="2 2" />
                  <line x1="60" y1="8" x2="60" y2="112" stroke-dasharray="2 2" />
                </g>
              </svg>
              <h2 style="font-size:16px; font-weight:900;">منصة العرض التفاعلي ثلاثي الأبعاد جاهزة</h2>
              <p style="font-size:12.5px; color:var(--ink-soft); line-height:1.65;">
                انقر على إحدى <b>تذاكر العوالم الجاهزة أعلاه</b> للتجول الفوري داخل المشهد ثلاثي الأبعاد (وتجربة نمط <b>📜 طباعة الورق الأرشيفي</b> الجديد داخل الـ 3D!)، أو اسحب صورك من اللوحة الجانبية لبناء عالم جديد.
              </p>
            </div>
          </div>

          <iframe id="previewFrame" title="3D Particle World Viewport"></iframe>
        </div>

        <div id="dlBar">
          <div>
            <div id="resStats" style="font-size:12.5px; font-weight:800; color:var(--ink);"></div>
            <div class="mono" id="resJobCode" style="font-size:10px; color:var(--ink-soft);">MANIFEST // READY FOR EXPORT</div>
          </div>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <a class="dlBtn" id="openTabLink" href="#" target="_blank">↗ فتح بملء الشاشة</a>
            <a class="dlBtn" id="dlHtmlLink" href="#" download="world_3d.html">⬇ ملف 3D المستقل (.HTML)</a>
            <a class="dlBtn" id="dlPlyLink" href="#" download="world_3d.ply">⬇ سحابة (.PLY)</a>
            <a class="dlBtn" id="dlPngLink" href="#" download="lidar_scan_2d.png">⬇ لوحة السكانر (.PNG)</a>
          </div>
        </div>

      </div>
    </section>

    <div class="perfH"></div>

    <!-- SECTION 3 / 3: WIREFRAME GLOBE + ARCHIVAL SPEC TABLE + DYNAMIC BARCODE (Image 4 & Image 6) -->
    <footer class="manifestFooter">
      <div class="globeBadgeWrap">
        <svg width="54" height="54" viewBox="0 0 60 60" aria-hidden="true">
          <g stroke="var(--ink)" stroke-width="1.1" fill="none">
            <circle cx="30" cy="30" r="24" />
            <ellipse cx="30" cy="30" rx="24" ry="9" />
            <ellipse cx="30" cy="30" rx="11" ry="24" />
            <line x1="6" y1="30" x2="54" y2="30" />
            <line x1="30" y1="6" x2="30" y2="54" />
          </g>
        </svg>
        <div class="mono" style="font-size:10px; line-height:1.45;">
          <b>LIDAR ARCHIVE // PRO</b><br/>
          <span>METRIC 3D SYNTHESIS</span><br/>
          <span style="color:var(--olive-hi);">ZERO-DEPENDENCY BUILD</span>
        </div>
      </div>

      <div class="specIndexTable">
        <div class="specRow"><span>1-20 IX MOGE2-METRIC</span><b>[1]</b></div>
        <div class="specRow"><span>20-40 IX SIM3-RANSAC</span><b>[2]</b></div>
        <div class="specRow"><span>40-60 IX MORTON-ZLIB</span><b>[3]</b></div>
        <div class="specRow"><span>SHADER: CYAN // PAPER</span><b>[4]</b></div>
        <div class="specRow"><span>GAP-FILL: 360-DOME</span><b>[5]</b></div>
        <div class="specRow"><span>EXPORT: HTML // PLY</span><b>[6]</b></div>
      </div>

      <div class="barcodeBlock">
        <svg id="barcodeSvg" width="196" height="36" viewBox="0 0 196 36" aria-hidden="true"></svg>
        <div class="barcodeCaption" id="barcodeText">ID: LPS-2026-ARCHIVE-360</div>
      </div>
    </footer>

  </main>

  <!-- RIGHT ROTATED SECTION INDICES (Image 6: 1/3, 2/3, 3/3) -->
  <aside class="sectionIndexRail" aria-hidden="true">
    <div class="secIdxCell">1 / 3</div>
    <div class="secIdxCell">2 / 3</div>
    <div class="secIdxCell">3 / 3</div>
  </aside>
</div>

<script>
(function() {
  'use strict';

  // 1. Populate Left Tractor-Feed Punched Sprocket Column
  const sprocketTrack = document.getElementById('sprocketTrack');
  for (let i = 0; i < 24; i++) {
    const hole = document.createElement('div');
    hole.className = 'sprocketHole';
    sprocketTrack.appendChild(hole);
  }

  // 2. Pure-JS 5x7 Circular Dot-Matrix Headline Renderer (Image 4 & Image 6 exact typography!)
  const GLYPHS_5X7 = {
    'A': [0x0E,0x11,0x11,0x1F,0x11,0x11,0x11],
    'B': [0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E],
    'C': [0x0E,0x11,0x10,0x10,0x10,0x11,0x0E],
    'D': [0x1E,0x11,0x11,0x11,0x11,0x11,0x1E],
    'E': [0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F],
    'F': [0x1F,0x10,0x10,0x1E,0x10,0x10,0x10],
    'G': [0x0E,0x11,0x10,0x17,0x11,0x11,0x0F],
    'H': [0x11,0x11,0x11,0x1F,0x11,0x11,0x11],
    'I': [0x0E,0x04,0x04,0x04,0x04,0x04,0x0E],
    'L': [0x10,0x10,0x10,0x10,0x10,0x10,0x1F],
    'M': [0x11,0x1B,0x15,0x15,0x11,0x11,0x11],
    'N': [0x11,0x19,0x15,0x13,0x11,0x11,0x11],
    'O': [0x0E,0x11,0x11,0x11,0x11,0x11,0x0E],
    'P': [0x1E,0x11,0x11,0x1E,0x10,0x10,0x10],
    'R': [0x1E,0x11,0x11,0x1E,0x14,0x12,0x11],
    'S': [0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E],
    'T': [0x1F,0x04,0x04,0x04,0x04,0x04,0x04],
    'U': [0x11,0x11,0x11,0x11,0x11,0x11,0x0E],
    'V': [0x11,0x11,0x11,0x11,0x11,0x0A,0x04],
    '0': [0x0E,0x11,0x13,0x15,0x19,0x11,0x0E],
    '2': [0x0E,0x11,0x01,0x06,0x08,0x10,0x1F],
    '3': [0x1F,0x02,0x04,0x06,0x01,0x11,0x0E],
    '6': [0x06,0x08,0x10,0x1E,0x11,0x11,0x0E],
    '/': [0x01,0x02,0x02,0x04,0x08,0x08,0x10],
    '-': [0x00,0x00,0x00,0x1F,0x00,0x00,0x00],
    '.': [0x00,0x00,0x00,0x00,0x00,0x0C,0x0C],
    ' ': [0x00,0x00,0x00,0x00,0x00,0x00,0x00]
  };

  function renderDotMatrixHeadline(text) {
    const pitch = 5.2, rad = 1.95, charGap = 2;
    const upper = text.toUpperCase();
    const totalCols = upper.length * (5 + charGap);
    const w = totalCols * pitch, h = 7 * pitch + 4;
    let circles = '';
    for (let ci = 0; ci < upper.length; ci++) {
      const g = GLYPHS_5X7[upper[ci]] || GLYPHS_5X7[' '];
      const baseCol = ci * (5 + charGap);
      for (let r = 0; r < 7; r++) {
        const rowBits = g[r];
        for (let c = 0; c < 5; c++) {
          if ((rowBits >> (4 - c)) & 1) {
            const cx = (baseCol + c + 0.5) * pitch;
            const cy = (r + 0.5) * pitch + 2;
            circles += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}"/>`;
          }
        }
      }
    }
    document.getElementById('dotMatrixSvgWrap').innerHTML =
      `<svg width="${w.toFixed(0)}" height="${h.toFixed(0)}" viewBox="0 0 ${w.toFixed(0)} ${h.toFixed(0)}" fill="var(--ink)">${circles}</svg>`;
  }
  renderDotMatrixHeadline('LIDAR SCANNER // 360');

  // 3. Populate 4x3 Concave Astroid Star Grid (Image 5)
  const astroidGrid = document.getElementById('astroidGrid');
  const astNodes = [];
  for (let i = 0; i < 12; i++) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 20 20');
    svg.setAttribute('class', 'astNode' + (i === 6 ? ' pulse' : ''));
    if (i === 6) {
      svg.innerHTML = '<path d="M3,3 L17,17 M17,3 L3,17" stroke="var(--olive-hi)" stroke-width="2.2"/>';
    } else {
      svg.innerHTML = '<path d="M10,0 Q10,10 20,10 Q10,10 10,20 Q10,10 0,10 Q10,10 10,0 Z" fill="var(--ink)"/>';
    }
    astroidGrid.appendChild(svg);
    astNodes.push(svg);
  }

  // 4. Populate Sliced Horizontal Scanline Waveform (Image 5)
  const sliceWaveStack = document.getElementById('sliceWaveStack');
  const BASE_WAVE_WIDTHS = [28, 44, 68, 86, 96, 100, 91, 78, 64, 82, 52, 34];
  const waveBands = BASE_WAVE_WIDTHS.map(w => {
    const d = document.createElement('div');
    d.className = 'waveBand';
    d.style.width = w + '%';
    sliceWaveStack.appendChild(d);
    return d;
  });

  // 5. Dynamic Code-128 Style SVG Barcode Generator (Image 6)
  function renderBarcode(seedStr) {
    const svg = document.getElementById('barcodeSvg');
    document.getElementById('barcodeText').textContent = 'ID: ' + seedStr;
    let x = 0, bars = '';
    for (let i = 0; i < 44; i++) {
      const ch = seedStr.charCodeAt(i % seedStr.length) + i * 17;
      const bw = 1 + (ch % 3);
      const gap = 1 + ((ch >> 2) % 3);
      if (x + bw > 194) break;
      bars += `<rect x="${x}" y="0" width="${bw}" height="34"/>`;
      x += bw + gap;
    }
    svg.innerHTML = `<g fill="var(--ink)">${bars}</g>`;
  }
  renderBarcode('LPS-2026-ARCHIVE-360');

  // 6. Theme Switch ([ PAPER // CARBON ] <-> [ PHOSPHOR // NIGHT ])
  const themeBtn = document.getElementById('themeSwitchBtn');
  themeBtn.addEventListener('click', () => {
    const isPhos = document.body.classList.toggle('phosphor-theme');
    themeBtn.textContent = isPhos ? '[ PHOSPHOR // NIGHT ]' : '[ PAPER // CARBON ]';
    if (activePreviewIdx >= 0) updateImageMatrixPreview(selectedFiles[activePreviewIdx]);
  });

  // Uptime clock
  const bootTs = Date.now();
  setInterval(() => {
    const s = Math.floor((Date.now() - bootTs) / 1000);
    const hh = String(Math.floor(s / 3600)).padStart(2, '0');
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const ss = String(s % 60).padStart(2, '0');
    document.getElementById('clockReadout').textContent = `SYS_UPTIME // ${hh}:${mm}:${ss}`;
  }, 1000);

  // 7. Client-Side Live ASCII-Art & Halftone Stipple Pre-Scanner (Image 3 & Image 4!)
  const ASCII_RAMP = '@#8&%*+=-:. ';
  const asciiPre = document.getElementById('asciiPre');
  const halftoneCanvas = document.getElementById('halftoneCanvas');
  const rawPreviewImg = document.getElementById('rawPreviewImg');
  let previewMode = 'ascii';

  function renderDefaultArchivalEmblem() {
    const cols = 72, rows = 30;
    let out = '';
    for (let y = 0; y < rows; y++) {
      const ny = (y / (rows - 1)) * 2 - 1;
      let line = '';
      for (let x = 0; x < cols; x++) {
        const nx = ((x / (cols - 1)) * 2 - 1) * 1.45;
        // Procedural archival monument archway + LiDAR concentric rings
        const archOuter = (Math.abs(nx) < 0.72 && ny > -0.78 && (ny > -0.15 || Math.hypot(nx, ny + 0.15) < 0.72));
        const archInner = (Math.abs(nx) < 0.34 && ny > -0.05 && (ny > 0.25 || Math.hypot(nx, ny - 0.25) < 0.34));
        const ring = Math.abs(Math.hypot(nx, ny) - 0.96) < 0.045;
        let shade = 1.0;
        if (archOuter && !archInner) {
          shade = 0.18 + 0.35 * (0.5 + 0.5 * Math.sin(nx * 9.0 + ny * 4.0));
        } else if (ring) {
          shade = 0.25;
        } else if (ny > 0.72) {
          shade = ((x + y) % 3 === 0) ? 0.52 : 0.88;
        }
        const idx = Math.max(0, Math.min(ASCII_RAMP.length - 1, Math.floor(shade * (ASCII_RAMP.length - 1))));
        line += ASCII_RAMP[idx];
      }
      out += line + (y < rows - 1 ? '\n' : '');
    }
    asciiPre.textContent = out;
  }
  renderDefaultArchivalEmblem();

  const offCanvas = document.createElement('canvas');
  const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });

  function updateImageMatrixPreview(fileObj) {
    if (!fileObj) {
      asciiPre.style.display = 'block';
      halftoneCanvas.style.display = 'none';
      rawPreviewImg.style.display = 'none';
      document.getElementById('asciiSourceLabel').textContent = 'SRC: ARCHIVAL_EMBLEM_3D';
      document.getElementById('asciiResStat').textContent = 'GRID: 72×30 CHARS';
      renderDefaultArchivalEmblem();
      return;
    }

    const img = new Image();
    img.onload = () => {
      document.getElementById('asciiSourceLabel').textContent = 'SRC: ' + fileObj.name.slice(0, 22).toUpperCase();
      document.getElementById('asciiResStat').textContent = `RAW: ${img.naturalWidth}×${img.naturalHeight}PX`;
      rawPreviewImg.src = fileObj.dataUrl;

      // Update R/P/Y decorative telemetry from image dimensions
      document.getElementById('rpyR').textContent = String((img.naturalWidth * 7) % 360).padStart(3, '0');
      document.getElementById('rpyP').textContent = String((img.naturalHeight * 5) % 360).padStart(3, '0');
      document.getElementById('rpyY').textContent = String(selectedFiles.length * 15).padStart(3, '0');

      // 1) Render crisp ASCII matrix
      const cols = 74, rows = 30;
      offCanvas.width = cols;
      offCanvas.height = rows;
      offCtx.fillStyle = '#e6e3d8';
      offCtx.fillRect(0, 0, cols, rows);
      offCtx.drawImage(img, 0, 0, cols, rows);
      const data = offCtx.getImageData(0, 0, cols, rows).data;
      let out = '', lumaSum = 0;
      const isPhos = document.body.classList.contains('phosphor-theme');
      for (let y = 0; y < rows; y++) {
        let rowStr = '';
        for (let x = 0; x < cols; x++) {
          const p = (y * cols + x) * 4;
          let lum = (0.299 * data[p] + 0.587 * data[p+1] + 0.114 * data[p+2]) / 255.0;
          lumaSum += lum;
          // Boost local contrast for poster-grade ASCII art (Image 3 style)
          lum = Math.max(0, Math.min(1, (lum - 0.5) * 1.35 + 0.5));
          if (isPhos) lum = 1.0 - lum;
          const idx = Math.floor(lum * (ASCII_RAMP.length - 1));
          rowStr += ASCII_RAMP[idx];
        }
        out += rowStr + (y < rows - 1 ? '\n' : '');
      }
      asciiPre.textContent = out;
      document.getElementById('asciiLumaStat').textContent = `MEAN_LUMA: ${(lumaSum / (cols * rows)).toFixed(2)}`;

      // 2) Render Circular Halftone Dot-Matrix Canvas (Image 4 style)
      const hCtx = halftoneCanvas.getContext('2d');
      const cw = halftoneCanvas.width, ch = halftoneCanvas.height;
      const styles = getComputedStyle(document.body);
      hCtx.fillStyle = styles.getPropertyValue('--paper').trim() || '#e6e3d8';
      hCtx.fillRect(0, 0, cw, ch);
      const gx = 54, gy = 28;
      offCanvas.width = gx; offCanvas.height = gy;
      offCtx.drawImage(img, 0, 0, gx, gy);
      const hData = offCtx.getImageData(0, 0, gx, gy).data;
      hCtx.fillStyle = styles.getPropertyValue('--ink').trim() || '#1b1d18';
      const stepX = cw / gx, stepY = ch / gy;
      for (let y = 0; y < gy; y++) {
        for (let x = 0; x < gx; x++) {
          const p = (y * gx + x) * 4;
          const lum = (0.299 * hData[p] + 0.587 * hData[p+1] + 0.114 * hData[p+2]) / 255.0;
          const darkness = isPhos ? lum : (1.0 - lum);
          const r = Math.max(0.35, darkness * Math.min(stepX, stepY) * 0.52);
          if (darkness > 0.08) {
            hCtx.beginPath();
            hCtx.arc((x + 0.5) * stepX, (y + 0.5) * stepY, r, 0, Math.PI * 2);
            hCtx.fill();
          }
        }
      }
      syncPreviewVisibility();
    };
    img.src = fileObj.dataUrl;
  }

  function syncPreviewVisibility() {
    asciiPre.style.display = (previewMode === 'ascii') ? 'block' : 'none';
    halftoneCanvas.style.display = (previewMode === 'dots') ? 'block' : 'none';
    rawPreviewImg.style.display = (previewMode === 'raw' && selectedFiles.length > 0) ? 'block' : 'none';
    if (previewMode === 'raw' && selectedFiles.length === 0) asciiPre.style.display = 'block';
  }

  document.querySelectorAll('.miniTab').forEach(btn => {
    btn.addEventListener('click', () => {
      previewMode = btn.dataset.pmode;
      document.querySelectorAll('.miniTab').forEach(b => b.classList.toggle('active', b === btn));
      syncPreviewVisibility();
    });
  });

  // 8. Saved Worlds Instant Loader
  function loadWorldInViewport(url, label, plyUrl, pngUrl, statsText) {
    document.getElementById('emptyState').style.display = 'none';
    const iframe = document.getElementById('previewFrame');
    iframe.style.display = 'block';
    iframe.src = url;
    document.getElementById('vpTopTag').textContent = 'LIVE 3D // ' + label;
    document.getElementById('dlBar').style.display = 'flex';
    document.getElementById('resStats').textContent = statsText || ('✦ العالم النشط: ' + label);
    document.getElementById('openTabLink').href = url;
    document.getElementById('dlHtmlLink').href = url;
    const plyEl = document.getElementById('dlPlyLink');
    const pngEl = document.getElementById('dlPngLink');
    plyEl.style.display = plyUrl ? 'inline-block' : 'none';
    pngEl.style.display = pngUrl ? 'inline-block' : 'none';
    if (plyUrl) plyEl.href = plyUrl;
    if (pngUrl) pngEl.href = pngUrl;
  }

  document.querySelectorAll('.worldTicketBtn').forEach(btn => {
    btn.addEventListener('click', () => {
      if (btn.dataset.world === 'scan') { window.open('/scan', '_blank'); return; }
      document.querySelectorAll('.worldTicketBtn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      loadWorldInViewport(btn.dataset.world, btn.dataset.label, '', '', '✦ معروض الآن: ' + btn.textContent.trim());
    });
  });

  // 8b. أرشيف العوالم: كل مسح SWEEP/LIVE يصل هنا تلقائياً ويُفتح في العارض
  let worldFirstLoad = true, currentWorldFile = null;
  const knownWorlds = new Set();

  function worldDims(w) {
    const r = w.room || {};
    const sc = w.scene || {};
    // مشهد شارع/خارجي: لا نعرض «0.00 × 0.00 × 0.00 م» — نعرض ما قِيس فعلاً
    if (!r.ok && (sc.kind === 'street' || sc.kind === 'outdoor')) {
      const bits = [];
      if (sc.streetWidth) bits.push(`عرض الشارع ${sc.streetWidth} م`);
      if (sc.facade && sc.facade.distance) bits.push(`واجهة ${sc.facade.distance} م`);
      if (sc.facade && sc.facade.height) bits.push(`ارتفاع ${sc.facade.height} م`);
      if (sc.groundDistance) bits.push(`الكاميرا على ${sc.groundDistance} م`);
      return bits.length ? bits.join(' · ') : (sc.kind === 'street' ? 'مشهد شارع' : 'مشهد خارجي');
    }
    const h = (r.height > 0.1) ? r.height.toFixed(2) : '—';
    if (r.ok && r.width > 0.8 && r.depth > 0.8)
      return `${r.width.toFixed(2)} × ${r.depth.toFixed(2)} × ${h} م`;
    if (r.ok && r.width > 0.8) return `${r.width.toFixed(2)} م بين جدارين · ارتفاع ${h} م`;
    return `مدى مرئي · ارتفاع ${h} م`;
  }
  function worldTicket(w, first) {
    const b = document.createElement('button');
    b.className = 'worldTicketBtn dyn' + (first ? ' active' : '');
    b.dataset.world = w.url; b.dataset.file = w.file;
    b.dataset.label = (w.kind === 'sweep' ? 'SWEEP // ' : 'LIVE // ') + worldDims(w);
    const occ = (w.freePct != null)
      ? ` · فراغ ${w.freePct}% · لم يُمسح ${w.unknownPct}%` : '';
    b.dataset.label += occ;
    b.innerHTML = `<span class="ticketCode">${w.kind === 'sweep' ? 'SW' : 'LV'}</span>` +
      `<span>${w.kind === 'sweep' ? '▣ مسح ثابت' : '● مباشر'} — ${worldDims(w)} · ` +
      `${w.points.toLocaleString('en')} نقطة${occ}</span>`;
    b.addEventListener('click', () => openWorld(w));
    return b;
  }
  function openWorld(w) {
    currentWorldFile = w.file;
    document.querySelectorAll('.worldTicketBtn').forEach(x =>
      x.classList.toggle('active', x.dataset.file === w.file));
    loadWorldInViewport(w.url, (w.kind === 'sweep' ? 'SWEEP // ' : 'LIVE // ') + worldDims(w),
      w.plyUrl || '', '', `✦ ${worldDims(w)} · ${w.points.toLocaleString('en')} نقطة · ` +
      `مقياس ×${(w.scale || 1).toFixed(2)}` +
      (w.freePct != null ? ` · فراغ مؤكد ${w.freePct}% · يحتاج مسحاً ${w.unknownPct}%` : '') +
      ` · حر في التصفّح من داخل العارض`);
  }
  async function refreshWorlds() {
    try {
      const r = await fetch('/api/worlds', {cache: 'no-store'});
      const js = await r.json();
      const list = js.worlds || [];
      const wrap = document.getElementById('savedButtonsWrap');
      wrap.querySelectorAll('.dyn').forEach(b => b.remove());
      list.slice(0, 8).forEach((w, i) => wrap.insertBefore(worldTicket(w, false), wrap.firstChild));
      if (list.length) {
        const active = document.querySelector('.worldTicketBtn.active.dyn');
        if (active) active.classList.add('active');
      }
      // رابط مباشر: /?world=<file> أو /?world=latest
      const q = new URLSearchParams(location.search).get('world');
      if (q && worldFirstLoad) {
        const want = list.find(w => w.file === q) || list[0];
        if (want) { openWorld(want); worldFirstLoad = false; return; }
      }
      // عالم جديد وصل أثناء الفتح (مثلاً من الهاتف) → يُعرض تلقائياً
      const fresh = list.find(w => !knownWorlds.has(w.file));
      list.forEach(w => knownWorlds.add(w.file));
      if (!worldFirstLoad && fresh && list[0] && fresh.file === list[0].file && !currentWorldFile) {
        openWorld(fresh);
      }
      worldFirstLoad = false;
    } catch (e) { /* الأرشيف غير متاح — لا نعطّل الاستوديو */ }
  }
  refreshWorlds();
  setInterval(refreshWorlds, 5000);

  // 9. File Upload, Contact Sheet, and Live Scan Job Polling
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const thumbList = document.getElementById('thumbList');
  const startBtn = document.getElementById('startBtn');
  const progMsg = document.getElementById('progMsg');
  const progPctTxt = document.getElementById('progPctTxt');

  let selectedFiles = [];
  let activePreviewIdx = -1;
  let animTimer = null;

  function renderThumbs() {
    thumbList.innerHTML = '';
    selectedFiles.forEach((f, idx) => {
      const div = document.createElement('div');
      div.className = 'thumbItem' + (idx === activePreviewIdx ? ' selected' : '');
      div.innerHTML = `<img src="${f.dataUrl}" alt="${f.name}" /><span class="thumbIdx">V-${String(idx + 1).padStart(2, '0')}</span><button class="thumbDel" title="حذف">×</button>`;
      div.addEventListener('click', e => {
        if (e.target.classList.contains('thumbDel')) return;
        activePreviewIdx = idx;
        renderThumbs();
        updateImageMatrixPreview(selectedFiles[activePreviewIdx]);
      });
      div.querySelector('.thumbDel').addEventListener('click', e => {
        e.stopPropagation();
        selectedFiles.splice(idx, 1);
        if (activePreviewIdx >= selectedFiles.length) activePreviewIdx = selectedFiles.length - 1;
        renderThumbs();
        updateImageMatrixPreview(activePreviewIdx >= 0 ? selectedFiles[activePreviewIdx] : null);
      });
      thumbList.appendChild(div);
    });
    startBtn.disabled = selectedFiles.length === 0;
  }

  function handleFileList(files) {
    Array.from(files).forEach(f => {
      if (!f.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = e => {
        selectedFiles.push({ name: f.name, dataUrl: e.target.result });
        activePreviewIdx = selectedFiles.length - 1;
        renderThumbs();
        updateImageMatrixPreview(selectedFiles[activePreviewIdx]);
      };
      reader.readAsDataURL(f);
    });
  }

  dropZone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', e => { handleFileList(e.target.files); fileInput.value = ''; });
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', e => { e.preventDefault(); dropZone.classList.remove('dragover'); handleFileList(e.dataTransfer.files); });

  function setDiagProgress(pct, isRunning) {
    progPctTxt.textContent = (isRunning ? 'PROC // ' : 'STATE // ') + String(pct).padStart(2, '0') + '%';
    const activeCount = Math.round((pct / 100) * waveBands.length);
    waveBands.forEach((b, i) => {
      b.classList.toggle('active', i < activeCount);
      if (isRunning) {
        const jitter = Math.sin(Date.now() * 0.008 + i * 0.9) * 12;
        b.style.width = Math.max(18, Math.min(100, BASE_WAVE_WIDTHS[i] + jitter)) + '%';
      } else {
        b.style.width = BASE_WAVE_WIDTHS[i] + '%';
      }
    });
  }

  function startTelemetryPulse() {
    document.getElementById('coreStateTag').textContent = 'BUSY';
    document.getElementById('relayStatusTag').textContent = 'RELAY LINK: RECONSTRUCTING';
    let tick = 0;
    clearInterval(animTimer);
    animTimer = setInterval(() => {
      tick++;
      astNodes.forEach((n, idx) => n.classList.toggle('dim', (idx + tick) % 3 === 0));
      // Animate gooey metaballs smoothly
      document.getElementById('mb1').setAttribute('cx', (38 + Math.sin(tick * 0.35) * 8).toFixed(1));
      document.getElementById('mb2').setAttribute('cy', (30 + Math.cos(tick * 0.42) * 6).toFixed(1));
      document.getElementById('mb3').setAttribute('cx', (70 - Math.sin(tick * 0.30) * 9).toFixed(1));
    }, 180);
  }

  function stopTelemetryPulse(finalTag) {
    clearInterval(animTimer);
    astNodes.forEach(n => n.classList.remove('dim'));
    document.getElementById('coreStateTag').textContent = finalTag || 'READY';
    document.getElementById('relayStatusTag').textContent = 'RELAY LINK: ACTIVE';
  }

  startBtn.addEventListener('click', async () => {
    if (!selectedFiles.length) return;
    startBtn.disabled = true;
    setDiagProgress(6, true);
    startTelemetryPulse();
    progMsg.textContent = 'جاري إرسال الصور إلى محرك الاستنتاج الهندسي...';

    try {
      const resp = await fetch('api/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          images: selectedFiles,
          style: document.getElementById('styleSelect').value,
          gapMode: document.getElementById('gapSelect').value,
          quality: document.getElementById('qualitySelect').value,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.jobId) throw new Error(data.error || 'فشل بدء المهمة');
      const jobId = data.jobId;
      renderBarcode('JOB-' + jobId.toUpperCase() + '-3D');

      const poll = setInterval(async () => {
        try {
          const sr = await fetch('api/status/' + jobId);
          const st = await sr.json();
          setDiagProgress(st.progress || 10, st.status === 'running');
          progMsg.textContent = st.message || '...';
          if (st.status === 'done') {
            clearInterval(poll);
            stopTelemetryPulse('ONLINE');
            setDiagProgress(100, false);
            startBtn.disabled = false;
            document.querySelectorAll('.worldTicketBtn').forEach(b => b.classList.remove('active'));
            document.getElementById('resJobCode').textContent = `JOB_ID: ${jobId.toUpperCase()} // ELAPSED: ${st.elapsedSec.toFixed(1)}S`;
            loadWorldInViewport(
              st.htmlUrl,
              `SCAN_${jobId.toUpperCase()} // ${st.totalParticles.toLocaleString()} NODES`,
              st.plyUrl,
              st.pngUrl,
              `✦ اكتمل المسح: ${st.totalParticles.toLocaleString()} جزيئة (${st.numViews} زاوية) خلال ${st.elapsedSec.toFixed(1)} ثانية`
            );
          } else if (st.status === 'error') {
            clearInterval(poll);
            stopTelemetryPulse('FAULT');
            startBtn.disabled = false;
            progMsg.textContent = '❌ خطأ: ' + st.message;
          }
        } catch (pe) {
          clearInterval(poll);
          stopTelemetryPulse('OFFLINE');
          startBtn.disabled = false;
          progMsg.textContent = '❌ انقطع الاتصال بالخادم';
        }
      }, 750);
    } catch (err) {
      stopTelemetryPulse('FAULT');
      startBtn.disabled = false;
      progMsg.textContent = '❌ ' + err.message;
    }
  });
})();
</script>
<script>
/* ---------- رابط المشاركة: يظهر دائماً حتى لا يضيع الرابط ---------- */
(function(){
  const bar = document.getElementById('shareBar');
  const link = document.getElementById('shareLink');
  const note = document.getElementById('shareNote');
  const copy = document.getElementById('shareCopy');
  function paint(js){
    const url = js.publicUrl || js.localUrl;
    if (!url) return;
    bar.style.display = 'flex';
    link.textContent = url;
    link.href = url;
    const isPub = !!js.publicUrl;
    document.getElementById('shareLabel').textContent = isPub
      ? '🔗 رابط عام (يعمل على الهاتف):' : '🔗 رابط محلي (نفس الجهاز فقط):';
    note.textContent = isPub
      ? 'افتحه من الهاتف أو امسح رمز QR'
      : 'لتشغيل رابط يعمل على الهاتف: python3 web_studio.py --share';
    // QR: نُظهر رمز الرابط العام نفسه
    document.querySelectorAll('img[src$="/qr.png"]').forEach(im => { im.src = im.src.split('?')[0] + '?t=' + Date.now(); });
  }
  async function load(){
    try{
      const r = await fetch('/api/link', {cache:'no-store'});
      paint(await r.json());
    }catch(e){}
  }
  copy && copy.addEventListener('click', () => {
    const t = link.textContent || ''; if (!t) return;
    navigator.clipboard && navigator.clipboard.writeText(t);
    copy.textContent = 'تم النسخ ✔';
    setTimeout(()=>{ copy.textContent = 'نسخ'; }, 1400);
  });
  load(); setInterval(load, 15000);
})();
</script>
</body>
</html>
"""


def _run_job_worker(job_id: str, img_paths: list, style: str, gap_mode: str, quality: str, job_dir: str):
    try:
        out_html = os.path.join(job_dir, "world_3d.html")
        out_ply = os.path.join(job_dir, "world_3d.ply")
        out_s2d = os.path.join(job_dir, "scans_2d")

        def on_prog(pct: int, msg: str):
            JOBS_STATE[job_id]["progress"] = pct
            JOBS_STATE[job_id]["message"] = msg

        with PREDICTOR_LOCK:
            res = run_particle_scanner_pipeline(
                image_paths=img_paths,
                out_html_path=out_html,
                out_ply_path=out_ply,
                out_scan_2d_dir=out_s2d,
                style_mode=style,
                gap_mode=gap_mode,
                quality=quality,
                predictor=None,
                progress_cb=on_prog,
            )

        first_png = os.path.basename(res.scan_2d_paths[0]) if res.scan_2d_paths else ""
        JOBS_STATE[job_id].update({
            "status": "done",
            "progress": 100,
            "message": "اكتمل بناء العالم ثلاثي الأبعاد بنجاح!",
            "htmlUrl": f"jobs/{job_id}/world_3d.html",
            "plyUrl": f"jobs/{job_id}/world_3d.ply",
            "pngUrl": f"jobs/{job_id}/scans_2d/{first_png}" if first_png else "#",
            "totalParticles": res.total_particles,
            "numViews": res.num_views,
            "elapsedSec": res.elapsed_sec,
        })
    except Exception as exc:
        traceback.print_exc()
        JOBS_STATE[job_id].update({
            "status": "error",
            "message": str(exc),
        })


POCKET_OUT_DIR = os.path.join(BASE_DIR, "saved")    # generated worlds served through /saved/<file>
os.makedirs(POCKET_OUT_DIR, exist_ok=True)
POCKET_MAX_FRAMES = 8


def _frame_sharpness(path: str) -> float:
    """Laplacian-variance focus metric used to pick the cleanest phone keyframe."""
    try:
        import cv2
    except Exception:
        return 0.0
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape[:2]
    if max(h, w) > 900:
        sc = 900.0 / max(h, w)
        img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
    return float(lap.var())


def _spawn_module_worker(module: str, args: list, low_memory: bool = False):
    """Spawn any scanner_engine worker module in an isolated child process."""
    import subprocess
    import sys as _sys

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    if low_memory:
        env["POCKET_QUALITY"] = "low"
    proc = subprocess.Popen([_sys.executable, "-m", module] + [str(a) for a in args],
                            cwd=BASE_DIR, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc


def _watch_worker(job_id: str, proc, progress_json: str) -> dict:
    """Stream a child worker's progress JSON into JOBS_STATE; return its last report."""
    last_msg = None
    while proc.poll() is None:
        try:
            with open(progress_json, "r", encoding="utf-8") as f:
                live = json.load(f)
            pct = int(live.get("progress", 0))
            msg = live.get("message")
            if msg and msg != last_msg:
                last_msg = msg
                JOBS_STATE[job_id].update(progress=max(4, min(98, pct)), message=msg)
        except Exception:
            pass
        time.sleep(0.6)
    tail = ""
    try:
        tail = (proc.stdout.read() or "")[-2500:]
    except Exception:
        pass
    if tail.strip():
        print("[worker]", tail.strip()[-1200:])
    try:
        with open(progress_json, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


LIVE_WORKER = {"proc": None, "port": int(os.environ.get("LIVE_PORT", "8181")),
               "started": 0.0}


def _live_health(port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
            return r.status == 200
    except Exception:
        return False


def _live_worker_start(wait_s: float = 90.0) -> int:
    """Spawn (or reuse) the isolated live-engine process and return its port."""
    import subprocess
    import sys
    port = LIVE_WORKER["port"]
    proc = LIVE_WORKER.get("proc")
    if proc is not None and proc.poll() is None and _live_health(port):
        return port
    if _live_health(port):                       # orphaned worker still alive
        return port
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    log_p = os.path.join(JOBS_DIR, "live_worker.log")
    os.makedirs(JOBS_DIR, exist_ok=True)
    log = open(log_p, "ab", buffering=0)
    LIVE_WORKER["proc"] = subprocess.Popen(
        [sys.executable, "-u", "-m", "scanner_engine.live_worker", "--port", str(port)],
        cwd=BASE_DIR, stdout=log, stderr=log, env=env)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if _live_health(port):
            LIVE_WORKER["started"] = time.time()
            print(f"[live] worker up on :{port}")
            return port
        if LIVE_WORKER["proc"].poll() is not None:
            break
        time.sleep(0.25)
    raise RuntimeError("تعذّر تشغيل محرّك الفيديو المباشر.")


def _live_proxy(path: str, data: dict, timeout: float = 180.0) -> dict:
    """Forward one live call to the isolated worker and return its JSON."""
    import urllib.error
    import urllib.request
    port = _live_worker_start()
    body = json.dumps(data).encode("utf-8")

    def _call(p: int) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{p}/{path}", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:      # the worker answered with an error
            try:
                return json.loads(exc.read().decode("utf-8"))
            except Exception:
                return {"error": f"worker HTTP {exc.code}"}

    try:
        out = _call(port)
    except Exception:                              # connection died → restart once
        LIVE_WORKER["proc"] = None
        out = _call(_live_worker_start())
    # a finished session may leave PRO frames for the mm engine
    if path == "api/live/finish" and out.get("proFrames"):
        try:
            specs = out.pop("proFrames")
            job_id = uuid.uuid4().hex[:10]
            job_dir = out.pop("proJobDir", None) or os.path.join(JOBS_DIR, job_id)
            JOBS_STATE[job_id] = {
                "status": "running", "progress": 2, "frames": len(specs),
                "quality": "pro", "kind": "live-pro",
                "message": f"مسح الدقة القصوى من {len(specs)} إطاراً حقيقياً…",
            }
            threading.Thread(target=_run_precision_job,
                             args=(job_id, job_dir, specs, "pro"), daemon=True).start()
            out["proJobId"] = job_id
        except Exception as exc:
            print("[live] pro handoff failed:", exc)
    return out


def _run_precision_job(job_id: str, job_dir: str, frames: list, quality: str = "pro"):
    """PRO/ULTRA precision reconstruction (odometry + pose graph + ICP + TSDF mesh)."""
    progress_json = os.path.join(job_dir, "progress.json")
    job_json = os.path.join(job_dir, "pro_job.json")
    tag = f"{quality}_{job_id}"
    html_path = os.path.join(POCKET_OUT_DIR, f"pro_{tag}_3d.html")
    ply_path = os.path.join(POCKET_OUT_DIR, f"pro_{tag}.ply")
    mesh_path = os.path.join(POCKET_OUT_DIR, f"pro_{tag}_mesh.ply")
    try:
        with open(job_json, "w", encoding="utf-8") as f:
            json.dump({"frames": frames, "out_html": html_path,
                       "out_ply": ply_path, "out_mesh": mesh_path,
                       "quality": quality}, f)

        st = {}
        schedule = [quality, "pro_fast"] if quality != "pro_fast" else ["pro_fast", "pro_fast"]
        for attempt, q in enumerate(schedule):
            if os.path.exists(progress_json):
                try:
                    os.remove(progress_json)
                except OSError:
                    pass
            if attempt > 0:
                JOBS_STATE[job_id].update(
                    progress=4,
                    message="الذاكرة ضيّقة — إعادة المحاولة تلقائياً بالوضع السريع…")
                with open(job_json, "r", encoding="utf-8") as f:
                    job = json.load(f)
                job["quality"] = q
                if len(job.get("frames", [])) > 8:
                    fr = job["frames"]
                    job["frames"] = [fr[round(i * (len(fr) - 1) / 7)] for i in range(8)]
                with open(job_json, "w", encoding="utf-8") as f:
                    json.dump(job, f)
            proc = _spawn_module_worker("scanner_engine.precision_worker",
                                        [job_json, progress_json],
                                        low_memory=(attempt > 0))
            st = _watch_worker(job_id, proc, progress_json)
            if proc.returncode == 0 and st.get("ok"):
                break
            oom = proc.returncode is not None and proc.returncode < 0 and not st.get("ok")
            print(f"[Pro] attempt {attempt + 1} ({q}) failed rc={proc.returncode} oom={oom}")
            if attempt == len(schedule) - 1 or not oom:
                raise RuntimeError(st.get("error") or "فشل المسح الدقيق.")

        JOBS_STATE[job_id].update({
            "status": "done", "progress": 100,
            "message": st.get("message", "اكتمل المسح الدقيق."),
            "worldUrl": f"/saved/{os.path.basename(html_path)}",
            "plyUrl": f"/saved/{os.path.basename(ply_path)}",
            "meshUrl": f"/saved/{os.path.basename(mesh_path)}" if st.get("meshVerts") else None,
            "particles": int(st.get("particles", 0)),
            "views": int(st.get("views", len(frames))),
            "meshVerts": int(st.get("meshVerts", 0)),
            "elapsedSec": float(st.get("elapsed_sec", 0.0)),
            "room": st.get("room", {}),
            "pro": st.get("pro", {}),
        })
    except Exception as exc:
        traceback.print_exc()
        JOBS_STATE[job_id].update({"status": "error", "message": str(exc)})


def _run_room_job(job_id: str, job_dir: str, frames: list):
    """Multi-view ROOM reconstruction (rotation-only gyro poses + MoGe-2 depth)."""
    progress_json = os.path.join(job_dir, "progress.json")
    job_json = os.path.join(job_dir, "room_job.json")
    html_name = f"room_{job_id}_3d.html"
    ply_name = f"room_{job_id}.ply"
    html_path = os.path.join(POCKET_OUT_DIR, html_name)
    ply_path = os.path.join(POCKET_OUT_DIR, ply_name)
    try:
        with open(job_json, "w", encoding="utf-8") as f:
            json.dump({
                "frames": frames,
                "out_html": html_path,
                "out_ply": ply_path,
                "quality": "room",
            }, f)

        st = {}
        for attempt, low_mem in enumerate((False, True)):
            if os.path.exists(progress_json):
                try:
                    os.remove(progress_json)
                except OSError:
                    pass
            if attempt == 1:
                JOBS_STATE[job_id].update(
                    progress=6,
                    message="الذاكرة ضيّقة — إعادة المحاولة تلقائياً بالوضع الاقتصادي…",
                )
                with open(job_json, "r", encoding="utf-8") as f:
                    job = json.load(f)
                job["quality"] = "room_fast"
                fr = job.get("frames", [])
                if len(fr) > 8:                       # fewer frames = far less RAM
                    keep = [fr[round(i * (len(fr) - 1) / 7)] for i in range(8)]
                    job["frames"] = keep
                with open(job_json, "w", encoding="utf-8") as f:
                    json.dump(job, f)
            proc = _spawn_module_worker("scanner_engine.room_worker", [job_json, progress_json],
                                        low_memory=low_mem)
            st = _watch_worker(job_id, proc, progress_json)
            if proc.returncode == 0 and st.get("ok"):
                break
            oom = proc.returncode is not None and proc.returncode < 0 and not st.get("ok")
            print(f"[Room] attempt {attempt + 1} failed rc={proc.returncode} oom_suspect={oom}")
            if attempt == 1 or not oom:
                raise RuntimeError(st.get("error") or "فشل بناء الغرفة.")

        JOBS_STATE[job_id].update({
            "status": "done",
            "progress": 100,
            "message": st.get("message", "اكتملت الغرفة."),
            "worldUrl": f"/saved/{html_name}",
            "plyUrl": f"/saved/{ply_name}",
            "particles": int(st.get("particles", 0)),
            "views": int(st.get("views", len(frames))),
            "elapsedSec": float(st.get("elapsed_sec", 0.0)),
            "room": st.get("room", {}),
        })
    except Exception as exc:
        traceback.print_exc()
        JOBS_STATE[job_id].update({"status": "error", "message": str(exc)})


def _spawn_pocket_worker(best_path, html_path, ply_path, progress_json, scan2d_dir,
                         low_memory=False):
    """Run one reconstruction attempt in a child process; return (rc, tail)."""
    import subprocess
    import sys as _sys

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    if low_memory:
        env["POCKET_QUALITY"] = "low"
    cmd = [
        _sys.executable, "-m", "scanner_engine.pocket_worker",
        best_path, html_path, ply_path, progress_json, scan2d_dir,
    ]
    proc = subprocess.Popen(cmd, cwd=BASE_DIR, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc


def _run_pocket_job(job_id: str, frame_paths: list, job_dir: str):
    """Phone capture -> metric 3D LiDAR world, executed in an isolated subprocess.

    If the child is killed for lack of RAM (rc < 0 and no error report), the job
    silently retries once in low-memory mode instead of failing the operator.
    """
    progress_json = os.path.join(job_dir, "progress.json")
    try:
        JOBS_STATE[job_id].update(
            status="running", progress=6,
            message="تحليل جودة اللقطات واختيار أنقاها هندسياً…",
        )
        scored = sorted(((_frame_sharpness(p), p) for p in frame_paths), reverse=True)
        best_score, best_path = scored[0]
        print(f"[Pocket] {len(frame_paths)} frames, sharpest={os.path.basename(best_path)} ({best_score:.1f})")
        JOBS_STATE[job_id]["sharpness"] = round(best_score, 1)

        html_name = f"pocket_{job_id}_3d.html"
        ply_name = f"pocket_{job_id}.ply"
        html_path = os.path.join(POCKET_OUT_DIR, html_name)
        ply_path = os.path.join(POCKET_OUT_DIR, ply_name)
        scan2d_dir = os.path.join(job_dir, "scan2d")

        st = {}
        for attempt, low_mem in enumerate((False, True)):
            if os.path.exists(progress_json):
                try:
                    os.remove(progress_json)
                except OSError:
                    pass
            if attempt == 1:
                JOBS_STATE[job_id].update(
                    progress=8,
                    message="الذاكرة ضيّقة — إعادة المحاولة تلقائياً بالوضع الاقتصادي…",
                )
            proc = _spawn_pocket_worker(best_path, html_path, ply_path, progress_json,
                                        scan2d_dir, low_memory=low_mem)
            last_msg = None
            while proc.poll() is None:
                try:
                    with open(progress_json, "r", encoding="utf-8") as f:
                        live = json.load(f)
                    pct = int(live.get("progress", 0))
                    msg = live.get("message")
                    if msg and msg != last_msg:
                        last_msg = msg
                        JOBS_STATE[job_id].update(progress=max(6, min(98, pct)), message=msg)
                except Exception:
                    pass
                time.sleep(0.6)

            tail = ""
            try:
                tail = (proc.stdout.read() or "")[-2500:]
            except Exception:
                pass
            if tail.strip():
                print("[pocket_worker]", tail.strip()[-1200:])

            try:
                with open(progress_json, "r", encoding="utf-8") as f:
                    st = json.load(f)
            except Exception:
                st = {}

            if proc.returncode == 0 and st.get("ok"):
                break
            killed_by_os = proc.returncode is not None and proc.returncode < 0 and not st
            print(f"[Pocket] attempt {attempt + 1} failed rc={proc.returncode} oom_suspect={killed_by_os}")
            if attempt == 1 or not killed_by_os:
                raise RuntimeError(st.get("error") or tail.strip()[-300:] or "فشل التحليل الهندسي.")

        JOBS_STATE[job_id].update({
            "status": "done",
            "progress": 100,
            "message": st.get("message", "اكتمل بناء السحابة النقطية."),
            "worldUrl": f"/saved/{html_name}",
            "plyUrl": f"/saved/{ply_name}",
            "particles": int(st.get("particles", 0)),
            "elapsedSec": float(st.get("elapsed_sec", 0.0)),
            "frames": len(frame_paths),
        })
    except Exception as exc:
        traceback.print_exc()
        JOBS_STATE[job_id].update({"status": "error", "message": str(exc)})


class StudioRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, status: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _handle_live(self, path: str, data: dict) -> None:
        """LIVE streaming — proxied to the isolated engine process."""
        try:
            out = _live_proxy(path, data)
        except Exception as exc:
            traceback.print_exc()
            self._send_json(503, {"error": f"محرّك الفيديو غير متاح: {exc}"})
            return
        code = 400 if out.get("error") else 200
        self._send_json(code, out)

    def do_HEAD(self):
        self.do_GET(head_only=True)

    def do_GET(self, head_only: bool = False):
        parsed = urlparse(self.path)
        path = parsed.path.lstrip("/")

        if path in ("", "index.html"):
            body = STUDIO_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path.startswith("api/status/"):
            job_id = path.split("/")[-1]
            if job_id not in JOBS_STATE:
                self._send_json(404, {"error": "Job not found"})
                return
            self._send_json(200, JOBS_STATE[job_id])
            return

        if path in ("api/worlds", "api/worlds/"):
            self._send_json(200, {"worlds": _list_worlds()})
            return

        if path.startswith("saved/"):
            rel = os.path.basename(path[len("saved/"):])
            cand_paths = [
                os.path.join(os.path.dirname(BASE_DIR), rel),
                os.path.join(BASE_DIR, "saved", rel),
                os.path.join(BASE_DIR, rel),
                os.path.join(os.path.dirname(BASE_DIR), "saved", rel),
            ]
            fpath = next((cp for cp in cand_paths if os.path.isfile(cp)), None)
            if not fpath:
                self.send_error(404)
                return
            ctype = mimetypes.guess_type(fpath)[0] or "application/octet-stream"
            size = os.path.getsize(fpath)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            return

        if path in ("sweep", "sweep/"):
            body = SWEEP_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path in ("live", "live/"):
            body = LIVE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path == "live/demo.json":
            demo_p = os.path.join(BASE_DIR, "live_demo.json")
            if not os.path.isfile(demo_p):
                self.send_error(404)
                return
            with open(demo_p, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path in ("scan", "scan/"):
            body = POCKET_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path == "scan/manifest.webmanifest":
            body = json.dumps(POCKET_MANIFEST, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path == "scan/icon.svg":
            body = POCKET_ICON_SVG.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if path == "scan/sw.js":
            body = POCKET_SERVICE_WORKER.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Service-Worker-Allowed", "/scan")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return
        if path == "api/link":
            self._send_json(200, {"publicUrl": _public_url(), "localUrl": self._local_base()})
            return

        if path in ("scan/qr.png", "live/qr.png", "sweep/qr.png"):
            _slug = "live" if path.startswith("live") else ("sweep" if path.startswith("sweep") else "scan")
            target = self._share_base() + "/" + _slug
            try:
                import io as _io
                import qrcode as _qrcode
                qr = _qrcode.QRCode(box_size=10, border=2)
                qr.add_data(target)
                qr.make(fit=True)
                img = qr.make_image(fill_color="#16170f", back_color="#e6e3d8")
                buf = _io.BytesIO()
                img.save(buf, format="PNG")
                body = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            except Exception:
                self.send_error(503)
                return

        if path.startswith("api/pro/status/"):
            job_id = path.split("/")[-1]
            if job_id not in JOBS_STATE:
                self._send_json(404, {"error": "Job not found"})
                return
            self._send_json(200, JOBS_STATE[job_id])
            return

        if path.startswith("api/room/status/"):
            job_id = path.split("/")[-1]
            if job_id not in JOBS_STATE:
                self._send_json(404, {"error": "Job not found"})
                return
            self._send_json(200, JOBS_STATE[job_id])
            return

        if path.startswith("api/pocket/status/"):
            job_id = path.split("/")[-1]
            if job_id not in JOBS_STATE:
                self._send_json(404, {"error": "Job not found"})
                return
            self._send_json(200, JOBS_STATE[job_id])
            return

        if path.startswith("jobs/"):
            rel = os.path.normpath(path[len("jobs/"):])
            if rel.startswith(".."):
                self.send_error(403)
                return
            fpath = os.path.join(JOBS_DIR, rel)
            if not os.path.isfile(fpath):
                self.send_error(404)
                return
            ctype = mimetypes.guess_type(fpath)[0] or "application/octet-stream"
            size = os.path.getsize(fpath)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            if not head_only:
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            return

        self.send_error(404)



    def _local_base(self) -> str:
        """العنوان كما يصل به المتصفّح (قد يكون عنوان المعاينة أو 127.0.0.1)."""
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or "localhost:8080"
        scheme = self.headers.get("X-Forwarded-Proto") or (
            "https" if (host.endswith("trycloudflare.com") or host.endswith(".e2b.app")) else "http")
        return f"{scheme}://{host}"

    def _share_base(self) -> str:
        """الرابط الذي يجب أن يصل إليه الهاتف: النفق العام إن وُجد، وإلا عنوان الطلب."""
        local = self._local_base()
        try:
            h = local.split("//", 1)[1].split("/")[0].split(":")[0]
        except Exception:
            h = "localhost"
        if _public_url():
            return _public_url().rstrip("/")
        if h in ("localhost", "127.0.0.1", "0.0.0.0") or h.startswith("169.254."):
            return local          # لا نفق عام: نُبقي العنوان كما هو (سيعمل على نفس الجهاز)
        return local

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.lstrip("/")
        if path not in ("api/start", "api/pocket", "api/room", "api/pro",
                        "api/live/start", "api/live/frame", "api/live/reset",
                        "api/live/finish", "api/live/ping",
                        "api/sweep/start", "api/sweep/frame", "api/sweep/reset",
                        "api/sweep/finish", "api/sweep/ping", "api/sweep/expand",
                        "api/sweep/calibrate"):
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        data = json.loads(body.decode("utf-8"))

        if path.startswith("api/live/") or path.startswith("api/sweep/"):
            self._handle_live(path, data)
            return

        if path == "api/pro":
            frames = data.get("frames", [])[:40]
            quality = str(data.get("quality", "pro"))
            if quality not in ("pro", "ultra", "pro_fast"):
                quality = "pro"
            if len(frames) < 3:
                self._send_json(400, {"error": "المسح الدقيق يحتاج 3 زوايا على الأقل."})
                return
            job_id = uuid.uuid4().hex[:10]
            job_dir = os.path.join(JOBS_DIR, job_id)
            in_dir = os.path.join(job_dir, "frames")
            os.makedirs(in_dir, exist_ok=True)
            specs = []
            for idx, item in enumerate(frames):
                durl = item.get("dataUrl", "")
                b64_part = durl.split(",", 1)[1] if "," in durl else durl
                try:
                    raw = base64.b64decode(b64_part)
                except Exception:
                    continue
                out_p = os.path.join(in_dir, f"pro_{idx + 1:02d}.jpg")
                with open(out_p, "wb") as f:
                    f.write(raw)
                specs.append({
                    "path": out_p,
                    "alpha": float(item.get("alpha", 0.0)),
                    "beta": float(item.get("beta", 90.0)),
                    "gamma": float(item.get("gamma", 0.0)),
                })
            if len(specs) < 3:
                self._send_json(400, {"error": "تعذّر قراءة الإطارات."})
                return
            JOBS_STATE[job_id] = {
                "status": "running", "progress": 2,
                "message": f"تم استلام {len(specs)} زاوية — بدء المسح الدقيق ({quality})…",
                "frames": len(specs), "quality": quality,
            }
            threading.Thread(target=_run_precision_job,
                             args=(job_id, job_dir, specs, quality), daemon=True).start()
            self._send_json(200, {"jobId": job_id, "frames": len(specs), "quality": quality})
            return

        if path == "api/room":
            frames = data.get("frames", [])[:40]
            if len(frames) < 2:
                self._send_json(400, {"error": "يلزم إطارين على الأقل لبناء الغرفة."})
                return
            job_id = uuid.uuid4().hex[:10]
            job_dir = os.path.join(JOBS_DIR, job_id)
            in_dir = os.path.join(job_dir, "frames")
            os.makedirs(in_dir, exist_ok=True)
            specs = []
            for idx, item in enumerate(frames):
                durl = item.get("dataUrl", "")
                b64_part = durl.split(",", 1)[1] if "," in durl else durl
                try:
                    raw = base64.b64decode(b64_part)
                except Exception:
                    continue
                out_p = os.path.join(in_dir, f"room_{idx + 1:02d}.jpg")
                with open(out_p, "wb") as f:
                    f.write(raw)
                specs.append({
                    "path": out_p,
                    "alpha": float(item.get("alpha", 0.0)),
                    "beta": float(item.get("beta", 90.0)),
                    "gamma": float(item.get("gamma", 0.0)),
                })
            if len(specs) < 2:
                self._send_json(400, {"error": "تعذّر قراءة الإطارات."})
                return
            JOBS_STATE[job_id] = {
                "status": "running", "progress": 2,
                "message": "تم استلام إطارات الغرفة…", "frames": len(specs),
            }
            threading.Thread(target=_run_room_job, args=(job_id, job_dir, specs), daemon=True).start()
            self._send_json(200, {"jobId": job_id, "frames": len(specs)})
            return

        if path == "api/pocket":
            frames = data.get("frames", [])[:POCKET_MAX_FRAMES]
            if not frames:
                self._send_json(400, {"error": "لا توجد لقطات في الطلب."})
                return
            job_id = uuid.uuid4().hex[:10]
            job_dir = os.path.join(JOBS_DIR, job_id)
            in_dir = os.path.join(job_dir, "frames")
            os.makedirs(in_dir, exist_ok=True)
            saved = []
            for idx, item in enumerate(frames):
                durl = item.get("dataUrl", "")
                b64_part = durl.split(",", 1)[1] if "," in durl else durl
                try:
                    raw = base64.b64decode(b64_part)
                except Exception:
                    continue
                out_p = os.path.join(in_dir, f"frame_{idx + 1:02d}.jpg")
                with open(out_p, "wb") as f:
                    f.write(raw)
                saved.append(out_p)
            if not saved:
                self._send_json(400, {"error": "تعذّر قراءة اللقطات المُرسلة."})
                return
            JOBS_STATE[job_id] = {
                "status": "running",
                "progress": 2,
                "message": "تم استلام اللقطات من الهاتف…",
                "frames": len(saved),
            }
            threading.Thread(target=_run_pocket_job, args=(job_id, saved, job_dir), daemon=True).start()
            self._send_json(200, {"jobId": job_id, "frames": len(saved)})
            return

        images = data.get("images", [])
        if not images:
            self._send_json(400, {"error": "الرجاء اختيار صورة واحدة على الأقل."})
            return

        job_id = uuid.uuid4().hex[:10]
        job_dir = os.path.join(JOBS_DIR, job_id)
        in_dir = os.path.join(job_dir, "inputs")
        os.makedirs(in_dir, exist_ok=True)

        saved_paths = []
        for idx, item in enumerate(images):
            raw_name = os.path.basename(item.get("name", f"view_{idx}.jpg"))
            ext = os.path.splitext(raw_name)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                ext = ".jpg"
            durl = item.get("dataUrl", "")
            if "," in durl:
                b64_part = durl.split(",", 1)[1]
            else:
                b64_part = durl
            img_bytes = base64.b64decode(b64_part)
            out_p = os.path.join(in_dir, f"view_{idx + 1:02d}{ext}")
            with open(out_p, "wb") as f:
                f.write(img_bytes)
            saved_paths.append(out_p)

        JOBS_STATE[job_id] = {
            "status": "running",
            "progress": 5,
            "message": "تم استلام الصور، جاري بدء التحليل الهندسي...",
        }

        t = threading.Thread(
            target=_run_job_worker,
            args=(
                job_id,
                saved_paths,
                data.get("style", "lidar_cyan"),
                data.get("gapMode", "full_360"),
                data.get("quality", "balanced"),
                job_dir,
            ),
            daemon=True,
        )
        t.start()
        self._send_json(200, {"jobId": job_id})


def _start_cloudflare_quick_tunnel(local_port: int):
    """Automatically downloads cloudflared (if needed) and opens a free HTTPS public link."""
    import platform
    import re
    import shutil
    import subprocess
    import tempfile
    import urllib.request

    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        tmp_dir = tempfile.gettempdir()
        sys_name = platform.system().lower()
        machine = platform.machine().lower()
        if sys_name == "windows":
            fname, url = "cloudflared.exe", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        elif sys_name == "darwin":
            arch = "arm64" if "arm" in machine else "amd64"
            fname, url = "cloudflared", f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-{arch}.tgz"
        else:
            arch = "arm64" if ("aarch64" in machine or "arm" in machine) else "amd64"
            fname, url = "cloudflared", f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"

        cf_bin = os.path.join(tmp_dir, fname)
        if not os.path.isfile(cf_bin) and not url.endswith(".tgz"):
            print("[Public Link] Downloading cloudflared tunnel client...")
            urllib.request.urlretrieve(url, cf_bin)
            if sys_name != "windows":
                os.chmod(cf_bin, 0o755)

    # منفذ مقاييس حرّ: منفذ 20241 الافتراضي قد يكون محجوزاً من نفق قديم فيفشل الإقلاع
    try:
        import socket as _sock
        _sk = _sock.socket(); _sk.bind(("127.0.0.1", 0))
        _mport = _sk.getsockname()[1]; _sk.close()
    except Exception:
        _mport = 0

    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--protocol", "http2", "--url", f"http://127.0.0.1:{local_port}",
         "--no-autoupdate", "--metrics", f"127.0.0.1:{_mport}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _watch():
        global PUBLIC_URL
        pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
        printed = False
        for line in proc.stdout:
            if not printed:
                m = pat.search(line)
                if m:
                    pub_url = m.group(0)
                    PUBLIC_URL = pub_url
                    print(f"\n🌍 PUBLIC STUDIO URL: {pub_url}\n", flush=True)
                    printed = True

    threading.Thread(target=_watch, daemon=True).start()
    return proc


def _tunnel_supervisor(local_port: int):
    """يعيد إقلاع النفق إذا مات، فلا تموت الروابط بعد انقطاع."""
    global _TUNNEL_PROC
    import time as _time
    while True:
        try:
            if _TUNNEL_PROC is None or _TUNNEL_PROC.poll() is not None:
                _TUNNEL_PROC = _start_cloudflare_quick_tunnel(local_port)
        except Exception as _e:
            print(f"[Public Link] restart failed: {_e}", flush=True)
        _time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description="LiDAR Particle Scanner Pro — Interactive Web Studio")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--share", action="store_true", help="Create a public HTTPS URL (trycloudflare.com)")
    args = parser.parse_args()

    if args.share:
        global _TUNNEL_PROC
        _TUNNEL_PROC = _start_cloudflare_quick_tunnel(args.port)
        threading.Thread(target=_tunnel_supervisor, args=(args.port,), daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), StudioRequestHandler)
    print(f"🚀 LiDAR Particle Scanner Studio running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
