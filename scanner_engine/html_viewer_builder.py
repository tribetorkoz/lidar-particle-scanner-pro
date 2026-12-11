#!/usr/bin/env python3
"""
scanner_engine/html_viewer_builder.py
-------------------------------------
Generates a 100% self-contained, zero-network-dependency interactive WebGL2 3D HTML world
styled in the Archival Dot-Matrix / Perforated Technical Telemetry aesthetic
(inspired by analog tractor-feed spec sheets, olive-carbon diagnostic cards, and dot-matrix printouts),
including both Dark LiDAR Cyan mode AND Live 3D Archival Ink-on-Paper Poster mode!
"""

from __future__ import annotations
import base64
import json
from typing import Any, Dict, Optional
import cv2
import numpy as np


def build_standalone_3d_html(
    packed: Dict[str, Any],
    ref_scan_rgb: Optional[np.ndarray] = None,
    out_html_path: str = "world_3d.html",
    title: str = "LIDAR PARTICLE SCANNER // 3D ARCHIVE",
) -> str:
    meta = packed["meta"]
    b64_data = packed["b64"]

    ref_data_uri = ""
    if ref_scan_rgb is not None:
        h0, w0 = ref_scan_rgb.shape[:2]
        scale = min(1.0, 1080.0 / max(h0, w0))
        rw = max(32, int(round(w0 * scale)))
        rh = max(32, int(round(h0 * scale)))
        ref_bgr = cv2.cvtColor(cv2.resize(ref_scan_rgb, (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        _, jpg = cv2.imencode(".jpg", ref_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ref_data_uri = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")

    html = _HTML_TEMPLATE
    html = html.replace("__PAGE_TITLE__", title)
    html = html.replace("__SCENE_META_JSON__", json.dumps(meta, separators=(",", ":")))
    html = html.replace("__SCENE_B64_DATA__", b64_data)
    html = html.replace("__REF_IMG_URI__", ref_data_uri)

    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --paper: #e6e3d8;
    --paper-hi: #efede4;
    --ink: #1b1d18;
    --ink-soft: #4e5344;
    --olive: #5d6447;
    --olive-hi: #3f462c;
    --rule: rgba(27, 29, 24, 0.34);
    --sprocket-hole: #161614;
    --font-mono: ui-monospace, "JetBrains Mono", "SFMono-Regular", "Cascadia Mono", "Courier New", monospace;
    --font-ar: system-ui, -apple-system, "Segoe UI", "Noto Sans Arabic", Tahoma, sans-serif;
    --paper-grain: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.72' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='180' height='180' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");
  }
  * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; -webkit-user-select: none; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #050605; color: var(--ink);
    font-family: var(--font-ar);
    touch-action: none;
  }
  #glCanvas { position: fixed; inset: 0; width: 100vw; height: 100vh; display: block; cursor: crosshair; }
  #glCanvas:active { cursor: grabbing; }

  /* Subtle full-screen archival paper grain overlay active in Archival Print Shader Mode */
  #archivalPaperOverlay {
    position: fixed; inset: 0; pointer-events: none; z-index: 3;
    background-image: var(--paper-grain);
    mix-blend-mode: multiply;
    opacity: 0; transition: opacity 0.25s ease;
  }
  body.paper-viewport #archivalPaperOverlay { opacity: 0.16; }

  /* Reusable Tactile Perforated Fanfold Spec-Card */
  .specSheet {
    pointer-events: auto;
    position: relative;
    background-color: var(--paper);
    background-image: var(--paper-grain);
    background-blend-mode: multiply;
    color: var(--ink);
    border: 1px solid var(--ink);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.52), 2px 2px 0 rgba(27, 29, 24, 0.85);
  }
  .perfRuleH {
    height: 1px; width: 100%;
    background-image: repeating-linear-gradient(to right, var(--ink) 0, var(--ink) 2px, transparent 2px, transparent 5px);
    opacity: 0.65;
  }
  .monoTag {
    font-family: var(--font-mono);
    font-size: 10px; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--ink-soft); direction: ltr;
  }

  /* Compare Layer */
  #compareLayer {
    position: fixed; pointer-events: none; display: none; overflow: hidden;
    border: 1.5px solid var(--ink); z-index: 5;
    box-shadow: 0 0 0 1px var(--paper), 0 18px 48px rgba(0,0,0,0.65);
  }
  #compareImg { position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: fill; }
  #compareClip { position: absolute; top: 0; left: 0; bottom: 0; width: 50%; overflow: hidden; border-right: 2px dotted var(--paper); }
  #compareBadgeL, #compareBadgeR {
    position: absolute; top: 10px; padding: 3px 9px;
    font-family: var(--font-mono); font-size: 10px; font-weight: 700;
    background: var(--paper); color: var(--ink); border: 1px solid var(--ink);
  }
  #compareBadgeL { left: 10px; }
  #compareBadgeR { right: 10px; }
  #compareSliderWrap {
    position: fixed; bottom: 86px; left: 50%; transform: translateX(-50%);
    z-index: 25; display: none; align-items: center; gap: 10px;
    padding: 7px 14px; font-size: 11.5px;
  }

  /* Archival Loader */
  #loader {
    position: fixed; inset: 0; z-index: 100;
    background-color: var(--paper);
    background-image: var(--paper-grain);
    background-blend-mode: multiply;
    color: var(--ink);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 14px; transition: opacity 0.28s ease;
  }
  .loaderCard {
    width: min(440px, 92vw); border: 1.5px solid var(--ink);
    background: var(--paper-hi); padding: 20px 22px;
    box-shadow: 4px 4px 0 var(--ink);
    display: flex; flex-direction: column; gap: 12px;
  }
  #loaderTitle { font-size: 15px; font-weight: 800; color: var(--ink); }
  #loaderSub { font-family: var(--font-mono); font-size: 11px; color: var(--ink-soft); line-height: 1.55; }
  .sliceProg {
    display: grid; grid-template-columns: repeat(20, 1fr); gap: 3px; height: 14px;
    padding: 2px; border: 1px solid var(--ink);
  }
  .sliceCell { background: transparent; transition: background 0.1s ease; }
  .sliceCell.on { background: var(--ink); }

  /* Top Archival Telemetry Strip */
  #topBar {
    position: fixed; top: 12px; left: 12px; right: 12px; z-index: 20;
    display: flex; align-items: stretch; justify-content: space-between; gap: 10px;
    pointer-events: none; flex-wrap: wrap;
  }
  #brandBox {
    padding: 8px 14px; display: flex; align-items: center; gap: 12px;
  }
  .punchCorner {
    display: grid; grid-template-rows: repeat(3, 8px); width: 22px;
    border: 1px solid var(--ink); font-family: var(--font-mono); font-size: 6px;
    line-height: 7px; text-align: center; position: relative; flex-shrink: 0;
  }
  .punchCorner span { border-bottom: 1px solid var(--ink); }
  .punchCorner span:last-child { border-bottom: none; }
  .punchDot {
    width: 9px; height: 9px; border-radius: 50%; background: var(--ink);
    position: absolute; right: -4px; top: 7px;
  }
  .brandTitle { font-size: 13px; font-weight: 800; letter-spacing: -0.01em; color: var(--ink); }
  .brandMeta { font-family: var(--font-mono); font-size: 10px; color: var(--olive-hi); margin-top: 2px; direction: ltr; text-align: right; }

  #telemetryBox {
    padding: 6px 12px; display: flex; align-items: center; gap: 14px;
    font-family: var(--font-mono); font-size: 10.5px; color: var(--ink-soft); direction: ltr;
  }
  .rpyStack {
    display: flex; gap: 10px; border-right: 1px dotted var(--ink); padding-right: 12px;
  }
  .statVal { color: var(--ink); font-weight: 800; font-variant-numeric: tabular-nums; }
  .astroid { display: inline-block; font-size: 12px; color: var(--olive-hi); }

  /* Side Tractor-Feed Control Sheet */
  #sidePanel {
    position: fixed; top: 72px; right: 12px; z-index: 20;
    width: 318px; max-height: calc(100vh - 156px);
    overflow-y: auto;
    display: grid; grid-template-columns: 28px 1fr 22px;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.22s ease;
  }
  #sidePanel.collapsed { transform: translateX(340px); opacity: 0; pointer-events: none; }
  #sidePanel::-webkit-scrollbar { width: 4px; }
  #sidePanel::-webkit-scrollbar-thumb { background: var(--ink); }

  .sprocketCol {
    border-left: 1px dotted var(--ink);
    display: flex; flex-direction: column; align-items: center; justify-content: space-around;
    padding: 10px 0; background: rgba(0, 0, 0, 0.03);
  }
  .sHole {
    width: 11px; height: 11px; border-radius: 50%;
    background: var(--sprocket-hole);
    box-shadow: inset 0 1.5px 3px rgba(0,0,0,0.85), 0 1px 0 rgba(255,255,255,0.7);
    margin: 7px 0; flex-shrink: 0;
  }
  .sideBody { display: flex; flex-direction: column; }
  .modBlock { padding: 10px 11px; border-bottom: 1px dotted var(--ink); }
  .modBlock:last-child { border-bottom: none; }
  .indexCol {
    border-right: 1px dotted var(--ink);
    display: flex; flex-direction: column; align-items: center; justify-content: space-around;
    font-family: var(--font-mono); font-size: 9.5px; font-weight: 700; color: var(--ink-soft);
    writing-mode: vertical-rl; letter-spacing: 0.16em; padding: 10px 0;
  }

  .secTitle {
    font-size: 11px; font-weight: 800; color: var(--ink);
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 7px; text-transform: uppercase;
  }
  .secCode { font-family: var(--font-mono); font-size: 9.5px; color: var(--olive); font-weight: 700; direction: ltr; }

  .btnGrid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  button.ctrlBtn {
    appearance: none;
    border: 1px solid var(--ink);
    background: var(--paper-hi);
    color: var(--ink);
    padding: 6px 8px;
    font-size: 11px; font-weight: 700;
    cursor: pointer; transition: all 0.12s ease;
    font-family: var(--font-ar);
    text-align: center; line-height: 1.25;
  }
  button.ctrlBtn:hover {
    background: #dcd8ca;
    transform: translate(-1px, -1px);
    box-shadow: 2px 2px 0 var(--ink);
  }
  button.ctrlBtn.active {
    background: var(--ink);
    color: var(--paper-hi);
  }
  button.ctrlBtn.oliveActive {
    background: var(--olive);
    color: var(--paper-hi);
    border-color: var(--ink);
  }
  button.ctrlBtn.fullSpan { grid-column: 1 / -1; }

  .sliderRow { display: flex; flex-direction: column; gap: 3px; margin-bottom: 7px; }
  .sliderRow:last-child { margin-bottom: 0; }
  .sliderHead { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--ink-soft); font-weight: 600; }
  .sliderHead span:last-child { font-family: var(--font-mono); color: var(--ink); font-weight: 800; direction: ltr; }
  input[type="range"] {
    -webkit-appearance: none; appearance: none;
    width: 100%; height: 5px; background: rgba(27, 29, 24, 0.18);
    border: 1px solid var(--ink); cursor: pointer;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 11px; height: 13px;
    background: var(--ink); cursor: pointer; border: 1px solid var(--paper);
  }

  /* Bottom Perforated Ticket Stub Dock */
  /* ---------- MOBILE FIELD LAYOUT (one-hand, full-bleed) ---------- */
  @media (max-width: 780px) {
    #topBar { padding: 6px 8px; gap: 6px; }
    #brandBox { padding: 6px 8px; }
    #brandBox .brandTitle { font-size: 11.5px; }
    #brandBox .brandMeta { font-size: 8px; letter-spacing: .04em; }
    #telemetryBox { padding: 4px 7px; gap: 7px; font-size: 9px; }
    #telemetryBox .rpyStack { display: none; }
    #toggleHudBtn { padding: 6px 9px; font-size: 10.5px; }
    #sidePanel {
      top: auto; right: 8px; left: 8px; width: auto;
      bottom: calc(54px + env(safe-area-inset-bottom, 0px));
      max-height: 60vh; grid-template-columns: 1fr !important;
      border-radius: 3px; z-index: 30;
      box-shadow: 0 -14px 40px rgba(0,0,0,.55);
    }
    #sidePanel > :not(.sideBody) { display: none !important; }
    #sidePanel.collapsed { transform: translateY(calc(100% + 90px)); opacity: 0; }
    #bottomDock { bottom: calc(4px + env(safe-area-inset-bottom, 0px)); max-width: calc(100vw - 10px); padding: 5px 6px; }
    .camChip { font-size: 10px; padding: 6px 7px; }
    #loader .loaderCard { width: min(92vw, 380px); }
    #compareSliderWrap { bottom: 96px; }
  }

  #bottomDock {
    position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%);
    z-index: 20; padding: 6px 8px; display: flex; align-items: center; gap: 0;
    max-width: calc(100vw - 24px); overflow-x: auto;
  }
  #bottomDock::-webkit-scrollbar { height: 0; }
  .camChip {
    white-space: nowrap; padding: 6px 11px;
    font-size: 11px; font-weight: 700; cursor: pointer;
    border: none; border-left: 1px dotted var(--ink);
    background: transparent; color: var(--ink);
    font-family: var(--font-ar); transition: background 0.12s ease;
  }
  .camChip:first-child { border-left: none; }
  .camChip:hover { background: rgba(27, 29, 24, 0.10); }
  .camChip.active { background: var(--ink); color: var(--paper-hi); }

  #toggleHudBtn { pointer-events: auto; padding: 7px 12px; font-size: 11.5px; font-weight: 800; }

  #laserTooltip {
    position: fixed; pointer-events: none; z-index: 18; padding: 4px 8px;
    background: var(--paper); border: 1px solid var(--ink);
    box-shadow: 2px 2px 0 var(--ink);
    font-family: var(--font-mono); font-size: 10px; color: var(--ink); direction: ltr;
    display: none; transform: translate(14px, -28px); white-space: nowrap;
  }
  #focusPing {
    position: fixed; width: 32px; height: 32px; margin: -16px 0 0 -16px;
    border: 1.5px solid var(--olive); border-radius: 50%; pointer-events: none; z-index: 19; display: none;
  }
  @keyframes pingAnim { 0% { transform: scale(0.35); opacity: 1; } 100% { transform: scale(1.85); opacity: 0; } }

  .barcodeFooter {
    padding: 8px 10px; display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: rgba(27, 29, 24, 0.04);
  }
  .kbd {
    display: inline-block; padding: 0 4px; border: 1px solid var(--ink);
    background: var(--paper-hi); color: var(--ink); font-family: var(--font-mono); font-size: 9.5px; direction: ltr;
  }

  @media (max-width: 720px) {
    #sidePanel { width: 278px; top: 108px; max-height: calc(100vh - 180px); }
    .rpyStack { display: none; }
  }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>
<div id="archivalPaperOverlay"></div>

<div id="compareLayer">
  <div id="compareClip"><img id="compareImg" alt="Reference Scan" /></div>
  <div id="compareBadgeL">RAW SCAN // 2D</div>
  <div id="compareBadgeR">LIVE METRIC // 3D</div>
</div>
<div id="compareSliderWrap" class="specSheet">
  <span style="font-weight:700;">مقارنة 1:1:</span>
  <input id="compareSlider" type="range" min="0" max="100" value="50" style="width:160px;" />
  <button class="ctrlBtn" id="closeCompareBtn">إغلاق</button>
</div>

<div id="laserTooltip"></div>
<div id="focusPing"></div>

<div id="loader">
  <div class="loaderCard">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <span class="monoTag">RESTORE // TARGET: METRIC_CORE</span>
      <span class="monoTag">✦ ✦ ✕ ✦</span>
    </div>
    <div class="perfRuleH"></div>
    <div id="loaderTitle">جاري فك ضغط وبناء العالم ثلاثي الأبعاد...</div>
    <div class="sliceProg" id="sliceProg"></div>
    <div id="loaderSub">BOOTING — STATE: UNPACKING MORTON-3D STREAM...</div>
  </div>
</div>

<div id="topBar">
  <div id="brandBox" class="specSheet">
    <div class="punchCorner"><span>1</span><span>2</span><span>3</span><i class="punchDot"></i></div>
    <div>
      <div class="brandTitle">__PAGE_TITLE__</div>
      <div class="brandMeta" id="brandStats">BOOTING // METRIC LIDAR ARCHIVE</div>
    </div>
  </div>

  <div style="display:flex; align-items:stretch; gap:8px; pointer-events:none;">
    <div id="telemetryBox" class="specSheet">
      <span class="astroid">✦</span>
      <div class="rpyStack">
        <span>X:<b class="statVal" id="posX">0.0</b></span>
        <span>Y:<b class="statVal" id="posY">0.0</b></span>
        <span>Z:<b class="statVal" id="posZ">0.0</b></span>
      </div>
      <span>FPS:<b class="statVal" id="fpsVal">60</b></span>
      <span>FOV:<b class="statVal" id="fovReadout">75°</b></span>
    </div>
    <button id="toggleHudBtn" class="ctrlBtn specSheet">≣ اللوحة [H]</button>
  </div>
</div>

<div id="sidePanel" class="specSheet">
  <div class="sprocketCol" id="sprocketCol"></div>

  <div class="sideBody">
    <div class="modBlock">
      <div class="secTitle"><span>إكمال الفراغات 360°</span><span class="secCode">[CORE_FILL]</span></div>
      <div class="btnGrid">
        <button class="ctrlBtn oliveActive fullSpan" id="hallToggleBtn">✦ ملء الفراغات والمحيط: مفعّل</button>
      </div>
    </div>

    <div class="modBlock">
      <div class="secTitle"><span>نمط التصفح</span><span class="secCode">[NAV_MODE]</span></div>
      <div class="btnGrid">
        <button class="ctrlBtn active" id="modeOrbitBtn">دوران 3D (Orbit)</button>
        <button class="ctrlBtn" id="modeFlyBtn">طيران حر (WASD)</button>
      </div>
    </div>

    <div class="modBlock">
      <div class="secTitle"><span>معالج العرض اللوني</span><span class="secCode">[SHADER]</span></div>
      <div class="btnGrid">
        <button class="ctrlBtn active" data-shader="0">🌑 ليزر سيان ليلي</button>
        <button class="ctrlBtn" data-shader="4">📜 طباعة ورق أرشيفي</button>
        <button class="ctrlBtn" data-shader="5">📷 واقعية فوتوغرافية</button>
        <button class="ctrlBtn" data-shader="3">✦ تمييز المتخيَّل</button>
        <button class="ctrlBtn" data-shader="1">عمق متري حراري</button>
        <button class="ctrlBtn" data-shader="2">اتجاهات الأسطح</button>
        <button class="ctrlBtn" id="pulseScanBtn">📡 نبضة سكانر</button>
      </div>
    </div>

    <div class="modBlock">
      <div class="secTitle"><span>معايرة الجزيئات</span><span class="secCode">[CALIB]</span></div>
      <div class="sliderRow">
        <div class="sliderHead"><span>حجم الجزيئات</span><span id="ptSizeLbl">1.00×</span></div>
        <input type="range" id="ptSizeSlider" min="0.45" max="2.60" step="0.05" value="1.00" />
      </div>
      <div class="sliderRow">
        <div class="sliderHead"><span>التوهج / الحبر</span><span id="glowLbl">0.42</span></div>
        <input type="range" id="glowSlider" min="0.00" max="1.25" step="0.05" value="0.42" />
      </div>
      <div class="sliderRow">
        <div class="sliderHead"><span>كثافة المصفوفة</span><span id="densLbl">100%</span></div>
        <input type="range" id="densSlider" min="0.20" max="1.00" step="0.05" value="1.00" />
      </div>
      <div class="sliderRow">
        <div class="sliderHead"><span>زاوية العدسة FOV</span><span id="fovLbl">75°</span></div>
        <input type="range" id="fovSlider" min="38" max="110" step="1" value="75" />
      </div>
    </div>

    <div class="modBlock">
      <div class="secTitle"><span>القياس والتصدير</span><span class="secCode">[I/O_UNIT]</span></div>
      <div class="btnGrid">
        <button class="ctrlBtn" id="gridToggleBtn">شبكة المتر (1m)</button>
        <button class="ctrlBtn active" id="laserHoverBtn">مسبار المسافة</button>
        <button class="ctrlBtn fullSpan" id="compareToggleBtn">مقارنة التطابق 1:1</button>
        <button class="ctrlBtn fullSpan" id="downloadPlyBtn">⬇ تصدير السحابة (.PLY)</button>
      </div>
    </div>

    <div class="barcodeFooter">
      <div style="font-size:10px; line-height:1.5; color:var(--ink-soft);">
        مفاتيح: <span class="kbd">W A S D</span> حركة · <span class="kbd">R</span> الأصل<br/>
        <span class="monoTag">ID: 16-C8 // MEM: OPTIMIZED</span>
      </div>
      <svg width="78" height="26" viewBox="0 0 78 26" aria-hidden="true">
        <g fill="#1b1d18">
          <rect x="0" y="0" width="2" height="22"/><rect x="4" y="0" width="1" height="22"/><rect x="7" y="0" width="3" height="22"/>
          <rect x="12" y="0" width="1" height="22"/><rect x="15" y="0" width="2" height="22"/><rect x="20" y="0" width="4" height="22"/>
          <rect x="26" y="0" width="1" height="22"/><rect x="29" y="0" width="2" height="22"/><rect x="33" y="0" width="1" height="22"/>
          <rect x="37" y="0" width="3" height="22"/><rect x="42" y="0" width="2" height="22"/><rect x="46" y="0" width="1" height="22"/>
          <rect x="50" y="0" width="3" height="22"/><rect x="55" y="0" width="1" height="22"/><rect x="58" y="0" width="2" height="22"/>
          <rect x="63" y="0" width="4" height="22"/><rect x="69" y="0" width="1" height="22"/><rect x="72" y="0" width="2" height="22"/>
          <rect x="76" y="0" width="2" height="22"/>
        </g>
      </svg>
    </div>
  </div>

  <div class="indexCol">
    <span>1 / 3</span>
    <span>2 / 3</span>
    <span>3 / 3</span>
  </div>
</div>

<div id="bottomDock" class="specSheet"></div>

<script id="sceneMetaJson" type="application/json">__SCENE_META_JSON__</script>
<script id="sceneB64Data" type="text/plain">__SCENE_B64_DATA__</script>
<script id="refImgUri" type="text/plain">__REF_IMG_URI__</script>

<script>
(function() {
  'use strict';

  // Populate sprocket punch holes & loader slices
  const spCol = document.getElementById('sprocketCol');
  for (let i = 0; i < 14; i++) { const h = document.createElement('div'); h.className = 'sHole'; spCol.appendChild(h); }
  const sliceProg = document.getElementById('sliceProg');
  const sliceCells = [];
  for (let i = 0; i < 20; i++) { const c = document.createElement('div'); c.className = 'sliceCell'; sliceProg.appendChild(c); sliceCells.push(c); }

  const loaderEl = document.getElementById('loader');
  const loaderTitleEl = document.getElementById('loaderTitle');
  const loaderSubEl = document.getElementById('loaderSub');

  function setProgress(pct, msg) {
    const nOn = Math.round((pct / 100) * sliceCells.length);
    sliceCells.forEach((c, idx) => c.classList.toggle('on', idx < nOn));
    if (msg && loaderSubEl) loaderSubEl.textContent = msg;
  }
  function showFatalError(err) {
    console.error(err);
    loaderTitleEl.textContent = 'تعذر تهيئة العرض ثلاثي الأبعاد';
    loaderSubEl.textContent = String(err && err.message ? err.message : err);
  }

  // Pure-JS synchronous RFC-1951 inflateRawSync
  const FIXED_LIT = new Uint8Array(288);
  for (let i = 0; i < 144; i++) FIXED_LIT[i] = 8;
  for (let i = 144; i < 256; i++) FIXED_LIT[i] = 9;
  for (let i = 256; i < 280; i++) FIXED_LIT[i] = 7;
  for (let i = 280; i < 288; i++) FIXED_LIT[i] = 8;
  const FIXED_DIST = new Uint8Array(32); FIXED_DIST.fill(5);
  const LEN_BASE = new Uint16Array([3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258]);
  const LEN_EXTRA = new Uint8Array([0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0]);
  const DIST_BASE = new Uint16Array([1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577]);
  const DIST_EXTRA = new Uint8Array([0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13]);
  const CL_ORDER = new Uint8Array([16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15]);

  function buildHuffTable(lengths, numSyms) {
    let maxBits = 0;
    const blCount = new Int32Array(16);
    for (let i = 0; i < numSyms; i++) { const l = lengths[i]; if (l > 0) { blCount[l]++; if (l > maxBits) maxBits = l; } }
    if (maxBits === 0) return { table: new Int32Array(2), maxBits: 1 };
    const nextCode = new Int32Array(16);
    let code = 0;
    for (let bits = 1; bits <= 15; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
    const size = 1 << maxBits, table = new Int32Array(size);
    for (let sym = 0; sym < numSyms; sym++) {
      const len = lengths[sym]; if (len === 0) continue;
      const c = nextCode[len]++; let rev = 0;
      for (let b = 0; b < len; b++) rev = (rev << 1) | ((c >>> b) & 1);
      const step = 1 << len, entry = (sym << 8) | len;
      for (let idx = rev; idx < size; idx += step) table[idx] = entry;
    }
    return { table, maxBits };
  }
  const FIXED_LIT_TAB = buildHuffTable(FIXED_LIT, 288);
  const FIXED_DIST_TAB = buildHuffTable(FIXED_DIST, 32);

  function inflateRawSync(src, outLen) {
    const dst = new Uint8Array(outLen);
    let sPos = 0, dPos = 0, bitBuf = 0, bitCnt = 0;
    const sLen = src.length;
    function ensureBits(n) { while (bitCnt < n) { bitBuf |= (sPos < sLen ? src[sPos++] : 0) << bitCnt; bitCnt += 8; } }
    function readBits(n) { if (n === 0) return 0; ensureBits(n); const v = bitBuf & ((1 << n) - 1); bitBuf >>>= n; bitCnt -= n; return v; }
    function decodeSym(huff) { ensureBits(huff.maxBits); const e = huff.table[bitBuf & ((1 << huff.maxBits) - 1)]; const l = e & 0xFF; bitBuf >>>= l; bitCnt -= l; return e >>> 8; }

    let bfinal = 0;
    while (!bfinal) {
      bfinal = readBits(1);
      const btype = readBits(2);
      if (btype === 0) {
        bitBuf = 0; bitCnt = 0;
        const len = src[sPos] | (src[sPos + 1] << 8);
        sPos += 4; dst.set(src.subarray(sPos, sPos + len), dPos); sPos += len; dPos += len;
      } else {
        let litTab, distTab;
        if (btype === 1) { litTab = FIXED_LIT_TAB; distTab = FIXED_DIST_TAB; }
        else if (btype === 2) {
          const hlit = readBits(5) + 257, hdist = readBits(5) + 1, hclen = readBits(4) + 4;
          const clLengths = new Uint8Array(19);
          for (let i = 0; i < hclen; i++) clLengths[CL_ORDER[i]] = readBits(3);
          const clTab = buildHuffTable(clLengths, 19);
          const total = hlit + hdist, lengths = new Uint8Array(total);
          let idx = 0;
          while (idx < total) {
            const sym = decodeSym(clTab);
            if (sym < 16) lengths[idx++] = sym;
            else if (sym === 16) { const rep = readBits(2) + 3, prev = lengths[idx - 1]; for (let r = 0; r < rep; r++) lengths[idx++] = prev; }
            else if (sym === 17) idx += readBits(3) + 3;
            else idx += readBits(7) + 11;
          }
          litTab = buildHuffTable(lengths.subarray(0, hlit), hlit);
          distTab = buildHuffTable(lengths.subarray(hlit, total), hdist);
        } else throw new Error('Invalid DEFLATE block');

        const litTable = litTab.table, litMask = (1 << litTab.maxBits) - 1, litMax = litTab.maxBits;
        const distTable = distTab.table, distMask = (1 << distTab.maxBits) - 1, distMax = distTab.maxBits;
        while (true) {
          while (bitCnt < litMax) { bitBuf |= (sPos < sLen ? src[sPos++] : 0) << bitCnt; bitCnt += 8; }
          const lEntry = litTable[bitBuf & litMask], lLen = lEntry & 0xFF;
          bitBuf >>>= lLen; bitCnt -= lLen;
          const sym = lEntry >>> 8;
          if (sym < 256) dst[dPos++] = sym;
          else if (sym === 256) break;
          else {
            const lIdx = sym - 257, extraL = LEN_EXTRA[lIdx];
            while (bitCnt < extraL) { bitBuf |= (sPos < sLen ? src[sPos++] : 0) << bitCnt; bitCnt += 8; }
            const length = LEN_BASE[lIdx] + (bitBuf & ((1 << extraL) - 1));
            bitBuf >>>= extraL; bitCnt -= extraL;
            while (bitCnt < distMax) { bitBuf |= (sPos < sLen ? src[sPos++] : 0) << bitCnt; bitCnt += 8; }
            const dEntry = distTable[bitBuf & distMask], dLen = dEntry & 0xFF;
            bitBuf >>>= dLen; bitCnt -= dLen;
            const dSym = dEntry >>> 8, extraD = DIST_EXTRA[dSym];
            while (bitCnt < extraD) { bitBuf |= (sPos < sLen ? src[sPos++] : 0) << bitCnt; bitCnt += 8; }
            const dist = DIST_BASE[dSym] + (bitBuf & ((1 << extraD) - 1));
            bitBuf >>>= extraD; bitCnt -= extraD;
            let copySrc = dPos - dist;
            for (let k = 0; k < length; k++) dst[dPos++] = dst[copySrc++];
          }
        }
      }
    }
    return dst;
  }

  try {
    const META = JSON.parse(document.getElementById('sceneMetaJson').textContent);
    const canvas = document.getElementById('glCanvas');
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: true, stencil: false, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    if (!gl) { showFatalError('متصفحك لا يدعم WebGL2'); return; }

    function vec3Sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
    function vec3Add(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
    function vec3Scale(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
    function vec3Cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
    function vec3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
    function vec3Norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }
    function vec3Lerp(a, b, t) { return [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t]; }

    function quatFromBasis(right, up, back) {
      const m00 = right[0], m01 = up[0], m02 = back[0], m10 = right[1], m11 = up[1], m12 = back[1], m20 = right[2], m21 = up[2], m22 = back[2];
      const tr = m00 + m11 + m22; let x, y, z, w;
      if (tr > 0) { const S = Math.sqrt(tr + 1.0) * 2; w = 0.25 * S; x = (m21 - m12) / S; y = (m02 - m20) / S; z = (m10 - m01) / S; }
      else if ((m00 > m11) && (m00 > m22)) { const S = Math.sqrt(1.0 + m00 - m11 - m22) * 2; w = (m21 - m12) / S; x = 0.25 * S; y = (m01 + m10) / S; z = (m02 + m20) / S; }
      else if (m11 > m22) { const S = Math.sqrt(1.0 + m11 - m00 - m22) * 2; w = (m02 - m20) / S; x = (m01 + m10) / S; y = 0.25 * S; z = (m12 + m21) / S; }
      else { const S = Math.sqrt(1.0 + m22 - m00 - m11) * 2; w = (m10 - m01) / S; x = (m02 + m20) / S; y = (m12 + m21) / S; z = 0.25 * S; }
      const len = Math.hypot(x, y, z, w) || 1;
      return [x/len, y/len, z/len, w/len];
    }
    function quatSlerp(a, b, t) {
      let bx = b[0], by = b[1], bz = b[2], bw = b[3], cosom = a[0]*bx + a[1]*by + a[2]*bz + a[3]*bw;
      if (cosom < 0.0) { cosom = -cosom; bx = -bx; by = -by; bz = -bz; bw = -bw; }
      let s0, s1;
      if (1.0 - cosom > 1e-5) { const omega = Math.acos(Math.min(1.0, cosom)), sinom = Math.sin(omega); s0 = Math.sin((1.0 - t) * omega) / sinom; s1 = Math.sin(t * omega) / sinom; }
      else { s0 = 1.0 - t; s1 = t; }
      const rx = s0*a[0]+s1*bx, ry = s0*a[1]+s1*by, rz = s0*a[2]+s1*bz, rw = s0*a[3]+s1*bw, l = Math.hypot(rx, ry, rz, rw) || 1;
      return [rx/l, ry/l, rz/l, rw/l];
    }
    function viewMatFromPosQuat(pos, q) {
      const x = q[0], y = q[1], z = q[2], w = q[3], x2 = x+x, y2 = y+y, z2 = z+z;
      const xx = x*x2, xy = x*y2, xz = x*z2, yy = y*y2, yz = y*z2, zz = z*z2, wx = w*x2, wy = w*y2, wz = w*z2;
      const rx = 1-(yy+zz), ry = xy+wz, rz = xz-wy, ux = xy-wz, uy = 1-(xx+zz), uz = yz+wx, bx = xz+wy, by = yz-wx, bz = 1-(xx+yy);
      const out = new Float32Array(16);
      out[0]=rx; out[4]=ry; out[8]=rz;  out[12]=-(rx*pos[0]+ry*pos[1]+rz*pos[2]);
      out[1]=ux; out[5]=uy; out[9]=uz;  out[13]=-(ux*pos[0]+uy*pos[1]+uz*pos[2]);
      out[2]=bx; out[6]=by; out[10]=bz; out[14]=-(bx*pos[0]+by*pos[1]+bz*pos[2]);
      out[15]=1;
      return out;
    }
    function lookAtQuat(eye, target, worldUp) {
      const back = vec3Norm(vec3Sub(eye, target));
      let right = vec3Cross(worldUp, back);
      right = vec3Len(right) < 1e-5 ? [1, 0, 0] : vec3Norm(right);
      return quatFromBasis(right, vec3Norm(vec3Cross(back, right)), back);
    }
    function perspectiveContain(fovYDeg, canvasAspect, imgAspect, near, far, containBlend) {
      const tanHalfY = Math.tan((fovYDeg * Math.PI / 180.0) * 0.5);
      let top = near * tanHalfY, right = top * canvasAspect;
      if (canvasAspect < imgAspect && containBlend > 0.001) {
        const cRight = near * tanHalfY * imgAspect, cTop = cRight / canvasAspect;
        top += (cTop - top) * containBlend; right += (cRight - right) * containBlend;
      }
      const out = new Float32Array(16);
      out[0] = near / right; out[5] = near / top; out[10] = -(far + near) / (far - near); out[11] = -1.0; out[14] = -(2.0 * far * near) / (far - near);
      return { mat: out, focalPxFactor: near / top };
    }
    function mat4Mul(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
        out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
      return out;
    }

    const R = META.R_cam_to_world;
    const HOME_QUAT = quatFromBasis([R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]);
    const HOME_POS  = META.camHomePos.slice();
    const HOME_FOV  = META.fovY;
    const IMG_ASPECT = META.imgWidth / Math.max(1, META.imgHeight);

    const VS_POINTS = `#version 300 es
    precision highp float;
    precision highp int;
    layout(location = 0) in vec3 a_pos;
    layout(location = 1) in vec3 a_color;
    layout(location = 2) in float a_rad;
    layout(location = 3) in vec3 a_normal;
    layout(location = 4) in float a_hall;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform float u_focalPx;
    uniform float u_pointScale;
    uniform float u_dpr;
    uniform float u_density;
    uniform int u_pass;
    uniform int u_shaderMode;
    uniform int u_showHall;
    uniform vec3 u_camHome;
    uniform float u_scanWave;
    out vec3 v_color;
    out float v_alpha;
    vec3 metricPalette(float t) {
      t = clamp(t, 0.0, 1.0);
      vec3 c0 = vec3(0.05, 0.98, 1.00), c1 = vec3(0.10, 0.85, 0.48), c2 = vec3(1.00, 0.82, 0.14), c3 = vec3(1.00, 0.26, 0.42), c4 = vec3(0.45, 0.22, 0.98);
      if (t < 0.25) return mix(c0, c1, t / 0.25);
      if (t < 0.50) return mix(c1, c2, (t - 0.25) / 0.25);
      if (t < 0.75) return mix(c2, c3, (t - 0.50) / 0.25);
      return mix(c3, c4, (t - 0.75) / 0.25);
    }
    void main() {
      if (u_showHall == 0 && a_hall > 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; v_color = vec3(0.0); v_alpha = 0.0; return; }
      if (u_density < 0.999 && fract(float(gl_VertexID) * 0.61803398875) > u_density) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; v_color = vec3(0.0); v_alpha = 0.0; return; }
      vec4 viewPos = u_view * vec4(a_pos, 1.0);
      float dist = -viewPos.z;
      if (dist < 0.08) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; v_color = vec3(0.0); v_alpha = 0.0; return; }
      vec4 adjView = viewPos;
      if (u_pass == 1) adjView.z += min(0.035, dist * 0.008);
      gl_Position = u_proj * adjView;
      float idealPx = (2.0 * a_rad * u_focalPx / dist) * u_pointScale;
      float clampedPx = (u_shaderMode == 5)
        ? clamp(idealPx * 1.18, 2.0 * u_dpr, 10.0 * u_dpr)
        : clamp(idealPx, 1.35 * u_dpr, 22.0 * u_dpr);
      float energy = clamp(idealPx / clampedPx, 0.58, 1.0);
      float luma = dot(a_color, vec3(0.299, 0.587, 0.114));
      vec3 baseCol = a_color;

      if (u_shaderMode == 1) {
        float dHome = length(a_pos - u_camHome);
        float t = clamp(log(max(dHome, 1.0)) / log(60.0), 0.0, 1.0);
        baseCol = metricPalette(t) * (0.38 + 0.85 * luma);
      } else if (u_shaderMode == 2) {
        baseCol = (normalize(a_normal) * 0.5 + 0.5) * (0.42 + 0.82 * luma);
      } else if (u_shaderMode == 3) {
        baseCol = (a_hall > 0.5) ? vec3(0.06, 0.98, 0.65) * (0.42 + 0.85 * luma) : vec3(0.22, 0.78, 1.00) * (0.35 + 0.78 * luma);
      } else if (u_shaderMode == 5) {
        // PHOTOGRAPHIC: measured colour, gentle S-curve + sRGB-ish lift
        vec3 c = clamp(a_color, 0.0, 1.0);
        c = pow(c, vec3(0.94));
        c = clamp((c - 0.5) * 1.12 + 0.5 + 0.015, 0.0, 1.0);
        baseCol = c;
      } else if (u_shaderMode == 4) {
        // Archival Carbon & Olive-Sage Ink on Bone Paper (exact poster print aesthetic!)
        vec3 deepCarbon = vec3(0.10, 0.11, 0.09);
        vec3 oliveMoss  = vec3(0.42, 0.45, 0.32);
        vec3 warmPaper  = vec3(0.84, 0.82, 0.77);
        float inkWeight = clamp(1.12 - 0.85 * luma, 0.12, 1.0);
        baseCol = mix(warmPaper, mix(oliveMoss, deepCarbon, inkWeight), clamp(inkWeight * 1.15, 0.25, 1.0));
      }

      if (u_scanWave > 0.0) {
        float diff = abs(length(a_pos - u_camHome) - u_scanWave);
        float beam = exp(-diff * diff * 1.35);
        vec3 pulseCol = (u_shaderMode == 4) ? vec3(0.28, 0.34, 0.18) : vec3(0.25, 0.98, 1.0);
        baseCol = mix(baseCol, pulseCol, beam * 0.88);
        clampedPx *= (1.0 + 0.35 * beam);
      }
      if (u_pass == 0) {
        gl_PointSize = clampedPx;
        v_color = (u_shaderMode == 4 || u_shaderMode == 5) ? baseCol : (baseCol * energy);
        v_alpha = 1.0;
      } else {
        gl_PointSize = clampedPx * 2.15;
        v_color = baseCol;
        v_alpha = energy;
      }
    }`;

    const FS_POINTS = `#version 300 es
    precision highp float;
    precision highp int;
    in vec3 v_color;
    in float v_alpha;
    uniform int u_pass;
    uniform int u_shaderMode;
    uniform float u_glow;
    out vec4 outColor;
    void main() {
      vec2 uv = gl_PointCoord * 2.0 - 1.0;
      float r2 = dot(uv, uv);
      if (r2 > 1.0) discard;
      if (u_pass == 0) {
        if (u_shaderMode == 5) {
          if (r2 > 1.0) discard;
          float a = smoothstep(1.0, 0.42, r2);
          outColor = vec4(v_color, a);
          return;
        }
        if (r2 > 0.72) discard;
        if (u_shaderMode == 4) {
          outColor = vec4(v_color, 1.0);
        } else {
          outColor = vec4(v_color * (0.86 + 0.22 * exp(-1.15 * r2)), 1.0);
        }
      } else {
        float a = exp(-3.4 * r2) * (1.0 - smoothstep(0.55, 1.0, r2)) * u_glow * 0.26 * v_alpha;
        if (a < 0.004) discard;
        outColor = vec4(v_color * a, a);
      }
    }`;

    const VS_GRID = `#version 300 es
    precision highp float;
    precision highp int;
    layout(location = 0) in vec3 a_pos;
    layout(location = 1) in float a_alpha;
    uniform mat4 u_mvp;
    out float v_a;
    void main() { gl_Position = u_mvp * vec4(a_pos, 1.0); v_a = a_alpha; }`;

    const FS_GRID = `#version 300 es
    precision highp float;
    precision highp int;
    in float v_a;
    uniform int u_shaderMode;
    out vec4 outColor;
    void main() {
      vec3 gCol = (u_shaderMode == 4) ? vec3(0.24, 0.26, 0.19) : vec3(0.16, 0.82, 0.96);
      outColor = vec4(gCol, v_a);
    }`;

    function compileProgram(vsSrc, fsSrc) {
      const vs = gl.createShader(gl.VERTEX_SHADER); gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
      if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) throw new Error('VS: ' + gl.getShaderInfoLog(vs));
      const fs = gl.createShader(gl.FRAGMENT_SHADER); gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
      if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) throw new Error('FS: ' + gl.getShaderInfoLog(fs));
      const prog = gl.createProgram(); gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('LINK: ' + gl.getProgramInfoLog(prog));
      return prog;
    }

    const ptProg = compileProgram(VS_POINTS, FS_POINTS);
    const ptLoc = {
      u_view: gl.getUniformLocation(ptProg, 'u_view'),
      u_proj: gl.getUniformLocation(ptProg, 'u_proj'),
      u_focalPx: gl.getUniformLocation(ptProg, 'u_focalPx'),
      u_pointScale: gl.getUniformLocation(ptProg, 'u_pointScale'),
      u_dpr: gl.getUniformLocation(ptProg, 'u_dpr'),
      u_density: gl.getUniformLocation(ptProg, 'u_density'),
      u_pass: gl.getUniformLocation(ptProg, 'u_pass'),
      u_shaderMode: gl.getUniformLocation(ptProg, 'u_shaderMode'),
      u_showHall: gl.getUniformLocation(ptProg, 'u_showHall'),
      u_camHome: gl.getUniformLocation(ptProg, 'u_camHome'),
      u_scanWave: gl.getUniformLocation(ptProg, 'u_scanWave'),
      u_glow: gl.getUniformLocation(ptProg, 'u_glow'),
    };
    const gridProg = compileProgram(VS_GRID, FS_GRID);
    const gridMvpLoc = gl.getUniformLocation(gridProg, 'u_mvp');
    const gridModeLoc = gl.getUniformLocation(gridProg, 'u_shaderMode');

    const gridVao = gl.createVertexArray();
    let gridVertCount = 0;
    {
      const verts = [];
      for (let z = 24; z >= -64; z -= 1) { const major = (z % 5 === 0) ? 0.34 : 0.12; verts.push(-28, 0.0, z, major * 0.55, 28, 0.0, z, major * 0.55); }
      for (let x = -28; x <= 28; x += 1) { const major = (x % 5 === 0) ? 0.34 : 0.12; verts.push(x, 0.0, 24, major * 0.55, x, 0.0, -64, major * 0.55); }
      gridVertCount = verts.length / 4;
      gl.bindVertexArray(gridVao);
      const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
      gl.bindVertexArray(null);
    }

    let ptVao = null, particleCount = 0, cpuPos = null, cpuCol = null, cpuNrm = null, cpuHall = null;

    function buildPointCloudStaged(onDone) {
      setProgress(35, 'DECODING DEFLATE STREAM // RFC-1951...');
      setTimeout(() => {
        try {
          const b64 = document.getElementById('sceneB64Data').textContent.trim();
          const binStr = atob(b64);
          const compBytes = new Uint8Array(binStr.length);
          for (let i = 0; i < binStr.length; i++) compBytes[i] = binStr.charCodeAt(i);
          const rawBytes = inflateRawSync(compBytes, META.rawBytes);
          setProgress(80, 'UPLOADING METRIC VERTEX BUFFERS TO GPU...');
          setTimeout(() => {
            try {
              const N = META.count;
              particleCount = N;
              let off = 0;
              const dxLo = rawBytes.subarray(off, off + N); off += N;
              const dxHi = rawBytes.subarray(off, off + N); off += N;
              const dyLo = rawBytes.subarray(off, off + N); off += N;
              const dyHi = rawBytes.subarray(off, off + N); off += N;
              const dzLo = rawBytes.subarray(off, off + N); off += N;
              const dzHi = rawBytes.subarray(off, off + N); off += N;
              const rArr = rawBytes.subarray(off, off + N); off += N;
              const gArr = rawBytes.subarray(off, off + N); off += N;
              const bArr = rawBytes.subarray(off, off + N); off += N;
              const rfArr = rawBytes.subarray(off, off + N); off += N;
              const onxArr = new Int8Array(rawBytes.buffer, rawBytes.byteOffset + off, N); off += N;
              const onyArr = new Int8Array(rawBytes.buffer, rawBytes.byteOffset + off, N); off += N;

              cpuPos = new Float32Array(N * 3); cpuCol = new Uint8Array(N * 3); cpuNrm = new Int8Array(N * 3); cpuHall = new Uint8Array(N);
              const radWorld = new Float32Array(N);
              const pMinX = META.pMin[0], pMinY = META.pMin[1], pMinZ = META.pMin[2];
              const scaleX = META.pSpan[0] / 65535.0, scaleY = META.pSpan[1] / 65535.0, scaleZ = META.pSpan[2] / 65535.0;
              const rLogMin = META.rLogMin, rLogStep = (META.rLogMax - META.rLogMin) / 127.0;
              const radLut = new Float32Array(128);
              for (let k = 0; k < 128; k++) radLut[k] = Math.exp(rLogMin + k * rLogStep);

              let qx = 0, qy = 0, qz = 0;
              for (let i = 0; i < N; i++) {
                const dx = dxLo[i] | (dxHi[i] << 8), dy = dyLo[i] | (dyHi[i] << 8), dz = dzLo[i] | (dzHi[i] << 8);
                if (i === 0) { qx = dx; qy = dy; qz = dz; }
                else { qx = (qx + dx) & 0xFFFF; qy = (qy + dy) & 0xFFFF; qz = (qz + dz) & 0xFFFF; }
                const i3 = i * 3;
                cpuPos[i3] = pMinX + qx * scaleX; cpuPos[i3+1] = pMinY + qy * scaleY; cpuPos[i3+2] = pMinZ + qz * scaleZ;
                cpuCol[i3] = rArr[i]; cpuCol[i3+1] = gArr[i]; cpuCol[i3+2] = bArr[i];
                const rf = rfArr[i]; radWorld[i] = radLut[rf & 0x7F]; cpuHall[i] = (rf >>> 7) & 1;

                let nx = onxArr[i] / 127.0, ny = onyArr[i] / 127.0, nz = 1.0 - Math.abs(nx) - Math.abs(ny);
                if (nz < 0.0) { const ox = nx, oy = ny; nx = (1.0 - Math.abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0); ny = (1.0 - Math.abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0); }
                const nl = Math.hypot(nx, ny, nz) || 1.0;
                cpuNrm[i3] = Math.round((nx / nl) * 127); cpuNrm[i3+1] = Math.round((ny / nl) * 127); cpuNrm[i3+2] = Math.round((nz / nl) * 127);
              }

              ptVao = gl.createVertexArray(); gl.bindVertexArray(ptVao);
              const posBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.bufferData(gl.ARRAY_BUFFER, cpuPos, gl.STATIC_DRAW);
              gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
              const colBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, colBuf); gl.bufferData(gl.ARRAY_BUFFER, cpuCol, gl.STATIC_DRAW);
              gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
              const radBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, radBuf); gl.bufferData(gl.ARRAY_BUFFER, radWorld, gl.STATIC_DRAW);
              gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);
              const nrmBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf); gl.bufferData(gl.ARRAY_BUFFER, cpuNrm, gl.STATIC_DRAW);
              gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.BYTE, true, 0, 0);
              const hallBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, hallBuf); gl.bufferData(gl.ARRAY_BUFFER, cpuHall, gl.STATIC_DRAW);
              gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 1, gl.UNSIGNED_BYTE, false, 0, 0);
              gl.bindVertexArray(null);
              setProgress(100, 'SYSTEM ONLINE // READY');
              onDone();
            } catch (e2) { showFatalError(e2); }
          }, 10);
        } catch (e1) { showFatalError(e1); }
      }, 10);
    }

    const state = {
      mode: 'orbit', camPos: HOME_POS.slice(), camQuat: HOME_QUAT.slice(), fovY: HOME_FOV, containBlend: 1.0,
      orbitTarget: META.sceneCenter ? META.sceneCenter.slice() : [0, 1.5, -6], orbitDist: Math.max(4.0, (META.sceneSpan || 10) * 0.45),
      orbitYaw: 0.0, orbitPitch: -0.18, flyYaw: 0.0, flyPitch: -0.14, tween: null, autoTour: false, tourTime: 0.0,
      pointScale: 1.00, glow: 0.42, density: 1.00,
      shaderMode: (META.proInfo && META.proInfo.surface === 'mesh') ? 5 : 0,
      showHall: 1, showGrid: false, laserHover: true, scanWave: -1.0, compareActive: false,
      activeAspect: IMG_ASPECT
    };

    const PRESETS = {};
    const dockEl = document.getElementById('bottomDock');
    const cams = (META.cameras && META.cameras.length)
      ? META.cameras
      : [{ pos: HOME_POS, R: META.R_cam_to_world, target: [0, 1.5, -9], fovY: HOME_FOV, aspect: IMG_ASPECT }];
    cams.forEach((c, idx) => {
      const key = 'cam_' + idx, Rc = c.R;
      const q = (Rc && Rc.length === 3)
        ? quatFromBasis([Rc[0][0], Rc[1][0], Rc[2][0]], [Rc[0][1], Rc[1][1], Rc[2][1]], [Rc[0][2], Rc[1][2], Rc[2][2]])
        : lookAtQuat(c.pos, c.target, [0, 1, 0]);
      PRESETS[key] = { pos: c.pos.slice(), quat: q, target: c.target.slice(), fovY: c.fovY, contain: 1.0, aspect: c.aspect || IMG_ASPECT };
      const btn = document.createElement('button');
      btn.className = 'camChip' + (idx === 0 ? ' active' : '');
      btn.dataset.preset = key;
      btn.textContent = c.label ? `[0${idx + 1}] ${c.label}` : (cams.length === 1 ? '✦ المنظور الأصلي 1:1' : `[0${idx + 1}] زاوية ${idx + 1}`);
      dockEl.appendChild(btn);
    });

    const sc = META.sceneCenter || [0, 1.5, -8], sp = META.sceneSpan || 12.0;
    PRESETS['walk'] = { pos: [sc[0] * 0.45, Math.max(1.5, HOME_POS[1] * 0.55), sc[2] * 0.45], target: [sc[0], sc[1], sc[2] * 1.25], fovY: 75.0, contain: 0.0, aspect: IMG_ASPECT };
    PRESETS['back180'] = { pos: [sc[0] * 0.65, Math.max(1.8, HOME_POS[1] * 0.65), sc[2] * 0.65], target: HOME_POS.slice(), fovY: 76.0, contain: 0.0, aspect: IMG_ASPECT };
    PRESETS['drone'] = { pos: [sc[0] - sp * 0.25, Math.max(8.0, sp * 0.68), HOME_POS[2] + sp * 0.18], target: sc.slice(), fovY: 72.0, contain: 0.0, aspect: IMG_ASPECT };

    [['walk', 'استكشاف المكان'], ['back180', 'استدارة 180°'], ['drone', 'مسح علوي 360°']].forEach(([k, label]) => {
      const b = document.createElement('button'); b.className = 'camChip'; b.dataset.preset = k; b.textContent = label; dockEl.appendChild(b);
    });
    const tourBtn = document.createElement('button'); tourBtn.className = 'camChip'; tourBtn.id = 'autoTourBtn'; tourBtn.textContent = '◉ جولة سينمائية'; dockEl.appendChild(tourBtn);

    function syncOrbitFromPose(pos, target) {
      const offset = vec3Sub(pos, target), dist = Math.max(0.35, vec3Len(offset));
      state.orbitTarget = target.slice(); state.orbitDist = dist;
      state.orbitPitch = Math.asin(Math.max(-0.98, Math.min(0.98, -offset[1] / dist)));
      state.orbitYaw = Math.atan2(offset[0], offset[2]);
    }
    function syncFlyFromQuat(q) {
      const vm = viewMatFromPosQuat([0,0,0], q);
      state.flyPitch = Math.asin(Math.max(-0.98, Math.min(0.98, -vm[6])));
      state.flyYaw = Math.atan2(vm[2], vm[10]);
    }
    function applyOrbitToPose() {
      const cp = Math.cos(-state.orbitPitch), spn = Math.sin(-state.orbitPitch), cy = Math.cos(state.orbitYaw), sy = Math.sin(state.orbitYaw);
      state.camPos = [state.orbitTarget[0] + state.orbitDist * cp * sy, state.orbitTarget[1] + state.orbitDist * spn, state.orbitTarget[2] + state.orbitDist * cp * cy];
      state.camQuat = lookAtQuat(state.camPos, state.orbitTarget, [0, 1, 0]);
    }
    function applyFlyToQuat() {
      const cy = Math.cos(state.flyYaw), sy = Math.sin(state.flyYaw), cp = Math.cos(state.flyPitch), spn = Math.sin(state.flyPitch);
      state.camQuat = lookAtQuat(state.camPos, vec3Add(state.camPos, [-sy * cp, spn, -cy * cp]), [0, 1, 0]);
    }

    const compareLayer = document.getElementById('compareLayer'), compareImg = document.getElementById('compareImg');
    const compareClip = document.getElementById('compareClip'), compareWrap = document.getElementById('compareSliderWrap');
    const refUri = document.getElementById('refImgUri').textContent.trim();
    if (refUri) compareImg.src = refUri;
    else document.getElementById('compareToggleBtn').style.display = 'none';

    function updateCompareBoxLayout() {
      const vw = window.innerWidth, vh = window.innerHeight;
      let boxW, boxH;
      if (vw / vh >= IMG_ASPECT) { boxH = vh; boxW = vh * IMG_ASPECT; } else { boxW = vw; boxH = vw / IMG_ASPECT; }
      compareLayer.style.width = boxW + 'px'; compareLayer.style.height = boxH + 'px';
      compareLayer.style.left = ((vw - boxW) * 0.5) + 'px'; compareLayer.style.top = ((vh - boxH) * 0.5) + 'px';
      compareImg.style.width = boxW + 'px'; compareImg.style.height = boxH + 'px';
    }
    function setCompareMode(on) {
      if (!refUri) return;
      state.compareActive = on;
      document.getElementById('compareToggleBtn').classList.toggle('active', on);
      if (on) { flyToPreset('cam_0', 0.45); updateCompareBoxLayout(); compareLayer.style.display = 'block'; compareWrap.style.display = 'flex'; }
      else { compareLayer.style.display = 'none'; compareWrap.style.display = 'none'; }
    }

    function flyToPreset(key, duration = 1.05) {
      const p = PRESETS[key]; if (!p) return;
      state.autoTour = false; tourBtn.classList.remove('active');
      if (key !== 'cam_0' && state.compareActive) setCompareMode(false);
      state.activeAspect = p.aspect || IMG_ASPECT;
      const endQuat = p.quat ? p.quat.slice() : lookAtQuat(p.pos, p.target, [0, 1, 0]);
      state.tween = { t: 0, dur: duration, p0: state.camPos.slice(), p1: p.pos.slice(), q0: state.camQuat.slice(), q1: endQuat, f0: state.fovY, f1: p.fovY, c0: state.containBlend, c1: p.contain, endTarget: p.target.slice(), presetKey: key };
      document.querySelectorAll('.camChip[data-preset]').forEach(b => b.classList.toggle('active', b.dataset.preset === key));
    }
    function clearPresetHighlight() { document.querySelectorAll('.camChip[data-preset]').forEach(b => b.classList.remove('active')); if (state.compareActive) setCompareMode(false); }
    function ensureFreeOrientation() {
      if (state.containBlend > 0.5) {
        const vm = viewMatFromPosQuat(state.camPos, state.camQuat);
        syncOrbitFromPose(state.camPos, vec3Add(state.camPos, vec3Scale([-vm[2], -vm[6], -vm[10]], Math.max(5.0, sp * 0.35))));
        syncFlyFromQuat(state.camQuat);
      }
      state.containBlend = 0.0;
    }

    let isDragging = false, dragButton = 0, lastX = 0, lastY = 0;
    const keys = {};
    let lastProjection = null, lastView = null;

    function pickParticleAtScreen(clientX, clientY, stride = 6) {
      if (!cpuPos || !lastProjection || !lastView) return null;
      const rect = canvas.getBoundingClientRect();
      const ndcX = ((clientX - rect.left) / rect.width) * 2.0 - 1.0, ndcY = 1.0 - ((clientY - rect.top) / rect.height) * 2.0;
      const mvp = mat4Mul(lastProjection, lastView), maxRadX = 18.0 / rect.width, maxRadY = 18.0 / rect.height;
      let bestIdx = -1, bestScore = 1e9;
      for (let i = 0; i < particleCount; i += stride) {
        if (!state.showHall && cpuHall[i]) continue;
        const i3 = i * 3, x = cpuPos[i3], y = cpuPos[i3+1], z = cpuPos[i3+2];
        const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
        if (cw <= 0.15) continue;
        const invW = 1.0 / cw;
        const dx = ((mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12]) * invW - ndcX) / maxRadX;
        const dy = ((mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13]) * invW - ndcY) / maxRadY;
        const d2 = dx*dx + dy*dy;
        if (d2 < 1.0 && cw + d2 * 0.65 < bestScore) { bestScore = cw + d2 * 0.65; bestIdx = i; }
      }
      if (bestIdx < 0) return null;
      const b3 = bestIdx * 3, p = [cpuPos[b3], cpuPos[b3+1], cpuPos[b3+2]];
      return { pos: p, dist: vec3Len(vec3Sub(p, state.camPos)), hall: cpuHall[bestIdx] };
    }

    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('mousedown', e => { isDragging = true; dragButton = e.button; lastX = e.clientX; lastY = e.clientY; state.tween = null; state.autoTour = false; tourBtn.classList.remove('active'); ensureFreeOrientation(); clearPresetHighlight(); });
    window.addEventListener('mousemove', e => {
      if (isDragging) {
        const dx = e.clientX - lastX, dy = e.clientY - lastY; lastX = e.clientX; lastY = e.clientY;
        if (state.mode === 'orbit') {
          if (dragButton === 0 && !e.shiftKey) { state.orbitYaw -= dx * 0.0052; state.orbitPitch = Math.max(-1.46, Math.min(1.42, state.orbitPitch - dy * 0.0052)); applyOrbitToPose(); }
          else { const vm = viewMatFromPosQuat(state.camPos, state.camQuat), panS = state.orbitDist * 0.0016; state.orbitTarget = vec3Add(state.orbitTarget, vec3Add(vec3Scale([vm[0], vm[4], vm[8]], -dx * panS), vec3Scale([vm[1], vm[5], vm[9]], dy * panS))); applyOrbitToPose(); }
        } else { state.flyYaw -= dx * 0.0042; state.flyPitch = Math.max(-1.48, Math.min(1.48, state.flyPitch - dy * 0.0042)); applyFlyToQuat(); }
        return;
      }
      const tip = document.getElementById('laserTooltip');
      if (state.laserHover && !state.compareActive && ptVao) {
        const hit = pickParticleAtScreen(e.clientX, e.clientY, 8);
        if (hit) { tip.style.display = 'block'; tip.style.left = e.clientX + 'px'; tip.style.top = e.clientY + 'px'; tip.textContent = `DIST: ${hit.dist.toFixed(2)}m // ELEV: ${hit.pos[1].toFixed(2)}m`; }
        else tip.style.display = 'none';
      } else tip.style.display = 'none';
    });
    window.addEventListener('mouseup', () => { isDragging = false; });
    canvas.addEventListener('wheel', e => {
      e.preventDefault(); state.tween = null; state.autoTour = false; tourBtn.classList.remove('active'); ensureFreeOrientation(); clearPresetHighlight();
      const delta = Math.sign(e.deltaY);
      if (state.mode === 'orbit') { state.orbitDist = Math.max(0.35, Math.min(85.0, state.orbitDist * (1.0 + delta * 0.11))); applyOrbitToPose(); }
      else { const vm = viewMatFromPosQuat(state.camPos, state.camQuat); state.camPos = vec3Add(state.camPos, vec3Scale([-vm[2], -vm[6], -vm[10]], -delta * 1.1)); }
    }, { passive: false });

    canvas.addEventListener('dblclick', e => {
      const hit = pickParticleAtScreen(e.clientX, e.clientY, 2); if (!hit) return;
      const ping = document.getElementById('focusPing'); ping.style.left = e.clientX + 'px'; ping.style.top = e.clientY + 'px'; ping.style.display = 'block'; ping.style.animation = 'none'; void ping.offsetWidth; ping.style.animation = 'pingAnim 0.65s ease-out forwards'; setTimeout(() => { ping.style.display = 'none'; }, 660);
      ensureFreeOrientation(); clearPresetHighlight();
      const dir = vec3Norm(vec3Sub(state.camPos, hit.pos)), newPos = vec3Add(hit.pos, vec3Scale(dir, Math.max(1.4, Math.min(12.0, hit.dist * 0.52))));
      state.tween = { t: 0, dur: 0.85, p0: state.camPos.slice(), p1: newPos, q0: state.camQuat.slice(), q1: lookAtQuat(newPos, hit.pos, [0, 1, 0]), f0: state.fovY, f1: Math.min(state.fovY, 76.0), c0: state.containBlend, c1: 0.0, endTarget: hit.pos.slice() };
    });

    window.addEventListener('keydown', e => { keys[e.code] = true; if (e.code === 'KeyR') flyToPreset('cam_0'); if (e.code === 'KeyH') document.getElementById('sidePanel').classList.toggle('collapsed'); });
    window.addEventListener('keyup', e => { keys[e.code] = false; });

    document.getElementById('hallToggleBtn').addEventListener('click', e => {
      state.showHall = state.showHall ? 0 : 1;
      e.currentTarget.classList.toggle('oliveActive', state.showHall === 1);
      e.currentTarget.textContent = state.showHall ? '✦ ملء الفراغات والمحيط: مفعّل' : '○ المسح الأصلي فقط (بدون ملء)';
    });
    document.getElementById('modeOrbitBtn').addEventListener('click', () => { state.mode = 'orbit'; document.getElementById('modeOrbitBtn').classList.add('active'); document.getElementById('modeFlyBtn').classList.remove('active'); });
    document.getElementById('modeFlyBtn').addEventListener('click', () => { state.mode = 'fly'; syncFlyFromQuat(state.camQuat); document.getElementById('modeFlyBtn').classList.add('active'); document.getElementById('modeOrbitBtn').classList.remove('active'); });
    document.getElementById('toggleHudBtn').addEventListener('click', () => document.getElementById('sidePanel').classList.toggle('collapsed'));
    if (window.innerWidth <= 780) document.getElementById('sidePanel').classList.add('collapsed');
    document.querySelectorAll('[data-shader]').forEach(btn => {
      btn.classList.toggle('active', parseInt(btn.dataset.shader, 10) === state.shaderMode);
    });
    document.querySelectorAll('[data-shader]').forEach(btn => btn.addEventListener('click', () => {
      state.shaderMode = parseInt(btn.dataset.shader, 10);
      document.body.classList.toggle('paper-viewport', state.shaderMode === 4);
      document.querySelectorAll('[data-shader]').forEach(b => b.classList.toggle('active', b === btn));
    }));
    document.getElementById('pulseScanBtn').addEventListener('click', () => { state.scanWave = 0.2; });
    document.getElementById('ptSizeSlider').addEventListener('input', e => { state.pointScale = parseFloat(e.target.value); document.getElementById('ptSizeLbl').textContent = state.pointScale.toFixed(2) + '×'; });
    document.getElementById('glowSlider').addEventListener('input', e => { state.glow = parseFloat(e.target.value); document.getElementById('glowLbl').textContent = state.glow.toFixed(2); });
    document.getElementById('densSlider').addEventListener('input', e => { state.density = parseFloat(e.target.value); document.getElementById('densLbl').textContent = Math.round(state.density * 100) + '%'; });
    const fovSlider = document.getElementById('fovSlider');
    fovSlider.value = Math.round(HOME_FOV); document.getElementById('fovLbl').textContent = Math.round(HOME_FOV) + '°';
    fovSlider.addEventListener('input', e => { state.fovY = parseFloat(e.target.value); state.tween = null; if (state.compareActive) setCompareMode(false); document.getElementById('fovLbl').textContent = Math.round(state.fovY) + '°'; });
    document.getElementById('gridToggleBtn').addEventListener('click', e => { state.showGrid = !state.showGrid; e.currentTarget.classList.toggle('active', state.showGrid); });
    document.getElementById('laserHoverBtn').addEventListener('click', e => { state.laserHover = !state.laserHover; e.currentTarget.classList.toggle('active', state.laserHover); });
    document.querySelectorAll('.camChip[data-preset]').forEach(btn => btn.addEventListener('click', () => flyToPreset(btn.dataset.preset)));
    tourBtn.addEventListener('click', () => { state.autoTour = !state.autoTour; tourBtn.classList.toggle('active', state.autoTour); if (state.autoTour) { state.tween = null; state.containBlend = 0.0; clearPresetHighlight(); } });
    document.getElementById('compareToggleBtn').addEventListener('click', () => setCompareMode(!state.compareActive));
    document.getElementById('closeCompareBtn').addEventListener('click', () => setCompareMode(false));
    document.getElementById('compareSlider').addEventListener('input', e => { compareClip.style.width = e.target.value + '%'; });

    document.getElementById('downloadPlyBtn').addEventListener('click', () => {
      if (!cpuPos) return;
      const N = particleCount;
      const enc = new TextEncoder().encode(`ply\nformat binary_little_endian 1.0\nelement vertex ${N}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`);
      const body = new ArrayBuffer(N * 15), dv = new DataView(body);
      let p = 0;
      for (let i = 0; i < N; i++) { const i3 = i * 3; dv.setFloat32(p, cpuPos[i3], true); p += 4; dv.setFloat32(p, cpuPos[i3+1], true); p += 4; dv.setFloat32(p, cpuPos[i3+2], true); p += 4; dv.setUint8(p++, cpuCol[i3]); dv.setUint8(p++, cpuCol[i3+1]); dv.setUint8(p++, cpuCol[i3+2]); }
      const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([enc, body], { type: 'application/octet-stream' })); a.download = 'lidar_particle_scan_3d.ply'; a.click();
    });

    let dpr = 1;
    function resize() { dpr = Math.min(window.devicePixelRatio || 1, 2.0); canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr)); canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr)); if (state.compareActive) updateCompareBoxLayout(); }
    window.addEventListener('resize', resize); resize();

    let lastTime = performance.now(), fpsAcc = 0, fpsFrames = 0;
    function render(now) {
      requestAnimationFrame(render);
      const dt = Math.min(0.05, (now - lastTime) * 0.001); lastTime = now;
      fpsAcc += dt; fpsFrames++;
      if (fpsAcc >= 0.45) { document.getElementById('fpsVal').textContent = Math.round(fpsFrames / fpsAcc); fpsAcc = 0; fpsFrames = 0; }
      if (!ptVao) return;

      if (state.tween) {
        const tw = state.tween; tw.t = Math.min(1.0, tw.t + dt / Math.max(0.01, tw.dur));
        const s = tw.t < 0.5 ? 4*tw.t*tw.t*tw.t : 1 - Math.pow(-2*tw.t + 2, 3) / 2;
        state.camPos = vec3Lerp(tw.p0, tw.p1, s); state.camQuat = quatSlerp(tw.q0, tw.q1, s);
        state.fovY = tw.f0 + (tw.f1 - tw.f0) * s; state.containBlend = tw.c0 + (tw.c1 - tw.c0) * s;
        fovSlider.value = Math.round(state.fovY); document.getElementById('fovLbl').textContent = Math.round(state.fovY) + '°';
        if (tw.t >= 1.0) { if (!tw.presetKey || !tw.presetKey.startsWith('cam_')) { syncOrbitFromPose(state.camPos, tw.endTarget); syncFlyFromQuat(state.camQuat); } state.tween = null; }
      }
      if (state.autoTour) {
        state.tourTime += dt * 0.35;
        const r = Math.max(3.5, sp * 0.36);
        state.camPos = [sc[0] + r * Math.sin(state.tourTime), Math.max(1.8, sc[1] + r * 0.32 * (1.0 - Math.cos(state.tourTime * 0.6))), sc[2] + r * Math.cos(state.tourTime)];
        state.camQuat = lookAtQuat(state.camPos, sc, [0, 1, 0]);
        state.fovY = 74.0;
      }

      const moveFwd = (keys['KeyW'] || keys['ArrowUp'] ? 1 : 0) - (keys['KeyS'] || keys['ArrowDown'] ? 1 : 0);
      const moveStr = (keys['KeyD'] || keys['ArrowRight'] ? 1 : 0) - (keys['KeyA'] || keys['ArrowLeft'] ? 1 : 0);
      const moveUp  = (keys['KeyE'] || keys['Space'] ? 1 : 0) - (keys['KeyQ'] || keys['KeyC'] ? 1 : 0);
      if (Math.abs(moveFwd) > 0.01 || Math.abs(moveStr) > 0.01 || Math.abs(moveUp) > 0.01) {
        ensureFreeOrientation(); clearPresetHighlight(); state.tween = null;
        const speed = (keys['ShiftLeft'] || keys['ShiftRight'] ? 10.0 : 4.4) * dt;
        const vm = viewMatFromPosQuat(state.camPos, state.camQuat);
        const delta = vec3Add(vec3Add(vec3Scale([-vm[2], -vm[6], -vm[10]], moveFwd * speed), vec3Scale([vm[0], vm[4], vm[8]], moveStr * speed)), [0, moveUp * speed, 0]);
        state.camPos = vec3Add(state.camPos, delta);
        if (state.mode === 'orbit') state.orbitTarget = vec3Add(state.orbitTarget, delta);
      }

      if (state.scanWave >= 0.0) { state.scanWave += dt * 19.0; if (state.scanWave > 74.0) state.scanWave = -1.0; }
      document.getElementById('posX').textContent = state.camPos[0].toFixed(1);
      document.getElementById('posY').textContent = state.camPos[1].toFixed(1);
      document.getElementById('posZ').textContent = state.camPos[2].toFixed(1);
      document.getElementById('fovReadout').textContent = Math.round(state.fovY) + '°';

      const W = canvas.width, H = canvas.height;
      gl.viewport(0, 0, W, H);
      if (state.shaderMode === 4) gl.clearColor(0.898, 0.886, 0.843, 1.0);
      else if (state.shaderMode === 5) gl.clearColor(0.035, 0.038, 0.045, 1.0);
      else gl.clearColor(0.0, 0.0, 0.0, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const viewMat = viewMatFromPosQuat(state.camPos, state.camQuat);
      const sceneSpanM = Math.max(1.0, META.sceneSpan || 10.0);
      const NEAR_PLANE = Math.max(0.04, sceneSpanM * 0.0016);
      const FAR_PLANE  = Math.max(220.0, sceneSpanM * 9.0);
      const projInfo = perspectiveContain(state.fovY, W / H, state.activeAspect, NEAR_PLANE, FAR_PLANE, state.containBlend);
      const projMat = projInfo.mat, focalPx = projInfo.focalPxFactor * (H * 0.5);
      lastView = viewMat; lastProjection = projMat;

      if (state.showGrid) {
        gl.useProgram(gridProg); gl.enable(gl.DEPTH_TEST); gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniformMatrix4fv(gridMvpLoc, false, mat4Mul(projMat, viewMat));
        gl.uniform1i(gridModeLoc, state.shaderMode);
        gl.bindVertexArray(gridVao); gl.drawArrays(gl.LINES, 0, gridVertCount);
      }

      gl.useProgram(ptProg); gl.bindVertexArray(ptVao);
      gl.uniformMatrix4fv(ptLoc.u_view, false, viewMat); gl.uniformMatrix4fv(ptLoc.u_proj, false, projMat);
      gl.uniform1f(ptLoc.u_focalPx, focalPx); gl.uniform1f(ptLoc.u_pointScale, state.pointScale);
      gl.uniform1f(ptLoc.u_dpr, dpr); gl.uniform1f(ptLoc.u_density, state.density);
      gl.uniform1i(ptLoc.u_shaderMode, state.shaderMode); gl.uniform1i(ptLoc.u_showHall, state.showHall);
      gl.uniform3fv(ptLoc.u_camHome, HOME_POS); gl.uniform1f(ptLoc.u_scanWave, state.scanWave); gl.uniform1f(ptLoc.u_glow, state.glow);

      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
      if (state.shaderMode === 5) {
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      } else {
        gl.disable(gl.BLEND);
      }
      gl.uniform1i(ptLoc.u_pass, 0); gl.drawArrays(gl.POINTS, 0, particleCount);

      if (state.glow > 0.01 && state.shaderMode !== 4 && state.shaderMode !== 5) {
        gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
        gl.uniform1i(ptLoc.u_pass, 1); gl.drawArrays(gl.POINTS, 0, particleCount);
        gl.disable(gl.BLEND); gl.depthMask(true);
      }
      gl.bindVertexArray(null);
    }

    buildPointCloudStaged(() => {
      document.getElementById('brandStats').textContent = `NODES: ${particleCount.toLocaleString()} // VIEWS: ${cams.length} // STATE: ONLINE`;
      loaderEl.style.opacity = '0'; setTimeout(() => { loaderEl.style.display = 'none'; }, 280);
      requestAnimationFrame(render);
    });
  } catch (err) { showFatalError(err); }
})();
</script>
</body>
</html>
"""
