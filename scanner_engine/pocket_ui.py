#!/usr/bin/env python3
"""
scanner_engine/pocket_ui.py
---------------------------
The "LIDAR POCKET" field application: a self-contained, installable mobile PWA
that opens the phone's rear camera, guides the operator through a stabilised
multi-frame capture of the place in front of them, streams the keyframes to the
local scanner service, and drops the operator straight into the finished
interactive 3D LiDAR world.

Aesthetic: same Archival Perforated Spec-Sheet / dot-matrix telemetry language
as the studio and the 3D viewer, re-cut for a one-handed portrait screen.
"""

from __future__ import annotations

POCKET_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<meta name="theme-color" content="#1a1b17" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="LIDAR POCKET" />
<meta name="mobile-web-app-capable" content="yes" />
<link rel="manifest" href="/scan/manifest.webmanifest" />
<link rel="apple-touch-icon" href="/scan/icon.svg" />
<title>LIDAR POCKET // مسح مباشر بالهاتف</title>
<style>
  :root {
    --paper: #e6e3d8;
    --paper-hi: #f2f0e7;
    --ink: #16170f;
    --ink-2: #22241c;
    --olive: #6d7355;
    --olive-hi: #9aa184;
    --amber: #c8a13c;
    --ember: #b4452a;
    --mint: #79c7a2;
    --hud: rgba(20, 21, 16, 0.82);
    --hud-2: rgba(28, 30, 23, 0.92);
    --line: rgba(230, 227, 216, 0.22);
    --mono: ui-monospace, "SF Mono", "SFMono-Regular", Menlo, Consolas, "Courier New", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans Arabic", Tahoma, sans-serif;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; background: #0d0e0a; }
  body {
    font-family: var(--sans); color: var(--paper);
    touch-action: none; overscroll-behavior: none;
    -webkit-user-select: none; user-select: none;
  }
  button { font-family: inherit; color: inherit; border: none; background: none; cursor: pointer; }
  .mono { font-family: var(--mono); letter-spacing: .04em; }

  /* ---------- perforated paper edges used across the HUD ---------- */
  .perfL { position: relative; }
  .perfL::before {
    content: ""; position: absolute; inset-block: 0; inset-inline-start: -7px; width: 7px;
    background-image: radial-gradient(circle at 3.5px 3.5px, var(--paper) 2.1px, transparent 2.6px);
    background-size: 7px 11px; opacity: .34; pointer-events: none;
  }

  /* ================= SCREENS ================= */
  .screen { position: fixed; inset: 0; display: none; }
  .screen.on { display: block; }

  /* ---------- 1. INTRO ---------- */
  #intro {
    background:
      radial-gradient(120% 80% at 50% -10%, #2a2d21 0%, #14150f 62%, #0b0c08 100%);
    overflow-y: auto; -webkit-overflow-scrolling: touch;
  }
  .introSheet {
    margin: calc(env(safe-area-inset-top, 0px) + 18px) 14px calc(env(safe-area-inset-bottom, 0px) + 18px);
    background: var(--paper); color: var(--ink);
    border: 1px solid #cdc9ba; border-radius: 3px;
    box-shadow: 0 18px 44px rgba(0,0,0,.55), inset 0 0 0 1px rgba(255,255,255,.6);
    position: relative; overflow: hidden;
  }
  .introSheet::after {
    content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .5; mix-blend-mode: multiply;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)' opacity='0.16'/%3E%3C/svg%3E");
  }
  .introHead { padding: 14px 16px 12px; border-bottom: 1px dashed #b3ae9e; display: flex; align-items: flex-start; gap: 10px; }
  .regBox {
    flex: none; border: 1.6px solid var(--ink); padding: 2px 6px; font-family: var(--mono);
    font-size: 11px; font-weight: 800; letter-spacing: .06em; margin-top: 2px;
  }
  .introTitle { font-size: 20px; font-weight: 900; line-height: 1.15; }
  .introSub { font-family: var(--mono); font-size: 9.5px; color: #5c604d; letter-spacing: .1em; margin-top: 4px; }
  .introBody { padding: 14px 16px 6px; font-size: 13.5px; line-height: 1.75; color: #2b2d22; }
  .introBody b { background: linear-gradient(transparent 62%, #dfd9c0 62%); }
  .steps { margin: 10px 16px 4px; padding: 0; list-style: none; }
  .steps li {
    display: flex; gap: 10px; align-items: flex-start; padding: 9px 0; border-top: 1px dashed #c6c1b0;
    font-size: 12.5px; line-height: 1.55; color: #33362a;
  }
  .steps .n {
    flex: none; width: 21px; height: 21px; border: 1.6px solid var(--ink); border-radius: 50%;
    display: grid; place-items: center; font-family: var(--mono); font-size: 10.5px; font-weight: 800;
  }
  .introActions { padding: 12px 16px 18px; display: grid; gap: 9px; }
  .bigBtn {
    width: 100%; background: var(--ink); color: var(--paper-hi); border-radius: 3px;
    padding: 15px 16px; font-size: 15.5px; font-weight: 900; letter-spacing: .01em;
    display: flex; align-items: center; justify-content: center; gap: 9px;
    box-shadow: 0 3px 0 #000; transition: transform .06s;
  }
  .bigBtn:active { transform: translateY(2px); box-shadow: 0 1px 0 #000; }
  .ghostBtn {
    width: 100%; border: 1.6px solid var(--ink); border-radius: 3px; padding: 12px;
    font-size: 13px; font-weight: 800; color: var(--ink); background: transparent;
  }
  .barcodeRow { display: flex; align-items: flex-end; justify-content: space-between; padding: 0 16px 14px; gap: 10px; }
  .footNote { font-family: var(--mono); font-size: 8.5px; color: #6b6e5c; line-height: 1.6; text-align: start; }

  /* ---------- 2. LIVE STAGE ---------- */
  #live { background: #000; }
  #video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; background: #000; }
  #stageOverlay { position: absolute; inset: 0; pointer-events: none; }

  .topBar {
    position: absolute; inset-inline: 0; top: 0;
    padding: calc(env(safe-area-inset-top, 0px) + 8px) 10px 8px;
    background: linear-gradient(180deg, rgba(8,9,6,.92) 0%, rgba(8,9,6,.62) 62%, transparent 100%);
    display: flex; flex-direction: column; gap: 7px; z-index: 6;
  }
  .topRow { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .brandStrip {
    display: flex; align-items: center; gap: 7px; background: var(--hud-2);
    border: 1px solid var(--line); border-radius: 2px; padding: 5px 8px;
  }
  .dotLive { width: 7px; height: 7px; border-radius: 50%; background: var(--ember); box-shadow: 0 0 8px var(--ember); animation: pulse 1.4s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
  .brandStrip .t { font-family: var(--mono); font-size: 10px; font-weight: 800; letter-spacing: .12em; }
  .brandStrip .s { font-family: var(--mono); font-size: 8.5px; color: var(--olive-hi); }

  .telemetry { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
  .telCell {
    background: var(--hud); border: 1px solid var(--line); border-radius: 2px; padding: 4px 5px;
    text-align: center; min-width: 0;
  }
  .telCell .k { font-family: var(--mono); font-size: 7.5px; color: var(--olive-hi); letter-spacing: .1em; white-space: nowrap; }
  .telCell .v { font-family: var(--mono); font-size: 11.5px; font-weight: 800; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .telCell.warn .v { color: var(--amber); }
  .telCell.bad .v { color: var(--ember); }
  .telCell.good .v { color: var(--mint); }

  /* reticle + horizon */
  .reticle { position: absolute; left: 50%; top: 46%; width: 128px; height: 128px; margin: -64px 0 0 -64px; z-index: 5; }
  .reticle svg { width: 100%; height: 100%; }
  .reticle .arc { transition: stroke-dash offset .2s; }
  .hint {
    position: absolute; left: 50%; transform: translateX(-50%); top: calc(46% + 74px);
    background: var(--hud-2); border: 1px solid var(--line); border-radius: 2px;
    padding: 6px 11px; font-size: 11.5px; font-weight: 800; white-space: nowrap; z-index: 6;
    max-width: 92vw; overflow: hidden; text-overflow: ellipsis;
  }

  /* live ascii monitor */
  .monitor {
    position: absolute; inset-inline-start: 10px; bottom: calc(env(safe-area-inset-bottom, 0px) + 116px);
    width: 122px; z-index: 6;
    background: var(--hud-2); border: 1px solid var(--line); border-radius: 2px; padding: 5px;
  }
  .monitor .cap { font-family: var(--mono); font-size: 7px; color: var(--olive-hi); letter-spacing: .12em; margin-bottom: 3px; display: flex; justify-content: space-between; }
  #asciiPre {
    margin: 0; font-family: var(--mono); font-size: 4.6px; line-height: 4.9px; letter-spacing: 0;
    color: #d8dccb; white-space: pre; overflow: hidden; height: 74px;
    text-shadow: 0 0 3px rgba(160, 200, 160, .35);
  }

  /* coverage rail (right edge) */
  /* ---------- ROOM MODE ---------- */
  .roomPanel {
    position:absolute; left:10px; right:10px; bottom: calc(154px + env(safe-area-inset-bottom));
    background: var(--hud); border:1px solid var(--line); border-radius:4px;
    padding:8px 9px 9px; display:none; z-index:12; backdrop-filter: blur(7px);
  }
  .roomPanel.on { display:block; }
  .roomPanel .rpHead {
    display:flex; align-items:center; justify-content:space-between; gap:8px;
    font-family: var(--mono); font-size:8px; letter-spacing:.12em; color: var(--olive-hi);
    border-bottom:1px dashed var(--line); padding-bottom:5px; margin-bottom:6px;
  }
  .roomPanel .rpHead b { color: var(--paper); font-weight:700; }
  .qualRow { display:flex; gap:4px; margin:0 0 7px; }
  .qChip {
    flex:1; padding:5px 4px; border-radius:3px; cursor:pointer; text-align:center;
    font-family:var(--mono); font-size:9px; letter-spacing:.08em;
    background:rgba(230,227,216,.06); color:var(--olive-hi); border:1px solid rgba(230,227,216,.24);
  }
  .qChip.active { background:var(--paper); color:var(--ink); border-color:var(--paper); font-weight:700; }
  .qChip.pro.active { background:var(--amber); border-color:var(--amber); color:#17180f; }
  .qChip.ultra.active { background:var(--mint); border-color:var(--mint); color:#101208; }
  .roomHint { font-size:11px; line-height:1.5; color:var(--paper); margin-bottom:7px; min-height:16px; }
  .roomGrid { display:grid; grid-template-columns:auto repeat(8, 1fr); gap:2px; direction:ltr; }
  .roomGrid .rl { font-family:var(--mono); font-size:7px; color:var(--olive-hi); writing-mode:vertical-rl;
                  text-align:center; letter-spacing:.1em; padding:1px 0; }
  .roomGrid .rc {
    height:13px; border:1px solid rgba(230,227,216,.28); background:rgba(230,227,216,.05);
    position:relative; transition: background .18s ease, border-color .18s ease;
  }
  .roomGrid .rc.done { background: var(--mint); border-color: var(--mint); }
  .roomGrid .rc.done::after {
    content:""; position:absolute; inset:0; background-image: radial-gradient(circle, rgba(22,23,15,.55) 1px, transparent 1.1px);
    background-size:3px 3px;
  }
  .roomGrid .rc.cur { border-color: var(--amber); box-shadow:0 0 0 1px var(--amber) inset; animation: rcPulse 1.1s ease-in-out infinite; }
  @keyframes rcPulse { 0%,100%{ opacity:.55 } 50%{ opacity:1 } }
  .roomFoot { display:flex; align-items:center; gap:7px; margin-top:7px; }
  .roomFoot .bar { flex:1; height:5px; border:1px solid var(--line); position:relative; overflow:hidden; }
  .roomFoot .bar i { position:absolute; inset:0 auto 0 0; width:0%; background:var(--mint); transition:width .25s ease; }
  .roomFoot .num { font-family:var(--mono); font-size:8px; color:var(--paper); min-width:52px; text-align:left; }
  .btnRoomDone {
    margin-top:7px; width:100%; padding:8px; border-radius:3px; cursor:pointer;
    background: var(--mint); color:#101208; border:1px solid var(--mint);
    font-family: var(--sans); font-size:12px; font-weight:700;
  }
  .btnRoomDone:disabled { background:transparent; color:var(--olive-hi); border-color:var(--line); cursor:not-allowed; }
  .bigBtn.alt { background:transparent; color:var(--ink); border:1.5px solid var(--ink); }
  .roomBadge { display:inline-block; font-family:var(--mono); font-size:8px; letter-spacing:.14em;
               color:#101208; background:var(--mint); padding:1px 5px; border-radius:2px; margin-left:5px; vertical-align:1px; }
  .coverRail {
    position: absolute; inset-inline-end: 8px; top: 50%; transform: translateY(-50%);
    width: 26px; height: 40%; z-index: 6; background: var(--hud); border: 1px solid var(--line);
    border-radius: 2px; display: flex; flex-direction: column; align-items: center; padding: 5px 0; gap: 4px;
  }
  .coverRail .ticks { flex: 1; width: 100%; position: relative;
    background-image: repeating-linear-gradient(0deg, var(--line) 0 1px, transparent 1px 12px); }
  .coverFill { position: absolute; inset-inline: 0; bottom: 0; background: linear-gradient(0deg, var(--ember), var(--amber), var(--mint)); opacity: .85; transition: height .25s; }
  .coverRail .lbl { font-family: var(--mono); font-size: 7px; color: var(--olive-hi); writing-mode: vertical-rl; }

  /* bottom dock */
  .dock {
    position: absolute; inset-inline: 0; bottom: 0; z-index: 7;
    padding: 10px 12px calc(env(safe-area-inset-bottom, 0px) + 12px);
    background: linear-gradient(0deg, rgba(8,9,6,.96) 0%, rgba(8,9,6,.72) 58%, transparent 100%);
    display: flex; flex-direction: column; gap: 9px;
  }
  .dockRow { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .sideBtn {
    width: 48px; height: 48px; border-radius: 50%; border: 1px solid var(--line);
    background: var(--hud-2); display: grid; place-items: center; font-size: 17px; flex: none;
  }
  .sideBtn.active { background: var(--paper); color: var(--ink); border-color: var(--paper); }
  .shutterWrap { position: relative; width: 82px; height: 82px; flex: none; }
  .shutter {
    position: absolute; inset: 0; border-radius: 50%; background: var(--paper);
    border: 3px solid rgba(230,227,216,.35);
    box-shadow: 0 0 0 5px rgba(8,9,6,.55), 0 6px 22px rgba(0,0,0,.6);
    display: grid; place-items: center; font-family: var(--mono); font-size: 11px; font-weight: 900; color: var(--ink);
  }
  .shutter:active { transform: scale(.95); }
  .shutter.busy { background: var(--amber); }
  .shutter .punch {
    position: absolute; inset: 11px; border-radius: 50%; border: 1.6px dashed rgba(22,23,15,.35);
  }
  .shutter .cnt { font-size: 21px; font-weight: 900; font-family: var(--mono); }
  .dockHint { text-align: center; letter-spacing: .08em; margin-bottom: 2px; font-size: 10.5px; color: var(--olive-hi); font-family: var(--mono); letter-spacing: .05em; }

  /* flash */
  #flash { position: absolute; inset: 0; background: #fff; opacity: 0; pointer-events: none; z-index: 9; transition: opacity .18s; }
  #flash.on { opacity: .82; transition: opacity .02s; }

  /* ---------- 3. PROCESS ---------- */
  #proc { background: radial-gradient(120% 80% at 50% 0%, #262a1e 0%, #12130e 70%); padding: calc(env(safe-area-inset-top,0px) + 14px) 14px calc(env(safe-area-inset-bottom,0px) + 14px); }
  .procSheet { background: var(--paper); color: var(--ink); border-radius: 3px; padding: 16px 15px 18px; position: relative; overflow: hidden; }
  .procSheet::after {
    content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .45; mix-blend-mode: multiply;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)' opacity='0.16'/%3E%3C/svg%3E");
  }
  .procHead { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1.6px solid var(--ink); padding-bottom: 7px; }
  .procHead .t { font-size: 15px; font-weight: 900; }
  .procHead .id { font-family: var(--mono); font-size: 9px; color: #5c604d; }
  .waveBar { display: flex; gap: 2px; height: 34px; margin: 12px 0 8px; align-items: flex-end; }
  .waveBar span { flex: 1; background: var(--ink); height: 12%; border-radius: 1px 1px 0 0; transition: height .25s, background .25s; }
  .waveBar span.on { background: var(--ember); }
  .procPct { font-family: var(--mono); font-size: 30px; font-weight: 900; letter-spacing: -.02em; }
  .procMsg { font-size: 12px; line-height: 1.6; color: #34372b; min-height: 38px; margin-top: 3px; }
  .procLog { margin-top: 10px; border-top: 1px dashed #bdb8a7; padding-top: 7px; max-height: 96px; overflow: hidden; }
  .procLog div { font-family: var(--mono); font-size: 8.5px; color: #6a6d5b; line-height: 1.7; }
  .thumbs { display: flex; gap: 5px; margin-top: 11px; }
  .thumbs img { width: 100%; height: 44px; object-fit: cover; border: 1px solid #b6b1a0; filter: grayscale(.2) contrast(1.05); }

  /* ---------- 4. RESULT ---------- */
  #result { background: #0d0e0a; display: none; }
  #result.on { display: flex; flex-direction: column; }
  .resHead {
    padding: calc(env(safe-area-inset-top,0px) + 8px) 12px 8px; background: var(--paper); color: var(--ink);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; border-bottom: 1.6px solid var(--ink);
  }
  .resHead .t { font-size: 13.5px; font-weight: 900; }
  .resHead .s { font-family: var(--mono); font-size: 8.5px; color: #5c604d; }
  #worldFrame { flex: 1; width: 100%; border: 0; background: #000; }
  .resBar {
    padding: 9px 12px calc(env(safe-area-inset-bottom,0px) + 11px);
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px; background: #14150f; border-top: 1px solid var(--line);
  }
  .resBar button { padding: 13px 8px; font-size: 12.5px; font-weight: 800; border-radius: 3px; }
  .resBar .primary { background: var(--paper); color: var(--ink); }

  /* toast */
  #toast {
    position: fixed; left: 50%; transform: translateX(-50%) translateY(-14px);
    bottom: calc(env(safe-area-inset-bottom, 0px) + 158px); z-index: 40;
    background: var(--paper); color: var(--ink); font-size: 12px; font-weight: 800;
    padding: 10px 15px; border-radius: 3px; opacity: 0; pointer-events: none; transition: all .22s;
    box-shadow: 0 8px 26px rgba(0,0,0,.5); max-width: 90vw; text-align: center;
  }
  #toast.on { opacity: 1; transform: translateX(-50%) translateY(0); }
</style>
</head>
<body>

<!-- ============================ 1 · INTRO ============================ -->
<section class="screen on" id="intro">
  <div class="introSheet">
    <div class="introHead">
      <div class="regBox" dir="ltr">[1|2|3]</div>
      <div style="flex:1">
        <div class="introTitle">LIDAR POCKET<br/>مسح ثلاثي الأبعاد مباشر</div>
        <div class="introSub">FIELD UNIT · KAMERA → 3D POINT CLOUD · v2.0</div>
      </div>
    </div>

    <div class="introBody">
      صوّر <b>غرفة كاملة</b> بالهاتف: دُر في مكانك ٣٦٠° وامرّ على الأرضية والجدران والسقف،
      فيدمج المحرك <b>كل اللقطات</b> في غرفة واحدة متماسكة — إحداثيات واحدة، مقياس متري واحد،
      ثم يعطيك عالماً تفاعلياً تدخل إليه وتمشي فيه (+ ملف PLY).
    </div>

    <ul class="steps">
      <li><span class="n">1</span><span>اسمح بالكاميرا و<b>بحسّاس الحركة</b> (Gyroscope) — به يعرف النظام زاوية كل لقطة ويدمجها في مكانها الصحيح.</span></li>
      <li><span class="n">2</span><span>اختر <b>مسح غرفة كاملة 360°</b>: تُلتقط الصور تلقائياً كلما ثبت الهاتف، وتُضاء شبكة ٨×٣ خلايا حتى تكتمل.</span></li>
      <li><span class="n">3</span><span>اضغط «بناء الغرفة» فيُدمج كل شيء في عالم واحد تراه من كل الزوايا مع تصدير PLY.</span></li>
    </ul>

    <div class="introActions">
      <button class="bigBtn" id="btnRoom">⌂ مسح غرفة كاملة 360° <span class="roomBadge">NEW</span></button>
      <button class="bigBtn alt" id="btnStart">▣ مسح سريع · 6 لقطات</button>
      <button class="ghostBtn" id="btnUpload">⬆ أو ارفع صورة من المعرض</button>
      <input type="file" id="fileInput" accept="image/*" style="display:none" />
    </div>

    <div class="barcodeRow">
      <div class="footNote">CORE_FUNCTION // CAMERA-STREAM<br/>GAIN: AUTO · DEPTH: MoGe‑2 · UNIT: METER</div>
      <svg id="introBarcode" height="26" width="104" aria-hidden="true"></svg>
    </div>
  </div>
</section>

<!-- ============================ 2 · LIVE ============================ -->
<section class="screen" id="live">
  <video id="video" playsinline autoplay muted></video>
  <div id="stageOverlay"></div>

  <div class="topBar">
    <div class="topRow">
      <div class="brandStrip">
        <span class="dotLive"></span>
        <div>
          <div class="t">LIDAR POCKET</div>
          <div class="s" id="camState">INITIALISING…</div>
        </div>
      </div>
      <div class="brandStrip" style="gap:4px">
        <div class="t" id="clock" style="font-size:9px">00:00</div>
      </div>
    </div>
    <div class="telemetry">
      <div class="telCell" id="telLight"><div class="k">LIGHT</div><div class="v">--</div></div>
      <div class="telCell" id="telSharp"><div class="k">SHARPNESS</div><div class="v">--</div></div>
      <div class="telCell" id="telStab"><div class="k">STABILITY</div><div class="v">--</div></div>
      <div class="telCell" id="telRes"><div class="k">RES</div><div class="v">--</div></div>
    </div>
  </div>

  <div class="reticle">
    <svg viewBox="0 0 128 128">
      <circle cx="64" cy="64" r="52" fill="none" stroke="rgba(230,227,216,.30)" stroke-width="1" stroke-dasharray="2 5"/>
      <circle id="coverArc" cx="64" cy="64" r="52" fill="none" stroke="#79c7a2" stroke-width="3"
              stroke-linecap="round" stroke-dasharray="0 327" transform="rotate(-90 64 64)"/>
      <path d="M64 40 V56 M64 72 V88 M40 64 H56 M72 64 H88" stroke="rgba(230,227,216,.85)" stroke-width="1.6"/>
      <circle cx="64" cy="64" r="4.2" fill="none" stroke="#e6e3d8" stroke-width="1.4"/>
      <circle cx="64" cy="64" r="1.6" fill="#b4452a"/>
      <g id="horizonGroup">
        <line x1="24" y1="64" x2="46" y2="64" stroke="#c8a13c" stroke-width="1.4"/>
        <line x1="82" y1="64" x2="104" y2="64" stroke="#c8a13c" stroke-width="1.4"/>
      </g>
    </svg>
  </div>
  <div class="hint" id="hint">وجّه الكاميرا نحو المكان ثم اضغط زر المسح</div>

  <div class="monitor">
    <div class="cap"><span>ASCII PRE-SCAN</span><span id="asciiFps">--</span></div>
    <pre id="asciiPre"></pre>
  </div>

  <div class="coverRail">
    <div class="lbl">COVERAGE</div>
    <div class="ticks"><div class="coverFill" id="coverFill" style="height:0%"></div></div>
  </div>

  <div class="roomPanel" id="roomPanel">
    <div class="rpHead"><span>ROOM SWEEP · 360°</span><span id="roomYaw" dir="ltr">YAW --</span></div>
    <div class="qualRow" id="qualRow">
      <button class="qChip" data-q="room">سريع</button>
      <button class="qChip pro active" data-q="pro">PRO ∞</button>
      <button class="qChip ultra" data-q="ultra">ULTRA</button>
    </div>
    <div class="roomHint" id="roomHint">ابدأ بالجدران: دُر في مكانك ببطء وثبّت الهاتف عند كل اتجاه.</div>
    <div class="roomGrid" id="roomGrid"></div>
    <div class="roomFoot">
      <div class="bar"><i id="roomBar"></i></div>
      <div class="num" id="roomCount" dir="ltr">0/24 · 0%</div>
    </div>
    <button class="btnRoomDone" id="btnRoomDone" disabled>بناء الغرفة ثلاثية الأبعاد ✓</button>
  </div>

  <div class="dock">
    <div class="dockHint" id="dockHint" dir="ltr">6 SHOTS · AUTO-CAPTURE · METRIC 3D</div>
    <div class="dockRow">
      <button class="sideBtn" id="btnTorch" title="الفلاش">⚡</button>
      <div class="shutterWrap">
        <button class="shutter" id="btnShutter"><span class="punch"></span><span class="cnt" id="shutterCnt">SCAN</span></button>
      </div>
      <button class="sideBtn" id="btnFlip" title="تبديل الكاميرا">⟲</button>
    </div>
  </div>

  <div id="flash"></div>
</section>

<!-- ============================ 3 · PROCESS ============================ -->
<section class="screen" id="proc">
  <div class="procSheet">
    <div class="procHead">
      <div class="t">جاري بناء السحابة النقطية</div>
      <div class="id" id="procId">JOB —</div>
    </div>
    <div class="waveBar" id="waveBar"></div>
    <div class="procPct" id="procPct">0%</div>
    <div class="procMsg" id="procMsg">تهيئة محرّك MoGe‑2…</div>
    <div class="procLog" id="procLog"></div>
    <div class="thumbs" id="thumbs"></div>
    <button class="ghostBtn" id="btnRetry" style="display:none; margin-top:11px;">⟲ إعادة المحاولة</button>
  </div>
</section>

<!-- ============================ 4 · RESULT ============================ -->
<section class="screen" id="result">
  <div class="resHead">
    <div>
      <div class="t">عالمك ثلاثي الأبعاد جاهز</div>
      <div class="s" id="resMeta">NODES —</div>
    </div>
    <button class="regBox" id="btnAgain" style="font-size:10px">NEW ⟲</button>
  </div>
  <iframe id="worldFrame" title="world"></iframe>
  <div class="resBar">
    <button class="primary" id="btnOpen">⤢ فتح بالحجم الكامل</button>
    <button class="primary" id="btnPly" style="background:transparent;color:var(--paper);border:1px solid var(--line)">⬇ تصدير PLY</button>
    <button class="primary" id="btnMesh" style="display:none;background:transparent;color:var(--mint);border:1px solid var(--mint)">⬇ شبكة PLY</button>
  </div>
</section>

<div id="toast"></div>

<script>
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const screens = { intro: $("intro"), live: $("live"), proc: $("proc"), result: $("result") };
  const S = {
    stream: null, facing: "environment", torch: false, torchSupported: false,
    frames: [], targetShots: 6, shotInterval: 1250, capturing: false,
    coverage: 0, lastGray: null, lastT: 0, asciiT: 0,
    yaw0: null, yaw: 0, pitch: 0, orientOK: false,
    jobId: null, pollTimer: null, worldUrl: null, resultPly: null,
    vw: 0, vh: 0, started: 0, lastStab: 0.5, resultMesh: null,
    mode: "quick", statusBase: "/api/pocket/status/",
    dev: { alpha: 0, beta: 90, gamma: 0, has: false },
    room: { cells: {}, n: 0, lastT: 0, stableSince: 0, frames: [], cur: null,
            auto: true, simulate: false, startedAt: 0, quality: "pro" }
  };
  const RSECT = 8, RRINGS = 3, RCELLS = RSECT * RRINGS, RMAX = 24, RMAX_SIM = 6;
  const RING_LABEL = ["سقف", "جدران", "أرضية"];     // 0 = ceiling, 1 = walls, 2 = floor

  /* ---------------- helpers ---------------- */
  function show(name) {
    Object.entries(screens).forEach(([k, el]) => el.classList.toggle("on", k === name));
  }
  let toastT = 0;
  function toast(msg, ms = 2200) {
    const t = $("toast"); t.textContent = msg; t.classList.add("on");
    clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove("on"), ms);
  }
  function drawBarcode(svg, seedSeed) {
    let seed = seedSeed || 7, w = 2.0, x = 1;
    const bars = [];
    for (let i = 0; i < 46; i++) {
      seed = (seed * 9301 + 49297) % 233280;
      const r = seed / 233280;
      const bw = r < 0.34 ? 1.1 : (r < 0.72 ? 2.0 : 3.1);
      if (r > 0.14) bars.push(`<rect x="${x.toFixed(1)}" y="0" width="${bw.toFixed(1)}" height="26" fill="#16170f"/>`);
      x += bw + (r < 0.5 ? 1.3 : 2.1);
      if (x > 100) break;
    }
    svg.innerHTML = bars.join("");
  }
  drawBarcode($("introBarcode"), 13);

  /* ---------------- camera ---------------- */
  async function openCamera(facing = "environment") {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("MEDIA_UNSUPPORTED");
    }
    if (S.stream) S.stream.getTracks().forEach(t => t.stop());
    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1920 }, height: { ideal: 1080 },
        frameRate: { ideal: 30, max: 60 }
      }
    };
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    S.stream = stream;
    S.facing = facing;
    const v = $("video");
    v.srcObject = stream;
    await v.play().catch(() => {});
    const track = stream.getVideoTracks()[0];
    const st = track.getSettings ? track.getSettings() : {};
    S.vw = st.width || v.videoWidth; S.vh = st.height || v.videoHeight;
    $("telRes").querySelector(".v").textContent = (S.vw && S.vh) ? `${S.vw}×${S.vh}` : "AUTO";
    $("camState").textContent = (st.facingMode === "user" ? "FRONT" : "REAR") + " · LIVE";
    try {
      const caps = track.getCapabilities ? track.getCapabilities() : {};
      S.torchSupported = !!caps.torch;
    } catch (e) { S.torchSupported = false; }
    $("btnTorch").style.opacity = S.torchSupported ? "1" : ".38";
    prepareWorkCanvas();
    return stream;
  }

  async function setTorch(on) {
    if (!S.stream) return;
    const track = S.stream.getVideoTracks()[0];
    try {
      await track.applyConstraints({ advanced: [{ torch: !!on }] });
      S.torch = !!on;
      $("btnTorch").classList.toggle("active", S.torch);
    } catch (e) { toast("الفلاش غير مدعوم على هذا الجهاز"); }
  }

  /* ---------------- analysis canvases ---------------- */
  const work = document.createElement("canvas");
  const wctx = work.getContext("2d", { willReadFrequently: true });
  const small = document.createElement("canvas");
  const sctx = small.getContext("2d", { willReadFrequently: true });
  const ASCII_W = 54, ASCII_H = 30;
  const asciiW = document.createElement("canvas");
  const actx = asciiW.getContext("2d", { willReadFrequently: true });

  function prepareWorkCanvas() {
    const v = $("video");
    const w = Math.min(1280, v.videoWidth || 1280);
    const h = Math.round(w * ((v.videoHeight || 720) / (v.videoWidth || 1280)));
    work.width = w; work.height = h;
    small.width = 64; small.height = 48;
    asciiW.width = ASCII_W; asciiW.height = ASCII_H;
  }

  const RAMP = "@%#*+=-:. ";  // dark -> light
  let lastAscii = "";
  function renderAscii(v) {
    actx.drawImage(v, 0, 0, ASCII_W, ASCII_H);
    const d = actx.getImageData(0, 0, ASCII_W, ASCII_H).data;
    let out = "";
    for (let y = 0; y < ASCII_H; y++) {
      for (let x = 0; x < ASCII_W; x++) {
        const i = (y * ASCII_W + x) * 4;
        const l = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
        out += RAMP[Math.min(RAMP.length - 1, Math.max(0, Math.round((1 - l) * (RAMP.length - 1))))];
      }
      out += "\n";
    }
    if (out !== lastAscii) { $("asciiPre").textContent = out; lastAscii = out; }
  }

  function analyse(v) {
    sctx.drawImage(v, 0, 0, 64, 48);
    const d = sctx.getImageData(0, 0, 64, 48).data;
    let sum = 0; const gray = new Float32Array(64 * 48);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const g = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
      gray[p] = g; sum += g;
    }
    const bright = sum / (64 * 48) / 255;
    // Laplacian variance => focus
    let lap = 0, lapSq = 0, n = 0;
    for (let y = 1; y < 47; y++) for (let x = 1; x < 63; x++) {
      const i = y * 64 + x;
      const L = -4 * gray[i] + gray[i - 1] + gray[i + 1] + gray[i - 64] + gray[i + 64];
      lap += L; lapSq += L * L; n++;
    }
    const lapVar = (lapSq / n) - Math.pow(lap / n, 2);
    // frame-to-frame motion (proxy for pan / shake)
    let motion = 0;
    if (S.lastGray) {
      let acc = 0;
      for (let p = 0; p < gray.length; p += 2) acc += Math.abs(gray[p] - S.lastGray[p]);
      motion = acc / (gray.length / 2) / 255;
    }
    S.lastGray = gray;
    return { bright, focus: lapVar, motion };
  }

  function updateTelemetry(m) {
    const lightEl = $("telLight"), sharpEl = $("telSharp"), stabEl = $("telStab");
    const lp = Math.round(m.bright * 100);
    lightEl.querySelector(".v").textContent = lp + "%";
    lightEl.className = "telCell " + (lp < 18 ? "bad" : lp > 88 ? "warn" : "good");
    const fq = m.focus;
    const fLabel = fq < 12 ? "LOW" : fq < 45 ? "OK" : "HIGH";
    sharpEl.querySelector(".v").textContent = fLabel;
    sharpEl.className = "telCell " + (fq < 12 ? "bad" : fq < 45 ? "warn" : "good");
    const stab = Math.max(0, Math.min(1, 1 - m.motion * 26));
    stabEl.querySelector(".v").textContent = Math.round(stab * 100) + "%";
    stabEl.className = "telCell " + (stab > 0.72 ? "good" : stab > 0.42 ? "warn" : "bad");
    S.lastStab = stab;
    return { stab, lp, fq };
  }

  /* ---------------- gyro / horizon ---------------- */
  function onOrient(e) {
    if (e.alpha == null && e.webkitCompassHeading == null) return;
    S.orientOK = true;
    const alphaVal = (e.webkitCompassHeading != null) ? e.webkitCompassHeading : e.alpha;
    S.dev.alpha = alphaVal == null ? 0 : alphaVal;
    S.dev.beta = (e.beta == null ? 90 : e.beta);
    S.dev.gamma = (e.gamma == null ? 0 : e.gamma);
    S.dev.has = true;
    if (S.yaw0 === null) S.yaw0 = e.alpha;
    let d = e.alpha - S.yaw0;
    while (d > 180) d -= 360;
    while (d < -180) d += 360;
    S.yaw = d;
    S.pitch = e.beta || 0;
    const g = $("horizonGroup");
    const roll = Math.max(-14, Math.min(14, (e.gamma || 0) * 0.5));
    g.setAttribute("transform", `rotate(${roll.toFixed(1)} 64 64)`);
    const cov = Math.min(100, Math.round(Math.abs(S.yaw) / 95 * 100));
    if (cov > S.coverage && !S.capturing) { /* yaw coverage only counts during scan */ }
  }
  async function enableOrientation() {
    try {
      if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
        const r = await DeviceOrientationEvent.requestPermission();
        if (r !== "granted") return;
      }
      window.addEventListener("deviceorientation", onOrient, true);
    } catch (e) { /* silent */ }
  }

  /* ---------------- ROOM MODE ---------------- */
  function buildRoomGrid() {
    const g = $("roomGrid");
    let html = "";
    for (let r = 0; r < RRINGS; r++) {
      html += `<div class="rl">${RING_LABEL[r]}</div>`;
      for (let c = 0; c < RSECT; c++) html += `<div class="rc" data-k="r${r}s${c}"></div>`;
    }
    g.innerHTML = html;
  }
  buildRoomGrid();

  function roomAngles() {
    const b = (S.dev.beta == null ? 90 : S.dev.beta);
    const elev = -Math.cos(b * Math.PI / 180);      // -1 down (floor) … +1 up (ceiling)
    const ring = elev < -0.35 ? 2 : elev > 0.35 ? 0 : 1;
    return { ring, elev };
  }
  function yawRel() {
    if (S.yaw0 === null) S.yaw0 = S.dev.alpha;
    let d = S.yaw0 - S.dev.alpha;                    // clockwise-positive sweep
    d = ((d % 360) + 360) % 360;
    return d;
  }
  function roomYawNow() { return S.room.simulate ? S.room.simYaw : yawRel(); }
  function roomRingNow() { return S.room.simulate ? S.room.simRing : roomAngles().ring; }

  function updateRoomGauge() {
    const st = S.room;
    const n = st.n, pct = Math.round(n / RCELLS * 100);
    $("roomCount").textContent = `${n}/${RCELLS} · ${pct}%`;
    $("roomBar").style.width = pct + "%";
    const doneBtn = $("btnRoomDone");
    doneBtn.disabled = n < (S.room.quality === "room" ? 4 : 6);
    const q = S.room.quality;
    const minN = q === "room" ? 4 : 6;
    const tag = q === "ultra" ? "ULTRA" : q === "pro" ? "PRO" : "";
    doneBtn.textContent = n < minN
      ? `التقط ${minN - n} زاوية أخرى على الأقل…`
      : `بناء الغرفة ${tag} ✓ (${n} زاوية)`;
  }
  function markCell(key) {
    const st = S.room;
    st.cells[key] = 1;
    st.n = Object.keys(st.cells).length;
    const el = document.querySelector(`#roomGrid .rc[data-k="${key}"]`);
    if (el) el.classList.add("done");
    updateRoomGauge();
  }
  function setCurCell(key) {
    const st = S.room;
    if (st.cur === key) return;
    if (st.cur) {
      const prev = document.querySelector(`#roomGrid .rc[data-k="${st.cur}"]`);
      if (prev) prev.classList.remove("cur");
    }
    st.cur = key;
    const el = document.querySelector(`#roomGrid .rc[data-k="${key}"]`);
    if (el) el.classList.add("cur");
  }
  function roomHintText(ring) {
    const st = S.room;
    const cnt = [0, 0, 0];
    for (const k in st.cells) cnt[+k[1]]++;
    const need = st.quality === "room" ? 0 : st.quality === "ultra" ? 8 : 10;
    if (st.n >= RCELLS) return "التغطية كاملة ✓ — اضغط «بناء الغرفة ثلاثية الأبعاد».";
    if (need && st.n >= need && cnt[1] >= 6) {
      return `دقة عالية: ${st.n} زاوية جاهزة — يمكنك البناء الآن أو إكمال ٣٦٠°.`;
    }
    if (cnt[1] < RSECT) return `الجدران ${cnt[1]}/${RSECT} — دُر في مكانك ببطء ٣٦٠° وأبقِ الهاتف عمودياً.`;
    if (cnt[2] < RSECT) return `الأرضية ${cnt[2]}/${RSECT} — أمِل الهاتف نحو الأرض (حوالي ٤٥° للأسفل).`;
    if (cnt[0] < RSECT) return `السقف ${cnt[0]}/${RSECT} — ارفع الهاتف نحو السقف ببطء.`;
    return "أكمل بقية الاتجاهات…";
  }
  function captureRoom() {
    const key = `r${roomRingNow()}s${Math.floor(roomYawNow() / (360 / RSECT)) % RSECT}`;
    if (S.room.cells[key]) return false;
    flash();
    S.room.frames.push({
      dataUrl: grabFrame(),
      alpha: S.dev.alpha, beta: S.dev.beta, gamma: S.dev.gamma,
      ring: roomRingNow(), yaw: roomYawNow()
    });
    markCell(key);
    S.room.lastT = performance.now();
    if (navigator.vibrate) try { navigator.vibrate(12); } catch (e) {}
    return true;
  }
  function roomTick(now) {
    const st = S.room;
    if (S.mode !== "room") return;
    const ring = roomRingNow();
    const yaw = roomYawNow();
    setCurCell(`r${ring}s${Math.floor(yaw / (360 / RSECT)) % RSECT}`);
    $("roomYaw").textContent = `YAW ${String(Math.round(yaw)).padStart(3, "0")}° · ${RING_LABEL[ring]}`;
    $("roomHint").textContent = st.auto
      ? roomHintText(ring)
      : "الالتقاط اليدوي — اضغط زر المسح لإضافة زاوية.";
    const maxFrames = st.simulate ? RMAX_SIM
      : st.quality === "ultra" ? 9 : st.quality === "pro" ? 12 : 24;
    const gap = st.simulate ? 380 : 900;
    const needStab = st.simulate ? 0 : 0.45;
    const full = Object.keys(st.cells).length >= RCELLS || st.frames.length >= maxFrames;
    if (st.auto && !S.capturing && !full && (S.lastStab >= needStab)) {
      if (!st.stableSince) st.stableSince = now;
      if (now - st.stableSince > (st.simulate ? 120 : 420) && now - st.lastT > gap) {
        st.stableSince = 0;
        captureRoom();
      }
    } else if (S.lastStab < needStab) {
      st.stableSince = 0;
    }
  }

  async function uploadRoom() {
    const st = S.room;
    if (st.frames.length < 2) { toast("التقط زاويتين على الأقل"); return; }
    show("proc");
    $("thumbs").innerHTML = st.frames.slice(0, 8).map(f => `<img src="${f.dataUrl}" alt=""/>`).join("");
    const q = st.quality || "pro";
    const endpoint = q === "room" ? "/api/room" : "/api/pro";
    S.statusBase = q === "room" ? "/api/room/status/" : "/api/pro/status/";
    S.jobId = null; $("btnMesh").style.display = "none";
    const wave = $("waveBar"); wave.innerHTML = "";
    for (let i = 0; i < 14; i++) { const b = document.createElement("span"); b.style.height = 12 + Math.random() * 20 + "%"; wave.appendChild(b); }
    let pct = 2;
    const fake = setInterval(() => {
      const bars = wave.children;
      for (let i = 0; i < bars.length; i++) bars[i].classList.toggle("on", i < Math.round(14 * pct / 100));
      $("procPct").textContent = Math.round(pct) + "%";
      if (pct < 90) pct += Math.max(0.4, (90 - pct) * 0.05);
    }, 260);
    $("procMsg").textContent = q === "room"
      ? "رفع زوايا الغرفة إلى محرك الدمج…"
      : `رفع ${st.frames.length} زاوية إلى محرك الدقة الفائقة (${q.toUpperCase()})…`;
    $("procLog").innerHTML = "";
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frames: st.frames.map(f => ({ name: "room.jpg", dataUrl: f.dataUrl,
                                        alpha: f.alpha, beta: f.beta, gamma: f.gamma })),
          quality: q,
          device: { ua: navigator.userAgent, w: S.vw, h: S.vh, mode: q }
        })
      });
      const js = await res.json();
      if (!res.ok) throw new Error(js.error || "فشل الرفع");
      S.jobId = js.jobId;
      $("procId").textContent = "ROOM JOB " + js.jobId.toUpperCase();
      clearInterval(fake);
      $("procMsg").textContent = `تم استلام ${js.frames} زاوية — بدء تحليل العمق…`;
      pollJob();
    } catch (err) {
      clearInterval(fake);
      $("procPct").textContent = "ERR";
      $("procMsg").textContent = "تعذّر الاتصال بالمحرك: " + err.message;
      $("btnRetry").style.display = "block";
    }
  }

  function resetRoom() {
    const st = S.room;
    st.cells = {}; st.n = 0; st.lastT = 0; st.stableSince = 0; st.frames = [];
    st.cur = null; st.auto = true; st.startedAt = performance.now();
    document.querySelectorAll("#roomGrid .rc").forEach(el => el.classList.remove("done", "cur"));
    updateRoomGauge();
  }

  async function startRoomMode() {
    S.mode = "room";
    $("roomPanel").classList.add("on");
    $("dockHint").textContent = "ROOM · AUTO-CAPTURE · 360°";
    $("hint").textContent = "دُر ببطء في مكانك — الالتقاط تلقائي عند الثبات";
    $("hint").style.display = "none";
    $("btnShutter").title = "التقاط يدوي";
    $("shutterCnt").textContent = "ADD";
    resetRoom();
    S.yaw0 = null;
    await enableOrientation();
    try {
      await openCamera("environment");
    } catch (err) {
      S.mode = "quick";
      $("roomPanel").classList.remove("on");
      throw err;
    }
    S.started = Date.now();
    show("live");
    if (!rafId) rafId = requestAnimationFrame(loop);
    setTimeout(() => {
      if (!S.dev.has) {
        toast("لا إشارة من حسّاس الحركة — سيُعتمد الترتيب التلقائي للاتجاهات", 4200);
      } else {
        toast("التقاط تلقائي: ثبّت الهاتف عند كل اتجاه", 2600);
      }
    }, 900);
  }

  /* ---------------- main loop ---------------- */
  let rafId = 0, fpsAcc = 0, fpsN = 0, lastFpsT = 0, asciiInterval = 160;
  function loop(now) {
    rafId = requestAnimationFrame(loop);
    const v = $("video");
    if (!v.videoWidth) return;
    if (work.width !== Math.min(1280, v.videoWidth)) prepareWorkCanvas();
    if (now - S.asciiT > asciiInterval) {
      renderAscii(v);
      const m = analyse(v);
      updateTelemetry(m);
      fpsN++; fpsAcc += (now - (lastFpsT || now)) / 1000; lastFpsT = now;
      if (fpsAcc > 1) {
        $("asciiFps").textContent = Math.round(fpsN / fpsAcc) + "F";
        fpsN = 0; fpsAcc = 0;
        $("clock").textContent = fmtTime((Date.now() - S.started) / 1000);
      }
      S.asciiT = now;
    }
    if (S.room.simulate) {
      const t = (now - (S.room.startedAt || now)) / 1000;
      S.dev.alpha = (t * 30) % 360;
      S.dev.beta = 90 + 46 * Math.sin(t * 0.5);
      S.dev.has = true;
      S.room.simYaw = (t * 30) % 360;
      const el = -Math.cos(S.dev.beta * Math.PI / 180);
      S.room.simRing = el < -0.35 ? 2 : el > 0.35 ? 0 : 1;
      S.lastStab = 1;
    }
    roomTick(now);
  }
  function fmtTime(sec) {
    const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }

  /* ---------------- capture ---------------- */
  function grabFrame() {
    const v = $("video");
    const w = Math.min(1600, v.videoWidth || 1280);
    const h = Math.round(w * ((v.videoHeight || 720) / (v.videoWidth || 1280)));
    work.width = w; work.height = h;
    wctx.drawImage(v, 0, 0, w, h);
    return work.toDataURL("image/jpeg", 0.86);
  }

  function flash() {
    const f = $("flash");
    f.classList.add("on");
    setTimeout(() => f.classList.remove("on"), 90);
    if (navigator.vibrate) try { navigator.vibrate(18); } catch (e) {}
  }

  async function runScan() {
    if (S.capturing) return;
    S.capturing = true; S.frames = []; S.coverage = 0;
    $("btnShutter").classList.add("busy");
    $("shutterCnt").textContent = "0/" + S.targetShots;
    const thumbs = $("thumbs");
    $("hint").textContent = "حرّك الهاتف ببطء يميناً ويساراً…";
    for (let i = 0; i < S.targetShots; i++) {
      await new Promise(r => setTimeout(r, S.shotInterval));
      flash();
      S.frames.push(grabFrame());
      S.coverage = Math.round(((i + 1) / S.targetShots) * 100);
      $("coverFill").style.height = S.coverage + "%";
      $("coverArc").setAttribute("stroke-dasharray", `${(327 * S.coverage / 100).toFixed(1)} 327`);
      $("shutterCnt").textContent = (i + 1) + "/" + S.targetShots;
      $("dockHint").textContent = `SHOT ${i + 1} / ${S.targetShots} · COVERAGE ${S.coverage}%`;
    }
    S.capturing = false;
    $("btnShutter").classList.remove("busy");
    $("shutterCnt").textContent = "SCAN";
    $("hint").textContent = "جاري الإرسال إلى محرك التحليل…";
    if (S.stream) S.stream.getTracks().forEach(t => t.stop());
    uploadFrames();
  }

  /* ---------------- upload + poll ---------------- */
  async function uploadFrames() {
    if (!S.frames.length) { toast("لا توجد لقطات"); return; }
    show("proc");
    $("thumbs").innerHTML = S.frames.slice(0, 6).map(u => `<img src="${u}" alt=""/>`).join("");
    let k = 0;
    const wave = $("waveBar");
    wave.innerHTML = "";
    for (let i = 0; i < 14; i++) { const s = document.createElement("span"); s.style.height = 12 + Math.random() * 20 + "%"; wave.appendChild(s); }
    let pct = 3;
    const fake = setInterval(() => {
      k++;
      const bars = wave.children;
      for (let i = 0; i < bars.length; i++) bars[i].classList.toggle("on", i < Math.round(14 * pct / 100));
      $("procPct").textContent = Math.round(pct) + "%";
      if (pct < 92) pct += Math.max(0.4, (92 - pct) * 0.045);
      if (k === 3) $("procMsg").textContent = "رفع اللقطات إلى محرك التحليل الهندسي…";
    }, 260);
    try {
      const res = await fetch("/api/pocket", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frames: S.frames.map((d, i) => ({ name: `pocket_${i}.jpg`, dataUrl: d })),
          device: { ua: navigator.userAgent, w: S.vw, h: S.vh }
        })
      });
      const js = await res.json();
      if (!res.ok) throw new Error(js.error || "فشل الرفع");
      S.jobId = js.jobId;
      $("procId").textContent = "JOB " + js.jobId.toUpperCase();
      clearInterval(fake);
      pollJob();
    } catch (err) {
      clearInterval(fake);
      $("procMsg").textContent = "تعذّر الاتصال بالمحرك: " + err.message;
      $("procPct").textContent = "ERR";
    }
  }

  async function pollJob() {
    try {
      const res = await fetch(S.statusBase + S.jobId, { cache: "no-store" });
      const js = await res.json();
      const bars = $("waveBar").children;
      for (let i = 0; i < bars.length; i++) bars[i].classList.toggle("on", i < Math.round(14 * (js.progress || 0) / 100));
      $("procPct").textContent = Math.round(js.progress || 0) + "%";
      if (js.message) {
        $("procMsg").textContent = js.message;
        const log = $("procLog");
        const div = document.createElement("div");
        div.textContent = "[" + String(Math.round(js.progress || 0)).padStart(3, " ") + "%] " + js.message;
        log.prepend(div);
        while (log.children.length > 6) log.removeChild(log.lastChild);
      }
      if (js.status === "done") {
        S.worldUrl = js.worldUrl; S.resultPly = js.plyUrl || null;
        S.resultMesh = js.meshUrl || null;
        $("btnMesh").style.display = js.meshUrl ? "inline-block" : "none";
        $("procPct").textContent = "100%";
        showResult(js);
        return;
      }
      if (js.status === "error") {
        $("procMsg").textContent = "خطأ: " + (js.message || "غير معروف");
        $("procPct").textContent = "ERR";
        $("btnRetry").style.display = "block";
        toast("فشل التحليل — أعد المحاولة");
        return;
      }
      S.pollTimer = setTimeout(pollJob, 1100);
    } catch (e) {
      S.pollTimer = setTimeout(pollJob, 1800);
    }
  }

  function showResult(js) {
    const rInfo = js.room && js.room.ceilingHeight
      ? ` · ${js.room.extentX.toFixed(1)}×${js.room.extentZ.toFixed(1)}m · H${js.room.ceilingHeight.toFixed(2)}m`
      : "";
    $("resMeta").textContent = `NODES ${(js.particles || 0).toLocaleString("en-US")}`
      + (js.views ? ` · ${js.views} VIEWS` : "") + rInfo
      + (js.elapsedSec ? ` · ${js.elapsedSec.toFixed(1)}s` : "");
    $("worldFrame").src = js.worldUrl;
    show("result");
  }

  /* ---------------- wiring ---------------- */
  $("btnStart").addEventListener("click", async () => {
    $("btnStart").textContent = "… جاري تشغيل الكاميرا";
    try {
      await enableOrientation();
      await openCamera("environment");
      S.started = Date.now();
      show("live");
      if (!rafId) rafId = requestAnimationFrame(loop);
      setTimeout(() => toast("حرّك الهاتف ببطء · اضغط SCAN للبدء", 2600), 700);
    } catch (err) {
      $("btnStart").textContent = "◉ فتح الكاميرا والبدء";
      if (String(err.message).includes("NotAllowed") || String(err.name) === "NotAllowedError") {
        toast("تم رفض إذن الكاميرا — فعّله من إعدادات المتصفح", 3400);
      } else if (String(err.message) === "MEDIA_UNSUPPORTED") {
        toast("هذا المتصفح لا يدعم الكاميرا — استخدم زر رفع صورة", 3400);
      } else {
        toast("تعذّر فتح الكاميرا: " + (err.message || err.name), 3400);
      }
      $("btnUpload").focus();
    }
  });

  $("btnFlip").addEventListener("click", async () => {
    try { await openCamera(S.facing === "environment" ? "user" : "environment"); }
    catch (e) { toast("تعذّر تبديل الكاميرا"); }
  });
  $("btnTorch").addEventListener("click", () => setTorch(!S.torch));
  $("btnShutter").addEventListener("click", () => {
    if (S.mode === "room") {
      if (S.room.frames.length >= RMAX) { toast("بلغت الحد الأقصى — اضغط «بناء الغرفة»"); return; }
      if (!captureRoom()) toast("هذه الزاوية مصوّرة بالفعل — تحرّك قليلاً");
      return;
    }
    runScan();
  });

  $("btnRoom").addEventListener("click", async () => {
    const btn = $("btnRoom");
    const old = btn.innerHTML;
    btn.innerHTML = "… جاري تشغيل الكاميرا";
    try {
      await startRoomMode();
    } catch (err) {
      S.mode = "quick";
      $("roomPanel").classList.remove("on");
      btn.innerHTML = old;
      toast("تعذّر فتح الكاميرا: " + (err.message || err.name), 3400);
    }
  });

  document.querySelectorAll(".qChip").forEach(chip => chip.addEventListener("click", () => {
    document.querySelectorAll(".qChip").forEach(c => c.classList.toggle("active", c === chip));
    S.room.quality = chip.dataset.q;
    resetRoom();
    toast(chip.dataset.q === "room" ? "وضع الغرفة السريع — زوايا أقل، ثوانٍ معدودة"
        : chip.dataset.q === "pro" ? "PRO: 10–12 زاوية · عمق فائق · شبكة مائية"
        : "ULTRA: 8–9 زوايا بأقصى توكنز — أبطأ وأدقّ", 3000);
  }));

  $("btnRoomDone").addEventListener("click", async () => {
    if (S.room.frames.length < 2) { toast("التقط زاويتين على الأقل"); return; }
    S.capturing = false;
    if (S.stream) S.stream.getTracks().forEach(t => t.stop());
    await uploadRoom();
  });

  $("btnUpload").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const rd = new FileReader();
    rd.onload = () => { S.frames = [rd.result]; uploadFrames(); };
    rd.readAsDataURL(f);
  });

  $("btnRetry").addEventListener("click", async () => {
    $("btnRetry").style.display = "none";
    $("procLog").innerHTML = ""; $("procPct").textContent = "0%";
    S.jobId = null;
    if (S.mode !== "room") S.frames = [];
    try {
      await openCamera(S.facing); S.started = Date.now();
      if (S.mode === "room") $("roomPanel").classList.add("on");
      show("live");
    } catch (e) { show("intro"); }
  });

  $("btnOpen").addEventListener("click", () => { if (S.worldUrl) window.open(S.worldUrl, "_blank"); });
  $("btnMesh").addEventListener("click", () => { if (S.resultMesh) window.open(S.resultMesh, "_blank"); });
  $("btnPly").addEventListener("click", () => {
    if (!S.worldUrl) return;
    const target = S.worldUrl.replace(/_3d\.html$/, ".ply");
    window.open(target, "_blank");
  });
  $("btnAgain").addEventListener("click", async () => {
    clearTimeout(S.pollTimer);
    S.frames = []; S.jobId = null; S.worldUrl = null; S.coverage = 0;
    S.statusBase = "/api/pocket/status/"; S.mode = "quick";
    $("roomPanel").classList.remove("on");
    $("hint").style.display = "";
    $("dockHint").textContent = "6 SHOTS · AUTO-CAPTURE · METRIC 3D";
    $("shutterCnt").textContent = "SCAN";
    $("btnShutter").title = "";
    $("coverFill").style.height = "0%";
    $("coverArc").setAttribute("stroke-dasharray", "0 327");
    $("procLog").innerHTML = ""; $("thumbs").innerHTML = "";
    try { await openCamera(S.facing); S.started = Date.now(); show("live"); }
    catch (e) { show("intro"); }
  });

  window.addEventListener("beforeunload", () => {
    if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && S.stream) S.stream.getVideoTracks().forEach(t => { try { t.enabled = false; } catch (e) {} });
    else if (!document.hidden && S.stream) S.stream.getVideoTracks().forEach(t => { try { t.enabled = true; } catch (e) {} });
  });

  /* ---------- deep links: /scan?mode=room  ·  /scan?sim=1 ---------- */
  const QS = new URLSearchParams(location.search);
  if (QS.get("sim") === "1") {
    S.room.simulate = true;
    $("hint").textContent = "SIMULATION MODE — التغطية تُحسب زمنياً";
  }
  if (QS.get("mode") === "room" || QS.get("sim") === "1") {
    window.addEventListener("load", () => setTimeout(() => $("btnRoom").click(), 250));
  }

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => navigator.serviceWorker.register("/scan/sw.js").catch(() => {}));
  }
})();
</script>
</body>
</html>
"""


POCKET_MANIFEST = {
    "name": "LIDAR POCKET — مسح ثلاثي الأبعاد مباشر",
    "short_name": "LIDAR POCKET",
    "description": "امسح أي مكان بكاميرا هاتفك وحوّله إلى عالم نقاط ثلاثي الأبعاد تفاعلي.",
    "start_url": "/scan",
    "scope": "/scan",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": "#0d0e0a",
    "theme_color": "#1a1b17",
    "lang": "ar",
    "dir": "rtl",
    "icons": [
        {"src": "/scan/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"},
        {"src": "/scan/icon.svg", "sizes": "512x512", "type": "image/svg+xml", "purpose": "maskable"},
    ],
}

POCKET_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
<rect width="512" height="512" rx="96" fill="#16170f"/>
<rect x="52" y="52" width="408" height="408" rx="20" fill="#e6e3d8"/>
<g fill="#16170f">
  <circle cx="120" cy="150" r="9"/><circle cx="170" cy="150" r="9"/><circle cx="220" cy="150" r="9"/>
  <circle cx="270" cy="150" r="9"/><circle cx="320" cy="150" r="9"/><circle cx="370" cy="150" r="9"/>
  <circle cx="120" cy="205" r="9"/><circle cx="170" cy="205" r="9"/><circle cx="270" cy="205" r="9"/><circle cx="370" cy="205" r="9"/>
  <circle cx="120" cy="260" r="9"/><circle cx="220" cy="260" r="9"/><circle cx="270" cy="260" r="9"/><circle cx="320" cy="260" r="9"/>
</g>
<circle cx="256" cy="330" r="76" fill="none" stroke="#16170f" stroke-width="10" stroke-dasharray="6 12"/>
<path d="M256 288v84M214 330h84" stroke="#16170f" stroke-width="10"/>
<circle cx="256" cy="330" r="14" fill="#b4452a"/>
</svg>"""

POCKET_SERVICE_WORKER = """/* LIDAR POCKET service worker — offline shell only */
const CACHE = "pocket-v2";
const SHELL = ["/scan", "/scan/manifest.webmanifest", "/scan/icon.svg"];
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;
  if (url.pathname.startsWith("/api/")) return;
  e.respondWith(
    fetch(e.request).then((r) => {
      if (r.ok && (url.pathname === "/scan" || SHELL.includes(url.pathname))) {
        const copy = r.clone();
        caches.open(CACHE).then((c) => c.put(e.request, copy));
      }
      return r;
    }).catch(() => caches.match(e.request).then((m) => m || caches.match("/scan")))
  );
});
"""
