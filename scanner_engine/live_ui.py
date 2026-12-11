#!/usr/bin/env python3
"""
scanner_engine/live_ui.py
-------------------------
The LIVE capture page: the phone films the room and the 3-D world builds itself
on the phone screen while the engine reports what it has understood (floor,
ceiling, walls, dimensions, furniture).

Self-contained: WebGL2/WebGL1 renderer, no external scripts, no CDN — it works
from anywhere the studio is reachable (phone + QR).

Modes
  /live                 live capture from the phone camera
  /live?demo=1          replay of a recorded real session (no camera needed)
"""

LIVE_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover"/>
<meta name="theme-color" content="#07090c"/>
<meta name="apple-mobile-web-app-capable" content="yes"/>
<title>LIDAR LIVE — المكان يتشكّل أمامك</title>
<style>
  :root{
    --bg:#07090c; --panel:rgba(11,14,18,.82); --line:rgba(255,255,255,.11);
    --ink:#eef2f6; --dim:#8b97a6; --acc:#67e8a0; --acc2:#5ee0ff; --warn:#ffc857; --bad:#ff6b6b;
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  }
  *{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
  html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,"Noto Naskh Arabic",Tahoma,sans-serif;
    overscroll-behavior:none;overflow:hidden}
  #app{position:fixed;inset:0;display:flex;flex-direction:column}
  header{flex:none;display:flex;align-items:center;gap:8px;padding:10px 12px;
    background:linear-gradient(180deg,rgba(7,9,12,.96),rgba(7,9,12,.55));z-index:6;
    border-bottom:1px solid var(--line)}
  .brand{font-family:var(--mono);font-size:11px;letter-spacing:.16em;color:var(--dim)}
  .brand b{color:var(--ink);letter-spacing:.06em}
  .chip{margin-inline-start:auto;font-family:var(--mono);font-size:10px;letter-spacing:.1em;
    padding:4px 9px;border-radius:999px;border:1px solid var(--line);color:var(--dim);white-space:nowrap}
  .chip.live{color:#06120b;background:var(--acc);border-color:transparent;font-weight:700}
  .chip.lost{color:#1a0b0b;background:var(--warn);border-color:transparent;font-weight:700}
  .chip.err{color:#1a0b0b;background:var(--bad);border-color:transparent;font-weight:700}
  #stage{position:relative;flex:1;min-height:0;background:radial-gradient(circle at 50% 42%,#0d1219,#06080b 70%)}
  #gl{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none}
  #pip{position:absolute;inset-inline-start:10px;top:10px;width:96px;height:128px;border-radius:10px;
    overflow:hidden;border:1px solid var(--line);background:#000;z-index:4;display:none}
  #pip video{width:100%;height:100%;object-fit:cover;transform:scaleX(-1)}
  #pip .tag{position:absolute;inset-inline-start:0;bottom:0;font-family:var(--mono);font-size:8px;
    letter-spacing:.1em;padding:2px 5px;background:rgba(0,0,0,.6);color:var(--acc)}
  #hud{position:absolute;top:10px;inset-inline-end:10px;font-family:var(--mono);font-size:10px;
    line-height:1.7;color:var(--dim);text-align:end;z-index:4;pointer-events:none}
  #hud b{color:var(--ink);font-weight:600}
  #hint{position:absolute;left:0;right:0;top:44%;transform:translateY(-50%);text-align:center;
    font-size:15px;font-weight:600;color:#fff;text-shadow:0 2px 18px #000;padding:0 26px;z-index:5;
    pointer-events:none;line-height:1.7}
  #hint small{display:block;font-weight:400;font-size:12px;color:var(--dim);margin-top:6px;font-family:var(--mono)}
  #understand{position:absolute;inset-inline:8px;bottom:8px;z-index:5;background:var(--panel);
    border:1px solid var(--line);border-radius:14px;padding:10px 12px;backdrop-filter:blur(9px)}
  .uTop{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
  .uDims{font-size:19px;font-weight:700;letter-spacing:.01em}
  .uDims i{font-style:normal;color:var(--acc2)}
  .uSub{font-family:var(--mono);font-size:10.5px;color:var(--dim);letter-spacing:.04em}
  .uBar{position:relative;height:4px;border-radius:99px;background:rgba(255,255,255,.09);margin-top:8px;overflow:hidden}
  .uBar span{position:absolute;inset-block:0;inset-inline-start:0;width:0%;border-radius:99px;
    background:linear-gradient(90deg,var(--acc2),var(--acc));transition:width .5s ease}
  .uRow{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap}
  .pill{font-family:var(--mono);font-size:10px;padding:3px 8px;border-radius:999px;
    border:1px solid var(--line);color:var(--dim);white-space:nowrap}
  .pill.on{color:#07120c;background:var(--acc);border-color:transparent;font-weight:700}
  .pill.obj{color:#08121a;background:var(--acc2);border-color:transparent;font-weight:700}
  #logline{font-family:var(--mono);font-size:10px;color:var(--dim);margin-top:7px;min-height:13px;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  footer{flex:none;display:flex;gap:8px;padding:10px 12px calc(10px + env(safe-area-inset-bottom));
    background:rgba(7,9,12,.97);border-top:1px solid var(--line);z-index:7}
  button{appearance:none;border:1px solid var(--line);background:#11161d;color:var(--ink);
    font-family:-apple-system,system-ui,sans-serif;font-size:13px;font-weight:600;
    padding:12px 14px;border-radius:12px;flex:1;cursor:pointer}
  button.primary{background:var(--acc);color:#06120b;border-color:transparent}
  button.ghost{flex:0 0 auto;min-width:64px;color:var(--dim)}
  button:disabled{opacity:.45}
  #start{position:absolute;inset:0;z-index:20;display:flex;flex-direction:column;align-items:center;
    justify-content:center;gap:14px;padding:26px;text-align:center;background:rgba(6,8,11,.94)}
  #start h1{font-size:22px;margin:0;letter-spacing:.01em}
  #start p{margin:0;color:var(--dim);font-size:13px;line-height:1.85;max-width:330px}
  #start .go{padding:15px 30px;border-radius:14px;background:var(--acc);color:#06120b;
    font-size:16px;font-weight:800;border:0;flex:0 0 auto}
  #start .alt{background:transparent;color:var(--dim);font-size:12px;border:1px solid var(--line);flex:0 0 auto}
  #toast{position:absolute;left:50%;top:16px;transform:translate(-50%,-140%);z-index:30;
    background:#101922;border:1px solid var(--line);color:var(--ink);font-size:12px;
    padding:9px 15px;border-radius:99px;transition:transform .3s ease;max-width:88vw;text-align:center}
  #toast.on{transform:translate(-50%,0)}
  .spinner{width:34px;height:34px;border-radius:50%;border:2.5px solid rgba(255,255,255,.14);
    border-top-color:var(--acc);animation:sp 1s linear infinite}
  @keyframes sp{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="brand"><b>LIDAR LIVE</b> · المكان يتشكّل أمامك</div>
    <div class="chip" id="viewChip" style="margin-inline-start:8px; cursor:pointer">داخلي</div>
    <div class="chip" id="stateChip">جاهز</div>
  </header>

  <div id="stage">
    <canvas id="gl"></canvas>
    <div id="pip"><video id="cam" autoplay muted playsinline></video><span class="tag">الكاميرا</span></div>
    <div id="hud"></div>
    <div id="hint"></div>
    <div id="understand">
      <div class="uTop">
        <div class="uDims" id="uDims">— × —</div>
        <div class="uSub" id="uSub">بانتظار أول عمق…</div>
      </div>
      <div class="uBar"><span id="uFill"></span></div>
      <div class="uRow" id="uRow"></div>
      <div id="logline"></div>
    </div>
    <div id="start">
      <h1>امسح الغرفة بالفيديو مباشرة</h1>
      <p>صوّر وأنت تدور ببطء في المكان. المحرّك يبني العالم ثلاثي الأبعاد أمامك لحظة بلحظة، ويعرف الأرضية والسقف والجدران والأبعاد والأجسام داخل الغرفة.</p>
      <label class="uSub" for="camH" style="display:flex;gap:8px;align-items:center;color:var(--dim)">
        ارتفاع الهاتف عن الأرضية (م)
        <input id="camH" type="number" step="0.05" min="0.6" max="2.2" value="1.40"
               style="width:74px;background:#11161d;border:1px solid var(--line);color:var(--ink);
                      border-radius:9px;padding:7px 9px;font-family:var(--mono);font-size:13px"/>
      </label>
      <button class="go" id="btnStart">ابدأ التصوير</button>
      <button class="alt" id="btnDemo">شاهد عرضاً مسجّلاً</button>
      <div class="uSub" id="startInfo">يتطلب كاميرا + حسّاس حركة · يعمل داخل المتصفح</div>
    </div>
  </div>

  <footer>
    <button class="primary" id="btnRun">إيقاف</button>
    <button class="ghost" id="btnReset">تصفير</button>
    <button class="ghost" id="btnSave">حفظ العالم</button>
  </footer>
</div>
<div id="toast"></div>

<script>
"use strict";
/* ------------------------------------------------------------------ state */
const S = {
  running:false, demo:false, sid:null, t0:0, frames:0, sent:0, recv:0,
  pose:[0,0,0], yaw:0, pitch:0, roll:0, room:null, lastStatus:"idle",
  dev:{alpha:0, beta:90, gamma:0, has:false}, orientOK:false, useAbsolute:false,
  nPts:0, fps:0, tFps:0, cFps:0, err:"", log:[], busy:false, stream:null,
  view:{yaw:0, pitch:0.16, dist:3.6, cx:0, cy:0, cz:0, orbit:0},
  fwd:[0,0,-1], fp:true, lat:0, bootT:0, grid:null,
  camOn:false, deviceOriented:false
};
const $ = id => document.getElementById(id);
function toast(msg){ const t=$("toast"); t.textContent=msg; t.classList.add("on");
  clearTimeout(t._h); t._h=setTimeout(()=>t.classList.remove("on"), 2600); }
function say(msg){ S.log.unshift(msg); S.log=S.log.slice(0,6); $("logline").textContent=S.log[0]||""; }

/* ------------------------------------------------------------- renderer */
const canvas = $("gl");
const gl = canvas.getContext("webgl", {antialias:true, alpha:false, preserveDrawingBuffer:false})
        || canvas.getContext("experimental-webgl");
let dpr = Math.min(window.devicePixelRatio || 1, 2);
let progP, progL, bufPos, bufCol, bufLine, nPts = 0, nLine = 0;
const MAXP = 1400000;
let PX = new Float32Array(MAXP*3), PC = new Uint8Array(MAXP*3);
let LINE = new Float32Array(200*3);

const VS_P = `
attribute vec3 aPos; attribute vec3 aCol;
uniform mat4 uVP; uniform float uScale; uniform vec3 uEye;
varying vec3 vCol; varying float vFade;
void main(){
  vec4 cp = uVP * vec4(aPos, 1.0);
  float d = length(aPos - uEye);
  float sz = uScale / max(d, 0.15);
  gl_PointSize = clamp(sz, 1.4, 9.0);
  gl_Position = cp;
  vCol = aCol;
  vFade = clamp(1.35 - d * 0.10, 0.20, 1.0);
}`;
const FS_P = `
precision mediump float;
varying vec3 vCol; varying float vFade;
void main(){
  vec2 q = gl_PointCoord - 0.5;
  if (dot(q,q) > 0.25) discard;
  vec3 c = vCol * (0.92 + 0.35 * vFade);
  gl_FragColor = vec4(c * vFade, 1.0);
}`;
const VS_L = `attribute vec3 aPos; uniform mat4 uVP; void main(){ gl_Position = uVP * vec4(aPos,1.0); }`;
const FS_L = `precision mediump float; uniform vec4 uCol; void main(){ gl_FragColor = uCol; }`;

function sh(t, src){
  const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
  if(!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.warn(gl.getShaderInfoLog(s));
  return s;
}
function prog(vs, fs){
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  return p;
}
function initGL(){
  if(!gl){ $("hint").textContent = "متصفحك لا يدعم WebGL"; return; }
  progP = prog(VS_P, FS_P); progL = prog(VS_L, FS_L);
  bufPos = gl.createBuffer(); bufCol = gl.createBuffer(); bufLine = gl.createBuffer();
  gl.disable(gl.DEPTH_TEST);
  gl.clearColor(0.027,0.035,0.047,1);
}
function resize(){
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || window.innerWidth;
  const h = canvas.clientHeight || window.innerHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  gl && gl.viewport(0,0,canvas.width,canvas.height);
}
window.addEventListener("resize", resize);

/* --------- tiny mat4 (column-major, WebGL) --------- */
function mIdent(){ return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function mMul(a,b){
  const o = new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++){
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }
  return o;
}
function mPersp(fovy, aspect, near, far){
  const f = 1/Math.tan(fovy/2), nf = 1/(near-far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function mLookAt(eye, ctr, up){
  let z = [eye[0]-ctr[0], eye[1]-ctr[1], eye[2]-ctr[2]];
  let zl = Math.hypot(z[0],z[1],z[2]) || 1; z = z.map(v=>v/zl);
  let x = [up[1]*z[2]-up[2]*z[1], up[2]*z[0]-up[0]*z[2], up[0]*z[1]-up[1]*z[0]];
  let xl = Math.hypot(x[0],x[1],x[2]) || 1; x = x.map(v=>v/xl);
  const y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]];
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]),
    -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
    -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1]);
}

/* --------- geometry helpers for the detected room --------- */
function roomLines(room){
  // rectangle corners in the Manhattan frame → world
  const w2 = (room.width||0)/2, d2 = (room.depth||0)/2;
  const a = (room.axisYaw||0) * Math.PI/180;
  const ca = Math.cos(-a), sa = Math.sin(-a);          // Rz rows, same as the engine
  const cx = room.center ? room.center[0] : (S.pose[0]||0);
  const cz = room.center ? room.center[1] : (S.pose[2]||0);
  const map = (mx,mz) => [mx*ca - mz*sa + cx, mx*sa + mz*ca + cz];  // p_man @ Rz
  const c = [map(-w2,-d2), map(w2,-d2), map(w2,d2), map(-w2,d2)];
  const fy = room.floorY, cy = room.ceilY;
  const out = [];
  for(let i=0;i<4;i++){
    const p = c[i], q = c[(i+1)%4];
    out.push(p[0],fy,p[1], q[0],fy,q[1]);     // floor ring
    out.push(p[0],cy,p[1], q[0],cy,q[1]);     // ceiling ring
    out.push(p[0],fy,p[1], p[0],cy,p[1]);     // verticals
  }
  return new Float32Array(out);
}

function axesLines(){
  const o = [S.pose[0]||0, S.pose[1]||0, S.pose[2]||0], L = 0.45;
  return new Float32Array([o[0],o[1],o[2], o[0]+L,o[1],o[2],
                           o[0],o[1],o[2], o[0],o[1]+L,o[2],
                           o[0],o[1],o[2], o[0],o[1],o[2]-L]);
}
function draw(){
  requestAnimationFrame(draw);
  if(!gl || !progP) return;
  gl.clear(gl.COLOR_BUFFER_BIT);

  const aspect = canvas.width / Math.max(canvas.height,1);
  const v = S.view;
  let eye, ctr;
  if(S.fp && S.live){
    // first person: you look through the phone and the world turns with it
    eye = [S.pose[0], S.pose[1], S.pose[2]];
    const f = S.fwd, L = Math.hypot(f[0],f[1],f[2]) || 1;
    ctr = [eye[0] + f[0]/L*3.0, eye[1] + f[1]/L*3.0, eye[2] + f[2]/L*3.0];
  } else {
    eye = [v.cx + Math.sin(v.yaw)*Math.cos(v.pitch)*v.dist,
           v.cy + Math.sin(v.pitch)*v.dist,
           v.cz + Math.cos(v.yaw)*Math.cos(v.pitch)*v.dist];
    ctr = [v.cx, v.cy, v.cz];
  }
  const V = mLookAt(eye, ctr, [0,1,0]);
  const P = mPersp(1.22, aspect, 0.05, 160);
  const VP = mMul(P, V);

  if(nPts > 0){
    gl.useProgram(progP);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
    gl.bufferData(gl.ARRAY_BUFFER, PX.subarray(0, nPts*3), gl.DYNAMIC_DRAW);
    const lp = gl.getAttribLocation(progP, "aPos");
    gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufCol);
    gl.bufferData(gl.ARRAY_BUFFER, PC.subarray(0, nPts*3), gl.DYNAMIC_DRAW);
    const lc = gl.getAttribLocation(progP, "aCol");
    gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(progP, "uVP"), false, VP);
    gl.uniform1f(gl.getUniformLocation(progP, "uScale"), 0.62 * canvas.height / 520);
    gl.uniform3fv(gl.getUniformLocation(progP, "uEye"), new Float32Array(eye));
    gl.drawArrays(gl.POINTS, 0, nPts);
  }
  if(nLine === 0){
    LINE = axesLines(); nLine = 6;
  }
  if(nLine > 0){
    gl.useProgram(progL);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufLine);
    gl.bufferData(gl.ARRAY_BUFFER, LINE.subarray(0, nLine*3), gl.DYNAMIC_DRAW);
    const lp = gl.getAttribLocation(progL, "aPos");
    gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(progL, "uVP"), false, VP);
    gl.uniform4f(gl.getUniformLocation(progL, "uCol"), 0.40, 0.90, 1.0, 0.62);
    gl.drawArrays(gl.LINES, 0, nLine);
  }
}

/* ------------------------------------------------- point batch decoding */
function b64ToBytes(b64){
  const bin = atob(b64);
  const n = bin.length, out = new Uint8Array(n);
  for(let i=0;i<n;i++) out[i] = bin.charCodeAt(i);
  return out;
}
function addBatch(batch){
  if(!batch || !batch.b64) return 0;
  const bytes = b64ToBytes(batch.b64);
  const dv = new DataView(bytes.buffer);
  const ox = dv.getFloat32(0,true), oy = dv.getFloat32(4,true), oz = dv.getFloat32(8,true);
  const n = batch.n | (dv.getInt32(12,true) ? 0 : 0);
  const cnt = n || Math.floor((bytes.length - 12) / 9);
  if(!cnt) return 0;
  const qOff = 12, cOff = 12 + cnt*6;
  let added = 0;
  for(let i=0;i<cnt;i++){
    if(nPts >= MAXP) break;
    const x = dv.getInt16(qOff + i*6, true)/1000 + ox;
    const y = dv.getInt16(qOff + i*6 + 2, true)/1000 + oy;
    const z = dv.getInt16(qOff + i*6 + 4, true)/1000 + oz;
    PX[nPts*3] = x; PX[nPts*3+1] = y; PX[nPts*3+2] = z;
    PC[nPts*3] = bytes[cOff+i*3]; PC[nPts*3+1] = bytes[cOff+i*3+1]; PC[nPts*3+2] = bytes[cOff+i*3+2];
    nPts++; added++;
  }
  S.nPts = nPts;
  return added;
}

/* --------------------------------------------------- understanding panel */
function pct(v){ return Math.round((v||0)*100) + "%"; }
function drawRoom(room){
  if(!room) return;
  S.room = room;
  const ok = room.ok;
  $("uDims").innerHTML = ok
    ? `${room.width.toFixed(2)} × ${room.depth.toFixed(2)} <i>م</i> · ارتفاع ${room.height.toFixed(2)}`
    : "— × —";
  $("uSub").textContent = ok
    ? `المساحة ${room.area.toFixed(1)} م² · المحيط ${room.perimeter.toFixed(1)} م · ${room.walls} جدران`
    : "جارٍ فهم المكان…";
  $("uFill").style.width = pct(room.coverage);
  const rows = [];
  if(ok){
    rows.push(`<span class="pill on">أرضية ${room.floorY.toFixed(2)} م</span>`);
    rows.push(`<span class="pill on">سقف ${room.ceilY.toFixed(2)} م</span>`);
    rows.push(`<span class="pill">تغطية ${pct(room.coverage)}</span>`);
    (room.objects||[]).slice(0,3).forEach((o,i)=>{
      const d = o.size.map(v=>v.toFixed(2)).join("×");
      rows.push(`<span class="pill obj">جسم ${i+1}: ${d} م</span>`);
    });
    if(!(room.objects||[]).length) rows.push(`<span class="pill">لا أجسام بارزة</span>`);
  } else {
    rows.push(`<span class="pill">أدِر الهاتف ببطء حولك</span>`);
  }
  $("uRow").innerHTML = rows.join("");
  const ln = roomLines(room);
  if(ln.length){
    LINE = ln; nLine = ln.length/3;
    if(nLine > 200){ nLine = 200; }
  }
}
function setStatus(st){
  S.lastStatus = st;
  const c = $("stateChip");
  const map = {
    initialising:["جارٍ إنشاء العالم…","live"], tracking:["تتبّع مثبّت","live"],
    relocalised:["إعادة تموضع","live"], coasting:["تقدير الحركة","lost"],
    relocating:["أعيد التوجيه…","lost"], idle:["جاهز",""], error:["خطأ","err"]
  };
  const m = map[st] || [st,""];
  c.textContent = m[0]; c.className = "chip " + m[1];
}

/* --------------------------------------------------------- camera + gyro */
function onOrient(e){
  if(e.alpha == null && e.webkitCompassHeading == null) return;
  S.orientOK = true;
  const a = (e.webkitCompassHeading != null) ? e.webkitCompassHeading : e.alpha;
  S.dev.alpha = a == null ? 0 : a;
  S.dev.beta = (e.beta == null ? 90 : e.beta);
  S.dev.gamma = (e.gamma == null ? 0 : e.gamma);
  S.dev.has = true;
  S.yaw = S.dev.alpha; S.pitch = S.dev.beta; S.roll = S.dev.gamma;
}
async function enableOrientation(){
  try{
    if(typeof DeviceOrientationEvent !== "undefined" &&
       typeof DeviceOrientationEvent.requestPermission === "function"){
      const r = await DeviceOrientationEvent.requestPermission();
      if(r !== "granted") return false;
    }
  }catch(err){}
  window.addEventListener("deviceorientationabsolute", onOrient, true);
  window.addEventListener("deviceorientation", onOrient, true);
  return true;
}
async function enableCamera(){
  try{
    S.stream = await navigator.mediaDevices.getUserMedia({
      audio:false,
      video:{ facingMode:{ideal:"environment"}, width:{ideal:1280}, height:{ideal:720} }
    });
    const v = $("cam"); v.srcObject = S.stream;
    await v.play().catch(()=>{});
    $("pip").style.display = "block";
    S.camOn = true;
    return true;
  }catch(err){
    toast("تعذّر فتح الكاميرا: " + (err.message||err.name));
    return false;
  }
}
const frameCanvas = document.createElement("canvas");
frameCanvas.width = 560; frameCanvas.height = 420;
const fctx = frameCanvas.getContext("2d");
function grabFrame(){
  const v = $("cam");
  if(!v || !v.videoWidth) return null;
  const ar = v.videoWidth / v.videoHeight;
  const W = 560, H = Math.round(W / ar);
  if(frameCanvas.width !== W || frameCanvas.height !== H){ frameCanvas.width = W; frameCanvas.height = H; }
  fctx.drawImage(v, 0, 0, W, H);
  return frameCanvas.toDataURL("image/jpeg", 0.64);
}

/* ------------------------------------------------------------- session IO */
async function api(path, body){
  const r = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? {"Content-Type":"application/json"} : {},
    body: body ? JSON.stringify(body) : undefined
  });
  const js = await r.json().catch(()=>({}));
  if(!r.ok) throw new Error(js.error || ("HTTP " + r.status));
  return js;
}
async function startSession(){
  const ch = parseFloat(($("camH") && $("camH").value) || "1.40");
  const js = await api("/api/live/start", {camHeight: isFinite(ch) ? ch : 1.40});
  S.sid = js.sessionId;
  return js;
}
async function sendFrame(){
  if(S.busy) return;
  const durl = grabFrame();
  if(!durl) return;
  S.busy = true; S.sent++;
  const tReq = performance.now();
  try{
    const js = await api("/api/live/frame", {
      session:S.sid, image:durl,
      alpha:S.dev.alpha, beta:S.dev.beta, gamma:S.dev.gamma
    });
    S.recv++;
    S.lat = Math.round(performance.now() - tReq);
    if(js.added) addBatch(js.added);
    if(js.fwd) S.fwd = js.fwd;
    if(js.pose){ S.pose = js.pose; S.view.cx = js.pose[0]; S.view.cy = js.pose[1]; S.view.cz = js.pose[2]; }
    if(js.yaw != null){ S.view.yaw = (js.yaw*Math.PI/180) + Math.PI; }
    drawRoom(js.room);
    setStatus(js.status);
    $("hud").innerHTML =
      `نقاط <b>${(js.map||0).toLocaleString("en")}</b><br/>` +
      `إطارات <b>${js.kf||0}</b> · ${(js.fps||0).toFixed(1)}/ث<br/>` +
      `مثبّتات <b>${js.inliers||0}</b> · <b>${S.lat}ms</b>` +
      (js.scale && Math.abs(js.scale-1) > 0.01 ? `<br/>مقياس <b>×${js.scale.toFixed(2)}</b>` : "");
    if(js.boot){
      S.bootT = S.bootT || performance.now();
      const secs = ((performance.now() - S.bootT)/1000).toFixed(1);
      $("hint").innerHTML = `جارٍ بناء أول طبقة عمق…<small>${secs} ث · المحرّك يعمل في الخلفية</small>`;
    } else {
      S.bootT = 0;
      if(js.err){
        $("hint").innerHTML = "تعذّر إطار العمق<small>" + js.err + "</small>";
      } else if(js.status === "relocating" || js.status === "coasting"){
        $("hint").innerHTML = "حرّك الهاتف ببطء أكثر<small>المحرّك يعيد التوجيه داخل الخريطة</small>";
      } else {
        $("hint").innerHTML = "";
      }
    }
    (js.log||[]).slice(0,1).forEach(l=>{ if(l !== S.log[0]) say(l); });
    S.err = "";
  }catch(err){
    S.err = err.message;
    setStatus("error");
    $("hint").innerHTML = "انقطع الاتصال<small>" + err.message + "</small>";
  }finally{ S.busy = false; }
}
let pumpT = null;
function pump(){
  if(!S.running) return;
  sendFrame();
  // adaptive: keep ~3-6 fps on a phone link without queueing frames
  const gap = S.lat > 700 ? 450 : S.lat > 350 ? 220 : 90;
  pumpT = setTimeout(pump, gap);
}
function tickFps(){
  const now = performance.now();
  if(!S.tFps){ S.tFps = now; S.cFps = S.recv; }
  else if(now - S.tFps > 1000){
    S.fps = (S.recv - S.cFps) * 1000 / (now - S.tFps);
    S.tFps = now; S.cFps = S.recv;
  }
  if(S.demo && S.running) demoStep();
  setTimeout(tickFps, 250);
}

/* --------------------------------------------------------------- run/pause */
async function beginLive(){
  $("start").style.display = "none";
  S.live = true;
  const cam = await enableCamera();
  await enableOrientation();
  if(!cam){ $("start").style.display = "flex"; return; }
  try{
    await startSession();
  }catch(err){ toast("تعذّر بدء الجلسة: " + err.message); $("start").style.display="flex"; return; }
  S.demo = false; S.running = true; S.frames = 0; S.sent = 0; S.recv = 0;
  setStatus("initialising");
  say("بدأت الجلسة — ابدأ الدوران ببطء");
  $("btnRun").textContent = "إيقاف";
  pump();
}
function pauseLive(){
  S.running = false;
  if(pumpT) clearTimeout(pumpT);
  setStatus(S.sid ? "idle" : "idle");
  $("btnRun").textContent = "متابعة";
}
async function resetLive(){
  pauseLive();
  if(S.sid){ try{ await api("/api/live/reset", {session:S.sid}); }catch(e){} }
  S.sid = null; nPts = 0; nLine = 0; S.nPts = 0; S.recv = 0; S.sent = 0;
  PX = new Float32Array(MAXP*3); PC = new Uint8Array(MAXP*3);
  S.room = null;
  $("uDims").textContent = "— × —"; $("uSub").textContent = "بانتظار أول عمق…";
  $("uFill").style.width = "0%"; $("uRow").innerHTML = ""; $("hud").innerHTML = "";
  $("hint").innerHTML = ""; $("logline").textContent = "";
  $("btnRun").textContent = "إيقاف";
  toast("تم التصفير");
}
async function saveWorld(){
  if(!S.sid){ toast("لا توجد جلسة بعد"); return; }
  toast("جارٍ تجهيز العالم…");
  try{
    const js = await api("/api/live/finish", {session:S.sid});
    if(js.worldUrl){
      window.open(js.worldUrl, "_blank");
      toast("تم حفظ العالم: " + (js.points||0).toLocaleString("en") + " نقطة");
    } else { toast(js.message || "تعذّر الحفظ"); }
  }catch(err){ toast("فشل الحفظ: " + err.message); }
}

/* ------------------------------------------------------------------ demo */
let DEMO = null, demoI = 0, demoAcc = 0;
async function loadDemo(){
  $("start").style.display = "none";
  if(!DEMO){
    try{ DEMO = await (await fetch("/live/demo.json")).json(); }
    catch(err){ toast("تعذّر تحميل العرض"); $("start").style.display = "flex"; return; }
  }
  S.demo = true; S.running = true; S.live = false; demoI = 0; demoAcc = 0;
  nPts = 0; S.nPts = 0; LINE = new Float32Array(200*3); nLine = 0;
  $("btnRun").textContent = "إيقاف";
  say("عرض مسجّل: غرفة 4.0 × 4.8 م تُمسح بالفيديو");
}
function demoStep(){
  if(!DEMO || demoI >= DEMO.steps.length){ pauseLive(); toast("انتهى العرض المسجّل"); return; }
  const st = DEMO.steps[demoI++];
  addBatch(st.added);
  if(st.pose){ S.pose = st.pose; S.view.cx = st.pose[0]; S.view.cy = st.pose[1]; S.view.cz = st.pose[2]; }
  S.view.yaw += 0.012;
  drawRoom(st.room);
  setStatus(st.status);
  $("hud").innerHTML = `نقاط <b>${nPts.toLocaleString("en")}</b><br/>إطارات <b>${st.kf||0}</b><br/>` +
    `مثبّتات <b>${st.inliers||0}</b>`;
  $("hint").innerHTML = "";
}

/* ------------------------------------------------------------------ wire */
$("btnStart").addEventListener("click", beginLive);
$("btnDemo").addEventListener("click", loadDemo);
$("btnRun").addEventListener("click", ()=>{
  if(S.demo){ if(S.running) pauseLive(); else { S.running = true; $("btnRun").textContent="إيقاف"; } return; }
  if(!S.sid){ beginLive(); return; }
  if(S.running){ pauseLive(); } else {
    S.running = true; $("btnRun").textContent = "إيقاف"; pump();
  }
});
$("viewChip").addEventListener("click", ()=>{
  S.fp = !S.fp;
  $("viewChip").textContent = S.fp ? "داخلي" : "خارجي";
});
$("btnReset").addEventListener("click", resetLive);
$("btnSave").addEventListener("click", saveWorld);
canvas.addEventListener("touchmove", ev=>{
  if(ev.touches.length === 1){ return; }
  ev.preventDefault();
}, {passive:false});

/* auto-start the demo when asked for, otherwise wait for the tap */
initGL(); resize(); draw(); tickFps();
const qs = new URLSearchParams(location.search);
if(qs.get("demo") === "1"){ setTimeout(loadDemo, 250); }
else {
  $("startInfo").textContent = "iOS: اسمح بالوصول للحركة عند الطلب · أندرويد: يعمل مباشرة";
  /* start the engine process + model load now, so the first depth layer is
     ready by the time the user has tapped the button and allowed the camera */
  api("/api/live/ping", {warm:1}).catch(()=>{});
}
/* keep the view centred on the camera pose while capturing */
setInterval(()=>{
  if(!S.running) return;
  if(S.room && S.room.ok){
    S.view.cx = S.pose[0]; S.view.cz = S.pose[2];
    S.view.cy = (S.room.floorY + S.room.ceilY)/2;
    S.view.dist = Math.min(7.5, Math.max(2.2, 0.55 * Math.max(S.room.width, S.room.depth)));
  }
}, 900);
</script>
</body>
</html>
"""
