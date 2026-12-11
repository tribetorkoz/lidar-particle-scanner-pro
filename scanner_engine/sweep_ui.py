#!/usr/bin/env python3
"""
scanner_engine/sweep_ui.py
--------------------------
واجهة **المسح الثابت** (SWEEP): تثبّت الهاتف في مكانه، والمحرّك يتوسّع في المشهد
مربّعاً مربّعاً حتى يغطّي كل ما تراه الكاميرا.

الصفحة تُرسل الإطارات إلى ``/api/sweep/frame`` (~5/ث) وتستقبل:
  * ``added``    دفعة نقاط جديدة (تُضاف للعرض مباشرة)
  * ``zones``    حالة كل مربّع (0 منتظر · 1 جارٍ · 2 تمّ)
  * ``coverage`` نسبة التغطية · ``level`` مستوى التفصيل الحالي
  * ``room``     تفسير المكان (أرضية/سقف/جدران/مساحة/أجسام)
"""

SWEEP_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>LIDAR SWEEP — مسح ثابت متوسّع</title>
<style>
  :root{
    --bg:#06080b; --panel:rgba(13,17,22,.90); --line:#1d2733; --ink:#e8f1f6;
    --dim:#7d8b99; --acc:#5ef0a8; --acc2:#57c8ff; --bad:#ff7a6b; --warn:#ffc861;
    --mono:ui-monospace,SFMono-Regular,Menlo,monospace;
  }
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);
    font-family:-apple-system,system-ui,"Segoe UI",Tahoma,sans-serif;overflow:hidden}
  #app{display:flex;flex-direction:column;height:100vh;height:100dvh}
  header{flex:none;display:flex;align-items:center;gap:8px;padding:9px 12px;
    border-bottom:1px solid var(--line);background:rgba(7,9,12,.94);z-index:8}
  .brand{font-family:var(--mono);font-size:11px;letter-spacing:.16em;color:var(--ink)}
  .brand b{color:var(--acc)}
  .spacer{flex:1}
  .chip{font-family:var(--mono);font-size:10px;padding:4px 9px;border-radius:999px;
    border:1px solid var(--line);color:var(--dim);white-space:nowrap}
  .chip.live{color:#06120b;background:var(--acc);border-color:transparent;font-weight:700}
  .chip.lost{color:#1a1206;background:var(--warn);border-color:transparent;font-weight:700}
  .chip.err{color:#1a0b0b;background:var(--bad);border-color:transparent;font-weight:700}
  #stage{position:relative;flex:1;min-height:0;background:radial-gradient(circle at 50% 42%,#0d1219,#06080b 70%)}
  #gl{position:absolute;inset:0;width:100%;height:100%;display:block}
  #pip{position:absolute;inset-inline-start:10px;top:10px;width:112px;height:150px;border-radius:10px;
    overflow:hidden;border:1px solid var(--line);background:#000;z-index:4;display:none}
  #pip video{width:100%;height:100%;object-fit:cover;transform:scaleX(-1)}
  #tiles{position:absolute;inset:0;display:grid;gap:2px;padding:2px}
  .tile{border:1px solid rgba(255,255,255,.22);border-radius:3px;background:rgba(255,255,255,.04)}
  .tile.run{background:rgba(87,200,255,.30);border-color:var(--acc2)}
  .tile.done{background:rgba(94,240,168,.34);border-color:var(--acc)}
  #hud{position:absolute;top:10px;inset-inline-end:10px;font-family:var(--mono);font-size:10px;
    line-height:1.75;color:var(--dim);text-align:end;z-index:4;pointer-events:none}
  #hud b{color:var(--ink);font-weight:600}
  #hint{position:absolute;left:0;right:0;top:42%;transform:translateY(-50%);text-align:center;
    font-size:15px;font-weight:600;color:#fff;text-shadow:0 2px 18px #000;padding:0 26px;z-index:5;
    pointer-events:none;line-height:1.7}
  #hint small{display:block;font-weight:400;font-size:12px;color:var(--dim);margin-top:6px;font-family:var(--mono)}
  #understand{position:absolute;inset-inline:8px;bottom:8px;z-index:5;background:var(--panel);
    border:1px solid var(--line);border-radius:14px;padding:10px 12px;backdrop-filter:blur(9px)}
  .uTop{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
  .uDims{font-size:19px;font-weight:700}
  .uDims i{font-style:normal;color:var(--acc2)}
  .uSub{font-family:var(--mono);font-size:10.5px;color:var(--dim);letter-spacing:.04em}
  .uBar{position:relative;height:4px;border-radius:99px;background:rgba(255,255,255,.09);margin-top:8px;overflow:hidden}
  .uBar span{position:absolute;inset-block:0;inset-inline-start:0;width:0%;border-radius:99px;
    background:linear-gradient(90deg,var(--acc2),var(--acc));transition:width .45s ease}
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
    font-family:inherit;font-size:13px;font-weight:600;padding:12px 14px;border-radius:12px;flex:1;cursor:pointer}
  button.primary{background:var(--acc);color:#06120b;border-color:transparent}
  button.ghost{flex:0 0 auto;min-width:66px;color:var(--dim)}
  button:disabled{opacity:.4}
  #start{position:absolute;inset:0;z-index:20;display:flex;flex-direction:column;align-items:center;
    justify-content:center;gap:14px;padding:26px;text-align:center;background:rgba(6,8,11,.95)}
  #start h1{font-size:21px;margin:0}
  #start p{margin:0;color:var(--dim);font-size:13px;line-height:1.9;max-width:340px}
  #start .row{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--dim)}
  #start input{width:74px;padding:9px;border-radius:9px;border:1px solid var(--line);
    background:#0d1219;color:var(--ink);font-family:var(--mono);font-size:14px;text-align:center}
  #start .go{padding:15px 32px;border-radius:14px;background:var(--acc);color:#06120b;
    font-size:16px;font-weight:800;border:0;flex:0 0 auto}
  #toast{position:absolute;left:50%;top:16px;transform:translate(-50%,-140%);z-index:30;
    background:#101922;border:1px solid var(--line);color:var(--ink);font-size:12px;
    padding:9px 15px;border-radius:99px;transition:transform .3s ease;max-width:88vw;text-align:center}
  #toast.on{transform:translate(-50%,0)}
  .spinner{width:32px;height:32px;border-radius:50%;border:2.5px solid rgba(255,255,255,.14);
    border-top-color:var(--acc);animation:sp 1s linear infinite}
  @keyframes sp{to{transform:rotate(360deg)}}
  #calWrap{position:fixed;inset:0;background:rgba(4,7,12,.93);display:none;
    align-items:center;justify-content:center;z-index:60;padding:10px}
  .calcard{max-width:min(96vw,760px);background:#0b1119;border:1px solid #1e2a3a;
    border-radius:14px;padding:12px;display:flex;flex-direction:column;gap:8px}
  .calcard b{font-size:14px;color:#cfe3ff}
  .calcard p{margin:0;font-size:12px;color:#8fa6c2;line-height:1.5}
  #calCv{max-width:100%;max-height:58vh;border-radius:10px;background:#000;
    touch-action:none;cursor:crosshair}
  .calrow{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;color:#9fb4cd}
  .calrow input{width:96px;background:#0f1722;border:1px solid #24334a;color:#e8f1ff;
    border-radius:8px;padding:7px 9px;font:inherit}
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="brand">LIDAR <b>SWEEP</b></div>
    <span class="chip" id="lvlChip">مستوى 1</span>
    <div class="spacer"></div>
    <span class="chip" id="covChip">0%</span>
    <span class="chip" id="stateChip">جاهز</span>
  </header>

  <div id="stage">
    <canvas id="gl"></canvas>
    <div id="pip"><video id="cam" autoplay muted playsinline></video><div id="tiles"></div></div>
    <div id="hud"></div>
    <div id="hint"></div>
    <div id="understand">
      <div class="uTop">
        <div class="uDims" id="uDims">— × —</div>
        <div class="uSub" id="uSub">بانتظار تثبيت الكاميرا…</div>
      </div>
      <div class="uBar"><span id="uFill"></span></div>
      <div class="uRow" id="uRow"></div>
      <div id="logline"></div>
    </div>

    <div id="start">
      <div class="brand" style="letter-spacing:.22em; font-size:12px; color:var(--acc)">SWEEP · مسح ثابت متوسّع</div>
      <h1>ثبّت الهاتف… ودَعه يمسح كل ما تراه</h1>
      <p>ضع الهاتف على حامل أو طاولة بلا تحريك. يثبّت المحرّك الوضعية من حسّاس الحركة،
         ثم يمسح المنظر <b>مربّعاً مربّعاً</b> ويزيد التفصيل في كل مربّع حتى يغطّي المشهد كاملاً.</p>
      <div class="row">ارتفاع الكاميرا عن الأرضية <input id="camH" type="number" step="0.05" min="0.4" max="2.2" value="1.40" /> متر</div>
      <button class="go" id="btnStart">ابدأ المسح الثابت</button>
      <div class="uSub" id="startInfo">يتطلب كاميرا + حسّاس اتجاه · يعمل داخل المتصفح</div>
    </div>

    <div id="toast"></div>
  </div>

  <footer>
    <button class="primary" id="btnRun">إيقاف</button>
    <button class="ghost" id="btnExpand" disabled>توسيع</button>
    <button class="ghost" id="btnSave" disabled>حفظ</button>
    <button class="ghost" id="btnCalib" disabled title="عايِر بمقياس حقيقي: نقرة على طرفَي جسمٍ طوله معروف (باب، شريط قياس) + الطول بالأمتار">معايرة</button>
  </footer>
  <div id="calWrap">
    <div class="calcard">
      <b>معايرة بمقياس حقيقي</b>
      <p id="calHint">المس طرفاً أول لجسمٍ تعرف طوله (عرض باب، شريط قياس) ثم الطرف الثاني.</p>
      <canvas id="calCv"></canvas>
      <div class="calrow">
        <span>الطول الحقيقي</span>
        <input id="calM" type="number" step="0.001" min="0.05" max="200" placeholder="0.800">
        <span>متر</span>
        <button class="primary" id="calGo">عايِر الآن</button>
        <button class="ghost" id="calX">إلغاء</button>
      </div>
    </div>
  </div>
</div>

<script>
"use strict";
const $ = id => document.getElementById(id);
const S = {
  sid:null, running:false, pose:[0,1.4,0], fwd:[0,0,-1], room:null,
  dev:{alpha:0, beta:90, gamma:0}, yaw:0, pitch:0, roll:0, orientOK:false,
  nPts:0, lastStatus:"idle", lat:0, level:0, zones:[], cov:0, video:null,
  view:{yaw:0.6, pitch:0.42, dist:4.2, cx:0, cy:1.2, cz:0}, log:[]
};

/* ------------------------------------------------------------- renderer */
const canvas = $("gl");
const gl = canvas.getContext("webgl", {antialias:true, alpha:false})
        || canvas.getContext("experimental-webgl");
let dpr = Math.min(window.devicePixelRatio || 1, 2);
let progP, progL, bufPos, bufCol, bufLine, nPts = 0, nLine = 0;
const MAXP = 1400000;
let PX = new Float32Array(MAXP*3), PC = new Uint8Array(MAXP*3);
let LINE = new Float32Array(400*3);

const VS_P = `
attribute vec3 aPos; attribute vec3 aCol;
uniform mat4 uVP; uniform float uScale; uniform vec3 uEye;
varying vec3 vCol; varying float vFade;
void main(){
  vec4 cp = uVP * vec4(aPos, 1.0);
  float d = length(aPos - uEye);
  gl_PointSize = clamp(uScale / max(d, 0.15), 1.6, 10.0);
  gl_Position = cp; vCol = aCol; vFade = clamp(1.45 - d*0.045, 0.35, 1.0);
}`;
const FS_P = `
precision mediump float; varying vec3 vCol; varying float vFade;
void main(){
  vec2 q = gl_PointCoord - 0.5;
  if (dot(q,q) > 0.25) discard;
  gl_FragColor = vec4(vCol * (0.92 + 0.35*vFade) * max(vFade, 0.55), 1.0);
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
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p); return p;
}
function initGL(){
  if(!gl){ $("hint").textContent = "متصفحك لا يدعم WebGL"; return; }
  progP = prog(VS_P, FS_P); progL = prog(VS_L, FS_L);
  bufPos = gl.createBuffer(); bufCol = gl.createBuffer(); bufLine = gl.createBuffer();
  gl.disable(gl.DEPTH_TEST); gl.clearColor(0.027,0.035,0.047,1);
}
function resize(){
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
  canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
  gl && gl.viewport(0,0,canvas.width,canvas.height);
}
window.addEventListener("resize", resize);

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

function roomLines(room){
  if(!room || !room.ok) return axesLines();
  const w2 = (room.width||0)/2, d2 = (room.depth||0)/2;
  const a = (room.axisYaw||0)*Math.PI/180;
  const ca = Math.cos(-a), sa = Math.sin(-a);
  const cx = room.center ? room.center[0] : 0;
  const cz = room.center ? room.center[1] : 0;
  const map = (mx,mz) => [mx*ca - mz*sa + cx, mx*sa + mz*ca + cz];
  const c = [map(-w2,-d2), map(w2,-d2), map(w2,d2), map(-w2,d2)];
  const fy = room.floorY, cy = room.ceilY, out = [];
  for(let i=0;i<4;i++){
    const p = c[i], q = c[(i+1)%4];
    out.push(p[0],fy,p[1], q[0],fy,q[1]);
    out.push(p[0],cy,p[1], q[0],cy,q[1]);
    out.push(p[0],fy,p[1], p[0],cy,p[1]);
  }
  return new Float32Array(out);
}
function axesLines(){
  const o = [S.pose[0]||0, S.pose[1]||0, S.pose[2]||0], L = 0.4;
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
  const eye = [v.cx + Math.sin(v.yaw)*Math.cos(v.pitch)*v.dist,
               v.cy + Math.sin(v.pitch)*v.dist,
               v.cz + Math.cos(v.yaw)*Math.cos(v.pitch)*v.dist];
  const V = mLookAt(eye, [v.cx, v.cy, v.cz], [0,1,0]);
  const VP = mMul(mPersp(1.18, aspect, 0.05, 200), V);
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
    gl.uniform1f(gl.getUniformLocation(progP, "uScale"), 0.62*canvas.height/520);
    gl.uniform3fv(gl.getUniformLocation(progP, "uEye"), new Float32Array(eye));
    gl.drawArrays(gl.POINTS, 0, nPts);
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

/* ------------------------------------------------------- batch decoding */
function b64ToBytes(b64){
  const bin = atob(b64), n = bin.length, out = new Uint8Array(n);
  for(let i=0;i<n;i++) out[i] = bin.charCodeAt(i);
  return out;
}
function addBatch(batch){
  if(!batch || !batch.b64) return 0;
  const bytes = b64ToBytes(batch.b64), dv = new DataView(bytes.buffer);
  const ox = dv.getFloat32(0,true), oy = dv.getFloat32(4,true), oz = dv.getFloat32(8,true);
  const cnt = batch.n || Math.floor((bytes.length - 12)/9);
  if(!cnt) return 0;
  const qOff = 12, cOff = 12 + cnt*6;
  let added = 0;
  for(let i=0;i<cnt;i++){
    if(nPts >= MAXP) break;
    PX[nPts*3]   = dv.getInt16(qOff+i*6,   true)/1000 + ox;
    PX[nPts*3+1] = dv.getInt16(qOff+i*6+2, true)/1000 + oy;
    PX[nPts*3+2] = dv.getInt16(qOff+i*6+4, true)/1000 + oz;
    PC[nPts*3]   = bytes[cOff+i*3];
    PC[nPts*3+1] = bytes[cOff+i*3+1];
    PC[nPts*3+2] = bytes[cOff+i*3+2];
    nPts++; added++;
  }
  S.nPts = nPts;
  return added;
}

/* ------------------------------------------------------------- UI wires */
function say(msg){ S.log.unshift(msg); S.log = S.log.slice(0,6); $("logline").textContent = S.log[0]||""; }
function toast(msg){ const t = $("toast"); t.textContent = msg; t.classList.add("on");
  clearTimeout(S._tt); S._tt = setTimeout(()=>t.classList.remove("on"), 2600); }

function pct(v){ return Math.round((v||0)*100) + "%"; }

/* لوحة «فهم المكان»: ما قِيس فعلاً في المشهد — بلا أرقام مُلفَّقة */
function drawUnderstand(js){
  const vis = js.vis || {};
  const ext = vis.extent || [0, 0];
  const sc  = js.scale || vis.scale || 1;
  const w = vis.width || 0, d = vis.depth || 0, h = vis.height || 0;
  const camTo = vis.camToWall || {};

  if(js.roomTrusted){
    // محور واحد على الأقل مقيس بين جدارين + ارتفاع حقيقي
    let head;
    if(w > 0.8 && d > 0.8)      head = `${w.toFixed(2)} × ${d.toFixed(2)}`;
    else if(w > 0.8)            head = `${w.toFixed(2)} <i>م</i> بين جدارين`;
    else                        head = `${d.toFixed(2)} <i>م</i> بين جدارين`;
    if(h > 0.8) head += ` · ارتفاع ${h.toFixed(2)} <i>م</i>`;
    $("uDims").innerHTML = head;
  } else if(ext[0] > 0.1){
    $("uDims").innerHTML = `${ext[0].toFixed(2)} × ${ext[1].toFixed(2)} <i>م</i> · مدى مرئي`;
  } else {
    $("uDims").innerHTML = "— × —";
  }

  const bits = [];
  if(vis.far) bits.push(`أبعد نقطة ${vis.far.toFixed(2)} م`);
  if(camTo.z) bits.push(`أقرب جدار ${Math.min(...Object.values(camTo)).toFixed(2)} م`);
  if(js.map) bits.push(`${js.map.toLocaleString("en")} نقطة`);
  $("uSub").textContent = bits.filter(Boolean).join(" · ")
    || (js.roomTrusted ? "قياسات من مستويات الأرضية والسقف والجدران" : "بانتظار طبقات العمق…");

  $("uFill").style.width = Math.round(js.coverage || 0) + "%";

  const rows = [];
  if(vis.floor != null) rows.push(`<span class="pill on">أرضية ${vis.floor.toFixed(2)} م</span>`);
  if(vis.ceil != null)  rows.push(`<span class="pill on">سقف ${vis.ceil.toFixed(2)} م</span>`);
  if(h > 0.8)           rows.push(`<span class="pill on">ارتفاع مقيس ${h.toFixed(2)} م</span>`);
  if(vis.walls)         rows.push(`<span class="pill">جدران مقيسة ${vis.walls}</span>`);
  rows.push(`<span class="pill">مقياس ×${sc.toFixed(2)}</span>`);
  rows.push(`<span class="pill">مربّعات ${js.zonesDone||0}/${js.zonesTotal||0}</span>`);
  if(js.zonesAllTotal) rows.push(`<span class="pill">كلي ${js.zonesAllDone||0}/${js.zonesAllTotal}</span>`);
  $("uRow").innerHTML = rows.join("");
  const ln = axesLines();
  if(ln.length){ LINE = ln; nLine = Math.min(200, ln.length/3); }
}
function setStatus(st){
  S.lastStatus = st;
  const map = {
    stabilising:["ثبّت الهاتف…",""], anchored:["تم التثبيت","live"],
    scanning:["جارٍ المسح","live"], done:["اكتمل المسح","live"],
    reanchor:["تحرّك الهاتف!","lost"], waiting:["جاهز",""], error:["خطأ","err"]
  };
  const m = map[st] || [st,""];
  const c = $("stateChip"); c.textContent = m[0]; c.className = "chip " + m[1];
}
function drawTiles(zones, level){
  const box = $("tiles");
  const cols = [2,3,4][level] || 2, rows = cols;
  box.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  box.style.gridTemplateRows = `repeat(${rows}, 1fr)`;
  if(box.childElementCount !== zones.length){
    box.innerHTML = "";
    zones.forEach(()=>{ const d = document.createElement("div"); d.className = "tile"; box.appendChild(d); });
  }
  zones.forEach((z,i)=>{
    const el = box.children[i];
    el.className = "tile" + (z.state === 2 ? " done" : (z.state === 1 ? " run" : ""));
  });
}
function hud(){
  $("hud").innerHTML =
    `نقاط <b>${S.nPts.toLocaleString("en")}</b><br/>` +
    `مربّعات <b>${S.done||0}/${S.total||0}</b><br/>` +
    `استجابة <b>${S.lat}</b> ms`;
  $("covChip").textContent = Math.round(S.cov||0) + "%";
  $("lvlChip").textContent = "مستوى " + ((S.level||0)+1);
  $("btnExpand").disabled = !(S.running && S.lastStatus === "done");
  $("btnSave").disabled = !(S.nPts > 500);
  $("btnCalib").disabled = !(S.sid && S.nPts > 500);
}

/* ---------------------------------------------------------- camera/gyro */
function onOrient(e){
  if(e.alpha == null && e.webkitCompassHeading == null) return;
  S.orientOK = true;
  const a = (e.webkitCompassHeading != null) ? e.webkitCompassHeading : e.alpha;
  S.dev.alpha = (a == null) ? 0 : a;
  S.dev.beta = (e.beta == null) ? 90 : e.beta;
  S.dev.gamma = (e.gamma == null) ? 0 : e.gamma;
}
async function startVideo(){
  const v = $("cam");
  S.video = v;
  const stream = await navigator.mediaDevices.getUserMedia({
    video:{ facingMode:{ideal:"environment"}, width:{ideal:1920}, height:{ideal:1440} },
    audio:false
  });
  v.srcObject = stream;
  await v.play().catch(()=>{});
  $("pip").style.display = "block";
  return stream;
}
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

/* -------------------------------------------------------------- capture */
const shot = document.createElement("canvas");
function grabFrame(){
  const v = S.video;
  if(!v || !v.videoWidth) return null;
  const W = 720, H = Math.round(v.videoHeight * W / v.videoWidth);
  shot.width = W; shot.height = H;
  const c = shot.getContext("2d");
  c.drawImage(v, 0, 0, W, H);
  return shot.toDataURL("image/jpeg", 0.72);
}

async function pump(){
  if(!S.running) return;
  const t0 = performance.now();
  try{
    const img = grabFrame();
    if(img){
      const js = await api("/api/sweep/frame", {
        session:S.sid, image:img,
        alpha:S.dev.alpha, beta:S.dev.beta, gamma:S.dev.gamma
      });
      S.lat = Math.round(performance.now() - t0);
      if(js.reset){ nPts = 0; S.nPts = 0; }
      const add = addBatch(js.added);
      if(add) say(`+${add.toLocaleString("en")} نقطة · مربّع مكتمل`);
      S.pose = js.pose || S.pose;
      S.level = js.level|0; S.zones = js.zones || []; S.cov = js.coverage||0;
      S.done = js.zonesDone|0; S.total = js.zonesTotal|0;
      drawTiles(S.zones, S.level);
      setStatus(js.status);
      drawUnderstand(js);
      if(js.err) $("hint").innerHTML = `${js.err}<small>ثبّت الهاتف تماماً — المسح يحتاج كاميرا ساكنة</small>`;
      else $("hint").textContent = "";
      const vv = js.vis || {};
      if(vv.extent && vv.extent[0] > 0.1){
        const m = Math.max(vv.extent[0], vv.extent[1]);
        if(vv.center){ S.view.cx = vv.center[0]; S.view.cz = vv.center[1]; }
        S.view.cy = (vv.floor != null) ? vv.floor + 1.0 : 1.2;
        S.view.dist = Math.min(16, Math.max(3.0, 1.15*m));
      }
      if((js.log||[]).length) $("logline").textContent = js.log[js.log.length-1];
      if(js.status === "done"){ toast("اكتمل المسح — يمكنك حفظ العالم"); S.running = false; $("btnRun").textContent = "استئناف"; }
    }
  }catch(e){
    $("hint").innerHTML = `${e.message}<small>تعذّر إرسال الإطار</small>`;
  }
  hud();
  const gap = S.lat > 700 ? 500 : (S.lat > 350 ? 240 : 110);
  setTimeout(pump, gap);
}

/* ---------------------------------------------------------------- flow */
async function beginSweep(){
  const ch = parseFloat(($("camH").value)||"1.40");
  try{
    await startVideo();
    try{
      if(typeof DeviceOrientationEvent !== "undefined" &&
         typeof DeviceOrientationEvent.requestPermission === "function"){
        await DeviceOrientationEvent.requestPermission();
      }
    }catch(e){}
    window.addEventListener("deviceorientationabsolute", onOrient, true);
    window.addEventListener("deviceorientation", onOrient, true);
    const js = await api("/api/sweep/start", {camHeight: isFinite(ch) ? ch : 1.40});
    S.sid = js.sessionId;
    S.running = true; S.pose = [0, isFinite(ch) ? ch : 1.4, 0];
    $("start").style.display = "none";
    $("btnRun").textContent = "إيقاف";
    $("hint").innerHTML = "ثبّت الهاتف… تبدأ الطبقة الأولى بعد لحظات<small>لا تحرّك الجهاز أثناء المسح</small>";
    pump();
  }catch(e){
    $("startInfo").textContent = "تعذّر فتح الكاميرا: " + e.message;
  }
}
$("btnStart").addEventListener("click", beginSweep);
$("btnRun").addEventListener("click", ()=>{
  if(!S.sid) return;
  S.running = !S.running;
  $("btnRun").textContent = S.running ? "إيقاف" : "استئناف";
  if(S.running) pump(); else if(S.video && S.video.srcObject){
    S.video.srcObject.getTracks().forEach(t=>t.stop());
  }
});
$("btnExpand").addEventListener("click", async ()=>{
  try{
    const js = await api("/api/sweep/expand", {session:S.sid});
    toast(js.ok ? `توسيع إلى المستوى ${js.level+1}` : js.error);
    S.running = true; $("btnRun").textContent = "إيقاف"; pump();
  }catch(e){ toast("تعذّر التوسيع: " + e.message); }
});
/* ------------------------------------------- معايرة بمقياس حقيقي (نقطتان) */
let calPts = [], calSnap = null;
function calDraw(){
  const cv = $("calCv"), g = cv.getContext("2d");
  if(calSnap) g.putImageData(calSnap, 0, 0);
  calPts.forEach((p,i)=>{
    const x = p[0]*cv.width, y = p[1]*cv.height;
    g.strokeStyle = "#39d0ff"; g.lineWidth = Math.max(2, cv.width/300);
    g.beginPath(); g.arc(x, y, Math.max(7, cv.width/110), 0, 6.284); g.stroke();
    g.fillStyle = "#39d0ff"; g.font = "bold 18px system-ui";
    g.fillText(String(i+1), x + 12, y - 10);
  });
  if(calPts.length === 2){
    g.strokeStyle = "#ffd24a"; g.setLineDash([8,6]); g.beginPath();
    g.moveTo(calPts[0][0]*cv.width, calPts[0][1]*cv.height);
    g.lineTo(calPts[1][0]*cv.width, calPts[1][1]*cv.height); g.stroke();
    g.setLineDash([]);
  }
}
$("btnCalib").addEventListener("click", ()=>{
  const v = S.video;
  if(!v || !v.videoWidth){ toast("الكاميرا متوقفة — شغّلها ثم عايِر"); return; }
  const cv = $("calCv");
  cv.width = v.videoWidth; cv.height = v.videoHeight;
  const g = cv.getContext("2d");
  g.drawImage(v, 0, 0, cv.width, cv.height);
  try { calSnap = g.getImageData(0, 0, cv.width, cv.height); } catch(e){ calSnap = null; }
  calPts = []; calDraw();
  $("calHint").textContent = "المس طرفاً أول لجسمٍ تعرف طوله (عرض باب، شريط قياس) ثم الطرف الثاني.";
  $("calM").value = ""; $("calWrap").style.display = "flex";
});
$("calCv").addEventListener("pointerdown", ev=>{
  const cv = $("calCv"), r = cv.getBoundingClientRect();
  const u = (ev.clientX - r.left) / r.width, w = (ev.clientY - r.top) / r.height;
  if(u < 0 || u > 1 || w < 0 || w > 1) return;
  if(calPts.length >= 2) calPts = [];
  calPts.push([u, w]); calDraw();
  $("calHint").textContent = calPts.length === 1
    ? "الآن المس الطرف الثاني."
    : "أدخل الطول الحقيقي بين النقطتين ثم اضغط «عايِر الآن».";
});
$("calX").addEventListener("click", ()=>{ $("calWrap").style.display = "none"; });
$("calGo").addEventListener("click", async ()=>{
  if(calPts.length !== 2){ toast("اختر نقطتين على الصورة"); return; }
  const m = parseFloat($("calM").value);
  if(!(m > 0.05)){ toast("أدخل الطول الحقيقي بالأمتار"); return; }
  const b = $("calGo"); b.disabled = true; b.textContent = "…";
  try{
    const js = await api("/api/sweep/calibrate",
      {session:S.sid, p1:calPts[0], p2:calPts[1], meters:m});
    $("calWrap").style.display = "none";
    toast("تمت المعايرة: النموذج قال "+ (js.measured||0).toFixed(3) +
          " م ⇒ صُحّح ×" + (js.factor||1).toFixed(3));
    say("معايرة بمرجع " + m.toFixed(3) + " م (قياس النموذج " +
        (js.measured||0).toFixed(3) + " م) ×" + (js.factor||1).toFixed(3));
    if(js.scale) S.calibScale = js.scale;
  }catch(e){ toast("تعذّرت المعايرة: " + e.message); }
  b.disabled = false; b.textContent = "عايِر الآن";
});

$("btnSave").addEventListener("click", async ()=>{
  const b = $("btnSave");
  b.disabled = true; b.textContent = "جارٍ الحفظ…";
  try{
    const js = await api("/api/sweep/finish", {session:S.sid});
    b.textContent = "حفظ";
    showWorld(js);
  }catch(e){
    b.textContent = "حفظ"; b.disabled = false;
    toast("تعذّر الحفظ: " + e.message);
  }
});

/* شاشة النتيجة: الأبعاد المقيسة + الانتقال إلى الاستوديو */
function showWorld(js){
  const vis = js.vis || {}, room = js.room || {};
  const w = room.width || 0, d = room.depth || 0, h = room.height || 0;
  const dims = (w > 0.8 && d > 0.8)
    ? `${w.toFixed(2)} × ${d.toFixed(2)} × ${h.toFixed(2)} م`
    : (w > 0.8 ? `${w.toFixed(2)} م بين جدارين · ارتفاع ${h.toFixed(2)} م`
               : `مدى مرئي · ارتفاع ${h.toFixed(2)} م`);
  const card = document.createElement("div");
  card.id = "worldCard";
  card.innerHTML = `
    <div class="wcBox">
      <div class="wcTag">تم نقل المسح إلى الاستوديو</div>
      <div class="wcDims">${dims}</div>
      <div class="wcSub">${(js.points||0).toLocaleString("en")} نقطة · مقياس ×${(js.scale||1).toFixed(2)}
        ${room.walls ? ` · ${room.walls} جدران مقيسة` : ""}</div>
      <div class="wcBtns">
        <a class="wcGo" href="${js.worldUrl}" target="_blank" rel="noopener">افتح العالَم ثلاثي الأبعاد</a>
        <a class="wcAlt" href="${js.studioUrl || "/"}?world=${encodeURIComponent((js.worldUrl||"").split("/").pop())}">الاستوديو</a>
        <button class="wcX" id="wcClose">متابعة المسح</button>
      </div>
      <div class="wcHint">دوران بإصبع · انتقال بالعجلة/الضغط المزدوج · «مشي» للدخول من زاوية الكاميرا · «قياس» لأي طول حقيقي</div>
    </div>`;
  const st = document.createElement("style");
  st.textContent = `
    #worldCard{position:absolute;inset:0;z-index:26;display:flex;align-items:center;justify-content:center;
      background:rgba(6,8,11,.92);padding:18px;backdrop-filter:blur(6px)}
    .wcBox{width:100%;max-width:360px;background:#0d1219;border:1px solid var(--line);border-radius:18px;
      padding:20px;display:flex;flex-direction:column;gap:10px;text-align:center}
    .wcTag{font-size:11px;letter-spacing:.16em;color:var(--acc)}
    .wcDims{font-family:var(--mono);font-size:21px;font-weight:800;color:var(--ink)}
    .wcSub{font-size:12px;color:var(--dim)}
    .wcBtns{display:flex;flex-direction:column;gap:8px;margin-top:6px}
    .wcGo{padding:14px;border-radius:13px;background:var(--acc);color:#06120b;font-weight:800;
      text-decoration:none;font-size:15px}
    .wcAlt{padding:11px;border-radius:11px;border:1px solid var(--line);color:var(--ink);
      text-decoration:none;font-size:13px}
    .wcX{padding:9px;border-radius:11px;background:transparent;border:0;color:var(--dim);font-size:12px}
    .wcHint{font-size:11px;color:var(--dim);line-height:1.8;margin-top:4px}`;
  document.head.appendChild(st);
  $("stage").appendChild(card);
  $("wcClose").onclick = ()=>{ card.remove(); $("btnSave").disabled = false; };
}
/* orbit by drag */
let drag = null;
canvas.addEventListener("pointerdown", e=>{ drag = {x:e.clientX, y:e.clientY,
  yaw:S.view.yaw, pitch:S.view.pitch}; });
window.addEventListener("pointerup", ()=>{ drag = null; });
window.addEventListener("pointermove", e=>{
  if(!drag) return;
  S.view.yaw = drag.yaw - (e.clientX - drag.x)*0.008;
  S.view.pitch = Math.max(-0.1, Math.min(1.2, drag.pitch + (e.clientY - drag.y)*0.006));
});

initGL(); resize(); draw(); hud();
api("/api/sweep/ping", {warm:1}).catch(()=>{});
$("startInfo").textContent = "iOS: اسمح بالوصول للحركة عند الطلب · أندرويد: يعمل مباشرة";
setInterval(hud, 500);
</script>
</body>
</html>
"""

# ---------------------------------------------------------------- exports
def sweep_html() -> str:
    return SWEEP_HTML
