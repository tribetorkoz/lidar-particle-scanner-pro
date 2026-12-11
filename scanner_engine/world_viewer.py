#!/usr/bin/env python3
"""
scanner_engine/world_viewer.py
------------------------------
متصرّف العالم ثلاثي الأبعاد (Navigator) — ملف HTML مستقل تماماً.

يستخدمه تصدير LIVE و SWEEP (بديلاً عن العارض البسيط)، ويعطيك:

  * دوران/تحريك/تكبير حر (سحب · عجلة · إصبعين) + أوضاع جاهزة
    (من الكاميرا · أعلى · أمام · جانبي).
  * **وضع المشي**: تنتقل داخل المشهد من زاوية التصوير نفسها
    (WASD/الأسهم + سحب للنظر) — أي «الانتقال من زاوية التصوير».
  * **أداة قياس**: انقر نقطتين → المسافة بالمتر، مع **معايرة يدوية**:
    أدخل طولاً معروفاً (باب، بلاطة، مسطرة) فيُصحَّح المقياس العام.
  * ألوان: حقيقي / حسب الارتفاع / حسب المسافة · حجم نقطة · كثافة.
  * صندوق المكان وأبعاده، وشبكة أرضية، ومحور رأسي، وإحصاءات الجودة.
  * يعمل بلا إنترنت (كل البيانات مضمّنة داخل الملف).
"""

from __future__ import annotations

import base64
import json
import os
from typing import Dict, Optional

import numpy as np

# --------------------------------------------------------------------------- #
#  packing
# --------------------------------------------------------------------------- #
def pack_points(P: np.ndarray, C: np.ndarray,
                normals: Optional[np.ndarray] = None) -> Dict:
    """int16 mm relative to the cloud's own origin + RGB + int8 normals.

    النواظم ضرورية للفهم الفيزيائي: بها يُضاء كل سطح حسب اتجاهه (جدار مقابل
    للضوء ≠ جدار موازٍ له)، فتبدو الأسطح صلبة وثابتة بدل سحابة مسطّحة.
    ≈12 بايت/نقطة.
    """
    P = np.asarray(P, np.float32)
    C = np.asarray(C, np.uint8)
    origin = np.median(P, axis=0).astype(np.float32)
    q = np.round((P - origin[None, :]) * 1000.0)
    q = np.clip(q, -32000, 32000).astype(np.int16)
    if normals is None:
        n8 = np.zeros((len(P), 3), np.int8)
        n8[:, 1] = 127
    else:
        N = np.asarray(normals, np.float32)
        nn = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.where(nn > 1e-6, N / np.maximum(nn, 1e-6), np.array([0, 1, 0], np.float32))
        n8 = np.clip(np.round(N * 127.0), -127, 127).astype(np.int8)
    buf = bytearray()
    buf += origin.astype(np.float32).tobytes()
    buf += q.tobytes()
    buf += C.tobytes()
    buf += n8.tobytes()
    return {"n": int(len(P)), "b64": base64.b64encode(bytes(buf)).decode("ascii"),
            "origin": [float(v) for v in origin]}


# --------------------------------------------------------------------------- #
#  html
# --------------------------------------------------------------------------- #
_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
<title>__PAGE_TITLE__</title>
<style>
  :root{--bg:#05070a;--panel:rgba(10,14,19,.90);--line:#1d2733;--ink:#e9f2f7;--dim:#7f8d9b;
        --acc:#5ef0a8;--acc2:#57c8ff;--warn:#ffc861;--bad:#ff7a6b;
        --mono:ui-monospace,SFMono-Regular,Menlo,monospace}
  *{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
  html,body{margin:0;height:100%;overflow:hidden;background:var(--bg);color:var(--ink);
    font-family:-apple-system,system-ui,"Segoe UI",Tahoma,sans-serif}
  #c{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
  #c.drag{cursor:grabbing}
  .card{position:absolute;background:var(--panel);border:1px solid var(--line);border-radius:12px;
    backdrop-filter:blur(10px)}
  #top{top:10px;inset-inline-start:10px;padding:8px 12px;display:flex;gap:10px;align-items:center;z-index:6}
  #top .t{font-family:var(--mono);font-size:11px;letter-spacing:.14em}
  #top .t b{color:var(--acc)}
  #dims{top:10px;inset-inline-end:10px;padding:10px 12px;text-align:end;z-index:6;
    min-width:190px;max-width:min(430px,54vw)}
  #dims .big{font-size:17px;font-weight:700}
  #dims .big i{font-style:normal;color:var(--acc2)}
  #dims .sub{font-family:var(--mono);font-size:10px;color:var(--dim);margin-top:3px;line-height:1.7}
  #tools{bottom:10px;inset-inline:10px;padding:8px;display:flex;gap:6px;flex-wrap:wrap;z-index:7;
    justify-content:center}
  .btn{appearance:none;border:1px solid var(--line);background:#111721;color:var(--ink);
    font:600 12px/1 inherit;padding:9px 11px;border-radius:9px;cursor:pointer;white-space:nowrap}
  .btn:hover{border-color:#2c3a49}
  .btn.on{background:var(--acc);color:#06120b;border-color:transparent}
  .btn.ghost{color:var(--dim)}
  #side{top:64px;inset-inline-start:10px;padding:10px 12px;z-index:6;width:212px;display:none}
  #side.show{display:block}
  #side label{display:block;font-family:var(--mono);font-size:10px;color:var(--dim);margin:9px 0 4px}
  #side input[type=range]{width:100%}
  #side .row{display:flex;gap:6px;flex-wrap:wrap}
  #hint{position:absolute;left:50%;bottom:70px;transform:translateX(-50%);z-index:8;
    background:rgba(8,12,17,.92);border:1px solid var(--line);border-radius:999px;
    padding:8px 14px;font-size:12px;color:var(--ink);display:none;max-width:92vw;text-align:center}
  #hint.show{display:block}
  #meas{font-family:var(--mono);font-size:11px;color:var(--acc);position:absolute;
    inset-inline-end:10px;bottom:64px;z-index:8;background:var(--panel);border:1px solid var(--line);
    border-radius:10px;padding:8px 11px;max-width:60vw;display:none;line-height:1.8}
  #meas.show{display:block}
  #meas b{color:#fff}
  #pad{position:absolute;inset-inline-start:12px;bottom:76px;z-index:9;display:none;
    grid-template-columns:repeat(3,46px);grid-template-rows:repeat(2,46px);gap:6px}
  #pad.show{display:grid}
  #pad button{width:46px;height:46px;border-radius:12px;border:1px solid var(--line);
    background:rgba(12,18,25,.92);color:var(--ink);font-size:17px;font-weight:700;
    touch-action:none;user-select:none}
  #pad button:active{background:var(--acc);color:#06120b}
  #cross{position:absolute;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;
    border:1.5px solid var(--acc);box-shadow:0 0 12px rgba(94,240,168,.55);pointer-events:none;
    display:none;z-index:9}
  #toast{position:absolute;left:50%;top:14px;transform:translate(-50%,-160%);z-index:20;
    background:#0f1720;border:1px solid var(--line);border-radius:999px;padding:9px 15px;
    font-size:12px;transition:transform .28s ease}
  #toast.on{transform:translate(-50%,0)}
  @media (max-width:560px){
    #dims{min-width:0;font-size:12px}
    #side{width:180px}
  }
</style>
</head>
<body>
<canvas id="c"></canvas>

<div class="card" id="top">
  <div class="t">LIDAR <b>NAVIGATOR</b></div>
  <div class="t" id="camMode" style="color:var(--dim)">دوران</div>
</div>

<div class="card" id="dims">
  <div class="big" id="dimBig">— × —</div>
  <div class="sub" id="dimSub">—</div>
</div>

<div class="card" id="side">
  <label>حجم النقطة <span id="pszV">1.8</span></label>
  <input type="range" id="psz" min="0.6" max="6" step="0.1" value="1.8" />
  <label>الكثافة (نقاط معروضة) <span id="pctV">100%</span></label>
  <input type="range" id="dens" min="10" max="100" step="5" value="100" />
  <label>التلوين</label>
  <div class="row">
    <button class="btn on" id="cRGB">حقيقي</button>
    <button class="btn" id="cH">ارتفاع</button>
    <button class="btn" id="cD">مسافة</button>
  </div>
  <label>سرعة الحركة</label>
  <input type="range" id="spd" min="0.3" max="3" step="0.1" value="1" />
</div>

<div id="pad">
  <button data-k="q">▽</button><button data-k="w">▲</button><button data-k="e">△</button>
  <button data-k="a">◀</button><button data-k="s">▼</button><button data-k="d">▶</button>
</div>
<div id="meas"></div>
<div id="hint"></div>
<div id="cross"></div>
<div id="toast"></div>

<div class="card" id="tools">
  <button class="btn" id="bSide">☰</button>
  <button class="btn on" id="bOrbit">دوران</button>
  <button class="btn" id="bWalk">مشي</button>
  <button class="btn" id="bCam">من الكاميرا</button>
  <button class="btn" id="bTop">أعلى</button>
  <button class="btn" id="bMeasure">قياس</button>
  <button class="btn on" id="bLit">إضاءة</button>
  <button class="btn" id="bMesh">سطح صلب</button>
  <button class="btn ghost" id="bSurf">أسطح</button>
  <button class="btn ghost" id="bFree">فراغ</button>
  <button class="btn ghost" id="bUnk">ما يجب مسحه</button>
  <button class="btn ghost" id="bCalib">معايرة</button>
  <button class="btn ghost" id="bReset">إعادة ضبط</button>
</div>

<script>
"use strict";
const META = __META_JSON__;
const B64  = "__SCENE_B64__";
const MB64 = "__MESH_B64__";

/* ------------------------------------------------------------------ state */
const S = {
  pts:null, nrm:null, n:0, origin:[0,0,0], col:null,
  yaw:0.55, pitch:0.34, dist:6, target:[0,1.1,0],
  walk:false, walkPos:[0,1.5,0], walkYaw:0, walkPitch:0,
  psz:1.8, dens:1.0, colorMode:"rgb", speed:1.0,
  measure:false, picks:[], measures:[], lit:true,
  scale:1.0, scaleSrc:"قياس تلقائي", side:false, surf:false, mesh:false, showFree:false, showUnk:false
};
const cv = document.getElementById("c");
const gl = cv.getContext("webgl", {antialias:true, alpha:false, preserveDrawingBuffer:false});
const $ = id => document.getElementById(id);

/* ------------------------------------------------------------------ decode */
function decode(){
  const bin = atob(B64), len = bin.length;
  const u8 = new Uint8Array(len);
  for (let i=0;i<len;i++) u8[i] = bin.charCodeAt(i);
  const dv = new DataView(u8.buffer);
  const ox = dv.getFloat32(0,true), oy = dv.getFloat32(4,true), oz = dv.getFloat32(8,true);
  S.origin = [ox,oy,oz];
  const n = META.n | 0;
  S.n = n;
  const P = new Float32Array(n*3), C = new Uint8Array(n*3), N = new Float32Array(n*3);
  const qOff = 12, cOff = 12 + n*6, nOff = 12 + n*9;
  const hasN = (len >= nOff + n*3);
  for (let i=0;i<n;i++){
    P[i*3]   = dv.getInt16(qOff+i*6,   true)/1000 + ox;
    P[i*3+1] = dv.getInt16(qOff+i*6+2, true)/1000 + oy;
    P[i*3+2] = dv.getInt16(qOff+i*6+4, true)/1000 + oz;
    C[i*3]   = u8[cOff+i*3];
    C[i*3+1] = u8[cOff+i*3+1];
    C[i*3+2] = u8[cOff+i*3+2];
    if (hasN){
      N[i*3]   = dv.getInt8(nOff+i*3)   / 127;
      N[i*3+1] = dv.getInt8(nOff+i*3+1) / 127;
      N[i*3+2] = dv.getInt8(nOff+i*3+2) / 127;
    } else { N[i*3+1] = 1; }
  }
  S.pts = P; S.col = C; S.nrm = N;
}

/* ------------------------------------------------------------- سطح صلب */
/* مثلّثات ملوّنة من الصورة: الجدار جدار والأرضية أرضية — لا ذرّات في الهواء */
let MESH = null;
function decodeMesh(){
  if (!MB64 || MB64.length < 32) return;
  const bin = atob(MB64), len = bin.length;
  const u8 = new Uint8Array(len);
  for (let i=0;i<len;i++) u8[i] = bin.charCodeAt(i);
  const dv = new DataView(u8.buffer);
  const ox = dv.getFloat32(0,true), oy = dv.getFloat32(4,true), oz = dv.getFloat32(8,true);
  const nv = dv.getUint32(12,true), nf = dv.getUint32(16,true);
  const wide = u8[20] === 2;
  const vOff = 24, cOff = vOff + nv*6, nOff = cOff + nv*3, iOff = nOff + nv*3;
  const P = new Float32Array(nv*3), C = new Uint8Array(nv*3), N = new Float32Array(nv*3);
  for (let i=0;i<nv;i++){
    P[i*3]   = dv.getInt16(vOff+i*6,   true)/1000 + ox;
    P[i*3+1] = dv.getInt16(vOff+i*6+2, true)/1000 + oy;
    P[i*3+2] = dv.getInt16(vOff+i*6+4, true)/1000 + oz;
    C[i*3] = u8[cOff+i*3]; C[i*3+1] = u8[cOff+i*3+1]; C[i*3+2] = u8[cOff+i*3+2];
    N[i*3]   = dv.getInt8(nOff+i*3)   / 127;
    N[i*3+1] = dv.getInt8(nOff+i*3+1) / 127;
    N[i*3+2] = dv.getInt8(nOff+i*3+2) / 127;
  }
  const I = wide ? new Uint32Array(nf*3) : new Uint16Array(nf*3);
  for (let i=0;i<nf*3;i++) I[i] = wide ? dv.getUint32(iOff+i*4,true) : dv.getUint16(iOff+i*2,true);
  MESH = {P:P, C:C, N:N, I:I, nv:nv, nf:nf, wide:wide};
}

/* ------------------------------------------------------------------ webgl  */
let progM=null, bufMV=null, bufMC=null, bufMN=null, bufMI=null, nMeshUp=0;
let prog, progS, bufS, nSurf=0, bufFree, bufUnk, nFree=0, nUnk=0, bufP, bufC, bufN, progL, bufL, bufG, nLine=0, nGrid=0, nMeas=0;
let LINE=null, GRID=null, MEASL=null;
const VS = `
attribute vec3 aPos; attribute vec3 aCol; attribute vec3 aNrm;
uniform mat4 uVP; uniform float uPx; uniform vec3 uEye;
varying vec3 vCol; varying float vLam;
uniform vec3 uLight; uniform float uLit;
void main(){
  vec4 cp = uVP * vec4(aPos,1.0);
  float d = length(aPos-uEye);
  /* حجم ثابت على الشاشة يتناسب مع المسافة — لا خفوت ولا تلاشٍ */
  gl_PointSize = clamp(uPx*4.6/max(d,0.35), 1.4, 14.0);
  vec3 nrm = normalize(aNrm + vec3(0.0001));
  float lam = max(dot(nrm, normalize(uLight)), 0.0);
  vLam = mix(1.0, 0.86 + 0.30*lam, uLit);
  gl_Position = cp; vCol = aCol;
}`;
const FS = `
precision mediump float; varying vec3 vCol; varying float vLam;
void main(){
  vec2 q = gl_PointCoord-0.5;
  if (dot(q,q) > 0.25) discard;
  /* لا شفافية ولا تلاشٍ: النقطة تبقى معتمة تماماً إلى الأبد */
  gl_FragColor = vec4(clamp(vCol*vLam, 0.0, 1.0), 1.0);
}`;
const VSL = `attribute vec3 aPos; uniform mat4 uVP; uniform float uPt;
void main(){ gl_PointSize = uPt; gl_Position = uVP*vec4(aPos,1.0); }`;
/* أسطح المكان المقيسة: مثلّثات مصلّبة بالكامل (بدل نقاط متفرّقة) */
const VSS = `
attribute vec3 aPos; attribute vec3 aNrm;
uniform mat4 uVP; uniform vec3 uLight; uniform vec3 uEye; uniform vec3 uCol;
varying vec3 vC;
void main(){
  vec3 n = normalize(aNrm);
  float lam = max(dot(n, normalize(uLight)), 0.0);
  float back = max(dot(-n, normalize(uLight)), 0.0);   /* السطح من الجهتين */
  float k = max(lam, back*0.55);
  vC = uCol * (0.42 + 0.62*k);
  gl_Position = uVP*vec4(aPos,1.0);
}`;
const FSS = `
precision mediump float; varying vec3 vC; uniform float uAlpha;
void main(){ gl_FragColor = vec4(vC, uAlpha); }`;
const FSL = `precision mediump float; uniform vec4 uCol; void main(){ gl_FragColor = uCol; }`;
/* السطح الصلب: مثلّثات بلون الصورة وإضاءة لامبرتية على الوجهين */
const VSM = `
attribute vec3 aPos; attribute vec3 aCol; attribute vec3 aNrm;
uniform mat4 uVP; uniform vec3 uLight; uniform float uLit;
varying vec3 vC;
void main(){
  vec3 n = normalize(aNrm + vec3(0.00001));
  float lam = max(dot(n, normalize(uLight)), 0.0);
  float back = max(dot(-n, normalize(uLight)), 0.0);
  float k = max(lam, back*0.62);
  vC = aCol * mix(1.0, 0.78 + 0.34*k, uLit);
  gl_Position = uVP*vec4(aPos,1.0);
}`;
const FSM = `precision mediump float; varying vec3 vC; void main(){ gl_FragColor = vec4(clamp(vC,0.0,1.0), 1.0); }`;

function sh(t,src){ const s=gl.createShader(t); gl.shaderSource(s,src); gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)) console.warn(gl.getShaderInfoLog(s)); return s; }
function mk(vs,fs){ const p=gl.createProgram(); gl.attachShader(p,sh(gl.VERTEX_SHADER,vs));
  gl.attachShader(p,sh(gl.FRAGMENT_SHADER,fs)); gl.linkProgram(p); return p; }

function initGL(){
  prog = mk(VS,FS); progL = mk(VSL,FSL); progS = mk(VSS,FSS); progM = mk(VSM,FSM);
  bufP = gl.createBuffer(); bufC = gl.createBuffer();
  bufN = gl.createBuffer(); bufS = gl.createBuffer();
  bufFree = gl.createBuffer(); bufUnk = gl.createBuffer();
  bufL = gl.createBuffer(); bufG = gl.createBuffer(); bufM = gl.createBuffer();
  bufMV = gl.createBuffer(); bufMC = gl.createBuffer(); bufMN = gl.createBuffer(); bufMI = gl.createBuffer();
  /* اختبار العمق: الأسطح القريبة تحجب البعيدة → جسم صلب لا خليط نقاط */
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
  gl.clearColor(0.02,0.027,0.04,1);
}
let bufM = null;

function resize(){
  const dpr = Math.min(window.devicePixelRatio||1, 2);
  cv.width = Math.round(cv.clientWidth*dpr); cv.height = Math.round(cv.clientHeight*dpr);
  gl.viewport(0,0,cv.width,cv.height);
}
window.addEventListener("resize", resize);

/* matrices (column-major) */
function mPersp(f,a,n,fr){ const t=1/Math.tan(f/2);
  return new Float32Array([t/a,0,0,0, 0,t,0,0, 0,0,(fr+n)/(n-fr),-1, 0,0,2*fr*n/(n-fr),0]); }
function mLook(eye,ctr,up){
  let z=[eye[0]-ctr[0],eye[1]-ctr[1],eye[2]-ctr[2]];
  let l=Math.hypot(...z)||1; z=z.map(v=>v/l);
  let x=[up[1]*z[2]-up[2]*z[1], up[2]*z[0]-up[0]*z[2], up[0]*z[1]-up[1]*z[0]];
  l=Math.hypot(...x)||1; x=x.map(v=>v/l);
  const y=[z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]];
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]), -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
    -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1]);
}
function mMul(a,b){ const o=new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++)
    o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o; }

function eyeOf(){
  if (S.walk) return [S.walkPos[0], S.walkPos[1], S.walkPos[2]];
  const cp = Math.cos(S.pitch);
  return [S.target[0]+Math.sin(S.yaw)*cp*S.dist,
          S.target[1]+Math.sin(S.pitch)*S.dist,
          S.target[2]+Math.cos(S.yaw)*cp*S.dist];
}
function ctrOf(){
  if (S.walk){
    const cp = Math.cos(S.walkPitch);
    return [S.walkPos[0]+Math.sin(S.walkYaw)*cp*3,
            S.walkPos[1]+Math.sin(S.walkPitch)*3,
            S.walkPos[2]+Math.cos(S.walkYaw)*cp*3];
  }
  return S.target;
}

/* ------------------------------------------------------------------ scene */
let QUADS = [];                 /* المستويات المقيسة (أرضية/سقف/جدران) */
let SURF = null, FREE = null, UNK = null;
function voxelArray(list){
  if (!list || !list.length) return null;
  const a = new Float32Array(list.length*3);
  list.forEach((p,i)=>{ a[i*3]=p[0]; a[i*3+1]=p[1]; a[i*3+2]=p[2]; });
  return a;
}
/* كل مستوٍ مقيس → مثلّثان: سطح صلب يبقى موجوداً عندما تدخل المكان */
function surfaceTriangles(){
  const fr = META.frame || {};
  const out = [];
  (fr.quads||[]).forEach(q=>{
    if (q.length < 4) return;
    const e1 = [q[1][0]-q[0][0], q[1][1]-q[0][1], q[1][2]-q[0][2]];
    const e2 = [q[2][0]-q[0][0], q[2][1]-q[0][1], q[2][2]-q[0][2]];
    let n = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]];
    const L = Math.hypot(...n) || 1; n = n.map(v=>v/L);
    const tris = [[q[0],q[1],q[2]],[q[0],q[2],q[3]]];
    tris.forEach(t=>t.forEach(p=>out.push(p[0],p[1],p[2], n[0],n[1],n[2])));
  });
  return out.length ? new Float32Array(out) : null;
}
function quadsLines(){
  const fr = META.frame || {};
  const out = [];
  (fr.quads||[]).forEach(corners=>{
    for (let i=0;i<corners.length;i++){
      const a = corners[i], b = corners[(i+1)%corners.length];
      out.push(a[0],a[1],a[2], b[0],b[1],b[2]);
    }
  });
  (fr.edges||[]).forEach(e=>{ out.push(e[0][0],e[0][1],e[0][2], e[1][0],e[1][1],e[1][2]); });
  return new Float32Array(out.length ? out : [0,0,0,0,0,0]);
}
function gridLines(){
  const r = META.room || {};
  const cx = (r.center&&r.center[0])||0, cz=(r.center&&r.center[1])||0;
  const fy = (typeof r.floorY === "number") ? r.floorY : 0;
  /* الشبكة تبقى *داخل* المكان المقيس + هامش متر، فلا تتسرّب خارجه */
  const hw = Math.max(1.0, (r.width || 8) / 2 + 1.0);
  const hd = Math.max(1.0, (r.depth || 8) / 2 + 1.0);
  const a = (r.axisYaw || 0) * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const out = [];
  const P = (u, v) => [cx + u*ca - v*sa, fy, cz + u*sa + v*ca];
  const st = 1.0;
  for (let u = -Math.floor(hw); u <= Math.floor(hw); u += st){
    const a1 = P(u, -hd), b1 = P(u, hd);
    out.push(...a1, ...b1);
  }
  for (let v = -Math.floor(hd); v <= Math.floor(hd); v += st){
    const a1 = P(-hw, v), b1 = P(hw, v);
    out.push(...a1, ...b1);
  }
  return new Float32Array(out);
}

let glLoc = null, uploaded = {n:-1, col:null, dens:-1, nrm:-1};
/* اتجاه الضوء ثابت في العالم (شمال‑فوق‑غرب): كل سطح يُضاء حسب ميله */
const LIGHT = new Float32Array([0.35, 0.82, 0.45]);
function draw(){
  requestAnimationFrame(draw);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const aspect = cv.width/Math.max(cv.height,1);
  const eye = eyeOf();
  const VP = mMul(mPersp(1.15, aspect, 0.03, 400), mLook(eye, ctrOf(), [0,1,0]));
  if (!glLoc){
    glLoc = {p:[gl.getAttribLocation(prog,"aPos"), gl.getAttribLocation(prog,"aCol")],
             nrm:gl.getAttribLocation(prog,"aNrm"),
             vp:gl.getUniformLocation(prog,"uVP"), px:gl.getUniformLocation(prog,"uPx"),
             eye:gl.getUniformLocation(prog,"uEye"),
             light:gl.getUniformLocation(prog,"uLight"),
             lit:gl.getUniformLocation(prog,"uLit"),
             l:[gl.getAttribLocation(progL,"aPos")], lvp:gl.getUniformLocation(progL,"uVP"),
             lcol:gl.getUniformLocation(progL,"uCol"),
             lpt:gl.getUniformLocation(progL,"uPt")};
  }
  /* 1) السطح الصلب الملوّن من الصورة (مثلّثات، اختبار عمق كامل) */
  if (MESH && S.mesh && MESH.nf > 0){
    gl.useProgram(progM);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufMV); gl.bufferData(gl.ARRAY_BUFFER, MESH.P, gl.STATIC_DRAW);
    const apM = gl.getAttribLocation(progM,"aPos"), acM = gl.getAttribLocation(progM,"aCol"),
          anM = gl.getAttribLocation(progM,"aNrm");
    gl.enableVertexAttribArray(apM); gl.vertexAttribPointer(apM,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufMC); gl.bufferData(gl.ARRAY_BUFFER, MESH.C, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(acM); gl.vertexAttribPointer(acM,3,gl.UNSIGNED_BYTE,true,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufMN); gl.bufferData(gl.ARRAY_BUFFER, MESH.N, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(anM); gl.vertexAttribPointer(anM,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufMI);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, MESH.I, gl.STATIC_DRAW);
    gl.uniformMatrix4fv(gl.getUniformLocation(progM,"uVP"), false, VP);
    gl.uniform3fv(gl.getUniformLocation(progM,"uLight"), LIGHT);
    gl.uniform1f(gl.getUniformLocation(progM,"uLit"), S.lit ? 1.0 : 0.0);
    gl.drawElements(gl.TRIANGLES, MESH.nf*3, MESH.wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0);
  }
  /* الأسطح المقيسة أولاً (شفافية 0.55، بلا كتابة عمق) ثم النقاط فوقها */
  if (SURF && S.surf){
    gl.useProgram(progS);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufS);
    gl.bufferData(gl.ARRAY_BUFFER, SURF, gl.STATIC_DRAW);
    const ap = gl.getAttribLocation(progS,"aPos"), an = gl.getAttribLocation(progS,"aNrm");
    gl.enableVertexAttribArray(ap);
    gl.vertexAttribPointer(ap,3,gl.FLOAT,false,24,0);
    gl.enableVertexAttribArray(an);
    gl.vertexAttribPointer(an,3,gl.FLOAT,false,24,12);
    gl.uniformMatrix4fv(gl.getUniformLocation(progS,"uVP"), false, VP);
    gl.uniform3fv(gl.getUniformLocation(progS,"uLight"), LIGHT);
    gl.uniform3f(gl.getUniformLocation(progS,"uCol"), 0.64, 0.72, 0.82);
    gl.uniform1f(gl.getUniformLocation(progS,"uAlpha"), 0.62);
    gl.drawArrays(gl.TRIANGLES, 0, SURF.length/6);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }
  if (S.n > 0){
    const count = Math.max(1000, Math.floor(S.n * S.dens));
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufP);
    if (uploaded.n !== count){
      gl.bufferData(gl.ARRAY_BUFFER, S.pts.subarray(0, count*3), gl.STATIC_DRAW);
      uploaded.n = count;
    }
    gl.enableVertexAttribArray(glLoc.p[0]);
    gl.vertexAttribPointer(glLoc.p[0],3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufC);
    const col = activeCol();
    if (uploaded.col !== S.colorMode || uploaded.dens !== count){
      gl.bufferData(gl.ARRAY_BUFFER, col.subarray(0, count*3), gl.STATIC_DRAW);
      uploaded.col = S.colorMode; uploaded.dens = count;
    }
    gl.enableVertexAttribArray(glLoc.p[1]);
    gl.vertexAttribPointer(glLoc.p[1],3,gl.UNSIGNED_BYTE,true,0,0);
    if (glLoc.nrm >= 0){
      gl.bindBuffer(gl.ARRAY_BUFFER, bufN);
      if (uploaded.nrm !== count){
        gl.bufferData(gl.ARRAY_BUFFER, S.nrm.subarray(0, count*3), gl.STATIC_DRAW);
        uploaded.nrm = count;
      }
      gl.enableVertexAttribArray(glLoc.nrm);
      gl.vertexAttribPointer(glLoc.nrm,3,gl.FLOAT,false,0,0);
    }
    gl.uniformMatrix4fv(glLoc.vp, false, VP);
    gl.uniform1f(glLoc.px, S.psz);
    gl.uniform3fv(glLoc.eye, new Float32Array(eye));
    gl.uniform3fv(glLoc.light, LIGHT);
    gl.uniform1f(glLoc.lit, S.lit ? 1.0 : 0.0);
    gl.drawArrays(gl.POINTS, 0, count);
  }
  gl.useProgram(progL);
  const drawVox = (buf, arr, n, c, depth) => {    /* خلايا الفراغ/المجهول */
    if (!n || !arr) return;
    if (!depth) gl.disable(gl.DEPTH_TEST);         /* «لم يُمسح» يُرى خلف الأسطح */
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, arr.subarray(0, n*3), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(glLoc.l[0]);
    gl.vertexAttribPointer(glLoc.l[0],3,gl.FLOAT,false,0,0);
    gl.uniformMatrix4fv(glLoc.lvp, false, VP);
    gl.uniform1f(glLoc.lpt, 5.0);
    gl.uniform4f(glLoc.lcol, c[0], c[1], c[2], 0.22);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS, 0, n);
    gl.disable(gl.BLEND);
    gl.uniform1f(glLoc.lpt, 1.0);
    if (!depth) gl.enable(gl.DEPTH_TEST);
  };
  const drawLines = (buf, arr, n, c) => {
    if (!n) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, arr.subarray(0,n*3), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(glLoc.l[0]);
    gl.vertexAttribPointer(glLoc.l[0],3,gl.FLOAT,false,0,0);
    gl.uniformMatrix4fv(glLoc.lvp, false, VP);
    gl.uniform1f(glLoc.lpt, 1.0);
    gl.uniform4f(glLoc.lcol, c[0],c[1],c[2],c[3]);
    gl.drawArrays(gl.LINES, 0, n);
  };
  drawVox(bufFree, FREE, nFree, [0.25,0.80,1.0], true);    /* الفراغ المؤكد */
  drawVox(bufUnk,  UNK,  nUnk,  [1.0,0.62,0.15], false);   /* ما يجب مسحه */
  drawLines(bufG, GRID, nGrid, [0.14,0.20,0.27,0.55]);
  drawLines(bufL, LINE, nLine, [0.34,0.78,1.0,0.85]);
  drawLines(bufM, MEASL, nMeas, [1.0,0.78,0.36,1.0]);
}

/* ------------------------------------------------------------------- hud  */
function fmt(v){ return (v==null||isNaN(v)) ? "—" : (v*S.scale).toFixed(2); }
function ph0(){ return (META.physics || {}); }
function refreshDims(){
  const r = META.room || {}, v = META.vis || {}, q = META.quality || {};
  const h = (r.height || v.height || 0);
  const w = (r.width || 0), d = (r.depth || 0);
  const e = v.extent || [0, 0];
  const _phx = (META.physics || {});
  const unc = _phx.rmsMm != null ? `±${_phx.rmsMm} مم`
            : (v.uncertainty ? `±${Math.round(v.uncertainty * 100)}%` : "");

  const est = (r.estimated || []);
  const scn0 = META.scene || null;
  let head;
  if (scn0 && (scn0.kind === "street" || scn0.kind === "outdoor")) {
    const f1 = (scn0.facades && scn0.facades[0]) || null;
    const parts = [];
    if (scn0.streetWidth) parts.push(`عرض الشارع ${scn0.streetWidth} <i>م</i>`);
    if (f1 && f1.distance) parts.push(`واجهة على ${f1.distance} <i>م</i>`);
    if (scn0.groundDistance != null) parts.push(`الأرض ${scn0.groundDistance} <i>م</i>`);
    head = parts.join(" · ") || "مشهد خارجي";
    if (f1 && f1.height) head += ` · ارتفاع ${f1.height} م${f1.storeys ? " ≈" + f1.storeys + " طوابق" : ""}`;
    $("dimBig").innerHTML = head;
    const sub0 = [`المشهد: ${scn0.kind === "street" ? "شارع/مبانٍ" : "خارجي"}`,
                  `ثقة ${Math.round((scn0.confidence || 0) * 100)}%`,
                  `سماء ${scn0.skyPct}%`].concat(
                  (scn0.evidence || []).filter(e => !/واجهة عالية|متقابلتان/.test(e)));
    $("dimSub").innerHTML = sub0.join(" · ");
    const phx = META.physics || {};
    const rows0 = [];
    if (phx.groundDistance != null) rows0.push(`الكاميرا على ${phx.groundDistance} م فوق الأرض`);
    if (phx.nearestFacade) rows0.push(`أقرب واجهة ${phx.nearestFacade} م`);
    if (phx.facades) rows0.push(`${phx.facades} واجهات مقيسة`);
    if (phx.meshTris) rows0.push(`سطح صلب ${(+phx.meshTris).toLocaleString("en")} مثلّث`);
    if (phx.floaters) rows0.push(`أُزيل ${phx.floaters} نقطة عائمة`);
    if (rows0.length) $("dimSub").innerHTML += `<br/><span style="color:var(--acc2)">قياس الشارع:</span> ` + rows0.join(" · ");
    $("camMode").textContent = S.walk ? "مشي" : "دوران";
    return;
  }
  if (w > 0.8 && d > 0.8) {
    const wT = (est.includes("width") ? "≈" : "") + fmt(w);
    const dT = (est.includes("depth") ? "≈" : "") + fmt(d);
    head = `${wT} × ${dT} <i>م</i>`;
    if (!est.length) head += ` <span style="color:#5ddc9a;font-size:11px">مقيس على مستوٍ ±${ph0().rmsMm || "?"} مم</span>`;
  } else if (v.spanX || v.spanZ) {
    head = `${fmt(v.spanX || v.spanZ)} <i>م</i> بين جدارين`;
  } else if (e[0]) {
    head = `${fmt(e[0])} × ${fmt(e[1])} <i>م</i>`;
  } else { head = "— × —"; }
  if (h > 0.5) head += ` · ارتفاع ${fmt(h)}${unc ? " " + unc : ""}`;
  $("dimBig").innerHTML = head;

  const sub = [];
  if (w > 0.8 && d > 0.8) sub.push(`مساحة مرئية ${(w * d * S.scale * S.scale).toFixed(1)} م²`);
  if (r.floorY != null) sub.push(`الأرضية ${fmt(r.floorY)} م تحت الكاميرا`);
  if (r.ceilY != null) sub.push(`السقف ${fmt(r.ceilY)} م`);
  const cw = v.camToWall || {};
  const near = Math.min(cw.x || 99, cw.z || 99);
  if (near < 90) sub.push(`أقرب جدار مقيس ${(near * S.scale).toFixed(2)} م`);
  const _wm = (META.physics || {}).wallsMeasured;
  if (_wm) sub.push(`جدران مقيسة ${_wm}/4`);
  else if (v.walls) sub.push(`${v.walls} مستوٍ جدار`);
  const _cal0 = (META.physics || {}).calib;
  if (_cal0 && _cal0.factor) sub.push(`مقياس معايَر على مرجع ${_cal0.refMeters} م ×${_cal0.factor.toFixed(3)}`);
  else sub.push(`المقياس ×${S.scale.toFixed(3)} (${S.scaleSrc})`);
  sub.push(`${S.n.toLocaleString("en")} نقطة`);
  $("dimSub").innerHTML = sub.join(" · ");


  /* الفيزياء: ما يعرفه العالم عن المكان — ثابت لا يتغيّر مع الحركة */
  const ph = META.physics || {};
  const rows = [];
  if (ph.gravity) rows.push(`الجاذبية ↓ محور Y`);
  if (ph.walkArea) rows.push(`أرضية صالحة للمشي ${ph.walkArea} م²`);
  if (ph.headroom) rows.push(`ارتفاع صافٍ ${ph.headroom} م`);
  if (ph.floorTilt != null) rows.push(`ميل الأرضية ${ph.floorTilt}°`);
  if (ph.objects) rows.push(`${ph.objects} جسم على الأرض`);
  if (ph.freePct != null) rows.push(`فراغ مؤكد ${ph.freePct}%`);
  if (ph.unknownPct != null) rows.push(`لم يُمسح ${ph.unknownPct}%`);
  if (ph.floaters) rows.push(`أُزيل ${ph.floaters} نقطة عائمة`);
  if (ph.meshTris) rows.push(`سطح صلب ${(+ph.meshTris).toLocaleString("en")} مثلّث`);
  /* فهم المشهد قبل القياس (خارجي/شارع) */
  const scn = META.scene || null;
  if (scn && scn.kind) {
    const kindTxt = scn.kind === "street" ? "شارع/مبانٍ" : (scn.kind === "outdoor" ? "خارجي" : "داخلي");
    rows.push(`المشهد: ${kindTxt}${scn.confidence != null ? " · ثقة " + Math.round(scn.confidence * 100) + "%" : ""}`);
  }
  if (ph.skyPct != null) rows.push(`سماء مرئيه ${ph.skyPct}%`);
  if (ph.groundDistance != null) rows.push(`الأرض على ${ph.groundDistance} م`);
  if (ph.nearestFacade) rows.push(`أقرب واجهة ${ph.nearestFacade} م`);
  if (ph.streetWidth) rows.push(`عرض الشارع ${ph.streetWidth} م`);
  if (scn && scn.facades && scn.facades.length) {
    const f0 = scn.facades[0];
    rows.push(`واجهة أمامية ${f0.distance} م × ارتفاع ${f0.height} م${f0.storeys ? " ≈" + f0.storeys + " طوابق" : ""}`);
  }
  /* جودة القياس: أرقام لا وعود */
  if (ph.rmsMm != null) rows.push(`دقّة الأسطح ±${ph.rmsMm} مم · تقدير ${ph.grade || "—"}`);
  if (ph.calib && ph.calib.factor) {
    rows.push(`<span style="color:#7ff0c0">معايَر على مرجع ${ph.calib.refMeters} م (النموذج قال ${(ph.calib.modelSaid||0).toFixed(2)} م) ×${ph.calib.factor.toFixed(3)}</span>`);
  } else if (ph.scaleSource === "model") {
    rows.push(`<span style="color:#ffcf6b">المقياس من النموذج فقط — عايِر بطول مرجعي لدقّة أعلى</span>`);
  }
  if (ph.errorBudget && ph.errorBudget.length) {
    const eb = ph.errorBudget.map(b => `${b.at}م:±${b.mm}مم`).join(" · ");
    rows.push(`<span style="color:#9fb4cd">ميزانية الخطأ ${eb}${ph.farM ? " (مدى مقيس حتى " + ph.farM + " م)" : ""}</span>`);
  }
  if (ph.conflict && ph.conflict.length) {
    const c0 = ph.conflict[0];
    rows.push(`<span style="color:#ff9f6b">⚠ تعارض في القياس: ${c0.axis === "height" ? "الارتفاع" : (c0.axis === "width" ? "العرض" : "العمق")} ${c0.solver} م مقابل ${c0.cloud} م في السحابة — أعد المسح</span>`);
  }
  if (ph.wallCoverage) {
    const cw2 = Object.entries(ph.wallCoverage).map(([k, v]) => `${Math.round(v * 100)}%`);
    rows.push(`تغطية الجدران ${cw2.join(" / ")}`);
  }
  if (ph.needsScan && ph.needsScan.length) rows.push(`ينقص مسح ${ph.needsScan.length} جدار`);
  if (ph.openings != null) rows.push(`${ph.openings} فتحة (باب/نافذة)`);
  if (ph.estimatedAxes && ph.estimatedAxes.length)
    rows.push(`≈ محور تقديري: ${ph.estimatedAxes.map(a => ({width:"العرض",depth:"العمق",height:"الارتفاع"})[a] || a).join("، ")}`);
  if (ph.solidPct != null) rows.push(`${ph.solidPct}% نقاط على أسطح`);
  $("dimSub").innerHTML += rows.length
    ? `<br/><span style="color:var(--acc2)">فيزياء المكان:</span> ` + rows.join(" · ")
    : "";
  $("camMode").textContent = S.walk ? "مشي" : "دوران";
}

/* -------------------------------------------------------------- interaction */
let drag=null;
cv.addEventListener("pointerdown", e=>{
  cv.classList.add("drag");
  drag = {x:e.clientX, y:e.clientY, yaw:S.yaw, pitch:S.pitch,
          wy:S.walkYaw, wp:S.walkPitch, moved:0, button:e.button};
});
window.addEventListener("pointerup", e=>{
  cv.classList.remove("drag");
  const d = drag; drag = null;
  if (d && d.moved < 6 && !S.walk) return;                 // a click, not a drag
  if (d && d.moved < 6 && S.walk) return;
});
cv.addEventListener("pointermove", e=>{
  if (!drag) return;
  const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
  drag.moved = Math.max(drag.moved, Math.abs(dx)+Math.abs(dy));
  if (S.walk){
    S.walkYaw = drag.wy - dx*0.005;
    S.walkPitch = Math.max(-1.2, Math.min(1.2, drag.wp + dy*0.004));
  } else if (e.shiftKey || drag.button === 2 || e.buttons === 2){
    const k = S.dist*0.0016;
    const ex = eyeOf(), f = [S.target[0]-ex[0], 0, S.target[2]-ex[2]];
    const fl = Math.hypot(f[0],f[2])||1;
    const right = [-f[2]/fl, 0, f[0]/fl];
    S.target[0] += (-right[0]*dx + f[0]/fl*dy) * k;
    S.target[2] += (-right[2]*dx + f[2]/fl*dy) * k;
  } else {
    S.yaw = drag.yaw - dx*0.008;
    S.pitch = Math.max(-1.3, Math.min(1.35, drag.pitch + dy*0.006));
  }
});
cv.addEventListener("contextmenu", e=>e.preventDefault());
cv.addEventListener("wheel", e=>{
  e.preventDefault();
  if (S.walk){ return; }
  S.dist = Math.max(0.6, Math.min(80, S.dist * (1 + Math.sign(e.deltaY)*0.09)));
}, {passive:false});
/* pinch */
let pinch=null;
cv.addEventListener("touchstart", e=>{
  if (e.touches.length === 2){
    pinch = {d:Math.hypot(e.touches[0].clientX-e.touches[1].clientX,
                          e.touches[0].clientY-e.touches[1].clientY), dist:S.dist};
  }
}, {passive:true});
cv.addEventListener("touchmove", e=>{
  if (e.touches.length === 2 && pinch){
    const d = Math.hypot(e.touches[0].clientX-e.touches[1].clientX,
                         e.touches[0].clientY-e.touches[1].clientY);
    S.dist = Math.max(0.6, Math.min(80, pinch.dist * pinch.d / Math.max(d,1)));
  }
}, {passive:true});
cv.addEventListener("touchend", ()=>{ pinch = null; });

/* keyboard walk */
const keys = {};
window.addEventListener("keydown", e=>{ keys[e.key.toLowerCase()] = true; });
window.addEventListener("keyup", e=>{ keys[e.key.toLowerCase()] = false; });
document.querySelectorAll("#pad button").forEach(b=>{
  const k = b.dataset.k;
  const on = e=>{ e.preventDefault(); keys[k] = true; };
  const off = e=>{ e.preventDefault(); keys[k] = false; };
  b.addEventListener("pointerdown", on);
  b.addEventListener("pointerup", off);
  b.addEventListener("pointerleave", off);
  b.addEventListener("pointercancel", off);
});
/* صندوق المشي: لا تخرج من المكان المقيس ولا تعبر الجدران */
function walkBox(){
  const r = META.room || {}, v = META.vis || {};
  const xs = [], zs = [];
  const fr = META.frame || {};
  (fr.quads||[]).forEach(q=>q.forEach(p=>{ xs.push(p[0]); zs.push(p[2]); }));
  const fx = (r.floorY != null) ? r.floorY : (v.floor != null ? v.floor : -1.5);
  const cx = (r.ceilY != null) ? r.ceilY : fx + (v.height || 2.5);
  if (xs.length < 2 || (Math.max(...xs)-Math.min(...xs)) < 1) {
    const e = v.extent || [5, 5], c = (v.center||[0,0]);
    return {x0:c[0]-e[0]/2, x1:c[0]+e[0]/2, z0:c[1]-e[1]/2, z1:c[1]+e[1]/2, y0:fx, y1:fx+2.5};
  }
  return {x0:Math.min(...xs), x1:Math.max(...xs), z0:Math.min(...zs), z1:Math.max(...zs),
          y0:fx, y1:cx};
}
const BOX = walkBox();
/* الحدود في إطار المكان نفسه (مستطيل مائل) لا في إطار المحاور */
const ROOMF = (function(){
  const r = META.room || {};
  if (!(r.width > 0.8 && r.depth > 0.8)) return null;
  return {cx: (r.center||[0,0])[0], cz: (r.center||[0,0])[1],
          w: r.width/2 - 0.25, d: r.depth/2 - 0.25,
          ca: Math.cos(-(r.axisYaw||0)*Math.PI/180), sa: Math.sin(-(r.axisYaw||0)*Math.PI/180)};
})();
function clampWalk(nx, ny, nz){
  if (!ROOMF) return [nx, ny, nz];
  const dx = nx - ROOMF.cx, dz = nz - ROOMF.cz;
  let u = dx*ROOMF.ca - dz*ROOMF.sa;
  let v = dx*ROOMF.sa + dz*ROOMF.ca;
  u = Math.min(ROOMF.w, Math.max(-ROOMF.w, u));
  v = Math.min(ROOMF.d, Math.max(-ROOMF.d, v));
  return [ROOMF.cx + u*ROOMF.ca + v*ROOMF.sa, ny, ROOMF.cz - u*ROOMF.sa + v*ROOMF.ca];
}
setInterval(()=>{
  if (!S.walk) return;
  const sp = 1.6*S.speed;
  const f = [Math.sin(S.walkYaw), 0, Math.cos(S.walkYaw)];
  const r = [f[2], 0, -f[0]];
  let mv = [0,0,0];
  if (keys["w"]||keys["arrowup"]) mv = [mv[0]+f[0], mv[1]+f[1], mv[2]+f[2]];
  if (keys["s"]||keys["arrowdown"]) mv = [mv[0]-f[0], mv[1]-f[1], mv[2]-f[2]];
  if (keys["a"]||keys["arrowleft"]) mv = [mv[0]-r[0], mv[1]-r[1], mv[2]-r[2]];
  if (keys["d"]||keys["arrowright"]) mv = [mv[0]+r[0], mv[1]+r[1], mv[2]+r[2]];
  if (keys["q"]) mv[1] -= 1;
  if (keys["e"]) mv[1] += 1;
  const L = Math.hypot(...mv);
  if (L > 0){
    const m = 0.22;                                     // هامش عن الجدران
    let nx = S.walkPos[0] + mv[0]/L*sp*0.06;
    let ny = S.walkPos[1] + mv[1]/L*sp*0.06;
    let nz = S.walkPos[2] + mv[2]/L*sp*0.06;
    const cl = clampWalk(nx, ny, nz);
    nx = cl[0]; nz = cl[2];
    if (!ROOMF){
      nx = Math.min(BOX.x1-m, Math.max(BOX.x0+m, nx));
      nz = Math.min(BOX.z1-m, Math.max(BOX.z0+m, nz));
    }
    ny = Math.min(BOX.y1-0.25, Math.max(BOX.y0+0.35, ny));
    S.walkPos = [nx, ny, nz];
  }
}, 60);

/* --------------------------------------------------------------- measuring */
function pickPoint(cx, cy){
  /* nearest rendered point to the cursor: project all (100k → fine on click) */
  const rect = cv.getBoundingClientRect();
  const px = (cx-rect.left)/rect.width, py = (cy-rect.top)/rect.height;
  const aspect = cv.width/Math.max(cv.height,1);
  const VP = mMul(mPersp(1.15, aspect, 0.03, 400), mLook(eyeOf(), ctrOf(), [0,1,0]));
  const count = Math.max(1000, Math.floor(S.n*S.dens));
  let best = -1, bestD = 1e9, bestZ = 1e9;
  const P = S.pts;
  for (let i=0;i<count;i++){
    const x=P[i*3], y=P[i*3+1], z=P[i*3+2];
    const cxv = VP[0]*x + VP[4]*y + VP[8]*z + VP[12];
    const cyv = VP[1]*x + VP[5]*y + VP[9]*z + VP[13];
    const cw  = VP[3]*x + VP[7]*y + VP[11]*z + VP[15];
    if (cw <= 0.05) continue;
    const sx = (cxv/cw*0.5+0.5), sy = (1-(cyv/cw*0.5+0.5));
    const d = Math.hypot(sx-px, sy-py);
    if (d < bestD - 1e-4 || (Math.abs(d-bestD) < 1e-4 && cw < bestZ)){
      bestD = d; bestZ = cw; best = i;
    }
  }
  if (best < 0 || bestD > 0.035) return null;
  return [P[best*3], P[best*3+1], P[best*3+2]];
}
function addPick(p){
  S.picks.push(p);
  if (S.picks.length === 2){
    const a = S.picks[0], b = S.picks[1];
    const d = Math.hypot(b[0]-a[0], b[1]-a[1], b[2]-a[2]);
    S.measures.push({a, b, d});
    S.picks = [];
    rebuildMeasureLines();
    showMeasure();
  }
}
function rebuildMeasureLines(){
  const arr = [];
  S.measures.forEach(m=>{ arr.push(...m.a, ...m.b); });
  MEASL = new Float32Array(arr.length?arr:[0,0,0,0,0,0]);
  nMeas = arr.length/3;
}
function showMeasure(){
  const box = $("meas");
  if (!S.measures.length){ box.classList.remove("show"); return; }
  const last = S.measures[S.measures.length-1];
  const d = (last.d*S.scale);
  box.innerHTML = `قياس ${S.measures.length}: <b>${d.toFixed(3)} م</b>` +
    (S.measures.length>1 ? `<br/>الكل: ${S.measures.map(m=>(m.d*S.scale).toFixed(2)).join(" · ")} م` : "");
  box.classList.add("show");
}
cv.addEventListener("click", e=>{
  if (!S.measure) return;
  const p = pickPoint(e.clientX, e.clientY);
  if (!p){ toast("لم أجد نقطة قريبة — اقترب أو كبّر ثم انقر"); return; }
  addPick(p);
  const c = $("cross");
  c.style.display = "block";
  c.style.left = e.clientX + "px"; c.style.top = e.clientY + "px";
  setTimeout(()=>{ c.style.display = "none"; }, 700);
});

/* ------------------------------------------------------------------ UI */
function toast(msg){ const t=$("toast"); t.textContent=msg; t.classList.add("on");
  clearTimeout(S._t); S._t=setTimeout(()=>t.classList.remove("on"), 2400); }
function setMode(walk){
  S.walk = walk;
  $("bWalk").classList.toggle("on", walk);
  $("bOrbit").classList.toggle("on", !walk);
  $("pad").classList.toggle("show", walk);
  $("camMode").textContent = walk ? "مشي" : "دوران";
  if (walk){
    // ابدأ من موضع الكاميرا نفسها وبعين بارتفاع 1.55 م فوق الأرضية
    const c = META.camera || {}, r = META.room || {};
    const fy = (r.floorY != null) ? r.floorY : ((META.vis||{}).floor != null ? META.vis.floor : -1.5);
    if (c.pos){
      S.walkPos = [c.pos[0], fy + 1.55, c.pos[2]];
      S.walkYaw = (c.yaw == null) ? 0 : c.yaw;
    } else {
      const e = eyeOf();
      S.walkPos = [e[0], fy + 1.55, e[2]];
      S.walkYaw = S.yaw;
    }
    S.walkPitch = 0;
    toast("وضع المشي: W/A/S/D أو الأسهم · سحب للنظر · Q/E للنزول والصعود");
  }
}
$("bOrbit").onclick = ()=>setMode(false);
$("bWalk").onclick = ()=>setMode(true);
$("bCam").onclick = ()=>{
  setMode(false);
  const c = META.camera || {};
  if (c.pos){
    const yaw = (c.yaw == null) ? 0 : c.yaw;             // اتجاه نظر الكاميرا
    const f = [Math.sin(yaw), 0, Math.cos(yaw)];
    S.target = [c.pos[0]+f[0]*1.6, c.pos[1]+0.1, c.pos[2]+f[2]*1.6];
    S.yaw = yaw + Math.PI;                               // العين خلف الكاميرا
    S.pitch = 0.16; S.dist = 3.2;
  }
  toast("العرض من زاوية التصوير — زر «مشي» للدخول إلى المشهد"); };
$("bTop").onclick = ()=>{ setMode(false); S.pitch = 1.28; S.yaw = 0.2;
  S.dist = Math.max(3, (META.room&&META.room.ok? Math.max(META.room.width,META.room.depth):8)); };
$("bMeasure").onclick = ()=>{
  S.measure = !S.measure;
  $("bMeasure").classList.toggle("on", S.measure);
  S.picks = [];
  toast(S.measure ? "انقر نقطتين لقياس المسافة" : "أُوقف القياس");
};
$("bCalib").onclick = ()=>{
  if (!S.measures.length){ toast("قِس مسافة معروفة أولاً (باب/بلاطة) ثم عايِر"); return; }
  const last = S.measures[S.measures.length-1];
  const cur = (last.d*S.scale);
  const inp = prompt(`القياس الحالي ${cur.toFixed(3)} م.\nأدخل الطول الحقيقي بالأمتار (مثال: 0.80):`, cur.toFixed(2));
  if (!inp) return;
  const real = parseFloat(inp);
  if (!isFinite(real) || real <= 0.02){ toast("قيمة غير صالحة"); return; }
  S.scale *= real/cur;
  S.scaleSrc = "معايرة يدوية";
  refreshDims(); showMeasure();
  toast(`تمت المعايرة: ×${S.scale.toFixed(3)} — كل الأبعاد صُحّحت`);
};
$("bReset").onclick = ()=>{
  S.scale = 1.0; S.scaleSrc = "قياس تلقائي"; S.measures = []; S.picks=[];
  rebuildMeasureLines(); showMeasure(); refreshDims(); toast("أُعيد ضبط القياس");
};
$("bLit").onclick = ()=>{
  S.lit = !S.lit;
  $("bLit").classList.toggle("on", S.lit);
  toast(S.lit ? "إضاءة الأسطح: مفعّلة (شكل صلب)" : "ألوان مباشرة بلا إضاءة");
};
$("bMesh").onclick = ()=>{
  S.mesh = !S.mesh;
  $("bMesh").classList.toggle("on", S.mesh);
  $("hint").classList.add("show");
  $("hint").textContent = S.mesh
    ? "السطح الصلب: مثلّثات ملوّنة من الصورة نفسها — الجدار جدار والأرضية أرضية"
    : "أُخفي السطح الصلب — بقيت النقاط فقط";
  setTimeout(()=>$("hint").classList.remove("show"), 4200);
};
$("bSurf").onclick = ()=>{
  S.surf = !S.surf;
  $("bSurf").classList.toggle("on", S.surf);
  toast(S.surf ? "الأسطح المقيسة مصلّبة (أرضية/سقف/جدران)" : "نقاط فقط");
};
function syncVox(){
  nFree = S.showFree && FREE ? FREE.length/3 : 0;
  nUnk  = S.showUnk  && UNK  ? UNK.length/3  : 0;
  $("bFree").classList.toggle("on", S.showFree);
  $("bUnk").classList.toggle("on", S.showUnk);
}
$("bFree").onclick = ()=>{ S.showFree = !S.showFree; syncVox();
  toast(S.showFree ? "الفراغ المؤكد (أزرق): لا شيء فيه" : "أُخفي الفراغ"); };
$("bUnk").onclick = () =>{ S.showUnk = !S.showUnk; syncVox();
  toast(S.showUnk ? "البرتقالي: مناطق لم يمسحها السكانير بعد" : "أُخفي المجهول"); };
$("bSide").onclick = ()=>{ S.side = !S.side; $("side").classList.toggle("show", S.side); };
$("psz").oninput = e=>{ S.psz = parseFloat(e.target.value); $("pszV").textContent = S.psz.toFixed(1); };
$("dens").oninput = e=>{ S.dens = parseFloat(e.target.value)/100; $("pctV").textContent = e.target.value+"%"; };
$("spd").oninput = e=>{ S.speed = parseFloat(e.target.value); };
function setColor(mode){
  S.colorMode = mode;
  ["cRGB","cH","cD"].forEach(id=>$(id).classList.toggle("on", id ===
    (mode==="rgb"?"cRGB":mode==="h"?"cH":"cD")));
  const n = S.n, C = new Uint8Array(n*3), P = S.pts;
  let lo = 1e9, hi = -1e9, dmax = 1e-6;
  const cam = (META.camera||{}).pos || [0,0,0];
  if (mode === "h"){
    for (let i=0;i<n;i++){ const y=P[i*3+1]; if (y<lo) lo=y; if (y>hi) hi=y; }
    const rng = Math.max(hi-lo, 1e-3);
    for (let i=0;i<n;i++){
      const t = (P[i*3+1]-lo)/rng;
      C[i*3]   = Math.round(40 + 200*t);
      C[i*3+1] = Math.round(240 - 150*Math.abs(t-0.55)*2);
      C[i*3+2] = Math.round(255 - 235*t);
    }
  } else if (mode === "d"){
    for (let i=0;i<n;i++){
      const d = Math.hypot(P[i*3]-cam[0], P[i*3+1]-cam[1], P[i*3+2]-cam[2]);
      if (d>dmax) dmax=d;
    }
    for (let i=0;i<n;i++){
      const t = Math.hypot(P[i*3]-cam[0], P[i*3+1]-cam[1], P[i*3+2]-cam[2])/dmax;
      C[i*3] = Math.round(90*t+20); C[i*3+1] = Math.round(255*(1-t)); C[i*3+2] = Math.round(255*t);
    }
  } else {
    C.set(S.col);
  }
  S.colDrawn = C;
}
function activeCol(){
  return S.colorMode === "rgb" ? S.col : (S.colDrawn || S.col);
}
$("cRGB").onclick = ()=>setColor("rgb");
$("cH").onclick   = ()=>setColor("h");
$("cD").onclick   = ()=>setColor("d");

/* ------------------------------------------------------------------ boot */
decode();
initGL(); resize();
LINE = quadsLines();
SURF = surfaceTriangles();
FREE = voxelArray((META.occupancy||{}).freeSamples);
UNK  = voxelArray((META.occupancy||{}).unknownSamples);
nLine = LINE.length/3;
GRID = gridLines(); nGrid = GRID.length/3;
MEASL = new Float32Array(6); nMeas = 0;
S.colDrawn = S.col.slice();

/* centre the view on the cloud */
(function(){
  const r = META.room || {}, v = META.vis || {};
  let cx = 0, cz = 0, cy = 1.1, span = 6;
  if (r.ok){
    cx = (r.center&&r.center[0])||0; cz = (r.center&&r.center[1])||0;
    cy = ((r.floorY + r.ceilY) / 2) || 1.1;
    span = Math.max(v.spanX || r.width || 4, v.spanZ || r.depth || 4,
                    (v.extent && v.extent[0]) || 4);
  } else if (v.extent){
    cx = (v.center&&v.center[0])||0; cz = (v.center&&v.center[1])||0;
    cy = (v.floor != null) ? v.floor + ((v.height||2)/2) : 1.1;
    span = Math.max(v.extent[0]||4, v.extent[1]||4);
  }
  /* الوقوف داخل الغرفة: الهدف عند مركزها بارتفاع العين، والمسافة أقل من نصف
     أصغر ضلع — فلا تبدأ الكاميرا خارج الصندوق */
  if (r.ok && r.floorY != null && r.ceilY != null) {
    const eye = Math.min(r.floorY + 1.6, r.ceilY - 0.25);
    S.target = [cx, eye, cz];
    const w = (r.width > 0.8) ? r.width : span, d = (r.depth > 0.8) ? r.depth : span;
    S.dist = Math.max(0.9, Math.min(w, d) * 0.42);
    S.pitch = 0.06;
  } else {
    S.target = [cx, cy, cz];
    S.dist = Math.min(40, Math.max(2.4, span*1.25));
    S.pitch = 0.30;
  }
  S.yaw = 0.6;
})();

refreshDims();
$("hint").classList.add("show");
$("hint").textContent = "سحب للدوران · Shift+سحب للتحريك · عجلة/إصبعان للتقريب · زر «قياس» للمسافات";
setTimeout(()=>$("hint").classList.remove("show"), 6500);
decodeMesh();
if (MESH){ const el=document.getElementById("bMesh"); if(el) el.classList.toggle("on", !!S.mesh);
  /* مع السطح الصلب، النقاط تفصيل فوقه لا بديل عنه → نُخفّف كثافتها */
  if (S.dens > 0.45) S.dens = 0.45;
  const ds=document.getElementById("dens"); if(ds){ ds.value = Math.round(S.dens*100); }
}
draw();
</script>
</body>
</html>
"""


def build_navigator_html(packed: Dict, meta: Dict, out_path: str,
                         title: str = "LIDAR NAVIGATOR — عالم ثلاثي الأبعاد") -> str:
    html = _HTML
    html = html.replace("__PAGE_TITLE__", title)
    html = html.replace("__META_JSON__", json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    html = html.replace("__SCENE_B64__", packed["b64"])
    html = html.replace("__MESH_B64__", (packed.get("mesh") or {}).get("b64", ""))
    html = html.replace("__HAS_NRM__", "1" if packed.get("n") else "1")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
