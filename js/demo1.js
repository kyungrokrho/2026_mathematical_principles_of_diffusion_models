// demo1.js: the marginals p_t(x) as a surface over (t, x), with one
// probability-flow sample path drawn on it. ES module; needs core.js (globals).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const el = document.getElementById('demo1-plot');
const slider = document.getElementById('demo1-t');
const playBtn = document.getElementById('demo1-play');
const readout = document.getElementById('demo1-readout');

const ACCENT = '#e8710a', DARK = '#222';
const HEIGHT = 480;
const LT = 1.7, LX = 1.1, LZ = 0.8, PMAX = 0.6;   // scene size of the t, x, p axes
const LIFT = 0.006;                               // lines sit slightly above the surface
const TS = linspace(T_MIN, 1, 100);
const XS = linspace(-4, 4, 201);
const pdf = (x, t) => model.pdf(x, t);

// Data (t, x, p) -> scene. t runs left to right, p up, and x toward the camera,
// so the modes at +2 and 0 sit in front of the wide mode at -2.
const toScene = (t, x, p) => [(t - 0.5) * LT, (p / PMAX) * LZ, (x / 8) * LX];
const fromScene = (v) => [v.x / LT + 0.5, (v.z / LX) * 8];

// ---------------------------------------------------------------- scene
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
el.style.position = 'relative';
el.style.height = HEIGHT + 'px';
el.appendChild(renderer.domElement);

const labels = new CSS2DRenderer();
Object.assign(labels.domElement.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none' });
el.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(0.5, 2, 1.2);
scene.add(sun);

const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
const target = new THREE.Vector3(0.05, 0.12, 0);
camera.position.copy(target).add(new THREE.Vector3(0.85, 1.05, 1.75).multiplyScalar(1.5));
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(target);
Object.assign(controls, { enableZoom: false, enablePan: false, minPolarAngle: 0.15, maxPolarAngle: Math.PI / 2 - 0.05 });
controls.update();

// ---------------------------------------------------------------- surface (built once)
const NT = TS.length, NX = XS.length;
const pos = new Float32Array(NT * NX * 3), col = new Float32Array(NT * NX * 3);
const Z = TS.map((t) => XS.map((x) => pdf(x, t)));
const zmax = Math.max(...Z.map((r) => Math.max(...r)));
const light = new THREE.Color('#f4f4f4'), dark = new THREE.Color('#9a9a9a'), c = new THREE.Color();
for (let i = 0; i < NT; i++) for (let j = 0; j < NX; j++) {
  const k = 3 * (i * NX + j);
  pos.set(toScene(TS[i], XS[j], Z[i][j]), k);
  c.lerpColors(light, dark, Z[i][j] / zmax).toArray(col, k);
}
const idx = [];
for (let i = 0; i < NT - 1; i++) for (let j = 0; j < NX - 1; j++) {
  const a = i * NX + j, b = a + 1, d = a + NX, e = d + 1;
  idx.push(a, d, b, b, d, e);
}
const surfGeom = new THREE.BufferGeometry();
surfGeom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
surfGeom.setAttribute('color', new THREE.BufferAttribute(col, 3));
surfGeom.setIndex(idx);
surfGeom.computeVertexNormals();
const surface = new THREE.Mesh(surfGeom, new THREE.MeshLambertMaterial({
  vertexColors: true, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide,
}));
scene.add(surface);

// Faint lines: grid on the surface, floor grid, and the bounding box.
function segments(pts, color, opacity) {
  const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  scene.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity })));
}
const polyline = (f, n) => {   // consecutive points as segment pairs
  const out = [];
  for (let k = 0; k < n - 1; k++) out.push(...f(k), ...f(k + 1));
  return out;
};
const surfLines = [];
for (let tg = 0.1; tg < 1.01; tg += 0.1) surfLines.push(...polyline((j) => toScene(tg, XS[j], pdf(XS[j], tg) + 0.002), NX));
for (let xg = -4; xg <= 4; xg++) surfLines.push(...polyline((i) => toScene(TS[i], xg, pdf(xg, TS[i]) + 0.002), NT));
segments(surfLines, '#666', 0.18);

const floor = [];
for (let tg = 0; tg <= 1.001; tg += 0.1) floor.push(...toScene(tg, -4, 0), ...toScene(tg, 4, 0));
for (let xg = -4; xg <= 4; xg++) floor.push(...toScene(0, xg, 0), ...toScene(1, xg, 0));
segments(floor, '#ddd', 0.8);
const box = new THREE.EdgesGeometry(new THREE.BoxGeometry(LT, LZ, LX)).translate(0, LZ / 2, 0);
scene.add(new THREE.LineSegments(box, new THREE.LineBasicMaterial({ color: '#ccc' })));

// ---------------------------------------------------------------- labels
function label(html, [x, y, z], style = '') {
  const div = document.createElement('div');
  div.innerHTML = html;
  div.style.cssText = 'font: 12px sans-serif; color: #777; white-space: nowrap;' + style;
  const o = new CSS2DObject(div);
  o.position.set(x, y, z);
  scene.add(o);
}
const off = 0.09, title = 'font-size: 14px; color: #444; font-style: italic;';
const dx = off * 8 / LX, dt = off / LT;   // label offsets in data units
for (const tv of [0, 0.5, 1]) label(String(tv), toScene(tv, 4 + dx, -0.03));
for (const xv of [-4, -2, 0, 2, 4]) label(String(xv), toScene(1 + dt, xv, 0));
for (const pv of [0, 0.3, 0.6]) label(pv.toFixed(1), toScene(-1.5 * dt, 4, pv));
label('t', toScene(0.5, 4 + 2.2 * dx, -0.03), title);
label('x', toScene(1 + 2.6 * dt, 0, 0), title);
label('p<sub>t</sub>(x)', toScene(-4.5 * dt, 4, 0.3), title);
label('data', toScene(0.02, -4, 0.42), 'font-size: 13px; color: #555;');
label('noise ≈ N(0,1)', toScene(0.98, -4, 0.42), 'font-size: 13px; color: #555;');

// ---------------------------------------------------------------- overlays (cheap updates)
function fatLine(color, width, opacity = 1) {
  const line = new Line2(new LineGeometry(), new LineMaterial({
    color, linewidth: width, transparent: opacity < 1, opacity,
  }));
  line.visible = false;
  scene.add(line);
  return line;
}
function setLine(line, xs, ts) {
  const flat = [];
  ts.forEach((t, i) => flat.push(...toScene(t, xs[i], pdf(xs[i], t) + LIFT)));
  line.geometry.setPositions(flat);
  line.visible = true;
}
const slice = fatLine(ACCENT, 4);
const preview = fatLine(DARK, 2, 0.35);
const pinnedLine = fatLine(DARK, 3);
const marker = new THREE.Mesh(new THREE.SphereGeometry(0.02, 20, 12), new THREE.MeshBasicMaterial({ color: DARK }));
scene.add(marker);

// In 1D the probability-flow ODE preserves quantiles, so the path through
// (tc, xc) is x(s) = F_s^{-1}(F_tc(xc)).
const clampU = (u) => Math.min(1 - 1e-6, Math.max(1e-6, u));
const flowPath = (tc, xc) => {
  const u = clampU(model.cdf(xc, tc));
  return { u, x: TS.map((s) => model.quantile(u, s)) };
};

let t = 1, pinned = flowPath(1, 1.2);
setLine(pinnedLine, pinned.x, TS);

// ---------------------------------------------------------------- rendering on demand
let frame = 0;
function render() {
  frame = 0;
  renderer.render(scene, camera);
  labels.render(scene, camera);
}
const requestRender = () => { if (!frame) frame = requestAnimationFrame(render); };
controls.addEventListener('change', requestRender);

new ResizeObserver(() => {
  const w = el.clientWidth;
  renderer.setSize(w, HEIGHT);
  labels.setSize(w, HEIGHT);
  camera.aspect = w / HEIGHT;
  camera.updateProjectionMatrix();
  requestRender();
}).observe(el);

function setT(v) {
  t = v;
  slider.value = v;
  setLine(slice, XS, XS.map(() => t));
  const x = model.quantile(pinned.u, t);
  marker.position.set(...toScene(t, x, pdf(x, t) + LIFT));
  readout.textContent = `t = ${t.toFixed(2)}   x_t = ${x.toFixed(2)}`;
  requestRender();
}

// ---------------------------------------------------------------- interaction
const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(e) {   // pointer event -> [t, x] on the surface, or null
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObject(surface)[0];
  return hit ? fromScene(hit.point) : null;
}

// Hover: faint preview path, at most once per frame; skipped while dragging.
let hoverEvt = null, hoverReq = 0, down = null;
function hover() {
  hoverReq = 0;
  const p = hoverEvt && !down && pick(hoverEvt);
  if (p) setLine(preview, flowPath(...p).x, TS);
  else preview.visible = false;
  requestRender();
}
const cvs = renderer.domElement;
cvs.addEventListener('pointermove', (e) => { hoverEvt = e; if (!hoverReq) hoverReq = requestAnimationFrame(hover); });
cvs.addEventListener('pointerleave', () => { hoverEvt = null; if (!hoverReq) hoverReq = requestAnimationFrame(hover); });

// Click (pointer moved < 5 px, so not an orbit drag): pin the path through the point.
cvs.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
cvs.addEventListener('pointerup', (e) => {
  const moved = down ? Math.hypot(e.clientX - down[0], e.clientY - down[1]) : Infinity;
  down = null;
  const p = moved < 5 && pick(e);
  if (!p) return;
  pinned = flowPath(...p);
  setLine(pinnedLine, pinned.x, TS);
  setT(t);
});

slider.addEventListener('input', () => { stop(); setT(+slider.value); });

// Play: t from 1 down to T_MIN (noise to data) in about 4 s.
const DURATION = 4000;
let anim = 0;
function stop() { cancelAnimationFrame(anim); anim = 0; playBtn.textContent = 'Play'; }
playBtn.addEventListener('click', () => {
  if (anim) return stop();
  const start = performance.now();
  playBtn.textContent = 'Pause';
  const step = (now) => {
    const f = Math.min(1, (now - start) / DURATION);
    setT(1 - f * (1 - T_MIN));
    anim = f < 1 ? requestAnimationFrame(step) : (stop(), 0);
  };
  anim = requestAnimationFrame(step);
});

setT(t);
