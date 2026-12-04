// demo1.js: the marginals p_t(x) as a surface over (t, x). One data point x0 is
// noised along K random forward paths; an orange overlay shows q(x_t | x0).
// ES module; needs core.js (globals).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';

const el = document.getElementById('demo1-plot');
const slider = document.getElementById('demo1-t');
const playBtn = document.getElementById('demo1-play');
const noiseBtn = document.getElementById('demo1-noise');
const readout = document.getElementById('demo1-readout');

const ACCENT = '#e8710a', DARK = '#222', SLICE = '#333';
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
camera.position.copy(target).add(new THREE.Vector3(0.85, 1.05, 1.75).multiplyScalar(1.75));
const controls = new OrbitControls(camera, renderer.domElement);
const CAM_DIST = camera.position.distanceTo(target), REF_ASPECT = 704 / HEIGHT;   // framed for a 704 px column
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
label('target p<sub>data</sub>', toScene(0.02, -4, 0.42), 'font-size: 13px; color: #555;');
label('prior N(0,1)', toScene(0.98, -4, 0.42), 'font-size: 13px; color: #555;');

// ---------------------------------------------------------------- forward noise
// Exact VP forward process, linear in x0:  x_t = alpha_t x0 + n(t), where n is the
// OU noise with n(0) = 0. Simulate K noise paths once on a fine grid; any x0 is
// then just a shift by alpha_t x0.
const K = 8, NP = 250;
const TP = linspace(T_MIN, 1, NP);
const AP = TP.map((s) => model.sch.alpha(s)), SP = TP.map((s) => model.sch.sigma(s));
const noise = Array.from({ length: K }, () => new Float64Array(NP));

function rng(seed) {   // mulberry32 + Box-Muller -> standard normals
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let r = Math.imul(a ^ (a >>> 15), 1 | a);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}
function simulateNoise(seed) {
  const gauss = rng(seed);
  for (const n of noise) {
    n[0] = SP[0] * gauss();   // n(T_MIN) ~ N(0, sigma_{T_MIN}^2), starting from n(0) = 0
    for (let i = 1; i < NP; i++) {
      const r = AP[i] / AP[i - 1];
      n[i] = r * n[i - 1] + Math.sqrt(Math.max(0, SP[i] ** 2 - r * r * SP[i - 1] ** 2)) * gauss();
    }
  }
}

// ---------------------------------------------------------------- overlays (cheap updates)
function fatLine(color, width, opacity = 1, Kind = Line2, Geom = LineGeometry) {
  const line = new Kind(new Geom(), new LineMaterial({
    color, linewidth: width, transparent: opacity < 1, opacity,
  }));
  line.visible = false;
  line.renderOrder = 2;
  scene.add(line);
  return line;
}
const clampX = (x) => Math.min(4, Math.max(-4, x));
const onSurf = (t, x) => toScene(t, clampX(x), pdf(clampX(x), t) + LIFT);
function setLine(line, xs, ts) {
  const flat = [];
  ts.forEach((t, i) => flat.push(...onSurf(t, xs[i])));
  line.geometry.setPositions(flat);
  line.visible = true;
}
const paths = fatLine('#333', 1.5, 0.6, LineSegments2, LineSegmentsGeometry);   // all K paths, one draw call
const bandHi = fatLine(ACCENT, 1.5, 0.9), bandLo = fatLine(ACCENT, 1.5, 0.9);    // alpha_t x0 +- 2 sigma_t
const slice = fatLine(SLICE, 3);
const x0Marker = new THREE.Mesh(new THREE.SphereGeometry(0.022, 20, 12), new THREE.MeshBasicMaterial({ color: DARK }));
scene.add(x0Marker);
const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.012, 12, 8), new THREE.MeshBasicMaterial({ color: '#333', transparent: true, opacity: 0.6 }), K);
dots.renderOrder = 2;
scene.add(dots);

let t = +slider.value, x0 = 2.0, seed = 1;

function drawPaths() {
  const flat = [];
  for (const n of noise) {
    let prev = onSurf(TP[0], AP[0] * x0 + n[0]);
    for (let i = 1; i < NP; i++) {
      const cur = onSurf(TP[i], AP[i] * x0 + n[i]);
      flat.push(...prev, ...cur);
      prev = cur;
    }
  }
  paths.geometry.setPositions(flat);
  paths.visible = true;
}

// The area: an overlay on the surface (same vertices, lifted a hair) whose per-vertex
// alpha is q(x_t | x0) = N(alpha_t x0, sigma_t^2), scaled to 1 at the centre.
// sigma is floored at the grid spacing so the band stays visible near t = 0.
const bandPos = pos.slice();
for (let k = 1; k < bandPos.length; k += 3) bandPos[k] += 0.002;
const bandCol = new Float32Array(NT * NX * 4);
const orange = new THREE.Color(ACCENT).toArray(), SMIN = XS[1] - XS[0];
for (let v = 0; v < NT * NX; v++) bandCol.set(orange, 4 * v);
const bandGeom = new THREE.BufferGeometry();
bandGeom.setAttribute('position', new THREE.BufferAttribute(bandPos, 3));
bandGeom.setAttribute('color', new THREE.BufferAttribute(bandCol, 4));
bandGeom.setIndex(idx);
const band = new THREE.Mesh(bandGeom, new THREE.MeshBasicMaterial({
  vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide,
}));
band.renderOrder = 1;   // after the gray surface, before the lines and dots
scene.add(band);
function tint() {
  for (let i = 0; i < NT; i++) {
    const m = model.sch.alpha(TS[i]) * x0, s = Math.max(model.sch.sigma(TS[i]), SMIN);
    for (let j = 0; j < NX; j++) bandCol[4 * (i * NX + j) + 3] = 0.6 * Math.exp(-((XS[j] - m) ** 2) / (2 * s * s));
  }
  bandGeom.attributes.color.needsUpdate = true;
}

function setX0(v) {
  x0 = Math.min(3.5, Math.max(-3.5, v));
  x0Marker.position.set(...onSurf(TS[0], x0));
  drawPaths();
  tint();
  setLine(bandHi, TP.map((s, i) => AP[i] * x0 + 2 * SP[i]), TP);
  setLine(bandLo, TP.map((s, i) => AP[i] * x0 - 2 * SP[i]), TP);
  setT(t);
}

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
  // narrower than the reference column: back the camera off so the box still fits
  camera.position.sub(target).setLength(CAM_DIST * Math.max(1, REF_ASPECT / camera.aspect)).add(target);
  requestRender();
}).observe(el);

const mtx = new THREE.Matrix4();
function setT(v) {
  t = v;
  slider.value = v;
  setLine(slice, XS, XS.map(() => t));
  // each path at time t: linear interpolation on the path grid
  const u = Math.min(NP - 1, Math.max(0, (t - T_MIN) / (1 - T_MIN) * (NP - 1)));
  const i = Math.min(NP - 2, Math.floor(u)), f = u - i;
  const a = model.sch.alpha(t), s = model.sch.sigma(t);
  noise.forEach((n, k) => {
    const x = a * x0 + n[i] + f * (n[i + 1] - n[i]);
    dots.setMatrixAt(k, mtx.makeTranslation(...onSurf(t, x)));
  });
  dots.instanceMatrix.needsUpdate = true;
  readout.textContent = `t = ${t.toFixed(2)}   x_t = α·x₀ + σ·ε = ${a.toFixed(2)}·(${x0.toFixed(2)}) + ${s.toFixed(2)}·ε`;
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

// Click (pointer moved < 5 px, so not an orbit drag): x0 = x of the clicked point.
const cvs = renderer.domElement;
let down = null;
cvs.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
cvs.addEventListener('pointerup', (e) => {
  const moved = down ? Math.hypot(e.clientX - down[0], e.clientY - down[1]) : Infinity;
  down = null;
  const p = moved < 5 && pick(e);
  if (p) setX0(p[1]);
});

slider.addEventListener('input', () => { stop(); setT(+slider.value); });
noiseBtn.addEventListener('click', () => { simulateNoise(++seed); setX0(x0); });

// Play: t from T_MIN up to 1 (data to noise) in about 4 s.
const DURATION = 4000;
let anim = 0;
function stop() { cancelAnimationFrame(anim); anim = 0; playBtn.textContent = 'Play'; }
playBtn.addEventListener('click', () => {
  if (anim) return stop();
  const start = performance.now();
  playBtn.textContent = 'Pause';
  const step = (now) => {
    const f = Math.min(1, (now - start) / DURATION);
    setT(T_MIN + f * (1 - T_MIN));
    anim = f < 1 ? requestAnimationFrame(step) : (stop(), 0);
  };
  anim = requestAnimationFrame(step);
});

simulateNoise(seed);
setX0(x0);

