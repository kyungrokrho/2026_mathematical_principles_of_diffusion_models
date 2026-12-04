// surface3d.js: the shared 3D scaffold of the p_t(x) demos. Draws the surface over
// (t, x) with its grid, box, and labels, and wires rotate-only orbit, render on demand,
// the fixed end curves p_data (t = 0) and p_1 ~ N(0,1) (t = 1), the current-t slice, and
// the position / t sliders and Play.
// The caller adds its own overlays through the returned helpers.
// ES module; needs core.js (globals: model, linspace, T_MIN).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';

export const BLUE = '#2b6cb0', ORANGE = '#e8710a', DARK = '#222';
// The t color ramp: target p_data (t = 0) to prior p_1 ~ N(0,1) (t = 1). The same two colors
// are used by the end curves, the slice, the t slider track (index.html) and setup.js.
export const T0_COLOR = '#3d4452', T1_COLOR = '#8a929c';
const SURF_LIGHTEN = 0.45;   // the surface body is the ramp color mixed this much toward white

// Canvas height follows the column width (a fixed 480 px left wide blank bands at narrow widths).
const heightFor = (w) => Math.round(Math.min(480, Math.max(300, w * 480 / 704)));
const LT = 1.7, LX = 1.1, LZ = 0.8, PMAX = 0.8;   // scene size of the t, x, p axes (tallest peak of p_data: 0.68)
const LIFT = 0.006;                               // overlays sit slightly above the surface
const TS = linspace(T_MIN, 1, 100);
const XS = linspace(-4, 4, 201);
const NT = TS.length, NX = XS.length;
// The surface heights p_t(x) on the mesh grid, computed once and shared by every demo.
const Z = TS.map((t) => XS.map((x) => model.pdf(x, t)));

// Data (t, x, p) -> scene. t runs left to right, p up, and x toward the camera,
// so the modes at +2.2 and 0.3 sit in front of the wide mode at -1.8.
const toScene = (t, x, p) => [(t - 0.5) * LT, (p / PMAX) * LZ, (x / 8) * LX];
const clampX = (x) => Math.min(4, Math.max(-4, x));

// Height of the RENDERED surface at (t, x): the same triangles as the mesh below (each grid
// cell is split along its b-d diagonal), not the exact p_t(x). The mesh is piecewise linear,
// so on curved parts (narrow peaks, valleys) the exact density lies below or above it; lines
// drawn at the exact height then sink into the surface in places.
function meshZ(t, x) {
  const u = Math.min(NT - 1 - 1e-9, Math.max(0, (t - TS[0]) / (TS[1] - TS[0])));
  const v = Math.min(NX - 1 - 1e-9, Math.max(0, (x - XS[0]) / (XS[1] - XS[0])));
  const i = Math.floor(u), j = Math.floor(v), fu = u - i, fv = v - j;
  const a = Z[i][j], b = Z[i][j + 1], d = Z[i + 1][j], e = Z[i + 1][j + 1];
  return fu + fv <= 1 ? a + fu * (d - a) + fv * (b - a)
    : e + (1 - fu) * (b - e) + (1 - fv) * (d - e);
}
export const onSurf = (t, x, lift = LIFT) => toScene(t, clampX(x), meshZ(t, clampX(x)) + lift);

// Push the segment (t1, x1) -> (t2, x2) onto `out` as a curve ON the surface. A long
// jump in x is split into pieces no longer than the x grid spacing; a single straight
// chord would cut through the air above or below the surface. Returns the piece count.
const DX = 0.04;
export function pushSurfSegment(out, t1, x1, t2, x2) {
  const n = Math.max(1, Math.ceil(Math.abs(clampX(x2) - clampX(x1)) / DX));
  let prev = onSurf(t1, x1);
  for (let i = 1; i <= n; i++) {
    const f = i / n, cur = onSurf(t1 + f * (t2 - t1), x1 + f * (x2 - x1));
    out.push(...prev, ...cur);
    prev = cur;
  }
  return n;
}

// container: the plot div. controls: { slider (t), tValue, play, readout, x, xValue, views },
// where x is the position slider, xValue / tValue show the two slider values, and views holds
// the camera preset buttons (button[data-view="top" | "front" | "oblique"]).
// play: { from, to, duration } in t. onT(t): update overlays for time t, return the readout
// text. onX(x): the position slider moved (called at most once per animation frame).
export function createSurfaceDemo({ container: el, controls: ui, play, onT, onX }) {
  // ---------------------------------------------------------------- scene
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  el.style.position = 'relative';
  let HEIGHT = heightFor(el.clientWidth || 704);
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

  // Three camera presets. Oblique: the default 3D view. Top: straight down on the x-t plane,
  // t to the right. Seen from above with t to the right, +x points DOWN the screen; that is
  // also where +x points in the oblique view (toward the viewer), so tilting the oblique view
  // up to vertical, by drag or by the button, keeps the same orientation and orbiting from
  // Top behaves normally. A small field of view makes Top look nearly orthographic.
  const REF_ASPECT = 704 / 480;   // the oblique view is framed for a 704 x 480 px canvas
  const VIEWS = {
    oblique: { target: new THREE.Vector3(0.05, 0.12, 0), fov: 30,
      dir: new THREE.Vector3(0.85, 1.05, 1.75), dist: 1.75 * Math.hypot(0.85, 1.05, 1.75),
      fit: (aspect) => Math.max(1, REF_ASPECT / aspect) },
    // Front: from beyond t = 1 looking back along t toward the target, raised; x runs across
    // the screen (+x on the left) and the end curves stand one behind the other.
    front: { target: new THREE.Vector3(0, 0.26, 0), fov: 30,
      dir: new THREE.Vector3(1, 0.6, 0), dist: 3.6,
      fit: (aspect) => Math.max(1, (LX + 0.5) / (LT * 0.75) / aspect) },
    top: { target: new THREE.Vector3(0, 0.2, 0), fov: 10,
      dir: new THREE.Vector3(0, 1, 0.002), dist: 1,
      // visible box: LT + room for the x labels across, LX + room for the t labels down
      fit: (aspect) => Math.max(1.5 / 2, (LT + 0.45) / 2 / aspect) / Math.tan((10 / 2) * Math.PI / 180) },
  };
  const camera = new THREE.PerspectiveCamera(VIEWS.oblique.fov, 1, 0.1, 50);
  const orbit = new OrbitControls(camera, renderer.domElement);
  // Drag-rotate: slower than the default, and the azimuth (around the vertical, atan2(x, z))
  // limited to +-70 deg around the oblique preset (26 deg). OrbitControls.update() clamps every
  // camera move, the preset tweens included, so the range must also hold Top (0 deg) and
  // Front (90 deg); +-70 deg around 26 deg already does, the min / max below make sure.
  const az = (d) => Math.atan2(d.x, d.z), AZ = 70 * Math.PI / 180, PAD = 5 * Math.PI / 180;
  const azs = Object.values(VIEWS).map((v) => az(v.dir)), az0 = az(VIEWS.oblique.dir);
  Object.assign(orbit, { enableZoom: false, enablePan: false, minPolarAngle: 0, maxPolarAngle: Math.PI / 2 - 0.05,
    rotateSpeed: 0.5, minAzimuthAngle: Math.min(az0 - AZ, ...azs.map((a) => a - PAD)),
    maxAzimuthAngle: Math.max(az0 + AZ, ...azs.map((a) => a + PAD)) });
  let view = 'oblique';   // the last preset (frames the camera on resize)
  const viewPose = (name, aspect) => {   // camera position and target of a view at this aspect
    const v = VIEWS[name];
    return { target: v.target, pos: v.dir.clone().setLength(v.dist * v.fit(aspect)).add(v.target), fov: v.fov };
  };
  {
    const p = viewPose('oblique', REF_ASPECT);
    orbit.target.copy(p.target);
    camera.position.copy(p.pos);
    orbit.update();
  }

  // ---------------------------------------------------------------- surface (built once)
  const pos = new Float32Array(NT * NX * 3), col = new Float32Array(NT * NX * 3);
  const zmax = Math.max(...Z.map((r) => Math.max(...r)));
  // Color ramp along t (like a colorbar), lightened for the body, with a little height
  // shading on top. Neutral, so the blue and orange overlays stay distinct.
  const c0 = new THREE.Color(T0_COLOR), c1 = new THREE.Color(T1_COLOR), white = new THREE.Color('#fff');
  const ramp = (t, out = new THREE.Color()) => out.lerpColors(c0, c1, t);
  const c = new THREE.Color();
  for (let i = 0; i < NT; i++) for (let j = 0; j < NX; j++) {
    const k = 3 * (i * NX + j);
    pos.set(toScene(TS[i], XS[j], Z[i][j]), k);
    ramp(TS[i], c).lerp(white, SURF_LIGHTEN).multiplyScalar(1 - 0.12 * Z[i][j] / zmax).toArray(col, k);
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

  // Faint lines: grid on the surface, floor grid, and the bounding box. They write no depth:
  // drawn before the surface and the paths, depth-writing grid lines punched white holes in
  // the surface and hid stretches of the paths behind them.
  function segments(pts, color, opacity) {
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    scene.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false })));
  }
  const polyline = (f, n) => {   // consecutive points as segment pairs
    const out = [];
    for (let k = 0; k < n - 1; k++) out.push(...f(k), ...f(k + 1));
    return out;
  };
  const surfLines = [];
  for (let tg = 0.1; tg < 1.01; tg += 0.1) surfLines.push(...polyline((j) => onSurf(tg, XS[j], 0.002), NX));
  for (let xg = -4; xg <= 4; xg++) surfLines.push(...polyline((i) => onSurf(TS[i], xg, 0.002), NT));
  segments(surfLines, '#666', 0.18);

  const floor = [];
  for (let tg = 0; tg <= 1.001; tg += 0.1) floor.push(...toScene(tg, -4, 0), ...toScene(tg, 4, 0));
  for (let xg = -4; xg <= 4; xg++) floor.push(...toScene(0, xg, 0), ...toScene(1, xg, 0));
  segments(floor, '#ddd', 0.8);
  const box = new THREE.EdgesGeometry(new THREE.BoxGeometry(LT, LZ, LX)).translate(0, LZ / 2, 0);
  scene.add(new THREE.LineSegments(box, new THREE.LineBasicMaterial({ color: '#ccc', transparent: true, depthWrite: false })));

  // ---------------------------------------------------------------- labels
  const viewLabels = { oblique: [], top: [] };
  function label(html, [x, y, z], style = '', views = ['oblique']) {
    const div = document.createElement('div');
    div.innerHTML = html;
    div.style.cssText = 'font: 12px sans-serif; color: #777; white-space: nowrap;' + style;
    const o = new CSS2DObject(div);
    o.position.set(x, y, z);
    scene.add(o);
    for (const v of views) viewLabels[v].push(o);
  }
  const off = 0.09, title = 'font-size: 14px; color: #444; font-style: italic;';
  const dx = off * 8 / LX, dt = off / LT;   // label offsets in data units
  for (const tv of [0, 0.5, 1]) label(String(tv), toScene(tv, 4 + dx, -0.03));
  for (const xv of [-4, -2, 0, 2, 4]) label(String(xv), toScene(1 + dt, xv, 0));
  for (const pv of [0, 0.4, 0.8]) label(pv.toFixed(1), toScene(-1.5 * dt, 4, pv));
  label('t', toScene(0.5, 4 + 2.2 * dx, -0.03), title);
  label('x', toScene(1 + 2.6 * dt, 0, 0), title);
  // axis title above the top tick (a title left of the ticks was cut off in narrow columns)
  label('p<sub>t</sub>(x)', toScene(-1.5 * dt, 4, 0.93), title);
  // target label above the box: the peak at x = -1.8 (0.68) would cover it lower down
  label('target p<sub>data</sub>', toScene(0.02, -4, 0.9), 'font-size: 13px; color: #555;');
  label('prior ≈ N(0,1)', toScene(0.98, -4, 0.57), 'font-size: 13px; color: #555;');
  // Top view (+x points down the screen): t ticks along the bottom (x = +4 edge), x ticks on
  // the left (t = 0 edge), titles above (x = -4 edge), no p axis.
  const T = ['top'], tdx = 0.32, tdt = 0.07;   // tdt: clear of the p_data profile at t = 0
  for (const tv of [0, 0.5, 1]) label(String(tv), toScene(tv, 4 + tdx, 0), '', T);
  for (const xv of [-4, -2, 0, 2, 4]) label(String(xv), toScene(-tdt, xv, 0), '', T);
  label('t', toScene(0.5, 4 + 2.2 * tdx, 0), title, T);
  label('x', toScene(-1.9 * tdt, 0, 0), title, T);
  label('target p<sub>data</sub>', toScene(0.06, -4 - tdx, 0), 'font-size: 13px; color: #555;', T);
  label('prior ≈ N(0,1)', toScene(0.94, -4 - tdx, 0), 'font-size: 13px; color: #555;', T);
  let shownLabels = '';
  function showLabels(name) {
    if (name === shownLabels) return;
    shownLabels = name;
    for (const v in viewLabels) for (const o of viewLabels[v]) o.visible = v === name;
  }

  // ---------------------------------------------------------------- overlay helpers
  const lineMat = (color, width, opacity, dashed = false) => new LineMaterial({
    color, linewidth: width, transparent: opacity < 1, opacity, dashed, dashSize: 0.05, gapSize: 0.03,
  });
  // A line geometry draws at most as many points as it had when first rendered (three.js caches
  // the instance count of its buffers), so a longer polyline set later was cut short. Give the
  // object a new geometry whenever its length changes.
  const fresh = (obj, Geometry, n) => {
    if (obj.userData.n === n) return;
    if (obj.userData.n !== undefined) { obj.geometry.dispose(); obj.geometry = new Geometry(); }
    obj.userData.n = n;
  };
  const onTop = (o, order = 2) => { o.renderOrder = order; o.visible = false; scene.add(o); return o; };

  // One polyline on the surface: set(xs, ts). With heights zs, set(xs, ts, zs) draws it at
  // those p values instead (off the surface, e.g. a curve standing in the t = 0 plane).
  function addLine(color, width, opacity = 1, { dashed = false, order = 2, lift = LIFT } = {}) {
    const line = onTop(new Line2(new LineGeometry(), lineMat(color, width, opacity, dashed)), order);
    return {
      set(xs, ts, zs) {
        const flat = [];
        ts.forEach((t, i) => flat.push(...(zs ? toScene(t, clampX(xs[i]), zs[i] + lift) : onSurf(t, xs[i], lift))));
        fresh(line, LineGeometry, flat.length);
        line.geometry.setPositions(flat);
        if (dashed) line.computeLineDistances();
        line.visible = true;
      },
      visible(v) { line.visible = v; },
      color: line.material.color,
      material: line.material,
    };
  }
  // Many segments in one draw call: set(flat [x1,y1,z1,x2,y2,z2, ...] in scene units);
  // show(n) draws only the first n segments.
  function addSegments(color, width, opacity = 1) {
    const segs = onTop(new LineSegments2(new LineSegmentsGeometry(), lineMat(color, width, opacity)));
    return {
      set(flat) { fresh(segs, LineSegmentsGeometry, flat.length); segs.geometry.setPositions(flat); segs.visible = true; },
      show(n) { segs.geometry.instanceCount = n; },
    };
  }
  // n small spheres: set(k, t, x), visible(v). outline: a thin white rim (a slightly larger
  // white sphere, back faces only, around each). Spheres are in the transparent pass (after
  // the surface); as opaque objects they were drawn first and the semi-transparent surface
  // was then blended over their lower half.
  // above: draw after everything else and ignore depth, so the sphere is never hidden by the
  // surface or the lines (used for the start / end markers). Their scale follows the camera
  // (see render) so they keep the on-screen size they have in the oblique view.
  const aboveDots = [];
  let aboveScale = 1;
  function addDots(n, color, radius, { opacity = 1, outline = false, above = false } = {}) {
    const depthTest = !above;
    const meshes = [onTop(new THREE.InstancedMesh(new THREE.SphereGeometry(radius, 20, 12),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest }), n), above ? 7 : 2)];
    if (outline) meshes.push(onTop(new THREE.InstancedMesh(new THREE.SphereGeometry(radius * 1.18, 20, 12),
      new THREE.MeshBasicMaterial({ color: '#fff', side: THREE.BackSide, transparent: true, depthTest }), n), above ? 6 : 2));
    const m = new THREE.Matrix4(), at = [];
    for (const mesh of meshes) mesh.visible = true;
    const write = (k) => {
      const c = above ? aboveScale : 1;
      m.makeScale(c, c, c).setPosition(...at[k]);
      for (const mesh of meshes) { mesh.setMatrixAt(k, m); mesh.instanceMatrix.needsUpdate = true; }
    };
    if (above) aboveDots.push(() => at.forEach((_, k) => write(k)));
    return {
      set(k, t, x) { at[k] = onSurf(t, x); write(k); },
      visible(v) { for (const mesh of meshes) mesh.visible = v; },
    };
  }
  // A translucent fill standing in a constant-t plane, between p = 0 and the curve zs over xs:
  // set(xs, t, zs), visible(v). The buffers are reused while the point count stays the same.
  function addFill(color, opacity, { order = 2 } = {}) {
    const mesh = onTop(new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide,
    })), order);
    return {
      set(xs, t, zs) {
        const n = xs.length;
        if (mesh.userData.n !== n) {
          mesh.geometry.dispose();
          mesh.geometry = new THREE.BufferGeometry();
          mesh.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6 * n), 3));
          const ix = [];
          for (let i = 0; i < n - 1; i++) ix.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
          mesh.geometry.setIndex(ix);
          mesh.userData.n = n;
        }
        const p = mesh.geometry.attributes.position;
        for (let i = 0; i < n; i++) {
          p.array.set(toScene(t, clampX(xs[i]), 0), 6 * i);
          p.array.set(toScene(t, clampX(xs[i]), zs[i]), 6 * i + 3);
        }
        p.needsUpdate = true;
        mesh.geometry.computeBoundingSphere();
        mesh.visible = true;
      },
      visible(v) { mesh.visible = v; },
    };
  }
  // A tint over the surface (same vertices, lifted a hair): setAlpha((t, x) => a in [0, 1]).
  function addTint(color) {
    const p = pos.slice();
    for (let k = 1; k < p.length; k += 3) p[k] += 0.002;
    const rgba = new Float32Array(NT * NX * 4), rgb = new THREE.Color(color).toArray();
    for (let v = 0; v < NT * NX; v++) rgba.set(rgb, 4 * v);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p, 3));
    g.setAttribute('color', new THREE.BufferAttribute(rgba, 4));
    g.setIndex(idx);
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide,
    }));
    mesh.renderOrder = 1;   // after the gray surface, before lines and dots
    scene.add(mesh);
    return {
      setAlpha(f) {
        for (let i = 0; i < NT; i++) for (let j = 0; j < NX; j++) rgba[4 * (i * NX + j) + 3] = f(TS[i], XS[j]);
        g.attributes.color.needsUpdate = true;
      },
    };
  }

  // ---------------------------------------------------------------- rendering on demand
  let frame = 0;
  const offset = new THREE.Vector3();
  function render() {
    frame = 0;
    // Labels follow the camera: looking (nearly) straight down -> Top labels, else oblique.
    offset.subVectors(camera.position, orbit.target);
    showLabels(offset.angleTo(camera.up) < 0.35 ? 'top' : 'oblique');
    // Markers: scale with the visible half-height at the target, relative to the oblique preset.
    const o = VIEWS.oblique, half = (fov) => Math.tan(fov / 2 * Math.PI / 180);
    const c = offset.length() * half(camera.fov) / (o.dist * o.fit(camera.aspect) * half(o.fov));
    if (Math.abs(c - aboveScale) > 1e-3) { aboveScale = c; aboveDots.forEach((f) => f()); }
    renderer.render(scene, camera);
    labels.render(scene, camera);
  }
  const requestRender = () => { if (!frame) frame = requestAnimationFrame(render); };
  orbit.addEventListener('change', requestRender);

  new ResizeObserver(() => {
    const w = el.clientWidth;
    HEIGHT = heightFor(w);
    el.style.height = HEIGHT + 'px';
    renderer.setSize(w, HEIGHT);
    labels.setSize(w, HEIGHT);
    camera.aspect = w / HEIGHT;
    camera.updateProjectionMatrix();
    // narrower than the reference column: back the camera off so the box still fits
    const v = VIEWS[view];
    camera.position.sub(orbit.target).setLength(v.dist * v.fit(camera.aspect)).add(orbit.target);
    orbit.update();
    requestRender();
  }).observe(el);

  // ---------------------------------------------------------------- current t
  // Fixed end curves: target p_data (solid) and the true p_1 (dashed), which is close to
  // N(0,1) (sup-norm difference 0.013 with alpha_1 = 0.08).
  addLine(T0_COLOR, 3, 0.999).set(XS, XS.map(() => T_MIN));
  addLine(T1_COLOR, 3, 0.999, { dashed: true }).set(XS, XS.map(() => 1));
  // The moving slice: ramp color at the current t, over a thin white halo.
  // Both are drawn in the transparent pass (opacity just under 1), after the surface, so the
  // surface does not wash out the halo; the halo writes no depth, so the slice never z-fights it.
  // Lifted a little more than the end curves, so at t = 0 / 1 the slice does not z-fight them.
  const halo = addLine('#fff', 6.5, 0.99, { order: 3, lift: 2 * LIFT }), slice = addLine(T0_COLOR, 3.5, 0.99, { order: 4, lift: 2 * LIFT });
  halo.material.depthWrite = false;
  let t = +ui.slider.value;
  function setT(v) {
    t = v;
    ui.slider.value = v;
    ui.tValue.textContent = t.toFixed(2);
    const ts = XS.map(() => t);
    halo.set(XS, ts);
    slice.set(XS, ts);
    ramp(t, slice.color);
    // At the two ends the slice would sit on the fixed end curve (and z-fight it); show the
    // end curve alone there.
    const atEnd = t < TS[0] + 0.005 || t > 1 - 0.005;
    halo.visible(!atEnd);
    slice.visible(!atEnd);
    ui.readout.textContent = onT(t);
    requestRender();
  }

  // ---------------------------------------------------------------- interaction
  const showX = () => { ui.xValue.textContent = (+ui.x.value).toFixed(2); };
  let xReq = 0;   // throttle: one onX per animation frame while dragging
  ui.x.addEventListener('input', () => {
    showX();
    if (!xReq) xReq = requestAnimationFrame(() => { xReq = 0; onX(+ui.x.value); });
  });
  showX();
  ui.slider.addEventListener('input', () => { stop(); setT(+ui.slider.value); });

  // Camera presets: each press tweens target, spherical offset and fov to the preset over
  // 400 ms (render on demand). Pressing again from the preset is a no-op tween.
  let tween = 0;
  function goTo(name) {
    cancelAnimationFrame(tween);
    view = name;
    const to = viewPose(name, camera.aspect);
    const s0 = new THREE.Spherical().setFromVector3(camera.position.clone().sub(orbit.target));
    const s1 = new THREE.Spherical().setFromVector3(to.pos.clone().sub(to.target));
    let dTheta = s1.theta - s0.theta;   // shortest way round
    dTheta -= 2 * Math.PI * Math.round(dTheta / (2 * Math.PI));
    const t0 = orbit.target.clone(), f0 = camera.fov, start = performance.now(), s = new THREE.Spherical();
    const step = (now) => {
      const u = Math.min(1, (now - start) / 400), e = u * u * (3 - 2 * u);   // smoothstep
      s.set(s0.radius + e * (s1.radius - s0.radius), s0.phi + e * (s1.phi - s0.phi), s0.theta + e * dTheta);
      orbit.target.lerpVectors(t0, to.target, e);
      camera.position.setFromSpherical(s).add(orbit.target);
      camera.fov = f0 + e * (to.fov - f0);
      camera.updateProjectionMatrix();
      orbit.update();
      requestRender();
      tween = u < 1 ? requestAnimationFrame(step) : 0;
    };
    tween = requestAnimationFrame(step);
  }
  ui.views.querySelectorAll('button[data-view]').forEach((b) => b.addEventListener('click', () => goTo(b.dataset.view)));
  orbit.addEventListener('start', () => { cancelAnimationFrame(tween); tween = 0; });   // a drag wins over a tween
  renderer.domElement.addEventListener('dblclick', () => goTo('oblique'));

  let anim = 0;
  function stop() { cancelAnimationFrame(anim); anim = 0; ui.play.textContent = 'Play'; }
  ui.play.addEventListener('click', () => {
    if (anim) return stop();
    const start = performance.now();
    ui.play.textContent = 'Pause';
    const step = (now) => {
      const f = Math.min(1, (now - start) / play.duration);
      setT(play.from + f * (play.to - play.from));
      anim = f < 1 ? requestAnimationFrame(step) : (stop(), 0);
    };
    anim = requestAnimationFrame(step);
  });

  return {
    addLine, addSegments, addDots, addTint, addFill, requestRender, setT,
    get t() { return t; },
    get x() { return +ui.x.value; },
    marker(color, radius) {   // a single outlined sphere drawn on top of everything: set(t, x)
      const d = addDots(1, color, radius, { outline: true, above: true });
      return (tt, x) => d.set(0, tt, x);
    },
  };
}
