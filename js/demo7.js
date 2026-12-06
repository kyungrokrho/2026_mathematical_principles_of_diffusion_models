// demo7.js (section 6, comparison, Fig. 19): from one start x1, the exact ODE path (dark) and the
// paths of DDIM, DEIS (3 points) and DPM-Solver-2 on the p_t(x) surface, each through its own
// states at its own grid times, for one NFE budget. DDIM and DEIS take NFE steps of one call,
// DPM-Solver-2 takes NFE / 2 steps of two calls. All grids are uniform in lambda (solvers.js).
// Below, a small chart of the mean end error against NFE (log scale) over 2000 starts, with a
// marker at the chosen NFE.
// ES module; needs core.js and solvers.js (globals). Local modules are loaded with this
// module's own ?v= query, like demo1.js.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const NFES = [4, 6, 8, 10, 12, 14, 16, 18, 20];
const SOLVERS = [
  { key: 'ddim', name: 'DDIM', color: '#0072B2', path: (x, n) => ddim(x, n), ends: (xs, n) => ddimEndpoints(xs, n), steps: (n) => n },
  { key: 'deis', name: 'DEIS, 3 points', color: '#009E73', path: (x, n) => deis(x, n, 3), ends: (xs, n) => deisEndpoints(xs, n, 3), steps: (n) => n },
  { key: 'dpm', name: 'DPM-Solver-2', color: '#D55E00', path: (x, n) => dpmSolver2(x, n), ends: (xs, n) => dpmSolver2Endpoints(xs, n), steps: (n) => n / 2 },
];
const exactEnd = (x1) => model.quantile(model.cdf(x1, 1), T_MIN);
const fmtE = (v) => (v >= 0.01 ? v.toFixed(3) : v.toPrecision(2));

// ---------------------------------------------------------------- 3D demo
// The surface scaffold expects a t slider, a t value, Play and a readout. This figure shows
// the finished paths only, so those controls are detached elements that never reach the page.
const detached = (tag, attrs = {}) => Object.assign(document.createElement(tag), attrs);
let x1 = +$('demo7-x').value, nfe = NFES[+$('demo7-n').value];
const demo = createSurfaceDemo({
  container: $('demo7-plot'),
  controls: { slider: detached('input', { type: 'range', min: T_MIN, max: 1, step: 0.001, value: T_MIN }), tValue: detached('span'),
    play: detached('button'), readout: detached('span'), x: $('demo7-x'), xValue: $('demo7-xval'), views: $('demo7-views') },
  play: { from: 1, to: T_MIN, duration: 1 },
  onT: () => '',
  onX: (v) => { x1 = v; draw(); },
});

const DENSE = ddpmGrid(600).map(ddpmDrawT);
const exactLine = demo.addLine(DARK, 3, 0.95);
const exactDot = demo.addDots(1, DARK, 0.05, { outline: true, above: true });   // larger, so it shows around a solver's dot on top
const MAXS = NFES[NFES.length - 1] + 1;
const lines = SOLVERS.map((s) => demo.addSegments(s.color, 2.2, 0.95));
const states = SOLVERS.map((s) => demo.addDots(MAXS, s.color, 0.022, { outline: true }));
const ends = SOLVERS.map((s) => demo.addDots(1, s.color, 0.032, { outline: true, above: true }));
const start = demo.marker(DARK, 0.045);

const readout = $('demo7-readout');
function draw() {
  const u = model.cdf(x1, 1), ex = exactEnd(x1);
  exactLine.set(DENSE.map((t) => model.quantile(u, t)), DENSE);
  exactDot.set(0, T_MIN, ex);
  start(1, x1);
  const rows = [];
  SOLVERS.forEach((s, k) => {
    const p = s.path(x1, nfe), flat = [];
    for (let i = 0; i + 1 < p.length; i++) pushSurfSegment(flat, ddpmDrawT(p[i].t), p[i].x, ddpmDrawT(p[i + 1].t), p[i + 1].x);
    lines[k].set(flat);
    for (let i = 0; i < MAXS; i++) { const q = p[Math.min(i, p.length - 1)]; states[k].set(i, ddpmDrawT(q.t), q.x); }
    const end = p[p.length - 1].x;
    ends[k].set(0, T_MIN, end);
    rows.push(`<span style="color:${s.color}; font-weight: bold;">${s.name}</span>, ${s.steps(nfe)} steps, error ${fmtE(Math.abs(end - ex))}`);
  });
  readout.innerHTML = rows.join('<br>');
  demo.setT(T_MIN);
}

// ---------------------------------------------------------------- error against NFE (2000 starts)
const M = 2000;
const X1S = Float64Array.from(quantileSamples(model, M, 1));
const EX = X1S.map(exactEnd);
const ERR = NFES.map(() => null);   // ERR[i][key]: mean |end - exact end|
function ensure(i) {
  if (ERR[i]) return ERR[i];
  const r = {};
  for (const s of SOLVERS) {
    const e = s.ends(X1S, NFES[i]);
    let sum = 0;
    for (let j = 0; j < M; j++) sum += Math.abs(e[j] - EX[j]);
    r[s.key] = sum / M;
  }
  return (ERR[i] = r);
}

const add = (parent, tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const a in attrs) e.setAttribute(a, attrs[a]);
  if (text !== undefined) e.innerHTML = text;
  parent.appendChild(e);
  return e;
};
const cel = $('demo7-err');
const svg = add(cel, 'svg', {});
svg.style.cssText = 'display: block; font: 12px sans-serif; cursor: pointer;';
const TOP = 30, PH = 150, LEFT = 46, RIGHT = 92, H = TOP + PH + 38;
const YL = [3e-3, 5];
let PW = 0;
const sx = (n) => LEFT + (n - NFES[0]) / (NFES[NFES.length - 1] - NFES[0]) * PW;
const sy = (e) => TOP + PH - Math.log(e / YL[0]) / Math.log(YL[1] / YL[0]) * PH;
function drawChart() {
  const W = cel.clientWidth;
  if (W < 200) return;
  PW = W - LEFT - RIGHT;
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);
  svg.replaceChildren();
  add(svg, 'text', { x: LEFT, y: 12, fill: '#444' }, 'mean error over 2000 starts');
  add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
  add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
  for (const n of NFES) add(svg, 'text', { x: sx(n), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(n));
  for (const [e, lab] of [[0.01, '0.01'], [0.1, '0.1'], [1, '1']]) {
    add(svg, 'line', { x1: LEFT, y1: sy(e), x2: LEFT + PW, y2: sy(e), stroke: '#f0f0f0' });
    add(svg, 'text', { x: LEFT - 6, y: sy(e) + 4, 'text-anchor': 'end', fill: '#777' }, lab);
  }
  add(svg, 'text', { x: LEFT + PW, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#444' }, 'NFE');
  add(svg, 'line', { x1: sx(nfe), y1: TOP, x2: sx(nfe), y2: TOP + PH, stroke: '#bbb', 'stroke-width': 1.5 });
  for (const s of SOLVERS) {
    const pts = NFES.map((n, i) => (ERR[i] ? [n, ERR[i][s.key]] : null)).filter(Boolean);
    if (!pts.length) continue;
    add(svg, 'path', { d: pts.map(([n, e], i) => (i ? 'L' : 'M') + sx(n).toFixed(1) + ',' + sy(e).toFixed(1)).join(''),
      fill: 'none', stroke: s.color, 'stroke-width': 2 });
    for (const [n, e] of pts) add(svg, 'circle', { cx: sx(n), cy: sy(e), r: n === nfe ? 5 : 2.8, fill: s.color, stroke: '#fff', 'stroke-width': 1 });
  }
  // a label right of the end of each line, nudged apart
  const last = ERR[ERR.length - 1];
  if (last) {
    const ys = SOLVERS.map((s) => sy(last[s.key]) + 4);
    for (let i = 1; i < ys.length; i++) for (let j = 0; j < i; j++) if (Math.abs(ys[i] - ys[j]) < 13) ys[i] = ys[j] + (ys[i] >= ys[j] ? 13 : -13);
    SOLVERS.forEach((s, k) => add(svg, 'text', { x: LEFT + PW + 8, y: ys[k], fill: s.color, 'font-size': 11 }, s.name));
  }
}
svg.addEventListener('click', (ev) => {
  const x = ev.clientX - svg.getBoundingClientRect().left;
  let best = 0;
  NFES.forEach((n, i) => { if (Math.abs(sx(n) - x) < Math.abs(sx(NFES[best]) - x)) best = i; });
  $('demo7-n').value = best;
  setN(best);
});

// ---------------------------------------------------------------- state
function setN(i) {
  nfe = NFES[i];
  $('demo7-nval').textContent = nfe;
  ensure(i);
  draw();
  drawChart();
}
$('demo7-n').addEventListener('input', () => setN(+$('demo7-n').value));
setN(+$('demo7-n').value);
const bg = () => {
  const i = ERR.findIndex((e) => !e);
  if (i < 0) return drawChart();
  ensure(i);
  setTimeout(bg, 0);
};
setTimeout(bg, 200);
let lw = 0;
new ResizeObserver(() => { if (cel.clientWidth !== lw) { lw = cel.clientWidth; drawChart(); } }).observe(cel);

// headless checks: set the NFE and the camera view
window.demo7Set = (n, view) => {
  const i = NFES.indexOf(n);
  $('demo7-n').value = i;
  setN(i);
  $('demo7-views').querySelector(`button[data-view="${view}"]`)?.click();
};
