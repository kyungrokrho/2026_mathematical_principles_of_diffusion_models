// demo7.js (section 6, comparison, Fig. 19): from one start x1, the exact ODE path (dark) and the
// paths of DDIM, DEIS (3 points) and DPM-Solver-2 on the p_t(x) surface, each through its own
// states at its own grid times, for one NFE budget. DDIM and DEIS take NFE steps of one call on a
// grid uniform in t, DPM-Solver-2 takes NFE / 2 steps of two calls on a grid uniform in lambda
// (the defaults of solvers.js).
// Fig. 19: histograms of the end points of 2000 starts (the quantiles (i + 1/2) / 2000 of p_1)
// for each solver at one NFE (its own slider), against p_data, on one fixed axis like Fig. 10.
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

// ---------------------------------------------------------------- Fig. 19, end-point histograms
const M = 2000;
const X1S = Float64Array.from(quantileSamples(model, M, 1));
const HLO = -4, HHI = 4, NB = 80, BW = (HHI - HLO) / NB, YMAX = 1.2;
const HIST = NFES.map(() => null);   // HIST[i][key] = { h: density per bin, out: samples outside [HLO, HHI] }
function ensure(i) {
  if (HIST[i]) return HIST[i];
  const r = {};
  for (const s of SOLVERS) {
    const h = new Float64Array(NB);
    let out = 0;
    for (const x of s.ends(X1S, NFES[i])) { const b = Math.floor((x - HLO) / BW); if (b >= 0 && b < NB) h[b] += 1 / (M * BW); else out++; }
    r[s.key] = { h, out };
  }
  return (HIST[i] = r);
}
const add = (parent, tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const a in attrs) e.setAttribute(a, attrs[a]);
  if (text !== undefined) e.innerHTML = text;
  parent.appendChild(e);
  return e;
};
const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
const hel = $('demo7-hist');
const CX = linspace(HLO, HHI, 241), PD = CX.map((x) => model.pdf(x, 0));
let hidx = +$('demo7-hn').value;
function drawHist() {
  const W = hel.clientWidth;
  if (W < 200) return;
  hel.replaceChildren();
  const st = ensure(hidx), narrow = W < 450, GAP = 22;
  const PWp = narrow ? W - 40 : (W - 2 * GAP - 34) / 3, HTOP = 24, HPH = 110, HH = HTOP + HPH + 34;
  const svg = add(hel, 'svg', { width: W, height: narrow ? 3 * HH : HH });
  svg.style.cssText = 'display: block; font: 12px sans-serif;';
  SOLVERS.forEach((s, k) => {
    const x0 = narrow ? 30 : 30 + k * (PWp + GAP), y0 = narrow ? k * HH : 0;
    const hx = (x) => x0 + (x - HLO) / (HHI - HLO) * PWp, hy = (y) => y0 + HTOP + HPH - y / YMAX * HPH;
    const r = st[s.key];
    add(svg, 'text', { x: x0, y: y0 + 13, fill: s.color, 'font-weight': 'bold' }, s.name);
    let d = `M${hx(HLO).toFixed(1)},${hy(0).toFixed(1)}`;
    r.h.forEach((h, b) => { d += `V${hy(Math.min(h, YMAX)).toFixed(1)}H${hx(HLO + (b + 1) * BW).toFixed(1)}`; });
    add(svg, 'path', { d: d + `V${hy(0).toFixed(1)}Z`, fill: s.color, 'fill-opacity': 0.45, stroke: 'none' });
    r.h.forEach((h, b) => {   // bars above the axis are cut and get a caret, as in Fig. 10
      if (h <= YMAX) return;
      const cx = hx(HLO + (b + 0.5) * BW), y = hy(YMAX) - 3;
      add(svg, 'path', { d: `M${(cx - 3.5).toFixed(1)},${y.toFixed(1)}L${cx.toFixed(1)},${(y - 5).toFixed(1)}L${(cx + 3.5).toFixed(1)},${y.toFixed(1)}Z`, fill: '#555' });
    });
    add(svg, 'path', { d: CX.map((x, j) => (j ? 'L' : 'M') + hx(x).toFixed(1) + ',' + hy(PD[j]).toFixed(1)).join(''), fill: 'none', stroke: '#3d4452', 'stroke-width': 1.5 });
    add(svg, 'line', { x1: hx(HLO), y1: hy(0), x2: hx(HHI), y2: hy(0), stroke: '#ccc' });
    add(svg, 'line', { x1: hx(HLO), y1: hy(0), x2: hx(HLO), y2: hy(YMAX), stroke: '#ccc' });
    for (const v of [-4, -2, 0, 2, 4]) add(svg, 'text', { x: hx(v), y: hy(0) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v).replace('-', '−'));
    for (const v of [0, 0.6, 1.2]) add(svg, 'text', { x: hx(HLO) - 5, y: hy(v) + 4, 'text-anchor': 'end', fill: '#777' }, String(v));
    if (r.out) add(svg, 'text', { x: hx(HHI), y: hy(YMAX) + 10, 'text-anchor': 'end', fill: '#777', 'font-size': 11 }, `${r.out} of ${M} outside`);
  });
}
function setH(i) {
  hidx = i;
  $('demo7-hnval').textContent = NFES[i];
  drawHist();
}
$('demo7-hn').addEventListener('input', () => setH(+$('demo7-hn').value));
let lw = 0;
new ResizeObserver(() => { if (hel.clientWidth !== lw) { lw = hel.clientWidth; drawHist(); } }).observe(hel);
setH(hidx);

// ---------------------------------------------------------------- 3D state
function setN(i) {
  nfe = NFES[i];
  $('demo7-nval').textContent = nfe;
  draw();
}
$('demo7-n').addEventListener('input', () => setN(+$('demo7-n').value));
setN(+$('demo7-n').value);
// the other histograms in the background, one NFE per tick
const bg = () => { const i = HIST.findIndex((h) => !h); if (i >= 0) { ensure(i); setTimeout(bg, 0); } };
setTimeout(bg, 300);

// headless checks: set the NFE and the camera view of Fig. 18, or the NFE of Fig. 19
window.demo7Set = (n, view) => {
  const i = NFES.indexOf(n);
  $('demo7-n').value = i;
  setN(i);
  $('demo7-views').querySelector(`button[data-view="${view}"]`)?.click();
};
window.demo7Hist = (n) => { const i = NFES.indexOf(n); $('demo7-hn').value = i; setH(i); };
