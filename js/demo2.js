// demo2.js (section 2, training): K forward (noising) runs from one data point x0 at
// t = 0 up to t = 1, drawn on the p_t(x) surface, one color per run; a dark tint and
// +-2 sigma_t lines show q(x_t | x0) = N(alpha_t x0, sigma_t^2). Mirrors demo1.js with time
// running the other way. ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// One color per run: Okabe-Ito (colorblind-safe), the same four as section 1.
const COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];   // same four runs as section 1
const K = COLORS.length, N = 500;

// Time grid from data to noise (T_MIN -> 1), uniform in log-SNR (core.js), and the schedule
// on it, computed once.
const G = logSnrGrid(N).reverse();
const AG = G.map((t) => model.sch.alpha(t)), SG = G.map((t) => model.sch.sigma(t));
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// Exact VP forward transitions s -> t (s < t):
//   x_t = (a_t / a_s) x_s + sqrt(sigma_t^2 - (a_t / a_s)^2 sigma_s^2) z
// starting from x0 at t = 0 (a = 1, sigma = 0), so x_{T_MIN} = a x0 + sigma z.
function sample(x0, seed) {
  const gauss = gaussRng(seed);
  for (const x of runs) {
    x[0] = AG[0] * x0 + SG[0] * gauss();
    for (let n = 0; n < N; n++) {
      const r = AG[n + 1] / AG[n];
      x[n + 1] = r * x[n] + Math.sqrt(Math.max(0, SG[n + 1] ** 2 - r * r * SG[n] ** 2)) * gauss();
    }
  }
}

let x0 = 2.2, seed = 1;
const pairs = createPairsPanel($('demo2-pairs'));   // the 2D panel below the 3D plot
const demo = createSurfaceDemo({
  container: $('demo2-plot'),
  controls: { slider: $('demo2-t'), tValue: $('demo2-tval'), play: $('demo2-play'), readout: $('demo2-readout'), x: $('demo2-x'), xValue: $('demo2-xval'), views: $('demo2-views') },
  play: { from: T_MIN, to: 1, duration: 8000 },   // noising: data -> noise
  onT,
  onX: (v) => setStart(v, seed + 1),   // every move of x0 is a fresh set of runs
});

const BAND = '#111111';
const band = demo.addTint(BAND);
const bandHi = demo.addLine(BAND, 1.5, 0.8), bandLo = demo.addLine(BAND, 1.5, 0.8);   // alpha_t x0 +- 2 sigma_t
const paths = COLORS.map((c) => demo.addSegments(c, 2, 0.9));
const dots = COLORS.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
const ends = COLORS.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
const marker = demo.marker(DARK, 0.045);

// The band depends on x0 only. sigma is floored at the x grid spacing so the tint stays
// visible near t = 0.
const SMIN = 0.04;
let bandX = NaN;
function setBand() {
  band.setAlpha((t, x) => {
    const s = Math.max(model.sch.sigma(t), SMIN);
    return 0.45 * Math.exp(-((x - model.sch.alpha(t) * x0) ** 2) / (2 * s * s));
  });
  bandHi.set(G.map((t, n) => AG[n] * x0 + 2 * SG[n]), G);
  bandLo.set(G.map((t, n) => AG[n] * x0 - 2 * SG[n]), G);
}

// done[k][m]: segments of run k drawn when the first m steps are revealed (a long jump is
// split into several pieces on the surface, so this is not simply m).
const done = runs.map(() => new Int32Array(N + 1));
function setStart(v, newSeed) {
  x0 = Math.min(3.5, Math.max(-3.5, v));
  seed = newSeed;
  sample(x0, seed);
  marker(T_MIN, x0);
  if (x0 !== bandX) { bandX = x0; setBand(); }   // New noise keeps x0: the band stays
  runs.forEach((x, k) => {
    const flat = [];
    let count = 0;
    for (let n = 0; n < N; n++) {
      count += pushSurfSegment(flat, G[n], x[n], G[n + 1], x[n + 1]);
      done[k][n + 1] = count;
    }
    paths[k].set(flat);
    ends[k].set(0, 1, x[N]);
  });
  demo.setT(demo.t);
}

function onT(t) {
  // steps taken by time t: m = last grid index with G[m] <= t (G increases; binary search)
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (G[mid] <= t) lo = mid; else hi = mid - 1; }
  const m = t >= 1 - 1e-9 ? N : lo,   // Play ends at 1 up to float rounding
    f = m < N ? (t - G[m]) / (G[m + 1] - G[m]) : 0;
  const xts = runs.map((x, k) => {
    const xt = m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N];
    paths[k].show(done[k][m]);
    dots[k].set(0, t, xt);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
    return xt;
  });
  pairs.update(t, xts, x0);
  return `step ${m} / ${N}`;
}

// ---------------------------------------------------------------- 2D panel: training pairs
// Scatter of fixed training pairs (x_t, x0) at the current t, with x_t = a_t x0 + sigma_t eps
// and (x0, eps) fixed per pair, so the cloud moves smoothly with t. Dark curve: the exact
// regression E[x0 | x_t] (model.denoise). Colored dots: the 4 runs above at (x_t, x0).
// Plain SVG; the per-frame work is 400 cx updates and one 321-point path.
function createPairsPanel(el) {
  const NS = 'http://www.w3.org/2000/svg';
  const XR = [-4, 4], YR = [-4, 4];   // y covers the x0 slider (+-3.5) with a margin
  const PH = 240, TOP = 30, LEFT = 44, H = TOP + PH + 40;   // plot height, margins
  const PW = PH * (XR[1] - XR[0]) / (YR[1] - YR[0]);           // equal scaling in x and y
  const COMP = ['#6b84a3', '#a08c74', '#8f8f8f'];              // mixture components (muted)
  const NP = 400;

  // Training pairs: x0 stratified over the mixture (counts proportional to w_k), z and eps
  // from fixed seeds.
  const P0 = [], PE = [], PK = [];
  {
    const gz = gaussRng(101), ge = gaussRng(202);
    let n = 0;
    model.c.forEach((c, k) => {
      const nk = k === model.c.length - 1 ? NP - n : Math.round(c.w * NP);
      for (let i = 0; i < nk; i++) { P0.push(c.mu + c.s * gz()); PE.push(ge()); PK.push(k); }
      n += nk;
    });
  }
  const CX = linspace(XR[0], XR[1], 321);

  const svg = document.createElementNS(NS, 'svg');
  svg.style.cssText = 'display: block; font: 12px sans-serif; margin-top: 8px;';
  svg.setAttribute('height', H);
  el.appendChild(svg);
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;

  let ox = 0;   // left edge of the plot box, set from the column width (box is centered)
  const sx = (x) => ox + (x - XR[0]) / (XR[1] - XR[0]) * PW;
  const sy = (y) => TOP + PH - (y - YR[0]) / (YR[1] - YR[0]) * PH;

  let pts = [], curve, level, runDots = [], curveLbl, last = null;
  function build() {
    const W = el.clientWidth;
    ox = Math.max(LEFT, Math.round((W - PW) / 2));
    svg.setAttribute('width', W);
    svg.replaceChildren();
    const clipId = 'demo2-pairs-clip';
    add(add(svg, 'clipPath', { id: clipId }), 'rect', { x: sx(XR[0]), y: sy(YR[1]), width: PW, height: PH });
    add(svg, 'text', { x: sx(XR[0]), y: 14, fill: '#444', 'font-size': 13 }, 'Training pairs at time t');
    add(svg, 'rect', { x: sx(XR[0]), y: sy(YR[1]), width: PW, height: PH, fill: 'none', stroke: '#ccc' });
    for (const v of [-4, -2, 0, 2, 4]) add(svg, 'text', { x: sx(v), y: sy(YR[0]) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
    for (const v of [-2, 0, 2]) add(svg, 'text', { x: sx(XR[0]) - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, String(v));
    add(svg, 'text', { x: sx(XR[1]), y: sy(YR[0]) + 32, 'text-anchor': 'end', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, sub('x', 't'));
    add(svg, 'text', { x: sx(XR[0]) - 26, y: sy(YR[1]) + 10, 'text-anchor': 'end', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, sub('x', '0'));
    const g = add(svg, 'g', { 'clip-path': `url(#${clipId})` });
    pts = P0.map((y, i) => add(g, 'circle', { cy: sy(y).toFixed(1), r: 2.2, fill: COMP[PK[i]], 'fill-opacity': 0.35 }));
    level = add(g, 'line', { x1: sx(XR[0]), x2: sx(XR[1]), stroke: '#bbb', 'stroke-dasharray': '3 3' });
    curve = add(g, 'path', { fill: 'none', stroke: DARK, 'stroke-width': 2 });
    runDots = COLORS.map((c) => add(g, 'circle', { r: 4.5, fill: c, stroke: '#fff', 'stroke-width': 1.2 }));
    curveLbl = add(svg, 'text', { x: sx(XR[1]) + 6, fill: DARK }, `E[${sub('x', '0')} | ${sub('x', 't')}]`);
    if (last) update(...last);
  }

  function update(t, xts, xd) {
    last = [t, xts, xd];
    const a = model.sch.alpha(t), s = model.sch.sigma(t);
    for (let i = 0; i < NP; i++) pts[i].setAttribute('cx', sx(a * P0[i] + s * PE[i]).toFixed(1));
    const ys = CX.map((x) => model.denoise(x, t).x0);
    curve.setAttribute('d', CX.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(ys[i]).toFixed(1)).join(''));
    curveLbl.setAttribute('y', (sy(ys[ys.length - 1]) + 4).toFixed(1));
    level.setAttribute('y1', sy(xd)); level.setAttribute('y2', sy(xd));
    runDots.forEach((d, k) => { d.setAttribute('cx', sx(xts[k]).toFixed(1)); d.setAttribute('cy', sy(xd).toFixed(1)); });
  }

  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; build(); } }).observe(el);
  build();
  return { update };
}

$('demo2-noise').addEventListener('click', () => setStart(x0, seed + 1));

setStart(demo.x, seed);
