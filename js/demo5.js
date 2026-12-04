// demo5.js (section 5, sampling as an ODE): exact probability-flow trajectories on the p_t(x)
// surface (9 thin flow lines at fixed quantiles, and the one from x1 in dark), DDIM with N
// steps from the same x1 (blue, with step dots), and optionally 4 DDPM runs (500 steps) from
// x1 for contrast. ES module; needs core.js and solvers.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

const DDIM_COLOR = '#0072B2';                                  // Okabe-Ito blue
const RUN_COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];   // the four runs of section 1
const STEPS = [1, 2, 3, 5, 10, 20, 50];
const NR = 500;   // DDPM steps for the contrast runs

// Dense t grid for the exact curves (1 -> T_MIN).
const TE = logSnrGrid(300);

let x1 = 0.5, seed = 1, idx = +$('demo5-n').value, showRuns = false;
let exact = [], dd = [], GD = [], runs = [];
const demo = createSurfaceDemo({
  container: $('demo5-plot'),
  controls: { slider: $('demo5-t'), tValue: $('demo5-tval'), play: $('demo5-play'), readout: $('demo5-readout'), x: $('demo5-x'), xValue: $('demo5-xval'), views: $('demo5-views') },
  play: { from: 1, to: T_MIN, duration: 8000 },
  onT,
  onX: (v) => setStart(v),
});

// Flow lines: the exact paths of the quantiles u = 0.1 ... 0.9, computed once.
for (let i = 1; i <= 9; i++) {
  const u = i / 10;
  demo.addLine('#555', 1.5, 0.7).set(TE.map((t) => model.quantile(u, t)), TE);
}

const runPaths = RUN_COLORS.map((c) => demo.addSegments(c, 1.5, 0.75));
const exactPath = demo.addSegments(DARK, 3, 0.95);
const ddimPath = demo.addSegments(DDIM_COLOR, 2.5, 0.95);
const ddimDots = demo.addDots(STEPS.at(-1), DDIM_COLOR, 0.022, { outline: true });
const exactDot = demo.addDots(1, DARK, 0.035, { outline: true, above: true });
const ddimDot = demo.addDots(1, DDIM_COLOR, 0.035, { outline: true, above: true });
const exactEnd = demo.addDots(1, DARK, 0.045, { outline: true, above: true });
const ddimEnd = demo.addDots(1, DDIM_COLOR, 0.045, { outline: true, above: true });
const marker = demo.marker(DARK, 0.045);

// Segment counts revealed after the first m grid steps of a path on grid G.
function segs(path, xs, G) {
  const flat = [], done = new Int32Array(G.length);
  let count = 0;
  for (let n = 0; n + 1 < G.length; n++) { count += pushSurfSegment(flat, G[n], xs[n], G[n + 1], xs[n + 1]); done[n + 1] = count; }
  path.set(flat);
  return done;
}
// Grid position at time t on a decreasing grid G: index m of the last point with G[m] >= t,
// and the fraction f of the way to the next one.
function locate(G, t) {
  const N = G.length - 1;
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (G[mid] >= t) lo = mid; else hi = mid - 1; }
  const m = t <= T_MIN + 1e-9 ? N : lo;   // Play ends at T_MIN plus float rounding
  return { m, f: m < N ? (G[m] - t) / (G[m] - G[m + 1]) : 0 };
}
const at = (xs, { m, f }) => (m < xs.length - 1 ? xs[m] + f * (xs[m + 1] - xs[m]) : xs[m]);

let exactDone, ddimDone, runDone = [];
function setDdim() {
  const N = STEPS[idx];
  GD = logSnrGrid(N);
  dd = ddim(x1, N).map((p) => p.x);
  ddimDone = segs(ddimPath, dd, GD);
  ddimEnd.set(0, T_MIN, dd[N]);
}
function setRuns() {
  const g = gaussRng(seed);
  runs = RUN_COLORS.map(() => ddpm(x1, NR, g).map((p) => p.x));
  const GR = logSnrGrid(NR);
  runDone = runs.map((xs, k) => segs(runPaths[k], xs, GR));
  runPaths.forEach((p) => p.show(0));
}
function setStart(v) {
  x1 = Math.min(3.5, Math.max(-3.5, v));
  marker(1, x1);
  exact = exactOde(x1, TE).map((p) => p.x);
  exactDone = segs(exactPath, exact, TE);
  exactEnd.set(0, T_MIN, exact.at(-1));
  setDdim();
  if (showRuns) setRuns();
  demo.setT(demo.t);
}

const GR = logSnrGrid(NR);
function onT(t) {
  const N = STEPS[idx];
  const le = locate(TE, t), ld = locate(GD, t), end = t <= T_MIN + 1e-9;
  exactPath.show(exactDone[le.m]);
  exactDot.set(0, t, at(exact, le));
  ddimPath.show(ddimDone[ld.m]);
  const xd = at(dd, ld);
  ddimDot.set(0, t, xd);
  for (let n = 1; n <= STEPS.at(-1); n++) {
    if (n <= Math.min(ld.m, N)) ddimDots.set(n - 1, GD[n], dd[n]); else ddimDots.set(n - 1, t, xd);
  }
  for (const d of [exactDot, ddimDot]) d.visible(!end);
  for (const d of [exactEnd, ddimEnd]) d.visible(end);
  if (showRuns) {
    const lr = locate(GR, t);
    runs.forEach((xs, k) => runPaths[k].show(runDone[k][lr.m]));
  }
  return `step ${ld.m} / ${N} · error ${Math.abs(dd[N] - exact.at(-1)).toFixed(3)}`;
}

$('demo5-n').addEventListener('input', () => {
  idx = +$('demo5-n').value;
  $('demo5-nval').textContent = STEPS[idx];
  setDdim();
  demo.setT(demo.t);
});
$('demo5-nval').textContent = STEPS[idx];
$('demo5-runs').addEventListener('click', (e) => {
  showRuns = !showRuns;
  e.target.setAttribute('aria-pressed', showRuns);
  e.target.textContent = showRuns ? 'Hide DDPM' : 'Show DDPM';
  if (showRuns) setRuns(); else runPaths.forEach((p) => p.show(0));
  demo.setT(demo.t);
});

setStart(demo.x);
