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
    return 0.3 * Math.exp(-((x - model.sch.alpha(t) * x0) ** 2) / (2 * s * s));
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
  const m = t >= 1 ? N : lo, f = m < N ? (t - G[m]) / (G[m + 1] - G[m]) : 0;
  runs.forEach((x, k) => {
    paths[k].show(done[k][m]);
    dots[k].set(0, t, m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N]);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
  });
  return `step ${m} / ${N}`;
}

$('demo2-noise').addEventListener('click', () => setStart(x0, seed + 1));

setStart(demo.x, seed);
