// demo1.js (section 1, generation): K runs of DDPM ancestral sampling from one start
// point x1 at t = 1 down to t = T_MIN, drawn on the p_t(x) surface, one color per run.
// Fresh noise enters at every step, so runs from the same start end at different data
// points. ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// One color per run: Okabe-Ito (colorblind-safe), without blue (blue is section 2).
const COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];
const K = COLORS.length, N = 500;

// Time grid from noise to data, uniform in log-SNR  lambda(t) = log(alpha_t / sigma_t),
// which decreases in t. Steps are then small near t = 1 (the paths leave x1 gradually
// instead of jumping) and near t = 0. lambda is inverted by bisection, once.
const lambda = (t) => Math.log(model.sch.alpha(t) / model.sch.sigma(t));
function tOfLambda(l) {
  let lo = T_MIN, hi = 1;
  for (let i = 0; i < 60; i++) {
    const mid = 0.5 * (lo + hi);
    if (lambda(mid) > l) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}
const L1 = lambda(1), L0 = lambda(T_MIN);
const G = Array.from({ length: N + 1 }, (_, n) => (n === 0 ? 1 : n === N ? T_MIN : tOfLambda(L1 + (L0 - L1) * n / N)));
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// Schedule values on the grid, computed once.
const AG = G.map((t) => model.sch.alpha(t)), SG = G.map((t) => model.sch.sigma(t));

// One DDPM step t -> s (s < t) with the exact denoiser x0hat = E[x0 | x_t]:
//   a_ts = a_t / a_s,  v_ts = sigma_t^2 - a_ts^2 sigma_s^2
//   x_s ~ N( (a_s v_ts / sigma_t^2) x0hat + (a_ts sigma_s^2 / sigma_t^2) x_t,  v_ts sigma_s^2 / sigma_t^2 )
function sample(x1, seed) {
  const gauss = gaussRng(seed);
  for (const x of runs) {
    x[0] = x1;
    for (let n = 0; n < N; n++) {
      const at = AG[n], st = SG[n], as = AG[n + 1], ss = SG[n + 1];
      const ats = at / as, vts = Math.max(0, st * st - ats * ats * ss * ss);
      const x0hat = model.denoise(x[n], G[n]).x0;
      const mean = (as * vts / (st * st)) * x0hat + (ats * ss * ss / (st * st)) * x[n];
      x[n + 1] = mean + Math.sqrt(vts * ss * ss / (st * st)) * gauss();
    }
  }
}

let x1 = 0.5, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo1-plot'),
  controls: { slider: $('demo1-t'), tValue: $('demo1-tval'), play: $('demo1-play'), readout: $('demo1-readout'), x: $('demo1-x'), xValue: $('demo1-xval'), views: $('demo1-views') },
  play: { from: 1, to: T_MIN, duration: 5000 },   // generation: noise -> data
  onT,
  onX: (v) => setStart(v, seed + 1),   // every move of x1 is a fresh set of runs
});

const paths = COLORS.map((c) => demo.addSegments(c, 2, 0.9));
const dots = COLORS.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
const ends = COLORS.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
const marker = demo.marker(DARK, 0.045);

// done[k][m]: segments of run k drawn when the first m steps are revealed (a long jump is
// split into several pieces on the surface, so this is not simply m).
const done = runs.map(() => new Int32Array(N + 1));
function setStart(v, newSeed) {
  x1 = Math.min(3.5, Math.max(-3.5, v));
  seed = newSeed;
  sample(x1, seed);
  marker(1, x1);
  runs.forEach((x, k) => {
    const flat = [];
    let count = 0;
    for (let n = 0; n < N; n++) {
      count += pushSurfSegment(flat, G[n], x[n], G[n + 1], x[n + 1]);
      done[k][n + 1] = count;
    }
    paths[k].set(flat);
    ends[k].set(0, T_MIN, x[N]);
  });
  demo.setT(demo.t);
}

function onT(t) {
  // steps taken by time t: m = last grid index with G[m] >= t (G decreases; binary search)
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (G[mid] >= t) lo = mid; else hi = mid - 1; }
  const m = t <= T_MIN ? N : lo, f = m < N ? (G[m] - t) / (G[m] - G[m + 1]) : 0;
  runs.forEach((x, k) => {
    paths[k].show(done[k][m]);
    dots[k].set(0, t, m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N]);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
  });
  return `step ${m} / ${N}`;
}

$('demo1-noise').addEventListener('click', () => setStart(x1, seed + 1));

setStart(demo.x, seed);
