// demo3.js (section 3, sampling): one DDPM run (orange, as in section 1) plus what the model
// predicts at every step: the current prediction x0hat = E[x0 | x_t] as a faded dot at t = 0
// with a dashed guide from the run's current point, and the full posterior p(x0 | x_t), whose
// mean is x0hat, as a curve standing in the t = 0 plane.
// ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// A single run, in the orange of sections 1 and 2 (the code still handles several runs).
const COLORS = ['#D55E00'];
const FOCUS = 0;   // the run whose posterior is drawn
const K = COLORS.length, N = 500;

// Time grid from noise to data (1 -> T_MIN), uniform in log-SNR (core.js).
const G = logSnrGrid(N);
const AG = G.map((t) => model.sch.alpha(t)), SG = G.map((t) => model.sch.sigma(t));
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// DDPM ancestral sampling with the exact denoiser, as in section 1.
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

// Posterior p(x0 | x_t) of the Gaussian mixture: a mixture with weights r_k (core.js),
// means mu_k + a tau_k^2 (x - a mu_k) / v_k and variances tau_k^2 sigma^2 / v_k,
// where v_k = a^2 tau_k^2 + sigma^2.
const PX = linspace(-4, 4, 801);
const PMAX = 0.62;   // tallest drawn height; a sharper posterior is scaled down to fit
function posterior(x, t) {
  const d = model.denoise(x, t), a = d.a, s = d.s;
  const parts = model.c.map((c, k) => {
    const v = a * a * c.s * c.s + s * s;
    return { w: d.r[k], m: c.mu + a * c.s * c.s * (x - a * c.mu) / v, sd: Math.sqrt(c.s * c.s * s * s / v) };
  });
  const p = PX.map((u) => parts.reduce((acc, q) => acc + q.w * Math.exp(-0.5 * ((u - q.m) / q.sd) ** 2) / (q.sd * Math.sqrt(2 * Math.PI)), 0));
  const peak = Math.max(...p), f = peak > PMAX ? PMAX / peak : 1;
  return p.map((v) => v * f);
}

let x1 = 0.5, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo3-plot'),
  controls: { slider: $('demo3-t'), tValue: $('demo3-tval'), play: $('demo3-play'), readout: $('demo3-readout'), x: $('demo3-x'), xValue: $('demo3-xval'), views: $('demo3-views') },
  play: { from: 1, to: T_MIN, duration: 8000 },   // slower than section 1: watch the predictions
  onT,
  onX: (v) => setStart(v, seed + 1),
});

const post = demo.addLine(COLORS[FOCUS], 2, 0.9, { order: 5 });
// The posterior's mean x0hat: a dashed vertical line through the t = 0 plane, full height, so
// one sees whether the mean sits under a peak of the curve or in a valley between peaks.
const mean = demo.addLine(COLORS[FOCUS], 2, 0.9, { dashed: true, order: 5 });
const paths = COLORS.map((c) => demo.addSegments(c, 2, 0.9));
const guides = COLORS.map((c) => demo.addLine(c, 1.5, 0.8, { dashed: true }));
const preds = COLORS.map((c) => demo.addDots(1, c, 0.03, { opacity: 0.45, outline: true, above: true }));
const dots = COLORS.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
const ends = COLORS.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
const marker = demo.marker(DARK, 0.045);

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

// Dashed guide on the surface from (t, x) straight (in the x-t plane) to (T_MIN, x0hat).
function guide(line, t, x, xh) {
  const n = Math.max(24, Math.ceil(Math.abs(xh - x) / 0.04)), ts = [], xs = [];
  for (let i = 0; i <= n; i++) { const f = i / n; ts.push(t + f * (T_MIN - t)); xs.push(x + f * (xh - x)); }
  line.set(xs, ts);
}

function onT(t) {
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (G[mid] >= t) lo = mid; else hi = mid - 1; }
  const m = t <= T_MIN ? N : lo, f = m < N ? (G[m] - t) / (G[m] - G[m + 1]) : 0;
  const live = m < N && t > 0.01;   // near t = 0 the prediction sits on the run itself
  runs.forEach((x, k) => {
    const xt = m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N];
    paths[k].show(done[k][m]);
    dots[k].set(0, t, xt);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
    const xh = model.denoise(xt, t).x0;
    preds[k].set(0, T_MIN, xh);
    preds[k].visible(live);
    if (live) guide(guides[k], t, xt, xh);
    guides[k].visible(live);
    if (k === FOCUS) {
      post.set(PX, PX.map(() => T_MIN), posterior(xt, t));
      post.visible(m < N);
      mean.set([xh, xh], [T_MIN, T_MIN], [0, PMAX]);
      mean.visible(m < N);
    }
  });
  return `step ${m} / ${N}`;
}

$('demo3-noise').addEventListener('click', () => setStart(x1, seed + 1));

setStart(demo.x, seed);
