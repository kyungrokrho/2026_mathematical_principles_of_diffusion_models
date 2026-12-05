// demo0.js (Setup, forward process): K forward (noising) runs from one data point x0 at
// t = 0 up to t = 1, drawn on the p_t(x) surface, one color per run; two dark
// +-2 sigma_t lines show p(x_t | x0) = N(alpha_t x0, sigma_t^2). Mirrors demo1.js with time
// running the other way. ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// One color per run: Okabe-Ito (colorblind-safe), the same four as section 1.
const COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];   // same four runs as section 1
const K = COLORS.length, N = 1000;

// DDPM time grid from data to noise (0 -> 1), N steps uniform in t (core.js); GD: as drawn
// (t = 0 at T_MIN), and the schedule on it, computed once.
const G = ddpmGrid(N).reverse(), GD = G.map(ddpmDrawT);
const AG = GD.map((t) => model.sch.alpha(t)), SG = GD.map((t) => model.sch.sigma(t));
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// DDPM forward chain (core.js ddpmForward): x_i = sqrt(a_i) x_{i-1} + sqrt(1 - a_i) z, from x0 at t = 0.
function sample(x0, seed) {
  const gauss = gaussRng(seed);
  for (const x of runs) {
    x[0] = x0;
    for (let n = 0; n < N; n++) x[n + 1] = ddpmForward(x[n], G[n], G[n + 1], gauss());
  }
}

let x0 = 2.2, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo0-plot'),
  controls: { slider: $('demo0-t'), tValue: $('demo0-tval'), play: $('demo0-play'), readout: $('demo0-readout'), x: $('demo0-x'), xValue: $('demo0-xval'), views: $('demo0-views') },
  play: { from: T_MIN, to: 1, duration: 8000 },   // noising: data -> noise
  onT,
  onX: (v) => setStart(v, seed + 1),   // every move of x0 is a fresh set of runs
});

// The two edges alpha_t x0 +- 2 sigma_t of the 95% range of p(x_t | x0), dark lines only.
// Each edge is a dark line over a white halo (as the moving slice in surface3d.js), so it stands
// out on the gray surface. The halo writes no depth, so the dark line never z-fights it.
const edge = () => {
  const halo = demo.addLine('#fff', 5, 0.99, { order: 3 }), line = demo.addLine(DARK, 2.5, 0.99, { order: 4 });
  halo.material.depthWrite = false;
  return { set: (xs, ts) => { halo.set(xs, ts); line.set(xs, ts); } };
};
const bandHi = edge(), bandLo = edge();
const paths = COLORS.map((c) => demo.addSegments(c, 2, 0.9));
const dots = COLORS.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
const ends = COLORS.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
const marker = demo.marker(DARK, 0.045);

// The band edges depend on x0 only.
let bandX = NaN;
function setBand() {
  bandHi.set(GD.map((t, n) => AG[n] * x0 + 2 * SG[n]), GD);
  bandLo.set(GD.map((t, n) => AG[n] * x0 - 2 * SG[n]), GD);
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
      count += pushSurfSegment(flat, GD[n], x[n], GD[n + 1], x[n + 1]);
      done[k][n + 1] = count;
    }
    paths[k].set(flat);
    ends[k].set(0, 1, x[N]);
  });
  demo.setT(demo.t);
}

function onT(t) {
  // steps taken by time t: m = last grid index with GD[m] <= t (GD increases; binary search)
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (GD[mid] <= t) lo = mid; else hi = mid - 1; }
  const m = t >= 1 - 1e-9 ? N : t <= T_MIN + 1e-9 ? 0 : lo,   // Play ends at 1 up to float rounding; at T_MIN show x0
    f = m < N && GD[m + 1] > GD[m] ? (t - GD[m]) / (GD[m + 1] - GD[m]) : 0;
  runs.forEach((x, k) => {
    const xt = m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N];
    paths[k].show(done[k][m]);
    dots[k].set(0, t, xt);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
  });
  return `step ${m} / ${N}`;
}

$('demo0-noise').addEventListener('click', () => setStart(x0, seed + 1));

setStart(demo.x, seed);

