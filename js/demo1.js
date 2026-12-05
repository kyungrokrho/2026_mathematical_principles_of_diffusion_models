// demo1.js (section 1, generation): K runs of DDPM ancestral sampling from one start
// point x1 at t = 1 down to t = 0 (drawn at T_MIN), drawn on the p_t(x) surface, one color per run.
// Fresh noise enters at every step, so runs from the same start end at different data
// points. ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// One color per run: Okabe-Ito (colorblind-safe), without blue (blue is section 2).
const COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];
const K = COLORS.length, N = 1000;

// DDPM time grid: N steps uniform in t, from 1 down to 0 (core.js). GD: the same grid as drawn
// (t = 0 at T_MIN, where the 3D plots start).
const G = ddpmGrid(N), GD = G.map(ddpmDrawT);
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// DDPM Algorithm 2 (core.js ddpmReverse) with the exact noise prediction epshat = E[eps | x_t]
// in place of a trained network. The last step (to t = 0) adds no noise.
function sample(x1, seed) {
  const gauss = gaussRng(seed);
  for (const x of runs) {
    x[0] = x1;
    for (let n = 0; n < N; n++) {
      x[n + 1] = ddpmReverse(x[n], G[n], G[n + 1], model.denoise(x[n], G[n]).eps, gauss());
    }
  }
}

let x1 = 0.5, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo1-plot'),
  controls: { slider: $('demo1-t'), tValue: $('demo1-tval'), play: $('demo1-play'), readout: $('demo1-readout'), x: $('demo1-x'), xValue: $('demo1-xval'), views: $('demo1-views') },
  play: { from: 1, to: T_MIN, duration: 8000 },   // generation: noise -> data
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
      count += pushSurfSegment(flat, GD[n], x[n], GD[n + 1], x[n + 1]);
      done[k][n + 1] = count;
    }
    paths[k].set(flat);
    ends[k].set(0, T_MIN, x[N]);
  });
  demo.setT(demo.t);
}

function onT(t) {
  // steps taken by time t: m = last grid index with GD[m] >= t (GD decreases; binary search)
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (GD[mid] >= t) lo = mid; else hi = mid - 1; }
  const m = t <= T_MIN + 1e-9 ? N : lo,   // Play ends at T_MIN plus float rounding
    f = m < N && GD[m] > GD[m + 1] ? (GD[m] - t) / (GD[m] - GD[m + 1]) : 0;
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
