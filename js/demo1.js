// demo1.js: DDPM runs from one start x1 on the p_t(x) surface. Used by two figures.
//   Section 1 (prefix "demo1"): 4 runs of DDPM ancestral sampling from x1 at t = 1 down to t = 0
//   (drawn at T_MIN), one color per run. Fresh noise enters at every step, so runs from the same
//   start end at different data points.
//   Section 4 (prefix "demoode", Fig. 12): 3 such runs plus the exact probability-flow ODE path
//   from the same x1 (black), x_t = F_t^{-1}(F_1(x1)), on the same grid. New noise redraws only
//   the DDPM runs.
// ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);
const N = 1000;

// DDPM time grid: N steps uniform in t, from 1 down to 0 (core.js). GD: the same grid as drawn
// (t = 0 at T_MIN, where the 3D plots start).
const G = ddpmGrid(N), GD = G.map(ddpmDrawT);

// One figure. colors: one per DDPM run (Okabe-Ito, without blue). ode: also draw the exact ODE path.
function setupRunsDemo(prefix, colors, { ode = false } = {}) {
  if (!$(prefix + '-plot')) return;
  const K = colors.length;
  const runs = Array.from({ length: K }, () => new Float64Array(N + 1));
  if (ode) runs.push(new Float64Array(N + 1));   // the ODE path is the last "run"
  const odeK = ode ? K : -1;

  // DDPM Algorithm 2 (core.js ddpmReverse) with the exact noise prediction epshat = E[eps | x_t]
  // in place of a trained network. The last step (to t = 0) adds no noise.
  function sample(x1, seed) {
    const gauss = gaussRng(seed);
    for (let k = 0; k < K; k++) {
      const x = runs[k];
      x[0] = x1;
      for (let n = 0; n < N; n++) x[n + 1] = ddpmReverse(x[n], G[n], G[n + 1], model.denoise(x[n], G[n]).eps, gauss());
    }
  }
  // Exact ODE path: in 1D the flow keeps each sample's quantile.
  function odePath(x1) {
    const u = model.cdf(x1, 1), x = runs[odeK];
    for (let n = 0; n <= N; n++) x[n] = model.quantile(u, G[n]);
  }

  let x1 = 0.5, seed = 1;
  const demo = createSurfaceDemo({
    container: $(prefix + '-plot'),
    controls: { slider: $(prefix + '-t'), tValue: $(prefix + '-tval'), play: $(prefix + '-play'), readout: $(prefix + '-readout'), x: $(prefix + '-x'), xValue: $(prefix + '-xval'), views: $(prefix + '-views') },
    play: { from: 1, to: T_MIN, duration: 8000 },   // generation: noise -> data
    onT,
    onX: (v) => setStart(v, seed + 1),   // every move of x1 is a fresh set of runs
  });

  const all = ode ? [...colors, DARK] : colors;
  const paths = all.map((c, k) => demo.addSegments(c, k === odeK ? 3 : 2, k === odeK ? 0.95 : 0.9));
  const dots = all.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
  const ends = all.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
  const marker = demo.marker(DARK, 0.045);

  // done[k][m]: segments of run k drawn when the first m steps are revealed (a long jump is
  // split into several pieces on the surface, so this is not simply m).
  const done = runs.map(() => new Int32Array(N + 1));
  function draw(k) {
    const x = runs[k], flat = [];
    let count = 0;
    for (let n = 0; n < N; n++) {
      count += pushSurfSegment(flat, GD[n], x[n], GD[n + 1], x[n + 1]);
      done[k][n + 1] = count;
    }
    paths[k].set(flat);
    ends[k].set(0, T_MIN, x[N]);
  }
  function setStart(v, newSeed, { keepOde = false } = {}) {
    x1 = Math.min(3.5, Math.max(-3.5, v));
    seed = newSeed;
    sample(x1, seed);
    marker(1, x1);
    if (ode && !keepOde) { odePath(x1); draw(odeK); }
    for (let k = 0; k < K; k++) draw(k);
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

  // New noise redraws the DDPM runs only; the ODE path depends on x1 alone.
  $(prefix + '-noise').addEventListener('click', () => setStart(x1, seed + 1, { keepOde: true }));

  setStart(demo.x, seed);
}

setupRunsDemo('demo1', ['#E69F00', '#009E73', '#D55E00', '#CC79A7']);
setupRunsDemo('demoode', ['#E69F00', '#009E73', '#D55E00'], { ode: true });
