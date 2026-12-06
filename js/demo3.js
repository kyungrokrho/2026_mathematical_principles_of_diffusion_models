// demo3.js (section 3, Fig. 8): one DDPM run plus what the model predicts at every step. At the
// t = 0 wall it shows the full posterior p(x0 | x_i) of the run's current point as a filled curve,
// and its mean x0hat = E[x0 | x_i] as a faded dot with a dashed guide from the current point.
// The sampler is the DDPM of section 1 (core.js ddpmReverse, 1000 steps at t_i = i/N, exact epshat).
// ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);
if ($('demo3-plot')) {
  const COLOR = '#D55E00', N = 1000;
  const G = ddpmGrid(N), GD = G.map(ddpmDrawT);   // t = 0 drawn at T_MIN, as in Fig. 6
  const run = new Float64Array(N + 1);

  function sample(x1, seed) {
    const gauss = gaussRng(seed);
    run[0] = x1;
    for (let n = 0; n < N; n++) run[n + 1] = ddpmReverse(run[n], G[n], G[n + 1], model.denoise(run[n], G[n]).eps, gauss());
  }

  // Posterior p(x0 | x_t) of the Gaussian mixture: a mixture with weights r_k (core.js),
  // means mu_k + a s_k^2 (x - a mu_k) / v_k and variances s_k^2 sigma^2 / v_k,
  // where v_k = a^2 s_k^2 + sigma^2.
  const PX = linspace(-4, 4, 801);
  const PMAX = 0.75;   // tallest drawn height; a sharper posterior is scaled down to fit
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
    play: { from: 1, to: T_MIN, duration: 12000 },   // slower than Fig. 6: watch the posterior
    onT,
    onX: (v) => setStart(v, seed + 1),
  });

  const postFill = demo.addFill(COLOR, 0.18);
  const post = demo.addLine(COLOR, 2, 0.9, { order: 5 });
  const path = demo.addSegments(COLOR, 2, 0.9);
  const guide = demo.addLine(COLOR, 1.5, 0.8, { dashed: true });
  const pred = demo.addDots(1, COLOR, 0.03, { opacity: 0.45, outline: true, above: true });
  const dot = demo.addDots(1, COLOR, 0.035, { outline: true, above: true });
  const end = demo.addDots(1, COLOR, 0.045, { outline: true, above: true });
  const marker = demo.marker(DARK, 0.045);

  const done = new Int32Array(N + 1);
  function setStart(v, newSeed) {
    x1 = Math.min(3.5, Math.max(-3.5, v));
    seed = newSeed;
    sample(x1, seed);
    marker(1, x1);
    const flat = [];
    let count = 0;
    for (let n = 0; n < N; n++) {
      count += pushSurfSegment(flat, GD[n], run[n], GD[n + 1], run[n + 1]);
      done[n + 1] = count;
    }
    path.set(flat);
    end.set(0, T_MIN, run[N]);
    demo.setT(demo.t);
  }

  // Dashed guide on the surface from (t, x) straight (in the x-t plane) to (T_MIN, x0hat).
  function setGuide(t, x, xh) {
    const n = Math.max(24, Math.ceil(Math.abs(xh - x) / 0.04)), ts = [], xs = [];
    for (let i = 0; i <= n; i++) { const f = i / n; ts.push(t + f * (T_MIN - t)); xs.push(x + f * (xh - x)); }
    guide.set(xs, ts);
  }

  function onT(t) {
    let lo = 0, hi = N;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (GD[mid] >= t) lo = mid; else hi = mid - 1; }
    const m = t <= T_MIN + 1e-9 ? N : lo,   // Play ends at T_MIN plus float rounding
      f = m < N && GD[m] > GD[m + 1] ? (GD[m] - t) / (GD[m] - GD[m + 1]) : 0;
    const live = m < N && t > 0.01;   // near t = 0 the prediction sits on the run itself
    const xt = m < N ? run[m] + f * (run[m + 1] - run[m]) : run[N];
    path.show(done[m]);
    dot.set(0, t, xt);
    dot.visible(m < N);
    end.visible(m === N);
    const xh = model.denoise(xt, t).x0;
    pred.set(0, T_MIN, xh);
    pred.visible(live);
    if (live) setGuide(t, xt, xh);
    guide.visible(live);
    const pz = posterior(xt, t);
    post.set(PX, PX.map(() => T_MIN), pz);
    postFill.set(PX, T_MIN, pz);
    post.visible(m < N);
    postFill.visible(m < N);
    return `step ${m} / ${N}`;
  }

  $('demo3-noise').addEventListener('click', () => setStart(x1, seed + 1));
  window.demo3Test = (cmd) => {   // for the screenshot script
    if (cmd === 'play') $('demo3-play').click();
    return { t: demo.t };
  };
  setStart(demo.x, seed);
}
