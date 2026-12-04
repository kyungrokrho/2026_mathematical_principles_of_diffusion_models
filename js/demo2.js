// demo2.js (section 2, training): one data point x0 is noised along K random forward
// paths on the p_t(x) surface; a blue tint shows q(x_t | x0) = N(alpha_t x0, sigma_t^2).
// ES module; needs core.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, BLUE, DARK } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

// Exact VP forward process, linear in x0:  x_t = alpha_t x0 + n(t), where n is the
// noise with n(0) = 0. Simulate K noise paths once on a fine grid; any x0 is then
// just a shift by alpha_t x0.
const K = 8, NP = 250;
const TP = linspace(T_MIN, 1, NP);
const AP = TP.map((s) => model.sch.alpha(s)), SP = TP.map((s) => model.sch.sigma(s));
const noise = Array.from({ length: K }, () => new Float64Array(NP));

function simulateNoise(seed) {
  const gauss = gaussRng(seed);
  for (const n of noise) {
    n[0] = SP[0] * gauss();   // n(T_MIN) ~ N(0, sigma_{T_MIN}^2), from n(0) = 0
    for (let i = 1; i < NP; i++) {   // exact transition between grid points
      const r = AP[i] / AP[i - 1];
      n[i] = r * n[i - 1] + Math.sqrt(Math.max(0, SP[i] ** 2 - r * r * SP[i - 1] ** 2)) * gauss();
    }
  }
}

let x0 = 2.2, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo2-plot'),
  controls: { slider: $('demo2-t'), tValue: $('demo2-tval'), play: $('demo2-play'), readout: $('demo2-readout'), x: $('demo2-x'), xValue: $('demo2-xval'), views: $('demo2-views') },
  play: { from: T_MIN, to: 1, duration: 4000 },   // noising: data -> noise
  onT,
  onX: setX0,
});

const paths = demo.addSegments(BLUE, 1.5, 0.6);
const bandHi = demo.addLine(BLUE, 1.5, 0.9), bandLo = demo.addLine(BLUE, 1.5, 0.9);   // alpha_t x0 +- 2 sigma_t
const band = demo.addTint(BLUE);
const marker = demo.marker(DARK, 0.045);
const dots = demo.addDots(K, BLUE, 0.025, { opacity: 0.9 });

// sigma is floored at the x grid spacing so the band stays visible near t = 0.
const SMIN = 0.04;
function setX0(v) {
  x0 = Math.min(3.5, Math.max(-3.5, v));
  marker(T_MIN, x0);
  const flat = [];
  for (const n of noise) for (let i = 1; i < NP; i++) {
    pushSurfSegment(flat, TP[i - 1], AP[i - 1] * x0 + n[i - 1], TP[i], AP[i] * x0 + n[i]);
  }
  paths.set(flat);
  band.setAlpha((t, x) => {
    const s = Math.max(model.sch.sigma(t), SMIN);
    return 0.5 * Math.exp(-((x - model.sch.alpha(t) * x0) ** 2) / (2 * s * s));
  });
  bandHi.set(TP.map((s, i) => AP[i] * x0 + 2 * SP[i]), TP);
  bandLo.set(TP.map((s, i) => AP[i] * x0 - 2 * SP[i]), TP);
  demo.setT(demo.t);
}

function onT(t) {
  // each path at time t: linear interpolation on the path grid
  const u = Math.min(NP - 1, Math.max(0, (t - T_MIN) / (1 - T_MIN) * (NP - 1)));
  const i = Math.min(NP - 2, Math.floor(u)), f = u - i;
  const a = model.sch.alpha(t), s = model.sch.sigma(t);
  noise.forEach((n, k) => dots.set(k, t, a * x0 + n[i] + f * (n[i + 1] - n[i])));
  return `x_t = ${a.toFixed(2)}·(${x0.toFixed(2)}) + ${s.toFixed(2)}·ε`;
}

$('demo2-noise').addEventListener('click', () => { simulateNoise(++seed); setX0(x0); });

simulateNoise(seed);
setX0(demo.x);
