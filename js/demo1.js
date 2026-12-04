// demo1.js (section 1, generation): K runs of DDPM ancestral sampling from one start
// point x1 at t = 1 down to t = T_MIN, drawn on the p_t(x) surface. Fresh noise enters
// at every step, so runs from the same start end at different data points.
// ES module; needs core.js (globals).
import { createSurfaceDemo, pushSurfSegment, ORANGE, DARK } from './surface3d.js';

const $ = (id) => document.getElementById(id);

const K = 8, N = 500;
const G = linspace(1, T_MIN, N + 1);   // time grid, from noise to data
const runs = Array.from({ length: K }, () => new Float64Array(N + 1));

// One DDPM step t -> s (s < t) with the exact denoiser x0hat = E[x0 | x_t]:
//   a_ts = a_t / a_s,  v_ts = sigma_t^2 - a_ts^2 sigma_s^2
//   x_s ~ N( (a_s v_ts / sigma_t^2) x0hat + (a_ts sigma_s^2 / sigma_t^2) x_t,  v_ts sigma_s^2 / sigma_t^2 )
function sample(x1, seed) {
  const gauss = gaussRng(seed);
  for (const x of runs) {
    x[0] = x1;
    for (let n = 0; n < N; n++) {
      const t = G[n], s = G[n + 1];
      const at = model.sch.alpha(t), st = model.sch.sigma(t), as = model.sch.alpha(s), ss = model.sch.sigma(s);
      const ats = at / as, vts = Math.max(0, st * st - ats * ats * ss * ss);
      const x0hat = model.denoise(x[n], t).x0;
      const mean = (as * vts / (st * st)) * x0hat + (ats * ss * ss / (st * st)) * x[n];
      x[n + 1] = mean + Math.sqrt(vts * ss * ss / (st * st)) * gauss();
    }
  }
}

let x1 = 0.5, seed = 1;
const demo = createSurfaceDemo({
  container: $('demo1-plot'),
  controls: { slider: $('demo1-t'), play: $('demo1-play'), readout: $('demo1-readout'), x: $('demo1-x'), xValue: $('demo1-xval') },
  play: { from: 1, to: T_MIN, duration: 5000 },   // generation: noise -> data
  onT,
  onX: (v) => setStart(v),
});

const paths = demo.addSegments(ORANGE, 1.5, 0.75);
const marker = demo.marker(DARK, 0.022);
const dots = demo.addDots(K, ORANGE, 0.012);
const ends = demo.addDots(K, ORANGE, 0.02);

// Segments are stored step by step (all K runs of step 1, then of step 2, ...), so
// revealing the paths down to step m is just drawing the first done[m] segments.
const done = new Int32Array(N + 1);
function setStart(v, newSeed = seed) {
  x1 = Math.min(3.5, Math.max(-3.5, v));
  seed = newSeed;
  sample(x1, seed);
  marker(1, x1);
  const flat = [];
  let count = 0;
  for (let n = 0; n < N; n++) {
    for (const x of runs) count += pushSurfSegment(flat, G[n], x[n], G[n + 1], x[n + 1]);
    done[n + 1] = count;
  }
  paths.set(flat);
  runs.forEach((x, k) => ends.set(k, T_MIN, x[N]));
  demo.setT(demo.t);
}

function onT(t) {
  const u = Math.min(N, Math.max(0, (1 - t) / (1 - T_MIN) * N));   // steps taken
  const m = Math.floor(u), f = u - m;
  paths.show(done[m]);
  runs.forEach((x, k) => dots.set(k, t, m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N]));
  ends.visible(m === N);
  dots.visible(m < N);
  return `t = ${t.toFixed(2)}   step ${m}/${N}`;
}

$('demo1-noise').addEventListener('click', () => setStart(x1, seed + 1));

setStart(demo.x);
