// demo4.js (section 3, why DDPM needs many steps): DDPM with N steps uniform in t (N from a
// slider, NFE = N), the sampler of section 1. Top: 4 runs from one start x1 on the p_t(x)
// surface, each step a jump along the surface. For the first run, the prediction x0hat of its
// current step is a faded dot at t = 0, joined to the run by a dashed line, with the posterior
// p(x0 | x_i) whose mean it is standing in the t = 0 plane. Bottom: a histogram of the endpoints
// of 4000 DDPM samples from x1 ~ p_1 (the exact marginal at t = 1), against p_data, with W1.
// ES module; needs core.js and solvers.js (globals).
// Local modules are loaded with this module's own ?v= query (set once in index.html), so a
// release never mixes new and cached files.
const { createSurfaceDemo, pushSurfSegment, DARK, T0_COLOR } = await import('./surface3d.js' + new URL(import.meta.url).search);

const $ = (id) => document.getElementById(id);

const COLORS = ['#E69F00', '#009E73', '#D55E00', '#CC79A7'];   // the four runs of section 1
const K = COLORS.length;
const FOCUS = 1;      // the green run, whose prediction and posterior are drawn
const STEPS = [1, 2, 5, 10, 20, 50, 100, 1000];
const MAXDOTS = 20;   // step dots are drawn up to this many steps

// ---------------------------------------------------------------- endpoint histograms
// 4000 samples per step count, x1 ~ p_1 by inverse cdf of seeded uniforms (p_1 is close to, not
// exactly, N(0, 1); drawing from it keeps the comparison with section 6 fair), in 8 chunks of 500
// (each chunk has its own noise seed). Step counts up to 100 are computed at load (~70 ms); the
// 1000-step run (~0.3 s) is computed a chunk at a time in the background, or at once if shown first.
const NS_ = 4000, CHUNK = 500, NCH = NS_ / CHUNK;
const X1S = (() => { const u = uniformRng(7); return Float64Array.from({ length: NS_ }, () => model.quantile(u(), 1)); })();
const HLO = -4, HHI = 4, NB = 80, BW = (HHI - HLO) / NB;
const store = STEPS.map(() => ({ ends: new Float64Array(NS_), chunks: 0, hist: null, w1: NaN }));
function computeChunk(i) {
  const st = store[i], c = st.chunks;
  st.ends.set(ddpmEndpoints(X1S.subarray(c * CHUNK, (c + 1) * CHUNK), STEPS[i], gaussRng(1000 + c), ddpmGrid), c * CHUNK);
  if (++st.chunks === NCH) {
    st.hist = new Float64Array(NB);
    for (const x of st.ends) { const b = Math.floor((x - HLO) / BW); if (b >= 0 && b < NB) st.hist[b] += 1 / (NS_ * BW); }
    st.w1 = w1ToData(st.ends);
  }
}
function ensure(i) { while (store[i].chunks < NCH) computeChunk(i); return store[i]; }
STEPS.forEach((n, i) => { if (n <= 100) ensure(i); });
{
  const last = STEPS.length - 1;
  const bg = () => { if (store[last].chunks < NCH) { computeChunk(last); setTimeout(bg, 0); } };
  setTimeout(bg, 500);
}

// ---------------------------------------------------------------- posterior p(x0 | x_i)
// A mixture with weights r_k (core.js), means mu_k + a tau_k^2 (x - a mu_k) / v_k and variances
// tau_k^2 sigma^2 / v_k, where v_k = a^2 tau_k^2 + sigma^2. Its mean is x0hat.
const PX = linspace(-4, 4, 401);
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

// ---------------------------------------------------------------- 3D runs
// G: the DDPM grid t_i = i / N from 1 down to 0 (core.js ddpmGrid); GD: the same as drawn (t = 0
// at T_MIN, where the surface starts).
let x1 = 0.5, seed = 1, idx = +$('demo4-n').value, G = ddpmGrid(STEPS[idx]), GD = G.map(ddpmDrawT), runs = [];
const hist = createHistPanel($('demo4-hist'));
const demo = createSurfaceDemo({
  container: $('demo4-plot'),
  controls: { slider: $('demo4-t'), tValue: $('demo4-tval'), play: $('demo4-play'), readout: $('demo4-readout'), x: $('demo4-x'), xValue: $('demo4-xval'), views: $('demo4-views') },
  play: { from: 1, to: T_MIN, duration: 8000 },
  onT,
  onX: (v) => setStart(v, seed + 1),
});

const postFill = demo.addFill(COLORS[FOCUS], 0.14);
const post = demo.addLine(COLORS[FOCUS], 1.5, 0.8, { order: 5 });
const paths = COLORS.map((c) => demo.addSegments(c, 2, 0.9));
const partial = COLORS.map((c) => demo.addSegments(c, 2, 0.9));   // the current jump, up to the moving dot
const stepDots = COLORS.map((c) => demo.addDots(MAXDOTS, c, 0.02, { outline: true }));
const guide = demo.addLine(COLORS[FOCUS], 1.5, 0.8, { dashed: true });
const pred = demo.addDots(1, COLORS[FOCUS], 0.03, { opacity: 0.45, outline: true, above: true });
const dots = COLORS.map((c) => demo.addDots(1, c, 0.035, { outline: true, above: true }));
const ends = COLORS.map((c) => demo.addDots(1, c, 0.045, { outline: true, above: true }));
const marker = demo.marker(DARK, 0.045);

let done = [];
function setStart(v, newSeed) {
  x1 = Math.min(3.5, Math.max(-3.5, v));
  seed = newSeed;
  const N = STEPS[idx], g = gaussRng(seed);
  G = ddpmGrid(N);
  GD = G.map(ddpmDrawT);
  runs = COLORS.map(() => ddpm(x1, N, g, ddpmGrid).map((p) => p.x));
  marker(1, x1);
  done = runs.map((x, k) => {
    const flat = [], d = new Int32Array(N + 1);
    let count = 0;
    for (let n = 0; n < N; n++) { count += pushSurfSegment(flat, GD[n], x[n], GD[n + 1], x[n + 1]); d[n + 1] = count; }
    paths[k].set(flat);
    ends[k].set(0, T_MIN, x[N]);
    stepDots[k].visible(N <= MAXDOTS);
    return d;
  });
  hist.update();
  demo.setT(demo.t);
}

// Dashed guide on the surface from (t, x) straight (in the x-t plane) to (T_MIN, x0hat).
function setGuide(t, x, xh) {
  const n = Math.max(24, Math.ceil(Math.abs(xh - x) / 0.04)), ts = [], xs = [];
  for (let i = 0; i <= n; i++) { const f = i / n; ts.push(t + f * (T_MIN - t)); xs.push(x + f * (xh - x)); }
  guide.set(xs, ts);
}

function onT(t) {
  const N = STEPS[idx];
  let lo = 0, hi = N;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (GD[mid] >= t) lo = mid; else hi = mid - 1; }
  const m = t <= T_MIN + 1e-9 ? N : lo,   // Play ends at T_MIN plus float rounding
    f = m < N && GD[m] > GD[m + 1] ? (GD[m] - t) / (GD[m] - GD[m + 1]) : 0;
  runs.forEach((x, k) => {
    const xt = m < N ? x[m] + f * (x[m + 1] - x[m]) : x[N];
    paths[k].show(done[k][m]);
    if (m < N && t < GD[m]) { const flat = [], c = pushSurfSegment(flat, GD[m], x[m], t, xt); partial[k].set(flat); partial[k].show(c); }
    else partial[k].show(0);
    dots[k].set(0, t, xt);
    dots[k].visible(m < N);
    ends[k].visible(m === N);
    // landing points of the steps taken so far; the rest wait under the moving dot
    if (N <= MAXDOTS) for (let n = 1; n <= MAXDOTS; n++) {
      if (n <= Math.min(m, N)) stepDots[k].set(n - 1, GD[n], x[n]); else stepDots[k].set(n - 1, t, xt);
    }
  });
  // The step under way, i = N - m, calls the network once at (x_i, t_i): its prediction x0hat
  // and the posterior it averages. Hidden once the run has landed.
  const live = m < N;
  if (live) {
    const xi = runs[FOCUS][m], xh = model.denoise(xi, G[m]).x0, pz = posterior(xi, G[m]);
    pred.set(0, T_MIN, xh);
    setGuide(GD[m], xi, xh);
    post.set(PX, PX.map(() => T_MIN), pz);
    postFill.set(PX, T_MIN, pz);
  }
  for (const o of [pred, guide, post, postFill]) o.visible(live);
  return `step ${m} / ${N}`;
}

$('demo4-n').addEventListener('input', () => {
  idx = +$('demo4-n').value;
  $('demo4-nval').textContent = 'NFE = ' + STEPS[idx];
  setStart(x1, seed);
});
$('demo4-nval').textContent = 'NFE = ' + STEPS[idx];
$('demo4-noise').addEventListener('click', () => setStart(x1, seed + 1));

// ---------------------------------------------------------------- 2D panel: endpoint histogram
// Density histogram (bins of 0.1) of the 4000 endpoints for the current step count, p_data on
// top, W1 in the title; colored dots under the axis: the 4 runs above. Plain SVG; redrawn only
// when the step count, x1 or the column width changes.
function createHistPanel(el) {
  const NS = 'http://www.w3.org/2000/svg';
  const PH = 150, TOP = 42, LEFT = 44, RIGHT = 30, H = TOP + PH + 30;
  const svg = document.createElementNS(NS, 'svg');
  svg.style.cssText = 'display: block; font: 12px sans-serif; margin-top: 8px;';
  svg.setAttribute('height', H);
  el.appendChild(svg);
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const CX = linspace(HLO, HHI, 401), PD = CX.map((x) => model.pdf(x, 0));

  let PW = 0, ymax = 0.8;
  const sx = (x) => LEFT + (x - HLO) / (HHI - HLO) * PW;
  const sy = (y) => TOP + PH - y / ymax * PH;
  let gDyn, w1Text, lastW = 0;
  function build() {
    const W = el.clientWidth;
    PW = W - LEFT - RIGHT;
    svg.setAttribute('width', W);
    svg.replaceChildren();
    add(svg, 'text', { x: LEFT, y: 14, fill: '#444', 'font-size': 13 }, `Endpoints of 4000 samples (${sub('x', '1')} ~ ${sub('p', '1')})`);
    w1Text = add(svg, 'text', { x: LEFT, y: 31, fill: '#444' });
    add(svg, 'line', { x1: sx(HLO), y1: TOP + PH, x2: sx(HHI), y2: TOP + PH, stroke: '#ccc' });
    add(svg, 'line', { x1: sx(HLO), y1: TOP, x2: sx(HLO), y2: TOP + PH, stroke: '#ccc' });
    for (const v of [-4, -2, 0, 2, 4]) add(svg, 'text', { x: sx(v), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
    // x label right of the axis end, as in the Setup figures
    add(svg, 'text', { x: sx(HHI) + 10, y: TOP + PH + 5, 'text-anchor': 'start', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, sub('x', '0'));
    gDyn = add(svg, 'g', {});
    update();
  }

  function update() {
    if (!gDyn) return;
    gDyn.replaceChildren();
    const st = ensure(idx);   // finishes the 1000-step samples now if the background is not done
    const peak = Math.max(...st.hist);
    ymax = Math.max(0.8, Math.ceil(peak * 1.05 / 0.4) * 0.4);
    for (const v of [0, ymax]) add(gDyn, 'text', { x: sx(HLO) - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, (+v.toFixed(1)).toString());
    let d = `M${sx(HLO).toFixed(1)},${sy(0).toFixed(1)}`;
    st.hist.forEach((h, b) => { d += `V${sy(h).toFixed(1)}H${sx(HLO + (b + 1) * BW).toFixed(1)}`; });
    add(gDyn, 'path', { d: d + `V${sy(0).toFixed(1)}Z`, fill: '#8a929c', 'fill-opacity': 0.55, stroke: 'none' });
    add(gDyn, 'path', { d: CX.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(PD[i]).toFixed(1)).join(''), fill: 'none', stroke: T0_COLOR, 'stroke-width': 2 });
    add(gDyn, 'text', { x: sx(2.45), y: sy(0.6), fill: T0_COLOR }, sub('p', 'data'));
    runs.forEach((x, k) => add(gDyn, 'circle', { cx: sx(Math.min(HHI, Math.max(HLO, x.at(-1)))).toFixed(1), cy: TOP + PH, r: 4.5, fill: COLORS[k], stroke: '#fff', 'stroke-width': 1.2 }));
    w1Text.innerHTML = `NFE = ${STEPS[idx]}&#160;&#160;&#160;${sub('W', '1')} to ${sub('p', 'data')} = ${st.w1.toFixed(3)}`;
  }

  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; build(); } }).observe(el);
  return { update };
}

setStart(demo.x, seed);
