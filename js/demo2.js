// demo2.js (section 2, Fig. 5): Algorithm 1 of DDPM run in the browser. The network is
// eps_theta(x, t) = sigma_t x + alpha_t g(x, t), with g a small MLP (inputs x and a time
// embedding, 2 hidden tanh layers of 32 units, manual backprop, Adam). The skip term keeps the
// x0 view, (x - sigma eps_theta) / alpha, from blowing up the error where alpha_t is small
// (it is the v-parameterization: g plays the role of v). It is trained on L_simple = (eps - eps_theta(x_t, t))^2 with x0 from the
// mixture, t uniform on [T_MIN, 1] and x_t = alpha_t x0 + sigma_t eps. The main plot shows, at
// the slider's t, the learned curve (solid) and the exact conditional mean (dashed), either as
// eps (E[eps | x_t]) or as x0 ((x - sigma eps_theta) / alpha vs E[x0 | x_t]). Faint dots: fixed
// pairs at the slider's t. Dark dots with segments: recent training samples with t within 0.05
// of the slider's t and their residual to the learned curve. The lower panel is the running
// L_simple with the floor E[(eps - E[eps | x_t])^2] (exact denoiser, Monte Carlo), drawn in
// its own SVG (#demo2-loss) below the controls.
// Every random draw is seeded, so Reset replays the same run. Needs core.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const el = $('demo2-plot'), lossEl = $('demo2-loss'), slider = $('demo2-t'), tVal = $('demo2-tval');
  const trainBtn = $('demo2-train'), resetBtn = $('demo2-reset'), readout = $('demo2-readout'), views = $('demo2-views');

  // ------------------------------------------------------------ network and training
  const H = 32, D = 6, STEPS = 8000, B = 128, LR = 5e-3, WIN = 0.05;
  // input features: x, log-SNR / 3 and two Fourier pairs of t (a, s = alpha_t, sigma_t)
  function feats(x, t, a, s, f) {
    f[0] = x; f[1] = Math.log(a / s) / 3;
    f[2] = Math.cos(Math.PI * t); f[3] = Math.sin(Math.PI * t);
    f[4] = Math.cos(2 * Math.PI * t); f[5] = Math.sin(2 * Math.PI * t);
  }
  const SHAPES = { W1: H * D, b1: H, W2: H * H, b2: H, W3: H, b3: 1 };
  const KEYS = Object.keys(SHAPES);
  const zeros = () => Object.fromEntries(KEYS.map((k) => [k, new Float64Array(SHAPES[k])]));
  let net, grad, m1, m2, step, ema, lossPts, urng, grng, recent;
  const f = new Float64Array(D), h1 = new Float64Array(H), h2 = new Float64Array(H);
  const d1 = new Float64Array(H), d2 = new Float64Array(H);

  // eps_theta(x, t) = sigma_t x + alpha_t g(x, t)
  const epsTheta = (x, t) => { const a = model.sch.alpha(t), s = model.sch.sigma(t); return s * x + a * fwd(x, t, a, s); };
  // g(x, t); leaves the features and hidden activations in f, h1, h2 for backprop
  function fwd(x, t, a, s) {
    feats(x, t, a, s, f);
    const { W1, b1, W2, b2, W3, b3 } = net;
    for (let i = 0; i < H; i++) { let s = b1[i]; for (let j = 0; j < D; j++) s += W1[i * D + j] * f[j]; h1[i] = Math.tanh(s); }
    for (let i = 0; i < H; i++) { let s = b2[i]; for (let j = 0; j < H; j++) s += W2[i * H + j] * h1[j]; h2[i] = Math.tanh(s); }
    let o = b3[0];
    for (let j = 0; j < H; j++) o += W3[j] * h2[j];
    return o;
  }

  const cumW = [];
  model.c.reduce((c, k) => (cumW.push(c + k.w), c + k.w), 0);
  const comp = (u) => { let k = 0; while (k < cumW.length - 1 && u > cumW[k]) k++; return model.c[k]; };

  function reset() {
    const g = gaussRng(7);   // weights ~ N(0, 1 / fan_in), biases 0
    net = zeros();
    for (const [k, fan] of [['W1', D], ['W2', H], ['W3', H]]) net[k] = net[k].map(() => g() / Math.sqrt(fan));
    grad = zeros(); m1 = zeros(); m2 = zeros();
    urng = uniformRng(11); grng = gaussRng(12);
    step = 0; ema = null; lossPts = [];
    recent = [];   // the last 4 minibatches: [x0, eps, t]
  }

  // One step of Algorithm 1 on a minibatch of B draws; Adam with a cosine-decayed rate.
  function trainStep() {
    for (const k of KEYS) grad[k].fill(0);
    const { W2, W3 } = net, batch = [];
    let L = 0;
    for (let n = 0; n < B; n++) {
      const c = comp(urng()), x0 = c.mu + c.s * grng();      // 1. x0 ~ data
      const t = T_MIN + (1 - T_MIN) * urng();                  // 2. t uniform
      const e = grng();                                         // 3. eps ~ N(0, 1)
      const a = model.sch.alpha(t), s = model.sch.sigma(t);
      const xt = a * x0 + s * e;                                // 4. x_t
      const r = s * xt + a * fwd(xt, t, a, s) - e;              // 5. gradient of (eps - eps_theta)^2
      L += r * r;
      batch.push([x0, e, t]);
      const go = 2 * r * a / B;                                 // d loss / d g
      grad.b3[0] += go;
      for (let j = 0; j < H; j++) { grad.W3[j] += go * h2[j]; d2[j] = go * W3[j] * (1 - h2[j] * h2[j]); }
      for (let i = 0; i < H; i++) { grad.b2[i] += d2[i]; for (let j = 0; j < H; j++) grad.W2[i * H + j] += d2[i] * h1[j]; }
      for (let j = 0; j < H; j++) { let s = 0; for (let i = 0; i < H; i++) s += W2[i * H + j] * d2[i]; d1[j] = s * (1 - h1[j] * h1[j]); }
      for (let i = 0; i < H; i++) { grad.b1[i] += d1[i]; for (let j = 0; j < D; j++) grad.W1[i * D + j] += d1[i] * f[j]; }
    }
    step++;
    const lr = LR * (0.02 + 0.98 * 0.5 * (1 + Math.cos(Math.PI * step / STEPS)));
    const c1 = 1 - 0.9 ** step, c2 = 1 - 0.999 ** step;
    for (const k of KEYS) {
      const p = net[k], g = grad[k], a = m1[k], v = m2[k];
      for (let i = 0; i < p.length; i++) {
        a[i] = 0.9 * a[i] + 0.1 * g[i];
        v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
        p[i] -= lr * (a[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
      }
    }
    L /= B;
    ema = ema === null ? L : 0.99 * ema + 0.01 * L;
    recent.push(...batch);
    if (recent.length > 4 * B) recent.splice(0, recent.length - 4 * B);
  }

  // Loss floor E_t E[(eps - E[eps | x_t])^2], by Monte Carlo with the exact denoiser.
  const FLOOR = (() => {
    const u = uniformRng(5), g = gaussRng(6), N = 20000;
    let s = 0;
    for (let n = 0; n < N; n++) {
      const c = comp(u()), x0 = c.mu + c.s * g(), t = T_MIN + (1 - T_MIN) * u(), e = g();
      s += (e - model.denoise(model.sch.alpha(t) * x0 + model.sch.sigma(t) * e, t).eps) ** 2;
    }
    return s / N;
  })();

  // Fixed pairs (x0, eps) for the faint cloud: x0 stratified over the mixture.
  const NP = 300, P0 = [], PE = [];
  {
    const gz = gaussRng(101), ge = gaussRng(202);
    let n = 0;
    model.c.forEach((c, k) => {
      const nk = k === model.c.length - 1 ? NP - n : Math.round(c.w * NP);
      for (let i = 0; i < nk; i++) { P0.push(c.mu + c.s * gz()); PE.push(ge()); }
      n += nk;
    });
  }

  // ------------------------------------------------------------ drawing
  const XR = [-4, 4], YR = [-3.5, 3.5], LR_Y = [0, 1.5];
  const TOP = 34, PH = 280, LEFT = 44, RIGHT = 40, LH = 100;
  const DARK = '#333', ACC = '#D55E00', GREY = '#8a929c';
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const CX = linspace(XR[0], XR[1], 241);
  const newSvg = (parent, h) => {
    const e = document.createElementNS(NS, 'svg');
    e.style.cssText = 'display: block; margin: 0 auto; font: 12px sans-serif;';
    e.setAttribute('height', h);
    parent.appendChild(e);
    return e;
  };
  const svg = newSvg(el, TOP + PH + 30), svgL = newSvg(lossEl, TOP + LH + 30);   // main plot, loss panel
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };

  let PW = 0, view = 'eps', t = +slider.value;
  const sx = (x) => LEFT + (x - XR[0]) / (XR[1] - XR[0]) * PW;
  const sy = (y) => TOP + PH - (y - YR[0]) / (YR[1] - YR[0]) * PH;
  const lx = (s) => LEFT + s / STEPS * PW;
  const ly = (v) => TOP + LH - (Math.min(v, LR_Y[1]) - LR_Y[0]) / (LR_Y[1] - LR_Y[0]) * LH;

  let ui = null;
  function axes(p, x0, x1, y0, y1) {
    add(p, 'line', { x1: x0, y1: y0, x2: x1, y2: y0, stroke: '#ccc' });
    add(p, 'line', { x1: x0, y1: y0, x2: x0, y2: y1, stroke: '#ccc' });
  }
  const tick = (p, x, y, s, anchor) => add(p, 'text', { x, y, 'text-anchor': anchor, fill: '#777' }, s);
  const axisLabel = (p, x, y, s, anchor) => add(p, 'text', { x, y, 'text-anchor': anchor, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, s);

  function build() {
    const W = el.clientWidth;
    PW = W - LEFT - RIGHT;
    // main plot
    svg.setAttribute('width', W);
    svg.replaceChildren();
    add(add(svg, 'clipPath', { id: 'demo2-clip' }), 'rect', { x: LEFT, y: TOP, width: PW, height: PH });
    axes(svg, sx(XR[0]), sx(XR[1]), sy(YR[0]), sy(YR[1]));
    for (const v of [-4, -2, 0, 2, 4]) tick(svg, sx(v), sy(YR[0]) + 15, String(v), 'middle');
    for (const v of [-2, 0, 2]) tick(svg, sx(XR[0]) - 6, sy(v) + 4, String(v), 'end');
    add(svg, 'line', { x1: sx(XR[0]), y1: sy(0), x2: sx(XR[1]), y2: sy(0), stroke: '#eee' });
    axisLabel(svg, sx(XR[1]) + 10, sy(YR[0]) + 5, sub('x', 't'), 'start');
    const yLbl = axisLabel(svg, sx(XR[0]), TOP - 16, '', 'middle');
    const g = add(svg, 'g', { 'clip-path': 'url(#demo2-clip)' });
    const cloud = P0.map(() => add(g, 'circle', { r: 2, fill: GREY, 'fill-opacity': 0.3 }));
    const segs = add(g, 'path', { stroke: ACC, 'stroke-width': 1, 'stroke-opacity': 0.6, fill: 'none' });
    const dots = add(g, 'g', { fill: '#3d4452' });
    const exact = add(g, 'path', { fill: 'none', stroke: DARK, 'stroke-width': 1.8, 'stroke-dasharray': '6 4' });
    const learned = add(g, 'path', { fill: 'none', stroke: ACC, 'stroke-width': 2.4 });
    // key, top left inside the plot
    const kx = sx(XR[0]) + 12, ky = TOP + 10;
    add(svg, 'line', { x1: kx, y1: ky, x2: kx + 22, y2: ky, stroke: ACC, 'stroke-width': 2.4 });
    add(svg, 'line', { x1: kx, y1: ky + 18, x2: kx + 22, y2: ky + 18, stroke: DARK, 'stroke-width': 1.8, 'stroke-dasharray': '6 4' });
    const kLearned = add(svg, 'text', { x: kx + 28, y: ky + 4, fill: ACC });
    const kExact = add(svg, 'text', { x: kx + 28, y: ky + 22, fill: DARK });
    // loss panel
    svgL.setAttribute('width', W);
    svgL.replaceChildren();
    axes(svgL, lx(0), lx(STEPS), ly(LR_Y[0]), ly(LR_Y[1]));
    for (const v of [0, 4000, 8000]) tick(svgL, lx(v), ly(0) + 15, String(v), 'middle');
    for (const v of [0, 0.5, 1]) tick(svgL, lx(0) - 6, ly(v) + 4, String(v), 'end');
    axisLabel(svgL, lx(STEPS) + 10, ly(0) + 5, 'step', 'start');
    axisLabel(svgL, lx(0), TOP - 16, 'loss', 'middle');
    add(svgL, 'line', { x1: lx(0), y1: ly(FLOOR), x2: lx(STEPS), y2: ly(FLOOR), stroke: GREY, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' });
    add(svgL, 'text', { x: lx(STEPS), y: ly(FLOOR) + 16, 'text-anchor': 'end', fill: GREY }, 'best possible');
    const loss = add(svgL, 'path', { fill: 'none', stroke: ACC, 'stroke-width': 1.8 });
    ui = { yLbl, cloud, segs, dots, exact, learned, kLearned, kExact, loss };
    drawStatic(); drawLive(true);
  }

  // value shown on the vertical axis at (x, t) for a noise value e: e itself or the x0 it implies
  const asY = (x, e, a, s) => (view === 'eps' ? e : (x - s * e) / a);
  const path = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(Math.max(-99, Math.min(99, ys[i]))).toFixed(1)).join('');

  // Things that change only with t or the view: labels, cloud, exact curve.
  function drawStatic() {
    tVal.textContent = t.toFixed(3);
    if (!ui) return;
    const a = model.sch.alpha(t), s = model.sch.sigma(t);
    const eps = view === 'eps';
    ui.yLbl.innerHTML = eps ? 'ε' : sub('x', '0');
    ui.kLearned.innerHTML = eps ? `network ${sub('ε', 'θ')}` : `network, read as ${sub('x', '0')}`;
    ui.kExact.innerHTML = eps ? `exact E[ε | ${sub('x', 't')}]` : `exact E[${sub('x', '0')} | ${sub('x', 't')}]`;
    for (let i = 0; i < NP; i++) {
      ui.cloud[i].setAttribute('cx', sx(a * P0[i] + s * PE[i]).toFixed(1));
      ui.cloud[i].setAttribute('cy', sy(eps ? PE[i] : P0[i]).toFixed(1));
    }
    ui.exact.setAttribute('d', path(CX, CX.map((x) => { const d = model.denoise(x, t); return eps ? d.eps : d.x0; })));
  }

  // Things that change with training: learned curve, recent samples, loss curve, readout.
  function drawLive(withDots) {
    readout.textContent = `step ${String(step).padStart(4)}   loss ${ema === null ? '  -  ' : ema.toFixed(3)}`;
    if (!ui) return;
    const a = model.sch.alpha(t), s = model.sch.sigma(t);
    ui.learned.setAttribute('d', path(CX, CX.map((x) => asY(x, epsTheta(x, t), a, s))));
    ui.loss.setAttribute('d', lossPts.map(([k, v], i) => (i ? 'L' : 'M') + lx(k).toFixed(1) + ',' + ly(v).toFixed(1)).join(''));
    if (!withDots) return;
    const near = recent.filter((p) => Math.abs(p[2] - t) < WIN).slice(-30);
    ui.dots.replaceChildren();
    let d = '';
    for (const [x0, e, ts] of near) {
      const x = model.sch.alpha(ts) * x0 + model.sch.sigma(ts) * e;
      const y = view === 'eps' ? e : x0, yc = asY(x, epsTheta(x, t), a, s);
      add(ui.dots, 'circle', { cx: sx(x).toFixed(1), cy: sy(y).toFixed(1), r: 2.6 });
      d += `M${sx(x).toFixed(1)},${sy(y).toFixed(1)}V${sy(Math.max(-99, Math.min(99, yc))).toFixed(1)}`;
    }
    ui.segs.setAttribute('d', d);
  }

  // ------------------------------------------------------------ controls
  let anim = 0, frame = 0;
  function setButton() {
    trainBtn.textContent = anim ? 'Pause' : 'Train';
    trainBtn.disabled = step >= STEPS;
  }
  function stop() { cancelAnimationFrame(anim); anim = 0; setButton(); }
  function loop() {
    const t0 = performance.now();
    let n = 0;   // as many steps as fit in about 12 ms, so the page stays smooth
    while (step < STEPS && n < 60 && performance.now() - t0 < 12) { trainStep(); n++; }
    lossPts.push([step, ema]);
    drawLive(++frame % 6 === 0 || step >= STEPS);
    if (step >= STEPS) return stop();
    anim = requestAnimationFrame(loop);
  }
  trainBtn.addEventListener('click', () => {
    if (anim) return stop();
    if (step >= STEPS) return;
    anim = requestAnimationFrame(loop);
    setButton();
  });
  resetBtn.addEventListener('click', () => { stop(); reset(); setButton(); drawLive(true); });
  slider.addEventListener('input', () => { t = +slider.value; drawStatic(); drawLive(true); });
  const setView = (v) => {
    view = v;
    views.querySelectorAll('button[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === v)));
    drawStatic(); drawLive(true);
  };
  views.querySelectorAll('button[data-view]').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));

  // read-only probe for tests: the learned eps_theta, the step count, the running loss, the floor
  el.probe = { eps: epsTheta, step: () => step, loss: () => ema, floor: FLOOR };

  reset();
  setButton();
  let lastW = 0;   // rebuild only when the column width changes
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; build(); } }).observe(el);
  setView('eps');
})();
