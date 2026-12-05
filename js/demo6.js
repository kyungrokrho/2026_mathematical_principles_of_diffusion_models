// demo6.js (section 5, one step three ways): epshat along one big step [lambda_t, lambda_s] of
// an N-step log-SNR grid, on the exact ODE path through x_t (black), and how DDIM, DEIS-3 and
// DPM-Solver-2 approximate it. Lower panel: where each lands, x_s, against the exact x_s.
// Every solver starts the step from the same exact x_t; DEIS's earlier values are the exact
// epshat on the exact path. Plain SVG; classic script, needs core.js and solvers.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const COL = { exact: '#222', ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const STEPS = [2, 3, 4, 5, 6, 8, 10, 15, 20];
  const ORDER = 3;   // DEIS order shown here
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const L1 = svLambda(1), L0 = svLambda(T_MIN);

  let x1 = 0.5, N = STEPS[+$('demo6-n').value], k = 4, S;
  let shade = 'ddim';   // the solver whose gap to the exact epshat is shaded (click the legend)

  // ---------------------------------------------------------------- the step, exactly
  function compute() {
    const G = logSnrGrid(N), u = model.cdf(x1, 1);
    const t = G[k - 1], s = G[k], lt = svLambda(t), ls = svLambda(s), h = ls - lt;
    const at = al(t), as = al(s);
    const xt = model.quantile(u, t), xsExact = model.quantile(u, s);
    const exactAt = (l) => { const tt = svTOfLambda(l); return eps(model.quantile(u, tt), tt); };
    // DDIM: epshat held at its value at (x_t, t).
    const et = eps(xt, t);
    const xDdim = (as / at) * xt - sg(s) * Math.expm1(h) * et;
    // DEIS-3: Lagrange polynomial in lambda through epshat at the current and up to 2 earlier
    // grid points (exact path), integrated exactly against e^{-lambda}.
    const nodes = [];
    for (let j = k - 1; j >= Math.max(0, k - ORDER); j--) nodes.push({ l: svLambda(G[j]), e: eps(model.quantile(u, G[j]), G[j]) });
    const w = deisWeights(nodes.map((p) => p.l - lt), h);
    const xDeis = (as / at) * xt - as * Math.exp(-lt) * nodes.reduce((acc, p, i) => acc + w[i] * p.e, 0);
    const poly = (l) => nodes.reduce((acc, p, i) => {
      let b = 1;
      nodes.forEach((q, j) => { if (j !== i) b *= (l - q.l) / (p.l - q.l); });
      return acc + b * p.e;
    }, 0);
    // DPM-Solver-2: a DDIM half step to the lambda-midpoint, then epshat there for the whole step.
    const lm = lt + h / 2, m = svTOfLambda(lm);
    const um = (al(m) / at) * xt - sg(m) * Math.expm1(h / 2) * et, em = eps(um, m);
    const xDpm = (as / at) * xt - sg(s) * Math.expm1(h) * em;

    const lLeft = nodes.at(-1).l, pad = 0.06 * (ls - lLeft);
    const d0 = lLeft - pad, d1 = ls + pad;
    const ex = linspace(Math.max(L1, d0), Math.min(L0, d1), 140).map((l) => [l, exactAt(l)]);
    const inStep = linspace(lt, ls, 60).map((l) => [l, exactAt(l)]);
    return { t, s, lt, ls, h, lm, xt, xsExact, et, em, nodes, poly, d0, d1, ex, inStep, lLeft,
      xs: { ddim: xDdim, deis: xDeis, dpm: xDpm } };
  }

  // ---------------------------------------------------------------- drawing
  const el = $('demo6-plot');
  const svg = document.createElementNS(NS, 'svg');
  svg.style.cssText = 'display: block; font: 12px sans-serif;';
  el.appendChild(svg);
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const EPS = 'ε̂';
  const niceStep = (span, n) => {
    const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
  };
  const fmt = (v, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  // signed, 3 significant digits; scientific below 0.001 so late steps never read 0.0000
  const fmtS = (v) => {
    const a = Math.abs(v), m = a >= 1e-3 || a === 0 ? a.toPrecision(3) : a.toExponential(2).replace('e-', 'e−');
    return (v >= 0 ? '+' : '−') + m;
  };

  const TOP = 34, PH = 220, LEFT = 46, RIGHT = 16, LANE = 22, LTOP = TOP + PH + 66, H = LTOP + 3 * LANE + 34;
  const NAMES = [['ddim', 'DDIM'], ['deis', 'DEIS-3'], ['dpm', 'DPM-Solver-2']];

  function draw() {
    const W = el.clientWidth;
    if (W < 300) return;
    const PW = W - LEFT - RIGHT;
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.replaceChildren();

    // ---- main panel: epshat against lambda
    const ys = [...S.ex.map((p) => p[1]), S.et, S.em];
    for (const l of linspace(S.lLeft, S.ls, 60)) ys.push(S.poly(l));
    let y0 = Math.min(...ys), y1 = Math.max(...ys);
    const span = Math.max(y1 - y0, 0.05);
    y0 -= 0.08 * span; y1 += 0.08 * span;
    const sx = (l) => LEFT + (l - S.d0) / (S.d1 - S.d0) * PW;
    const sy = (v) => TOP + PH - (v - y0) / (y1 - y0) * PH;
    const line = (pts) => pts.map((p, i) => (i ? 'L' : 'M') + sx(p[0]).toFixed(1) + ',' + sy(p[1]).toFixed(1)).join('');

    // legend; clicking a solver's entry chooses which gap is shaded (marked by a shaded swatch)
    let lx = LEFT;
    for (const [key, name] of [['exact', 'exact'], ...NAMES]) {
      const g = add(svg, 'g', key === 'exact' ? {} : { style: 'cursor: pointer;' });
      if (key === shade) add(g, 'rect', { x: lx - 3, y: 2, width: 24, height: 16, fill: COL[key], 'fill-opacity': 0.2 });
      add(g, 'line', { x1: lx, y1: 10, x2: lx + 18, y2: 10, stroke: COL[key], 'stroke-width': 2.5 });
      const tx = add(g, 'text', { x: lx + 24, y: 14, fill: '#444' }, name);
      const w = 24 + tx.getComputedTextLength();
      if (key !== 'exact') {
        add(g, 'rect', { x: lx - 3, y: 0, width: w + 6, height: 20, fill: 'transparent' });
        g.addEventListener('click', () => { shade = key; draw(); });
      }
      lx += w + 20;
    }

    // the step [lambda_t, lambda_s]
    add(svg, 'rect', { x: sx(S.lt), y: TOP, width: sx(S.ls) - sx(S.lt), height: PH, fill: '#f2f2f2' });
    // axes
    add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
    add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
    const dy = niceStep(y1 - y0, 4);
    for (let v = Math.ceil(y0 / dy) * dy; v <= y1 + 1e-12; v += dy) {
      add(svg, 'text', { x: LEFT - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, fmt(v, dy < 0.01 ? 3 : dy < 0.1 ? 2 : 1));
    }
    add(svg, 'text', { x: LEFT + 4, y: TOP + 12, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, EPS);
    add(svg, 'text', { x: LEFT + PW + 4, y: TOP + PH + 16, 'text-anchor': 'end', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'λ');
    // grid points under the axis: lambda_t, lambda_s, the DEIS history, the DPM midpoint
    const tick = (l, label, dash) => {
      add(svg, 'line', { x1: sx(l), y1: TOP, x2: sx(l), y2: TOP + PH, stroke: '#bbb', 'stroke-dasharray': dash || 'none' });
      add(svg, 'text', { x: sx(l), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic' }, label);
    };
    tick(S.lt, sub('λ', 't'));
    tick(S.ls, sub('λ', 's'));
    S.nodes.slice(1).forEach((p, i) => tick(p.l, sub('λ', `t−${i + 1}`), '3 3'));
    add(svg, 'text', { x: sx(S.lm), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic' }, sub('λ', 'm'));

    // shading: the chosen solver's approximation against the exact curve over the step
    const ex = S.inStep;
    const approx = { ddim: () => S.et, deis: (l) => S.poly(l), dpm: () => S.em };
    {
      const top = ex.map(([l]) => [l, approx[shade](l)]), back = [...ex].reverse();
      add(svg, 'path', { d: line(top) + line(back).replace('M', 'L') + 'Z', fill: COL[shade], 'fill-opacity': 0.18, stroke: 'none' });
    }
    // exact curve
    add(svg, 'path', { d: line(S.ex), fill: 'none', stroke: COL.exact, 'stroke-width': 2.2 });
    // DDIM first and wider, so it shows as a blue rim where another approximation coincides
    // with it (DEIS at step 1); DPM-Solver-2 medium; DEIS thinnest, on top
    add(svg, 'path', { d: line([[S.lt, S.et], [S.ls, S.et]]), fill: 'none', stroke: COL.ddim, 'stroke-width': 4.5 });
    add(svg, 'path', { d: line([[S.lt, S.em], [S.ls, S.em]]), fill: 'none', stroke: COL.dpm, 'stroke-width': 3 });
    // DEIS polynomial: dashed over its fit (left of lambda_t), solid over the step
    if (S.nodes.length > 1) add(svg, 'path', { d: line(linspace(S.lLeft, S.lt, 40).map((l) => [l, S.poly(l)])), fill: 'none', stroke: COL.deis, 'stroke-width': 1.8, 'stroke-dasharray': '5 4' });
    add(svg, 'path', { d: line(linspace(S.lt, S.ls, 60).map((l) => [l, S.poly(l)])), fill: 'none', stroke: COL.deis, 'stroke-width': 1.8 });
    // evaluations: DEIS nodes (the first one is also DDIM's), DPM midpoint
    const dot = (l, v, c) => add(svg, 'circle', { cx: sx(l), cy: sy(v), r: 4.5, fill: c, stroke: '#fff', 'stroke-width': 1.2 });
    S.nodes.slice(1).forEach((p) => dot(p.l, p.e, COL.deis));
    dot(S.lt, S.et, COL.ddim);
    dot(S.lm, S.em, COL.dpm);

    // ---- lower panel: where each lands
    const errs = NAMES.map(([key]) => S.xs[key] - S.xsExact);
    const half = Math.max(0.01, 1.25 * Math.max(...errs.map(Math.abs)));
    const NL = 92, NR = 76, QW = W - NL - NR - RIGHT;
    const qx = (x) => NL + (x - (S.xsExact - half)) / (2 * half) * QW;
    add(svg, 'text', { x: LEFT, y: LTOP - 16, fill: '#444', 'font-size': 13 }, `Where each lands: ${sub('x', 's')}, against the exact ${sub('x', 's')} (black)`);
    NAMES.forEach(([key, name], i) => {
      const y = LTOP + i * LANE + LANE / 2;
      add(svg, 'line', { x1: qx(S.xsExact - half), y1: y, x2: qx(S.xsExact + half), y2: y, stroke: '#e3e3e3' });
      add(svg, 'text', { x: NL - 10, y: y + 4, 'text-anchor': 'end', fill: '#444' }, name);
      add(svg, 'line', { x1: qx(S.xs[key]), y1: y, x2: qx(S.xsExact), y2: y, stroke: COL[key], 'stroke-width': 2, 'stroke-opacity': 0.5 });
      add(svg, 'circle', { cx: qx(S.xs[key]), cy: y, r: 5, fill: COL[key], stroke: '#fff', 'stroke-width': 1.2 });
      add(svg, 'text', { x: W - RIGHT, y: y + 4, 'text-anchor': 'end', fill: '#444', 'font-family': 'monospace' }, fmtS(errs[i]));
    });
    const yb = LTOP + 3 * LANE;
    add(svg, 'line', { x1: qx(S.xsExact), y1: LTOP - 2, x2: qx(S.xsExact), y2: yb + 2, stroke: COL.exact, 'stroke-width': 2 });
    add(svg, 'line', { x1: qx(S.xsExact - half), y1: yb + 2, x2: qx(S.xsExact + half), y2: yb + 2, stroke: '#ccc' });
    const dec = half < 0.05 ? 3 : 2;
    for (const v of [S.xsExact - half, S.xsExact, S.xsExact + half]) {
      add(svg, 'text', { x: qx(v), y: yb + 17, 'text-anchor': 'middle', fill: '#777' }, fmt(v, dec));
    }
    add(svg, 'text', { x: W - RIGHT, y: LTOP - 16, 'text-anchor': 'end', fill: '#444' }, 'error');
  }

  function update() {
    S = compute();
    $('demo6-readout').textContent = `step ${k} of ${N} · λ ${fmt(S.lt)} → ${fmt(S.ls)} · h = ${S.h.toFixed(2)} · t ${S.t.toFixed(3)} → ${S.s.toFixed(3)}`;
    draw();
  }

  // ---------------------------------------------------------------- controls
  const xs = $('demo6-x'), ns = $('demo6-n'), ks = $('demo6-k');
  const showVals = () => {
    $('demo6-xval').textContent = x1.toFixed(2);
    $('demo6-nval').textContent = N;
    $('demo6-kval').textContent = `${k}/${N}`;
  };
  xs.addEventListener('input', () => { x1 = +xs.value; showVals(); update(); });
  ns.addEventListener('input', () => {
    // keep the same place along the trajectory (the step's middle, as a fraction of the grid,
    // which is uniform in lambda); the first and the last step stay first and last
    const f = (k - 0.5) / N, first = k === 1, last = k === N;
    N = STEPS[+ns.value];
    k = first ? 1 : last ? N : Math.min(N, Math.max(1, Math.round(f * N + 0.5)));
    ks.max = N; ks.value = k;
    showVals(); update();
  });
  ks.addEventListener('input', () => { k = +ks.value; showVals(); update(); });
  x1 = +xs.value; ks.max = N; k = Math.min(N, +ks.value);
  showVals();
  S = compute();
  update();
  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
})();
