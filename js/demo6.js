// demo6.js (section 5): static figures. All values come from the exact model and the solver
// formulas of solvers.js. Plain SVG; classic script, needs core.js, solvers.js and setup.js.
//   Fig. 14 (#sec5-rho): rho_t against t (noise on the left), with the points of logSnrGrid(10)
//     (svgPlot of setup.js).
//   Figs. 15-17 (#sec5-ddim, #sec5-deis, #sec5-dpm): one step of DDIM, DEIS (3 points) and
//     DPM-Solver-2 in the plane of t (noise left, data right) and x, in ONE common frame: the same
//     start x1, the same step from t = G[K] to s = G[K + 1] of tGrid(N) (uniform in t) and the same axis
//     ranges. Each shows the exact path (gray), x_t, the exact point at s, the solver's curve with
//     an arrow to its x_s, rings where it uses the network output and a bracket for the error.
//     Each solver's curve is x(tau) = alpha_tau * (y_t + integral of its guess of epshat over rho
//     from rho_t to rho_tau), so it ends exactly at the solver's own update.
//     DEIS fits its polynomial in t through the values at the two earlier grid times, taken on the
//     exact path here (in a real run they come from its own earlier steps); the trial point of
//     DPM-Solver-2 is at the lambda-midpoint of the same step, reached by a DDIM half step.
// The exact path keeps the quantile of its start: x_t = F_t^{-1}(F_1(x1)) (core.js).
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const GRAY = '#9a9a9a', DARK = '#222';
  const COL = { ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const R1 = rho(1);

  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const hat = (a) => `${a}&#770;`;
  const halo = { stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' };
  const pathD = (pts, sx, sy) => pts.map(([a, b], i) => (i ? 'L' : 'M') + sx(a).toFixed(1) + ',' + sy(b).toFixed(1)).join('');
  const onResize = (el, draw) => {
    let lastW = 0;
    new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
  };
  let svgCount = 0;

  // ---------------------------------------------------------------- Fig. 14
  if (document.getElementById('sec5-rho')) {
    // t runs from 1 (noise) on the left to 0 (data) on the right, like Figs. 15-17
    svgPlot('sec5-rho', [1, 0], [0, 14], [1, 0.5, 0], [0, 4, 8, 12], 't', sub('ρ', 't'), ({ sx, sy, add: a, curve }) => {
      curve(rho, linspace(0, 1, 300), { stroke: '#333' });
      for (const t of logSnrGrid(10)) a('circle', { cx: sx(t), cy: sy(rho(t)), r: 3.5, fill: '#fff', stroke: '#333', 'stroke-width': 1.5 });
      a('text', { x: sx(1) + 10, y: sy(R1) + 4, fill: '#444' }, `${sub('ρ', '1')} ≈ ${R1.toFixed(1)}`);
      // the noise / data hints under the axis (the plot helper's svg is made a little taller for them)
      const hint = a('text', { x: sx(1), y: sy(0) + 31, fill: '#999' }, '← noise');
      a('text', { x: sx(0), y: sy(0) + 31, 'text-anchor': 'end', fill: '#999' }, 'data →');
      hint.ownerSVGElement.setAttribute('height', sy(0) + 38);
    });
  }

  // ---------------------------------------------------------------- the common step (Figs. 15-17)
  const X1 = 0.25, N = 6, K = 4;
  const G = tGrid(N), T = G[K], S = G[K + 1];
  const u1 = model.cdf(X1, 1), xa = (t) => model.quantile(u1, t);
  const xt = xa(T), yt = xt / al(T), rt = rho(T), lt = svLambda(T), ls = svLambda(S), hl = ls - lt;
  const exact = xa(S);
  // tau samples inside the step, uniform in lambda
  const taus = (l0, l1, n = 80) => linspace(l0, l1, n).map((l) => svTOfLambda(l));
  const curveOf = (ys) => ys.map(([t, y]) => [t, al(t) * y]);

  // DDIM: epshat frozen at its start value; x(tau) = alpha_tau x0hat + sigma_tau e0
  const e0 = eps(xt, T), x0hat = (xt - sg(T) * e0) / al(T);
  const ddimX = (t) => al(t) * x0hat + sg(t) * e0;
  // DEIS: Lagrange polynomial in t through the current and two earlier grid points
  const nodes = [K, K - 1, K - 2].map((k) => ({ t: G[k], x: xa(G[k]), e: eps(xa(G[k]), G[k]) }));
  const P = (tau) => nodes.reduce((acc, p, j) => acc + p.e * nodes.reduce((f, q, k) => (k === j ? f : f * (tau - q.t) / (p.t - q.t)), 1), 0);
  // y(tau) = y_t + integral_t^tau P(tau') rho'(tau') dtau', trapezoid on a fine grid
  const deisCurve = (() => {
    const n = 400, ts = linspace(T, S, n + 1), out = [[T, yt]];
    let y = yt;
    for (let i = 1; i <= n; i++) {
      const a = ts[i - 1], b = ts[i];
      y += 0.5 * (b - a) * (P(a) * svDRho(a) + P(b) * svDRho(b));
      if (i % 5 === 0) out.push([b, y]);
    }
    return curveOf(out);
  })();
  const deisEnd = deisUpdate(xt, T, S, nodes, 't');
  // DPM-Solver-2: DDIM half step in lambda to the trial point u at m, then epshat(u, m) for the whole step
  const M = svTOfLambda(lt + hl / 2), U = ddimX(M), eu = eps(U, M);
  const dpmX = (t) => al(t) * (yt + (rho(t) - rt) * eu);
  const dpmEnd = (al(S) / al(T)) * xt - sg(S) * Math.expm1(hl) * eu;
  const ddimEnd = ddimStep(xt, T, S);

  // the exact path over the whole frame, and the common y range
  const TT = linspace(1, T_MIN, 300);
  const path = TT.map((t) => [t, xa(t)]);
  const ddimTail = taus(ls, svLambda(T_MIN), 120).map((t) => [t, ddimX(t)]);
  // the common y range: the path from a little before DEIS's first reused point on (the path further
  // left is clipped at the frame), the solvers' curves, x0hat
  const allY = [...path.filter((p) => p[0] <= G[K - 2] + 0.04).map((p) => p[1]), ...ddimTail.map((p) => p[1]), ...deisCurve.map((p) => p[1]), ddimEnd, deisEnd, dpmEnd, U, x0hat];
  const yLo = Math.min(...allY), yHi = Math.max(...allY), yPad = yHi - yLo;
  const YR = [yLo - 0.22 * yPad, yHi + 0.1 * yPad];   // room below for the labels under the step
  const ERR = { ddim: Math.abs(ddimEnd - exact), deis: Math.abs(deisEnd - exact), dpm: Math.abs(dpmEnd - exact) };
  window.sec5Step = { X1, N, K, t: T, s: S, exact, ddim: ddimEnd, deis: deisEnd, dpm: dpmEnd, err: ERR,
    deisCurveEnd: deisCurve[deisCurve.length - 1][1], m: M };

  function stepFigure(el, key, extras) {
    onResize(el, () => {
      el.replaceChildren();
      const H = 300, m = { l: 40, r: 64, t: 22, b: 40 };
      const W = Math.max(el.clientWidth, 200), pw = W - m.l - m.r, ph = H - m.t - m.b;
      const svg = add(el, 'svg', { width: W, height: H, style: 'display: block; font: 12px sans-serif;' });
      const id = ++svgCount;
      const sx = (t) => m.l + (1 - t) * pw, sy = (v) => m.t + ph - (v - YR[0]) / (YR[1] - YR[0]) * ph;
      const f = { svg, sx, sy };
      // axes
      add(svg, 'line', { x1: m.l, y1: m.t + ph, x2: m.l + pw, y2: m.t + ph, stroke: '#ccc' });
      add(svg, 'line', { x1: m.l, y1: m.t, x2: m.l, y2: m.t + ph, stroke: '#ccc' });
      for (const v of [1, 0.75, 0.5, 0.25, 0]) add(svg, 'text', { x: sx(v), y: m.t + ph + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
      for (let v = Math.ceil(YR[0] / 0.25) * 0.25; v <= YR[1]; v += 0.25) add(svg, 'text', { x: m.l - 5, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, v.toFixed(2));
      add(svg, 'text', { x: m.l + 2, y: m.t - 7, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'x');
      add(svg, 'text', { x: m.l, y: m.t + ph + 31, fill: '#999' }, '← noise');
      add(svg, 'text', { x: m.l + pw, y: m.t + ph + 31, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svg, 'text', { x: m.l + pw / 2, y: m.t + ph + 31, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 't');
      // guides at t and s
      for (const [tv, lab] of [[T, 't'], [S, 's']]) {
        add(svg, 'line', { x1: sx(tv), y1: m.t, x2: sx(tv), y2: m.t + ph, stroke: '#ddd', 'stroke-dasharray': '3 3' });
        add(svg, 'text', { x: sx(tv), y: m.t + 10, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic', ...halo }, lab);
      }
      // the exact path
      const clip = add(add(svg, 'defs', {}), 'clipPath', { id: `s5-clip-${id}` });
      add(clip, 'rect', { x: m.l, y: m.t - 4, width: pw, height: ph + 4 });
      add(svg, 'path', { d: pathD(path, sx, sy), fill: 'none', stroke: GRAY, 'stroke-width': 3, 'clip-path': `url(#s5-clip-${id})` });
      const defs = add(svg, 'defs', {});
      const mk = add(defs, 'marker', { id: `s5-arrow-${id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, markerUnits: 'userSpaceOnUse', orient: 'auto' });
      add(mk, 'path', { d: 'M0,1 L10,5 L0,9 Z', fill: COL[key] });
      f.arrow = `url(#s5-arrow-${id})`;
      f.ring = (t, x) => add(svg, 'circle', { cx: sx(t), cy: sy(x), r: 7, fill: 'none', stroke: COL[key], 'stroke-width': 1.8 });
      f.dot = (t, x, fill, r = 4.5) => add(svg, 'circle', { cx: sx(t), cy: sy(x), r, fill, stroke: '#fff', 'stroke-width': 1.2 });
      f.label = (x, y, text, fill, anchor = 'start', size) => add(svg, 'text', { x, y, 'text-anchor': anchor, fill, ...(size ? { 'font-size': size } : {}), ...halo }, text);
      f.line = (pts, attrs) => add(svg, 'path', { d: pathD(pts, sx, sy), fill: 'none', ...attrs });
      const end = { ddim: ddimEnd, deis: deisEnd, dpm: dpmEnd }[key];
      extras(f);   // the solver's curve, its rings and its labels
      // common markers on top: x_t, the exact point, the solver's x_s, the error bracket
      f.ring(T, xt);
      f.dot(T, xt, DARK, 5);
      f.label(sx(T) - 9, sy(xt) + 17, sub('x', 't'), DARK, 'end').setAttribute('font-style', 'italic');
      f.dot(S, exact, DARK, 5);
      f.dot(S, end, COL[key], 4.5);
      const xb = sx(S) + 10, A = sy(exact), B = sy(end);
      add(svg, 'path', { d: `M${xb - 4},${A} L${xb},${A} L${xb},${B} L${xb - 4},${B}`, fill: 'none', stroke: '#444', 'stroke-width': 1.2 });
      f.label(xb + 5, (A + B) / 2 + 4, 'error', '#444');
      if (A < B) f.label(sx(S) - 8, A - 9, 'exact', DARK, 'end');   // exact above the solver's point: label up-left
      else f.label(sx(S) + 8, A + 17, 'exact', DARK);
    });
    // the one-line readout under the figure
    const r = document.createElement('div');
    r.className = 's5-readout';
    r.innerHTML = `<span style="color:${COL[key]}; font-weight: bold;">${{ ddim: 'DDIM', deis: 'DEIS', dpm: 'DPM-Solver-2' }[key]}</span> error ${ERR[key].toFixed(3)}`;
    el.after(r);
  }

  const stepPts = (fx) => taus(lt, ls).map((t) => [t, fx(t)]);
  const ddEl = document.getElementById('sec5-ddim');
  if (ddEl) stepFigure(ddEl, 'ddim', (f) => {
    f.line(ddimTail, { stroke: COL.ddim, 'stroke-width': 1.4, 'stroke-dasharray': '4 4', 'stroke-opacity': 0.8 });
    f.line(stepPts(ddimX), { stroke: COL.ddim, 'stroke-width': 2.4, 'marker-end': f.arrow });
    const x0 = f.sx(T_MIN), y0 = f.sy(x0hat);
    add(f.svg, 'path', { d: `M${x0 - 5},${y0} L${x0 + 5},${y0}`, stroke: COL.ddim, 'stroke-width': 2 });
    f.label(x0, y0 + 20, `${hat('x')}<tspan baseline-shift="sub" font-size="9">0</tspan>`, COL.ddim, 'end').setAttribute('font-style', 'italic');
  });
  const deEl = document.getElementById('sec5-deis');
  if (deEl) stepFigure(deEl, 'deis', (f) => {
    f.line(deisCurve, { stroke: COL.deis, 'stroke-width': 2.4, 'marker-end': f.arrow });
    for (const p of nodes.slice(1)) { f.ring(p.t, p.x); f.dot(p.t, p.x, COL.deis, 3); }
    const p1 = nodes[1], p2 = nodes[2];
    f.label((f.sx(p1.t) + f.sx(p2.t)) / 2, Math.max(f.sy(p1.x), f.sy(p2.x)) + 22, 'reused', COL.deis, 'middle');
  });
  const dpEl = document.getElementById('sec5-dpm');
  if (dpEl) stepFigure(dpEl, 'dpm', (f) => {
    f.line(taus(lt, lt + hl / 2, 40).map((t) => [t, ddimX(t)]), { stroke: COL.dpm, 'stroke-width': 1.3, 'stroke-dasharray': '3 3' });
    f.line(stepPts(dpmX), { stroke: COL.dpm, 'stroke-width': 2.4, 'marker-end': f.arrow });
    f.ring(M, U);
    f.dot(M, U, COL.dpm, 3);
    f.label(f.sx(M), f.sy(U) + 22, 'trial point', COL.dpm, 'middle');
  });
})();
