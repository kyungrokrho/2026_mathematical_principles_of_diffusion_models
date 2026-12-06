// demo6.js (section 5): static figures in the coordinates y = x / alpha_t and rho = sigma_t / alpha_t,
// where the probability-flow ODE reads dy/drho = epshat. All values come from the exact model and the
// solver formulas of solvers.js. Plain SVG; classic script, needs core.js, solvers.js and setup.js.
//   Fig. 14 (#sec5-rho): rho_t against t, with the points of logSnrGrid(10) (svgPlot of setup.js).
//   Fig. 15 (#sec5-ddim): one DDIM step, x1 = -1, rho 1.6 -> 0.5: exact path, tangent step, the tangent
//     dashed on to rho = 0 (x0hat), exact point, bracket.
//   Fig. 16 (#sec5-deis, two panels): one DEIS-3 step, x1 = 1.5, step 3 of logSnrGrid(8). Left: epshat
//     along the exact path against lambda, the three anchors (current and two earlier grid points, on
//     the exact path), the step as a band, DDIM's constant and DEIS's parabola. Right: the step in the
//     (rho, y) plane, DDIM faint, DEIS green, exact point.
//   Fig. 17 (#sec5-why, two panels): epshat along the exact path from x1 = -1 against rho (left) and
//     lambda (right), with the points of logSnrGrid(10).
//   Fig. 18 (#sec5-dpm): one DPM-Solver-2 step, x1 = -1, step 3 of logSnrGrid(10): DDIM half step to
//     the trial point u (ring), the slope there as a tick, the full step with that slope, DDIM faint.
// The exact path keeps the quantile of its start: x_t = F_t^{-1}(F_1(x1)) (core.js).
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const tOfRho = (r) => svTOfLambda(-Math.log(r));
  const GRAY = '#9a9a9a', DARK = '#222';
  const COL = { ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const R1 = rho(1), RMIN = rho(T_MIN), L1 = svLambda(1), LMIN = svLambda(T_MIN);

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
  const fmt = (v, d) => (v < 0 && Math.abs(v).toFixed(d) != 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const pathD = (pts, sx, sy) => pts.map(([a, b], i) => (i ? 'L' : 'M') + sx(a).toFixed(1) + ',' + sy(b).toFixed(1)).join('');
  const onResize = (el, draw) => {
    let lastW = 0;
    new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
  };
  const exactAt = (x1) => { const u = model.cdf(x1, 1); return (t) => model.quantile(u, t); };
  const markers = (svg) => {
    const defs = add(svg, 'defs', {});
    for (const k in COL) {
      const m = add(defs, 'marker', { id: `s5-arrow-${k}-${svg.dataset.id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, markerUnits: 'userSpaceOnUse', orient: 'auto' });
      add(m, 'path', { d: 'M0,1 L10,5 L0,9 Z', fill: COL[k] });
    }
    return (k) => `url(#s5-arrow-${k}-${svg.dataset.id})`;
  };
  let svgCount = 0;

  // A plot frame: data ranges xr = [left value, right value] (may decrease), yr = [bottom, top].
  function frame(el, { H, m, xr, yr, xticks, yticks, xlabel, ylabel, ends = true, ydec = 1 }) {
    const W = Math.max(el.clientWidth, 200);
    const svg = add(el, 'svg', { width: W, height: H, style: 'display: block; font: 12px sans-serif;' });
    svg.dataset.id = String(++svgCount);
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const sx = (v) => m.l + (v - xr[0]) / (xr[1] - xr[0]) * pw, sy = (v) => m.t + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph;
    add(svg, 'line', { x1: m.l, y1: m.t + ph, x2: m.l + pw, y2: m.t + ph, stroke: '#ccc' });
    add(svg, 'line', { x1: m.l, y1: m.t, x2: m.l, y2: m.t + ph, stroke: '#ccc' });
    for (const [v, lab] of xticks) add(svg, 'text', { x: sx(v), y: m.t + ph + 15, 'text-anchor': 'middle', fill: '#777' }, lab);
    for (const v of yticks) add(svg, 'text', { x: m.l - 5, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, fmt(v, ydec));
    add(svg, 'text', { x: m.l + 2, y: m.t - 7, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, ylabel);
    if (ends) {
      add(svg, 'text', { x: m.l, y: m.t + ph + 31, fill: '#999' }, '← noise');
      add(svg, 'text', { x: m.l + pw, y: m.t + ph + 31, 'text-anchor': 'end', fill: '#999' }, 'data →');
    }
    add(svg, 'text', { x: m.l + pw / 2, y: m.t + ph + 31, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, xlabel);
    return { svg, sx, sy, W, pw, ph, m };
  }
  const ticksOf = (lo, hi, d) => { const out = []; for (let v = Math.ceil(lo / d - 1e-9) * d; v <= hi + 1e-9; v += d) out.push(+v.toFixed(6)); return out; };
  const range = (vals, pad) => { const a = Math.min(...vals), b = Math.max(...vals), p = pad * (b - a); return [a - p, b + p]; };

  // one step's ingredients for a start x1 between grid times t and s
  function stepData(x1, t, s) {
    const xa = exactAt(x1), x = xa(t), lt = svLambda(t), ls = svLambda(s), hl = ls - lt, at = al(t), as = al(s);
    const e0 = eps(x, t), m = svTOfLambda(lt + hl / 2);
    const u = (al(m) / at) * x - sg(m) * Math.expm1(hl / 2) * e0, eu = eps(u, m);
    return {
      xa, x, lt, ls, hl, rt: rho(t), rs: rho(s), yt: x / at, e0, exact: xa(s) / as,
      ddim: ddimStep(x, t, s) / as,
      dpm: ((as / at) * x - sg(s) * Math.expm1(hl) * eu) / as,
      trial: { r: rho(m), y: u / al(m), e: eu },
    };
  }
  const pathRho = (xa, r0, r1, n = 200) => linspace(r0, r1, n).map((r) => { const t = r <= RMIN ? T_MIN : tOfRho(r); return [r, xa(t) / al(t)]; });

  // shared pieces of a (rho, y) step picture
  function stepFrame(el, H, rmax, ys, ylab = 'y') {
    const [y0, y1] = range(ys, 0.1);
    const d = (y1 - y0) > 1.6 ? 0.5 : 0.25;
    return frame(el, { H, m: { l: 42, r: 92, t: 22, b: 40 }, xr: [rmax, 0], yr: [y0, y1], xticks: ticksOf(0, rmax, 0.5).map((v) => [v, String(v)]), yticks: ticksOf(y0, y1, d), xlabel: 'ρ', ylabel: ylab, ydec: d < 0.5 ? 2 : 1 });
  }
  function guides(f, pairs) {
    for (const [r, lab] of pairs) {
      add(f.svg, 'line', { x1: f.sx(r), y1: f.m.t, x2: f.sx(r), y2: f.m.t + f.ph, stroke: '#ddd', 'stroke-dasharray': '3 3' });
      add(f.svg, 'text', { x: f.sx(r), y: f.m.t + f.ph - 6, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic', ...halo }, lab);
    }
  }
  const dot = (f, r, y, fill, rad = 4.5) => add(f.svg, 'circle', { cx: f.sx(r), cy: f.sy(y), r: rad, fill, stroke: '#fff', 'stroke-width': 1.2 });
  const label = (f, x, y, text, fill, anchor = 'start') => add(f.svg, 'text', { x, y, 'text-anchor': anchor, fill, ...halo }, text);
  function bracket(f, r, ya, yb, twoLine) {
    const xb = f.sx(r) + 9, A = f.sy(ya), B = f.sy(yb);
    add(f.svg, 'path', { d: `M${xb - 4},${A} L${xb},${A} L${xb},${B} L${xb - 4},${B}`, fill: 'none', stroke: '#444', 'stroke-width': 1.2 });
    const lx = xb + 5, ly = Math.max(A, B) + 14;
    if (!twoLine && f.W - lx > 122) label(f, lx, ly, 'discretization error', '#444');
    else { label(f, lx, ly, 'discretization', '#444'); label(f, lx, ly + 14, 'error', '#444'); }
  }

  // ---------------------------------------------------------------- Fig. 14
  if (document.getElementById('sec5-rho')) {
    svgPlot('sec5-rho', [0, 1], [0, 14], [0, 0.5, 1], [0, 4, 8, 12], 't', sub('ρ', 't'), ({ sx, sy, add: a, curve }) => {
      curve(rho, linspace(0, 1, 300), { stroke: '#333' });
      for (const t of logSnrGrid(10)) a('circle', { cx: sx(t), cy: sy(rho(t)), r: 3.5, fill: '#fff', stroke: '#333', 'stroke-width': 1.5 });
      a('text', { x: sx(1) - 10, y: sy(R1) + 4, 'text-anchor': 'end', fill: '#444' }, `${sub('ρ', '1')} ≈ ${R1.toFixed(1)}`);
    });
  }

  // ---------------------------------------------------------------- Fig. 15 (DDIM)
  const ddEl = document.getElementById('sec5-ddim');
  if (ddEl) {
    const X1 = -1, RT = 1.6, RS = 0.5, RMAX = 2;
    const q = stepData(X1, tOfRho(RT), tOfRho(RS)), x0hat = q.yt - RT * q.e0;
    const path = pathRho(q.xa, RMAX, RMIN);
    onResize(ddEl, () => {
      ddEl.replaceChildren();
      const f = stepFrame(ddEl, 330, RMAX, [...path.map((p) => p[1]), x0hat]);
      const arrow = markers(f.svg);
      guides(f, [[RT, sub('ρ', 't')], [RS, sub('ρ', 's')]]);
      add(f.svg, 'path', { d: pathD(path, f.sx, f.sy), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      add(f.svg, 'line', { x1: f.sx(RS), y1: f.sy(q.ddim), x2: f.sx(0), y2: f.sy(x0hat), stroke: COL.ddim, 'stroke-width': 1, 'stroke-dasharray': '4 3' });
      add(f.svg, 'line', { x1: f.sx(0) - 6, y1: f.sy(x0hat), x2: f.sx(0) + 6, y2: f.sy(x0hat), stroke: COL.ddim, 'stroke-width': 2 });
      add(f.svg, 'text', { x: f.sx(0) + 9, y: f.sy(x0hat) + 4, fill: COL.ddim, 'font-style': 'italic' }, sub(hat('x'), '0'));
      add(f.svg, 'line', { x1: f.sx(RT), y1: f.sy(q.yt), x2: f.sx(RS), y2: f.sy(q.ddim), stroke: COL.ddim, 'stroke-width': 2.2, 'marker-end': arrow('ddim') });
      dot(f, RT, q.yt, DARK, 5);
      label(f, f.sx(RT) - 10, f.sy(q.yt) - 10, sub('y', 't'), DARK, 'end').setAttribute('font-style', 'italic');
      dot(f, RS, q.ddim, COL.ddim, 4);
      dot(f, RS, q.exact, DARK);
      label(f, f.sx(RS) - 8, f.sy(q.ddim) - 9, 'DDIM', COL.ddim, 'end');
      label(f, f.sx(RS) - 8, f.sy(q.exact) + 17, 'exact', DARK, 'end');
      bracket(f, RS, q.ddim, q.exact);
    });
  }

  // ---------------------------------------------------------------- Fig. 16 (DEIS)
  const deEl = document.getElementById('sec5-deis');
  if (deEl) {
    const X1 = 1.5, G = logSnrGrid(8), K = 2, t = G[K], s = G[K + 1];
    const q = stepData(X1, t, s);
    const nodes = [0, 1, 2].map((j) => { const tt = G[K - j]; return { l: svLambda(tt), e: eps(q.xa(tt), tt), r: rho(tt), y: q.xa(tt) / al(tt) }; });
    const w = deisWeights(nodes.map((p) => p.l - q.lt), q.hl), at = al(t), as = al(s);
    const deis = ((as / at) * q.x - as * Math.exp(-q.lt) * nodes.reduce((acc, p, i) => acc + w[i] * p.e, 0)) / as;
    const P = (l) => nodes.reduce((acc, p, j) => acc + p.e * nodes.reduce((pr, o, k) => (k === j ? pr : pr * (l - o.l) / (p.l - o.l)), 1), 0);
    const LX = [L1 - 0.2, q.ls + 0.9];
    const curve = linspace(LX[0], LX[1], 200).map((l) => { const tt = svTOfLambda(l); return [l, eps(q.xa(tt), tt)]; });
    const RMAX = 2.5, path = pathRho(q.xa, RMAX, RMIN);
    const left = document.createElement('div'), right = document.createElement('div');
    deEl.append(left, right);
    const draw = () => {
      left.replaceChildren(); right.replaceChildren();
      // left: the slope
      const par = linspace(nodes[2].l, q.ls, 80).map((l) => [l, P(l)]);
      const ys = [...curve.map((p) => p[1]), ...par.map((p) => p[1])];
      const [y0, y1] = range(ys, 0.08);
      const f = frame(left, { H: 300, m: { l: 38, r: 12, t: 34, b: 40 }, xr: LX, yr: [y0, y1], xticks: ticksOf(-2, LX[1], 1).map((v) => [v, fmt(v, 0)]), yticks: ticksOf(y0, y1, 0.5), xlabel: 'λ', ylabel: hat('ε') });
      add(f.svg, 'text', { x: f.m.l + f.pw / 2, y: 14, 'text-anchor': 'middle', fill: '#444', 'font-weight': 'bold' }, 'the slope');
      add(f.svg, 'rect', { x: f.sx(q.lt), y: f.m.t, width: f.sx(q.ls) - f.sx(q.lt), height: f.ph, fill: '#eee' });
      add(f.svg, 'path', { d: pathD(curve, f.sx, f.sy), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      add(f.svg, 'line', { x1: f.sx(q.lt), y1: f.sy(q.e0), x2: f.sx(q.ls), y2: f.sy(q.e0), stroke: COL.ddim, 'stroke-width': 1.8, 'stroke-dasharray': '5 4' });
      add(f.svg, 'path', { d: pathD(par, f.sx, f.sy), fill: 'none', stroke: COL.deis, 'stroke-width': 2.2 });
      for (const p of nodes) add(f.svg, 'circle', { cx: f.sx(p.l), cy: f.sy(p.e), r: 4.5, fill: COL.deis, stroke: '#fff', 'stroke-width': 1.2 });
      label(f, f.sx(q.lt) + 6, f.sy(q.e0) - 8, 'DDIM, constant', COL.ddim);
      const yp = f.sy(P(q.ls));
      label(f, f.sx(q.lt) - 6, yp + 4, 'DEIS, parabola', COL.deis, 'end');
      label(f, f.sx(q.lt) - 6, yp + 18, 'through the last three', COL.deis, 'end');
      // right: the step
      const g = stepFrame(right, 300, RMAX, [...path.map((p) => p[1]), q.ddim, deis]);
      add(g.svg, 'text', { x: g.m.l + g.pw / 2, y: 14, 'text-anchor': 'middle', fill: '#444', 'font-weight': 'bold' }, 'the step');
      const arrow = markers(g.svg);
      guides(g, [[q.rt, sub('ρ', 't')], [q.rs, sub('ρ', 's')]]);
      add(g.svg, 'path', { d: pathD(path, g.sx, g.sy), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      add(g.svg, 'line', { x1: g.sx(q.rt), y1: g.sy(q.yt), x2: g.sx(q.rs), y2: g.sy(q.ddim), stroke: COL.ddim, 'stroke-width': 1.6, 'stroke-opacity': 0.45 });
      dot(g, q.rs, q.ddim, COL.ddim, 3.5).setAttribute('fill-opacity', 0.5);
      add(g.svg, 'line', { x1: g.sx(q.rt), y1: g.sy(q.yt), x2: g.sx(q.rs), y2: g.sy(deis), stroke: COL.deis, 'stroke-width': 2.2, 'marker-end': arrow('deis') });
      dot(g, q.rt, q.yt, DARK, 5);
      dot(g, q.rs, deis, COL.deis, 4);
      dot(g, q.rs, q.exact, DARK);
      label(g, g.sx(q.rs) + 8, g.sy(q.ddim) + 4, 'DDIM', COL.ddim).setAttribute('fill-opacity', 0.7);
      label(g, g.sx(q.rs) + 8, Math.max(g.sy(deis), g.sy(q.exact)) + 16, 'DEIS', COL.deis);
      label(g, g.sx(q.rs) + 8, Math.min(g.sy(deis), g.sy(q.exact)) - 6, 'exact', DARK);
      label(g, g.sx(q.rt) - 10, g.sy(q.yt) - 10, sub('y', 't'), DARK, 'end').setAttribute('font-style', 'italic');
    };
    onResize(deEl, draw);
  }

  // ---------------------------------------------------------------- Fig. 17 (why lambda)
  const X1_DPM = -1;   // the start of Figs. 17 and 18: its epshat against lambda is a smooth S
  const whyEl = document.getElementById('sec5-why');
  if (whyEl) {
    const xa = exactAt(X1_DPM), GR = logSnrGrid(10);
    const ls = linspace(L1, LMIN, 400), pts = ls.map((l) => { const t = svTOfLambda(l); return { l, r: Math.exp(-l), e: eps(xa(t), t) }; });
    const gp = GR.map((t) => ({ l: svLambda(t), r: rho(t), e: eps(xa(t), t) }));
    const [y0, y1] = range(pts.map((p) => p.e), 0.08);
    const left = document.createElement('div'), right = document.createElement('div');
    whyEl.append(left, right);
    const panel = (el, key, xr, xticks, xlabel, title) => {
      const f = frame(el, { H: 260, m: { l: 38, r: 14, t: 34, b: 40 }, xr, yr: [y0, y1], xticks, yticks: ticksOf(y0, y1, 1), xlabel, ylabel: hat('ε'), ydec: 0 });
      add(f.svg, 'text', { x: f.m.l + f.pw / 2, y: 14, 'text-anchor': 'middle', fill: '#444', 'font-weight': 'bold' }, title);
      add(f.svg, 'path', { d: pathD(pts.map((p) => [p[key], p.e]), f.sx, f.sy), fill: 'none', stroke: DARK, 'stroke-width': 2 });
      for (const p of gp) add(f.svg, 'circle', { cx: f.sx(p[key]), cy: f.sy(p.e), r: 3.2, fill: '#fff', stroke: DARK, 'stroke-width': 1.4 });
    };
    onResize(whyEl, () => {
      left.replaceChildren(); right.replaceChildren();
      panel(left, 'r', [R1, 0], [12, 8, 4, 0].map((v) => [v, String(v)]), 'ρ', 'against ρ');
      panel(right, 'l', [L1, LMIN], [-2, 0, 2, 4].map((v) => [v, fmt(v, 0)]), 'λ', 'against λ');
    });
  }

  // ---------------------------------------------------------------- Fig. 18 (DPM-Solver-2)
  const dpEl = document.getElementById('sec5-dpm');
  if (dpEl) {
    const G = logSnrGrid(10), K = 2, q = stepData(X1_DPM, G[K], G[K + 1]);
    const RMAX = 3.2, path = pathRho(q.xa, RMAX, RMIN);
    onResize(dpEl, () => {
      dpEl.replaceChildren();
      const f = stepFrame(dpEl, 330, RMAX, [...path.map((p) => p[1]), q.ddim, q.dpm, q.trial.y]);
      const arrow = markers(f.svg);
      guides(f, [[q.rt, sub('ρ', 't')], [q.rs, sub('ρ', 's')]]);
      add(f.svg, 'path', { d: pathD(path, f.sx, f.sy), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      // DDIM, faint
      add(f.svg, 'line', { x1: f.sx(q.rt), y1: f.sy(q.yt), x2: f.sx(q.rs), y2: f.sy(q.ddim), stroke: COL.ddim, 'stroke-width': 1.6, 'stroke-opacity': 0.45 });
      dot(f, q.rs, q.ddim, COL.ddim, 3.5).setAttribute('fill-opacity', 0.5);
      // half step to the trial point, and the slope measured there
      add(f.svg, 'line', { x1: f.sx(q.rt), y1: f.sy(q.yt), x2: f.sx(q.trial.r), y2: f.sy(q.trial.y), stroke: COL.dpm, 'stroke-width': 1.2, 'stroke-dasharray': '3 3' });
      const dr = 0.12;
      add(f.svg, 'line', { x1: f.sx(q.trial.r + dr), y1: f.sy(q.trial.y + dr * q.trial.e), x2: f.sx(q.trial.r - dr), y2: f.sy(q.trial.y - dr * q.trial.e), stroke: COL.dpm, 'stroke-width': 2 });
      add(f.svg, 'circle', { cx: f.sx(q.trial.r), cy: f.sy(q.trial.y), r: 7, fill: 'none', stroke: COL.dpm, 'stroke-width': 1.6 });
      // the full step with that slope
      add(f.svg, 'line', { x1: f.sx(q.rt), y1: f.sy(q.yt), x2: f.sx(q.rs), y2: f.sy(q.dpm), stroke: COL.dpm, 'stroke-width': 2.2, 'marker-end': arrow('dpm') });
      dot(f, q.rt, q.yt, DARK, 5);
      dot(f, q.rs, q.dpm, COL.dpm, 4);
      dot(f, q.rs, q.exact, DARK);
      label(f, f.sx(q.rt) - 10, f.sy(q.yt) - 10, sub('y', 't'), DARK, 'end').setAttribute('font-style', 'italic');
      label(f, f.sx(q.trial.r) - 10, f.sy(q.trial.y) - 10, 'trial point', COL.dpm, 'end');
      const up = q.ddim > q.dpm;
      label(f, f.sx(q.rs) - 8, f.sy(q.ddim) + (up ? -6 : 14), 'DDIM', COL.ddim, 'end').setAttribute('fill-opacity', 0.7);
      label(f, f.sx(q.rs) + 8, Math.max(f.sy(q.dpm), f.sy(q.exact)) + 23, 'DPM-Solver-2', COL.dpm);
      label(f, f.sx(q.rs) + 8, f.sy(q.exact) + 7, 'exact', DARK);
    });
  }
})();
