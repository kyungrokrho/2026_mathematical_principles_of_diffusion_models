// demo6.js (section 5, Fig. 14): one solver step in the coordinates y = x / alpha_t and
// rho = sigma_t / alpha_t, where the probability-flow ODE reads dy/drho = epshat. Plain SVG; classic
// script, needs core.js and solvers.js (globals).
//   #sec5-step: the plane of rho (linear, noise left, data right) and y. Gray: the exact path from
//   x1 = X1. The step starts on it at rho_t = RT and ends at rho_s (slider). Buttons pick DDIM, DEIS,
//   DPM-Solver or All. Each solver draws a straight segment from y_t to its y_s, computed with its
//   own one-step update (the formulas of solvers.js, in lambda). Rings mark where the solver calls
//   the network: DDIM at the start; DEIS at the start and two earlier points on the exact path,
//   DL apart in lambda (in a real run they would come from its own earlier steps); DPM-Solver at the
//   start and its trial point u (a DDIM half step in lambda, so on the DDIM tangent). DDIM alone also
//   shows its tangent dashed on to rho = 0, where it meets x0hat. One solver: a bracket from its end to
//   the exact point at rho_s, labeled beside it. All: no brackets, a plain start dot (no rings there),
//   the three errors in the readout.
// The exact path keeps the quantile of its start: x_t = F_t^{-1}(F_1(x1)) (core.js).
(() => {
  const el = document.getElementById('sec5-step');
  if (!el) return;
  const NS = 'http://www.w3.org/2000/svg';
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const tOfRho = (r) => svTOfLambda(-Math.log(r));
  const X1 = -1, RT = 1.6, RZ = 2.8, DL = 0.25;   // start, step start, plotted rho range, DEIS spacing
  const HMIN = 0.05, HMAX = RT - 0.05;           // rho_s from 1.55 down to 0.05
  const GRAY = '#9a9a9a', DARK = '#222';
  const COL = { ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const NAME = { ddim: 'DDIM', deis: 'DEIS', dpm: 'DPM-Solver' };
  const KEYS = ['ddim', 'deis', 'dpm'];

  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const hat = (a) => `${a}&#770;`;
  const fmt = (v, d = 2) => (v < 0 && Math.abs(v).toFixed(d) != 0 ? '−' : '') + Math.abs(v).toFixed(d);

  // exact path, start point and the solvers' fixed inputs
  const U = model.cdf(X1, 1);
  const xAt = (t) => model.quantile(U, t);
  const path = linspace(RZ, rho(T_MIN), 240).map((r) => { const t = tOfRho(r); return { r, y: xAt(t) / al(t) }; });
  const tS = tOfRho(RT), xS = xAt(tS), yS = xS / al(tS), eS = eps(xS, tS), lt = svLambda(tS);
  const x0hat = yS - RT * eS;   // where the tangent meets rho = 0
  const deisNodes = [0, -DL, -2 * DL].map((d) => {
    const t = svTOfLambda(lt + d), x = xAt(t);
    return { d, r: rho(t), y: x / al(t), e: eps(x, t) };
  });

  // one step from (xS, tS) to rho_s with each solver; y values and the extra call points
  function step(rs) {
    const s = tOfRho(rs), ls = svLambda(s), hl = ls - lt, as = al(s), at = al(tS);
    const ddim = ddimStep(xS, tS, s) / as;
    const m = svTOfLambda(lt + hl / 2);
    const u = (al(m) / at) * xS - sg(m) * Math.expm1(hl / 2) * eS;
    const dpm = ((as / at) * xS - sg(s) * Math.expm1(hl) * eps(u, m)) / as;
    const w = deisWeights(deisNodes.map((p) => p.d), hl);
    const deis = ((as / at) * xS - as * Math.exp(-lt) * deisNodes.reduce((a, p, i) => a + w[i] * p.e, 0)) / as;
    return { rs, exact: xAt(s) / as, ys: { ddim, deis, dpm }, trial: { r: rho(m), y: u / al(m) } };
  }

  // fixed y range over all slider positions
  const ys = [...path.map((p) => p.y), x0hat];
  for (const rs of linspace(RT - HMAX, RT - HMIN, 40)) { const q = step(rs); ys.push(...Object.values(q.ys), q.trial.y); }
  const Y0 = Math.min(...ys) - 0.1, Y1 = Math.max(...ys) + 0.1;

  // controls
  const ctr = document.createElement('div');
  ctr.className = 'demo-controls';
  const btns = {};
  for (const k of [...KEYS, 'all']) {
    const b = document.createElement('button');
    b.innerHTML = k === 'all' ? 'All' : `<span style="display:inline-block;width:10px;height:10px;margin-right:6px;background:${COL[k]}"></span>${NAME[k]}`;
    b.addEventListener('click', () => { mode = k; draw(); });
    ctr.appendChild(b);
    btns[k] = b;
  }
  el.appendChild(ctr);
  const row = document.createElement('div');
  row.className = 'slider-row';
  row.innerHTML = `<span class="lbl">ρ<sub>s</sub></span><span class="end left">${(RT - HMIN).toFixed(2)}</span>` +
    `<input type="range" min="${HMIN}" max="${HMAX}" step="0.005" value="1.1"><span class="end">${(RT - HMAX).toFixed(2)}</span><span class="val"></span>`;
  el.appendChild(row);
  const slider = row.querySelector('input'), sval = row.querySelector('.val');
  const svg = add(el, 'svg', { style: 'display: block; font: 12px sans-serif;' });
  const readout = document.createElement('div');
  readout.className = 'fig-readout';
  el.appendChild(readout);
  let mode = 'ddim', h = 1.1;

  function draw() {
    const W = el.clientWidth;
    if (W < 200) return;
    const LEFT = 40, RIGHT = 90, TOP = 20, PH = 300, w = W - LEFT - RIGHT, H = TOP + PH + 42;
    svg.setAttribute('width', W); svg.setAttribute('height', H);
    svg.replaceChildren();
    const sx = (r) => LEFT + (RZ - r) / RZ * w, sy = (v) => TOP + PH - (v - Y0) / (Y1 - Y0) * PH;
    const defs = add(svg, 'defs', {});
    for (const k of KEYS) {
      const m = add(defs, 'marker', { id: 'step-arrow-' + k, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, markerUnits: 'userSpaceOnUse', orient: 'auto' });
      add(m, 'path', { d: 'M0,1 L10,5 L0,9 Z', fill: COL[k] });
    }
    const halo = { stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' };
    // axes
    add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + w, y2: TOP + PH, stroke: '#ccc' });
    add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
    add(svg, 'line', { x1: sx(0), y1: TOP, x2: sx(0), y2: TOP + PH, stroke: '#bbb' });
    for (let v = Math.ceil(Y0 * 2) / 2; v <= Y1 + 1e-9; v += 0.5) add(svg, 'text', { x: LEFT - 5, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, fmt(v, 1));
    for (const v of [2.5, 2, 1.5, 1, 0.5, 0].filter((v) => w > 300 || v % 1 === 0)) add(svg, 'text', { x: sx(v), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
    add(svg, 'text', { x: LEFT + 2, y: TOP - 6, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'y');
    add(svg, 'text', { x: LEFT, y: TOP + PH + 32, fill: '#999' }, '← noise');
    add(svg, 'text', { x: LEFT + w, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#999' }, 'data →');
    add(svg, 'text', { x: LEFT + w / 2, y: TOP + PH + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ');
    const q = step(RT - h), rs = q.rs;
    for (const [r, lab] of [[RT, sub('ρ', 't')], [rs, sub('ρ', 's')]]) {
      add(svg, 'line', { x1: sx(r), y1: TOP, x2: sx(r), y2: TOP + PH, stroke: '#ccc', 'stroke-dasharray': '3 3' });
      add(svg, 'text', { x: sx(r), y: TOP + PH - 6, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic', ...halo }, lab);
    }
    // exact path
    add(svg, 'path', { d: path.map((p, i) => (i ? 'L' : 'M') + sx(p.r).toFixed(1) + ',' + sy(p.y).toFixed(1)).join(''), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
    const shown = mode === 'all' ? KEYS : [mode];
    // extra network calls: DEIS earlier points, DPM-Solver trial point (with its DDIM half step)
    const ring = (r, y, k, rad = 7) => add(svg, 'circle', { cx: sx(r), cy: sy(y), r: rad, fill: 'none', stroke: COL[k], 'stroke-width': 1.6 });
    if (shown.includes('deis')) deisNodes.slice(1).forEach((p) => { ring(p.r, p.y, 'deis'); add(svg, 'circle', { cx: sx(p.r), cy: sy(p.y), r: 2.5, fill: COL.deis }); });
    if (shown.includes('dpm')) {
      add(svg, 'line', { x1: sx(RT), y1: sy(yS), x2: sx(q.trial.r), y2: sy(q.trial.y), stroke: COL.dpm, 'stroke-width': 1, 'stroke-dasharray': '3 3' });
      ring(q.trial.r, q.trial.y, 'dpm'); add(svg, 'circle', { cx: sx(q.trial.r), cy: sy(q.trial.y), r: 2.5, fill: COL.dpm });
    }
    // DDIM alone: tangent dashed on to rho = 0, x0hat
    if (mode === 'ddim') {
      add(svg, 'line', { x1: sx(rs), y1: sy(q.ys.ddim), x2: sx(0), y2: sy(x0hat), stroke: COL.ddim, 'stroke-width': 1, 'stroke-dasharray': '4 3' });
      add(svg, 'line', { x1: sx(0) - 6, y1: sy(x0hat), x2: sx(0) + 6, y2: sy(x0hat), stroke: COL.ddim, 'stroke-width': 2 });
      add(svg, 'text', { x: sx(0) + 9, y: sy(x0hat) + 4, fill: COL.ddim, 'font-style': 'italic' }, sub(hat('x'), '0'));
    }
    // the steps
    for (const k of shown) add(svg, 'line', { x1: sx(RT), y1: sy(yS), x2: sx(rs), y2: sy(q.ys[k]), stroke: COL[k], 'stroke-width': 2.2, 'marker-end': `url(#step-arrow-${k})` });
    // start with the rings of the start call
    add(svg, 'circle', { cx: sx(RT), cy: sy(yS), r: 5, fill: DARK, stroke: '#fff', 'stroke-width': 1.2 });
    if (mode !== 'all') ring(RT, yS, mode, 8);   // All: the plain start dot only
    add(svg, 'text', { x: sx(RT) - 16, y: sy(yS) - 14, 'text-anchor': 'end', fill: DARK, 'font-style': 'italic', ...halo }, sub('y', 't'));
    // end points
    for (const k of shown) add(svg, 'circle', { cx: sx(rs), cy: sy(q.ys[k]), r: 4, fill: COL[k] });
    add(svg, 'circle', { cx: sx(rs), cy: sy(q.exact), r: 4.5, fill: DARK, stroke: '#fff', 'stroke-width': 1.2 });
    if (mode === 'all') {
      add(svg, 'text', { x: sx(rs) + 8, y: sy(q.exact) + 4, fill: DARK, ...halo }, 'exact');
      const errs = KEYS.map((k) => `${Math.abs(q.ys[k] - q.exact).toFixed(3)} for ${NAME[k]}`);
      readout.innerHTML = `Step size h = ${h.toFixed(2)}. Errors are ${errs[0]}, ${errs[1]} and ${errs[2]}.`.replace('DPM-Solver', 'DPM&#8209;Solver');
    } else {
      const k = mode, yk = q.ys[k], below = yk < q.exact;   // the solver's point below the exact one
      const ya = sy(yk), yb = sy(q.exact);
      // name labels only when the step is long enough to keep them clear of y_t and the rings
      const gap = Math.abs(ya - yb) > 5, roomy = sx(rs) - sx(RT) > 70, xb = sx(rs) + 9;
      if (gap && roomy) {
        add(svg, 'text', { x: sx(rs) - 8, y: ya + (below ? (k === 'dpm' ? 38 : 30) : -9), 'text-anchor': 'end', fill: COL[k], ...halo }, NAME[k]);
        // "exact": above left of its point when that is the upper one, unless the DPM-Solver trial
        // ring sits there (long steps); then right of the bracket's top end
        const ex = sx(rs) - 8, ey = yb - 9, tx = sx(q.trial.r), ty = sy(q.trial.y);
        const hit = k === 'dpm' && below && tx > ex - 50 && tx < ex + 10 && ty > ey - 22 && ty < ey + 12;
        if (!below) add(svg, 'text', { x: ex, y: yb + 16, 'text-anchor': 'end', fill: DARK, ...halo }, 'exact');
        else if (hit) add(svg, 'text', { x: xb + 5, y: yb + 4, fill: DARK, ...halo }, 'exact');
        else add(svg, 'text', { x: ex, y: ey, 'text-anchor': 'end', fill: DARK, ...halo }, 'exact');
      }
      if (gap) {
        const xb = sx(rs) + 9;
        add(svg, 'path', { d: `M${xb - 4},${ya} L${xb},${ya} L${xb},${yb} L${xb - 4},${yb}`, fill: 'none', stroke: '#444', 'stroke-width': 1.2 });
        // beside the bracket, just below its lower end: the path and the dashed tangent rise to the
        // right of the two points, so this corner stays clear. One line if it fits, else two.
        const lx = xb + 5, ly = Math.max(ya, yb) + 14, room = W - lx - 4;
        if (room >= 118) add(svg, 'text', { x: lx, y: ly, fill: '#444', ...halo }, 'discretization error');
        else {
          add(svg, 'text', { x: lx, y: ly, fill: '#444', ...halo }, 'discretization');
          add(svg, 'text', { x: lx, y: ly + 14, fill: '#444', ...halo }, 'error');
        }
      }
      readout.innerHTML = `Step size h = ${h.toFixed(2)}. ${NAME[k]} error ${Math.abs(yk - q.exact).toFixed(3)}.`;
    }
    for (const k in btns) btns[k].setAttribute('aria-pressed', String(k === mode));
    sval.textContent = rs.toFixed(2);
    slider.setAttribute('aria-valuetext', `rho_s = ${rs.toFixed(2)}`);
  }
  slider.addEventListener('input', () => { h = +slider.value; draw(); });
  window.sec5Step = (m, rs) => { mode = m; h = Math.min(HMAX, Math.max(HMIN, RT - rs)); slider.value = h; draw(); };   // for the screenshot script
  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
})();
