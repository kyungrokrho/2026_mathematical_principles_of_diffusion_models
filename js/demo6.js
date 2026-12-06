// demo6.js (section 5, Figs. 13 to 15): the coordinates y = x / alpha_t and rho = sigma_t / alpha_t,
// in which the probability-flow ODE reads dy/drho = epshat. Plain SVG; classic script, needs core.js,
// solvers.js and setup.js (globals).
//   Fig. 13 (#sec5-rho): rho_t against t for our schedule (svgPlot from setup.js).
//   Fig. 14 (#sec5-eps): two panels. Left, the marginal p_1 drawn sideways (x vertical) with a draggable
//     start x1. Right, epshat along the exact ODE path from x1 against log rho, noise (rho_1) on the left
//     and the grid's last rho on the right; dots at the times of logSnrGrid(10), evenly spaced on this axis.
//   Fig. 15 (#sec5-ddim): one DDIM step in the (rho, y) plane, rho in [0, 2] (linear). Gray: the exact
//     path from x1 = X1. The step starts on it at rho_t = RT and ends at rho_s (slider). Blue: the step
//     along the tangent (arrow), dashed on to rho = 0, where it hits x0hat = y_t - rho_t epshat_t.
//     Bracket: DDIM's point against the exact point at rho_s.
// The exact path keeps the quantile of its start: x_t = F_t^{-1}(F_1(x1)) (core.js); the grid ends at
// T_MIN, where rho is about 0.006 and alpha about 1.
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const tOfRho = (r) => (r <= rho(T_MIN) ? T_MIN : svTOfLambda(-Math.log(r)));
  const R1 = rho(1), RMIN = rho(T_MIN);
  const X1 = -1;   // default start in Fig. 14, and the fixed start of Fig. 15
  const GRAY = '#9a9a9a', DDIM = '#0072B2', DARK = '#222';
  // rho samples from R1 down to rho(T_MIN): uniform in rho plus uniform in lambda (dense near 0)
  const RS = [...new Set([...linspace(rho(T_MIN), R1, 160), ...logSnrGrid(160).map(rho)])].sort((a, b) => b - a);
  const exactPath = (x1) => {
    const u = model.cdf(x1, 1);
    return RS.map((r) => { const t = tOfRho(r), x = model.quantile(u, t); return { r, t, x, y: x / al(t), e: eps(x, t) }; });
  };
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
  const niceStep = (span, n) => {
    const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
  };
  const yTicks = (svg, sy, y0, y1, x) => {
    const d = niceStep(y1 - y0, 4);
    for (let v = Math.ceil(y0 / d) * d; v <= y1 + 1e-9; v += d) {
      add(svg, 'text', { x, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, fmt(v, d < 1 ? 1 : 0));
    }
  };
  const onResize = (el, draw) => {
    let lastW = 0;
    new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
  };
  const sliderRow = (parent, label, min, max, step, value, left, right) => {
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML = `<span class="lbl">${label}</span><span class="end left">${left}</span>` +
      `<input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><span class="end">${right}</span><span class="val"></span>`;
    parent.appendChild(row);
    return { input: row.querySelector('input'), val: row.querySelector('.val') };
  };

  // ---------------------------------------------------------------- Fig. 13
  if (document.getElementById('sec5-rho')) {
    svgPlot('sec5-rho', [0, 1], [0, 14], [0, 0.5, 1], [0, 4, 8, 12], 't', sub('ρ', 't'), ({ sx, sy, add: a, curve }) => {
      curve(rho, linspace(0, 1, 300), { stroke: '#333' });
      a('circle', { cx: sx(1), cy: sy(R1), r: 3.5, fill: '#333' });
      a('text', { x: sx(1) - 8, y: sy(R1) + 4, 'text-anchor': 'end', fill: '#444' }, `${sub('ρ', '1')} ≈ ${R1.toFixed(1)}`);
    });
  }

  // ---------------------------------------------------------------- Fig. 14
  const epsEl = document.getElementById('sec5-eps');
  if (epsEl) {
    const XR = 3.5;
    let x1 = X1, path = exactPath(x1);
    const left = document.createElement('div'), right = document.createElement('div');
    epsEl.append(left, right);
    const svgL = add(left, 'svg', { style: 'display: block; margin: 0 auto; font: 12px sans-serif; touch-action: none; cursor: ns-resize;', tabindex: 0, role: 'slider', 'aria-label': 'start x1' });
    const svgR = add(right, 'svg', { style: 'display: block; font: 12px sans-serif;' });
    const H = 240, TOP = 22, PH = 180;
    const GRID = logSnrGrid(10);
    const pts = () => GRID.map((t) => { const x = model.quantile(model.cdf(x1, 1), t); return [rho(t), eps(x, t)]; });
    let syL = null;
    function draw() {
      // left: p_1 sideways, x vertical
      const WL = Math.min(left.clientWidth, 220), WR = right.clientWidth;
      if (WL < 60 || WR < 150) return;
      svgL.setAttribute('width', WL); svgL.setAttribute('height', H);
      svgL.replaceChildren();
      const ax = WL - 12, sy = (x) => TOP + PH / 2 - x / XR * (PH / 2);
      syL = sy;
      const xs = linspace(-XR, XR, 121), dens = xs.map((x) => model.pdf(x, 1));
      const dmax = Math.max(...dens), wid = Math.min(ax - 34, 90);
      const sxD = (d) => ax - d / dmax * wid;
      add(svgL, 'path', { d: xs.map((x, i) => (i ? 'L' : 'M') + sxD(dens[i]).toFixed(1) + ',' + sy(x).toFixed(1)).join('') + `L${ax},${sy(XR)}L${ax},${sy(-XR)}Z`, fill: '#ddd', stroke: '#666', 'stroke-width': 1.4 });
      add(svgL, 'line', { x1: ax, y1: sy(XR), x2: ax, y2: sy(-XR), stroke: '#999' });
      add(svgL, 'text', { x: ax - wid / 2, y: TOP - 6, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, sub('p', '1'));
      add(svgL, 'line', { x1: sxD(model.pdf(x1, 1)), y1: sy(x1), x2: ax, y2: sy(x1), stroke: DARK, 'stroke-width': 1 });
      add(svgL, 'circle', { cx: ax, cy: sy(x1), r: 6, fill: DARK, stroke: '#fff', 'stroke-width': 1.5 });
      add(svgL, 'text', { x: ax - 10, y: sy(x1) + (x1 > 0 ? 18 : -10), 'text-anchor': 'end', fill: DARK, stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, `${sub('x', '1')} = ${fmt(x1)}`);
      // right: epshat against rho, noise left
      svgR.setAttribute('width', WR); svgR.setAttribute('height', H);
      svgR.replaceChildren();
      const LEFT = 34, RIGHT = 14, PW = WR - LEFT - RIGHT;
      const es = path.map((p) => p.e);
      let y0 = Math.min(0, ...es), y1 = Math.max(0, ...es);
      const pad = 0.12 * Math.max(y1 - y0, 0.5); y0 -= pad; y1 += pad;
      // log rho axis, noise (R1) left, the grid's last rho (RMIN) right; the lambda grid is evenly spaced on it
      const LR1 = Math.log(R1), LRM = Math.log(RMIN);
      const sx = (r) => LEFT + (LR1 - Math.log(r)) / (LR1 - LRM) * PW, syR = (v) => TOP + PH - (v - y0) / (y1 - y0) * PH;
      add(svgR, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
      add(svgR, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
      add(svgR, 'line', { x1: LEFT, y1: syR(0), x2: LEFT + PW, y2: syR(0), stroke: '#ddd', 'stroke-dasharray': '3 3' });
      yTicks(svgR, syR, y0, y1, LEFT - 5);
      for (const v of (PW < 300 ? [10, 1, 0.1, 0.01] : [10, 3, 1, 0.3, 0.1, 0.03, 0.01])) {
        add(svgR, 'line', { x1: sx(v), y1: TOP + PH, x2: sx(v), y2: TOP + PH + 4, stroke: '#ccc' });
        add(svgR, 'text', { x: sx(v), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
      }
      add(svgR, 'text', { x: LEFT + 2, y: TOP - 8, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, hat('ε'));
      add(svgR, 'text', { x: LEFT, y: TOP + PH + 32, fill: '#999' }, '← noise');
      add(svgR, 'text', { x: LEFT + PW, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svgR, 'text', { x: LEFT + PW / 2, y: TOP + PH + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ <tspan font-style="normal" fill="#999">(log scale)</tspan>');
      add(svgR, 'path', { d: path.map((p, i) => (i ? 'L' : 'M') + sx(p.r).toFixed(1) + ',' + syR(p.e).toFixed(1)).join(''), fill: 'none', stroke: DARK, 'stroke-width': 2.2 });
      for (const [r, e] of pts()) add(svgR, 'circle', { cx: sx(r), cy: syR(e), r: 3.2, fill: '#fff', stroke: DARK, 'stroke-width': 1.4 });
      svgL.setAttribute('aria-valuenow', x1.toFixed(2));
    }
    const set = (v) => { x1 = Math.max(-XR + 0.05, Math.min(XR - 0.05, v)); path = exactPath(x1); draw(); };
    let drag = false;
    const fromEvent = (ev) => {
      const b = svgL.getBoundingClientRect(), y = ev.clientY - b.top;
      set((TOP + PH / 2 - y) / (PH / 2) * XR);
    };
    svgL.addEventListener('pointerdown', (ev) => { drag = true; svgL.setPointerCapture(ev.pointerId); fromEvent(ev); });
    svgL.addEventListener('pointermove', (ev) => { if (drag) fromEvent(ev); });
    svgL.addEventListener('pointerup', () => { drag = false; });
    svgL.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowUp' || ev.key === 'ArrowRight') { set(x1 + 0.1); ev.preventDefault(); }
      if (ev.key === 'ArrowDown' || ev.key === 'ArrowLeft') { set(x1 - 0.1); ev.preventDefault(); }
    });
    window.sec5SetX1 = set;   // for the screenshot script
    onResize(epsEl, draw);
  }

  // ---------------------------------------------------------------- Fig. 15
  const ddEl = document.getElementById('sec5-ddim');
  if (ddEl) {
    const RT = 1.6, RZ = 2;   // the step starts at rho_t = RT; the plot shows rho in [0, RZ]
    const HMIN = 0.05, HMAX = RT - 0.05;   // rho_s from 1.55 down to 0.05
    const path = exactPath(X1).filter((p) => p.r <= RZ);
    const xAt = (r) => model.quantile(model.cdf(X1, 1), tOfRho(r));
    const tS = tOfRho(RT), xS = xAt(RT), yS = xS / al(tS), eS = eps(xS, tS);
    const x0hat = yS - RT * eS;   // the tangent meets rho = 0 here
    const yEx = (r) => xAt(r) / al(tOfRho(r));
    const hs = sliderRow(ddEl, 'ρ<sub>s</sub>', HMIN, HMAX, 0.005, 1.1, (RT - HMIN).toFixed(2), (RT - HMAX).toFixed(2));
    const svg = add(ddEl, 'svg', { style: 'display: block; font: 12px sans-serif;' });
    const readout = document.createElement('div');
    readout.className = 'fig-readout';
    ddEl.appendChild(readout);
    let h = 1.1;
    // fixed y range: the exact path on [0, RZ], the tangent on [0, RZ] and x0hat
    const ys = [...path.map((p) => p.y), yS + (RZ - RT) * eS, x0hat];
    const Y0 = Math.min(...ys) - 0.12, Y1 = Math.max(...ys) + 0.12;

    function draw() {
      const W = ddEl.clientWidth;
      if (W < 200) return;
      const LEFT = 40, RIGHT = 34, TOP = 20, PH = 260, w = W - LEFT - RIGHT, H = TOP + PH + 42;
      svg.setAttribute('width', W); svg.setAttribute('height', H);
      svg.replaceChildren();
      const sx = (r) => LEFT + (RZ - r) / RZ * w, sy = (v) => TOP + PH - (v - Y0) / (Y1 - Y0) * PH;
      const m = add(add(svg, 'defs', {}), 'marker', { id: 'ddim-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, markerUnits: 'userSpaceOnUse', orient: 'auto' });
      add(m, 'path', { d: 'M0,1 L10,5 L0,9 Z', fill: DDIM });
      // axes and ticks
      add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + w, y2: TOP + PH, stroke: '#ccc' });
      add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
      add(svg, 'line', { x1: sx(0), y1: TOP, x2: sx(0), y2: TOP + PH, stroke: '#bbb' });
      yTicks(svg, sy, Y0, Y1, LEFT - 5);
      for (const v of [2, 1.5, 1, 0.5, 0]) add(svg, 'text', { x: sx(v), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, fmt(v, 1));
      add(svg, 'text', { x: LEFT + 2, y: TOP - 6, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'y');
      add(svg, 'text', { x: LEFT, y: TOP + PH + 32, fill: '#999' }, '← noise');
      add(svg, 'text', { x: LEFT + w, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svg, 'text', { x: LEFT + w / 2, y: TOP + PH + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ');
      const rs = RT - h, yD = yS - h * eS, yE = yEx(rs);
      // light vertical guides at rho_t and rho_s, labeled at the axis
      for (const [r, lab] of [[RT, sub('ρ', 't')], [rs, sub('ρ', 's')]]) {
        add(svg, 'line', { x1: sx(r), y1: TOP, x2: sx(r), y2: TOP + PH, stroke: '#ccc', 'stroke-dasharray': '3 3' });
        add(svg, 'text', { x: sx(r), y: TOP + PH - 6, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic', stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, lab);
      }
      // exact path
      add(svg, 'path', { d: path.map((p, i) => (i ? 'L' : 'M') + sx(p.r).toFixed(1) + ',' + sy(p.y).toFixed(1)).join(''), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      // tangent: dashed to rho = 0, solid (with arrow) for the step
      add(svg, 'line', { x1: sx(rs), y1: sy(yD), x2: sx(0), y2: sy(x0hat), stroke: DDIM, 'stroke-width': 1, 'stroke-dasharray': '4 3' });
      add(svg, 'line', { x1: sx(0) - 6, y1: sy(x0hat), x2: sx(0) + 6, y2: sy(x0hat), stroke: DDIM, 'stroke-width': 2 });
      add(svg, 'text', { x: sx(0) + 9, y: sy(x0hat) + 4, fill: DDIM, 'font-style': 'italic' }, sub(hat('x'), '0'));
      add(svg, 'line', { x1: sx(RT), y1: sy(yS), x2: sx(rs), y2: sy(yD), stroke: DDIM, 'stroke-width': 2.2, 'marker-end': 'url(#ddim-arrow)' });
      // start, DDIM point, exact point
      add(svg, 'circle', { cx: sx(RT), cy: sy(yS), r: 5, fill: DARK, stroke: '#fff', 'stroke-width': 1.2 });
      add(svg, 'text', { x: sx(RT) - 8, y: sy(yS) - 8, 'text-anchor': 'end', fill: DARK, 'font-style': 'italic', stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, sub('y', 't'));
      add(svg, 'circle', { cx: sx(rs), cy: sy(yD), r: 4, fill: DDIM });
      add(svg, 'circle', { cx: sx(rs), cy: sy(yE), r: 4.5, fill: DARK, stroke: '#fff', 'stroke-width': 1.2 });
      // labels: DDIM below its point, exact above the path (the path lies above the tangent here)
      const up = yE > yD;
      add(svg, 'text', { x: sx(rs) - 8, y: sy(yD) + (up ? 16 : -9), 'text-anchor': 'end', fill: DDIM, stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, 'DDIM');
      add(svg, 'text', { x: sx(rs) - 8, y: sy(yE) + (up ? -9 : 16), 'text-anchor': 'end', fill: DARK, stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, 'exact');
      // bracket between the two points, to the right of them
      const ya = sy(yD), yb = sy(yE);
      if (Math.abs(ya - yb) > 5) {
        const xb = sx(rs) + 9;
        add(svg, 'path', { d: `M${xb - 4},${ya} L${xb},${ya} L${xb},${yb} L${xb - 4},${yb}`, fill: 'none', stroke: '#444', 'stroke-width': 1.2 });
        // label under the bracket, clear of the path: from the bracket if it fits, else ending at the right edge
        const lx = xb - 2, ly = Math.max(ya, yb), fits = lx + 125 < LEFT + w;
        add(svg, 'text', { x: fits ? lx : LEFT + w - 2, y: ly + 34, 'text-anchor': fits ? 'start' : 'end', fill: '#444', stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, 'discretization error');
      }
      readout.innerHTML = `Step size h = ${h.toFixed(2)}. Discretization error ${Math.abs(yD - yE).toFixed(3)}.`;
      hs.input.setAttribute('aria-valuetext', `rho_s = ${rs.toFixed(2)}`);
    }
    const upd = () => { hs.val.textContent = (RT - h).toFixed(2); draw(); };
    hs.input.addEventListener('input', () => { h = +hs.input.value; upd(); });
    window.sec5Step = (rs) => { h = Math.min(HMAX, Math.max(HMIN, RT - rs)); hs.input.value = h; upd(); };   // for the screenshot script
    hs.val.textContent = (RT - h).toFixed(2);
    onResize(ddEl, draw);
  }
})();
