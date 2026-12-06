// demo6.js (section 5, Figs. 13 to 15): the coordinates y = x / alpha_t and rho = sigma_t / alpha_t,
// in which the probability-flow ODE reads dy/drho = epshat. Plain SVG; classic script, needs core.js,
// solvers.js and setup.js (globals).
//   Fig. 13 (#sec5-rho): rho_t against t for our schedule (svgPlot from setup.js).
//   Fig. 14 (#sec5-eps): two panels. Left, the prior p_1 drawn sideways (x vertical) with a draggable
//     start x1. Right, epshat along the exact ODE path from x1 against rho, noise (rho_1) on the left
//     and data (rho = 0) on the right; dots at the times of logSnrGrid(10).
//   Fig. 15 (#sec5-ddim): DDIM in the (rho, y) plane. Gray: the exact path y(rho) from x1. Blue: DDIM
//     with N steps on logSnrGrid(N) (arrows, dots). Toggle "Show x0hat": each step's tangent extended
//     (dashed) to rho = 0, where it hits x0hat = y_t - rho_t epshat_t (tick on the rho = 0 line).
//     Upper panel: the whole range of rho (linear). Lower panel: rho in [0, RZ] (linear), where the path
//     bends; its area is marked on the upper panel. Bracket at the end: DDIM's end against the exact end.
// The exact path keeps the quantile of its start: x_t = F_t^{-1}(F_1(x1)) (core.js); the grid ends at
// T_MIN, where rho is about 0.006 and alpha about 1, drawn at the rho = 0 edge.
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const tOfRho = (r) => (r <= rho(T_MIN) ? T_MIN : svTOfLambda(-Math.log(r)));
  const R1 = rho(1);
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
  const fmt = (v, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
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
    let x1 = 2, path = exactPath(x1);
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
      const sx = (r) => LEFT + (R1 - r) / R1 * PW, syR = (v) => TOP + PH - (v - y0) / (y1 - y0) * PH;
      add(svgR, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
      add(svgR, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
      add(svgR, 'line', { x1: LEFT, y1: syR(0), x2: LEFT + PW, y2: syR(0), stroke: '#ddd', 'stroke-dasharray': '3 3' });
      yTicks(svgR, syR, y0, y1, LEFT - 5);
      for (const v of [12, 8, 4, 0]) add(svgR, 'text', { x: sx(v), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
      add(svgR, 'text', { x: LEFT + 2, y: TOP - 8, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, hat('ε'));
      add(svgR, 'text', { x: LEFT, y: TOP + PH + 32, fill: '#999' }, '← noise');
      add(svgR, 'text', { x: LEFT + PW, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svgR, 'text', { x: LEFT + PW / 2, y: TOP + PH + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ');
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
    const RZ = 2;   // the lower panel shows rho in [0, RZ]
    const xs = sliderRow(ddEl, 'x<sub>1</sub>', -3.5, 3.5, 0.01, 2, '−3.5', '3.5');
    const ns = sliderRow(ddEl, 'N', 1, 10, 1, 4, '1 step', '10 steps');
    const ctr = document.createElement('div');
    ctr.className = 'demo-controls';
    const tog = document.createElement('button');
    tog.innerHTML = 'Show x&#770;<sub>0</sub>';
    tog.setAttribute('aria-pressed', 'false');
    ctr.appendChild(tog);
    ddEl.appendChild(ctr);
    const svg = add(ddEl, 'svg', { style: 'display: block; font: 12px sans-serif;' });
    const readout = document.createElement('div');
    readout.className = 'fig-readout';
    ddEl.appendChild(readout);
    let x1 = 2, N = 4, showX0 = false, path = exactPath(x1);

    function ddimSteps() {
      const G = logSnrGrid(N), out = [];
      let x = x1;
      for (let n = 0; n <= N; n++) {
        const t = G[n], r = rho(t), y = x / al(t);
        const p = { r, y };
        if (n < N) {
          const e = eps(x, t);
          p.x0 = y - r * e;   // where this step's tangent meets rho = 0
          x = ddimStep(x, t, G[n + 1]);
        }
        out.push(p);
      }
      return out;
    }

    function panel(g, { left, top, w, h, r0, r1, y0, y1 }, steps, label) {
      const sx = (r) => left + (r1 - r) / (r1 - r0) * w, sy = (v) => top + h - (v - y0) / (y1 - y0) * h;
      const id = 'clip' + Math.random().toString(36).slice(2);
      const cp = add(add(g, 'defs', {}), 'clipPath', { id });
      add(cp, 'rect', { x: left, y: top - 4, width: w + 6, height: h + 8 });
      add(g, 'line', { x1: left, y1: top + h, x2: left + w, y2: top + h, stroke: '#ccc' });
      add(g, 'line', { x1: left, y1: top, x2: left, y2: top + h, stroke: '#ccc' });
      add(g, 'line', { x1: sx(0), y1: top, x2: sx(0), y2: top + h, stroke: '#bbb' });   // rho = 0
      yTicks(g, sy, y0, y1, left - 5);
      const dr = niceStep(r1 - r0, 4);
      for (let v = Math.ceil(r0 / dr) * dr; v <= r1 + 1e-9; v += dr) add(g, 'text', { x: sx(v), y: top + h + 15, 'text-anchor': 'middle', fill: '#777' }, fmt(v, dr < 1 ? 1 : 0));
      add(g, 'text', { x: left + 2, y: top - 6, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'y');
      if (label) add(g, 'text', { x: left + w, y: top - 6, 'text-anchor': 'end', fill: '#999' }, label);
      const c = add(g, 'g', { 'clip-path': `url(#${id})` });
      add(c, 'path', { d: path.map((p, i) => (i ? 'L' : 'M') + sx(p.r).toFixed(1) + ',' + sy(p.y).toFixed(1)).join(''), fill: 'none', stroke: GRAY, 'stroke-width': 3 });
      if (showX0) steps.slice(0, -1).forEach((p, i) => {
        const q = steps[i + 1];
        add(c, 'line', { x1: sx(q.r), y1: sy(q.y), x2: sx(0), y2: sy(p.x0), stroke: DDIM, 'stroke-width': 1, 'stroke-dasharray': '4 3', 'stroke-opacity': 0.8 });
        add(c, 'line', { x1: sx(0) - 5, y1: sy(p.x0), x2: sx(0) + 5, y2: sy(p.x0), stroke: DDIM, 'stroke-width': 2 });
      });
      steps.slice(0, -1).forEach((p, i) => {
        const q = steps[i + 1];
        add(c, 'line', { x1: sx(p.r), y1: sy(p.y), x2: sx(q.r), y2: sy(q.y), stroke: DDIM, 'stroke-width': 2, 'marker-end': 'url(#ddim-arrow)' });
      });
      steps.forEach((p, i) => add(c, 'circle', { cx: sx(p.r), cy: sy(p.y), r: i ? 3 : 4, fill: i ? DDIM : '#fff', stroke: DDIM, 'stroke-width': 1.5 }));
      return { sx, sy };
    }

    function draw() {
      const W = ddEl.clientWidth;
      if (W < 200) return;
      const LEFT = 40, RIGHT = 16, w = W - LEFT - RIGHT, h1 = 170, h2 = 200, top1 = 22, top2 = top1 + h1 + 66;
      const H = top2 + h2 + 40;
      svg.setAttribute('width', W); svg.setAttribute('height', H);
      svg.replaceChildren();
      const m = add(add(svg, 'defs', {}), 'marker', { id: 'ddim-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, markerUnits: 'userSpaceOnUse', orient: 'auto' });
      add(m, 'path', { d: 'M0,1 L10,5 L0,9 Z', fill: DDIM });
      const steps = ddimSteps();
      const range = (pred, extra = []) => {
        const v = [...path.filter((p) => pred(p.r)).map((p) => p.y), ...steps.filter((p) => pred(p.r)).map((p) => p.y), ...extra];
        let a = Math.min(...v), b = Math.max(...v);
        const pad = 0.08 * Math.max(b - a, 0.5); return [a - pad, b + pad];
      };
      const x0s = showX0 ? steps.slice(0, -1).map((p) => p.x0) : [];
      const [a1, b1] = range(() => true, x0s);
      // lower panel: points with rho <= RZ, plus where the DDIM segments cross rho = RZ
      const cross = [];
      steps.slice(0, -1).forEach((p, i) => { const q = steps[i + 1]; if (p.r > RZ && q.r < RZ) cross.push(p.y + (q.y - p.y) * (p.r - RZ) / (p.r - q.r)); });
      const [a2, b2] = range((r) => r <= RZ, [...cross, ...x0s.filter((v) => Math.abs(v) < 6)]);
      const g1 = add(svg, 'g', {}), g2 = add(svg, 'g', {});
      const P1 = panel(g1, { left: LEFT, top: top1, w, h: h1, r0: 0, r1: R1, y0: a1, y1: b1 }, steps, 'all of ρ');
      panel(g2, { left: LEFT, top: top2, w, h: h2, r0: 0, r1: RZ, y0: a2, y1: b2 }, steps, 'zoom near the data');
      // zoom box on the upper panel
      add(svg, 'rect', { x: P1.sx(RZ), y: P1.sy(b2), width: P1.sx(0) - P1.sx(RZ), height: Math.max(2, P1.sy(a2) - P1.sy(b2)), fill: 'none', stroke: '#999', 'stroke-dasharray': '3 3' });
      add(svg, 'text', { x: LEFT, y: top1 + h1 + 32, fill: '#999' }, '← noise');
      add(svg, 'text', { x: LEFT + w, y: top1 + h1 + 32, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svg, 'text', { x: LEFT + w / 2, y: top1 + h1 + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ');
      add(svg, 'text', { x: LEFT + w / 2, y: top2 + h2 + 32, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ');
      // bracket: DDIM end against the exact end, at rho = 0 in the lower panel
      const sy2 = (v) => top2 + h2 - (v - a2) / (b2 - a2) * h2;
      const yD = steps.at(-1).y, yE = path.at(-1).y, xb = LEFT + w - 8;
      const ya = sy2(yD), yb = sy2(yE);
      add(svg, 'circle', { cx: LEFT + w, cy: yb, r: 4.5, fill: DARK, stroke: '#fff', 'stroke-width': 1.2 });
      if (Math.abs(ya - yb) > 6) {
        add(svg, 'path', { d: `M${xb + 4},${ya} L${xb},${ya} L${xb},${yb} L${xb + 4},${yb}`, fill: 'none', stroke: '#444', 'stroke-width': 1.2 });
        add(svg, 'text', { x: xb + 4, y: Math.max(ya, yb) + 16, 'text-anchor': 'end', fill: '#444', stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' }, 'discretization error');
      }
      readout.innerHTML = `DDIM ends at ${fmt(yD)}, the exact path at ${fmt(yE)}. Discretization error ${fmt(yD - yE, 3)}.`;
      tog.setAttribute('aria-pressed', String(showX0));
    }
    const upd = () => { xs.val.textContent = x1.toFixed(2); ns.val.textContent = String(N); draw(); };
    xs.input.addEventListener('input', () => { x1 = +xs.input.value; path = exactPath(x1); upd(); });
    ns.input.addEventListener('input', () => { N = +ns.input.value; upd(); });
    tog.addEventListener('click', () => { showX0 = !showX0; draw(); });
    window.sec5Ddim = (n, show) => { N = n; ns.input.value = n; showX0 = show; upd(); };   // for the screenshot script
    xs.val.textContent = x1.toFixed(2); ns.val.textContent = String(N);
    onResize(ddEl, draw);
  }
})();
