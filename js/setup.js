// setup.js: the static figures of sections 0, 1 and 3, plain SVG (one per plot); needs core.js (globals).
// The container ids keep their first numbering (#setup-fig4 and #setup-fig6 were removed); the page numbers are given first.
//   Fig. 1 (#setup-fig1): target p_data (solid) and prior N(0,1) (dashed).
//   Fig. 2 (#setup-fig2): the schedule alpha_t (solid), sigma_t (dashed).
//   Fig. 4 (#setup-fig3): log-SNR lambda_t = log(alpha_t / sigma_t), with the points of a
//   10-step grid uniform in lambda (logSnrGrid, the grid of DPM-Solver-2 in sections 5 and 6).
//   Fig. 5 (#setup-fig5, in section 1): beta_i on this page's grid (solid) and in DDPM (dashed).
//   Fig. 9 (#setup-c1, in section 3): the DDPM weights c_1 of x0hat (left, log axis) and c_2 of x_i
//   (right, linear axis) per step, for N = 1000, 100, 10, 2, as two plots side by side.
// Every plot labels both axes (the x label right of the axis end); a corner at (0, 0) is marked O.
// The plot helper is also exported as the global svgPlot (for other scripts; none uses it now); it
// returns a redraw function for figures with a control.
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const H = 256, PH = 200, TOP = 34, LEFT = 44, RIGHT = 30;   // full column width
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;

  // One plot in container `id`: data ranges [x0, x1] x [y0, y1]; draw(p) adds the content.
  // right: the right margin (wider when labels sit right of the plot).
  function plot(id, [x0, x1], [y0, y1], xticks, yticks, xlabel, ylabel, draw, right = RIGHT) {
    const el = document.getElementById(id);
    const svg = document.createElementNS(NS, 'svg');
    svg.style.cssText = 'display: block; margin: 0 auto; font: 12px sans-serif;';
    el.appendChild(svg);
    const add = (tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      for (const k in attrs) e.setAttribute(k, attrs[k]);
      if (text !== undefined) e.innerHTML = text;
      svg.appendChild(e);
      return e;
    };
    function render() {
      const W = el.clientWidth, PW = W - LEFT - right;
      svg.setAttribute('width', W);
      svg.setAttribute('height', H);
      svg.replaceChildren();
      const sx = (x) => LEFT + (x - x0) / (x1 - x0) * PW;
      const sy = (y) => TOP + PH - (y - y0) / (y1 - y0) * PH;
      add('line', { x1: sx(x0), y1: sy(y0), x2: sx(x1), y2: sy(y0), stroke: '#ccc' });
      add('line', { x1: sx(x0), y1: sy(y0), x2: sx(x0), y2: sy(y1), stroke: '#ccc' });
      const origin = x0 === 0 && y0 === 0;
      if (origin) add('text', { x: sx(0) - 6, y: sy(0) + 15, 'text-anchor': 'end', fill: '#777' }, 'O');
      for (const v of xticks) if (!(origin && v === 0)) add('text', { x: sx(v), y: sy(y0) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
      for (const v of yticks) if (!(origin && v === 0)) add('text', { x: sx(x0) - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, String(v));
      add('text', { x: sx(x1) + 10, y: sy(y0) + 5, 'text-anchor': 'start', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, xlabel);
      add('text', { x: sx(x0), y: TOP - 16, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, ylabel);
      const curve = (f, xs, style) => add('path', {
        d: xs.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(f(x)).toFixed(1)).join(''),
        fill: 'none', 'stroke-width': 1.8, ...style,
      });
      draw({ sx, sy, add, curve });
    }
    let lastW = 0;   // redraw only when the column width changes
    new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; render(); } }).observe(el);
    return () => { if (lastW) render(); };
  }
  window.svgPlot = plot;

  // Fig. 1: p_data (solid) and N(0,1) (dashed), in the 3D demos' t = 0 and t = 1 colors.
  plot('setup-fig1', [-4, 4], [0, 0.8], [-4, -2, 0, 2, 4], [0, 0.4, 0.8], 'x', 'density', ({ sx, sy, add, curve }) => {
    const xs = linspace(-4, 4, 401);
    curve((x) => model.pdf(x, 0), xs, { stroke: '#3d4452', 'stroke-width': 2.5 });
    curve((x) => normPdf(x, 0, 1), xs, { stroke: '#8a929c', 'stroke-width': 2.5, 'stroke-dasharray': '6 4' });
    add('text', { x: sx(2.5), y: sy(0.6), fill: '#3d4452' }, sub('p', 'data'));
    add('text', { x: sx(0.25), y: sy(0.7), 'text-anchor': 'middle', fill: '#8a929c' }, 'N(0,1)');
  });

  // Fig. 2: alpha_t (solid) and sigma_t (dashed), styled like Fig. 1, labeled at their right ends.
  plot('setup-fig2', [0, 1], [0, 1], [0, 0.5, 1], [0, 0.5, 1], 't', 'scale', ({ sx, sy, add, curve }) => {
    const ts = linspace(0, 1, 201);
    curve((t) => model.sch.alpha(t), ts, { stroke: '#3d4452', 'stroke-width': 2.5 });
    curve((t) => model.sch.sigma(t), ts, { stroke: '#8a929c', 'stroke-width': 2.5, 'stroke-dasharray': '6 4' });
    add('text', { x: sx(1) + 6, y: sy(model.sch.alpha(1)) - 6, fill: '#3d4452' }, sub('α', 't'));   // raised: the t label sits right of the axis
    add('text', { x: sx(1) + 6, y: sy(1) + 4, fill: '#8a929c' }, sub('σ', 't'));
  });

  // Fig. 4: lambda_t, cut at T_MIN (lambda -> +inf at t = 0) and at alpha_1 = 0.08 (t = 1);
  // dots: 10 steps uniform in lambda (equal gaps in lambda, crowded near t = 0 in t).
  plot('setup-fig3', [0, 1], [-3, 6], [0, 0.5, 1], [-2, 0, 2, 4, 6], 't', sub('λ', 't'), ({ sx, sy, add, curve }) => {
    const lam = (t) => Math.log(model.sch.alpha(t) / model.sch.sigma(t));
    add('line', { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(0), stroke: '#ddd', 'stroke-dasharray': '3 3' });
    curve(lam, linspace(T_MIN, 1, 400), { stroke: '#333' });
    for (const t of logSnrGrid(10)) {
      add('line', { x1: sx(t), y1: sy(-3), x2: sx(t), y2: sy(-3) - 6, stroke: '#333' });
      add('circle', { cx: sx(t), cy: sy(lam(t)), r: 3, fill: '#fff', stroke: '#333', 'stroke-width': 1.5 });
    }
  });

  // Fig. 5 (#setup-fig5): per-step noise variance beta_i = 1 - a_i on log10 axes, for this page's grid
  // t_i = i / 1000 (solid) and DDPM's linear schedule 1e-4 .. 0.02 over 1000 steps (dashed).
  const sup = (a, b) => `${a}<tspan baseline-shift="super" font-size="9">${b}</tspan>`;
  plot('setup-fig5', [0, 1], [-5, -1], [0, 0.5, 1], [], 't', sub('β', 'i'), ({ sx, sy, add }) => {
    for (let e = -5; e <= -1; e++) add('text', { x: sx(0) - 6, y: sy(e) + 4, 'text-anchor': 'end', fill: '#777' }, sup('10', '−' + -e));
    const N = 1000, ab = (t) => model.sch.alpha(t) ** 2;
    const ours = [], ddpm = [];
    for (let i = 1; i <= N; i++) {
      ours.push([i / N, Math.log10(1 - ab(i / N) / ab((i - 1) / N))]);
      ddpm.push([i / N, Math.log10(1e-4 + (0.02 - 1e-4) * (i - 1) / (N - 1))]);
    }
    const path = (pts) => pts.map(([t, y], i) => (i ? 'L' : 'M') + sx(t).toFixed(1) + ',' + sy(y).toFixed(1)).join('');
    add('path', { d: path(ddpm), fill: 'none', stroke: '#8a929c', 'stroke-width': 2.5, 'stroke-dasharray': '6 4' });
    add('path', { d: path(ours), fill: 'none', stroke: '#3d4452', 'stroke-width': 2.5 });
  });

  // Fig. 9 (#setup-c1): the two weights of the DDPM step x_{i-1} = c_1 x0hat + c_2 x_i + noise,
  //   c_1 = sqrt(abar_{i-1}) (1 - a_i) / (1 - abar_i),  c_2 = sqrt(a_i) (1 - abar_{i-1}) / (1 - abar_i),
  // at t = t_i on the uniform grid t_i = i / N. Two plots side by side (stacked below 600px, CSS in
  // index.html): c_1 on a log10 axis (left), c_2 on a linear axis 0..1 (right). Lines for N >= 100,
  // dots joined for fewer steps; each curve is labeled by N just right of its last point (t = 1),
  // in a wider right margin. The last step (t = 1 / N) has c_1 = 1 and c_2 = 0 for every N.
  {
    const host = document.getElementById('setup-c1');
    for (const s of ['l', 'r']) { const d = document.createElement('div'); d.id = 'setup-c1-' + s; host.appendChild(d); }
    const ab = (t) => model.sch.alpha(t) ** 2;
    const w = (N, i) => {
      const A = ab(i / N), P = ab((i - 1) / N), a = A / P;
      return [Math.sqrt(P) * (1 - a) / (1 - A), Math.sqrt(a) * (1 - P) / (1 - A)];
    };
    const STY = { 1000: '#222', 100: '#555', 10: '#777', 2: '#999' };
    const curves = (f, ybot0) => ({ sx, sy, add }) => {
      const ybot = sy(ybot0);   // keep the N labels above the x label t at the axis end
      for (const N of [1000, 100, 10, 2]) {
        const pts = Array.from({ length: N }, (_, k) => [(k + 1) / N, f(w(N, k + 1))]);
        add('path', { d: pts.map(([t, y], i) => (i ? 'L' : 'M') + sx(t).toFixed(1) + ',' + sy(y).toFixed(1)).join(''),
          fill: 'none', stroke: STY[N], 'stroke-width': N >= 100 ? 2 : 1.5 });
        if (N < 100) for (const [t, y] of pts) add('circle', { cx: sx(t), cy: sy(y), r: 3, fill: STY[N] });
        add('text', { x: sx(1) + 8, y: Math.min(sy(pts[N - 1][1]) + 4, ybot - 12), 'text-anchor': 'start', fill: STY[N] }, 'N = ' + N);
      }
    };
    const logC1 = curves(([c1]) => Math.log10(c1), -3);
    plot('setup-c1-l', [0, 1], [-3, 0], [0, 0.5, 1], [], 't', sub('c', '1'), (p) => {
      for (let e = -3; e <= 0; e++) p.add('text', { x: p.sx(0) - 6, y: p.sy(e) + 4, 'text-anchor': 'end', fill: '#777' }, e === 0 ? '1' : sup('10', '−' + -e));
      logC1(p);
    }, 76);
    plot('setup-c1-r', [0, 1], [0, 1], [0, 0.5, 1], [0, 0.5, 1], 't', sub('c', '2'), curves(([, c2]) => c2, 0), 76);
  }
})();
