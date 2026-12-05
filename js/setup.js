// setup.js: the static figures of sections 0 to 3, one plain SVG each; needs core.js (globals).
// The container ids keep their first numbering; the page numbers are given first.
//   Fig. 1 (#setup-fig1): target p_data (solid) and prior N(0,1) (dashed).
//   Fig. 2 (#setup-fig2): the schedule alpha_t (solid), sigma_t (dashed).
//   Fig. 3 (#setup-fig3): log-SNR lambda_t = log(alpha_t / sigma_t), with the points of a
//   10-step grid uniform in lambda (logSnrGrid, used by sections 4-6).
//   Fig. 4 (#setup-fig5, in section 1): beta_i on this page's grid (solid) and in DDPM (dashed).
//   Fig. 5 (#setup-fig6, in section 2): for one coarse step, the conditional targets
//   p(x_{i-1} | x_i, x0) (thin), their average p(x_{i-1} | x_i) (solid), the best model step (dashed).
//   Fig. 7 (#setup-fig4, in section 3): p_data (solid) and the density of one DDPM step
//   x0hat(x_1, 1) (shaded).
// Every plot labels both axes (the x label right of the axis end); a corner at (0, 0) is marked O.
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const H = 256, PH = 200, TOP = 34, LEFT = 44, RIGHT = 30;   // full column width
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;

  // One plot in container `id`: data ranges [x0, x1] x [y0, y1]; draw(p) adds the content.
  function plot(id, [x0, x1], [y0, y1], xticks, yticks, xlabel, ylabel, draw) {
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
      const W = el.clientWidth, PW = W - LEFT - RIGHT;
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
  }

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

  // Fig. 3: lambda_t, cut at T_MIN (lambda -> +inf at t = 0) and at alpha_1 = 0.08 (t = 1);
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

  // Fig. 7 (#setup-fig4): p_data (solid) and the exact density of one step x0hat(x_1, 1), x_1 ~ p_1 (shaded).
  // x0hat(., 1) is increasing, so by change of variables the jump density at y = x0hat(x, 1) is
  // p_1(x) / (d x0hat / dx). Its peak is about 2.15, so the y range goes to 2.4 (no clipping).
  plot('setup-fig4', [-4, 4], [0, 2.4], [-4, -2, 0, 2, 4], [0, 1, 2], 'x', 'density', ({ sx, sy, add, curve }) => {
    const xs = linspace(-4, 4, 401);
    const jump = (x) => model.denoise(x, 1).x0, h = 1e-4;
    const pts = linspace(-6, 6, 1201).map((x) => [jump(x), model.pdf(x, 1) / ((jump(x + h) - jump(x - h)) / (2 * h))]);
    const d = pts.map(([y, g], i) => (i ? 'L' : 'M') + sx(y).toFixed(1) + ',' + sy(g).toFixed(1)).join('');
    add('path', { d: d + `L${sx(pts[pts.length - 1][0]).toFixed(1)},${sy(0)}L${sx(pts[0][0]).toFixed(1)},${sy(0)}Z`,
      fill: '#D55E00', 'fill-opacity': 0.2, stroke: 'none' });
    add('path', { d, fill: 'none', stroke: '#D55E00', 'stroke-width': 1.5 });
    curve((x) => model.pdf(x, 0), xs, { stroke: '#3d4452', 'stroke-width': 2.5 });
    add('text', { x: sx(2.5), y: sy(0.75), fill: '#3d4452' }, sub('p', 'data'));
    add('text', { x: sx(-0.3), y: sy(2.0), fill: '#D55E00' }, 'one step');
  });

  // Fig. 4 (#setup-fig5): per-step noise variance beta_i = 1 - a_i on log10 axes, for this page's grid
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

  // Fig. 5 (#setup-fig6, section 2): one coarse reverse step t_i = 0.6 -> t_{i-1} = 0.3 from x_i = 0.3.
  // Thin: the conditional targets p(x_{i-1} | x_i, x0) = N(mu~(x0), beta~) for 24 x0 at the
  // (j + 0.5)/24 quantiles of the exact posterior p(x0 | x_i). Solid: their exact average, the
  // true reverse step p(x_{i-1} | x_i). The posterior is a Gaussian mixture and mu~ is linear in
  // x0, so the average is the mixture sum_k r_k N(mu~(m_k), c0^2 V_k + beta~). Dashed: the best
  // Gaussian with variance beta~, N(mu~(x0hat), beta~), whose mean equals the mean of the solid.
  const F6 = { ti: 0.6, tp: 0.3, x: 0.3, n: 24 };
  plot('setup-fig6', [-3, 3], [0, 1.1], [-3, -2, -1, 0, 1, 2, 3], [0, 0.5, 1], sub('x', 'i−1'), 'density', ({ sx, sy, add, curve }) => {
    const { ti, tp, x } = F6, a = model.sch.alpha(ti), s = model.sch.sigma(ti);
    const ab = a * a, abp = model.sch.alpha(tp) ** 2, ai = ab / abp;
    const bt = (1 - abp) / (1 - ab) * (1 - ai);                                  // beta~_i
    const c0 = Math.sqrt(abp) * (1 - ai) / (1 - ab), cx = Math.sqrt(ai) * (1 - abp) / (1 - ab);
    const mut = (x0) => c0 * x0 + cx * x;                                         // mu~_i(x0)
    const { r, x0: x0hat } = model.denoise(x, ti);
    const post = model.c.map((c) => { const v = a * a * c.s * c.s + s * s; return { m: c.mu + a * c.s * c.s * (x - a * c.mu) / v, V: c.s * c.s * s * s / v }; });
    const cdf = (z) => post.reduce((F, p, k) => F + r[k] * normCdf((z - p.m) / Math.sqrt(p.V)), 0);
    const qinv = (u) => { let lo = -6, hi = 6; for (let i = 0; i < 50; i++) { const mid = 0.5 * (lo + hi); if (cdf(mid) < u) lo = mid; else hi = mid; } return 0.5 * (lo + hi); };
    const xs = linspace(-3, 3, 361);
    let top = 0;
    for (let j = 0; j < F6.n; j++) {
      const m = mut(qinv((j + 0.5) / F6.n));
      curve((y) => normPdf(y, m, bt), xs, { stroke: '#8a929c', 'stroke-width': 0.9, 'stroke-opacity': 0.55 });
      if (j === 0) top = m;
    }
    const avg = (y) => post.reduce((acc, p, k) => acc + r[k] * normPdf(y, mut(p.m), c0 * c0 * p.V + bt), 0);
    curve(avg, xs, { stroke: '#3d4452', 'stroke-width': 2.5 });
    curve((y) => normPdf(y, mut(x0hat), bt), xs, { stroke: '#D55E00', 'stroke-width': 2, 'stroke-dasharray': '6 4' });
    const peak = normPdf(0, 0, bt);
    const halo = { stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke' };   // readable over the thin curves
    add('text', { x: sx(top) - 10, y: sy(peak) - 6, 'text-anchor': 'end', fill: '#8a929c', ...halo }, `p(${sub('x', 'i−1')} | ${sub('x', 'i')}, ${sub('x', '0')})`);
    add('text', { x: sx(1.25), y: sy(avg(1.25)) - 12, fill: '#3d4452', ...halo }, `p(${sub('x', 'i−1')} | ${sub('x', 'i')})`);
    add('text', { x: sx(mut(x0hat)) - 8, y: sy(peak) - 8, 'text-anchor': 'end', fill: '#D55E00', ...halo }, sub('p', 'θ'));
  });
})();
