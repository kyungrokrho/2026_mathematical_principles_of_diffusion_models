// demo5.js (sections 4 and 5, sampling is solving an ODE): two SVG figures.
// Classic script; needs core.js, solvers.js, setup.js (global svgPlot).
//   Fig. 8 (#demo5-flow, static, section 4): a schematic, not a data plot. A two-lump cloud p_data
//   on the left (t = 0) and a round cloud p_1 on the right (t = 1); four straight particle paths,
//   each from its own x_0 to its own x_1, cross at one point x. At the point, a light vermillion
//   arrow along each path (that particle's velocity, toward p_1) and one thick vermillion arrow,
//   the vector mean of the light ones (equal weights), labeled v(x, t). Drawn in a fixed viewBox
//   that scales with the column width.
//   Fig. 9 (#demo5-ddim, at the top of section 5): the exact ODE paths x_t = F_t^{-1}(F_1(x1)) of
//   the 10%, ..., 90% quantiles (thin gray), and DDIM with N steps on logSnrGrid(N) from
//   the 10, 30, 50, 70, 90% quantiles of p_1 (blue polylines, dots at the steps). One control,
//   an N slider; the readout is the mean |x0_DDIM - x0_exact| over the 5 starts (at T_MIN).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const DDIM_COLOR = '#0072B2';                         // Okabe-Ito blue, as in sections 5-6
  const STEPS = [1, 2, 3, 5, 10, 20, 50];
  const XR = [-3, 3], XT = [-2, 0, 2];

  // ------------------------------------------------------------ Fig. 8
  {
    const W = 560, H = 320, X = [280, 160];   // viewBox size and the common point x
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Particles through one point, their velocities and their mean');
    svg.style.cssText = 'display: block; width: 100%; max-width: 560px; height: auto; margin: 0 auto; font: 17px sans-serif;';
    $('demo5-flow').appendChild(svg);
    const add = (parent, tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      for (const k in attrs) e.setAttribute(k, attrs[k]);
      if (text !== undefined) e.innerHTML = text;
      parent.appendChild(e);
      return e;
    };
    const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="12">${b}</tspan>`;
    const defs = add(svg, 'defs', {});
    const grad = (id, color, op) => {
      const g = add(defs, 'radialGradient', { id });
      add(g, 'stop', { offset: '0%', 'stop-color': color, 'stop-opacity': op });
      add(g, 'stop', { offset: '60%', 'stop-color': color, 'stop-opacity': op * 0.55 });
      add(g, 'stop', { offset: '100%', 'stop-color': color, 'stop-opacity': 0 });
    };
    grad('demo5-gd', '#3d4452', 0.75);
    grad('demo5-g1', '#8a929c', 0.5);
    const marker = (id, color) => {
      const m = add(defs, 'marker', { id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 4, markerHeight: 4, orient: 'auto-start-reverse' });
      add(m, 'path', { d: 'M0,0 L10,5 L0,10 z', fill: color });
    };
    marker('demo5-ml', '#e8a08a');
    marker('demo5-md', '#D55E00');

    // Clouds: p_data as two overlapping lumps (modes), p_1 as one round blob.
    add(svg, 'ellipse', { cx: 84, cy: 100, rx: 66, ry: 56, fill: 'url(#demo5-gd)' });
    add(svg, 'ellipse', { cx: 100, cy: 222, rx: 60, ry: 50, fill: 'url(#demo5-gd)' });
    add(svg, 'circle', { cx: 455, cy: 160, r: 112, fill: 'url(#demo5-g1)' });
    add(svg, 'text', { x: 90, y: 306, 'text-anchor': 'middle', fill: '#3d4452' }, sub('p', 'data') + ' (t = 0)');
    add(svg, 'text', { x: 455, y: 306, 'text-anchor': 'middle', fill: '#6b737c' }, sub('p', '1') + ' (t = 1)');

    // Particle paths through X: x0 in p_data, x1 = X + s (X - x0) in p_1; speed L (px) at X.
    const P = [
      { x0: [72, 70], s: 0.85, L: 95 },
      { x0: [110, 120], s: 1.0, L: 80 },
      { x0: [70, 200], s: 0.85, L: 110 },
      { x0: [115, 250], s: 1.0, L: 85 },
    ];
    const mean = [0, 0];
    for (const p of P) {
      const d = [X[0] - p.x0[0], X[1] - p.x0[1]], n = Math.hypot(d[0], d[1]);
      p.x1 = [X[0] + p.s * d[0], X[1] + p.s * d[1]];
      p.v = [p.L * d[0] / n, p.L * d[1] / n];
      mean[0] += p.v[0] / P.length; mean[1] += p.v[1] / P.length;
      add(svg, 'line', { x1: p.x0[0], y1: p.x0[1], x2: p.x1[0], y2: p.x1[1], stroke: '#aaa', 'stroke-width': 1.2 });
      for (const q of [p.x0, p.x1]) add(svg, 'circle', { cx: q[0], cy: q[1], r: 3.5, fill: q === p.x0 ? '#3d4452' : '#8a929c' });
    }
    for (const p of P) add(svg, 'line', { x1: X[0], y1: X[1], x2: X[0] + p.v[0], y2: X[1] + p.v[1],
      stroke: '#e8a08a', 'stroke-width': 3, 'marker-end': 'url(#demo5-ml)' });
    // The thick arrow is the exact vector mean of the light arrows.
    const M = [X[0] + mean[0], X[1] + mean[1]];
    add(svg, 'line', { x1: X[0], y1: X[1], x2: M[0], y2: M[1], stroke: '#D55E00', 'stroke-width': 5, 'marker-end': 'url(#demo5-md)' });
    add(svg, 'circle', { cx: X[0], cy: X[1], r: 5, fill: '#111' });
    const halo = { stroke: '#fff', 'stroke-width': 4, 'paint-order': 'stroke' };
    add(svg, 'text', { x: X[0] - 12, y: X[1] - 14, 'text-anchor': 'end', fill: '#111', 'font-style': 'italic', ...halo }, sub('x', 't'));
    add(svg, 'text', { x: M[0] + 14, y: M[1] + 6, 'text-anchor': 'start', fill: '#D55E00', 'font-style': 'italic', 'font-weight': 'bold', ...halo }, 'v(x, t)');
    // Leader from the light arrow that goes down toward p_1 (P[0]) to its label below.
    const tip = [X[0] + P[0].v[0], X[1] + P[0].v[1]], lab = [300, 300];
    add(svg, 'line', { x1: tip[0] - 3, y1: tip[1] + 5, x2: lab[0] + 6, y2: lab[1] - 18, stroke: '#999', 'stroke-width': 0.8 });
    add(svg, 'text', { x: lab[0], y: lab[1], 'text-anchor': 'middle', fill: '#c06a50', 'font-style': 'italic', ...halo },
      `α′${'<tspan baseline-shift="sub" font-size="12">t</tspan>'} ${sub('x', '0')} + σ′${'<tspan baseline-shift="sub" font-size="12">t</tspan>'} ε`);
  }

  // Time points for the exact curves, from 1 down to 0: uniform in t plus a log-SNR grid,
  // which is dense near t = 0.
  const TE = [...new Set([...linspace(0, 1, 201), ...logSnrGrid(200)])].sort((a, b) => b - a);
  const QU = Array.from({ length: 9 }, (_, i) => (i + 1) / 10);
  const EXACT = QU.map((u) => TE.map((t) => [t, model.quantile(u, t)]));
  const pathD = (sx, sy, pts) => pts.map(([t, x], i) => (i ? 'L' : 'M') + sx(t).toFixed(1) + ',' + sy(x).toFixed(1)).join('');
  // Thin gray exact paths.
  const drawExact = ({ sx, sy, add }) => EXACT.forEach((pts) => {
    add('path', { d: pathD(sx, sy, pts), fill: 'none', stroke: '#bbb', 'stroke-width': 1 });
  });

  // ------------------------------------------------------------ Fig. 9
  const X1S = [0.1, 0.3, 0.5, 0.7, 0.9].map((u) => model.quantile(u, 1));
  const EXACT_END = X1S.map((x) => exactOde(x, [T_MIN])[0].x);
  const DD = STEPS.map((n) => X1S.map((x) => ddim(x, n).map((p) => [p.t, p.x])));
  const ERR = DD.map((paths) => paths.reduce((s, p, k) => s + Math.abs(p.at(-1)[1] - EXACT_END[k]), 0) / X1S.length);
  const slider = $('demo5-n'), nVal = $('demo5-nval'), readout = $('demo5-readout');
  let idx = +slider.value;
  const redraw = svgPlot('demo5-ddim', [0, 1], XR, [0, 0.5, 1], XT, 't', 'x', (p) => {
    const { sx, sy, add } = p;
    drawExact(p);
    const N = STEPS[idx], r = N >= 20 ? 2 : 3;
    for (const pts of DD[idx]) {
      add('path', { d: pathD(sx, sy, pts), fill: 'none', stroke: DDIM_COLOR, 'stroke-width': 1.8 });
      pts.forEach(([t, x], i) => add('circle', { cx: sx(t), cy: sy(x), r: i ? r : 3.5, fill: i ? DDIM_COLOR : '#fff', stroke: DDIM_COLOR, 'stroke-width': 1.5 }));
    }
  });
  function update() {
    nVal.textContent = 'N = ' + STEPS[idx];
    readout.textContent = 'mean error ' + ERR[idx].toFixed(3);
    redraw();
  }
  slider.addEventListener('input', () => { idx = +slider.value; update(); });
  update();
})();
