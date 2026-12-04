// setup.js: static figure for section 0. Left: target p_data and prior N(0,1).
// Right: the schedule alpha_t, sigma_t. Plain SVG; needs core.js (globals).
(() => {
  const el = document.getElementById('setup-plot');
  const H = 210, PH = 150, TOP = 20, GAP = 80;   // GAP: space between the panels
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.style.cssText = 'display: block; font: 12px sans-serif;';
  el.appendChild(svg);
  let PW = 0;   // panel width in px, set from the column width on each draw

  const add = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    svg.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;

  // One panel: data ranges [x0, x1] x [y0, y1] mapped to a PW x PH box at (left, TOP).
  function panel(left, [x0, x1], [y0, y1], xticks, yticks, xlabel) {
    const sx = (x) => left + (x - x0) / (x1 - x0) * PW;
    const sy = (y) => TOP + PH - (y - y0) / (y1 - y0) * PH;
    add('line', { x1: sx(x0), y1: sy(y0), x2: sx(x1), y2: sy(y0), stroke: '#ccc' });
    add('line', { x1: sx(x0), y1: sy(y0), x2: sx(x0), y2: sy(y1), stroke: '#ccc' });
    for (const v of xticks) add('text', { x: sx(v), y: sy(y0) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
    for (const v of yticks) add('text', { x: sx(x0) - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, String(v));
    add('text', { x: sx(x1), y: sy(y0) + 30, 'text-anchor': 'end', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, xlabel);
    const curve = (f, xs, style) => add('path', {
      d: xs.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(f(x)).toFixed(1)).join(''),
      fill: 'none', 'stroke-width': 1.8, ...style,
    });
    return { sx, sy, curve };
  }

  function draw() {
    const W = el.clientWidth;
    PW = (W - 40 - GAP - 24) / 2;
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.replaceChildren();

    // Left: p_data (solid) and N(0,1) (dashed), in the 3D demos' t = 0 and t = 1 colors.
    const xs = linspace(-4, 4, 401);
    const L = panel(40, [-4, 4], [0, 0.8], [-4, -2, 0, 2, 4], [0, 0.8], 'x');
    L.curve((x) => model.pdf(x, 0), xs, { stroke: '#3d4452', 'stroke-width': 2.5 });
    L.curve((x) => normPdf(x, 0, 1), xs, { stroke: '#8a929c', 'stroke-width': 2.5, 'stroke-dasharray': '6 4' });
    add('text', { x: L.sx(2.45), y: L.sy(0.6), fill: '#3d4452' }, sub('p', 'data'));
    // above the middle peak (0.5 at x = 0.3) and the N(0,1) top (0.4); the side gaps are too narrow
    add('text', { x: L.sx(-0.3), y: L.sy(0.6), 'text-anchor': 'middle', fill: '#8a929c' }, 'N(0,1)');

    // Right: alpha_t (blue, the forward process) and sigma_t (dark), labeled at their right ends.
    const ts = linspace(0, 1, 201);
    const R = panel(40 + PW + GAP, [0, 1], [0, 1], [0, 0.5, 1], [0, 1], 't');
    R.curve((t) => model.sch.alpha(t), ts, { stroke: '#2b6cb0' });
    R.curve((t) => model.sch.sigma(t), ts, { stroke: '#333' });
    add('text', { x: R.sx(1) + 6, y: R.sy(model.sch.alpha(1)) + 4, fill: '#2b6cb0' }, sub('α', 't'));
    add('text', { x: R.sx(1) + 6, y: R.sy(1) + 4, fill: '#333' }, sub('σ', 't'));
  }

  // Redraw only when the column width changes.
  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
})();
