// demo2.js (section 2, Fig. 6): training pairs (x_t, x0) at time t and the regression curve
// E[x0 | x_t] that a squared-error network converges to (model.denoise). Plain SVG, styled
// like the setup.js figures. Each pair keeps a fixed (x0, eps), so the cloud moves smoothly
// with t via x_t = alpha_t x0 + sigma_t eps. Needs core.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const el = $('demo2-plot'), slider = $('demo2-t'), tVal = $('demo2-tval'), play = $('demo2-play');
  const XR = [-4, 4], YR = [-4, 4];            // equal ranges and scale, so y = x is at 45 degrees
  const PH = 330, TOP = 34, H = TOP + PH + 30; // plot height and margins (as in setup.js)
  const DARK = '#222';
  const COMP = ['#6b84a3', '#a08c74', '#8f8f8f'];   // mixture components (muted)
  const NP = 400;
  // Subscript by dy (the label ends with it, so nothing after it shifts): keeps the main
  // letter on the text baseline.
  const sub = (a, b) => `${a}<tspan dy="3" font-size="9">${b}</tspan>`;

  // Training pairs: x0 stratified over the mixture (counts proportional to w_k), z and eps
  // from fixed seeds.
  const P0 = [], PE = [], PK = [];
  {
    const gz = gaussRng(101), ge = gaussRng(202);
    let n = 0;
    model.c.forEach((c, k) => {
      const nk = k === model.c.length - 1 ? NP - n : Math.round(c.w * NP);
      for (let i = 0; i < nk; i++) { P0.push(c.mu + c.s * gz()); PE.push(ge()); PK.push(k); }
      n += nk;
    });
  }
  const CX = linspace(XR[0], XR[1], 321);

  const svg = document.createElementNS(NS, 'svg');
  svg.style.cssText = 'display: block; margin: 0 auto; font: 12px sans-serif;';
  svg.setAttribute('height', H);
  el.appendChild(svg);
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };

  let ox = 0;   // left edge of the square plot box, which is centered in the column
  const sx = (x) => ox + (x - XR[0]) / (XR[1] - XR[0]) * PH;
  const sy = (y) => TOP + PH - (y - YR[0]) / (YR[1] - YR[0]) * PH;

  let pts = [], curve, curveLbl;
  function build() {
    const W = el.clientWidth;
    ox = Math.round((W - PH) / 2);
    svg.setAttribute('width', W);
    svg.replaceChildren();
    const clipId = 'demo2-clip';
    add(add(svg, 'clipPath', { id: clipId }), 'rect', { x: sx(XR[0]), y: sy(YR[1]), width: PH, height: PH });
    add(svg, 'line', { x1: sx(XR[0]), y1: sy(YR[0]), x2: sx(XR[1]), y2: sy(YR[0]), stroke: '#ccc' });
    add(svg, 'line', { x1: sx(XR[0]), y1: sy(YR[0]), x2: sx(XR[0]), y2: sy(YR[1]), stroke: '#ccc' });
    for (const v of [-4, -2, 0, 2, 4]) add(svg, 'text', { x: sx(v), y: sy(YR[0]) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v));
    for (const v of [-2, 0, 2, 4]) add(svg, 'text', { x: sx(XR[0]) - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, String(v));
    add(svg, 'text', { x: sx(XR[1]) + 10, y: sy(YR[0]) + 4, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, sub('x', 't'));
    add(svg, 'text', { x: sx(XR[0]), y: TOP - 16, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic', 'font-size': 13 }, sub('x', '0'));
    const g = add(svg, 'g', { 'clip-path': `url(#${clipId})` });
    add(g, 'line', { x1: sx(XR[0]), y1: sy(XR[0]), x2: sx(XR[1]), y2: sy(XR[1]), stroke: '#ccc', 'stroke-dasharray': '4 4' });   // y = x
    pts = P0.map((y, i) => add(g, 'circle', { cy: sy(y).toFixed(1), r: 2.4, fill: COMP[PK[i]], 'fill-opacity': 0.4 }));
    curve = add(g, 'path', { fill: 'none', stroke: DARK, 'stroke-width': 2.2 });
    curveLbl = add(svg, 'text', { x: sx(XR[1]) + 6, fill: DARK, 'font-style': 'italic', 'font-size': 13 }, sub('x\u0302', '0'));   // x-hat_0
    update();
  }

  let t = +slider.value;
  function update() {
    tVal.textContent = t.toFixed(3);
    if (!curve) return;
    const a = model.sch.alpha(t), s = model.sch.sigma(t);
    for (let i = 0; i < NP; i++) pts[i].setAttribute('cx', sx(a * P0[i] + s * PE[i]).toFixed(1));
    const ys = CX.map((x) => model.denoise(x, t).x0);
    curve.setAttribute('d', CX.map((x, i) => (i ? 'L' : 'M') + sx(x).toFixed(1) + ',' + sy(ys[i]).toFixed(1)).join(''));
    // label at the right end, kept inside the box and clear of the x_t axis label
    const ly = Math.min(Math.max(sy(ys[ys.length - 1]) + 4, sy(YR[1]) + 8), sy(YR[0]) - 16);
    curveLbl.setAttribute('y', ly.toFixed(1));
  }
  function setT(v) { t = v; slider.value = v; update(); }

  let anim = 0;
  function stop() { cancelAnimationFrame(anim); anim = 0; play.textContent = 'Play'; }
  slider.addEventListener('input', () => { stop(); setT(+slider.value); });
  play.addEventListener('click', () => {
    if (anim) return stop();
    const start = performance.now(), DUR = 6000;
    play.textContent = 'Pause';
    const step = (now) => {
      const f = Math.min(1, (now - start) / DUR);
      setT(T_MIN + f * (1 - T_MIN));
      anim = f < 1 ? requestAnimationFrame(step) : (stop(), 0);
    };
    anim = requestAnimationFrame(step);
  });

  let lastW = 0;   // redraw only when the column width changes
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; build(); } }).observe(el);
  update();
})();
