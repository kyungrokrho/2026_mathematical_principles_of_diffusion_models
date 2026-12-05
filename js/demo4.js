// demo4.js (section 3, Fig. 7, why DDPM needs many steps): DDPM with N steps uniform in t
// (t_i = i / N, core.js ddpmGrid; NFE = N), the sampler of section 1. One control, an NFE slider.
// Top panel: 8 runs from fixed starts x1 (the p_1 quantiles 1/16, 3/16, ..., 15/16, each run with
// its own fixed noise seed) drawn over a faint grayscale image of p_t(x), t from 0 (left) to 1
// (right), its ends labeled data (t = 0) and noise (t = 1); dots at the steps when N <= 20.
// The N slider sits between the two panels. Bottom panel: a density histogram of the endpoints of
// 4000 DDPM samples from x1 ~ p_1 against p_data, on a FIXED y axis [0, 1.2]; bars taller than
// the axis are cut at the top and marked with a small caret. Plain SVG; needs core.js and
// solvers.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const STEPS = [1, 2, 5, 10, 20, 100, 1000];
  const MAXDOTS = 20;   // step dots are drawn up to this many steps
  const DARK = '#3d4452', GREY = '#8a929c';
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const newSvg = (parent, h) => {
    const e = document.createElementNS(NS, 'svg');
    e.style.cssText = 'display: block; margin: 0 auto; font: 12px sans-serif;';
    e.setAttribute('height', h);
    parent.appendChild(e);
    return e;
  };
  const tick = (p, x, y, s, anchor) => add(p, 'text', { x, y, 'text-anchor': anchor, fill: '#777' }, s);
  const axisLabel = (p, x, y, s, anchor) => add(p, 'text', { x, y, 'text-anchor': anchor, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, s);

  // ------------------------------------------------------------ endpoint histograms
  // 4000 samples per step count, x1 ~ p_1 by inverse cdf of seeded uniforms, in 8 chunks of 500
  // (each chunk with its own noise seed). Step counts up to 100 are computed at load; the
  // 1000-step run is computed a chunk at a time in the background, or at once if shown first.
  const NS_ = 4000, CHUNK = 500, NCH = NS_ / CHUNK;
  const X1S = (() => { const u = uniformRng(7); return Float64Array.from({ length: NS_ }, () => model.quantile(u(), 1)); })();
  const HLO = -4, HHI = 4, NB = 80, BW = (HHI - HLO) / NB;
  const store = STEPS.map(() => ({ chunks: 0, ends: new Float64Array(NS_), hist: null }));
  function computeChunk(i) {
    const st = store[i], c = st.chunks;
    st.ends.set(ddpmEndpoints(X1S.subarray(c * CHUNK, (c + 1) * CHUNK), STEPS[i], gaussRng(1000 + c), ddpmGrid), c * CHUNK);
    if (++st.chunks === NCH) {
      st.hist = new Float64Array(NB);
      for (const x of st.ends) { const b = Math.floor((x - HLO) / BW); if (b >= 0 && b < NB) st.hist[b] += 1 / (NS_ * BW); }
    }
  }
  const ensure = (i) => { while (store[i].chunks < NCH) computeChunk(i); return store[i]; };
  STEPS.forEach((n, i) => { if (n <= 100) ensure(i); });
  {
    const last = STEPS.length - 1;
    const bg = () => { if (store[last].chunks < NCH) { computeChunk(last); setTimeout(bg, 0); } };
    setTimeout(bg, 500);
  }

  // ------------------------------------------------------------ runs (top panel)
  // Each run k keeps its own seeded noise, so the runs change only with N. Paths are cached.
  const STARTS = Array.from({ length: 8 }, (_, k) => model.quantile((2 * k + 1) / 16, 1));
  const runCache = new Map();
  const runsFor = (N) => {
    if (!runCache.has(N)) runCache.set(N, STARTS.map((x1, k) => ddpm(x1, N, gaussRng(300 + k), ddpmGrid)));
    return runCache.get(N);
  };

  // Faint image of p_t(x): t from 0 (left) to 1 (right), x from 4 (top) to -4 (bottom).
  const XR = [-4, 4];
  const IMG = (() => {
    const W = 200, Hh = 160, c = document.createElement('canvas');
    c.width = W; c.height = Hh;
    const ctx = c.getContext('2d'), img = ctx.createImageData(W, Hh);
    const vals = new Float64Array(W * Hh);
    let max = 0;
    for (let j = 0; j < W; j++) {
      const t = (j + 0.5) / W;
      for (let r = 0; r < Hh; r++) {
        const x = XR[1] - (r + 0.5) / Hh * (XR[1] - XR[0]), v = model.pdf(x, t);
        vals[r * W + j] = v; if (v > max) max = v;
      }
    }
    // white to a light grey; sqrt so the wide noisy end is still visible
    for (let n = 0; n < W * Hh; n++) {
      const f = Math.sqrt(vals[n] / max), g = Math.round(255 - f * 70);
      img.data[4 * n] = g; img.data[4 * n + 1] = g; img.data[4 * n + 2] = Math.round(255 - f * 62); img.data[4 * n + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return c.toDataURL();
  })();

  // ------------------------------------------------------------ drawing
  const elTop = $('demo4-plot'), elHist = $('demo4-hist'), slider = $('demo4-n'), nVal = $('demo4-nval');
  const TOP = 34, PH = 240, LEFT = 44, RIGHT = 30;          // top panel
  const HTOP = 30, HPH = 150, YMAX = 1.2;                   // bottom panel
  const svg = newSvg(elTop, TOP + PH + 30), svgH = newSvg(elHist, HTOP + HPH + 30);
  const CX = linspace(HLO, HHI, 401), PD = CX.map((x) => model.pdf(x, 0));
  let PW = 0, idx = +slider.value, gRuns, gHist;
  const sx = (t) => LEFT + t * PW;
  const sy = (x) => TOP + PH - (x - XR[0]) / (XR[1] - XR[0]) * PH;
  const hx = (x) => LEFT + (x - HLO) / (HHI - HLO) * PW;
  const hy = (y) => HTOP + HPH - y / YMAX * HPH;

  function build() {
    const W = elTop.clientWidth;
    PW = W - LEFT - RIGHT;
    // top panel
    svg.setAttribute('width', W);
    svg.replaceChildren();
    add(add(svg, 'clipPath', { id: 'demo4-clip' }), 'rect', { x: LEFT, y: TOP, width: PW, height: PH });
    add(svg, 'image', { href: IMG, x: LEFT, y: TOP, width: PW, height: PH, preserveAspectRatio: 'none' });
    add(svg, 'line', { x1: sx(0), y1: sy(XR[0]), x2: sx(1), y2: sy(XR[0]), stroke: '#ccc' });
    add(svg, 'line', { x1: sx(0), y1: sy(XR[0]), x2: sx(0), y2: sy(XR[1]), stroke: '#ccc' });
    // time axis: the ends say which is data and which is noise (sampling runs right to left)
    tick(svg, sx(0), sy(XR[0]) + 15, 'data (t = 0)', 'start');
    tick(svg, sx(0.5), sy(XR[0]) + 15, '0.5', 'middle');
    tick(svg, sx(1), sy(XR[0]) + 15, 'noise (t = 1)', 'end');
    for (const v of [-4, -2, 0, 2, 4]) tick(svg, sx(0) - 6, sy(v) + 4, String(v), 'end');
    axisLabel(svg, sx(1) + 10, sy(XR[0]) + 5, 't', 'start');
    axisLabel(svg, sx(0), TOP - 16, 'x', 'middle');
    gRuns = add(svg, 'g', { 'clip-path': 'url(#demo4-clip)' });
    // bottom panel
    svgH.setAttribute('width', W);
    svgH.replaceChildren();
    add(svgH, 'line', { x1: hx(HLO), y1: hy(0), x2: hx(HHI), y2: hy(0), stroke: '#ccc' });
    add(svgH, 'line', { x1: hx(HLO), y1: hy(0), x2: hx(HLO), y2: hy(YMAX), stroke: '#ccc' });
    for (const v of [-4, -2, 0, 2, 4]) tick(svgH, hx(v), hy(0) + 15, String(v), 'middle');
    for (const v of [0, 0.6, 1.2]) tick(svgH, hx(HLO) - 6, hy(v) + 4, String(v), 'end');
    axisLabel(svgH, hx(HHI) + 10, hy(0) + 5, sub('x', '0'), 'start');
    gHist = add(svgH, 'g', {});
    add(svgH, 'path', { class: 'demo4-pdata', d: CX.map((x, i) => (i ? 'L' : 'M') + hx(x).toFixed(1) + ',' + hy(PD[i]).toFixed(1)).join(''), fill: 'none', stroke: DARK, 'stroke-width': 2 });
    add(svgH, 'text', { x: hx(2.55), y: hy(0.6), fill: DARK }, sub('p', 'data'));
    update();
  }

  function update() {
    const N = STEPS[idx];
    nVal.textContent = 'N = ' + N;
    if (!gRuns) return;
    // runs
    gRuns.replaceChildren();
    const runs = runsFor(N), dots = N <= MAXDOTS;
    for (const path of runs) {
      add(gRuns, 'path', { d: path.map((p, i) => (i ? 'L' : 'M') + sx(p.t).toFixed(1) + ',' + sy(p.x).toFixed(1)).join(''),
        fill: 'none', stroke: DARK, 'stroke-width': N >= 100 ? 1 : 1.4, 'stroke-opacity': 0.8, 'stroke-linejoin': 'round' });
      if (dots) for (const p of path) add(gRuns, 'circle', { cx: sx(p.t).toFixed(1), cy: sy(p.x).toFixed(1), r: 2.6, fill: DARK });
    }
    // histogram on the fixed axis; bars above YMAX are cut and get a caret
    gHist.replaceChildren();
    const st = ensure(idx);
    let d = `M${hx(HLO).toFixed(1)},${hy(0).toFixed(1)}`;
    st.hist.forEach((h, b) => { d += `V${hy(Math.min(h, YMAX)).toFixed(1)}H${hx(HLO + (b + 1) * BW).toFixed(1)}`; });
    add(gHist, 'path', { d: d + `V${hy(0).toFixed(1)}Z`, fill: GREY, 'fill-opacity': 0.55, stroke: 'none' });
    st.hist.forEach((h, b) => {
      if (h <= YMAX) return;
      const cx = hx(HLO + (b + 0.5) * BW), y = hy(YMAX) - 3;
      add(gHist, 'path', { d: `M${(cx - 3.5).toFixed(1)},${y.toFixed(1)}L${cx.toFixed(1)},${(y - 5).toFixed(1)}L${(cx + 3.5).toFixed(1)},${y.toFixed(1)}Z`, fill: '#555' });
    });
  }

  slider.addEventListener('input', () => { idx = +slider.value; update(); });
  let lastW = 0;   // rebuild only when the column width changes
  new ResizeObserver(() => { if (elTop.clientWidth !== lastW) { lastW = elTop.clientWidth; build(); } }).observe(elTop);
  update();
})();
