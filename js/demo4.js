// demo4.js (section 3, Fig. 10, why DDPM needs many steps): DDPM with N steps at t_i = i / N
// (core.js ddpmGrid; NFE = N), the sampler of section 1. One control, an N slider (stops labeled
// underneath), directly above a density histogram of the endpoints of 4000 DDPM samples from
// x1 ~ p_1 against p_data, on a FIXED y axis [0, 1.2]; bars taller than the axis are cut at the
// top and marked with a small caret. Plain SVG; needs core.js and solvers.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const STEPS = [1, 2, 5, 10, 20, 100, 1000];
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

  // ------------------------------------------------------------ drawing
  const elHist = $('demo4-hist'), slider = $('demo4-n'), nVal = $('demo4-nval');
  const LEFT = 44, RIGHT = 30, HTOP = 30, HPH = 150, YMAX = 1.2;
  const svgH = newSvg(elHist, HTOP + HPH + 30);
  const CX = linspace(HLO, HHI, 401), PD = CX.map((x) => model.pdf(x, 0));
  let PW = 0, idx = +slider.value, gHist;
  const hx = (x) => LEFT + (x - HLO) / (HHI - HLO) * PW;
  const hy = (y) => HTOP + HPH - y / YMAX * HPH;

  function build() {
    const W = elHist.clientWidth;
    PW = W - LEFT - RIGHT;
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
    if (!gHist) return;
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
  new ResizeObserver(() => { if (elHist.clientWidth !== lastW) { lastW = elHist.clientWidth; build(); } }).observe(elHist);
  update();
})();
