// demo7.js (section 6, speed vs accuracy): mean endpoint error against the exact ODE vs NFE
// (log-log) for DDIM, DEIS-2, DEIS-3 and DPM-Solver-2; below, at the chosen NFE, endpoint
// histograms of DDIM, DEIS-3 and DPM-Solver-2 against p_data, with W1.
// The starts are the 2000 quantiles (i + 1/2) / 2000 of the exact p_1 (close to, not exactly,
// N(0, 1)), so the exact ODE lands on p_data's quantiles (W1 ~ 0.001) and the W1 shown is the
// solver's error alone; deterministic, so nothing flickers. Each NFE takes ~10-60 ms; all are computed in the background after load (the
// shown one at once). Plain SVG; classic script, needs core.js and solvers.js (globals).
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const COL = { exact: '#222', ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const NFES = [3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100];
  const SOLVERS = [
    { key: 'ddim', name: 'DDIM', color: COL.ddim, run: (x, n) => ddimEndpoints(x, n), hist: true },
    { key: 'deis2', name: 'DEIS-2', color: COL.deis, dash: '6 4', run: (x, n) => deisEndpoints(x, n, 2) },
    { key: 'deis3', name: 'DEIS-3', color: COL.deis, run: (x, n) => deisEndpoints(x, n, 3), hist: true },
    { key: 'dpm', name: 'DPM-Solver-2', color: COL.dpm, run: (x, n) => dpmSolver2Endpoints(x, n), hist: true },
  ];
  const HS = SOLVERS.filter((s) => s.hist);

  // ---------------------------------------------------------------- data
  const M = 2000;
  const X1 = Float64Array.from(quantileSamples(model, M, 1));
  const EX = X1.map((x) => model.quantile(model.cdf(x, 1), T_MIN));   // exact ODE endpoints
  const HLO = -4, HHI = 4, NB = 80, BW = (HHI - HLO) / NB;
  const W1_EXACT = w1ToData(EX);
  const store = NFES.map(() => null);   // { err: {key: mean |error|}, hist: {key: {h, w1, out}} }
  function ensure(i) {
    if (store[i]) return store[i];
    const n = NFES[i], err = {}, hist = {};
    for (const s of SOLVERS) {
      const ends = s.run(X1, n);
      let e = 0;
      for (let j = 0; j < M; j++) e += Math.abs(ends[j] - EX[j]);
      err[s.key] = e / M;
      if (s.hist) {
        const h = new Float64Array(NB);
        let outL = 0, outR = 0;
        for (const x of ends) { const b = Math.floor((x - HLO) / BW); if (b < 0) outL++; else if (b >= NB) outR++; else h[b] += 1 / (M * BW); }
        hist[s.key] = { h, w1: w1ToData(ends), outL, outR };
      }
    }
    return (store[i] = { err, hist });
  }

  let idx = +$('demo7-n').value;

  // ---------------------------------------------------------------- drawing helpers
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="9">${b}</tspan>`;
  const fmtE = (v) => (v >= 0.01 ? v.toFixed(3) : v.toPrecision(2));

  // ---------------------------------------------------------------- error vs NFE chart
  const el = $('demo7-plot');
  const svg = add(el, 'svg', {});
  svg.style.cssText = 'display: block; font: 12px sans-serif; cursor: pointer;';
  const TOP = 46, PH = 240, LEFT = 46, RIGHT = 50, H = TOP + PH + 40;
  const XL = [2.8, 110], YL = [4e-5, 4];
  let PW = 0;
  const sx = (n) => LEFT + Math.log(n / XL[0]) / Math.log(XL[1] / XL[0]) * PW;
  const sy = (e) => TOP + PH - Math.log(e / YL[0]) / Math.log(YL[1] / YL[0]) * PH;

  function drawChart() {
    const W = el.clientWidth;
    if (W < 300) return;
    PW = W - LEFT - RIGHT;
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.replaceChildren();
    // legend
    let lx = LEFT;
    for (const s of SOLVERS) {
      add(svg, 'line', { x1: lx, y1: 10, x2: lx + 18, y2: 10, stroke: s.color, 'stroke-width': 2.5, 'stroke-dasharray': s.dash || 'none' });
      const tx = add(svg, 'text', { x: lx + 24, y: 14, fill: '#444' }, s.name);
      lx += 24 + tx.getComputedTextLength() + 20;
    }
    // axes, ticks
    add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
    add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
    for (const n of [3, 5, 10, 20, 50, 100]) add(svg, 'text', { x: sx(n), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777' }, String(n));
    for (const [e, lab] of [[1e-4, '10<tspan baseline-shift="super" font-size="9">−4</tspan>'], [1e-3, '0.001'], [1e-2, '0.01'], [0.1, '0.1'], [1, '1']]) {
      add(svg, 'line', { x1: LEFT, y1: sy(e), x2: LEFT + PW, y2: sy(e), stroke: '#f0f0f0' });
      add(svg, 'text', { x: LEFT - 6, y: sy(e) + 4, 'text-anchor': 'end', fill: '#777' }, lab);
    }
    add(svg, 'text', { x: LEFT + PW, y: TOP + PH + 32, 'text-anchor': 'end', fill: '#444', 'font-size': 13 }, 'NFE');
    add(svg, 'text', { x: LEFT, y: 34, fill: '#444' }, `error: mean |${sub('x', '0')} − exact ${sub('x', '0')}|`);
    // slope guides, error ~ NFE^-p from NFE 30 to 100, each through its solver's error at NFE 30
    // and drawn just above it (x 1.6) so the two do not merge
    const i30 = NFES.indexOf(30);
    if (store[i30]) for (const [p, key, lab] of [[1, 'ddim', 'order 1'], [2, 'deis2', 'order 2'], [3, 'deis3', 'order 3']]) {
      const e30 = 1.6 * store[i30].err[key], e100 = e30 * Math.pow(30 / 100, p);
      add(svg, 'line', { x1: sx(30), y1: sy(e30), x2: sx(100), y2: sy(e100), stroke: '#bbb', 'stroke-dasharray': '3 4' });
      add(svg, 'text', { x: sx(100) + 8, y: sy(e100) + 4, fill: '#aaa', 'font-size': 11 }, lab);
    }
    // current NFE
    add(svg, 'line', { x1: sx(NFES[idx]), y1: TOP, x2: sx(NFES[idx]), y2: TOP + PH, stroke: '#bbb' });
    // lines
    for (const s of SOLVERS) {
      const pts = NFES.map((n, i) => (store[i] ? [n, store[i].err[s.key]] : null)).filter(Boolean);
      if (!pts.length) continue;
      add(svg, 'path', { d: pts.map(([n, e], i) => (i ? 'L' : 'M') + sx(n).toFixed(1) + ',' + sy(e).toFixed(1)).join(''),
        fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dash || 'none' });
      for (const [n, e] of pts) {
        const cur = n === NFES[idx];
        add(svg, 'circle', { cx: sx(n), cy: sy(e), r: cur ? 5 : 3, fill: s.dash ? '#fff' : s.color, stroke: s.dash ? s.color : '#fff', 'stroke-width': s.dash ? 1.5 : 1 });
      }
    }
  }
  svg.addEventListener('click', (ev) => {
    const r = svg.getBoundingClientRect(), x = ev.clientX - r.left;
    let best = 0;
    NFES.forEach((n, i) => { if (Math.abs(sx(n) - x) < Math.abs(sx(NFES[best]) - x)) best = i; });
    $('demo7-n').value = best;
    setIdx(best);
  });

  // ---------------------------------------------------------------- histograms at the current NFE
  const hel = $('demo7-hist');
  const hsvg = add(hel, 'svg', {});
  hsvg.style.cssText = 'display: block; font: 12px sans-serif; margin-top: 10px;';
  const HTOP = 40, HPH = 110, GAP = 32, HH = HTOP + HPH + 34;
  const CX = linspace(HLO, HHI, 241), PD = CX.map((x) => model.pdf(x, 0));
  function drawHist() {
    const W = hel.clientWidth;
    if (W < 300) return;
    const st = ensure(idx), BWp = (W - 2 * GAP) / 3;
    hsvg.setAttribute('width', W);
    hsvg.setAttribute('height', HH);
    hsvg.replaceChildren();
    const peak = Math.max(0.8, ...HS.map((s) => Math.max(...st.hist[s.key].h)));
    const ymax = Math.ceil(peak * 1.05 / 0.4) * 0.4;
    HS.forEach((s, i) => {
      const x0 = i * (BWp + GAP), hx = (x) => x0 + (x - HLO) / (HHI - HLO) * BWp, hy = (y) => HTOP + HPH - y / ymax * HPH;
      const r = st.hist[s.key];
      add(hsvg, 'text', { x: x0, y: 12, fill: '#444', 'font-size': 13 }, s.name);
      add(hsvg, 'text', { x: x0, y: 29, fill: '#444' }, `${sub('W', '1')} ${r.w1.toFixed(3)}`);
      let d = `M${hx(HLO).toFixed(1)},${hy(0).toFixed(1)}`;
      r.h.forEach((h, b) => { d += `V${hy(h).toFixed(1)}H${hx(HLO + (b + 1) * BW).toFixed(1)}`; });
      add(hsvg, 'path', { d: d + `V${hy(0).toFixed(1)}Z`, fill: s.color, 'fill-opacity': 0.45, stroke: 'none' });
      add(hsvg, 'path', { d: CX.map((x, j) => (j ? 'L' : 'M') + hx(x).toFixed(1) + ',' + hy(PD[j]).toFixed(1)).join(''), fill: 'none', stroke: '#3d4452', 'stroke-width': 1.5 });
      add(hsvg, 'line', { x1: hx(HLO), y1: hy(0), x2: hx(HHI), y2: hy(0), stroke: '#ccc' });
      for (const v of [-2, 0, 2]) add(hsvg, 'text', { x: hx(v), y: hy(0) + 15, 'text-anchor': 'middle', fill: '#777' }, String(v).replace('-', '−'));
      // samples beyond the panel: a small gray count at each end, a row under the tick labels
      const sm = { fill: '#999', 'font-size': 10 };
      if (r.outL) add(hsvg, 'text', { x: hx(HLO), y: hy(0) + 29, ...sm }, `◂ ${r.outL}`);
      if (r.outR) add(hsvg, 'text', { x: hx(HHI), y: hy(0) + 29, 'text-anchor': 'end', ...sm }, `${r.outR} ▸`);
    });
  }

  // ---------------------------------------------------------------- state
  function setIdx(i) {
    idx = i;
    const st = ensure(idx);
    $('demo7-nval').textContent = NFES[idx];
    $('demo7-readout').textContent = `NFE ${NFES[idx]} · error: ` + SOLVERS.map((s) => `${s.name} ${fmtE(st.err[s.key])}`).join(' · ');
    drawChart();
    drawHist();
  }
  $('demo7-n').addEventListener('input', () => setIdx(+$('demo7-n').value));
  $('demo7-w1exact').textContent = W1_EXACT.toFixed(3);
  setIdx(idx);
  // the other NFE values, one per tick
  const bg = () => {
    const i = store.findIndex((s) => !s);
    if (i < 0) return;
    ensure(i);
    drawChart();
    setTimeout(bg, 0);
  };
  setTimeout(bg, 300);
  let lw = 0, lh = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lw) { lw = el.clientWidth; drawChart(); } }).observe(el);
  new ResizeObserver(() => { if (hel.clientWidth !== lh) { lh = hel.clientWidth; drawHist(); } }).observe(hel);
})();
