// demo5.js (sections 4 and 5, sampling is solving an ODE): two plain-SVG figures in the t-x plane, drawn
// with setup.js's plot helper (global svgPlot). Classic script; needs core.js, solvers.js, setup.js.
//   Fig. 8 (#demo5-paths, static, section 4): the exact probability-flow paths x_t = F_t^{-1}(F_1(x1)) of the
//   10%, ..., 90% quantiles (thin gray, the median in black), and 3 DDPM runs (the sampler of
//   section 1, 1000 steps at t_i = i / 1000) from the median of p_1, light and jagged.
//   Fig. 9 (#demo5-ddim, at the top of section 5): the same gray exact paths, and DDIM with N steps on logSnrGrid(N) from
//   the 10, 30, 50, 70, 90% quantiles of p_1 (blue polylines, dots at the steps). One control,
//   an N slider; the readout is the mean |x0_DDIM - x0_exact| over the 5 starts (at T_MIN).
(() => {
  const $ = (id) => document.getElementById(id);
  const DDIM_COLOR = '#0072B2';                         // Okabe-Ito blue, as in sections 5-6
  const RUN_COLORS = ['#E69F00', '#009E73', '#D55E00'];   // the runs of section 1
  const STEPS = [1, 2, 3, 5, 10, 20, 50];
  const XR = [-3, 3], XT = [-2, 0, 2];

  // Time points for the exact curves, from 1 down to 0: uniform in t plus a log-SNR grid,
  // which is dense near t = 0.
  const TE = [...new Set([...linspace(0, 1, 201), ...logSnrGrid(200)])].sort((a, b) => b - a);
  const QU = Array.from({ length: 9 }, (_, i) => (i + 1) / 10);
  const EXACT = QU.map((u) => TE.map((t) => [t, model.quantile(u, t)]));
  const pathD = (sx, sy, pts) => pts.map(([t, x], i) => (i ? 'L' : 'M') + sx(t).toFixed(1) + ',' + sy(x).toFixed(1)).join('');
  // Thin gray exact paths; skip: a quantile index left out (Fig. 8 draws the median on top).
  const drawExact = ({ sx, sy, add }, skip = -1) => EXACT.forEach((pts, k) => {
    if (k !== skip) add('path', { d: pathD(sx, sy, pts), fill: 'none', stroke: '#bbb', 'stroke-width': 1 });
  });

  // ------------------------------------------------------------ Fig. 8
  const x1 = model.quantile(0.5, 1);
  const g = gaussRng(10);   // seed chosen so that the 3 runs end in 3 different modes
  const RUNS = RUN_COLORS.map(() => ddpm(x1, 1000, g, ddpmGrid).map((p) => [p.t, p.x]));
  svgPlot('demo5-paths', [0, 1], XR, [0, 0.5, 1], XT, 't', 'x', (p) => {
    const { sx, sy, add } = p;
    drawExact(p, 4);
    RUNS.forEach((pts, k) => {
      add('path', { d: pathD(sx, sy, pts), fill: 'none', stroke: RUN_COLORS[k], 'stroke-width': 1, 'stroke-opacity': 0.75 });
      add('circle', { cx: sx(0), cy: sy(pts.at(-1)[1]), r: 3, fill: RUN_COLORS[k] });
    });
    add('path', { d: pathD(sx, sy, EXACT[4]), fill: 'none', stroke: '#222', 'stroke-width': 2 });   // the ODE path from x1, on top
    add('circle', { cx: sx(0), cy: sy(EXACT[4].at(-1)[1]), r: 3.5, fill: '#222' });
    add('circle', { cx: sx(1), cy: sy(x1), r: 3.5, fill: '#fff', stroke: '#222', 'stroke-width': 1.5 });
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
