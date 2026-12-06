// demo6.js (section 5, Figs. 13 to 16): one step of the probability-flow ODE in the coordinates
// y = x / alpha and rho = sigma / alpha, where dy/drho = epshat. Plain SVG; classic script,
// needs core.js and solvers.js (globals).
//
// Every div.rhostep on the page is one instance. data-solver picks what it shows first:
//   exact: only the exact epshat over the step, shaded down to 0 (the area is y_s - y_t up to sign);
//   ddim / deis / dpm: that solver's guess of epshat over the step, shaded against the exact
//   curve, with buttons to switch solvers.
// The setup is fixed: start x1 = 0.5, the common grid logSnrGrid(10) (uniform in lambda), and
// step K (from t = G[K] to s = G[K + 1]), where epshat bends.
//
// Honesty of the picture. Each solver runs its own steps from x1 up to t, so it reaches its own
// x_t. The black curve is the exact epshat along the exact path through that x_t, so the shaded
// signed area over the step, Int_{rho_t}^{rho_s} (guess - exact) drho, is exactly that solver's
// error in y over this one step (checked against the update formulas, see verifyArea below).
//   DDIM: the guess is epshat(x_t, t), held flat.
//   DEIS-3: the Lagrange polynomial in lambda = -log rho through DEIS's own three latest values
//     (the current one and two from its earlier steps), so it is curved against rho.
//   DPM-Solver-2: the update integrates epshat(u, m) flat over the step, u its predicted state at
//     the lambda-midpoint m; both of its values are drawn as dots, the second off the curve.
// The rho axis is linear over the step and a bit around it; left of that (larger rho, toward the
// noise) it is squeezed (log scale, light band, break mark) so the two earlier grid points fit.
(() => {
  const els = [...document.querySelectorAll('.rhostep')];
  if (!els.length) return;
  const NS = 'http://www.w3.org/2000/svg';
  const COL = { exact: '#222', ddim: '#0072B2', deis: '#009E73', dpm: '#D55E00' };
  const NAME = { ddim: 'DDIM', deis: 'DEIS', dpm: 'DPM-Solver' };
  const al = (t) => model.sch.alpha(t), sg = (t) => model.sch.sigma(t), rho = (t) => sg(t) / al(t);
  const eps = (x, t) => model.denoise(x, t).eps;
  const X1 = 0.5, N = 10, K = 3, ORDER = 3;
  const G = logSnrGrid(N), T = G[K], S = G[K + 1];
  const RT = rho(T), RS = rho(S), LT = svLambda(T), LS = svLambda(S), H = LS - LT;

  // ---------------------------------------------------------------- each solver's own run
  function runTo(kind) {
    let x = X1;
    const hist = [];   // DEIS: { l, e, r }, most recent first
    for (let n = 0; n <= K; n++) {
      const t = G[n], s = G[n + 1], lt = svLambda(t), h = svLambda(s) - lt;
      const out = { x };
      if (kind === 'ddim' || kind === 'exact') {
        out.e = eps(x, t);
        out.next = ddimStep(x, t, s);
      } else if (kind === 'deis') {
        hist.unshift({ l: lt, e: eps(x, t), r: rho(t) });
        if (hist.length > ORDER) hist.pop();
        const w = deisWeights(hist.map((p) => p.l - lt), h);
        out.hist = hist.map((p) => ({ ...p }));
        out.next = (al(s) / al(t)) * x - al(s) * Math.exp(-lt) * hist.reduce((a, p, i) => a + w[i] * p.e, 0);
      } else {
        const m = svTOfLambda(lt + h / 2), e1 = eps(x, t);
        const u = (al(m) / al(t)) * x - sg(m) * Math.expm1(h / 2) * e1, e2 = eps(u, m);
        Object.assign(out, { e1, e2, m, u, next: (al(s) / al(t)) * x - sg(s) * Math.expm1(h) * e2 });
      }
      if (n === K) return out;
      x = kind === 'exact' ? model.quantile(model.cdf(X1, 1), s) : out.next;
    }
  }

  // ---------------------------------------------------------------- axis in rho
  // linear over [rho_s - pad, rho_b], log-squeezed over [rho_b, rho of G[K - 2] times 1.12]
  const RB = RT + 0.12 * (RT - RS), RMIN = RS - 0.1 * (RT - RS), RMAX = rho(G[K - 2]) * 1.12;
  const SQUEEZE = 0.3;   // width fraction of the squeezed part

  function solverData(kind) {
    const run = runTo(kind), xt = run.x, u = model.cdf(xt, T);
    const ex = (r) => { const tt = svTOfLambda(-Math.log(r)); return eps(model.quantile(u, tt), tt); };
    const xsExact = model.quantile(u, S);
    const d = { kind, xt, ex, errY: (run.next - xsExact) / al(S), dyExact: (xsExact / al(S)) - xt / al(T) };
    if (kind === 'ddim' || kind === 'exact') { d.guess = () => run.e; d.dots = [[RT, run.e]]; }
    if (kind === 'deis') {
      const nodes = run.hist;
      d.poly = (r) => {
        const l = -Math.log(r);
        return nodes.reduce((acc, p, i) => {
          let b = 1;
          nodes.forEach((q, j) => { if (j !== i) b *= (l - q.l) / (p.l - q.l); });
          return acc + b * p.e;
        }, 0);
      };
      d.guess = d.poly; d.dots = nodes.map((p) => [p.r, p.e]); d.rFit = nodes.at(-1).r;
    }
    if (kind === 'dpm') { d.guess = () => run.e2; d.dots = [[RT, run.e1], [rho(run.m), run.e2]]; d.rm = rho(run.m); }
    return d;
  }
  const DATA = {};
  for (const k of ['exact', 'ddim', 'deis', 'dpm']) DATA[k] = solverData(k);

  // Numerical check (console only if it fails): the shaded signed area equals the error in y.
  (function verifyArea() {
    const n = 4000, dr = (RS - RT) / n;
    for (const k of ['ddim', 'deis', 'dpm']) {
      const d = DATA[k];
      let a = 0;
      for (let i = 0; i < n; i++) { const r = RT + (i + 0.5) * dr; a += (d.guess(r) - d.ex(r)) * dr; }
      if (Math.abs(a - d.errY) > 1e-4) console.warn('demo6: area check failed', k, a, d.errY);
    }
  })();

  // ---------------------------------------------------------------- drawing helpers
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.innerHTML = text;
    parent.appendChild(e);
    return e;
  };
  const sub = (a, b) => `${a}<tspan baseline-shift="sub" font-size="10">${b}</tspan>`;
  const fmt = (v, dgt = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(dgt);
  const fmtS = (v) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(3);
  const range = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

  // shared vertical range over all solvers, so switching keeps the axes still
  const YS = [0];
  for (const k in DATA) {
    const d = DATA[k];
    for (const r of range(RMIN, RMAX, 80)) YS.push(d.ex(r));
    d.dots.forEach((p) => YS.push(p[1]));
    if (d.poly) for (const r of range(RS, d.rFit, 60)) YS.push(d.poly(r));
  }
  let Y0 = Math.min(...YS), Y1 = Math.max(...YS);
  { const sp = Y1 - Y0; Y0 -= 0.08 * sp; Y1 += 0.1 * sp; }

  function makeInstance(el) {
    let kind = el.dataset.solver || 'ddim';
    const pick = kind !== 'exact';
    let buttons = [];
    if (pick) {
      const bar = document.createElement('div');
      bar.className = 'demo-controls solver-pick';
      buttons = ['ddim', 'deis', 'dpm'].map((k) => {
        const b = document.createElement('button');
        b.textContent = NAME[k];
        b.addEventListener('click', () => { kind = k; draw(); });
        bar.appendChild(b);
        return [k, b];
      });
      el.appendChild(bar);
    }
    const svg = document.createElementNS(NS, 'svg');
    svg.style.cssText = 'display: block; font: 12px sans-serif;';
    el.appendChild(svg);
    const readout = document.createElement('div');
    readout.className = 'rhostep-readout';
    el.appendChild(readout);

    function draw() {
      const W = el.clientWidth;
      if (W < 200) return;
      const narrow = W < 480;
      const LEFT = 40, RIGHT = 12, TOP = 30, PH = narrow ? 190 : 230, HGT = TOP + PH + 50;
      const PW = W - LEFT - RIGHT, XB = LEFT + SQUEEZE * PW;   // pixel of rho_b
      svg.setAttribute('width', W); svg.setAttribute('height', HGT);
      svg.replaceChildren();
      const d = DATA[kind];
      // noise on the left: large rho left
      const sx = (r) => r >= RB
        ? XB - (Math.log(r / RB) / Math.log(RMAX / RB)) * (XB - LEFT)
        : XB + (RB - r) / (RB - RMIN) * (LEFT + PW - XB);
      const sy = (v) => TOP + PH - (v - Y0) / (Y1 - Y0) * PH;
      const line = (pts) => pts.map((p, i) => (i ? 'L' : 'M') + sx(p[0]).toFixed(1) + ',' + sy(p[1]).toFixed(1)).join('');
      // rho samples: dense in the squeezed part in log, linear over the rest
      const rs = (a, b, n) => (a > RB && b > RB) ? range(Math.log(a), Math.log(b), n).map(Math.exp) : range(a, b, n);
      const curve = (f, a, b, n = 80) => (a > RB && b < RB)
        ? [...rs(a, RB, n), ...rs(RB, b, n)].map((r) => [r, f(r)])
        : rs(a, b, n).map((r) => [r, f(r)]);

      // squeezed band, step band
      add(svg, 'rect', { x: LEFT, y: TOP, width: XB - LEFT, height: PH, fill: '#fafafa' });
      add(svg, 'rect', { x: sx(RT), y: TOP, width: sx(RS) - sx(RT), height: PH, fill: '#efefef' });
      add(svg, 'text', { x: (sx(RT) + sx(RS)) / 2, y: TOP + 14, 'text-anchor': 'middle', fill: '#777' }, 'this step');
      add(svg, 'text', { x: (LEFT + XB) / 2, y: TOP + 14, 'text-anchor': 'middle', fill: '#999' }, narrow ? 'squeezed' : 'earlier, squeezed');
      // axes
      add(svg, 'line', { x1: LEFT, y1: TOP + PH, x2: LEFT + PW, y2: TOP + PH, stroke: '#ccc' });
      add(svg, 'line', { x1: LEFT, y1: TOP, x2: LEFT, y2: TOP + PH, stroke: '#ccc' });
      if (Y0 < 0 && Y1 > 0) add(svg, 'line', { x1: LEFT, y1: sy(0), x2: LEFT + PW, y2: sy(0), stroke: '#ddd', 'stroke-dasharray': '3 3' });
      // break mark at rho_b
      add(svg, 'path', { d: `M${XB - 6},${TOP + PH + 5} L${XB - 2},${TOP + PH - 5} M${XB + 2},${TOP + PH + 5} L${XB + 6},${TOP + PH - 5}`, stroke: '#999', fill: 'none' });
      for (const v of [-1, -0.5, 0, 0.5, 1]) {
        if (v < Y0 || v > Y1) continue;
        add(svg, 'text', { x: LEFT - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: '#777' }, fmt(v, 1));
      }
      add(svg, 'text', { x: LEFT + 4, y: TOP - 8, fill: '#444', 'font-style': 'italic', 'font-size': 13 }, 'ε̂');
      // rho ticks: grid points and the trial midpoint
      const tick = (r, label, dash) => {
        add(svg, 'line', { x1: sx(r), y1: TOP, x2: sx(r), y2: TOP + PH, stroke: '#bbb', 'stroke-dasharray': dash || 'none' });
        add(svg, 'text', { x: sx(r), y: TOP + PH + 15, 'text-anchor': 'middle', fill: '#777', 'font-style': 'italic' }, label);
      };
      tick(RT, sub('ρ', 't'));
      tick(RS, sub('ρ', 's'));
      tick(rho(G[K - 1]), '', '3 3');
      tick(rho(G[K - 2]), '', '3 3');
      add(svg, 'text', { x: LEFT, y: TOP + PH + 38, fill: '#999' }, '← noise');
      add(svg, 'text', { x: LEFT + PW, y: TOP + PH + 38, 'text-anchor': 'end', fill: '#999' }, 'data →');
      add(svg, 'text', { x: (LEFT + PW + XB) / 2, y: TOP + PH + 38, 'text-anchor': 'middle', fill: '#444', 'font-style': 'italic' }, 'ρ = σ / α');

      const stepPts = range(RT, RS, 80);
      if (kind === 'exact') {
        const top = stepPts.map((r) => [r, d.ex(r)]);
        add(svg, 'path', { d: line(top) + `L${sx(RS)},${sy(0)}L${sx(RT)},${sy(0)}Z`, fill: '#888', 'fill-opacity': 0.25, stroke: 'none' });
      } else {
        const top = stepPts.map((r) => [r, d.guess(r)]), back = stepPts.map((r) => [r, d.ex(r)]).reverse();
        add(svg, 'path', { d: line(top) + line(back).replace('M', 'L') + 'Z', fill: COL[kind], 'fill-opacity': 0.22, stroke: 'none' });
      }
      // exact curve: gray and thinner in the squeezed part, with a small gap at the break, so the
      // change of scale does not read as a kink of the curve
      const GAP = 4, rL = RB * Math.exp(GAP * Math.log(RMAX / RB) / (XB - LEFT)), rR = RB - GAP * (RB - RMIN) / (LEFT + PW - XB);
      add(svg, 'path', { d: line(curve(d.ex, RMAX, rL, 60)), fill: 'none', stroke: '#888', 'stroke-width': 1.6 });
      add(svg, 'path', { d: line(curve(d.ex, rR, RMIN, 100)), fill: 'none', stroke: COL.exact, 'stroke-width': 2.2 });
      if (kind !== 'exact') {
        const c = COL[kind];
        if (kind === 'deis') add(svg, 'path', { d: line(curve(d.poly, d.rFit, RT, 60)), fill: 'none', stroke: c, 'stroke-width': 1.8, 'stroke-dasharray': '5 4' });
        add(svg, 'path', { d: line(stepPts.map((r) => [r, d.guess(r)])), fill: 'none', stroke: c, 'stroke-width': 2.6 });
        if (kind === 'dpm') tick(d.rm, sub('ρ', 'm'), '2 3');
        d.dots.forEach(([r, v]) => add(svg, 'circle', { cx: sx(r), cy: sy(v), r: 4.5, fill: c, stroke: '#fff', 'stroke-width': 1.2 }));
      } else {
        add(svg, 'circle', { cx: sx(RT), cy: sy(d.ex(RT)), r: 4, fill: COL.exact, stroke: '#fff', 'stroke-width': 1.2 });
      }

      buttons.forEach(([k, b]) => b.setAttribute('aria-pressed', String(k === kind)));
      readout.innerHTML = kind === 'exact'
        ? `Over this step <i>y</i> changes by ${fmtS(d.dyExact)}.`
        : `${NAME[kind]}. Error in <i>y</i> over this step ${fmtS(d.errY)}.`;
    }
    draw();
    let lastW = 0;
    new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
  }
  els.forEach(makeInstance);
})();
