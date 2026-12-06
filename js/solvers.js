// solvers.js: the samplers of sections 3-6, all driven by the exact denoiser of core.js.
// Classic script (globals), like core.js; also loadable in node (module.exports guard).
//
// Notation. alpha_t, sigma_t: the schedule; lambda_t = log(alpha_t / sigma_t), which
// decreases in t. A step goes from t to s < t, so h = lambda_s - lambda_t > 0.
// Grids run from t = 1 down to T_MIN. As in their papers, DDIM and DEIS step on tGrid (uniform in
// t) and DPM-Solver-2 steps on logSnrGrid (uniform in lambda); every solver takes its grid as an
// argument, so other grids can be tried. Each returns the full path: an array of { t, x } points, first { t: 1, x: x1 }, last { t: T_MIN, ... },
// with the number of denoiser calls in path.nfe.
//
// Exponential-integrator form of the probability-flow ODE (dx/dt = alpha' x0hat + sigma' epshat,
// rewritten in lambda with eps-prediction):
//   x_s = (alpha_s / alpha_t) x_t - alpha_s * Int_{lambda_t}^{lambda_s} e^{-lambda} epshat(x_lambda) dlambda.
// The linear part is exact; the solvers differ only in how they approximate epshat inside the
// integral. Check of the sign: for constant epshat the integral is
// alpha_s (e^{-lambda_t} - e^{-lambda_s}) = sigma_s (e^h - 1), which gives DDIM below.
'use strict';

const SV = (typeof module !== 'undefined' && typeof model === 'undefined')
  ? require('./core.js')
  : { model, logSnrGrid, ddpmGrid, T_MIN, gaussRng };

const svAlpha = (t) => SV.model.sch.alpha(t);
const svSigma = (t) => SV.model.sch.sigma(t);
const svLambda = (t) => Math.log(svAlpha(t) / svSigma(t));
const svRho = (t) => svSigma(t) / svAlpha(t);
// d rho / dt = (sigma' alpha - sigma alpha') / alpha^2
const svDRho = (t) => { const a = svAlpha(t); return (SV.model.sch.dsigma(t) * a - svSigma(t) * SV.model.sch.dalpha(t)) / (a * a); };
// n steps uniform in t, from t = 1 down to T_MIN (the grid of DDIM and DEIS)
const tGrid = (n) => Array.from({ length: n + 1 }, (_, k) => 1 - k * (1 - SV.T_MIN) / n);
// t of a given lambda (bisection; lambda decreases in t).
function svTOfLambda(l) {
  let lo = SV.T_MIN, hi = 1;
  for (let i = 0; i < 60; i++) {
    const mid = 0.5 * (lo + hi);
    if (svLambda(mid) > l) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

// ---------------------------------------------------------------- exact reference
// In 1D the probability-flow map is monotone, so it keeps each sample's quantile:
//   x_t = F_t^{-1}(F_1(x1)).
function exactOde(x1, ts) {
  const u = SV.model.cdf(x1, 1);
  return ts.map((t) => ({ t, x: SV.model.quantile(u, t) }));
}

// ---------------------------------------------------------------- DDPM (stochastic)
// Ancestral sampling, the same step as section 1 (demo1.js): with a_ts = a_t / a_s and
// v_ts = sigma_t^2 - a_ts^2 sigma_s^2,
//   x_s = (a_s v_ts / sigma_t^2) x0hat + (a_ts sigma_s^2 / sigma_t^2) x_t + sqrt(v_ts sigma_s^2 / sigma_t^2) z.
// On a grid uniform in t this is exactly core.js ddpmReverse (the c_1 x0hat + c_2 x_i + sqrt(betatilde) z
// form of section 3). grid(n): the time grid, logSnrGrid by default;
// sections 3 and 4 pass ddpmGrid, N steps uniform in t ending at t = 0, the sampler of section 1.
// rng(): a standard normal draw (e.g. gaussRng(seed)).
function ddpmStep(x, t, s, z) {
  const at = svAlpha(t), st = svSigma(t), as = svAlpha(s), ss = svSigma(s);
  const ats = at / as, vts = Math.max(0, st * st - ats * ats * ss * ss);
  const x0 = SV.model.denoise(x, t).x0;
  return (as * vts / (st * st)) * x0 + (ats * ss * ss / (st * st)) * x + Math.sqrt(vts * ss * ss / (st * st)) * z;
}
function ddpm(x1, nSteps, rng, grid = SV.logSnrGrid) {
  const G = grid(nSteps), path = [{ t: G[0], x: x1 }];
  let x = x1;
  for (let n = 0; n < nSteps; n++) { x = ddpmStep(x, G[n], G[n + 1], rng()); path.push({ t: G[n + 1], x }); }
  path.nfe = nSteps;
  return path;
}

// Endpoints only, for many starts at once (section 3's histograms): the same step, with the
// step coefficients and the mixture's per-component constants computed once per grid step
// and the denoiser x0hat = sum_k r_k (mu_k + a tau_k^2 (x - a mu_k) / v_k) inlined (the same
// formula as model.denoise). Returns a Float64Array of x at the grid's last time.
function ddpmEndpoints(x1s, nSteps, rng, grid = SV.logSnrGrid) {
  const G = grid(nSteps), out = Float64Array.from(x1s), C = SV.model.c, K = C.length;
  const am = new Float64Array(K), iv = new Float64Array(K), lc = new Float64Array(K), g = new Float64Array(K);
  const lw = new Float64Array(K);
  for (let n = 0; n < nSteps; n++) {
    const t = G[n], s = G[n + 1];
    const at = svAlpha(t), st = svSigma(t), as = svAlpha(s), ss = svSigma(s);
    const ats = at / as, vts = Math.max(0, st * st - ats * ats * ss * ss);
    const cx0 = as * vts / (st * st), cx = ats * ss * ss / (st * st), cz = Math.sqrt(vts * ss * ss / (st * st));
    for (let k = 0; k < K; k++) {
      const v = at * at * C[k].s * C[k].s + st * st;
      am[k] = at * C[k].mu; iv[k] = 1 / v; lc[k] = Math.log(C[k].w) - 0.5 * Math.log(v); g[k] = at * C[k].s * C[k].s / v;
    }
    for (let i = 0; i < out.length; i++) {
      const x = out[i];
      let m = -Infinity;
      for (let k = 0; k < K; k++) { const d = x - am[k]; lw[k] = lc[k] - 0.5 * d * d * iv[k]; if (lw[k] > m) m = lw[k]; }
      let Z = 0, x0 = 0;
      for (let k = 0; k < K; k++) { const r = Math.exp(lw[k] - m); Z += r; x0 += r * (C[k].mu + g[k] * (x - am[k])); }
      out[i] = cx0 * (x0 / Z) + cx * x + cz * rng();
    }
  }
  return out;
}

// ---------------------------------------------------------------- deterministic solvers
// DDIM (eta = 0), one denoiser call per step:
//   x_s = alpha_s x0hat + sigma_s epshat = (alpha_s / alpha_t) x_t - sigma_s (e^h - 1) epshat.
// First order: epshat is held constant over the step.
function ddimStep(x, t, s) {
  const d = SV.model.denoise(x, t);
  return svAlpha(s) * d.x0 + svSigma(s) * d.eps;
}
function ddim(x1, nfe, grid = tGrid) {
  const G = grid(nfe), path = [{ t: G[0], x: x1 }];
  let x = x1;
  for (let n = 0; n < nfe; n++) { x = ddimStep(x, G[n], G[n + 1]); path.push({ t: G[n + 1], x }); }
  path.nfe = nfe;
  return path;
}

// DPM-Solver-2 (Lu et al. 2022, r = 1/2: midpoint in lambda), two denoiser calls per step:
//   lambda_m = (lambda_t + lambda_s) / 2,
//   u   = (alpha_m / alpha_t) x_t - sigma_m (e^{h/2} - 1) epshat(x_t, t),
//   x_s = (alpha_s / alpha_t) x_t - sigma_s (e^h - 1) epshat(u, m).
// NFE budget: floor(nfe / 2) DPM-Solver-2 steps; an odd budget adds one final DDIM step (the
// grid then has floor(nfe/2) + 1 steps). A single first-order step adds an O(h^2) local error,
// so the global order stays 2. nfe = 1 is one DDIM step. Each step's point carries
// mid: { t, x } (the intermediate u).
function dpmSolver2(x1, nfe, grid = SV.logSnrGrid) {
  const n2 = Math.floor(nfe / 2), steps = n2 + (nfe % 2);
  const G = grid(steps), path = [{ t: G[0], x: x1 }];
  let x = x1;
  for (let n = 0; n < steps; n++) {
    const t = G[n], s = G[n + 1];
    if (n >= n2) { x = ddimStep(x, t, s); path.push({ t: s, x }); continue; }
    const lt = svLambda(t), ls = svLambda(s), h = ls - lt, m = svTOfLambda(lt + h / 2);
    const at = svAlpha(t), am = svAlpha(m), sm = svSigma(m), as = svAlpha(s), ss = svSigma(s);
    const e1 = SV.model.denoise(x, t).eps;
    const u = (am / at) * x - sm * Math.expm1(h / 2) * e1;
    const e2 = SV.model.denoise(u, m).eps;
    x = (as / at) * x - ss * Math.expm1(h) * e2;
    path.push({ t: s, x, mid: { t: m, x: u } });
  }
  path.nfe = nfe;
  return path;
}

// psi_j(h) = Int_0^1 e^{-h v} v^j dv, exactly: a power series for small h, else the
// recursion psi_j = (j psi_{j-1} - e^{-h}) / h from psi_0 = (1 - e^{-h}) / h.
function svPsi(j, h) {
  if (h < 1) {
    let sum = 0, term = 1;   // term = (-h)^k / k!
    for (let k = 0; k < 40; k++) { sum += term / (j + k + 1); term *= -h / (k + 1); }
    return sum;
  }
  let p = -Math.expm1(-h) / h;
  for (let i = 1; i <= j; i++) p = (i * p - Math.exp(-h)) / h;
  return p;
}

// DEIS (Zhang & Chen 2022), one denoiser call per step. epshat over the step is the
// Lagrange polynomial through the last q values. fit = 't' (the default, tAB-DEIS of the paper):
// a polynomial in t, integrated against the known weight, see deisWeightsT below.
// fit = 'lambda': a polynomial in lambda (q = order, fewer while warming up:
// step n uses min(order, n + 1) points, so step 0 is DDIM). With tau = lambda - lambda_t and
// nodes tau_i <= 0 (the current point and earlier ones),
//   x_s = (alpha_s / alpha_t) x_t - alpha_s e^{-lambda_t} sum_i w_i eps_i,
//   w_i = Int_0^h e^{-tau} L_i(tau) dtau = sum_j c_ij h^{j+1} psi_j(h),
// where c_ij are the monomial coefficients of the Lagrange basis L_i. The integral is exact
// (closed form; no quadrature). Fitting in lambda rather than t: the original fits in t; in
// lambda the order-1 case is exactly DDIM.
function deisWeights(nodes, h) {
  const q = nodes.length, psi = Array.from({ length: q }, (_, j) => svPsi(j, h));
  return nodes.map((ti, i) => {
    let c = [1], den = 1;   // product of (tau - tau_j) over j != i, as monomial coefficients
    nodes.forEach((tj, j) => {
      if (j === i) return;
      const nc = new Array(c.length + 1).fill(0);
      c.forEach((v, k) => { nc[k + 1] += v; nc[k] -= tj * v; });
      c = nc;
      den *= ti - tj;
    });
    return c.reduce((acc, v, j) => acc + v * Math.pow(h, j + 1) * psi[j], 0) / den;
  });
}
// fit = 't': with rho = sigma / alpha and y = x / alpha the step is
//   y_s = y_t + Int_{rho_t}^{rho_s} P(t(rho)) drho = y_t + sum_i w_i eps_i,
//   w_i = Int_t^s L_i(tau) rho'(tau) dtau,
// computed by composite 8-point Gauss-Legendre quadrature (16 panels, in v = sqrt(tau); checked
// against 1024 panels and Simpson in scripts/verify.js).
// With one point w = rho_s - rho_t, which is DDIM.
const GL8 = [[0.1834346424956498, 0.3626837833783620], [0.5255324099163290, 0.3137066458778873],
  [0.7966664774136267, 0.2223810344533745], [0.9602898564975363, 0.1012285362903763]];
// Near t = 0, sigma_t and rho grow like sqrt(t), so rho' is steep there. The quadrature runs in
// v = sqrt(tau) (tau = v^2, dtau = 2 v dv), where the integrand is smooth.
function deisWeightsT(nodes, t, s, panels = 16) {
  const q = nodes.length, w = new Array(q).fill(0), v0 = Math.sqrt(t), d = (Math.sqrt(s) - v0) / panels;
  const L = (i, tau) => nodes.reduce((f, tj, j) => (j === i ? f : f * (tau - tj) / (nodes[i] - tj)), 1);
  for (let p = 0; p < panels; p++) {
    const c = v0 + (p + 0.5) * d;
    for (const [xg, wg] of GL8) for (const sg of [-1, 1]) {
      const v = c + sg * xg * d / 2, tau = v * v, f = wg * (d / 2) * svDRho(tau) * 2 * v;
      for (let i = 0; i < q; i++) w[i] += f * L(i, tau);
    }
  }
  return w;
}
// One DEIS update from x_t with the values hist = [{ t, l, e }] (most recent first).
function deisUpdate(x, t, s, hist, fit) {
  const at = svAlpha(t), as = svAlpha(s);
  if (fit === 'lambda') {
    const lt = svLambda(t), w = deisWeights(hist.map((p) => p.l - lt), svLambda(s) - lt);
    return (as / at) * x - as * Math.exp(-lt) * hist.reduce((acc, p, i) => acc + w[i] * p.e, 0);
  }
  const w = deisWeightsT(hist.map((p) => p.t), t, s);
  return as * (x / at + hist.reduce((acc, p, i) => acc + w[i] * p.e, 0));
}
function deis(x1, nfe, order = 3, { grid = tGrid, fit = 't' } = {}) {
  const G = grid(nfe), path = [{ t: G[0], x: x1 }];
  const hist = [];   // { t, l: lambda, e: eps }, most recent first
  let x = x1;
  for (let n = 0; n < nfe; n++) {
    const t = G[n], s = G[n + 1];
    hist.unshift({ t, l: svLambda(t), e: SV.model.denoise(x, t).eps });
    if (hist.length > order) hist.pop();
    x = deisUpdate(x, t, s, hist, fit);
    path.push({ t: s, x });
  }
  path.nfe = nfe;
  return path;
}

// ---------------------------------------------------------------- endpoints of many starts
// The same three solvers for many starts at once (section 6): the grid, the step
// coefficients and the DEIS weights are computed once per step instead of once per start.
// Same grids and arithmetic as ddim / dpmSolver2 / deis above (checked equal in node). Returns a
// Float64Array of x at T_MIN.
const svEps = (x, t) => SV.model.denoise(x, t).eps;
function ddimEndpoints(x1s, nfe, grid = tGrid) {
  const G = grid(nfe), out = Float64Array.from(x1s);
  for (let n = 0; n < nfe; n++) {
    const t = G[n], s = G[n + 1], as = svAlpha(s), ss = svSigma(s);
    for (let i = 0; i < out.length; i++) { const d = SV.model.denoise(out[i], t); out[i] = as * d.x0 + ss * d.eps; }
  }
  return out;
}
function dpmSolver2Endpoints(x1s, nfe, grid = SV.logSnrGrid) {
  const n2 = Math.floor(nfe / 2), steps = n2 + (nfe % 2);
  const G = grid(steps), out = Float64Array.from(x1s);
  for (let n = 0; n < steps; n++) {
    const t = G[n], s = G[n + 1];
    if (n >= n2) {
      const as = svAlpha(s), ss = svSigma(s);
      for (let i = 0; i < out.length; i++) { const d = SV.model.denoise(out[i], t); out[i] = as * d.x0 + ss * d.eps; }
      continue;
    }
    const lt = svLambda(t), ls = svLambda(s), h = ls - lt, m = svTOfLambda(lt + h / 2);
    const at = svAlpha(t), am = svAlpha(m), sm = svSigma(m), as = svAlpha(s), ss = svSigma(s);
    const cm = sm * Math.expm1(h / 2), cs = ss * Math.expm1(h);
    for (let i = 0; i < out.length; i++) {
      const x = out[i], u = (am / at) * x - cm * svEps(x, t);
      out[i] = (as / at) * x - cs * svEps(u, m);
    }
  }
  return out;
}
function deisEndpoints(x1s, nfe, order = 3, { grid = tGrid, fit = 't' } = {}) {
  const G = grid(nfe), out = Float64Array.from(x1s), M = out.length;
  const hist = [];   // { t, l: lambda, e: Float64Array of eps per start }, most recent first
  for (let n = 0; n < nfe; n++) {
    const t = G[n], s = G[n + 1], lt = svLambda(t);
    const e = new Float64Array(M);
    for (let i = 0; i < M; i++) e[i] = svEps(out[i], t);
    hist.unshift({ t, l: lt, e });
    if (hist.length > order) hist.pop();
    const at = svAlpha(t), as = svAlpha(s);
    // x_s = a x_t - c sum_j w_j eps_j, with a and c from the fit variable
    let w, a, c;
    if (fit === 'lambda') { w = deisWeights(hist.map((p) => p.l - lt), svLambda(s) - lt); a = as / at; c = as * Math.exp(-lt); }
    else { w = deisWeightsT(hist.map((p) => p.t), t, s); a = as / at; c = -as; }
    for (let i = 0; i < M; i++) {
      let acc = 0;
      for (let j = 0; j < hist.length; j++) acc += w[j] * hist[j].e[i];
      out[i] = a * out[i] - c * acc;
    }
  }
  return out;
}

// ---------------------------------------------------------------- distribution error
// W1 between samples and p_data with the exact cdf: Int |F_n(x) - F(x)| dx, trapezoid with
// dx <= 0.002 over [min, max] of the samples and of p_data's support (taken as [-6, 6]; p_data
// has mass < 1e-20 outside), so far-out samples (few-step DPM-Solver-2 reaches |x| ~ 13) count fully.
function w1ToData(samples) {
  const xs = Float64Array.from(samples).sort();
  const lo = Math.min(-6, xs[0]), hi = Math.max(6, xs[xs.length - 1]);
  const n = Math.ceil((hi - lo) / 0.002) + 1, dx = (hi - lo) / (n - 1);
  let k = 0, sum = 0, prev = 0;
  for (let i = 0; i < n; i++) {
    const x = lo + i * dx;
    while (k < xs.length && xs[k] <= x) k++;
    const d = Math.abs(k / xs.length - SV.model.cdf(x, 0));
    if (i) sum += 0.5 * (d + prev) * dx;
    prev = d;
  }
  return sum;
}

if (typeof module !== 'undefined') {
  module.exports = { exactOde, ddpm, ddpmStep, ddpmEndpoints, ddim, ddimStep, dpmSolver2, deis, deisWeights,
    deisWeightsT, deisUpdate, tGrid, svRho, svDRho,
    ddimEndpoints, dpmSolver2Endpoints, deisEndpoints,
    w1ToData, svLambda, svTOfLambda, svPsi };
}
