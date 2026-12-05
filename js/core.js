// core.js — exact math for a 1D Gaussian-mixture "data distribution".
//
// Forward kernel:  x_t = alpha_t * x0 + sigma_t * eps,   eps ~ N(0, 1)
// Data:            p_0(x) = sum_k w_k N(x; mu_k, s_k^2)
// Then every marginal is again a GMM:
//                  p_t(x) = sum_k w_k N(x; alpha_t mu_k, alpha_t^2 s_k^2 + sigma_t^2)
// and the optimal denoisers E[x0 | x_t], E[eps | x_t] are closed-form.
// These exact "oracles" stand in for a trained network, so every error we
// see later comes from the numerical solver alone.
'use strict';

const SQRT2PI = Math.sqrt(2 * Math.PI);

// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
function erf(x) {
  const sgn = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return sgn * y;
}
const normCdf = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
const normPdf = (x, m, v) => Math.exp(-0.5 * (x - m) * (x - m) / v) / (SQRT2PI * Math.sqrt(v));

// ---------------------------------------------------------------- schedules
// Each schedule gives alpha_t, sigma_t on t in [0, 1] and their time derivatives.
const SCHEDULES = {
  vp: {
    label: 'VP (DDPM, linear β)',
    bmin: 0.1, bmax: 20,
    alpha(t) { return Math.exp(-0.25 * t * t * (this.bmax - this.bmin) - 0.5 * t * this.bmin); },
    sigma(t) { const a = this.alpha(t); return Math.sqrt(Math.max(0, 1 - a * a)); },
    dalpha(t) { return -0.5 * (this.bmin + t * (this.bmax - this.bmin)) * this.alpha(t); },
    // sigma^2 = 1 - alpha^2  =>  sigma' = -alpha alpha' / sigma
    dsigma(t) { const s = this.sigma(t); return -this.alpha(t) * this.dalpha(t) / s; },
  },
  // Cosine schedule (Nichol & Dhariwal), s = 0.008, truncated: time is rescaled inside the
  // cosine, u = t * uMax, so that alpha_1 = ALPHA_END instead of 0 (beta(t) then stays
  // finite at t = 1):
  //   alpha_t = f(u) / f(0),   f(u) = cos((u + s)/(1 + s) * pi/2).
  // p_1 is then close to, but not exactly, N(0, 1).
  cosine: {
    label: 'VP (cosine, truncated)',
    s: 0.008,
    alphaEnd: 0.08,
    get uMax() {   // solve f(uMax) / f(0) = alphaEnd
      const s = this.s;
      return (this._uMax ??= (1 + s) * (2 / Math.PI) * Math.acos(this.alphaEnd * this.f(0)) - s);
    },
    f(u) { return Math.cos((u + this.s) / (1 + this.s) * Math.PI / 2); },
    alpha(t) { return this.f(t * this.uMax) / this.f(0); },
    sigma(t) { const a = this.alpha(t); return Math.sqrt(Math.max(0, 1 - a * a)); },
    dalpha(t) {
      const c = Math.PI / 2 / (1 + this.s);
      return -this.uMax * c * Math.sin((t * this.uMax + this.s) / (1 + this.s) * Math.PI / 2) / this.f(0);
    },
    dsigma(t) { const s = this.sigma(t); return -this.alpha(t) * this.dalpha(t) / s; },
  },
  fm: {
    label: 'Flow matching (α = 1−t, σ = t)',
    alpha(t) { return 1 - t; },
    sigma(t) { return t; },
    dalpha() { return -1; },
    dsigma() { return 1; },
  },
};

// ---------------------------------------------------------------- data
// The one data distribution used by every demo on this page:
// p_0(x) = 0.6 N(-1.8, 0.35^2) + 0.25 N(0.3, 0.2^2) + 0.15 N(2.2, 0.1^2):
// a heavy mode on the left, a medium one in the middle, a narrow light one on the right.
// Every demo uses the truncated cosine VP schedule (alpha_1 = 0.08), so p_1 is close to N(0, 1).
const DATA = {
  weights: [0.6, 0.25, 0.15],
  means: [-1.8, 0.3, 2.2],
  stds: [0.35, 0.2, 0.1],
};
const DATA_COMPS = DATA.weights.map((w, k) => ({ w, mu: DATA.means[k], s: DATA.stds[k] }));

// ---------------------------------------------------------------- the model
class GMMDiffusion {
  constructor(schedule, comps) {
    this.sch = schedule;
    this.c = comps;
  }

  // marginal density p_t(x)
  pdf(x, t) {
    const a = this.sch.alpha(t), s = this.sch.sigma(t);
    let p = 0;
    for (const c of this.c) p += c.w * normPdf(x, a * c.mu, a * a * c.s * c.s + s * s);
    return p;
  }

  // one component's contribution  w_k N(x; a mu_k, v_k)
  compPdf(k, x, t) {
    const a = this.sch.alpha(t), s = this.sch.sigma(t), c = this.c[k];
    return c.w * normPdf(x, a * c.mu, a * a * c.s * c.s + s * s);
  }

  cdf(x, t) {
    const a = this.sch.alpha(t), s = this.sch.sigma(t);
    let F = 0;
    for (const c of this.c) F += c.w * normCdf((x - a * c.mu) / Math.sqrt(a * a * c.s * c.s + s * s));
    return F;
  }

  quantile(u, t) {
    let lo = -15, hi = 15;
    for (let i = 0; i < 60; i++) {
      const mid = 0.5 * (lo + hi);
      if (this.cdf(mid, t) < u) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  // Exact denoiser at (x, t):
  //   r_k   = P(component k | x_t)                      (posterior responsibility)
  //   x0hat = E[x0 | x_t]  = sum_k r_k (mu_k + a s_k^2 (x - a mu_k) / v_k)
  //   epshat= E[eps | x_t] = sum_k r_k  sigma (x - a mu_k) / v_k
  //   score = d/dx log p_t = -sum_k r_k (x - a mu_k) / v_k  = -epshat / sigma
  // Identity check: a*x0hat + sigma*epshat = x.
  denoise(x, t) {
    const a = this.sch.alpha(t), s = this.sch.sigma(t);
    const K = this.c.length;
    const lw = new Array(K), r = new Array(K);
    let m = -Infinity;
    for (let k = 0; k < K; k++) {
      const c = this.c[k], v = a * a * c.s * c.s + s * s, d = x - a * c.mu;
      lw[k] = Math.log(c.w) - 0.5 * Math.log(v) - 0.5 * d * d / v;
      if (lw[k] > m) m = lw[k];
    }
    let Z = 0;
    for (let k = 0; k < K; k++) { r[k] = Math.exp(lw[k] - m); Z += r[k]; }
    let x0 = 0, eps = 0, score = 0;
    for (let k = 0; k < K; k++) {
      r[k] /= Z;
      const c = this.c[k], v = a * a * c.s * c.s + s * s, d = x - a * c.mu;
      x0 += r[k] * (c.mu + a * c.s * c.s * d / v);
      eps += r[k] * s * d / v;
      score -= r[k] * d / v;
    }
    return { x0, eps, score, r, a, s };
  }

  // Probability-flow ODE velocity.
  // Differentiate x_t = a x0 + sigma eps in t and replace (x0, eps) by their
  // conditional expectations:   dx/dt = a'(t) x0hat + sigma'(t) epshat.
  // This equals the usual form  f(t) x - (1/2) g(t)^2 score.
  velocity(x, t) {
    const d = this.denoise(x, t);
    return this.sch.dalpha(t) * d.x0 + this.sch.dsigma(t) * d.eps;
  }
}

// ---------------------------------------------------------------- integrators
const T_MAX = 1.0;
const T_MIN = 1e-3; // stop just above 0, as practical samplers do

function rk4Step(model, x, t, h) {
  const k1 = model.velocity(x, t);
  const k2 = model.velocity(x + 0.5 * h * k1, t + 0.5 * h);
  const k3 = model.velocity(x + 0.5 * h * k2, t + 0.5 * h);
  const k4 = model.velocity(x + h * k3, t + h);
  return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
}

// High-accuracy reference: integrate many particles from t = T_MAX down to T_MIN,
// storing positions at K+1 equally spaced snapshot times.
function referenceFlow(model, xStart, K = 100, sub = 8) {
  const ts = [];
  const X = [];
  let cur = Float64Array.from(xStart);
  const dt = (T_MAX - T_MIN) / K;
  for (let k = 0; k <= K; k++) {
    const t = T_MAX - k * dt;
    ts.push(t);
    X.push(Float64Array.from(cur));
    if (k === K) break;
    const h = -dt / sub;
    for (let i = 0; i < cur.length; i++) {
      let x = cur[i], tt = t;
      for (let j = 0; j < sub; j++) { x = rk4Step(model, x, tt, h); tt += h; }
      cur[i] = x;
    }
  }
  return { ts, X };
}

// Plain Euler on the PF-ODE over a given decreasing time grid. Returns paths[i][n].
function eulerFlow(model, xStart, grid) {
  return xStart.map((x0) => {
    const path = [x0];
    let x = x0;
    for (let n = 0; n + 1 < grid.length; n++) {
      const t = grid[n], h = grid[n + 1] - t; // h < 0
      x = x + h * model.velocity(x, t);
      path.push(x);
    }
    return path;
  });
}

// Seeded uniform generator on [0, 1) (mulberry32), so the demos' random draws are reproducible.
function uniformRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let r = Math.imul(a ^ (a >>> 15), 1 | a);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}
// Seeded standard-normal generator (uniformRng + Box-Muller).
function gaussRng(seed) {
  const u = uniformRng(seed);
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

function linspace(a, b, n) {
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = a + (b - a) * i / (n - 1);
  return out;
}

// Stratified "samples" from p_t: the (i+0.5)/n quantiles. Deterministic, so the
// pictures do not flicker between redraws.
function quantileSamples(model, n, t) {
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = model.quantile((i + 0.5) / n, t);
  return out;
}

// Shared exact model: DATA under the truncated cosine VP schedule.
const model = new GMMDiffusion(SCHEDULES.cosine, DATA_COMPS);

// Time grid of n steps from t = 1 down to T_MIN (n + 1 points, decreasing), uniform in
// log-SNR  lambda(t) = log(alpha_t / sigma_t). Steps are small near both ends: paths leave
// or reach t = 1 gradually instead of jumping. lambda is inverted by bisection.
function logSnrGrid(n, sch = model.sch) {
  const lambda = (t) => Math.log(sch.alpha(t) / sch.sigma(t));
  const tOf = (l) => {
    let lo = T_MIN, hi = 1;
    for (let i = 0; i < 60; i++) {
      const mid = 0.5 * (lo + hi);
      if (lambda(mid) > l) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
  };
  const L1 = lambda(1), L0 = lambda(T_MIN);
  return Array.from({ length: n + 1 }, (_, k) => (k === 0 ? 1 : k === n ? T_MIN : tOf(L1 + (L0 - L1) * k / n)));
}

// DDPM (Ho et al. 2020) on N steps uniform in t: t_i = i / N, i = 0..N, returned from t = 1
// down to t = 0 (N + 1 points, decreasing). Per step, with abar_i = alpha_{t_i}^2,
//   a_i = abar_i / abar_{i-1},  beta_i = 1 - a_i,
// so the forward chain x_i = sqrt(a_i) x_{i-1} + sqrt(beta_i) z has the marginals of the
// continuous schedule. The 3D plots start at T_MIN, so they draw t = 0 at T_MIN (ddpmDrawT).
function ddpmGrid(n) {
  return Array.from({ length: n + 1 }, (_, k) => (n - k) / n);
}
const ddpmDrawT = (t) => Math.max(t, T_MIN);

// One forward step t_{i-1} -> t_i (DDPM eq. 2): x_i = sqrt(a_i) x_{i-1} + sqrt(1 - a_i) z.
function ddpmForward(x, tPrev, t, z, sch = model.sch) {
  const ai = (sch.alpha(t) / sch.alpha(tPrev)) ** 2;
  return Math.sqrt(ai) * x + Math.sqrt(Math.max(0, 1 - ai)) * z;
}

// One reverse step t_i -> t_{i-1} (DDPM Algorithm 2) with the noise prediction epshat:
//   x_{i-1} = (x_i - beta_i / sqrt(1 - abar_i) * epshat) / sqrt(a_i) + sigma_i z,
//   sigma_i^2 = betatilde_i = (1 - abar_{i-1}) / (1 - abar_i) * beta_i  (0 on the last step).
// With the exact epshat this is the exact posterior p(x_{i-1} | x_i, x0 = x0hat) step.
function ddpmReverse(x, t, tPrev, epshat, z, sch = model.sch) {
  const abar = sch.alpha(t) ** 2, abarPrev = sch.alpha(tPrev) ** 2;
  const ai = abar / abarPrev, beta = 1 - ai;
  const sig2 = Math.max(0, (1 - abarPrev) / (1 - abar) * beta);
  return (x - beta / Math.sqrt(1 - abar) * epshat) / Math.sqrt(ai) + Math.sqrt(sig2) * z;
}

if (typeof module !== 'undefined') {
  module.exports = { erf, normCdf, normPdf, SCHEDULES, DATA, DATA_COMPS, GMMDiffusion, model,
    T_MAX, T_MIN, rk4Step, referenceFlow, eulerFlow, uniformRng, gaussRng, linspace, logSnrGrid, quantileSamples,
    ddpmGrid, ddpmDrawT, ddpmForward, ddpmReverse };
}
