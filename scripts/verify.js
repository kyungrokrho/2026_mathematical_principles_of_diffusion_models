// verify.js: numeric checks of the samplers in js/solvers.js, run in node (no dependencies):
//   node scripts/verify.js
// Prints (1) sanity checks: exact ODE (quantile map) vs RK4, DEIS weights vs quadrature,
// path vs batched solvers, W1 of the exact ODE; (2) the error-vs-NFE table of section 6 (DDIM and
// DEIS on a grid uniform in t, DPM-Solver-2 on a grid uniform in lambda)
// (mean |x0_solver - x0_exact| over the 2000 p_1 quantile starts, and W1 to p_data);
// (3) measured orders of convergence.
'use strict';
const path = require('path');
const C = require(path.join(__dirname, '..', 'js', 'core.js'));
const S = require(path.join(__dirname, '..', 'js', 'solvers.js'));
const { model, T_MIN, rk4Step, quantileSamples } = C;

const fmt = (v) => v.toExponential(2);
const sch = model.sch;

console.log('Setup');
console.log(`  alpha_1 = ${sch.alpha(1).toFixed(4)}, sigma_1 = ${sch.sigma(1).toFixed(4)}, u_max = ${sch.uMax.toFixed(4)}`);
console.log(`  lambda(1) = ${S.svLambda(1).toFixed(3)}, lambda(T_MIN = ${T_MIN}) = ${S.svLambda(T_MIN).toFixed(3)}`);

// ---------------------------------------------------------------- sanity checks
console.log('\nSanity checks');

// (a) denoiser identity alpha x0hat + sigma epshat = x
let idErr = 0;
for (const t of [0.01, 0.3, 0.7, 1]) for (let x = -4; x <= 4; x += 0.25) {
  const d = model.denoise(x, t);
  idErr = Math.max(idErr, Math.abs(d.a * d.x0 + d.s * d.eps - x));
}
console.log(`  max |alpha x0hat + sigma epshat - x|            = ${fmt(idErr)}`);

// (b) exact ODE x_t = F_t^{-1}(F_1(x1)) vs RK4 on dx/dt = alpha' x0hat + sigma' epshat
{
  const nRk = 4000, h = -(1 - T_MIN) / nRk;
  let maxE = 0;
  for (const x1 of [-2.5, -1.2, -0.3, 0, 0.5, 1.1, 2.0, 2.8]) {
    let x = x1, t = 1;
    for (let i = 0; i < nRk; i++) { x = rk4Step(model, x, t, h); t += h; }
    const ex = S.exactOde(x1, [T_MIN])[0].x;
    maxE = Math.max(maxE, Math.abs(x - ex));
  }
  console.log(`  exact ODE vs RK4 (${nRk} steps), 8 starts, max |diff| = ${fmt(maxE)}`);
}

// (c) DEIS weights (closed form) vs composite Simpson quadrature of Int_0^h e^{-tau} L_i(tau) dtau
{
  let maxE = 0;
  const cases = [[[0], 0.3], [[0, -0.5], 0.5], [[0, -0.4, -0.8], 0.4], [[0, -1.2, -2.5], 2.5], [[0, -3], 4]];
  for (const [nodes, h] of cases) {
    const w = S.deisWeights(nodes, h);
    nodes.forEach((ti, i) => {
      const L = (tau) => nodes.reduce((p, tj, j) => (j === i ? p : p * (tau - tj) / (ti - tj)), 1);
      const n = 2000, dx = h / n;
      let q = 0;
      for (let k = 0; k <= n; k++) {
        const c = k === 0 || k === n ? 1 : k % 2 ? 4 : 2;
        q += c * Math.exp(-k * dx) * L(k * dx);
      }
      q *= dx / 3;
      maxE = Math.max(maxE, Math.abs(q - w[i]));
    });
  }
  console.log(`  DEIS weights vs Simpson quadrature, max |diff|  = ${fmt(maxE)}`);
}

// (c2) DEIS weights in t (Gauss-Legendre) vs composite Simpson of Int_t^s L_i(tau) rho'(tau) dtau, both in v = sqrt(tau)
{
  let maxE = 0;
  for (const n of [4, 10, 40]) {
    const G = S.tGrid(n);
    for (let k = 2; k < n; k++) {
      const nodes = [G[k], G[k - 1], G[k - 2]], t = G[k], s = G[k + 1], w = S.deisWeightsT(nodes, t, s);
      nodes.forEach((ti, i) => {
        const L = (tau) => nodes.reduce((p, tj, j) => (j === i ? p : p * (tau - tj) / (ti - tj)), 1);
        // Simpson in v = sqrt(tau), where the integrand L(v^2) rho'(v^2) 2v is smooth
        const m = 4000, v0 = Math.sqrt(t), dv = (Math.sqrt(s) - v0) / m;
        let q = 0;
        for (let j = 0; j <= m; j++) { const c = j === 0 || j === m ? 1 : j % 2 ? 4 : 2, v = v0 + j * dv; q += c * L(v * v) * S.svDRho(v * v) * 2 * v; }
        maxE = Math.max(maxE, Math.abs(q * dv / 3 - w[i]));
      });
    }
  }
  console.log(`  DEIS weights in t vs Simpson, max |diff|       = ${fmt(maxE)}`);
}

// (d) path solvers and batched endpoint solvers agree
const M = 2000;
const X1 = Float64Array.from(quantileSamples(model, M, 1));
const EX = X1.map((x) => model.quantile(model.cdf(x, 1), T_MIN));
{
  let maxE = 0;
  const xs = Array.from(X1).filter((_, i) => i % 200 === 0);
  for (const n of [3, 7, 20]) {
    const pairs = [
      [S.ddimEndpoints(xs, n), xs.map((x) => S.ddim(x, n).at(-1).x)],
      [S.dpmSolver2Endpoints(xs, n), xs.map((x) => S.dpmSolver2(x, n).at(-1).x)],
      [S.deisEndpoints(xs, n, 3), xs.map((x) => S.deis(x, n, 3).at(-1).x)],
    ];
    for (const [a, b] of pairs) a.forEach((v, i) => { maxE = Math.max(maxE, Math.abs(v - b[i])); });
  }
  console.log(`  batched vs per-path solvers, max |diff|         = ${fmt(maxE)}`);
}

// (e) W1 of the exact ODE endpoints (should be ~0: only the 2000-quantile discretization)
console.log(`  W1(exact ODE endpoints, p_data)                 = ${fmt(S.w1ToData(EX))}`);

// ---------------------------------------------------------------- error vs NFE
// DDIM and DEIS on the grid uniform in t (DEIS fits in t), DPM-Solver-2 on the grid uniform in lambda
const NFES = [4, 6, 8, 10, 12, 16, 20, 40, 80, 160];
const SOLVERS = [
  ['DDIM', (x, n) => S.ddimEndpoints(x, n)],
  ['DEIS-2', (x, n) => S.deisEndpoints(x, n, 2)],
  ['DEIS-3', (x, n) => S.deisEndpoints(x, n, 3)],
  ['DPM-Solver-2', (x, n) => S.dpmSolver2Endpoints(x, n)],
];
const err = {}, w1 = {};
for (const [name, run] of SOLVERS) {
  err[name] = []; w1[name] = [];
  for (const n of NFES) {
    const ends = run(X1, n);
    let e = 0;
    for (let j = 0; j < M; j++) e += Math.abs(ends[j] - EX[j]);
    err[name].push(e / M);
    w1[name].push(S.w1ToData(ends));
  }
}
const pad = (s, w) => String(s).padStart(w);
const table = (title, data) => {
  console.log(`\n${title}`);
  console.log('| NFE | ' + SOLVERS.map(([n]) => n).join(' | ') + ' |');
  console.log('|---:|' + SOLVERS.map(() => '---:').join('|') + '|');
  NFES.forEach((n, i) => console.log(`| ${pad(n, 3)} | ` + SOLVERS.map(([k]) => fmt(data[k][i])).join(' | ') + ' |'));
};
table('Mean |x0_solver - x0_exact| over 2000 p_1 quantile starts', err);
table('W1(solver endpoints, p_data)', w1);

// ---------------------------------------------------------------- orders
console.log('\nMeasured order  p = -log(e2/e1) / log(n2/n1)');
const order = (k, a, b) => {
  const i = NFES.indexOf(a), j = NFES.indexOf(b);
  return -Math.log(err[k][j] / err[k][i]) / Math.log(b / a);
};
for (const [k] of SOLVERS) {
  console.log(`  ${k.padEnd(13)} 20->40: ${order(k, 20, 40).toFixed(2)}   40->80: ${order(k, 40, 80).toFixed(2)}   80->160: ${order(k, 80, 160).toFixed(2)}`);
}
