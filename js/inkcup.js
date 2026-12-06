// inkcup.js: Fig. 11 (section 4), a drop of ink spreading in a cup, seen from above.
// Classic script, no dependencies. Two canvases share one t in [0, 1].
//   Microscopic: single ink particles, x_t = x_0 + sqrt(2D) W_t (seeded Brownian paths).
//   Macroscopic: the density p_t of the 2D heat equation, its velocity v = -D grad log p_t as
//   arrows, and tracer dots that start at the same x_0 and follow dx/dt = v.
// Model (cup units, cup radius 1): c_0 is a mixture of 3 small Gaussian blobs with std S0;
// under the heat equation dc/dt = D Laplacian c each blob keeps its mean and its variance
// grows to S0^2 + 2 D t. With equal blob widths, v(x, t) = D (x - sum_k r_k m_k) / s_t^2,
// r_k the posterior weight of blob k at x.
// Everything along t is precomputed on a grid of F frames; a frame only interpolates and draws
// (the density image is 96 x 96 Gaussians, well under a millisecond).
(function () {
  const micro = document.getElementById('inkcup-micro');
  const macro = document.getElementById('inkcup-macro');
  if (!micro || !macro) return;
  const slider = document.getElementById('inkcup-t'), tval = document.getElementById('inkcup-tval');
  const playBtn = document.getElementById('inkcup-play');

  // ---- model ----
  const D = 0.035, S0 = 0.06;
  const M = [[-0.13, 0.07], [0.11, -0.07], [0.05, 0.19]], W = [0.45, 0.35, 0.2];
  const s2 = (t) => S0 * S0 + 2 * D * t;
  function density(x, y, t) {
    const v = s2(t);
    let c = 0;
    for (let k = 0; k < 3; k++) { const dx = x - M[k][0], dy = y - M[k][1]; c += W[k] * Math.exp(-(dx * dx + dy * dy) / (2 * v)); }
    return c / (2 * Math.PI * v);
  }
  function velocity(x, y, t) {   // v = -D grad log c
    const v = s2(t);
    let z = 0, mx = 0, my = 0;
    for (let k = 0; k < 3; k++) {
      const dx = x - M[k][0], dy = y - M[k][1], r = W[k] * Math.exp(-(dx * dx + dy * dy) / (2 * v));
      z += r; mx += r * M[k][0]; my += r * M[k][1];
    }
    if (z < 1e-300) return [0, 0];
    return [D * (x - mx / z) / v, D * (y - my / z) / v];
  }

  // ---- seeded randomness (mulberry32 + Box-Muller) ----
  let seed = 7;
  const rand = () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let r = Math.imul(seed ^ (seed >>> 15), 1 | seed); r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r; return ((r ^ (r >>> 14)) >>> 0) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());

  // ---- precompute paths on F + 1 frames ----
  const P = 180, F = 300, DT = 1 / F, SUB = 8, HL = 0;   // HL: the highlighted particle
  const bx = new Float32Array(P * (F + 1)), by = new Float32Array(P * (F + 1));   // Brownian
  const fx = new Float32Array(P * (F + 1)), fy = new Float32Array(P * (F + 1));   // flow tracers
  const step = Math.sqrt(2 * D * DT);
  for (let p = 0; p < P; p++) {
    let k = 0;
    const u = rand();
    if (u > W[0]) k = u > W[0] + W[1] ? 2 : 1;
    let x = M[k][0] + S0 * gauss(), y = M[k][1] + S0 * gauss();
    if (p === HL) { x = M[1][0] + 1.2 * S0; y = M[1][1] - 0.6 * S0; }   // a visible start at the drop's edge
    bx[p * (F + 1)] = fx[p * (F + 1)] = x;
    by[p * (F + 1)] = fy[p * (F + 1)] = y;
    let a = x, b = y;
    for (let f = 1; f <= F; f++) {
      a += step * gauss(); b += step * gauss();
      bx[p * (F + 1) + f] = a; by[p * (F + 1) + f] = b;
    }
    // tracer: RK4, SUB substeps per frame
    a = x; b = y;
    const h = DT / SUB;
    for (let f = 0; f < F; f++) {
      for (let j = 0; j < SUB; j++) {
        const t = (f * SUB + j) * h;
        const k1 = velocity(a, b, t), k2 = velocity(a + h / 2 * k1[0], b + h / 2 * k1[1], t + h / 2);
        const k3 = velocity(a + h / 2 * k2[0], b + h / 2 * k2[1], t + h / 2), k4 = velocity(a + h * k3[0], b + h * k3[1], t + h);
        a += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
        b += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      }
      fx[p * (F + 1) + f + 1] = a; fy[p * (F + 1) + f + 1] = b;
    }
  }

  // ---- drawing ----
  const INK = '#222', HLC = '#0072B2', ARROW = '#D55E00', RIM = '#9a9a9a';
  const TRAIL = 10;            // frames in a micro trail
  const IMG = 96, C_REF = 5;   // density image size; darkness = 1 - exp(-c / C_REF)
  const img = document.createElement('canvas');
  img.width = img.height = IMG;
  const ictx = img.getContext('2d'), idata = ictx.createImageData(IMG, IMG);
  const AG = 13, A_K = 0.35, A_MAX = 0.13;   // arrow grid, length = A_K |v| capped at A_MAX

  let t = +slider.value;
  function geom(cv) {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(w * dpr); }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const R = w * 0.46, c = w / 2;
    return { ctx, w, R, X: (x) => c + x * R, Y: (y) => c - y * R };
  }
  function cup(g, fill) {
    const { ctx, w, R } = g;
    ctx.clearRect(0, 0, w, w);
    ctx.beginPath(); ctx.arc(w / 2, w / 2, R, 0, 2 * Math.PI);
    ctx.fillStyle = fill; ctx.fill();
  }
  function rim(g) {
    const { ctx, w, R } = g;
    ctx.beginPath(); ctx.arc(w / 2, w / 2, R, 0, 2 * Math.PI);
    ctx.lineWidth = 3; ctx.strokeStyle = RIM; ctx.stroke();
  }
  function clipCup(g) {
    const { ctx, w, R } = g;
    ctx.save(); ctx.beginPath(); ctx.arc(w / 2, w / 2, R - 1, 0, 2 * Math.PI); ctx.clip();
  }
  // frame index and fraction for time t
  function at(arrX, arrY, p, f0, a) {
    const i = p * (F + 1) + f0;
    return a > 0 ? [arrX[i] + a * (arrX[i + 1] - arrX[i]), arrY[i] + a * (arrY[i + 1] - arrY[i])] : [arrX[i], arrY[i]];
  }
  function path(g, arrX, arrY, p, f0, a, color, width) {
    const { ctx, X, Y } = g;
    ctx.beginPath();
    ctx.moveTo(X(arrX[p * (F + 1)]), Y(arrY[p * (F + 1)]));
    for (let f = 1; f <= f0; f++) ctx.lineTo(X(arrX[p * (F + 1) + f]), Y(arrY[p * (F + 1) + f]));
    const e = at(arrX, arrY, p, f0, a);
    ctx.lineTo(X(e[0]), Y(e[1]));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.stroke();
    return e;
  }
  function dot(ctx, x, y, r, color) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
  }

  function drawMicro(f0, a) {
    const g = geom(micro), { ctx, X, Y } = g;
    cup(g, '#fff');
    clipCup(g);
    // fading trails, one stroke per lag
    ctx.lineWidth = 1;
    for (let j = TRAIL; j >= 1; j--) {
      const fa = f0 - j + 1, fb = f0 - j;
      if (fb < 0) continue;
      ctx.beginPath();
      for (let p = 0; p < P; p++) {
        if (p === HL) continue;
        const i = p * (F + 1);
        ctx.moveTo(X(bx[i + fb]), Y(by[i + fb]));
        ctx.lineTo(X(bx[i + fa]), Y(by[i + fa]));
      }
      ctx.strokeStyle = `rgba(34,34,34,${0.35 * (1 - (j - 1) / TRAIL)})`;
      ctx.stroke();
    }
    ctx.fillStyle = INK;
    ctx.beginPath();
    for (let p = 0; p < P; p++) {
      if (p === HL) continue;
      const e = at(bx, by, p, f0, a), x = X(e[0]), y = Y(e[1]);
      ctx.moveTo(x + 1.6, y); ctx.arc(x, y, 1.6, 0, 2 * Math.PI);
    }
    ctx.fill();
    const e = path(g, bx, by, HL, f0, a, HLC, 1.4);
    dot(ctx, X(bx[HL * (F + 1)]), Y(by[HL * (F + 1)]), 2.5, HLC);
    dot(ctx, X(e[0]), Y(e[1]), 3.6, HLC);
    ctx.restore();
    rim(g);
  }

  function drawMacro(f0, a) {
    const g = geom(macro), { ctx, w, R, X, Y } = g;
    cup(g, '#fff');
    clipCup(g);
    // density image over the cup's bounding square [-1, 1]^2
    const d = idata.data;
    for (let j = 0; j < IMG; j++) {
      const y = 1 - (j + 0.5) * 2 / IMG;
      for (let i = 0; i < IMG; i++) {
        const x = (i + 0.5) * 2 / IMG - 1, q = (j * IMG + i) * 4;
        const dark = 1 - Math.exp(-density(x, y, t) / C_REF), v = Math.round(255 * (1 - 0.85 * dark));
        d[q] = d[q + 1] = d[q + 2] = v; d[q + 3] = 255;
      }
    }
    ictx.putImageData(idata, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, w / 2 - R, w / 2 - R, 2 * R, 2 * R);
    // velocity arrows where the density is above 3% of its peak
    let peak = 0;
    for (let k = 0; k < 3; k++) peak = Math.max(peak, density(M[k][0], M[k][1], t));
    ctx.strokeStyle = ARROW; ctx.fillStyle = ARROW; ctx.lineWidth = 1.4;
    for (let j = 0; j < AG; j++) for (let i = 0; i < AG; i++) {
      const x = -1 + (i + 0.5) * 2 / AG, y = -1 + (j + 0.5) * 2 / AG;
      if (x * x + y * y > 0.9 || density(x, y, t) < 0.03 * peak) continue;
      const v = velocity(x, y, t), s = Math.hypot(v[0], v[1]);
      if (s < 1e-9) continue;
      const L = Math.min(A_K * s, A_MAX), ux = v[0] / s, uy = v[1] / s;
      const x0 = X(x - ux * L / 2), y0 = Y(y - uy * L / 2), x1 = X(x + ux * L / 2), y1 = Y(y + uy * L / 2);
      const hd = Math.min(5, 0.45 * L * R);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const px = (x1 - x0) / (L * R), py = (y1 - y0) / (L * R);
      ctx.beginPath(); ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - hd * px - 0.55 * hd * py, y1 - hd * py + 0.55 * hd * px);
      ctx.lineTo(x1 - hd * px + 0.55 * hd * py, y1 - hd * py - 0.55 * hd * px);
      ctx.closePath(); ctx.fill();
    }
    // tracers
    ctx.fillStyle = INK;
    ctx.beginPath();
    for (let p = 0; p < P; p++) {
      if (p === HL) continue;
      const e = at(fx, fy, p, f0, a), x = X(e[0]), y = Y(e[1]);
      ctx.moveTo(x + 1.6, y); ctx.arc(x, y, 1.6, 0, 2 * Math.PI);
    }
    ctx.fill();
    const e = path(g, fx, fy, HL, f0, a, HLC, 1.6);
    dot(ctx, X(fx[HL * (F + 1)]), Y(fy[HL * (F + 1)]), 2.5, HLC);
    dot(ctx, X(e[0]), Y(e[1]), 3.6, HLC);
    ctx.restore();
    rim(g);
  }

  function draw() {
    const u = Math.min(1, Math.max(0, t)) * F, f0 = Math.min(F - 1, Math.floor(u)), a = u - f0;
    drawMicro(f0, a);
    drawMacro(f0, a);
    tval.textContent = t.toFixed(2);
  }
  function setT(v) { t = v; slider.value = String(v); draw(); }

  // ---- controls ----
  let anim = 0;
  const DURATION = 8000;
  function stop() { cancelAnimationFrame(anim); anim = 0; playBtn.textContent = 'Play'; }
  slider.addEventListener('input', () => { stop(); t = +slider.value; draw(); });
  playBtn.addEventListener('click', () => {
    if (anim) { stop(); return; }
    const from = t >= 1 ? 0 : t, start = performance.now() - from * DURATION;
    playBtn.textContent = 'Pause';
    const tick = (now) => {
      const v = Math.min(1, (now - start) / DURATION);
      setT(v);
      if (v < 1) anim = requestAnimationFrame(tick); else stop();
    };
    anim = requestAnimationFrame(tick);
  });
  window.addEventListener('resize', draw);
  window.inkcupSetT = setT;   // used by the screenshot script only
  draw();
})();
