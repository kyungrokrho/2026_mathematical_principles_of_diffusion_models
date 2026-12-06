# Fast Sampling of Diffusion Models

**Sampling as solving an ODE: from DDPM to DDIM, DEIS, and DPM-Solver.**

**Live site:** https://kyungrokrho.github.io/2026_mathematical_principles_of_diffusion_models/

This is an interactive, Distill-style web page for the final project of *Mathematical Principles of Diffusion Models* (Fall 2026). It covers the training-free fast samplers of diffusion models (Lecture 7). The page builds up from DDPM (sampling, training, and why it needs many steps) to the probability-flow ODE. It then compares three ODE solvers, DDIM, DEIS and DPM-Solver-2, at equal numbers of model calls. All demos use a one-dimensional Gaussian mixture, where the "trained network" is the exact denoiser. Every error on the page therefore comes from the sampler alone, and it can be measured against the exact ODE solution.

---

## 1. Setup

| | |
|---|---|
| Target | $p_{\text{data}}(x) = 0.6\,\mathcal{N}(-1.8,\,0.35^2) + 0.25\,\mathcal{N}(0.3,\,0.2^2) + 0.15\,\mathcal{N}(2.2,\,0.1^2)$ |
| Forward process | $x_t = \alpha_t x_0 + \sigma_t \varepsilon$, $\varepsilon \sim \mathcal{N}(0,1)$, $t \in [0,1]$, $\alpha_t^2 + \sigma_t^2 = 1$ (VP) |
| Schedule | truncated cosine, $\alpha_1 = 0.08$ (below) |
| Prior / start | $p_1$, the exact marginal at $t=1$ (close to $\mathcal{N}(0,1)$) |
| End time | $T_{\min} = 10^{-3}$ (samplers stop just above 0) |
| Step grid | DDPM (sections 1 and 3): uniform in $t$, $t_i = i/N$. ODE solvers (sections 5–6): DDIM and DEIS uniform in $t$ (`tGrid`), DPM-Solver-2 uniform in log-SNR $\lambda = \log(\alpha_t/\sigma_t)$ (`logSnrGrid`), all from $t = 1$ to $T_{\min}$ |

The target has three modes: a heavy wide one on the left, a medium one in the middle and a light, narrow one on the right.

**Truncated cosine schedule.** This is the cosine schedule of Nichol & Dhariwal with $s = 0.008$. Time is rescaled inside the cosine so that it ends at $\alpha_1 = 0.08$ instead of 0:

$$\alpha_t = \frac{f(t\,u_{\max})}{f(0)},\qquad f(u) = \cos\!\Big(\frac{\pi}{2}\cdot\frac{u+s}{1+s}\Big),\qquad u_{\max} \approx 0.9486,\qquad \sigma_t = \sqrt{1-\alpha_t^2}.$$

The schedule is truncated so that **$x_1$ matters**. With $\alpha_1 = 0$, $x_1$ carries no information about $x_0$, so $\hat{x}_0(x_1, 1) = \mathbb{E}[x_0]$ for every start. In addition, $\lambda_1 = -\infty$, so a log-SNR grid cannot start at $t = 1$, and $\beta(t)$ blows up at $t=1$. With $\alpha_1 = 0.08$, $\lambda$ runs over the finite range $[-2.52,\ 5.08]$ from $t=1$ to $T_{\min}$, and $p_1$ is still close to $\mathcal{N}(0,1)$. All samplers start from the exact $p_1$ rather than from $\mathcal{N}(0,1)$, so there is no prior mismatch.

**Why an exact model.** Under a Gaussian forward kernel, every marginal of a Gaussian mixture is again a Gaussian mixture:

$$p_t(x) = \sum_k w_k\,\mathcal{N}\big(x;\ \alpha_t\mu_k,\ v_k\big),\qquad v_k = \alpha_t^2\tau_k^2 + \sigma_t^2 .$$

So the pdf, cdf and quantile of $p_t$, the posterior $p(x_0\mid x_t)$, the denoiser $\hat{x}_0 = \mathbb{E}[x_0\mid x_t]$, the noise prediction $\hat\varepsilon$ and the score are all closed form (`js/core.js`). With responsibilities $r_k = P(k\mid x_t)$:

$$\hat{x}_0 = \sum_k r_k\Big(\mu_k + \frac{\alpha_t\tau_k^2}{v_k}(x_t-\alpha_t\mu_k)\Big),\qquad \hat\varepsilon = \sum_k r_k\,\frac{\sigma_t}{v_k}(x_t-\alpha_t\mu_k),\qquad \nabla\log p_t = -\hat\varepsilon/\sigma_t .$$

These are the optimal (MSE) predictions, which is exactly what a perfectly trained network would output. **There is no network error, so every error shown comes from the solver.**

**Step grid.** `logSnrGrid(n)` returns $n+1$ times from $t=1$ to $T_{\min}$, uniform in $\lambda$, and inverts $\lambda(t)$ by bisection. DPM-Solver-2 uses it. DDIM and DEIS use `tGrid(n)` of `js/solvers.js`, the $n+1$ times uniform in $t$ from 1 to $T_{\min}$, as in their papers. The DDPM of sections 1, 3 and 4 uses `ddpmGrid(n)`, the $n+1$ times $t_i = i/n$ from 1 down to 0.

---

## 2. Section-by-section guide

All 3D demos (Setup and section 1) draw the surface $p_t(x)$ over $(t, x)$, with the data at $t=0$ (solid curve) and the noise at $t=1$ (dashed). They share the following controls: an $x$ slider, a $t$ slider, **Play**, and **Top / Front / Oblique** camera presets. You can drag to rotate and double-click to reset the view.

| # | Section | What it shows | Controls | Concept |
|---|---|---|---|---|
| 0 | Setup | Static plots: $p_{\text{data}}$ with $\mathcal{N}(0,1)$, and $\alpha_t$, $\sigma_t$, plus a 3D demo of 4 forward noising runs from one $x_0$ with the $\pm2\sigma_t$ lines. | $x_0$, $t$/Play, New noise | The exact target and the schedule. |
| 1 | What is a diffusion model? | Fig. 5 (static): per-step noise variance $\beta_i$ against DDPM's linear schedule. 4 DDPM runs (1000 steps uniform in $t$) from one $x_1$; fresh noise at every step, so they end at different data points. | $x_1$, $t$/Play, New noise | Generation is gradual denoising from noise. |
| 2 | How we train | Fig. 7: a small MLP $\varepsilon_\theta$ trained in the browser with Algorithm 1, shown as $\varepsilon$ or as $x_0$ against the exact conditional mean, with the running loss and its floor. The text before the figure gives only the main results (the $\varepsilon$ view misses near $t = 0$ around the narrow mode at $x = 2.2$, the $x_0$ view is wavy near $t = 1$ through the factor $\sigma_t/\alpha_t$). The network, training setup and legend sit in a collapsible Details under the caption. A short Proof subsection right after \"Condition on $x_0$\", collapsed by default, proves the identity. | Train/Pause, Reset, $t$, $\varepsilon$ / $x_0$ view | Training on the closed-form target $p(x_{i-1}\mid x_i,x_0)$ gives the same model as training on the true reverse step; it reduces to noise-prediction regression, whose optimum is the conditional mean. |
| 3 | Why DDPM needs many steps | Opens with the question (DDPM needs $N = 1000$ calls, can it use fewer?) and defines NFE. The network predicts an average, not a sample. Fig. 8 (3D surface, as in section 1): one DDPM run (1000 steps) with, at the $t = 0$ wall, the exact posterior $p(x_0 \mid x_i)$ of its current point as a filled curve and its mean $\hat{x}_0$ as a faded dot with a dashed guide; early on the curve has several peaks and $\hat{x}_0$ falls between them, near the data it narrows to one peak. The section 1 posterior $p(x_{i-1}\mid x_i,x_0)$ is restated, its two weights are named $c_1, c_2$, and the DDPM step becomes the blend $c_1\hat{x}_0 + c_2 x_i + \sqrt{\tilde\beta_i}z$. Fig. 9 (static, two plots side by side, stacked below 600px): $c_1$ (log axis) and $c_2$ (linear) per step for $N = 1000, 100, 10, 2$ ($c_1 < 0.01$ and $c_2 > 0.98$ for $t_i \ge 0.2$ at $N = 1000$, $c_1 \gtrsim 0.2$ and $c_2 \le 0.66$ for $N = 10$, $c_1 = 1$ and $c_2 = 0$ at the last step). Fig. 10 (2D SVG): DDPM with $N \in \{1,2,5,10,20,100,1000\}$ steps at $t_i = i/N$ (NFE $= N$). The $N$ slider (stops labeled underneath) sits directly above a histogram of 4000 endpoints against $p_{\text{data}}$ on a fixed $y$ axis $[0, 1.2]$, with carets on clipped bars. | Fig. 8: $x_1$, $t$, Play, New noise, views. Fig. 10: $N$ slider | $\hat{x}_0$ is an average that early on lies *between* modes. Many small steps only nudge toward it but cost $N$ calls. With few steps, samples collapse onto the averages and miss the modes. |
| 4 | Sampling is solving an ODE | Text first, six subsections, each ending with a hand-off to the next. (1) Why fewer DDPM steps fail: one step is a Gaussian stand-in for the true reverse step, near Gaussian only for tiny steps; with large steps a large $c_1$ pulls each step toward $\hat{x}_0$ (Figs. 9 and 10), so few-step sampling must stop copying jagged paths. (2) Particles and flow: an ink-drop analogy. DDPM draws new jagged paths that look like forward paths run backward, so it needs tiny steps; the cloud as a whole moves smoothly, and playing that flow backward regathers the drop without returning each particle to its origin, so all we need is the flow velocity $v$. Fig. 11 (two canvases, one $t$ slider and Play): an ink drop in a cup seen from above, a 2D heat equation with $D = 0.035$ (cup radius 1) and a 3-blob initial drop. Left, 180 seeded Brownian particles $x_0 + \sqrt{2D}W_t$ with fading trails; right, the density $p_t$ in gray, arrows of $v = -D\nabla\log p_t$ (one length scale for all $t$) and tracers from the same $x_0$ following $dx/dt = v$. One particle and its tracer are highlighted in blue. For our data $p_t$ is unknown, so $v$ needs another route. (3) Computing $v$: with $x_0$ and $\varepsilon$ fixed while $t$ runs, $x_t = \alpha_t x_0 + \sigma_t\varepsilon$ moves on a smooth curve with velocity $\alpha_t' x_0 + \sigma_t'\varepsilon$ and still has the marginals $p_t$; the mean velocity through $(x, t)$ is $v(x,t) = \alpha_t'\hat{x}_0 + \sigma_t'\hat\varepsilon$. Fig. 12 (static SVG schematic): clouds $p_{\text{data}}$ (two lumps) and $p_1$, four particle paths crossing at $x_t$, light velocity arrows and their exact vector mean $v(x, t)$. Then the collapsible proof via the continuity equation that moving with $v$ keeps every $p_t$. (4) The trained network gives $v$ (it estimates $\hat\varepsilon$, and $v$ needs only $\hat{x}_0, \hat\varepsilon$), so sampling is the probability-flow ODE $dx/dt = v$ from $x_1 \sim p_1$. Fig. 13 (3D surface, the section 1 demo code with an ODE flag): from one $x_1$, the exact ODE path $F_t^{-1}(F_1(x_1))$ in black and 3 DDPM runs of 1000 steps; New noise redraws only the DDPM runs. (5) What changes: on the ODE a large step only leaves a discretization error, with a 3-row DDPM vs ODE table. (6) Solvers ahead: section 5 looks at DDIM, DEIS and DPM-Solver, which differ in how they approximate $v$ over one step. | Fig. 11: $t$, Play. Fig. 13: $x_1$, $t$, Play, New noise, camera views | DDPM ties the step count to the model's validity. The ODE moves samples with the mean velocity of the noising particles, keeps every $p_t$, and turns fast sampling into an ODE-solving question. |
| 5 | One step, three ways | (1) A simpler coordinate: what $\hat\varepsilon$ is; $y = x/\alpha_t$ and $\rho = \sigma_t/\alpha_t$ (0 at the data, about 12.5 at the noise). Fig. 14 (static SVG): $\rho$ against $t$ with the 10 dots of a grid uniform in $\lambda = -\log\rho$, the grid of DPM-Solver; DDIM and DEIS step uniformly in $t$, as in their papers. The PF-ODE becomes $dy/d\rho = \hat\varepsilon$ (derivation in Details) and $y = \hat{x}_0 + \rho\hat\varepsilon$; the sampling algorithm box, whose line 5 is the solver's guess. (2) One step, one average: solvers differ only in how they make the guess of line 5; with $\bar\varepsilon$ the average of $\hat\varepsilon$ over the step, $y_s = y_t + (\rho_s - \rho_t)\bar\varepsilon$; the common figure format is introduced once. (3)-(5) DDIM, DEIS, DPM-Solver: one compact paragraph each, then a static figure in ONE common frame (Figs. 15-17): the plane of $t$ (noise left) and $x$, the same start $x_1 = 0.25$, the same step (the fifth of a 6-step grid uniform in $t$, from 0.33 to 0.17) and the same axes; gray exact path, $x_t$, the exact point at $s$, the solver's curve with an arrow to its $x_s$, rings where it uses the network output, an error bracket and a one-line error readout under each figure (DDIM 0.163, DEIS 0.033, DPM-Solver-2 0.038). DDIM adds its dashed curve on to $\hat{x}_0$ at $t = 0$; DEIS adds rings at the two earlier grid times ("reused"), its polynomial in $t$; DPM-Solver-2 adds the dashed DDIM half step to its trial point at the $\lambda$-midpoint. Formulas in Details (DDIM: $c_1, c_2$, first order; DEIS: Lagrange weights in $t$ against $d\rho/d\tau$; DPM-Solver-2 with $h_\lambda$). (6) Three guesses: a 3-row table, the grid sentence and the hand-off to NFE. | None (static figures) | Every solver guesses the average $\bar\varepsilon$ over one step. DEIS looks back for free, DPM-Solver-2 looks ahead and pays one network call. |
| 6 | Comparison | Lead: each solver runs whole paths on its own grid at equal NFE (DDIM and DEIS take NFE steps uniform in $t$, DPM-Solver-2 takes NFE/2 steps uniform in $\lambda$). Fig. 18 (3D surface, the section 4 scaffold without DDPM): from one $x_1$, the exact ODE path (dark) and the DDIM, DEIS (3 points) and DPM-Solver-2 paths through their states, with a readout of step counts and end errors; a minimal 3-entry key and two Details. Fig. 19 (SVG): histograms of the end points of the 2000 $p_1$ quantile starts for each solver at one NFE (own slider, 4 to 20), against $p_{\text{data}}$ on one fixed axis like Fig. 10, three panels in a row (stacked when narrow), with a count of samples outside $[-4, 4]$. Two short guiding paragraphs and a one-sentence caveat. | Fig. 18: $x_1$, NFE, camera views. Fig. 19: NFE | With 4 calls DPM-Solver-2 scatters its samples (about half land outside $[-4, 4]$); by 20 calls all three match $p_{\text{data}}$, and DEIS is closest at every NFE. |

---

## 3. Mathematics

**Forward process and DDPM step.** $p(x_t\mid x_0) = \mathcal{N}(\alpha_t x_0, \sigma_t^2)$. For $s<t$ let $\alpha_{t|s} = \alpha_t/\alpha_s$ and $\sigma_{t|s}^2 = \sigma_t^2 - \alpha_{t|s}^2\sigma_s^2$. Then $p(x_t\mid x_s) = \mathcal{N}(\alpha_{t|s}x_s, \sigma_{t|s}^2)$. The DDPM (ancestral) step replaces $x_0$ in the Gaussian posterior $p(x_s\mid x_t, x_0)$ by $\hat{x}_0$:

$$x_s = \frac{\alpha_s\sigma_{t|s}^2}{\sigma_t^2}\,\hat{x}_0 + \frac{\alpha_{t|s}\sigma_s^2}{\sigma_t^2}\,x_t + \sqrt{\frac{\sigma_{t|s}^2\sigma_s^2}{\sigma_t^2}}\,z,\qquad z\sim\mathcal{N}(0,1).$$

**Prediction targets.** Since $x_t = \alpha_t x_0 + \sigma_t\varepsilon$, predicting $\varepsilon$ is equivalent to predicting $x_0$: $\hat{x}_0 = (x_t - \sigma_t\hat\varepsilon)/\alpha_t$. The minimizer of $\mathbb{E}\,\lVert\hat{x}_0(x_t,t) - x_0\rVert^2$ over all functions of $x_t$ is the conditional mean $\mathbb{E}[x_0\mid x_t]$. Likewise, the minimizer for $\varepsilon$ is $\mathbb{E}[\varepsilon\mid x_t] = -\sigma_t\nabla\log p_t(x_t)$.

**Probability-flow ODE.** Differentiate $x_t = \alpha_t x_0 + \sigma_t\varepsilon$ in $t$ and replace $(x_0,\varepsilon)$ by their conditional means:

$$\frac{dx}{dt} = \alpha_t'\,\hat{x}_0(x,t) + \sigma_t'\,\hat\varepsilon(x,t),$$

which equals the usual form $f(t)x - \tfrac12 g(t)^2\nabla\log p_t(x)$. Its solutions have the same marginals $p_t$ as the SDE. **In 1D** the flow map is monotone (paths cannot cross), so it preserves quantiles. With $F_t$ the cdf of $p_t$, the exact solution is

$$x_t = F_t^{-1}\big(F_1(x_1)\big).$$

The page computes every exact path this way (`exactOde` in `js/solvers.js`).

**Exponential-integrator form.** Let $\lambda = \log(\alpha/\sigma)$, which decreases in $t$, and use $\hat{x}_0 = (x-\sigma\hat\varepsilon)/\alpha$. Then the ODE becomes $\frac{d}{d\lambda}\big(\frac{x}{\alpha}\big) = -e^{-\lambda}\hat\varepsilon(x,\lambda)$. So a step $t\to s$, with $h = \lambda_s - \lambda_t > 0$, is exactly

$$x_s = \frac{\alpha_s}{\alpha_t}\,x_t - \alpha_s\int_{\lambda_t}^{\lambda_s} e^{-\lambda}\,\hat\varepsilon(x_\lambda,\lambda)\,d\lambda .$$

The linear part is solved exactly. The samplers differ only in how they approximate $\hat\varepsilon$ inside the integral.

**DDIM** ($\eta = 0$, order 1, 1 NFE per step). It holds $\hat\varepsilon$ constant at $(x_t,t)$:

$$x_s = \frac{\alpha_s}{\alpha_t}x_t - \sigma_s(e^h-1)\,\hat\varepsilon(x_t,t) = \alpha_s\hat{x}_0 + \sigma_s\hat\varepsilon .$$

**DEIS-$q$** (tAB-DEIS, multistep, 1 NFE per step). It fits the Lagrange polynomial in $t$ through the last $q$ values $\hat\varepsilon_i$ at its own earlier grid times $t_i \ge t$ and integrates it against the known weight. In $y = x/\alpha$ and $\rho = \sigma/\alpha$:

$$y_s = y_t + \sum_i w_i\,\hat\varepsilon_i,\qquad w_i = \int_t^s L_i(\tau)\,\frac{d\rho}{d\tau}\,d\tau .$$

The weights depend only on the grid. They are computed by composite 8-point Gauss–Legendre quadrature in $v = \sqrt\tau$, because $\rho$ grows like $\sqrt t$ near $t = 0$ (`deisWeightsT`). Step $n$ uses $\min(q, n+1)$ points (warm start), so step 1 is DDIM. The solvers also keep a fit in $\lambda$ (`fit: 'lambda'`, closed form below), which the page no longer uses. With $\tau = \lambda - \lambda_t$ and Lagrange basis $L_i(\tau)$:

$$x_s = \frac{\alpha_s}{\alpha_t}x_t - \alpha_s e^{-\lambda_t}\sum_i w_i\,\hat\varepsilon_i,\qquad w_i = \int_0^h e^{-\tau}L_i(\tau)\,d\tau = \sum_j c_{ij}\,h^{j+1}\psi_j(h),\qquad \psi_j(h) = \int_0^1 e^{-hv}v^j\,dv,$$

Here $c_{ij}$ are the monomial coefficients of $L_i$. $\psi_j$ is evaluated in closed form, by a power series for $h<1$ and otherwise by the recursion $\psi_j = (j\psi_{j-1} - e^{-h})/h$. Step $n$ uses $\min(q, n+1)$ points (warm start), so step 1 is DDIM. Unlike the original, which fits in $t$, this DEIS fits in $\lambda$. In $\lambda$, order 1 is exactly DDIM. In $t$ it is DDIM too, since $\sum_i w_i = \rho_s - \rho_t$.

**DPM-Solver-2** (Lu et al., $r=\tfrac12$, order 2, 2 NFE per step). It uses the midpoint in $\lambda$, $\lambda_m = \lambda_t + h/2$:

$$u = \frac{\alpha_m}{\alpha_t}x_t - \sigma_m(e^{h/2}-1)\,\hat\varepsilon(x_t,t),\qquad x_s = \frac{\alpha_s}{\alpha_t}x_t - \sigma_s(e^h-1)\,\hat\varepsilon(u,m).$$

**NFE accounting.** Samplers are compared at equal numbers of denoiser calls, not equal steps. DDIM and DEIS take NFE steps. DPM-Solver-2 takes $\lfloor\text{NFE}/2\rfloor$ steps, plus one final DDIM step if NFE is odd. That single first-order step adds only $O(h^2)$ local error, so the global order is unchanged. DDIM and DEIS step uniformly in $t$, DPM-Solver-2 uniformly in $\lambda$.

**Metrics** (section 6). The starts are the 2000 quantiles $x_1^{(i)} = F_1^{-1}\big((i+\tfrac12)/2000\big)$ of the exact $p_1$, and they are the same for every solver and NFE. The exact endpoint is $x_0^{(i)} = F_0^{-1}(F_1(x_1^{(i)}))$, evaluated at $T_{\min}$.

- *Per-trajectory error:* $\frac{1}{2000}\sum_i |x_0^{\text{solver},(i)} - x_0^{(i)}|$.
- *Distribution error:* $W_1 = \int|F_n(x) - F(x)|\,dx$, where $F_n$ is the empirical cdf of the endpoints and $F$ the **exact** cdf of $p_{\text{data}}$. It is computed with the trapezoid rule ($dx\le 0.002$) over $[-6,6]$, widened to cover every sample.

  Because the starts are exact quantiles of $p_1$, the exact ODE has $W_1\approx 6\times10^{-4}$, which is only the quantization of 2000 points. Any larger $W_1$ is the solver's error.

---

## 4. Verification

All numbers below were recomputed in node directly from `js/core.js` and `js/solvers.js`, the same code the page runs. To reproduce them, run:

```sh
node scripts/verify.js     # Node 16+, no dependencies; runs in about a second
```

**Sanity checks** (output of the script):

| Check | Result |
|---|---|
| Denoiser identity $\max\lvert\alpha\hat{x}_0 + \sigma\hat\varepsilon - x\rvert$ | $8.9\times10^{-16}$ |
| Exact ODE (quantile map) vs RK4 on $dx/dt$ (4000 steps, 8 starts), max diff at $T_{\min}$ | $1.2\times10^{-6}$ |
| DEIS closed-form weights vs Simpson quadrature of $\int_0^h e^{-\tau}L_i\,d\tau$ (orders 1–3, $h$ up to 4) | $9.0\times10^{-14}$ |
| DEIS weights in $t$ (Gauss–Legendre, 16 panels) vs Simpson in $\sqrt\tau$ (4000 panels), grids of 4, 10, 40 steps | $7.8\times10^{-15}$ |
| Batched endpoint solvers (used in section 6) vs per-path solvers | $7.4\times10^{-15}$ |
| $W_1$ of the exact-ODE endpoints vs $p_{\text{data}}$ | $6.1\times10^{-4}$ (≈ 0) |

The RK4 gap of about $10^{-6}$ is at the level of the `erf` approximation used in the cdf ($|\text{err}| < 1.5\times10^{-7}$).

**Mean endpoint error vs the exact ODE** (2000 exact $p_1$ quantile starts; DDIM and DEIS on the grid uniform in $t$, DEIS fitted in $t$; DPM-Solver-2 on the grid uniform in $\lambda$):

| NFE | DDIM | DEIS-2 | DEIS-3 | DPM-Solver-2 |
|---:|---:|---:|---:|---:|
| 4 | 2.39e-1 | **1.57e-1** | 1.96e-1 | 2.51e+0 |
| 6 | 1.56e-1 | **8.51e-2** | 9.28e-2 | 5.28e-1 |
| 8 | 1.17e-1 | 4.92e-2 | **4.40e-2** | 2.95e-1 |
| 10 | 9.39e-2 | 3.28e-2 | **2.64e-2** | 1.94e-1 |
| 12 | 7.85e-2 | 2.39e-2 | **1.78e-2** | 1.15e-1 |
| 16 | 5.91e-2 | 1.46e-2 | **9.45e-3** | 6.53e-2 |
| 20 | 4.75e-2 | 9.66e-3 | **5.94e-3** | 3.38e-2 |
| 40 | 2.38e-2 | 2.98e-3 | **1.42e-3** | 8.37e-3 |
| 80 | 1.19e-2 | 6.31e-4 | **2.53e-4** | 2.14e-3 |
| 160 | 6.16e-3 | 1.83e-4 | **7.26e-5** | 4.22e-4 |

$W_1$ to $p_{\text{data}}$ closely tracks this table down to about 20 NFE. In 1D, $W_1$ between two samples is the mean gap between sorted points, and these solvers preserve the ordering. Below that, $W_1$ levels off at the $6\times10^{-4}$ quantization floor. The script prints the full $W_1$ table.

**Measured order** $p = -\log(e_2/e_1)/\log(n_2/n_1)$:

| Solver | Theory | 20 → 40 NFE | 40 → 80 NFE | 80 → 160 NFE |
|---|---:|---:|---:|---:|
| DDIM | 1 | 1.00 | 1.00 | 0.95 |
| DEIS-2 | 2 | 1.70 | 2.24 | 1.79 |
| DEIS-3 | 3 | 2.06 | 2.49 | 1.80 |
| DPM-Solver-2 | 2 | 2.01 | 1.97 | 2.35 |

---:|---:|---:|---:|---:|
| 3 | 5.41e-1 | **3.62e-1** | 3.70e-1 | 1.44e+0 |
| 4 | 4.12e-1 | 2.25e-1 | **2.13e-1** | 2.51e+0 |
| 5 | 3.56e-1 | 1.82e-1 | **1.61e-1** | 4.84e-1 |
| 6 | 2.96e-1 | 1.28e-1 | **9.27e-2** | 5.28e-1 |
| 8 | 2.22e-1 | 8.21e-2 | **4.89e-2** | 2.95e-1 |
| 10 | 1.76e-1 | 5.35e-2 | **2.45e-2** | 1.94e-1 |
| 15 | 1.18e-1 | 2.70e-2 | **9.60e-3** | 6.52e-2 |
| 20 | 8.84e-2 | 1.63e-2 | **5.15e-3** | 3.38e-2 |
| 30 | 5.88e-2 | 7.77e-3 | **2.11e-3** | 1.53e-2 |
| 50 | 3.51e-2 | 3.04e-3 | **4.71e-4** | 5.31e-3 |
| 100 | 1.75e-2 | 5.82e-4 | **7.19e-5** | 1.49e-3 |

$W_1$ to $p_{\text{data}}$ closely tracks this table down to about 20 NFE. In 1D, $W_1$ between two samples is the mean gap between sorted points, and these solvers preserve the ordering. Below that, $W_1$ levels off at the $6\times10^{-4}$ quantization floor; for example, DEIS-3 at 100 NFE has $W_1 = 6.2\times10^{-4}$. The script prints the full $W_1$ table.

**Measured order** $p = -\log(e_2/e_1)/\log(n_2/n_1)$:

| Solver | Theory | 20 → 50 NFE | 50 → 100 NFE |
|---|---:|---:|---:|
| DDIM | 1 | 1.01 | 1.00 |
| DEIS-2 | 2 | 1.84 | 2.38 |
| DEIS-3 | 3 | 2.61 | 2.71 |
| DPM-Solver-2 | 2 | 2.02 | 1.83 |

---

## 5. Findings

- **DDIM is cleanly first order.** Its error halves when NFE doubles, across the whole range. On the grid uniform in $t$ it is about twice as accurate as on the grid uniform in $\lambda$ (0.094 vs 0.176 at 10 NFE).
- **DEIS is the most accurate at equal NFE here.** DEIS-2 is best at 4 and 6 NFE, DEIS-3 from 8 NFE on. Reusing past $\hat\varepsilon$ values costs no extra calls, so each call is used for a full step.
- **DEIS-3 in $t$ does not reach order 3** (about 1.8 to 2.5 measured). Two causes, both checked. Its first steps are lower order (warm start). And near $t = 0$ the path is not smooth in $t$: $\sigma_t$ grows like $\sqrt t$ for $t \lesssim 0.02$ under the truncated cosine schedule, so a polynomial in $t$ fits $\hat\varepsilon$ poorly in the last steps. With exact warm-up values, the error at intermediate times converges at order 2.6 to 2.9, and the jump happens over the last steps to $t = 0.001$. One-step local errors in the middle of the range scale like $\Delta t^4$, as expected.
- **DPM-Solver-2 blows up with few steps in ε-form.** At NFE ≤ 6 it has only 2–3 steps, each with $h\approx 2.5$–$4$ in $\lambda$. The weight $e^{-\lambda}$ is concentrated near $\lambda_t$, yet the method applies the midpoint's $\hat\varepsilon$ over the whole step. That midpoint value comes from an inaccurate half step, so the solver overshoots (2.51 at NFE 4, with about half the samples outside $[-4, 4]$). It is worse than DDIM up to 16 NFE and better from 18 NFE on.
- **Few-step DDPM collapses toward averages** (section 3). With one step every sample lands at $\hat{x}_0(x_1,1)$. For 95% of the starts this lies between $-1.0$ and $-0.3$, which is between the modes. The deterministic ODE solvers do not have this failure, but DDIM with few steps can still land in the wrong mode, so its per-start error need not fall monotonically.
- **Caveat.** These results come from a single 1D mixture with an exact denoiser and one schedule and grid. They isolate the solver's discretization error, but they do not include network error or high-dimensional effects. The ranking between solvers may differ in practice, and it depends on the grid: on a grid uniform in $\lambda$ for all three, DDIM is about twice as inaccurate as on the grid uniform in $t$.

---

## 6. Code structure

```
index.html          the page: Distill template, CSS, sections 0–6, script tags (?v=N)
js/core.js          exact model: erf/normal cdf, schedules (truncated cosine), DATA, class GMMDiffusion
                    (pdf, cdf, quantile, denoise -> x0hat / epshat / score / responsibilities,
                    PF-ODE velocity), logSnrGrid, ddpmGrid / ddpmReverse (DDPM uniform in t),
                    RK4 / reference flow, seeded RNGs
js/solvers.js       exactOde (quantile map), DDPM path + batched endpoints on a given grid, tGrid, DDIM and
                    DEIS (default: grid uniform in t, DEIS fitted in t with quadrature weights; or fit in
                    lambda with closed-form weights), DPM-Solver-2 (default: logSnrGrid), batched
                    endpoint versions, W1 to p_data
js/surface3d.js     shared Three.js scaffold for the 3D p_t(x) surface demos (on-demand rendering,
                    sliders, Play, camera presets, line/dot/segment helpers)
js/setup.js         static SVG Figs. 1, 2, 4, 5 and 9: p_data, N(0,1), schedule, log-SNR, beta_i (Fig. 5),
                    the DDPM weights c_1 and c_2 per step (Fig. 9, section 3); exports its plot
                    helper as svgPlot
js/demo1.js         section 1 (Fig. 6): DDPM runs from one x1; the same setup function with an ODE flag
                    draws Fig. 13 (section 4), the exact ODE path in black next to 3 DDPM runs
js/demo0.js         Setup (Fig. 3): forward noising runs from one x0 on the p_t surface
js/demo2.js         section 2: Algorithm 1 in the browser, a small MLP eps_theta (manual backprop,
                    Adam) vs E[eps | x_t] / E[x0 | x_t], loss vs its floor (Fig. 7)
js/demo3.js         section 3 (Fig. 8, 3D): one DDPM run and, at the t = 0 wall, the posterior
                    p(x0 | x_i) of its current point with its mean x0hat and a dashed guide
js/demo4.js         section 3 (Fig. 10): DDPM with N = NFE steps at t_i = i / N, an N slider above
                    a histogram of 4000 endpoints on a fixed axis (SVG)
js/inkcup.js        section 4 (Fig. 11, canvas): ink in a cup, Brownian particles (left) vs density,
                    velocity -D grad log c and flow tracers (right); all paths precomputed
js/demo5.js         section 4 (SVG): Fig. 12, a schematic of particle velocities through one
                    point and their mean v
js/demo6.js         section 5 (static SVG): Fig. 14, rho against t with the lambda grid; Figs. 15-17,
                    one step of DDIM, DEIS and DPM-Solver-2 in one common t-x frame (same start,
                    same step, same axes) with an error readout under each
js/demo7.js         section 6: Fig. 18 (3D), exact ODE path and DDIM, DEIS, DPM-Solver-2 paths from one
                    x1 at one NFE on the surface; Fig. 19 (SVG), end-point histograms of 2000
                    starts per solver at one NFE against p_data
scripts/verify.js   node script: sanity checks, error-vs-NFE table, measured orders
```

`core.js` and `solvers.js` are classic scripts that define globals in the browser, and both export through a `module.exports` guard in node. Demos 0, 1, 3 and 7 use Three.js r0.169 (through `surface3d.js`) via the import map in `index.html`. Demos 2 and 4 are loaded as modules but draw plain SVG, and demos 5, 6 and `setup.js` are plain SVG too. None of these need libraries. The page loads Distill and Three.js from CDNs.

---

## 7. Running locally

The page uses ES modules and an import map, which browsers do not load from `file://`. Serve the folder over HTTP with any static server, for example:

```sh
python -m http.server 8000
# then open http://localhost:8000/
```

An internet connection is needed for the Distill template and Three.js CDNs.

**Cache busting.** Every script tag in `index.html` carries a version query, e.g. `js/core.js?v=20`. Each 3D demo module imports `surface3d.js` with its own query string (`'./surface3d.js' + new URL(import.meta.url).search`), so a release never mixes new and cached files. On each release, bump `?v=N` on **all** script tags together.

---

## 8. References

- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models.* 2025. arXiv:2510.21890. (Course text; this page follows Ch. 9.)
- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. arXiv:2006.11239.
- J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. arXiv:2010.02502.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021. arXiv:2011.13456. (Probability-flow ODE.)
- Q. Zhang, Y. Chen. *Fast Sampling of Diffusion Models with Exponential Integrator.* 2022 (ICLR 2023). arXiv:2204.13902. (DEIS.)
- C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, J. Zhu. *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps.* NeurIPS 2022. arXiv:2206.00927.
- A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. arXiv:2102.09672. (Cosine schedule.)
- R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. arXiv:2112.10752. (Stable Diffusion; its α_T ≈ 0.07 is the reference for α₁ = 0.08 here.)

Page layout: [Distill template](https://github.com/distillpub/template) (Apache-2.0). 3D rendering: [Three.js](https://threejs.org/).
