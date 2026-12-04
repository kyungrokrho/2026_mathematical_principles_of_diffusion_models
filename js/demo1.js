// demo1.js: the marginals p_t(x) as a surface over (t, x), with one
// probability-flow sample path drawn on it. Needs core.js and Plotly.
'use strict';

(function () {
  const el = document.getElementById('demo1-plot');
  const slider = document.getElementById('demo1-t');
  const playBtn = document.getElementById('demo1-play');
  const readout = document.getElementById('demo1-readout');

  const ACCENT = '#e8710a';
  const LIFT = 0.006;            // draw lines slightly above the surface
  const TS = linspace(T_MIN, 1, 100);
  const XS = linspace(-4, 4, 201);
  const pdf = (x, t) => model.pdf(x, t);

  // z[j][i] = p_{t_i}(x_j): rows follow the y axis (x), columns the x axis (t).
  const Z = XS.map((x) => TS.map((t) => pdf(x, t)));

  // In 1D the probability-flow ODE preserves quantiles, so the path through
  // (tc, xc) is x(s) = F_s^{-1}(F_tc(xc)).
  const clampU = (u) => Math.min(1 - 1e-6, Math.max(1e-6, u));
  function flowPath(tc, xc) {
    const u = clampU(model.cdf(xc, tc));
    const xs = TS.map((s) => model.quantile(u, s));
    return { u, x: xs, z: xs.map((x, i) => pdf(x, TS[i]) + LIFT) };
  }

  let t = 1;
  let pinned = flowPath(1, 1.2);

  const sliceTrace = (t) => ({
    x: XS.map(() => t), y: XS, z: XS.map((x) => pdf(x, t) + LIFT),
  });
  const markerTrace = (t) => {
    const x = model.quantile(pinned.u, t);
    return { x: [t], y: [x], z: [pdf(x, t) + LIFT] };
  };

  const line = { type: 'scatter3d', mode: 'lines', hoverinfo: 'skip', showlegend: false };
  const traces = [
    { type: 'surface', x: TS, y: XS, z: Z, showscale: false, hoverinfo: 'none',
      colorscale: [[0, '#f4f4f4'], [1, '#9a9a9a']], opacity: 0.55,
      lighting: { ambient: 0.75, diffuse: 0.6, specular: 0.05, roughness: 0.9 },
      contours: { x: { highlight: false }, y: { highlight: false }, z: { highlight: false } } },
    { ...line, ...sliceTrace(t), line: { color: ACCENT, width: 6 } },
    { ...line, x: [], y: [], z: [], line: { color: '#222', width: 3 }, opacity: 0.35 },
    { ...line, x: TS, y: pinned.x, z: pinned.z, line: { color: '#222', width: 5 } },
    { type: 'scatter3d', mode: 'markers', hoverinfo: 'skip', showlegend: false, ...markerTrace(t),
      marker: { size: 6, color: '#222', line: { color: '#fff', width: 1 } } },
  ];

  const axis = (title, extra) => ({
    title: { text: title }, showspikes: false, showbackground: false,
    gridcolor: '#e4e4e4', zerolinecolor: '#e4e4e4', ...extra,
  });
  const label = (x, text) => ({ x, y: -4, z: 0.42, text, showarrow: false,
    font: { size: 13, color: '#555' }, xanchor: 'center' });
  const layout = {
    height: 480, margin: { l: 0, r: 0, t: 0, b: 0 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    scene: {
      xaxis: axis('t', { range: [0, 1] }),
      // x reversed so the small modes sit in front of the large one at x = -2
      yaxis: axis('x', { autorange: 'reversed' }),
      zaxis: axis('p_t(x)', { range: [0, 0.6] }),
      aspectmode: 'manual', aspectratio: { x: 1.7, y: 1.1, z: 0.8 },
      camera: { eye: { x: 0.85, y: -1.75, z: 1.05 }, center: { x: 0.05, y: 0, z: -0.12 } },
      annotations: [label(0.02, 'data'), label(0.98, 'noise ≈ N(0,1)')],
    },
  };

  Plotly.newPlot(el, traces, layout, {
    responsive: true, scrollZoom: false, displayModeBar: false,
  });

  function setT(v) {
    t = v;
    slider.value = v;
    const s = sliceTrace(t), m = markerTrace(t);
    Plotly.restyle(el, { x: [s.x, m.x], y: [s.y, m.y], z: [s.z, m.z] }, [1, 4]);
    readout.textContent = `t = ${t.toFixed(2)}   x_t = ${m.y[0].toFixed(2)}`;
  }

  function setPath(idx, p) {
    Plotly.restyle(el, { x: [p ? TS : []], y: [p ? p.x : []], z: [p ? p.z : []] }, [idx]);
  }

  // Hover: faint preview path, at most once per frame.
  let hoverPt = null, hoverReq = 0;
  el.on('plotly_hover', (e) => {
    const p = e.points[0];
    if (!p || p.curveNumber !== 0) return;
    hoverPt = [p.x, p.y];
    if (!hoverReq) hoverReq = requestAnimationFrame(() => {
      hoverReq = 0;
      if (hoverPt) setPath(2, flowPath(hoverPt[0], hoverPt[1]));
    });
  });
  el.on('plotly_unhover', () => { hoverPt = null; setPath(2, null); });

  // Click: pin the path through the clicked point.
  el.on('plotly_click', (e) => {
    const p = e.points[0];
    if (!p || p.curveNumber !== 0) return;
    pinned = flowPath(p.x, p.y);
    setPath(3, pinned);
    setT(t);
  });

  slider.addEventListener('input', () => { stop(); setT(+slider.value); });

  // Play: t from 1 down to 0 (noise to data) in about 4 s.
  const DURATION = 4000;
  let anim = 0;
  function stop() { cancelAnimationFrame(anim); anim = 0; playBtn.textContent = 'Play'; }
  playBtn.addEventListener('click', () => {
    if (anim) return stop();
    const start = performance.now();
    playBtn.textContent = 'Pause';
    const step = (now) => {
      const f = Math.min(1, (now - start) / DURATION);
      setT(1 - f * (1 - T_MIN));
      anim = f < 1 ? requestAnimationFrame(step) : (stop(), 0);
    };
    anim = requestAnimationFrame(step);
  });

  setT(t);
})();
