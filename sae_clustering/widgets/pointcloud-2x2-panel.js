// pointcloud-2x2-panel.js — four interactive 3D point clouds (Three.js, imported from a
// CDN inside the module) of raw gemma-2-9b activations at tokens where a latent of the
// best Leiden community fires. Rows: corpus (the Pile, synthetic fixed-width documents).
// Columns: how each activation becomes coordinates:
//   projection      orthogonal projection onto span of the community's decoder rows, then
//                   PCA (Bhalla et al. 2026, "projection onto Span(D_S)")
//   reconstruction  SAE reconstruction from the community's latents only, then PCA
//                   (Engels et al. 2024)
// Each pane shows PCs 1-3 with its own orbit camera (drag to rotate, scroll to zoom).
// Points are grey by default; one checkbox below the grid colors every pane by character
// count since the line start (viridis 0-160; unknown counts stay light grey).
//
// WebGL context budget (same measures as prose_character_count/widgets/layer-panel.js): ONE canvas
// spans the 2x2 pane grid and every pane renders into it through a scissored viewport;
// the renderer is torn down while the figure is offscreen (a 2D snapshot stays in place)
// and rebuilt on approach; a webglcontextlost handler (or a pointer-down) rebuilds it if
// the browser evicts the context anyway. Scenes/cameras/geometry outlive the renderer.
//
// Styled to the blog post (Source Sans 3 UI, ink ramp, kicker labels).
// Data: slim JSON from fig_pointclouds_2x2.py, inline (config.data) or fetched.

const THREE_URL = "https://esm.sh/three@0.160.0";
const POINT_SIZE = 0.05;   // world units at the full-canvas-height reference viewport
const PANE_H = 300;        // px per pane row

const CSS = `
.pc4 { --ink: #080808; --ink-muted: #424242; --ink-faint: #6f6f6f; --border: #e5e3df;
       --font-ui: "Source Sans 3", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       font-family: var(--font-ui); color: var(--ink); font-variant-numeric: tabular-nums; }
.pc4 .pc4-head { display: grid; grid-template-columns: 22px 1fr 1fr; gap: 0 10px; margin-bottom: 8px; }
.pc4 .pc4-colhead { text-align: center; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: var(--ink-muted); padding-bottom: 6px; border-bottom: 1px solid var(--border); }
.pc4 .pc4-colhead span { display: block; font-weight: 400; text-transform: none; letter-spacing: 0; color: var(--ink-faint); font-size: 12px; margin-top: 2px; line-height: 1.35; }
.pc4 .pc4-body { display: grid; grid-template-columns: 22px 1fr; gap: 0 10px; }
.pc4 .pc4-rowheads { display: grid; grid-template-rows: ${PANE_H}px ${PANE_H}px; gap: 10px; }
.pc4 .pc4-rowhead { writing-mode: vertical-rl; transform: rotate(180deg); display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: var(--ink-muted); border-left: 1px solid var(--border); padding-left: 4px; }
/* one shared WebGL canvas (and its snapshot) behind the pane grid; panes are transparent hit targets */
.pc4 .pc4-panes { position: relative; display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: ${PANE_H}px ${PANE_H}px; gap: 10px; }
.pc4 .pc4-panes > canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; pointer-events: none; z-index: 0; }
.pc4 .pc4-pane { position: relative; min-width: 0; touch-action: none; cursor: grab; z-index: 1; border: 1px solid var(--border); }
.pc4 .pc4-pane:active { cursor: grabbing; }
.pc4 .pc4-tip { position: absolute; pointer-events: none; background: var(--ink); color: #fff; font-size: 11px; padding: 3px 7px; border-radius: 3px; white-space: nowrap; opacity: 0; transition: opacity .08s; transform: translate(-50%, -130%); z-index: 3; }
.pc4 .pc4-hint { position: absolute; right: 7px; bottom: 5px; font-size: 10px; color: #b8b5ae; pointer-events: none; }
.pc4 .pc4-foot { display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap; margin-top: 12px; font-size: 12.5px; color: var(--ink-muted); }
.pc4 .pc4-foot label { display: inline-flex; align-items: center; gap: .5rem; cursor: pointer; user-select: none; }
.pc4 .pc4-foot input { accent-color: #080808; width: 14px; height: 14px; margin: 0; }
.pc4 .pc4-bar { display: inline-flex; align-items: center; gap: .45rem; font-size: 11px; color: var(--ink-faint); opacity: 0; transition: opacity .15s; }
.pc4 .pc4-bar.on { opacity: 1; }
.pc4 .pc4-bar canvas { width: 120px; height: 9px; border-radius: 2px; }
.pc4 .pc4-n { margin-left: auto; font-size: 11px; color: var(--ink-faint); }
@media (max-width: 640px) {
  .pc4 .pc4-head { grid-template-columns: 22px 1fr; } .pc4 .pc4-colhead:nth-child(3) { display: none; }
  .pc4 .pc4-panes { grid-template-columns: 1fr; grid-template-rows: repeat(4, ${PANE_H * 0.8}px); }
  .pc4 .pc4-rowheads { grid-template-rows: repeat(2, ${PANE_H * 1.6 + 10}px); }
}
`;

const VIRIDIS = [[0.267,0.005,0.329],[0.283,0.141,0.458],[0.254,0.265,0.530],[0.207,0.372,0.553],[0.164,0.471,0.558],[0.128,0.567,0.551],[0.135,0.659,0.518],[0.267,0.749,0.441],[0.478,0.821,0.318],[0.741,0.873,0.150],[0.993,0.906,0.144]];
function viridis(t) {
  t = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.floor(t), f = t - i, a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const GREY = [0.58, 0.58, 0.58], UNKNOWN = [0.8, 0.79, 0.77];
function niceTicks(mn, mx, target) {
  const span = (mx - mn) || 1, raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = []; for (let v = Math.ceil(mn / step) * step; v <= mx + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const fmt = v => `${Math.abs(v) >= 10 ? Math.round(v) : Math.round(v * 10) / 10}`;

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const THREE = await import(THREE_URL);
  const { rows, cols, panels, count_max } = data;   // panels[i][j] = {pos: [[x,y,z]...], evr}; rows[i].count/.token
  if (!document.querySelector("style[data-pc4]")) {
    const style = document.createElement("style"); style.dataset.pc4 = ""; style.textContent = CSS; document.head.appendChild(style);
  }
  el.classList.add("pc4");
  el.innerHTML = `
    <div class="pc4-head"><div></div>${cols.map(c => `<div class="pc4-colhead">${c.label}<span>${c.sub}</span></div>`).join("")}</div>
    <div class="pc4-body">
      <div class="pc4-rowheads">${rows.map(r => `<div class="pc4-rowhead">${r.label}</div>`).join("")}</div>
      <div class="pc4-panes">${rows.map((r, i) => cols.map((c, j) =>
        `<div class="pc4-pane" data-i="${i}" data-j="${j}"><div class="pc4-tip"></div><div class="pc4-hint">drag to rotate · scroll to zoom</div></div>`).join("")).join("")}</div>
    </div>
    <div class="pc4-foot">
      <label><input type="checkbox" class="pc4-color"> color points by character count since line start</label>
      <span class="pc4-bar"><span>0</span><canvas></canvas><span>${count_max}+</span></span>
      <span class="pc4-n">${data.n_points.toLocaleString()} tokens per pane · PCs 1–3</span>
    </div>`;
  const barCanvas = el.querySelector(".pc4-bar canvas");
  barCanvas.width = 240; barCanvas.height = 18;
  { const g = barCanvas.getContext("2d"); for (let x = 0; x < 240; x++) { const c = viridis(x / 239); g.fillStyle = `rgb(${255 * c[0]},${255 * c[1]},${255 * c[2]})`; g.fillRect(x, 0, 1, 18); } }

  // ====================== shared renderer (one WebGL context) ======================
  const panesGrid = el.querySelector(".pc4-panes");
  const snapshot = document.createElement("canvas"); snapshot.style.display = "none"; panesGrid.prepend(snapshot);
  let renderer = null, canvas = null, visible = false, rebuildTimer = null, needRender = false;
  function requestRender() {
    if (needRender || !renderer) return; needRender = true;
    requestAnimationFrame(() => { needRender = false; renderAll(); });
  }
  function renderAll() {
    if (!renderer) return;
    const H = panesGrid.clientHeight;
    for (const p of panes) {
      const c = p.container, w = c.offsetWidth, h = c.offsetHeight;
      if (!w || !h) continue;
      renderer.setViewport(c.offsetLeft, H - c.offsetTop - h, w, h);
      renderer.setScissor(c.offsetLeft, H - c.offsetTop - h, w, h);
      p.camera.aspect = w / h; p.camera.updateProjectionMatrix();
      p.points.material.size = POINT_SIZE * h / H;   // sprites are sized against the full canvas height
      renderer.render(p.scene, p.camera);
    }
  }
  function onContextLost() { teardown(false); scheduleBuild(1000); }
  function build() {
    if (renderer) return;
    try {
      canvas = document.createElement("canvas"); panesGrid.prepend(canvas);
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (err) {
      console.warn("pointcloud-2x2: WebGL context unavailable, retrying", err);
      canvas?.remove(); canvas = null; renderer = null; scheduleBuild(1000); return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xffffff, 1);
    renderer.setScissorTest(true);
    canvas.addEventListener("webglcontextlost", onContextLost);
    const w = panesGrid.clientWidth, h = panesGrid.clientHeight;
    if (w && h) renderer.setSize(w, h, false);
    renderAll();
    snapshot.style.display = "none";
  }
  function teardown(takeSnapshot) {
    if (!renderer) return;
    if (takeSnapshot) {
      try {
        renderAll();
        snapshot.width = canvas.width; snapshot.height = canvas.height;
        snapshot.getContext("2d").drawImage(canvas, 0, 0); snapshot.style.display = "block";
      } catch (err) { snapshot.style.display = "none"; }
    } else snapshot.style.display = "none";
    canvas.removeEventListener("webglcontextlost", onContextLost);
    renderer.dispose();
    if (!renderer.getContext().isContextLost()) renderer.forceContextLoss();
    canvas.remove(); canvas = null; renderer = null;
  }
  function scheduleBuild(ms) { clearTimeout(rebuildTimer); rebuildTimer = setTimeout(() => { if (visible) build(); }, ms); }
  new IntersectionObserver(entries => {
    visible = entries[entries.length - 1].isIntersecting;
    if (visible) build(); else teardown(true);
  }, { rootMargin: "200px 0px" }).observe(panesGrid);
  new ResizeObserver(() => {
    if (!renderer) return;
    const w = panesGrid.clientWidth, h = panesGrid.clientHeight;
    if (w && h) renderer.setSize(w, h, false);
    for (const p of panes) p.updateAxes();
    requestRender();
  }).observe(panesGrid);

  // =============================== panes ===============================
  const disc = (() => {   // round sprite; opaque cutout keeps the depth buffer authoritative
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();
  const labelFont = '"Source Sans 3", -apple-system, Helvetica, Arial, sans-serif';

  function makePane(container) {
    const i = +container.dataset.i, j = +container.dataset.j;
    const P = panels[i][j], R = rows[i], N = P.pos.length;
    const tip = container.querySelector(".pc4-tip");
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    const orbit = { theta: 0.6, phi: 1.1, zoom: 1 };

    // center and uniformly scale the cloud into a ~[-1,1] cube (equal aspect)
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const q of P.pos) for (let d = 0; d < 3; d++) { if (q[d] < lo[d]) lo[d] = q[d]; if (q[d] > hi[d]) hi[d] = q[d]; }
    const mid = lo.map((v, d) => (v + hi[d]) / 2), k = 2 / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const posArr = new Float32Array(N * 3), colArr = new Float32Array(N * 3);
    P.pos.forEach((q, n) => { for (let d = 0; d < 3; d++) posArr[3 * n + d] = (q[d] - mid[d]) * k; });
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
    const points = new THREE.Points(geom, new THREE.PointsMaterial({ size: POINT_SIZE, map: disc, alphaTest: 0.5, transparent: true, vertexColors: true, sizeAttenuation: true }));
    scene.add(points);
    const dlo = lo.map((v, d) => (v - mid[d]) * k), dhi = hi.map((v, d) => (v - mid[d]) * k);

    // axis cube: gridlines on the 3 back planes + tick/title sprites on the outer edges
    const gridGeom = new THREE.BufferGeometry();
    scene.add(Object.assign(new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: 0xe1e0d9 })), { renderOrder: -1 }));
    function makeLabel(text, fs, color) {
      const mp = 6, c = document.createElement("canvas"), g = c.getContext("2d");
      g.font = `${fs}px ${labelFont}`; c.width = Math.ceil(g.measureText(text).width + 2 * mp); c.height = fs + 2 * mp;
      g.font = `${fs}px ${labelFont}`; g.fillStyle = color; g.textBaseline = "middle"; g.fillText(text, mp, c.height / 2);
      const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
      const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
      spr.scale.set(c.width * 0.0032, c.height * 0.0032, 1); spr.renderOrder = 10; scene.add(spr); return spr;
    }
    const tickD = [], tickSprites = [], titleSprites = [];
    for (let d = 0; d < 3; d++) {
      const vals = niceTicks(lo[d], hi[d], 4);
      tickD.push(vals.map(v => (v - mid[d]) * k));
      tickSprites.push(vals.map(v => makeLabel(fmt(v), 22, "rgba(111,111,111,0.95)")));
      titleSprites.push(makeLabel(`PC${d + 1} (${(100 * P.evr[d]).toFixed(0)}%)`, 28, "rgba(66,66,66,0.95)"));
    }
    const labelPad = 0.14;
    function updateAxes() {
      const cr = [camera.position.x, camera.position.y, camera.position.z], plane = [0, 0, 0], osign = [0, 0, 0];
      for (let d = 0; d < 3; d++) { plane[d] = cr[d] >= 0 ? dlo[d] : dhi[d]; osign[d] = plane[d] < 0 ? -1 : 1; }
      const gp = [];
      for (let d = 0; d < 3; d++) {
        const a = (d + 1) % 3, b = (d + 2) % 3, D = plane[d];
        const corner = (va, vb) => { const p = [0, 0, 0]; p[d] = D; p[a] = va; p[b] = vb; return p; };
        for (const ta of tickD[a]) gp.push(...corner(ta, dlo[b]), ...corner(ta, dhi[b]));
        for (const tb of tickD[b]) gp.push(...corner(dlo[a], tb), ...corner(dhi[a], tb));
      }
      gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(gp, 3));
      for (let d = 0; d < 3; d++) {
        const a = (d + 1) % 3, b = (d + 2) % 3, oa = plane[a] + osign[a] * labelPad, ob = plane[b] + osign[b] * labelPad;
        tickD[d].forEach((tc, n) => { const p = [0, 0, 0]; p[d] = tc; p[a] = oa; p[b] = ob; tickSprites[d][n].position.set(p[0], p[1], p[2]); });
        const p = [0, 0, 0]; p[d] = (dlo[d] + dhi[d]) / 2; p[a] = plane[a] + osign[a] * labelPad * 2.2; p[b] = plane[b] + osign[b] * labelPad * 2.2;
        titleSprites[d].position.set(p[0], p[1], p[2]);
      }
    }
    function setColors(colored) {
      for (let n = 0; n < N; n++) {
        const c = R.count[n], col = !colored ? GREY : (c < 0 ? UNKNOWN : viridis(Math.min(c, count_max) / count_max));
        colArr[3 * n] = col[0]; colArr[3 * n + 1] = col[1]; colArr[3 * n + 2] = col[2];
      }
      geom.attributes.color.needsUpdate = true;
    }
    function updateCam() {
      const r = 3.4 * orbit.zoom;
      camera.position.set(r * Math.sin(orbit.phi) * Math.sin(orbit.theta), r * Math.cos(orbit.phi), r * Math.sin(orbit.phi) * Math.cos(orbit.theta));
      camera.lookAt(0, 0, 0);
    }
    function refreshCam() { updateCam(); updateAxes(); requestRender(); }

    let dragging = false, px = 0, py = 0;
    container.addEventListener("pointerdown", e => {
      if (!renderer) build();
      dragging = true; px = e.clientX; py = e.clientY; container.setPointerCapture(e.pointerId);
    });
    container.addEventListener("pointermove", e => {
      if (dragging) {
        const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
        orbit.theta -= dx * 0.01; orbit.phi = Math.min(Math.max(orbit.phi - dy * 0.01, 0.05), Math.PI - 0.05);
        refreshCam(); hideTip();
      } else hoverTip(e);
    });
    container.addEventListener("pointerup", () => { dragging = false; });
    container.addEventListener("wheel", e => { e.preventDefault(); orbit.zoom = Math.min(Math.max(orbit.zoom * Math.exp(e.deltaY * 0.001), 0.4), 3); refreshCam(); }, { passive: false });
    container.addEventListener("pointerleave", hideTip);
    const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
    function hoverTip(e) {
      const r = container.getBoundingClientRect();
      ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1; ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera); raycaster.params.Points.threshold = 0.03;
      const hit = raycaster.intersectObject(points, false)[0];
      if (hit) {
        const c = R.count[hit.index];
        tip.textContent = `${c < 0 ? "count unknown (before first newline)" : "count " + c} · token ${JSON.stringify(R.token[hit.index])}`;
        tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
      } else hideTip();
    }
    function hideTip() { tip.style.opacity = 0; }

    updateCam(); updateAxes(); setColors(false);
    return { container, scene, camera, points, setColors, updateAxes };
  }
  const panes = [...el.querySelectorAll(".pc4-pane")].map(makePane);

  el.querySelector(".pc4-color").addEventListener("change", e => {
    el.querySelector(".pc4-bar").classList.toggle("on", e.target.checked);
    for (const p of panes) p.setColors(e.target.checked);
    requestRender();
  });
}
