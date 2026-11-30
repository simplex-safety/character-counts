// layer-panel.js — dependency-free layer-slider widget for the character-count
// centroid figures (Three.js imported inside the module from a CDN; no Plotly).
// Rendering matches pointcloud-panel.js (round point sprites, hand-rolled axis
// cube, horizontal count legend in the top row), which this widget is adapted from.
//
// One module for all models; per-model data lives in a JSON file passed via
// config.src, or inline via config.data (standalone builds, where the host sandbox
// may forbid fetch). Single- vs double-panel is inferred from the data: a 3-PC
// file renders one pane (PCs 1-3), a 6-PC file renders two (PCs 1-3 and 4-6,
// independent cameras since the panes show different subspaces).
//
// Hex variant (copied from prose_character_count/widgets/layer-panel.js): the slider
// highlight band is optional (data.highlight null/absent -> no marker), and the
// centroids are joined by a gray line in count order, as in the older
// exact-width slider widget, so the helix and its period-8 turns are legible.
//
// WebGL context budget. Browsers keep only ~8-16 live WebGL contexts per page and
// silently kill the oldest when the budget is exceeded (the frowny-face placeholder
// in a long blog post full of embeds). Three measures keep this widget out of
// that failure mode:
//  1. one context for the whole figure: a single canvas spans the pane row and
//     both panes are rendered into it through scissored viewports;
//  2. the context is released while the figure is offscreen: an IntersectionObserver
//     tears the renderer down when the figure scrolls away (leaving a 2D-canvas
//     snapshot in place so scrolling back never flashes white) and rebuilds it on
//     approach, so the figure only occupies a context slot while visible;
//  3. eviction recovery: if the browser kills the context anyway, the
//     webglcontextlost handler tears down and rebuilds ~1s later (a pointer-down
//     on the panes also revives it), so the worst case is a brief blank.
// Scenes, cameras, geometry and label textures live independently of the renderer
// (Three.js re-uploads GPU resources to a fresh renderer on demand), so a rebuild
// only recreates the canvas and WebGLRenderer.

const THREE_URL = "https://esm.sh/three@0.160.0";

const THUMB = 12; // px, must match the CSS slider thumb size
const POINT_SIZE = 0.07; // world units at the reference (single-pane-height) viewport

const CSS = `
.layer-panel { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; }
.layer-panel .lp-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px 18px; padding: 4px 6px 8px; }
.layer-panel .lp-caption { color: #888; font-size: 12px; }
.layer-panel .lp-legend { display: flex; align-items: center; gap: 5px; font-size: 10px; color: #777; }
.layer-panel .lp-legend canvas { display: block; border: 1px solid #e2e2e2; }
.layer-panel .lp-slider-area { display: flex; align-items: center; gap: 10px; font-size: 13px; }
/* fixed width + tabular digits so "Layer 9" vs "Layer 10" never reflows the slider */
.layer-panel .lp-label { font-weight: 600; white-space: nowrap; min-width: 4.6em; text-align: right; font-variant-numeric: tabular-nums; }
.layer-panel .lp-slider-wrap { position: relative; width: 260px; height: 18px; }
.layer-panel .lp-slider { -webkit-appearance: none; appearance: none; position: relative; width: 100%; height: 100%; margin: 0; background: transparent; cursor: pointer; z-index: 1; }
.layer-panel .lp-slider::-webkit-slider-runnable-track { height: 2px; background: #ccc; }
.layer-panel .lp-slider::-webkit-slider-thumb { -webkit-appearance: none; width: 12px; height: 12px; margin-top: -5px; border-radius: 50%; background: #111; }
.layer-panel .lp-slider::-moz-range-track { height: 2px; background: #ccc; }
.layer-panel .lp-slider::-moz-range-thumb { width: 12px; height: 12px; border: none; border-radius: 50%; background: #111; }
.layer-panel .lp-t { position: absolute; top: 12px; width: 1px; height: 4px; background: #bbb; pointer-events: none; }
.layer-panel .lp-marker { position: absolute; top: 1px; width: 3px; height: 14px; background: rgba(255,136,0,0.55); border-radius: 1px; pointer-events: none; }
/* one shared WebGL canvas (and its offscreen snapshot) sits behind the pane row;
   the pane divs above it are transparent hit targets for per-pane orbit controls */
.layer-panel .lp-panes { display: flex; gap: 10px; position: relative; }
.layer-panel .lp-panes > canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; pointer-events: none; z-index: 0; }
.layer-panel .lp-pane { position: relative; flex: 1 1 50%; min-width: 0; height: 440px; touch-action: none; cursor: grab; z-index: 1; }
.layer-panel .lp-pane:active { cursor: grabbing; }
.layer-panel .lp-title { position: absolute; top: 4px; left: 0; right: 0; text-align: center; font-size: 12.5px; color: #555; pointer-events: none; z-index: 2; }
.layer-panel .lp-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.layer-panel .lp-hint { position: absolute; right: 8px; bottom: 6px; font-size: 10px; color: #bbb; pointer-events: none; }
/* stacked: flex-basis must not be a percentage of the (indefinite) column height */
@media (max-width: 680px) { .layer-panel .lp-panes { flex-direction: column; } .layer-panel .lp-pane { flex: 0 0 auto; } }
`;

// Viridis colormap (11 anchors), t in [0,1] -> [r,g,b] in [0,1].
const VIRIDIS = [
  [0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530],
  [0.207, 0.372, 0.553], [0.164, 0.471, 0.558], [0.128, 0.567, 0.551],
  [0.135, 0.659, 0.518], [0.267, 0.749, 0.441], [0.478, 0.821, 0.318],
  [0.741, 0.873, 0.150], [0.993, 0.906, 0.144],
];
function viridis(t) {
  t = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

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
  const { counts, layers, highlight } = data;
  const nLayers = layers.length, N = counts.length;
  const P = layers[0].proj[0].length;                       // 3 (single) or 6 (double)
  const paneSpecs = P >= 6
    ? [{ pcs: [0, 1, 2], title: "PCs 1–3" }, { pcs: [3, 4, 5], title: "PCs 4–6" }]
    : [{ pcs: [0, 1, 2], title: "PCs 1–3" }];
  // highlight may be a single layer or a [lo, hi] range (rendered as a band);
  // data.initial picks the starting layer (default: middle of the band)
  const hasHighlight = highlight != null;
  const [hLo, hHi] = Array.isArray(highlight) ? highlight : [highlight, highlight];
  const initial = data.initial ?? (hasHighlight ? Math.round((hLo + hHi) / 2) : Math.floor(nLayers / 2));

  // per-layer projections as flat Float32Arrays of shape (N, P)
  const pos = layers.map(L => Float32Array.from(L.proj.flat()));

  if (!document.querySelector("style[data-layer-panel]")) {
    const style = document.createElement("style");
    style.dataset.layerPanel = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("layer-panel");
  el.innerHTML = `
    <div class="lp-top">
      <div class="lp-legend"><span class="lp-caption">character count since line start:</span>
        <span class="lp-lmin"></span><canvas width="120" height="10"></canvas><span class="lp-lmax"></span></div>
      <div class="lp-slider-area">
        <span class="lp-label"></span>
        <div class="lp-slider-wrap">
          <input class="lp-slider" type="range" min="0" max="${nLayers - 1}" value="${initial}">
          <div class="lp-marker"></div>
        </div>
      </div>
    </div>
    <div class="lp-panes">${paneSpecs.map(s => `
      <div class="lp-pane">
        <div class="lp-title">${s.title}</div>
        <div class="lp-tip"></div>
        <div class="lp-hint">drag to rotate &middot; scroll to zoom</div>
      </div>`).join("")}
    </div>`;

  // ---- count legend gradient ----
  const cMin = Math.min(...counts), cMax = Math.max(...counts);
  const lg = el.querySelector(".lp-legend canvas").getContext("2d");
  for (let x = 0; x < 120; x++) {
    const col = viridis(x / 119);
    lg.fillStyle = `rgb(${col[0] * 255},${col[1] * 255},${col[2] * 255})`;
    lg.fillRect(x, 0, 1, 10);
  }
  el.querySelector(".lp-lmin").textContent = `${cMin}`;
  el.querySelector(".lp-lmax").textContent = `${cMax} chars`;

  // ---- layer slider ticks + highlight marker (thumb-center aligned) ----
  const slider = el.querySelector(".lp-slider");
  const label = el.querySelector(".lp-label");
  const wrap = el.querySelector(".lp-slider-wrap");
  for (let i = 0; i < nLayers; i++) {
    const p = i / (nLayers - 1);
    const tick = document.createElement("div");
    tick.className = "lp-t";
    tick.style.left = `calc(${p * 100}% + ${(0.5 - p) * THUMB - 0.5}px)`;
    wrap.appendChild(tick);
  }
  const pLo = hLo / (nLayers - 1), pHi = hHi / (nLayers - 1);
  const marker = el.querySelector(".lp-marker");
  if (hasHighlight) {
    marker.style.left = `calc(${pLo * 100}% + ${(0.5 - pLo) * THUMB - 1.5}px)`;
    marker.style.width = `calc(${(pHi - pLo) * 100}% + ${3 - (pHi - pLo) * THUMB}px)`;
  } else marker.remove();

  // ====================== shared renderer (one WebGL context) ======================
  // The renderer and its canvas are created lazily and destroyed while offscreen
  // (see header). `renderer === null` means "no live context right now".
  const panesRow = el.querySelector(".lp-panes");
  const snapshot = document.createElement("canvas");   // 2D copy shown while torn down
  snapshot.style.display = "none";
  panesRow.prepend(snapshot);
  let renderer = null, canvas = null;
  let visible = false, rebuildTimer = null;

  let needRender = false;
  function requestRender() {
    if (needRender || !renderer) return; needRender = true;
    requestAnimationFrame(() => { needRender = false; renderAll(); });
  }
  function renderAll() {
    if (!renderer) return;
    const H = panesRow.clientHeight;
    for (const p of panes) {
      // pane rect in CSS px relative to the row (its offsetParent); Three scales
      // viewport/scissor by the pixel ratio itself. GL y runs bottom-up.
      const c = p.container, w = c.offsetWidth, h = c.offsetHeight;
      if (!w || !h) continue;
      renderer.setViewport(c.offsetLeft, H - c.offsetTop - h, w, h);
      renderer.setScissor(c.offsetLeft, H - c.offsetTop - h, w, h);
      p.camera.aspect = w / h; p.camera.updateProjectionMatrix();
      // point sprites are sized against the full canvas height, so keep their
      // on-screen size fixed when the panes stack vertically (canvas taller than pane)
      p.points.material.size = POINT_SIZE * h / H;
      renderer.render(p.scene, p.camera);
    }
  }

  function onContextLost() {
    teardown(false);
    scheduleBuild(1000);
  }
  function build() {
    if (renderer) return;
    try {
      canvas = document.createElement("canvas");
      panesRow.prepend(canvas);
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (err) {                                      // e.g. context budget exhausted
      console.warn("layer-panel: WebGL context unavailable, retrying", err);
      canvas?.remove(); canvas = null; renderer = null;
      scheduleBuild(1000);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xffffff, 1);
    renderer.setScissorTest(true);
    canvas.addEventListener("webglcontextlost", onContextLost);
    const w = panesRow.clientWidth, h = panesRow.clientHeight;
    if (w && h) renderer.setSize(w, h, false);
    renderAll();                                          // synchronous: no blank frame
    snapshot.style.display = "none";
  }
  function teardown(takeSnapshot) {
    if (!renderer) return;
    if (takeSnapshot) {
      try {
        renderAll();                                      // fresh frame, then copy it out
        snapshot.width = canvas.width; snapshot.height = canvas.height;
        snapshot.getContext("2d").drawImage(canvas, 0, 0);
        snapshot.style.display = "block";
      } catch (err) { snapshot.style.display = "none"; }
    } else {
      snapshot.style.display = "none";                    // lost context: nothing to copy
    }
    canvas.removeEventListener("webglcontextlost", onContextLost);
    renderer.dispose();
    if (!renderer.getContext().isContextLost()) renderer.forceContextLoss();
    canvas.remove();
    canvas = null; renderer = null;
  }
  function scheduleBuild(ms) {
    clearTimeout(rebuildTimer);
    rebuildTimer = setTimeout(() => { if (visible) build(); }, ms);
  }
  // rootMargin starts the rebuild a little before the figure scrolls into view
  new IntersectionObserver(entries => {
    visible = entries[entries.length - 1].isIntersecting;
    if (visible) build(); else teardown(true);
  }, { rootMargin: "200px 0px" }).observe(panesRow);
  new ResizeObserver(() => {
    if (!renderer) return;
    const w = panesRow.clientWidth, h = panesRow.clientHeight;
    if (w && h) renderer.setSize(w, h, false);
    requestRender();
  }).observe(panesRow);

  // =============================== panes ===============================
  function makePane(container, spec) {
    const tip = container.querySelector(".lp-tip");
    const orbit = { theta: 0.7, phi: 1.05, zoom: 1 };

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);

    // round sprite so points render as discs; opaque cutout (alphaTest) keeps the
    // depth buffer authoritative, so occlusion between points is always correct
    const disc = (() => {
      const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
      const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
      return new THREE.CanvasTexture(c);
    })();

    const posArr = new Float32Array(N * 3);
    const colArr = new Float32Array(N * 3);
    counts.forEach((c, i) => {
      const col = viridis((c - cMin) / (cMax - cMin));
      colArr[3 * i] = col[0]; colArr[3 * i + 1] = col[1]; colArr[3 * i + 2] = col[2];
    });
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
    const points = new THREE.Points(geom, new THREE.PointsMaterial({
      size: POINT_SIZE, map: disc, alphaTest: 0.5, transparent: true,
      vertexColors: true, sizeAttenuation: true,
    }));
    scene.add(points);
    // line through the centroids in count order (rows are sorted by count); it
    // shares the points' position buffer, so it follows every layer update
    const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: 0x999999, transparent: true, opacity: 0.45 }));
    scene.add(line);

    // ----- Plotly-style axis cube: gridlines on the 3 back planes + tick/title
    // sprites on the outer corner edges, recomputed on camera moves. Each layer is
    // shown centered and uniformly scaled (equal aspect) to fill a ~[-1,1] cube.
    const gridGeom = new THREE.BufferGeometry();
    const gridLines = new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: 0xd8d8d8, transparent: true, opacity: 0.9 }));
    gridLines.renderOrder = -1; scene.add(gridLines);

    let dlo = [0, 0, 0], dhi = [0, 0, 0], tickD = [[], [], []];
    let sprites = [], tickSprites = [[], [], []], titleSprites = [];
    const labelPad = 0.14;

    function makeLabel(text, fs, color) {
      const mp = 6, c = document.createElement("canvas"), g = c.getContext("2d");
      const font = `${fs}px -apple-system, Helvetica, Arial, sans-serif`;
      g.font = font; c.width = Math.ceil(g.measureText(text).width + 2 * mp); c.height = fs + 2 * mp;
      g.font = font; g.fillStyle = color; g.textBaseline = "middle"; g.fillText(text, mp, c.height / 2);
      const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
      const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
      const sc = 0.0028; spr.scale.set(c.width * sc, c.height * sc, 1); spr.renderOrder = 10;
      scene.add(spr); sprites.push(spr);
      return spr;
    }

    function rebuildLabels(li, lo, hi, mid, k) {
      for (const s of sprites) { scene.remove(s); s.material.map.dispose(); s.material.dispose(); }
      sprites = []; tickSprites = [[], [], []]; titleSprites = [];
      const evr = layers[li].evr;
      for (let d = 0; d < 3; d++) {
        const vals = niceTicks(lo[d], hi[d], 4);
        tickD[d] = vals.map(v => (v - mid[d]) * k);
        tickSprites[d] = vals.map(v => makeLabel(fmt(v), 22, "rgba(110,110,110,0.95)"));
        titleSprites.push(makeLabel(`PC${spec.pcs[d] + 1} (${(evr[spec.pcs[d]] * 100).toFixed(1)}%)`, 30, "rgba(70,70,70,0.95)"));
      }
    }

    function updateAxes() {
      const cr = [camera.position.x, camera.position.y, camera.position.z];
      const plane = [0, 0, 0], osign = [0, 0, 0];   // back-plane coord per axis + outward sign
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
        tickD[d].forEach((tc, i) => { const p = [0, 0, 0]; p[d] = tc; p[a] = oa; p[b] = ob; tickSprites[d][i].position.set(p[0], p[1], p[2]); });
        const p = [0, 0, 0]; p[d] = (dlo[d] + dhi[d]) / 2; p[a] = plane[a] + osign[a] * labelPad * 2.2; p[b] = plane[b] + osign[b] * labelPad * 2.2;
        titleSprites[d].position.set(p[0], p[1], p[2]);
      }
    }

    function setLayer(li) {
      const S = pos[li], pcs = spec.pcs;
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++) {
        const v = S[i * P + pcs[j]];
        if (v < lo[j]) lo[j] = v;
        if (v > hi[j]) hi[j] = v;
      }
      const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
      const k = 2 / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
      for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++)
        posArr[i * 3 + j] = (S[i * P + pcs[j]] - mid[j]) * k;
      geom.attributes.position.needsUpdate = true;
      geom.computeBoundingSphere();
      for (let d = 0; d < 3; d++) { dlo[d] = (lo[d] - mid[d]) * k; dhi[d] = (hi[d] - mid[d]) * k; }
      rebuildLabels(li, lo, hi, mid, k);
      updateAxes();
      requestRender();
    }

    // ---- camera orbit (hand-rolled spherical controls) ----
    function updateCam() {
      const r = 3.4 * orbit.zoom;
      camera.position.set(
        r * Math.sin(orbit.phi) * Math.sin(orbit.theta),
        r * Math.cos(orbit.phi),
        r * Math.sin(orbit.phi) * Math.cos(orbit.theta));
      camera.lookAt(0, 0, 0);
    }
    function refreshCam() { updateCam(); updateAxes(); requestRender(); }

    // pointer events land on the transparent pane div above the shared canvas
    let dragging = false, px = 0, py = 0;
    container.addEventListener("pointerdown", e => {
      if (!renderer) build();                             // revive a dead context on interaction
      dragging = true; px = e.clientX; py = e.clientY; container.setPointerCapture(e.pointerId);
    });
    container.addEventListener("pointermove", e => {
      if (dragging) {
        const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
        orbit.theta -= dx * 0.01; orbit.phi = Math.min(Math.max(orbit.phi - dy * 0.01, 0.05), Math.PI - 0.05);
        refreshCam(); hideTip();
      } else {
        hoverTip(e);
      }
    });
    container.addEventListener("pointerup", () => { dragging = false; });
    container.addEventListener("wheel", e => {
      e.preventDefault();
      orbit.zoom = Math.min(Math.max(orbit.zoom * Math.exp(e.deltaY * 0.001), 0.4), 3);
      refreshCam();
    }, { passive: false });
    container.addEventListener("pointerleave", hideTip);

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    function hoverTip(e) {
      const r = container.getBoundingClientRect();
      ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1; ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);
      raycaster.params.Points.threshold = 0.035;
      const hit = raycaster.intersectObject(points, false)[0];
      if (hit) {
        tip.textContent = `count ${counts[hit.index]}`;
        tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
      } else hideTip();
    }
    function hideTip() { tip.style.opacity = 0; }

    updateCam();
    return { setLayer, scene, camera, points, container };
  }

  const panes = [...el.querySelectorAll(".lp-pane")].map((div, i) => makePane(div, paneSpecs[i]));

  function setLayer(li) {
    label.textContent = `Layer ${li}`;
    panes.forEach(p => p.setLayer(li));
  }
  slider.addEventListener("input", () => setLayer(+slider.value));
  setLayer(initial);
}
