// linechar-slider-panel.js — layer-slider widget for the joint (character count ×
// line number) centroids: a 2×2 of 3D panes showing PC triples 1-3, 2-4, 3-5,
// 4-6 of each layer's PCA(6) projection, with independent cameras. Adapted from
// joint-slider-panel.js (same renderer lifecycle, slider,
// point style and orbit controls); differences:
//  - four panes rendered into ONE shared canvas through scissored viewports (as
//    in prose_character_count/widgets/layer-panel.js);
//  - colors: hue = character
//    count (blue at line start -> red), lightness = line number (line 1 palest,
//    85% -> 25%), saturation 80%; the legend is a count × line square.
//  - in each pane the triple's last PC points up (x = first PC, z = -second PC).
//
// WebGL context budget (see layer-panel.js): one context, released while the
// figure is offscreen (2D snapshot left in place), rebuilt on context loss.

const THREE_URL = "https://esm.sh/three@0.160.0";

const THUMB = 12; // px, must match the CSS slider thumb size
const POINT_SIZE = 0.1; // world units at the reference (single-pane-height) viewport
const TRIPLES = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]];

const CSS = `
.layer-panel { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; }
.layer-panel .lp-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px 18px; padding: 4px 6px 8px; }
.layer-panel .lp-legend { display: grid; grid-template-columns: auto auto auto; column-gap: 3px; row-gap: 2px; font-size: 10px; color: #777; line-height: 1; }
.layer-panel .lp-legend canvas { display: block; width: 72px; height: 72px; border-left: 1px solid #bbb; border-bottom: 1px solid #bbb; }
.layer-panel .lp-legend .lp-ytitle { writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; color: #666; }
.layer-panel .lp-legend .lp-yticks { display: flex; flex-direction: column; justify-content: space-between; text-align: right; }
.layer-panel .lp-legend .lp-xticks { grid-column: 3; display: flex; justify-content: space-between; }
.layer-panel .lp-legend .lp-xtitle { grid-column: 3; text-align: center; color: #666; white-space: nowrap; }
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
/* one shared WebGL canvas (and its offscreen snapshot) sits behind the pane grid;
   the pane divs above it are transparent hit targets for per-pane orbit controls */
.layer-panel .lp-panes { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; position: relative; }
.layer-panel .lp-panes > canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; pointer-events: none; z-index: 0; }
.layer-panel .lp-pane { position: relative; min-width: 0; height: 330px; touch-action: none; cursor: grab; z-index: 1; }
.layer-panel .lp-pane:active { cursor: grabbing; }
.layer-panel .lp-title { position: absolute; top: 4px; left: 0; right: 0; text-align: center; font-size: 12px; color: #666; pointer-events: none; z-index: 2; }
.layer-panel .lp-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.layer-panel .lp-foot { display: flex; justify-content: space-between; gap: 10px; padding: 4px 8px 0; font-size: 10px; color: #aaa; }
@media (max-width: 480px) { .layer-panel .lp-panes { grid-template-columns: 1fr; } }
`;

// HSL -> RGB (CSS hsl()), all in [0,1]
function hsl2rgb(h, s, l) {
  const k = n => (n + h * 12) % 12, a = s * Math.min(l, 1 - l);
  const f = n => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0), f(8), f(4)];
}

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const THREE = await import(THREE_URL);
  THREE.ColorManagement.enabled = false;   // colors pass through as given (see build())
  const { clc: counts, cll: lines, layers, highlight } = data;
  const nLayers = layers.length, N = counts.length;
  const [hLo, hHi] = Array.isArray(highlight) ? highlight : [highlight, highlight];
  const initial = data.initial ?? Math.round((hLo + hHi) / 2);

  // per-layer projections as flat Float32Arrays of shape (N, 6), decoded from
  // per-PC uint16 quantization
  const P = 6;
  const pos = layers.map(L => {
    const bin = atob(L.clo_b64), out = new Float32Array(N * P);
    for (let j = 0; j < P; j++) {
      const l0 = L.clo_lo[j], span = (L.clo_hi[j] - l0) / 65535;
      for (let i = 0; i < N; i++) {
        const k = (i * P + j) * 2;
        out[i * P + j] = l0 + (bin.charCodeAt(k) | (bin.charCodeAt(k + 1) << 8)) * span;
      }
    }
    return out;
  });

  // colors: hue 240° -> 0° with count,
  // lightness 85% -> 25% with line number, saturation 80%
  const cMin = Math.min(...counts), cMax = Math.max(...counts);
  const lMin = Math.min(...lines), lMax = Math.max(...lines);
  const color = (c, ln) => hsl2rgb((240 / 360) * (1 - (c - cMin) / (cMax - cMin)), 0.8, 0.85 - 0.6 * (ln - lMin) / (lMax - lMin));

  if (!document.querySelector("style[data-layer-panel]")) {
    const style = document.createElement("style");
    style.dataset.layerPanel = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("layer-panel");
  el.innerHTML = `
    <div class="lp-top">
      <div class="lp-legend">
        <div class="lp-ytitle">line number</div>
        <div class="lp-yticks"><span>${lMin}</span><span>${lMax}</span></div>
        <canvas width="128" height="128"></canvas>
        <div class="lp-xticks"><span>${cMin}</span><span>${cMax}</span></div>
        <div class="lp-xtitle">character count</div>
      </div>
      <div class="lp-slider-area">
        <span class="lp-label"></span>
        <div class="lp-slider-wrap">
          <input class="lp-slider" type="range" min="0" max="${nLayers - 1}" value="${initial}">
          <div class="lp-marker"></div>
        </div>
      </div>
    </div>
    <div class="lp-panes">${TRIPLES.map(t => `
      <div class="lp-pane">
        <div class="lp-title">PCs ${t[0] + 1}–${t[2] + 1}</div>
        <div class="lp-tip"></div>
      </div>`).join("")}
    </div>
    <div class="lp-foot"><span class="lp-evr"></span><span>drag to rotate &middot; scroll to zoom</span></div>`;

  // ---- legend: x = character count, y = line number (line 1 at the top) ----
  const lg = el.querySelector(".lp-legend canvas").getContext("2d");
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) {
    const col = color(cMin + (cMax - cMin) * (x + 0.5) / 128, lMin + (lMax - lMin) * (y + 0.5) / 128);
    lg.fillStyle = `rgb(${col[0] * 255},${col[1] * 255},${col[2] * 255})`;
    lg.fillRect(x, y, 1, 1);
  }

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
  marker.style.left = `calc(${pLo * 100}% + ${(0.5 - pLo) * THUMB - 1.5}px)`;
  marker.style.width = `calc(${(pHi - pLo) * 100}% + ${3 - (pHi - pLo) * THUMB}px)`;

  // ====================== shared renderer (one WebGL context) ======================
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
      // pane rect in CSS px relative to the grid (its offsetParent); GL y runs bottom-up
      const c = p.container, w = c.offsetWidth, h = c.offsetHeight;
      if (!w || !h) continue;
      renderer.setViewport(c.offsetLeft, H - c.offsetTop - h, w, h);
      renderer.setScissor(c.offsetLeft, H - c.offsetTop - h, w, h);
      p.camera.aspect = w / h; p.camera.updateProjectionMatrix();
      // point sprites are sized against the full canvas height; keep their
      // on-screen size tied to the pane height instead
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
      console.warn("linechar-slider-panel: WebGL context unavailable, retrying", err);
      canvas?.remove(); canvas = null; renderer = null;
      scheduleBuild(1000);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;   // no linear->sRGB re-encode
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
        renderAll();
        snapshot.width = canvas.width; snapshot.height = canvas.height;
        snapshot.getContext("2d").drawImage(canvas, 0, 0);
        snapshot.style.display = "block";
      } catch (err) { snapshot.style.display = "none"; }
    } else {
      snapshot.style.display = "none";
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
  // colors are shared by all panes
  const colArr = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const col = color(counts[i], lines[i]);
    colArr[3 * i] = col[0]; colArr[3 * i + 1] = col[1]; colArr[3 * i + 2] = col[2];
  }
  const colAttr = new THREE.BufferAttribute(colArr, 3);
  const disc = (() => {
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();

  function makePane(container, pcs) {
    const tip = container.querySelector(".lp-tip");
    // Three.js axes: x = PC pcs[0], y (up) = PC pcs[2], z = -PC pcs[1]
    const AX_PC = [pcs[0], pcs[2], pcs[1]], AX_SIGN = [1, 1, -1];
    // initial camera = matplotlib view_init(elev=18, azim=-20), as in the hero video
    const orbit = { theta: (90 - 20) * Math.PI / 180, phi: (90 - 18) * Math.PI / 180, zoom: 1 };

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 100);

    const posArr = new Float32Array(N * 3);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", colAttr);
    // opaque disc sprites (alphaTest cutout) keep the depth buffer authoritative,
    // so occlusion between points is always correct
    const points = new THREE.Points(geom, new THREE.PointsMaterial({
      size: POINT_SIZE, map: disc, alphaTest: 0.5, transparent: true,
      vertexColors: true, sizeAttenuation: true,
    }));
    scene.add(points);

    function setLayer(li) {
      const S = pos[li];
      // center the cloud and scale (equal aspect) so its longest side spans [-1, 1]
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < N; i++) for (let d = 0; d < 3; d++) {
        const u = AX_SIGN[d] * S[i * P + AX_PC[d]];
        if (u < lo[d]) lo[d] = u;
        if (u > hi[d]) hi[d] = u;
      }
      const mid = [0, 1, 2].map(d => (lo[d] + hi[d]) / 2);
      const k = 2 / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
      for (let i = 0; i < N; i++) for (let d = 0; d < 3; d++)
        posArr[i * 3 + d] = (AX_SIGN[d] * S[i * P + AX_PC[d]] - mid[d]) * k;
      geom.attributes.position.needsUpdate = true;
      geom.computeBoundingSphere();
      requestRender();
    }

    function updateCam() {
      const r = 5.0 * orbit.zoom;
      camera.position.set(
        r * Math.sin(orbit.phi) * Math.sin(orbit.theta),
        r * Math.cos(orbit.phi),
        r * Math.sin(orbit.phi) * Math.cos(orbit.theta));
      camera.lookAt(0, 0, 0);
    }
    function refreshCam() { updateCam(); requestRender(); }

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
      raycaster.params.Points.threshold = 0.02;
      const hit = raycaster.intersectObject(points, false)[0];
      if (hit) {
        tip.textContent = `count ${counts[hit.index]}, line ${lines[hit.index]}`;
        tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
      } else hideTip();
    }
    function hideTip() { tip.style.opacity = 0; }

    updateCam();
    return { setLayer, scene, camera, points, container };
  }

  const panes = [...el.querySelectorAll(".lp-pane")].map((div, i) => makePane(div, TRIPLES[i]));
  const evrEl = el.querySelector(".lp-evr");

  function setLayer(li) {
    label.textContent = `Layer ${li}`;
    panes.forEach(p => p.setLayer(li));
    evrEl.textContent = "variance explained: " +
      layers[li].clo_evr.map((v, j) => `PC${j + 1} ${(v * 100).toFixed(1)}%`).join(", ") +
      // additive figure only: how much of the joint centroids' variance the sum reproduces
      (layers[li].r2 != null ? ` · additive fit R² = ${layers[li].r2.toFixed(3)}` : "");
  }
  slider.addEventListener("input", () => setLayer(+slider.value));
  setLayer(initial);
}
