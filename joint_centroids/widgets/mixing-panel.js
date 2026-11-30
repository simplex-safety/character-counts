// mixing-panel.js — layer-slider widget: character count centroids (counts 10-150) computed on
// documents wrapped at width 150 and on the same documents wrapped at width 200, projected onto
// the top 3 PCs of both curves together at the selected layer. Each curve is drawn as points
// joined by a line; width 150 in blue, width 200 in orange, both darkening with count.
// Renderer lifecycle, slider and orbit controls follow joint-slider-panel.js
// (one WebGL context, released while offscreen with a 2D snapshot left in place, rebuilt on
// context loss); colors are drawn as given (no Three.js color management).
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { counts: [...], widths: [w0, w1], initial, layers: [{ lo, hi, b64, evr }] }
// where each layer holds the (2 * n_counts, 3) projections, width w0's curve first.

const THREE_URL = "https://esm.sh/three@0.160.0";

const THUMB = 12; // px, must match the CSS slider thumb size
const POINT_SIZE = 0.085;
const HUES = [215, 28]; // degrees: width 150 blue, width 200 orange (matplotlib C0, C1 order)

const CSS = `
.mix-panel { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; }
.mix-panel .mp-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px 18px; padding: 4px 6px 8px; }
.mix-panel .mp-legend { display: grid; grid-template-columns: auto auto auto auto; align-items: center; column-gap: 6px; row-gap: 4px; font-size: 11px; color: #555; }
.mix-panel .mp-legend canvas { display: block; width: 90px; height: 8px; }
.mix-panel .mp-legend .mp-tick { font-size: 10px; color: #888; }
.mix-panel .mp-slider-area { display: flex; align-items: center; gap: 10px; font-size: 13px; }
.mix-panel .mp-label { font-weight: 600; white-space: nowrap; min-width: 4.6em; text-align: right; font-variant-numeric: tabular-nums; }
.mix-panel .mp-slider-wrap { position: relative; width: 260px; height: 18px; }
.mix-panel .mp-slider { -webkit-appearance: none; appearance: none; position: relative; width: 100%; height: 100%; margin: 0; background: transparent; cursor: pointer; z-index: 1; }
.mix-panel .mp-slider::-webkit-slider-runnable-track { height: 2px; background: #ccc; }
.mix-panel .mp-slider::-webkit-slider-thumb { -webkit-appearance: none; width: 12px; height: 12px; margin-top: -5px; border-radius: 50%; background: #111; }
.mix-panel .mp-slider::-moz-range-track { height: 2px; background: #ccc; }
.mix-panel .mp-slider::-moz-range-thumb { width: 12px; height: 12px; border: none; border-radius: 50%; background: #111; }
.mix-panel .mp-t { position: absolute; top: 12px; width: 1px; height: 4px; background: #bbb; pointer-events: none; }
.mix-panel .mp-pane { position: relative; height: 400px; touch-action: none; cursor: grab; }
.mix-panel .mp-pane:active { cursor: grabbing; }
.mix-panel .mp-pane > canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
.mix-panel .mp-evr { position: absolute; bottom: 4px; left: 8px; font-size: 10px; color: #aaa; pointer-events: none; }
.mix-panel .mp-hint { position: absolute; bottom: 4px; right: 8px; font-size: 10px; color: #aaa; pointer-events: none; }
.mix-panel .mp-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
`;

// HSL -> RGB (CSS hsl()), all in [0,1]
function hsl2rgb(h, s, l) {
  const k = n => (n + h * 12) % 12, a = s * Math.min(l, 1 - l);
  const f = n => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0), f(8), f(4)];
}
const css = c => `rgb(${c.map(v => Math.round(v * 255)).join(",")})`;

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const THREE = await import(THREE_URL);
  THREE.ColorManagement.enabled = false;
  const { counts, widths, layers } = data;
  const nLayers = layers.length, nC = counts.length, N = 2 * nC;
  const cMin = counts[0], cMax = counts[nC - 1];

  // per-layer projections (N, 3), decoded from per-PC uint16 quantization
  const pos = layers.map(L => {
    const bin = atob(L.b64), out = new Float32Array(N * 3);
    for (let j = 0; j < 3; j++) {
      const l0 = L.lo[j], span = (L.hi[j] - l0) / 65535;
      for (let i = 0; i < N; i++) {
        const k = (i * 3 + j) * 2;
        out[i * 3 + j] = l0 + (bin.charCodeAt(k) | (bin.charCodeAt(k + 1) << 8)) * span;
      }
    }
    return out;
  });

  // curve k: hue HUES[k], lightness 72% -> 30% with count
  const color = (k, c) => hsl2rgb(HUES[k] / 360, 0.85, 0.72 - 0.42 * (c - cMin) / (cMax - cMin));

  if (!document.querySelector("style[data-mix-panel]")) {
    const style = document.createElement("style");
    style.dataset.mixPanel = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("mix-panel");
  el.innerHTML = `
    <div class="mp-top">
      <div class="mp-legend">${widths.map(w => `
        <span>width ${w}</span><span class="mp-tick">${cMin}</span><canvas width="180" height="16"></canvas><span class="mp-tick">${cMax}</span>`).join("")}
        <span></span><span></span><span class="mp-tick" style="text-align:center">character count</span><span></span>
      </div>
      <div class="mp-slider-area">
        <span class="mp-label"></span>
        <div class="mp-slider-wrap">
          <input class="mp-slider" type="range" min="0" max="${nLayers - 1}" value="${data.initial}">
        </div>
      </div>
    </div>
    <div class="mp-pane">
      <div class="mp-tip"></div>
      <div class="mp-evr"></div>
      <div class="mp-hint">drag to rotate &middot; scroll to zoom</div>
    </div>`;

  el.querySelectorAll(".mp-legend canvas").forEach((cv, k) => {
    const g = cv.getContext("2d");
    for (let x = 0; x < 180; x++) { g.fillStyle = css(color(k, cMin + (cMax - cMin) * (x + 0.5) / 180)); g.fillRect(x, 0, 1, 16); }
  });

  const slider = el.querySelector(".mp-slider");
  const label = el.querySelector(".mp-label");
  const wrap = el.querySelector(".mp-slider-wrap");
  for (let i = 0; i < nLayers; i++) {
    const p = i / (nLayers - 1), tick = document.createElement("div");
    tick.className = "mp-t";
    tick.style.left = `calc(${p * 100}% + ${(0.5 - p) * THUMB - 0.5}px)`;
    wrap.appendChild(tick);
  }

  // ====================== renderer (one WebGL context) ======================
  const container = el.querySelector(".mp-pane");
  const tip = container.querySelector(".mp-tip");
  const evrEl = container.querySelector(".mp-evr");
  const snapshot = document.createElement("canvas");
  snapshot.style.display = "none";
  container.prepend(snapshot);
  let renderer = null, canvas = null, visible = false, rebuildTimer = null, needRender = false;

  function requestRender() {
    if (needRender || !renderer) return; needRender = true;
    requestAnimationFrame(() => { needRender = false; if (renderer) renderer.render(scene, camera); });
  }
  function onContextLost() { teardown(false); scheduleBuild(1000); }
  function build() {
    if (renderer) return;
    try {
      canvas = document.createElement("canvas");
      container.prepend(canvas);
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (err) {
      console.warn("mixing-panel: WebGL context unavailable, retrying", err);
      canvas?.remove(); canvas = null; renderer = null;
      scheduleBuild(1000);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.setClearColor(0xffffff, 1);
    canvas.addEventListener("webglcontextlost", onContextLost);
    resize();
    renderer.render(scene, camera);
    snapshot.style.display = "none";
  }
  function teardown(takeSnapshot) {
    if (!renderer) return;
    if (takeSnapshot) {
      try {
        renderer.render(scene, camera);
        snapshot.width = canvas.width; snapshot.height = canvas.height;
        snapshot.getContext("2d").drawImage(canvas, 0, 0);
        snapshot.style.display = "block";
      } catch (err) { snapshot.style.display = "none"; }
    } else snapshot.style.display = "none";
    canvas.removeEventListener("webglcontextlost", onContextLost);
    renderer.dispose();
    if (!renderer.getContext().isContextLost()) renderer.forceContextLoss();
    canvas.remove(); canvas = null; renderer = null;
  }
  function scheduleBuild(ms) {
    clearTimeout(rebuildTimer);
    rebuildTimer = setTimeout(() => { if (visible) build(); }, ms);
  }
  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!renderer || !w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.zoom = 0.9 * Math.min(1, w / h); camera.updateProjectionMatrix();
    requestRender();
  }
  new IntersectionObserver(entries => {
    visible = entries[entries.length - 1].isIntersecting;
    if (visible) build(); else teardown(true);
  }, { rootMargin: "200px 0px" }).observe(container);
  new ResizeObserver(resize).observe(container);

  // =============================== scene ===============================
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 100);
  // Three.js axes: x = PC1, y (up) = PC3, z = -PC2
  const AX_PC = [0, 2, 1], AX_SIGN = [1, 1, -1];
  const orbit = { theta: -20 * Math.PI / 180, phi: (90 - 18) * Math.PI / 180, zoom: 1 };

  const disc = (() => {
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();
  const posArr = new Float32Array(N * 3), colArr = new Float32Array(N * 3);
  for (let k = 0; k < 2; k++) for (let i = 0; i < nC; i++) colArr.set(color(k, counts[i]), (k * nC + i) * 3);
  const posAttr = new THREE.BufferAttribute(posArr, 3);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", posAttr);
  geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  const points = new THREE.Points(geom, new THREE.PointsMaterial({
    size: POINT_SIZE, map: disc, alphaTest: 0.5, transparent: true, vertexColors: true, sizeAttenuation: true }));
  scene.add(points);
  // one polyline per curve, sharing the point buffer
  for (let k = 0; k < 2; k++) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", posAttr);
    g.setAttribute("color", geom.getAttribute("color"));
    g.setDrawRange(k * nC, nC);
    scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true })));
  }

  function setLayer(li) {
    label.textContent = `Layer ${li}`;
    const S = pos[li];
    // center and scale (equal aspect) so the longest side spans [-1, 1]
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < N; i++) for (let d = 0; d < 3; d++) {
      const u = AX_SIGN[d] * S[i * 3 + AX_PC[d]];
      if (u < lo[d]) lo[d] = u;
      if (u > hi[d]) hi[d] = u;
    }
    const mid = [0, 1, 2].map(d => (lo[d] + hi[d]) / 2);
    const s = 2 / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    for (let i = 0; i < N; i++) for (let d = 0; d < 3; d++)
      posArr[i * 3 + d] = (AX_SIGN[d] * S[i * 3 + AX_PC[d]] - mid[d]) * s;
    posAttr.needsUpdate = true;
    geom.computeBoundingSphere();
    evrEl.textContent = "PC1–3: " + layers[li].evr.map(v => `${(v * 100).toFixed(1)}%`).join(", ");
    requestRender();
  }

  function updateCam() {
    const r = 5.5 * orbit.zoom;
    camera.position.set(r * Math.sin(orbit.phi) * Math.sin(orbit.theta), r * Math.cos(orbit.phi),
                        r * Math.sin(orbit.phi) * Math.cos(orbit.theta));
    camera.lookAt(0, 0, 0);
    requestRender();
  }

  let dragging = false, px = 0, py = 0;
  container.addEventListener("pointerdown", e => {
    if (!renderer) build();
    dragging = true; px = e.clientX; py = e.clientY; container.setPointerCapture(e.pointerId);
  });
  container.addEventListener("pointermove", e => {
    if (dragging) {
      const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
      orbit.theta -= dx * 0.01; orbit.phi = Math.min(Math.max(orbit.phi - dy * 0.01, 0.05), Math.PI - 0.05);
      updateCam(); tip.style.opacity = 0;
    } else hoverTip(e);
  });
  container.addEventListener("pointerup", () => { dragging = false; });
  container.addEventListener("wheel", e => {
    e.preventDefault();
    orbit.zoom = Math.min(Math.max(orbit.zoom * Math.exp(e.deltaY * 0.001), 0.4), 3);
    updateCam();
  }, { passive: false });
  container.addEventListener("pointerleave", () => { tip.style.opacity = 0; });

  const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function hoverTip(e) {
    const r = container.getBoundingClientRect();
    ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1; ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    raycaster.params.Points.threshold = 0.02;
    const hit = raycaster.intersectObject(points, false)[0];
    if (!hit) { tip.style.opacity = 0; return; }
    const k = Math.floor(hit.index / nC), c = counts[hit.index % nC];
    tip.textContent = `width ${widths[k]}, count ${c} (${widths[k] - c} remaining)`;
    tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
  }

  slider.addEventListener("input", () => setLayer(+slider.value));
  updateCam();
  setLayer(data.initial);
}
