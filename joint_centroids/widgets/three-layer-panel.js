// three-layer-panel.js — the joint (character count × document width) centroids at a few
// fixed layers side by side, one rotatable 3D pane per layer (PCs 1-3 of that layer).
// Adapted from joint-slider-panel.js (same colors, point style,
// projections and orbit controls) and decomposition-panel.js
// (several panes scissored into one shared WebGL canvas); there is no slider.
//
// WebGL context budget (see layer-panel.js): one context, released while the figure is
// offscreen (2D snapshot left in place), rebuilt on context loss.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { counts: [...], widths: [...], panes: [{ layer, view: [elev, azim], lo, hi, b64, evr }] }

const THREE_URL = "https://esm.sh/three@0.160.0";

const POINT_SIZE = 0.1; // world units at the reference viewport (as in joint-slider-panel.js)

const CSS = `
.layer-panel { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; }
.layer-panel .lp-legend { display: grid; grid-template-columns: auto auto auto; column-gap: 3px; row-gap: 2px; font-size: 10px; color: #777; line-height: 1; }
.layer-panel .lp-legend canvas { display: block; width: 60px; height: 60px; border-left: 1px solid #bbb; border-bottom: 1px solid #bbb; }
.layer-panel .lp-legend .lp-ytitle { writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; color: #666; }
.layer-panel .lp-legend .lp-yticks { display: flex; flex-direction: column; justify-content: space-between; text-align: right; }
.layer-panel .lp-legend .lp-xticks { grid-column: 3; display: flex; justify-content: space-between; }
.layer-panel .lp-legend .lp-xtitle { grid-column: 3; text-align: center; color: #666; white-space: nowrap; }
/* one shared WebGL canvas (and its offscreen snapshot) sits behind the pane grid;
   the pane divs above it are transparent hit targets for per-pane orbit controls */
.layer-panel .lp-panes { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; position: relative; }
.layer-panel .lp-panes > canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; pointer-events: none; z-index: 0; }
.layer-panel .lp-pane { position: relative; min-width: 0; height: 280px; touch-action: none; cursor: grab; z-index: 1; }
.layer-panel .lp-pane:active { cursor: grabbing; }
.layer-panel .lp-title { position: absolute; top: 4px; left: 0; right: 0; text-align: center; font-size: 12.5px; font-weight: 600; color: #222; pointer-events: none; z-index: 2; }
.layer-panel .lp-pevr { position: absolute; bottom: 4px; left: 0; right: 0; text-align: center; font-size: 10px; color: #aaa; pointer-events: none; z-index: 2; }
.layer-panel .lp-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.layer-panel .lp-foot { display: flex; justify-content: space-between; align-items: flex-end; gap: 10px; padding: 6px 8px 2px; font-size: 10px; color: #aaa; }
@media (max-width: 560px) { .layer-panel .lp-panes { grid-template-columns: minmax(0, 1fr); } }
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
  const { counts, widths } = data;
  const N = counts.length, P = 3;

  // per pane: projection as a flat Float32Array (N, 3), decoded from per-PC uint16 quantization
  for (const pd of data.panes) {
    const bin = atob(pd.b64), out = new Float32Array(N * P);
    for (let j = 0; j < P; j++) {
      const l0 = pd.lo[j], span = (pd.hi[j] - l0) / 65535;
      for (let i = 0; i < N; i++) {
        const k = (i * P + j) * 2;
        out[i * P + j] = l0 + (bin.charCodeAt(k) | (bin.charCodeAt(k + 1) << 8)) * span;
      }
    }
    pd.pos = out;
  }

  // colors as in joint-slider-panel.js: hue = 240° * (1 - c/W) (blue at line start -> red at
  // line end), lightness 75% -> 30% with W, saturation 80%
  const cMin = Math.min(...counts), cMax = Math.max(...counts);
  const wMin = Math.min(...widths), wMax = Math.max(...widths);
  const color = (c, w) => hsl2rgb((1 - Math.min(c / w, 1)) * 240 / 360, 0.8, 0.75 - 0.45 * (w - wMin) / (wMax - wMin));

  if (!document.querySelector("style[data-layer-panel]")) {
    const style = document.createElement("style");
    style.dataset.layerPanel = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("layer-panel");
  el.innerHTML = `
    <div class="lp-panes">${data.panes.map(pd => `
      <div class="lp-pane">
        <div class="lp-title">Layer ${pd.layer}</div>
        <div class="lp-pevr">PC1–3: ${pd.evr.map(v => `${(v * 100).toFixed(1)}%`).join(", ")}</div>
        <div class="lp-tip"></div>
      </div>`).join("")}
    </div>
    <div class="lp-foot">
      <div class="lp-legend">
        <div class="lp-ytitle">width</div>
        <div class="lp-yticks"><span>${wMax}</span><span>${wMin}</span></div>
        <canvas width="128" height="128"></canvas>
        <div class="lp-xticks"><span>${cMin}</span><span>${cMax}</span></div>
        <div class="lp-xtitle">character count</div>
      </div>
      <span>drag to rotate &middot; scroll to zoom</span>
    </div>`;

  // ---- legend: x = character count, y = width (up); only cells with c <= W exist ----
  const lg = el.querySelector(".lp-legend canvas").getContext("2d");
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) {
    const c = cMin + (cMax - cMin) * (x + 0.5) / 128, w = wMax - (wMax - wMin) * (y + 0.5) / 128;
    if (c > w) continue;
    const col = color(c, w);
    lg.fillStyle = `rgb(${col[0] * 255},${col[1] * 255},${col[2] * 255})`;
    lg.fillRect(x, y, 1, 1);
  }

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
      // fit the cloud horizontally too when the pane is narrower than it is tall
      p.camera.aspect = w / h; p.camera.zoom = 0.88 * Math.min(1, w / h); p.camera.updateProjectionMatrix();
      // point sprites are sized against the full canvas height; keep their on-screen size
      // tied to the pane height instead (panes stack vertically on narrow screens)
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
      console.warn("three-layer-panel: WebGL context unavailable, retrying", err);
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
  const disc = (() => {
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();
  const colArr = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const col = color(counts[i], widths[i]);
    colArr[3 * i] = col[0]; colArr[3 * i + 1] = col[1]; colArr[3 * i + 2] = col[2];
  }

  function makePane(container, pd) {
    const tip = container.querySelector(".lp-tip");
    // Three.js axes: x = PC1, y (up) = PC3, z = -PC2
    const AX_PC = [0, 2, 1], AX_SIGN = [1, 1, -1];
    // initial camera: pd.view = [elevation, azimuth] in degrees (azimuth -110 is the side view
    // of the layer-11 shell used by joint-slider-panel.js)
    const [elev, azim] = pd.view;
    const orbit = { theta: (90 + azim) * Math.PI / 180, phi: (90 - elev) * Math.PI / 180, zoom: 1 };

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 100);

    // center the cloud and scale (equal aspect) so its longest side spans [-1, 1]
    const S = pd.pos, posArr = new Float32Array(N * 3);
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

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
    geom.computeBoundingSphere();
    // opaque disc sprites (alphaTest cutout) keep the depth buffer authoritative,
    // so occlusion between points is always correct
    const points = new THREE.Points(geom, new THREE.PointsMaterial({
      size: POINT_SIZE, map: disc, alphaTest: 0.5, transparent: true,
      vertexColors: true, sizeAttenuation: true,
    }));
    scene.add(points);

    function updateCam() {
      const r = 5.5 * orbit.zoom;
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
        const i = hit.index;
        tip.textContent = `count ${counts[i]}, width ${widths[i]}`;
        tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
      } else hideTip();
    }
    function hideTip() { tip.style.opacity = 0; }

    updateCam();
    return { scene, camera, points, container };
  }

  const panes = [...el.querySelectorAll(".lp-pane")].map((div, i) => makePane(div, data.panes[i]));
  requestRender();
}
