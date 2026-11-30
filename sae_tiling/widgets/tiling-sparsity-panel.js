// tiling-sparsity-panel.js — dependency-free three-column widget comparing how SAEs of
// different sparsity (average L0) tile the character count manifold. Three.js is
// imported inside the module from a CDN; nothing else.
//
// One column per SAE, each headed by its L0. Top of each column (Three.js / WebGL):
// the character count centroids (mean residual stream, PC1-3), the centroids of the
// SAE reconstruction using only the selected latents, and each selected latent's
// decoder direction as an arrow from the decoder bias b_dec. Bottom (SVG): the
// latents' tuning curves p(latent fires | char count). This is the per-SAE content of
// char-tiling-panel.js laid out side by side, with the same styling.
//
// All runs share the same corpus and harvest, so the full centroids and the PCA basis
// are identical across columns. The three 3D panes therefore share one camera and one
// centering/scale: dragging or zooming any pane moves all three, so the reconstructions
// stay directly comparable. Selection is per column (click a tuning curve or an
// arrow); the selected latent's curve is emphasized and both point sets in that
// column are recolored by its p(fires | char count).
//
// WebGL context budget: each 3D pane holds a context only while near the viewport
// (IntersectionObserver), leaving a snapshot image when released, and rebuilds after
// an eviction (webglcontextlost) — same lifecycle as char-tiling-panel.js.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may forbid
// fetch) or is fetched from config.src.

const THREE_URL = "https://esm.sh/three@0.160.0";
const FONT = `-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif`;

const CSS = `
.tiling-sparsity { font-family: ${FONT}; color: #2a2a2a; }
.tiling-sparsity .ts-legend { font-size: 11px; color: #555; display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 2px 4px 8px; }
.tiling-sparsity .ts-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.tiling-sparsity .ts-head { text-align: center; padding: 0 0 2px; }
.tiling-sparsity .ts-title { font-size: 13px; font-weight: 600; color: #222; }
.tiling-sparsity .ts-sub { font-size: 11px; color: #888; }
.tiling-sparsity .ts-spiral { position: relative; height: 220px; touch-action: none; cursor: grab; user-select: none; }
.tiling-sparsity .ts-spiral:active { cursor: grabbing; }
.tiling-sparsity .ts-spiral canvas, .tiling-sparsity .ts-snap { position: absolute; left: 0; top: 0; width: 100%; height: 100%; }
.tiling-sparsity .ts-spiral canvas { display: block; }
.tiling-sparsity .ts-snap { pointer-events: none; }
.tiling-sparsity .ts-snap[hidden] { display: none; }
.tiling-sparsity .ts-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.tiling-sparsity .ts-curves { height: 170px; }
.tiling-sparsity .ts-curves svg { width: 100%; height: 100%; display: block; }
.tiling-sparsity .ts-curves path.ts-curve { fill: none; cursor: pointer; }
.tiling-sparsity .ts-axis { stroke: #bbb; stroke-width: 1; }
.tiling-sparsity .ts-tick { fill: #888; font-size: 10px; }
.tiling-sparsity .ts-axislabel { fill: #555; font-size: 11px; }
.tiling-sparsity .ts-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 10px; font-size: 12px; padding: 8px 6px 2px; margin-top: 6px; border-top: 1px solid #eee; }
.tiling-sparsity .ts-caption { color: #888; }
.tiling-sparsity .ts-controls button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #333; }
.tiling-sparsity .ts-controls button:hover { background: #f2f2f2; }
@media (max-width: 560px) { .tiling-sparsity .ts-cols { grid-template-columns: minmax(0, 1fr); } }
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

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { char_counts, proj, evr, panels } = data;
  const THREE = await import(THREE_URL);

  if (!document.querySelector("style[data-tiling-sparsity]")) {
    const style = document.createElement("style");
    style.dataset.tilingSparsity = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("tiling-sparsity");
  el.innerHTML = `
    <div class="ts-legend">
      <span>&#9679; centroids of full activation vectors</span>
      <span>&#9632; centroids of reconstructed activations using subset of latents</span>
    </div>
    <div class="ts-cols"></div>
    <div class="ts-controls">
      <span class="ts-caption">click a tuning curve or arrow to highlight a latent &middot; drag to rotate (all panels rotate together) &middot; scroll to zoom</span>
      <button class="ts-clear">Clear selection</button>
    </div>`;
  const colsDiv = el.querySelector(".ts-cols");

  const cMin = Math.min(...char_counts), cMax = Math.max(...char_counts);
  const css = c => `rgb(${c[0]},${c[1]},${c[2]})`;
  const svgNS = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

  // ---- shared 3D frame: one center/scale/arrow scale over all panels ----
  // Arrow length is set relative to the spread of the data points (radius of the point
  // cloud around its mean); the frame (center, radius0, axis box) is then the bounding
  // box of points + arrow tips, so the camera orbits the middle of what is drawn.
  const pts = proj.slice();
  for (const P of panels) pts.push(...P.proj_recon, P.b_dec);
  const mean = [0, 1, 2].map(j => pts.reduce((s, p) => s + p[j], 0) / pts.length);
  let spread = 0;
  for (const p of pts) spread = Math.max(spread, Math.hypot(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]));
  let maxNorm = 0;
  for (const P of panels) for (const L of P.latents) maxNorm = Math.max(maxNorm, Math.hypot(L.dir[0], L.dir[1], L.dir[2]));
  const arrowScale = 0.4 * spread / (maxNorm || 1);
  const all = pts.slice();
  for (const P of panels) for (const L of P.latents) all.push([0, 1, 2].map(j => P.b_dec[j] + L.dir[j] * arrowScale));
  const bmin = [0, 1, 2].map(j => Math.min(...all.map(p => p[j]))), bmax = [0, 1, 2].map(j => Math.max(...all.map(p => p[j])));
  const ctr = [0, 1, 2].map(j => (bmin[j] + bmax[j]) / 2);
  let radius0 = 0;
  for (const p of all) radius0 = Math.max(radius0, Math.hypot(p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]));
  const lo = bmin.map((v, j) => v - ctr[j]), hi = bmax.map((v, j) => v - ctr[j]);
  const mid = [0, 0, 0];
  const labelPad = radius0 * 0.06;
  const V = p => new THREE.Vector3(p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]);
  const fitPts = all.map(V);   // everything drawn; projected each camera move to frame the view

  // ---- shared camera state (spherical orbit around the origin) ----
  const cam = { theta: 0.7, phi: 1.05, zoom: 1 };   // zoom multiplies the auto-fit scale (mouse wheel)
  const columns = [];
  const onCamera = () => columns.forEach(C => C.cameraChanged());

  // round sprite for the full-centroid points
  const disc = (() => {
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();

  function niceTicks(mn, mx, target) {
    const span = (mx - mn) || 1, raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = []; for (let v = Math.ceil(mn / step) * step; v <= mx + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function makeLabel(text, fs, color) {
    const mp = 6, c = document.createElement("canvas"), g = c.getContext("2d");
    const font = `${fs}px ${FONT}`;
    g.font = font; c.width = Math.ceil(g.measureText(text).width + 2 * mp); c.height = fs + 2 * mp;
    g.font = font; g.fillStyle = color; g.textBaseline = "middle"; g.fillText(text, mp, c.height / 2);
    const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
    const sc = radius0 * 0.0042; spr.scale.set(c.width * sc, c.height * sc, 1); spr.renderOrder = 10;
    return spr;
  }
  // gridline positions only: tick numbers are unreadable at these pane sizes and the
  // PC coordinates carry no meaning of their own
  const tickVals = [0, 1, 2].map(d => niceTicks(lo[d] + ctr[d], hi[d] + ctr[d], 4));

  // ============================ one column per SAE ============================
  for (const P of panels) {
    const { latents } = P;
    const col = document.createElement("div");
    col.innerHTML = `
      <div class="ts-head"><div class="ts-title">L0 = ${P.l0}</div><div class="ts-sub">${P.width} latents &middot; ${latents.length} selected</div></div>
      <div class="ts-spiral"><img class="ts-snap" alt="" hidden><div class="ts-tip"></div></div>
      <div class="ts-curves"></div>`;
    colsDiv.appendChild(col);
    const spiralDiv = col.querySelector(".ts-spiral"), snap = col.querySelector(".ts-snap"), tip = col.querySelector(".ts-tip");
    const curvesDiv = col.querySelector(".ts-curves");
    let selected = null;

    // ---------------- tuning curves (SVG, drawn at true pixel size) ----------------
    const svg = document.createElementNS(svgNS, "svg");
    curvesDiv.appendChild(svg);
    let paths = [];
    function buildCurves() {
      const VW = Math.max(curvesDiv.clientWidth, 120), VH = Math.max(curvesDiv.clientHeight, 120);
      const ml = 40, mr = 8, mt = 8, mb = 34;
      const sx = c => ml + (c - cMin) / (cMax - cMin) * (VW - ml - mr);
      const sy = p => (VH - mb) - p * (VH - mb - mt);
      svg.setAttribute("viewBox", `0 0 ${VW} ${VH}`);
      svg.textContent = "";
      svg.appendChild(mk("line", { class: "ts-axis", x1: ml, y1: VH - mb, x2: VW - mr, y2: VH - mb }));
      svg.appendChild(mk("line", { class: "ts-axis", x1: ml, y1: mt, x2: ml, y2: VH - mb }));
      for (let p = 0; p <= 1.0001; p += 0.5) {
        const y = sy(p);
        svg.appendChild(mk("line", { class: "ts-axis", x1: ml - 4, y1: y, x2: ml, y2: y }));
        const t = mk("text", { class: "ts-tick", x: ml - 7, y: y + 3, "text-anchor": "end" }); t.textContent = p.toFixed(1); svg.appendChild(t);
      }
      const xstep = [10, 20, 40, 50, 100].find(s => (cMax - cMin) / s * 30 <= VW - ml - mr) ?? 100;
      for (let c = Math.ceil(cMin / xstep) * xstep; c <= cMax; c += xstep) {
        const x = sx(c);
        svg.appendChild(mk("line", { class: "ts-axis", x1: x, y1: VH - mb, x2: x, y2: VH - mb + 4 }));
        const t = mk("text", { class: "ts-tick", x, y: VH - mb + 15, "text-anchor": "middle" }); t.textContent = c; svg.appendChild(t);
      }
      const xl = mk("text", { class: "ts-axislabel", x: (ml + VW - mr) / 2, y: VH - 4, "text-anchor": "middle" });
      xl.textContent = "Character count"; svg.appendChild(xl);
      const yc = (mt + VH - mb) / 2;
      const yl = mk("text", { class: "ts-axislabel", x: 11, y: yc, "text-anchor": "middle", transform: `rotate(-90 11 ${yc})` });
      yl.textContent = "p(fires | count)"; svg.appendChild(yl);
      paths = latents.map((L, i) => {
        const d = char_counts.map((c, k) => `${k ? "L" : "M"}${sx(c).toFixed(1)} ${sy(L.p[k]).toFixed(1)}`).join(" ");
        const path = mk("path", { class: "ts-curve", d, stroke: css(L.color) });
        path.addEventListener("click", () => toggle(i));
        path.addEventListener("pointerenter", () => { tip.innerHTML = `latent ${L.id}`; tip.style.opacity = 1; tip.style.left = "50%"; tip.style.top = "6px"; tip.style.transform = "translate(-50%,0)"; });
        path.addEventListener("pointerleave", hideTip);
        svg.appendChild(path);
        return path;
      });
      styleCurves();
    }
    let lastW = 0, lastH = 0;
    new ResizeObserver(() => {
      const w = curvesDiv.clientWidth, h = curvesDiv.clientHeight;
      if (Math.abs(w - lastW) < 2 && Math.abs(h - lastH) < 2) return;
      lastW = w; lastH = h; buildCurves();
    }).observe(curvesDiv);
    function styleCurves() {
      const any = selected !== null;
      paths.forEach((path, i) => {
        const sel = i === selected;
        path.setAttribute("stroke-opacity", any ? (sel ? 1 : 0.1) : 0.85);
        path.setAttribute("stroke-width", sel ? 2.4 : (any ? 1.1 : 1.4));
      });
    }

    // ---------------- 3D scene (renderer-independent) ----------------
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    const rawGeom = new THREE.BufferGeometry().setFromPoints(proj.map(V));
    const rawCol = new Float32Array(char_counts.length * 3);
    rawGeom.setAttribute("color", new THREE.BufferAttribute(rawCol, 3));
    const rawPoints = new THREE.Points(rawGeom, new THREE.PointsMaterial({
      size: radius0 * 0.065, map: disc, alphaTest: 0.5, transparent: true, vertexColors: true, sizeAttenuation: true,
    }));
    scene.add(rawPoints, new THREE.Line(rawGeom, new THREE.LineBasicMaterial({ color: 0x888888, transparent: true, opacity: 0.35 })));
    const recGeom = new THREE.BufferGeometry().setFromPoints(P.proj_recon.map(V));
    const recCol = new Float32Array(char_counts.length * 3);
    recGeom.setAttribute("color", new THREE.BufferAttribute(recCol, 3));
    const recPoints = new THREE.Points(recGeom, new THREE.PointsMaterial({ size: radius0 * 0.06, vertexColors: true, sizeAttenuation: true }));
    const recLine = new THREE.Line(recGeom, new THREE.LineDashedMaterial({ color: 0x999999, transparent: true, opacity: 0.5, dashSize: radius0 * 0.05, gapSize: radius0 * 0.05 }));
    recLine.computeLineDistances();
    scene.add(recPoints, recLine);
    const bdec = new THREE.Mesh(new THREE.SphereGeometry(radius0 * 0.022, 12, 12), new THREE.MeshBasicMaterial({ color: 0x080808 }));
    bdec.position.copy(V(P.b_dec)); scene.add(bdec);

    const yAxis = new THREE.Vector3(0, 1, 0);
    const arrows = latents.map((L, i) => {
      const from = V(P.b_dec);
      const to = from.clone().add(new THREE.Vector3(L.dir[0], L.dir[1], L.dir[2]).multiplyScalar(arrowScale));
      const dir = to.clone().sub(from); const len = dir.length();
      const cyl = new THREE.Mesh(new THREE.CylinderGeometry(radius0 * 0.007, radius0 * 0.007, len, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      cyl.geometry.translate(0, len / 2, 0);
      cyl.position.copy(from); cyl.quaternion.setFromUnitVectors(yAxis, dir.clone().normalize());
      const headTip = new THREE.Mesh(new THREE.SphereGeometry(radius0 * 0.018, 10, 10), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      headTip.position.copy(to);
      cyl.userData.li = i; headTip.userData.li = i;
      scene.add(cyl, headTip);
      return { cyl, headTip, base: new THREE.Color(L.color[0] / 255, L.color[1] / 255, L.color[2] / 255) };
    });
    const pickList = arrows.flatMap(a => [a.cyl, a.headTip]);

    // Plotly-style axis cube: gridlines on the 3 back planes + PC titles and ticks
    const tickC = tickVals.map((vals, d) => vals.map(v => v - ctr[d]));
    const titleSprites = [0, 1, 2].map(d => { const t = makeLabel(`PC${d + 1}`, 26, "#555"); scene.add(t); return t; });
    const gridGeom = new THREE.BufferGeometry();
    const gridLines = new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: 0xe5e3df }));
    gridLines.renderOrder = -1; scene.add(gridLines);
    function updateAxes() {
      const cr = [camera.position.x - mid[0], camera.position.y - mid[1], camera.position.z - mid[2]];
      const plane = [0, 0, 0], osign = [0, 0, 0];
      for (let d = 0; d < 3; d++) { plane[d] = cr[d] >= 0 ? lo[d] : hi[d]; osign[d] = plane[d] < mid[d] ? -1 : 1; }
      const gp = [];
      for (let d = 0; d < 3; d++) {
        const a = (d + 1) % 3, b = (d + 2) % 3, D = plane[d];
        const corner = (va, vb) => { const p = [0, 0, 0]; p[d] = D; p[a] = va; p[b] = vb; return p; };
        for (const ta of tickC[a]) gp.push(...corner(ta, lo[b]), ...corner(ta, hi[b]));
        for (const tb of tickC[b]) gp.push(...corner(lo[a], tb), ...corner(hi[a], tb));
      }
      gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(gp, 3));
      for (let d = 0; d < 3; d++) {
        const a = (d + 1) % 3, b = (d + 2) % 3, oa = plane[a] + osign[a] * labelPad, ob = plane[b] + osign[b] * labelPad;
        const p = [0, 0, 0]; p[d] = (lo[d] + hi[d]) / 2; p[a] = oa; p[b] = ob;
        titleSprites[d].position.set(p[0], p[1], p[2]);
      }
    }

    // With no selection both point sets are colored by character count (Viridis);
    // with a latent selected, by that latent's p(fires | char count).
    function recolor() {
      const L = selected !== null ? latents[selected] : null;
      let peak = 1e-8;
      if (L) for (const v of L.p) peak = Math.max(peak, v);
      for (let k = 0; k < char_counts.length; k++) {
        let c;
        if (L) {
          const p = L.p[k];
          if (p > 0.02) {
            const t = Math.min(Math.max(p / peak, 0.15), 1), lc = L.color, g = 0.8;
            c = [g + (lc[0] / 255 - g) * t, g + (lc[1] / 255 - g) * t, g + (lc[2] / 255 - g) * t];
          } else c = [0.8, 0.8, 0.8];
        } else c = viridis((char_counts[k] - cMin) / (cMax - cMin));
        rawCol.set(c, 3 * k); recCol.set(c, 3 * k);
      }
      rawGeom.attributes.color.needsUpdate = true; recGeom.attributes.color.needsUpdate = true;
      const faded = new THREE.Color(0.86, 0.86, 0.86);
      arrows.forEach((a, i) => {
        const c = (!L || i === selected) ? a.base : a.base.clone().lerp(faded, 0.82);
        a.cyl.material.color.copy(c); a.headTip.material.color.copy(c);
      });
    }

    // ---------------- WebGL context lifecycle ----------------
    let renderer = null, canvas = null, visible = false, needRender = false;
    function requestRender() {
      if (needRender || !renderer) return; needRender = true;
      requestAnimationFrame(() => { needRender = false; if (!renderer) return; renderer.render(scene, camera); snap.hidden = true; });
    }
    function resize() {
      const w = spiralDiv.clientWidth, h = spiralDiv.clientHeight;
      if (!w || !h) return;
      camera.aspect = w / h; camera.updateProjectionMatrix();
      if (columns.length === panels.length) cameraChanged();
      if (renderer) { renderer.setSize(w, h, false); requestRender(); }
    }
    function ensure() {
      if (renderer) return;
      const c = document.createElement("canvas");
      spiralDiv.insertBefore(c, spiralDiv.firstChild);
      canvas = c;
      renderer = new THREE.WebGLRenderer({ canvas: c, antialias: true, alpha: true, powerPreference: "low-power" });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0xffffff, 1);
      c.addEventListener("webglcontextlost", e => {
        e.preventDefault();
        if (canvas !== c) return;
        release(false);
        setTimeout(() => { if (visible) ensure(); }, 1000);
      });
      resize();
    }
    function release(withSnapshot) {
      if (!renderer) return;
      if (withSnapshot) { try { renderer.render(scene, camera); snap.src = canvas.toDataURL(); snap.hidden = false; } catch (_) {} }
      else if (snap.src) snap.hidden = false;
      try { renderer.forceContextLoss(); } catch (_) {}
      renderer.dispose(); canvas.remove();
      renderer = null; canvas = null;
    }
    new IntersectionObserver(entries => {
      visible = entries[0].isIntersecting;
      if (visible) ensure(); else release(true);
    }, { rootMargin: "150px" }).observe(spiralDiv);
    new ResizeObserver(resize).observe(spiralDiv);

    function cameraChanged() {
      // distance at which the bounding sphere just fits the narrower field of view
      const vf = camera.fov * Math.PI / 180, hf = 2 * Math.atan(Math.tan(vf / 2) * camera.aspect);
      const r = radius0 / Math.sin(Math.min(vf, hf) / 2);
      camera.position.set(
        r * Math.sin(cam.phi) * Math.sin(cam.theta),
        r * Math.cos(cam.phi),
        r * Math.sin(cam.phi) * Math.cos(cam.theta));
      camera.lookAt(0, 0, 0);
      // Fit: perspective and the helix's long tail put the projected drawing off-center,
      // so project every drawn point, then scale (camera.zoom) and shift (view offset)
      // the frustum so their screen-space bounding box fills the pane with a small margin.
      // The point set is the same in every column, so all panes stay framed identically.
      updateAxes();   // axis titles depend only on camera position; include them in the fit
      camera.zoom = 1; camera.clearViewOffset(); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const q of fitPts.concat(titleSprites.map(t => t.position))) {
        const v = q.clone().project(camera);
        x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y);
      }
      const s = cam.zoom * 0.9 * Math.min(2 / (x1 - x0), 2 / (y1 - y0));
      const w = spiralDiv.clientWidth || 1, h = spiralDiv.clientHeight || 1;
      camera.zoom = s;
      camera.setViewOffset(w, h, ((x0 + x1) / 2) * s * w / 2, -((y0 + y1) / 2) * s * h / 2, w, h);
      camera.updateProjectionMatrix();
      requestRender();
    }

    // ---------------- pointer interaction ----------------
    const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
    let dragging = false, moved = false, px = 0, py = 0;
    const setNDC = e => { const r = spiralDiv.getBoundingClientRect(); ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1; ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1; };
    spiralDiv.addEventListener("pointerdown", e => {
      ensure(); dragging = true; moved = false; px = e.clientX; py = e.clientY;
      try { spiralDiv.setPointerCapture(e.pointerId); } catch (_) {}
    });
    spiralDiv.addEventListener("pointermove", e => {
      if (dragging) {
        const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        cam.theta -= dx * 0.01; cam.phi = Math.min(Math.max(cam.phi - dy * 0.01, 0.05), Math.PI - 0.05);
        onCamera(); hideTip();
      } else {
        setNDC(e); raycaster.setFromCamera(ndc, camera);
        raycaster.params.Points.threshold = radius0 * 0.04;
        const hit = raycaster.intersectObject(rawPoints, false)[0];
        if (hit) {
          const k = hit.index, r = spiralDiv.getBoundingClientRect();
          let txt = `count = ${char_counts[k]}`;
          if (selected !== null) txt += ` &middot; p=${latents[selected].p[k].toFixed(2)}`;
          tip.innerHTML = txt; tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px";
          tip.style.transform = "translate(-50%,-130%)"; tip.style.opacity = 1;
        } else hideTip();
      }
    });
    spiralDiv.addEventListener("pointerup", e => {
      dragging = false;
      if (!moved) {
        setNDC(e); raycaster.setFromCamera(ndc, camera);
        const hit = raycaster.intersectObjects(pickList, false)[0];
        if (hit) toggle(hit.object.userData.li);
      }
    });
    spiralDiv.addEventListener("wheel", e => {
      e.preventDefault();
      cam.zoom = Math.min(Math.max(cam.zoom * Math.exp(-e.deltaY * 0.001), 0.3), 3);
      onCamera();
    }, { passive: false });
    spiralDiv.addEventListener("pointerleave", hideTip);
    function hideTip() { tip.style.opacity = 0; }

    function toggle(i) { selected = (selected === i) ? null : i; update(); }
    function update() { styleCurves(); recolor(); requestRender(); }
    function clear() { selected = null; update(); }

    columns.push({ cameraChanged, clear });
    resize(); update();
  }

  el.querySelector(".ts-clear").addEventListener("click", () => columns.forEach(C => C.clear()));
  onCamera();
}
