// char-tiling-panel.js — dependency-free two-pane widget for the character-count
// tiling figure (Three.js is imported inside the module from a CDN; nothing else).
//
// Left pane (Three.js / WebGL): the character-count spiral (mean residual stream,
// PC1-3) plus the SAE reconstruction spiral (selected latents only, ablating the
// rest) and each latent's decoder direction as an arrow from the decoder bias b_dec.
// It sits on the left to match the PC1-3 centroid figures elsewhere in the paper.
// Right pane (SVG): p(latent fires | character count) tuning curves, one per latent.
//
// Selection is single-select and shared across everything: a control panel of latent
// chips drives both panes (you can also click a tuning curve or a 3D arrow). The
// selected latent is emphasized in the curves pane and as a bright arrow on the
// spiral, and both spirals are recolored by that latent's p(fires | char count).
//
// Styling matches the char-count-document figure (doc-tiling-panel.js) so the blog's
// tuning-curve figures share one look: system sans, gray axes, rounded chips with a
// soft shadow whose border takes the latent's color when selected.
//
// WebGL context budget: browsers allow only ~8-16 live contexts per page and silently
// evict the oldest once over budget (the frowny-face placeholder), which a long post
// full of embedded figures hits easily. This widget holds a context only while it is
// near the viewport: an IntersectionObserver releases the renderer when scrolled away
// (leaving a snapshot image in place) and rebuilds it on approach; if the browser
// evicts the context anyway, a webglcontextlost handler tears down and rebuilds ~1s
// later, and any pointer-down also revives it. Scene objects (geometries, materials,
// canvas textures) are renderer-independent and re-upload on the next render.
//
// Host page provides nothing; data comes inline via config.data (standalone builds,
// where the host sandbox may forbid fetch) or is fetched from config.src.

const THREE_URL = "https://esm.sh/three@0.160.0";
const FONT = `-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif`;

const CSS = `
.char-tiling { font-family: ${FONT}; color: #2a2a2a; }
.char-tiling .ct-panes { display: flex; gap: 10px; align-items: stretch; }
/* both panes share one fixed height; the curves SVG is redrawn at the pane's true
   pixel size (see buildCurves), so its x-axis sits on the same bottom border as
   the 3D pane instead of the plot floating scrunched at the top */
.char-tiling .ct-spiral { position: relative; flex: 1 1 56%; min-width: 0; height: 460px; touch-action: none; cursor: grab; user-select: none; }
.char-tiling .ct-spiral:active { cursor: grabbing; }
.char-tiling .ct-spiral canvas, .char-tiling .ct-snap { position: absolute; left: 0; top: 0; width: 100%; height: 100%; }
.char-tiling .ct-spiral canvas { display: block; }
.char-tiling .ct-snap { pointer-events: none; }
.char-tiling .ct-snap[hidden] { display: none; }
.char-tiling .ct-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.char-tiling .ct-legend { position: absolute; left: 8px; top: 6px; white-space: nowrap; font-size: 11px; line-height: 1.55; color: #555; background: rgba(255,255,255,0.75); padding: 2px 6px; pointer-events: none; z-index: 2; }
.char-tiling .ct-hint { position: absolute; right: 8px; bottom: 6px; font-size: 10px; color: #888; pointer-events: none; z-index: 2; }
.char-tiling .ct-curves { flex: 0 0 44%; min-width: 0; height: 460px; }
.char-tiling .ct-curves svg { width: 100%; height: 100%; display: block; }
.char-tiling .ct-curves path.ct-curve { fill: none; cursor: pointer; }
.char-tiling .ct-axis { stroke: #bbb; stroke-width: 1; }
.char-tiling .ct-tick { fill: #888; font-size: 10px; }
.char-tiling .ct-axislabel { fill: #555; font-size: 11px; }
.char-tiling .ct-controls { padding: 12px 6px 4px; margin-top: 10px; border-top: 1px solid #eee; }
.char-tiling .ct-btns { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 12px; margin-bottom: 8px; }
.char-tiling .ct-caption { color: #888; }
.char-tiling .ct-btns button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #333; }
.char-tiling .ct-btns button:hover { background: #f2f2f2; }
.char-tiling .ct-chips { display: flex; flex-wrap: wrap; gap: 6px; }
/* constant border-width and font-weight across states so selecting never resizes a chip */
.char-tiling .ct-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 6px 11px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #555; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.char-tiling .ct-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.char-tiling .ct-chip:active { transform: translateY(1px); }
.char-tiling .ct-chip .ct-sw { width: 12px; height: 12px; border-radius: 2px; flex: 0 0 auto; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.15); opacity: 0.5; }
.char-tiling .ct-chip.ct-sel { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.18); }
.char-tiling .ct-chip.ct-sel .ct-sw { opacity: 1; }
/* the legend stays on one line per entry at blog embed widths (920px+ figure); only
   on narrow viewports, where it would run into the curves pane, may it wrap */
@media (max-width: 820px) { .char-tiling .ct-legend { white-space: normal; max-width: calc(100% - 16px); } }
@media (max-width: 680px) { .char-tiling .ct-panes { flex-direction: column; } .char-tiling .ct-curves { flex-basis: auto; } }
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
  const { char_counts, proj, proj_recon, evr, b_dec, latents } = data;
  const n = latents.length;

  const THREE = await import(THREE_URL);

  if (!document.querySelector("style[data-char-tiling]")) {
    const style = document.createElement("style");
    style.dataset.charTiling = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("char-tiling");
  el.innerHTML = `
    <div class="ct-panes">
      <div class="ct-spiral">
        <img class="ct-snap" alt="" hidden>
        <div class="ct-legend">&#9679; centroids of full activation vectors<br>&#9632; centroids of reconstructed activations using subset of latents</div>
        <div class="ct-hint">drag to rotate &middot; scroll to zoom</div>
        <div class="ct-tip"></div>
      </div>
      <div class="ct-curves"></div>
    </div>
    <div class="ct-controls">
      <div class="ct-btns">
        <span class="ct-caption">latents (click to highlight one)</span>
        <button class="ct-clear">Clear selection</button>
      </div>
      <div class="ct-chips"></div>
    </div>`;

  if (n === 0) { el.querySelector(".ct-chips").textContent = "No latents passed the selection thresholds."; return; }

  const cMin = Math.min(...char_counts), cMax = Math.max(...char_counts);
  const css = c => `rgb(${c[0]},${c[1]},${c[2]})`;

  // ---- shared state ----
  let selected = null;   // single selected latent index, or null

  // ====================== RIGHT PANE (SVG tuning curves) ======================
  // Rebuilt at the pane's true pixel size (viewBox = client box) whenever it
  // resizes, so it always fills the shared 460px pane height with the x-axis on
  // the bottom border, and fonts render at their nominal pixel sizes.
  const curvesDiv = el.querySelector(".ct-curves");
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  curvesDiv.appendChild(svg);
  const mk = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  let paths = [];

  function buildCurves() {
    const VW = Math.max(curvesDiv.clientWidth, 160), VH = Math.max(curvesDiv.clientHeight, 160);
    const ml = 46, mr = 10, mt = 12, mb = 38;
    const sx = c => ml + (c - cMin) / (cMax - cMin) * (VW - ml - mr);
    const sy = p => (VH - mb) - p * (VH - mb - mt);
    svg.setAttribute("viewBox", `0 0 ${VW} ${VH}`);
    svg.textContent = "";

    // axes
    svg.appendChild(mk("line", { class: "ct-axis", x1: ml, y1: VH - mb, x2: VW - mr, y2: VH - mb }));
    svg.appendChild(mk("line", { class: "ct-axis", x1: ml, y1: mt, x2: ml, y2: VH - mb }));
    for (let p = 0; p <= 1.0001; p += 0.5) {
      const y = sy(p);
      svg.appendChild(mk("line", { class: "ct-axis", x1: ml - 4, y1: y, x2: ml, y2: y }));
      const t = mk("text", { class: "ct-tick", x: ml - 7, y: y + 3, "text-anchor": "end" }); t.textContent = p.toFixed(1); svg.appendChild(t);
    }
    // pick the coarsest step that keeps x tick labels comfortably apart
    const xstep = [10, 20, 40, 50, 100].find(s => (cMax - cMin) / s * 34 <= VW - ml - mr) ?? 100;
    for (let c = Math.ceil(cMin / xstep) * xstep; c <= cMax; c += xstep) {
      const x = sx(c);
      svg.appendChild(mk("line", { class: "ct-axis", x1: x, y1: VH - mb, x2: x, y2: VH - mb + 4 }));
      const t = mk("text", { class: "ct-tick", x, y: VH - mb + 16, "text-anchor": "middle" }); t.textContent = c; svg.appendChild(t);
    }
    const xl = mk("text", { class: "ct-axislabel", x: (ml + VW - mr) / 2, y: VH - 4, "text-anchor": "middle" });
    xl.textContent = "Character count since line start"; svg.appendChild(xl);
    const yl = mk("text", { class: "ct-axislabel", x: 12, y: (mt + VH - mb) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(mt + VH - mb) / 2})` });
    yl.textContent = "p(latent fires | char count)"; svg.appendChild(yl);

    // one path per latent
    paths = latents.map((L, i) => {
      const d = char_counts.map((c, k) => `${k ? "L" : "M"}${sx(c).toFixed(1)} ${sy(L.p[k]).toFixed(1)}`).join(" ");
      const path = mk("path", { class: "ct-curve", d, stroke: css(L.color) });
      path.addEventListener("click", () => toggle(i));
      path.addEventListener("pointerenter", () => showTip2D(L));
      path.addEventListener("pointerleave", hideTip);
      svg.appendChild(path);
      return path;
    });
    styleCurves();
  }

  let lastCW = 0, lastCH = 0;
  new ResizeObserver(() => {
    const w = curvesDiv.clientWidth, h = curvesDiv.clientHeight;
    if (Math.abs(w - lastCW) < 2 && Math.abs(h - lastCH) < 2) return;
    lastCW = w; lastCH = h;
    buildCurves();
  }).observe(curvesDiv);

  function styleCurves() {
    const any = selected !== null;
    paths.forEach((path, i) => {
      const sel = i === selected;
      path.setAttribute("stroke-opacity", any ? (sel ? 1 : 0.1) : 0.85);
      path.setAttribute("stroke-width", sel ? 2.6 : (any ? 1.2 : 1.6));
    });
  }

  // ==================== LEFT PANE (Three.js centroid spiral) ====================
  // Everything below up to the context lifecycle is renderer-independent: the scene
  // is built once and survives any number of renderer teardowns/rebuilds.
  const spiralDiv = el.querySelector(".ct-spiral");
  const snap = spiralDiv.querySelector(".ct-snap");
  const tip = spiralDiv.querySelector(".ct-tip");

  // center + scale the data so the camera orbits its middle
  const all = proj.concat(proj_recon, [b_dec]);
  const ctr = [0, 1, 2].map(j => all.reduce((s, p) => s + p[j], 0) / all.length);
  let radius0 = 0;
  for (const p of all) radius0 = Math.max(radius0, Math.hypot(p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]));
  const V = (p) => new THREE.Vector3(p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]);
  const center = new THREE.Vector3(0, 0, 0);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);

  // round sprite for points
  const disc = (() => {
    const s = 64, c = document.createElement("canvas"); c.width = c.height = s;
    const g = c.getContext("2d"); g.beginPath(); g.arc(s / 2, s / 2, s / 2 - 2, 0, 7); g.fillStyle = "#fff"; g.fill();
    const t = new THREE.CanvasTexture(c); return t;
  })();

  // raw spiral: points (vertex colors) + connecting line
  const rawGeom = new THREE.BufferGeometry().setFromPoints(proj.map(V));
  const rawCol = new Float32Array(char_counts.length * 3);
  rawGeom.setAttribute("color", new THREE.BufferAttribute(rawCol, 3));
  const rawPoints = new THREE.Points(rawGeom, new THREE.PointsMaterial({
    size: radius0 * 0.065, map: disc, alphaTest: 0.5, transparent: true, vertexColors: true, sizeAttenuation: true,
  }));
  const rawLine = new THREE.Line(rawGeom, new THREE.LineBasicMaterial({ color: 0x888888, transparent: true, opacity: 0.35 }));
  scene.add(rawPoints, rawLine);

  // reconstruction spiral: smaller points + dashed line, char-count colored (static)
  const recGeom = new THREE.BufferGeometry().setFromPoints(proj_recon.map(V));
  const recCol = new Float32Array(char_counts.length * 3);
  char_counts.forEach((c, k) => { const v = viridis((c - cMin) / (cMax - cMin)); recCol[3 * k] = v[0]; recCol[3 * k + 1] = v[1]; recCol[3 * k + 2] = v[2]; });
  recGeom.setAttribute("color", new THREE.BufferAttribute(recCol, 3));
  const recPoints = new THREE.Points(recGeom, new THREE.PointsMaterial({
    size: radius0 * 0.06, vertexColors: true, sizeAttenuation: true,   // square points (no map) to contrast with the round raw points
  }));
  const recLine = new THREE.Line(recGeom, new THREE.LineDashedMaterial({ color: 0x999999, transparent: true, opacity: 0.5, dashSize: radius0 * 0.05, gapSize: radius0 * 0.05 }));
  recLine.computeLineDistances();
  scene.add(recPoints, recLine);

  // b_dec marker
  const bdec = new THREE.Mesh(new THREE.SphereGeometry(radius0 * 0.02, 12, 12), new THREE.MeshBasicMaterial({ color: 0x080808 }));
  bdec.position.copy(V(b_dec)); scene.add(bdec);

  // decoder arrows: a cylinder + tip sphere per latent (meshes -> reliable picking)
  let maxNorm = 0; for (const L of latents) maxNorm = Math.max(maxNorm, Math.hypot(L.dir[0], L.dir[1], L.dir[2]));
  const arrowScale = 0.4 * radius0 / (maxNorm || 1);
  const yAxis = new THREE.Vector3(0, 1, 0);
  const arrows = latents.map((L, i) => {
    const from = V(b_dec);
    const to = from.clone().add(new THREE.Vector3(L.dir[0], L.dir[1], L.dir[2]).multiplyScalar(arrowScale));
    const dir = to.clone().sub(from); const len = dir.length();
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(radius0 * 0.006, radius0 * 0.006, len, 8),
      new THREE.MeshBasicMaterial({ color: 0xffffff }));
    cyl.geometry.translate(0, len / 2, 0);
    cyl.position.copy(from); cyl.quaternion.setFromUnitVectors(yAxis, dir.clone().normalize());
    const headTip = new THREE.Mesh(new THREE.SphereGeometry(radius0 * 0.016, 10, 10), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    headTip.position.copy(to);
    cyl.userData.li = i; headTip.userData.li = i;
    scene.add(cyl, headTip);
    return { cyl, headTip, base: new THREE.Color(L.color[0] / 255, L.color[1] / 255, L.color[2] / 255) };
  });
  const pickList = arrows.flatMap(a => [a.cyl, a.headTip]);

  // ----------------- Plotly-style axis cube -----------------
  // Three.js has no built-in equivalent, so we build it: a box (in centered coords)
  // enclosing the spirals AND arrow tips, with gridlines on the 3 back planes plus
  // tick labels and axis titles on the outer corner edges. Recomputed on every
  // camera move (updateAxes) so the grid always sits behind the data, like Plotly.
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const ext = c => { for (let j = 0; j < 3; j++) { const v = c[j] - ctr[j]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; } };
  proj.forEach(ext); proj_recon.forEach(ext); ext(b_dec);
  latents.forEach(L => { for (let j = 0; j < 3; j++) { const v = (b_dec[j] - ctr[j]) + L.dir[j] * arrowScale; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; } });
  const mid = [(hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, (hi[2] + lo[2]) / 2];
  const labelPad = radius0 * 0.07;

  function niceTicks(mn, mx, target) {
    const span = (mx - mn) || 1, raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = []; for (let v = Math.ceil(mn / step) * step; v <= mx + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const fmt = v => `${Math.abs(v) >= 10 ? Math.round(v) : Math.round(v * 10) / 10}`;

  function makeLabel(text, fs, color) {
    const mp = 6, c = document.createElement("canvas"), g = c.getContext("2d");
    const font = `${fs}px ${FONT}`;
    g.font = font; c.width = Math.ceil(g.measureText(text).width + 2 * mp); c.height = fs + 2 * mp;
    g.font = font; g.fillStyle = color; g.textBaseline = "middle"; g.fillText(text, mp, c.height / 2);
    const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
    const sc = radius0 * 0.0017; spr.scale.set(c.width * sc, c.height * sc, 1); spr.renderOrder = 10;
    return spr;
  }

  // per-axis tick positions (centered coords) + tick-label and title sprites
  const tickC = [], tickSprites = [], titleSprites = [];
  for (let d = 0; d < 3; d++) {
    const vals = niceTicks(lo[d] + ctr[d], hi[d] + ctr[d], 5);
    tickC.push(vals.map(v => v - ctr[d]));
    tickSprites.push(vals.map(v => { const s = makeLabel(fmt(v), 22, "#888"); scene.add(s); return s; }));
    const t = makeLabel(`PC${d + 1} (${(evr[d] * 100).toFixed(0)}%)`, 30, "#555"); scene.add(t); titleSprites.push(t);
  }

  // gridlines on the 3 back planes in the site's border tone (no solid pane fill)
  const gridGeom = new THREE.BufferGeometry();
  const gridLines = new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: 0xe5e3df }));
  gridLines.renderOrder = -1; scene.add(gridLines);

  function updateAxes() {
    const cr = [camera.position.x - mid[0], camera.position.y - mid[1], camera.position.z - mid[2]];
    const plane = [0, 0, 0], osign = [0, 0, 0];   // back-plane coord per axis + outward sign
    for (let d = 0; d < 3; d++) { plane[d] = cr[d] >= 0 ? lo[d] : hi[d]; osign[d] = plane[d] < mid[d] ? -1 : 1; }
    const gp = [];
    for (let d = 0; d < 3; d++) {
      const a = (d + 1) % 3, b = (d + 2) % 3, D = plane[d];
      const corner = (va, vb) => { const p = [0, 0, 0]; p[d] = D; p[a] = va; p[b] = vb; return p; };
      for (const ta of tickC[a]) gp.push(...corner(ta, lo[b]), ...corner(ta, hi[b]));
      for (const tb of tickC[b]) gp.push(...corner(lo[a], tb), ...corner(hi[a], tb));
    }
    gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(gp, 3));
    // tick labels + title ride the outer corner edge parallel to each axis
    for (let d = 0; d < 3; d++) {
      const a = (d + 1) % 3, b = (d + 2) % 3, oa = plane[a] + osign[a] * labelPad, ob = plane[b] + osign[b] * labelPad;
      tickC[d].forEach((tc, i) => { const p = [0, 0, 0]; p[d] = tc; p[a] = oa; p[b] = ob; tickSprites[d][i].position.set(p[0], p[1], p[2]); });
      const p = [0, 0, 0]; p[d] = (lo[d] + hi[d]) / 2; p[a] = plane[a] + osign[a] * labelPad * 2.2; p[b] = plane[b] + osign[b] * labelPad * 2.2;
      titleSprites[d].position.set(p[0], p[1], p[2]);
    }
  }

  // ---- color updates driven by state ----
  // Both the raw spiral and the SAE-reconstruction spiral are indexed by the same
  // char_counts in the same order, so a single per-count color applies to both. With no
  // selection both are colored by character count (Viridis); with a latent selected
  // both are colored by that latent's p(fires | char count) (its color, brightness
  // proportional to p, gray where it essentially never fires).
  function recolorSpiral() {
    const L = selected !== null ? latents[selected] : null;
    let peak = 1e-8;
    if (L) for (const v of L.p) peak = Math.max(peak, v);
    for (let k = 0; k < char_counts.length; k++) {
      let col;
      if (L) {
        const p = L.p[k];
        if (p > 0.02) {
          const t = Math.min(Math.max(p / peak, 0.15), 1), lc = L.color, g = 0.8;
          col = [g + (lc[0] / 255 - g) * t, g + (lc[1] / 255 - g) * t, g + (lc[2] / 255 - g) * t];
        } else col = [0.8, 0.8, 0.8];
      } else {
        col = viridis((char_counts[k] - cMin) / (cMax - cMin));
      }
      rawCol[3 * k] = col[0]; rawCol[3 * k + 1] = col[1]; rawCol[3 * k + 2] = col[2];
      recCol[3 * k] = col[0]; recCol[3 * k + 1] = col[1]; recCol[3 * k + 2] = col[2];
    }
    rawGeom.attributes.color.needsUpdate = true;
    recGeom.attributes.color.needsUpdate = true;
  }
  function recolorArrows() {
    const any = selected !== null;
    const faded = new THREE.Color(0.86, 0.86, 0.86);
    arrows.forEach((a, i) => {
      const c = (!any || i === selected) ? a.base : a.base.clone().lerp(faded, 0.82);
      a.cyl.material.color.copy(c); a.headTip.material.color.copy(c);
    });
  }

  // ---- camera orbit (hand-rolled spherical controls) ----
  let theta = 0.7, phi = 1.05, radius = radius0 * 2.6;
  function updateCam() {
    camera.position.set(
      center.x + radius * Math.sin(phi) * Math.sin(theta),
      center.y + radius * Math.cos(phi),
      center.z + radius * Math.sin(phi) * Math.cos(theta));
    camera.lookAt(center);
  }

  // ---- WebGL context lifecycle (see the module comment) ----
  // The renderer + canvas exist only while the pane is near the viewport. release()
  // keeps a snapshot <img> of the last frame in place so scrolling back never flashes
  // white; the snapshot is hidden again once the rebuilt renderer has drawn a frame.
  let renderer = null, canvas = null, visible = false;
  let needRender = false;
  function requestRender() {
    if (needRender || !renderer) return; needRender = true;
    requestAnimationFrame(() => {
      needRender = false;
      if (!renderer) return;
      renderer.render(scene, camera);
      snap.hidden = true;
    });
  }
  function resize() {
    const w = spiralDiv.clientWidth, h = spiralDiv.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h; camera.updateProjectionMatrix();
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
    // An eviction (browser over its context budget) lands here: drop everything and
    // rebuild shortly, if still on screen. release() itself also triggers this event
    // (forceContextLoss) on the canvas it is discarding, hence the identity check, so a
    // stale event can never tear down a renderer that was rebuilt in the meantime.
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
    if (withSnapshot) {   // context still healthy: keep a still image of the current view
      try { renderer.render(scene, camera); snap.src = canvas.toDataURL(); snap.hidden = false; } catch (_) {}
    } else if (snap.src) {
      snap.hidden = false;
    }
    try { renderer.forceContextLoss(); } catch (_) {}
    renderer.dispose();
    canvas.remove();
    renderer = null; canvas = null;
  }
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    if (visible) ensure(); else release(true);
  }, { rootMargin: "150px" }).observe(spiralDiv);
  new ResizeObserver(resize).observe(spiralDiv);

  // pointer interaction on the pane (not the canvas, which comes and goes):
  // drag to orbit, click (no drag) to pick an arrow, hover for tip
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  let dragging = false, moved = false, px = 0, py = 0;
  spiralDiv.addEventListener("pointerdown", e => {
    ensure();   // revive a released/evicted context on first touch
    dragging = true; moved = false; px = e.clientX; py = e.clientY;
    try { spiralDiv.setPointerCapture(e.pointerId); } catch (_) {}
  });
  spiralDiv.addEventListener("pointermove", e => {
    if (dragging) {
      const dx = e.clientX - px, dy = e.clientY - py; px = e.clientX; py = e.clientY;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      theta -= dx * 0.01; phi = Math.min(Math.max(phi - dy * 0.01, 0.05), Math.PI - 0.05);
      updateCam(); updateAxes(); requestRender(); hideTip();
    } else {
      hoverTip(e);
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
  spiralDiv.addEventListener("wheel", e => { e.preventDefault(); radius = Math.min(Math.max(radius * Math.exp(e.deltaY * 0.001), radius0 * 1.2), radius0 * 8); updateCam(); updateAxes(); requestRender(); }, { passive: false });
  spiralDiv.addEventListener("pointerleave", hideTip);

  function setNDC(e) { const r = spiralDiv.getBoundingClientRect(); ndc.x = ((e.clientX - r.left) / r.width) * 2 - 1; ndc.y = -((e.clientY - r.top) / r.height) * 2 + 1; }
  function hoverTip(e) {
    setNDC(e); raycaster.setFromCamera(ndc, camera);
    raycaster.params.Points.threshold = radius0 * 0.04;
    const hit = raycaster.intersectObject(rawPoints, false)[0];
    if (hit) {
      const k = hit.index; const r = spiralDiv.getBoundingClientRect();
      let txt = `count = ${char_counts[k]}`;
      if (selected !== null) txt += ` &middot; latent ${latents[selected].id} p=${latents[selected].p[k].toFixed(2)}`;
      tip.innerHTML = txt; tip.style.left = (e.clientX - r.left) + "px"; tip.style.top = (e.clientY - r.top) + "px"; tip.style.opacity = 1;
      tip.style.transform = "translate(-50%,-130%)";
    } else hideTip();
  }
  function showTip2D(L) {   // reuse the 3D tooltip slot for curve-pane hovers
    tip.innerHTML = `latent ${L.id} &middot; NMI ${L.nmi.toFixed(2)}`;
    tip.style.opacity = 1; tip.style.left = "50%"; tip.style.top = "12px"; tip.style.transform = "translate(-50%,0)";
  }
  function hideTip() { tip.style.opacity = 0; }

  // ============================ CONTROL PANEL ============================
  const chipsWrap = el.querySelector(".ct-chips");
  const chips = latents.map((L, i) => {
    const chip = document.createElement("span"); chip.className = "ct-chip";
    chip.innerHTML = `<span class="ct-sw" style="background:${css(L.color)}"></span>latent ${L.id}`;
    chip.addEventListener("click", () => toggle(i));
    chipsWrap.appendChild(chip); return chip;
  });
  function styleChips() {
    chips.forEach((c, i) => {
      const sel = i === selected;
      c.classList.toggle("ct-sel", sel);
      c.style.borderColor = sel ? css(latents[i].color) : "";
    });
  }

  el.querySelector(".ct-clear").addEventListener("click", () => { selected = null; update(); });

  // ---- single entry point that re-applies all state ----
  function toggle(i) { selected = (selected === i) ? null : i; update(); }
  function update() { styleChips(); styleCurves(); recolorSpiral(); recolorArrows(); requestRender(); }

  // initial state; the renderer itself is created by the IntersectionObserver
  // once the pane is (near) on screen
  updateCam(); updateAxes(); resize(); update();
}
