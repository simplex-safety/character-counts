// plane-panel.js — dependency-free SVG figure: character-count centroids projected onto
// the period-8 and period-4 planes at one layer, one square pane per plane.
// Centroids are joined by a gray line in count order and colored either by count mod P
// (cyclic hues, default) or by count (viridis, as in the layer-slider figures). Each
// residue class r is labeled just outside its outermost centroid, in the direction of the
// class mean. Hovering a centroid
// rings the same count in both panes.
// Chrome follows the blog's tuning-curve widgets (sae_tiling/widgets/doc-tiling-panel.js):
// system sans, frame #bbb, labels #555. The SVGs are drawn at their true pixel size and
// redrawn on resize (no viewBox scaling).
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block
// fetch) or is fetched from config.src:
//   { layer, counts: [...], planes: [{ period, var_frac, proj: N x 2 }, ...] }

const MAX_SIDE = 330;

const CSS = `
.hplanes { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.hplanes .hp-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 18px; padding: 4px 6px 6px; font-size: 12px; min-height: 26px; }
.hplanes .hp-legend { display: flex; align-items: center; gap: 6px; color: #777; font-size: 11px; }
.hplanes .hp-legend canvas { display: block; border: 1px solid #e2e2e2; }
.hplanes .hp-mode { display: flex; align-items: center; gap: 6px; color: #888; }
.hplanes .hp-mode button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #555; }
.hplanes .hp-mode button:hover { background: #f2f2f2; }
.hplanes .hp-mode button.hp-on { color: #111; border-color: #999; background: #f4f4f4; }
.hplanes .hp-panes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
@media (max-width: 480px) { .hplanes .hp-panes { grid-template-columns: minmax(0, 1fr); } }
.hplanes .hp-pane { position: relative; display: flex; flex-direction: column; align-items: center; min-width: 0; }
.hplanes .hp-title { font-size: 12.5px; color: #333; }
.hplanes .hp-sub { font-size: 11px; color: #888; margin: 1px 0 4px; }
.hplanes svg { display: block; }
.hplanes .hp-frame { fill: none; stroke: #ddd; stroke-width: 1; }
.hplanes .hp-cross { stroke: #eee; stroke-width: 1; }
.hplanes .hp-res { font-size: 11px; font-weight: 600; }
.hplanes .hp-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -140%); z-index: 3; }
`;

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
  return `rgb(${[0, 1, 2].map(j => Math.round(255 * (a[j] + (b[j] - a[j]) * f))).join(",")})`;
}
// cyclic hue for residue r of period P (same hue wheel for both periods)
const residueColor = (r, P) => `hsl(${(360 * r / P + 220) % 360}, 68%, 46%)`;

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { counts, planes } = data;
  const N = counts.length, cMin = counts[0], cMax = counts[N - 1];

  if (!document.querySelector("style[data-hplanes]")) {
    const style = document.createElement("style");
    style.dataset.hplanes = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("hplanes");
  el.innerHTML = `
    <div class="hp-top">
      <div class="hp-legend"></div>
      <div class="hp-mode">color by: <button data-m="residue">count mod period</button><button data-m="count">count</button></div>
    </div>
    <div class="hp-panes">${planes.map(p => `
      <div class="hp-pane">
        <div class="hp-title">period-${p.period} plane</div>
        <div class="hp-sub">${(p.var_frac * 100).toFixed(0)}% of centroid variance</div>
        <div class="hp-svg"></div>
      </div>`).join("")}
    </div>
    <div class="hp-tip"></div>`;
  const legend = el.querySelector(".hp-legend");
  const tip = el.querySelector(".hp-tip");
  const buttons = [...el.querySelectorAll(".hp-mode button")];
  let mode = "residue";
  buttons.forEach(b => b.addEventListener("click", () => { mode = b.dataset.m; drawAll(); }));

  const paneEls = [...el.querySelectorAll(".hp-pane")];
  let rings = [];          // per pane: the hover ring element and the point positions
  function drawAll() {
    buttons.forEach(b => b.classList.toggle("hp-on", b.dataset.m === mode));
    legend.innerHTML = mode === "count"
      ? `character count since line start: ${cMin}<canvas width="110" height="10"></canvas>${cMax}`
      : "";
    if (mode === "count") {
      const g = legend.querySelector("canvas").getContext("2d");
      for (let x = 0; x < 110; x++) { g.fillStyle = viridis(x / 109); g.fillRect(x, 0, 1, 10); }
    }
    rings = planes.map((p, pi) => drawPane(paneEls[pi], p));
  }

  function drawPane(pane, plane) {
    const holder = pane.querySelector(".hp-svg");
    holder.innerHTML = "";
    const S = Math.min(pane.clientWidth, MAX_SIDE);
    if (!S) return null;
    const svg = svgEl("svg", { width: S, height: S }, holder);
    const P = plane.period, Y = plane.proj;
    const R = 1.18 * Math.max(...Y.flat().map(Math.abs));      // equal aspect, origin centered
    const sx = v => S / 2 + v / R * (S / 2 - 4), sy = v => S / 2 - v / R * (S / 2 - 4);
    svgEl("rect", { class: "hp-frame", x: 0.5, y: 0.5, width: S - 1, height: S - 1, rx: 3 }, svg);
    svgEl("line", { class: "hp-cross", x1: S / 2, x2: S / 2, y1: 6, y2: S - 6 }, svg);
    svgEl("line", { class: "hp-cross", x1: 6, x2: S - 6, y1: S / 2, y2: S / 2 }, svg);
    svgEl("path", { d: Y.map(([a, b], i) => `${i ? "L" : "M"}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join(""),
                    fill: "none", stroke: "#c8c8c8", "stroke-width": 1, "stroke-linejoin": "round" }, svg);
    const pts = Y.map(([a, b]) => [sx(a), sy(b)]);
    pts.forEach(([x, y], i) => svgEl("circle", {
      cx: x, cy: y, r: 3.6, stroke: "#fff", "stroke-width": 0.6,
      fill: mode === "residue" ? residueColor(counts[i] % P, P) : viridis((counts[i] - cMin) / (cMax - cMin)),
    }, svg));
    // residue labels: in the direction of each residue class's mean, just outside its
    // outermost centroid (the polygons shrink with count, so the mean sits mid-ring)
    for (let r = 0; r < P; r++) {
      const idx = counts.map((c, i) => i).filter(i => counts[i] % P === r);
      const mx = idx.reduce((s, i) => s + Y[i][0], 0) / idx.length, my = idx.reduce((s, i) => s + Y[i][1], 0) / idx.length;
      const len = Math.hypot(mx, my) || 1;
      const rad = Math.max(...idx.map(i => Math.hypot(Y[i][0], Y[i][1]))) + 0.09 * R;
      svgEl("text", { class: "hp-res", x: sx(rad * mx / len), y: sy(rad * my / len),
                      "text-anchor": "middle", "dominant-baseline": "middle",
                      fill: mode === "residue" ? residueColor(r, P) : "#666" }, svg).textContent = r;
    }
    const ring = svgEl("circle", { r: 7, fill: "none", stroke: "#222", "stroke-width": 1.4, opacity: 0 }, svg);
    svg.addEventListener("pointermove", e => {
      const b = svg.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
      let best = -1, bd = 12 * 12;
      pts.forEach(([px, py], i) => { const dd = (px - x) ** 2 + (py - y) ** 2; if (dd < bd) { bd = dd; best = i; } });
      highlight(best, svg, pts);
    });
    svg.addEventListener("pointerleave", () => highlight(-1));
    return { ring, pts };
  }

  function highlight(i, svg, pts) {
    rings.forEach(rg => {
      if (!rg) return;
      if (i < 0) { rg.ring.setAttribute("opacity", 0); return; }
      rg.ring.setAttribute("cx", rg.pts[i][0]); rg.ring.setAttribute("cy", rg.pts[i][1]); rg.ring.setAttribute("opacity", 1);
    });
    if (i < 0) { tip.style.opacity = 0; return; }
    const c = counts[i];
    tip.textContent = `count ${c}  ·  ${c} mod 8 = ${c % 8},  ${c} mod 4 = ${c % 4}`;
    const fb = el.getBoundingClientRect(), sb = svg.getBoundingClientRect();
    tip.style.opacity = 1;
    const half = tip.offsetWidth / 2;          // tip is centered on its left coordinate; keep it inside the figure
    tip.style.left = `${Math.min(Math.max(sb.left - fb.left + pts[i][0], half + 2), fb.width - half - 2)}px`;
    tip.style.top = `${sb.top - fb.top + pts[i][1]}px`;
  }

  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; drawAll(); } }).observe(el);
  drawAll();
}
