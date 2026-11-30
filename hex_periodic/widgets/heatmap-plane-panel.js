// heatmap-plane-panel.js — dependency-free SVG figure: for each model, a column with the
// character-count centroids projected onto a period-T plane (top) and the layer x period
// Fourier-power heatmap of the same centroids (bottom), the shown (layer, period) cell outlined.
// Hovering a heatmap cell in the period-8 or period-4 column previews that layer's plane;
// clicking pins it. Plane drawing matches plane-panel.js (gray count-order
// line, dots colored by count mod T, residue labels outside each class's outermost centroid).
// Chrome follows the blog's tuning-curve widgets (system sans, #bbb axes, #888 ticks, #555
// labels). SVGs are drawn at their true pixel size and redrawn on resize. The power color
// legend and the interaction hint sit below the columns.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or
// is fetched from config.src:
//   { counts, vmax, models: [{ name, n_layers, periods: [...ascending], power: L x B,
//     default: { period, layer }, planes: { "8": { proj: L x N x 2 }, "4": ... } }] }

const MAX_SIDE = 250;
const HM_H = 170;
const HM_M = { top: 4, right: 4, bottom: 34, left: 28 };

const CSS = `
.hxfp { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.hxfp .hx-bottom { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 18px; padding: 10px 6px 2px; font-size: 11px; color: #777; }
.hxfp .hx-legend { display: flex; align-items: center; gap: 6px; }
.hxfp .hx-legend canvas { display: block; border: 1px solid #e2e2e2; }
.hxfp .hx-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 560px) { .hxfp .hx-cols { grid-template-columns: minmax(0, 1fr); } }
.hxfp .hx-col { display: flex; flex-direction: column; align-items: center; min-width: 0; }
.hxfp .hx-name { font-size: 12.5px; color: #222; font-weight: 600; }
.hxfp .hx-sub { font-size: 11px; color: #666; margin-bottom: 4px; }
.hxfp svg { display: block; }
.hxfp .hx-frame { fill: none; stroke: #ddd; stroke-width: 1; }
.hxfp .hx-cross { stroke: #eee; stroke-width: 1; }
.hxfp .hx-res { font-size: 10.5px; font-weight: 600; }
.hxfp .hx-axis { stroke: #bbb; stroke-width: 1; }
.hxfp .hx-tick { fill: #888; font-size: 10px; }
.hxfp .hx-axislabel { fill: #555; font-size: 11px; }
.hxfp .hx-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -140%); z-index: 3; }
`;

const MAGMA = [[0.001,0.000,0.014],[0.040,0.031,0.134],[0.113,0.065,0.277],[0.212,0.062,0.419],[0.317,0.072,0.485],[0.415,0.110,0.505],[0.513,0.148,0.508],[0.614,0.182,0.499],[0.716,0.215,0.475],[0.817,0.256,0.436],[0.904,0.320,0.388],[0.961,0.418,0.360],[0.987,0.536,0.382],[0.996,0.654,0.446],[0.997,0.770,0.535],[0.992,0.884,0.640],[0.987,0.991,0.750]];
function magma(t) {
  t = Math.min(Math.max(t, 0), 1) * (MAGMA.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = MAGMA[i], b = MAGMA[Math.min(i + 1, MAGMA.length - 1)];
  return `rgb(${[0, 1, 2].map(j => Math.round(255 * (a[j] + (b[j] - a[j]) * f))).join(",")})`;
}
const residueColor = (r, T) => `hsl(${(360 * r / T + 220) % 360}, 68%, 46%)`;

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { counts, vmax, models } = data;

  if (!document.querySelector("style[data-hxfp]")) {
    const style = document.createElement("style");
    style.dataset.hxfp = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("hxfp");
  el.innerHTML = `
    <div class="hx-cols">${models.map(m => `
      <div class="hx-col">
        <div class="hx-name">${m.name}</div>
        <div class="hx-sub"></div>
        <div class="hx-plane"></div>
        <div class="hx-heat"></div>
      </div>`).join("")}
    </div>
    <div class="hx-bottom">
      <div class="hx-legend">normalized Fourier power: 0<canvas width="110" height="10"></canvas>${Math.round(vmax)}+</div>
      <div>hover or click the period-8 or period-4 column to change the plane</div>
    </div>
    <div class="hx-tip"></div>`;
  const g = el.querySelector(".hx-legend canvas").getContext("2d");
  for (let x = 0; x < 110; x++) { g.fillStyle = magma(x / 109); g.fillRect(x, 0, 1, 10); }
  const tip = el.querySelector(".hx-tip");

  function showTip(text, svg, x, y) {
    tip.textContent = text;
    tip.style.opacity = 1;
    const fb = el.getBoundingClientRect(), sb = svg.getBoundingClientRect(), half = tip.offsetWidth / 2;
    tip.style.left = `${Math.min(Math.max(sb.left - fb.left + x, half + 2), fb.width - half - 2)}px`;
    tip.style.top = `${sb.top - fb.top + y}px`;
  }
  const hideTip = () => { tip.style.opacity = 0; };

  const cols = models.map((m, mi) => {
    const colEl = el.querySelectorAll(".hx-col")[mi];
    const st = { pinned: { ...m.default }, shown: { ...m.default } };

    function drawPlane() {
      const { period: T, layer: L } = st.shown;
      colEl.querySelector(".hx-sub").textContent = `layer ${L} · period-${T} plane`;
      const holder = colEl.querySelector(".hx-plane");
      holder.innerHTML = "";
      const S = Math.min(colEl.clientWidth, MAX_SIDE);
      if (!S) return;
      const svg = svgEl("svg", { width: S, height: S }, holder);
      const Y = m.planes[T].proj[L];
      const R = 1.3 * Math.max(...Y.flat().map(Math.abs));
      const sx = v => S / 2 + v / R * (S / 2 - 4), sy = v => S / 2 - v / R * (S / 2 - 4);
      svgEl("rect", { class: "hx-frame", x: 0.5, y: 0.5, width: S - 1, height: S - 1, rx: 3 }, svg);
      svgEl("line", { class: "hx-cross", x1: S / 2, x2: S / 2, y1: 6, y2: S - 6 }, svg);
      svgEl("line", { class: "hx-cross", x1: 6, x2: S - 6, y1: S / 2, y2: S / 2 }, svg);
      svgEl("path", { d: Y.map(([a, b], i) => `${i ? "L" : "M"}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join(""),
                      fill: "none", stroke: "#cfcfcf", "stroke-width": 0.9, "stroke-linejoin": "round" }, svg);
      const pts = Y.map(([a, b]) => [sx(a), sy(b)]);
      pts.forEach(([x, y], i) => svgEl("circle", { cx: x, cy: y, r: 3, stroke: "#fff", "stroke-width": 0.5,
                                                   fill: residueColor(counts[i] % T, T) }, svg));
      for (let r = 0; r < T; r++) {
        const idx = counts.map((c, i) => i).filter(i => counts[i] % T === r);
        const mx = idx.reduce((s, i) => s + Y[i][0], 0) / idx.length, my = idx.reduce((s, i) => s + Y[i][1], 0) / idx.length;
        const len = Math.hypot(mx, my) || 1;
        const rad = Math.max(...idx.map(i => Math.hypot(Y[i][0], Y[i][1]))) + 0.1 * R;
        svgEl("text", { class: "hx-res", x: sx(rad * mx / len), y: sy(rad * my / len), "text-anchor": "middle",
                        "dominant-baseline": "middle", fill: residueColor(r, T) }, svg).textContent = r;
      }
      const ring = svgEl("circle", { r: 6, fill: "none", stroke: "#222", "stroke-width": 1.3, opacity: 0 }, svg);
      svg.addEventListener("pointermove", e => {
        const b = svg.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
        let best = -1, bd = 11 * 11;
        pts.forEach(([px, py], i) => { const dd = (px - x) ** 2 + (py - y) ** 2; if (dd < bd) { bd = dd; best = i; } });
        if (best < 0) { ring.setAttribute("opacity", 0); hideTip(); return; }
        ring.setAttribute("cx", pts[best][0]); ring.setAttribute("cy", pts[best][1]); ring.setAttribute("opacity", 1);
        const c = counts[best];
        showTip(`count ${c}  ·  ${c} mod ${T} = ${c % T}`, svg, pts[best][0], pts[best][1]);
      });
      svg.addEventListener("pointerleave", () => { ring.setAttribute("opacity", 0); hideTip(); });
    }

    let pinRect = null, hoverRect = null, cell = null;
    function drawHeat() {
      const holder = colEl.querySelector(".hx-heat");
      holder.innerHTML = "";
      const W = Math.min(colEl.clientWidth, MAX_SIDE + 20);
      if (!W) return;
      const svg = svgEl("svg", { width: W, height: HM_H }, holder);
      const nB = m.periods.length, nL = m.n_layers;
      const iw = W - HM_M.left - HM_M.right, ih = HM_H - HM_M.top - HM_M.bottom;
      const cw = iw / nB, ch = ih / nL;
      cell = (b, L) => [HM_M.left + b * cw, HM_M.top + (nL - 1 - L) * ch];
      for (let L = 0; L < nL; L++) for (let b = 0; b < nB; b++) {
        const [x, y] = cell(b, L);
        svgEl("rect", { x: x.toFixed(2), y: y.toFixed(2), width: (cw + 0.4).toFixed(2), height: (ch + 0.4).toFixed(2), "shape-rendering": "crispEdges",
                        fill: magma(m.power[L][b] / vmax) }, svg);
      }
      svgEl("line", { class: "hx-axis", x1: HM_M.left, x2: HM_M.left + iw, y1: HM_M.top + ih, y2: HM_M.top + ih }, svg);
      for (const P of [2, 4, 8, 16]) {
        const b = m.periods.findIndex(p => Math.abs(p - P) < 1e-6);
        const x = HM_M.left + (b + 0.5) * cw;
        svgEl("line", { class: "hx-axis", x1: x, x2: x, y1: HM_M.top + ih, y2: HM_M.top + ih + 3 }, svg);
        svgEl("text", { class: "hx-tick", x, y: HM_M.top + ih + 13, "text-anchor": "middle" }, svg).textContent = P;
      }
      for (let L = 0; L < nL; L += 10) {
        const y = HM_M.top + (nL - 1 - L + 0.5) * ch;
        svgEl("text", { class: "hx-tick", x: HM_M.left - 4, y, "text-anchor": "end", "dominant-baseline": "middle" }, svg).textContent = L;
      }
      svgEl("text", { class: "hx-axislabel", x: HM_M.left + iw / 2, y: HM_H - 4, "text-anchor": "middle" }, svg).textContent = "period (characters)";
      svgEl("text", { class: "hx-axislabel", transform: `translate(9,${HM_M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg).textContent = "layer";

      const outline = (stroke, dash) => svgEl("rect", { width: cw, height: Math.max(ch, 2), fill: "none", stroke,
                                                        "stroke-width": 1.8, "stroke-dasharray": dash, opacity: 0, "pointer-events": "none" }, svg);
      hoverRect = outline("#ffffff", "2 2");
      pinRect = outline("#2fd0ff", "none");
      placeOutline(pinRect, st.pinned);

      svg.addEventListener("pointermove", e => {
        const r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
        const b = Math.floor((x - HM_M.left) / cw), L = nL - 1 - Math.floor((y - HM_M.top) / ch);
        if (b < 0 || b >= nB || L < 0 || L >= nL) { leave(); return; }
        const P = m.periods[b];
        showTip(`layer ${L}, period ${Number.isInteger(P) ? P : P.toFixed(1)}: power ${m.power[L][b].toFixed(2)}`, svg, x, y);
        const T = [8, 4].find(t => Math.abs(P - t) < 1e-6);
        svg.style.cursor = T ? "pointer" : "default";
        if (T && (T !== st.shown.period || L !== st.shown.layer)) {
          st.shown = { period: T, layer: L }; placeOutline(hoverRect, st.shown); drawPlane();
        } else if (!T) leavePreview();
      });
      svg.addEventListener("click", () => {
        if (st.shown.period === st.pinned.period && st.shown.layer === st.pinned.layer) return;
        st.pinned = { ...st.shown }; placeOutline(pinRect, st.pinned); hoverRect.setAttribute("opacity", 0);
      });
      svg.addEventListener("pointerleave", leave);
    }
    function placeOutline(rect, { period, layer }) {
      const b = m.periods.findIndex(p => Math.abs(p - period) < 1e-6);
      const [x, y] = cell(b, layer);
      rect.setAttribute("x", x); rect.setAttribute("y", y - Math.max(0, (2 - (HM_H - HM_M.top - HM_M.bottom) / m.n_layers) / 2));
      rect.setAttribute("opacity", 1);
    }
    function leavePreview() {
      hoverRect.setAttribute("opacity", 0);
      if (st.shown.period !== st.pinned.period || st.shown.layer !== st.pinned.layer) { st.shown = { ...st.pinned }; drawPlane(); }
    }
    function leave() { hideTip(); leavePreview(); }

    return { draw: () => { drawPlane(); drawHeat(); } };
  });

  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; cols.forEach(c => c.draw()); } }).observe(el);
  cols.forEach(c => c.draw());
}
