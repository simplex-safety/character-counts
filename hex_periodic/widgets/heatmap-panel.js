// heatmap-panel.js — dependency-free SVG figure: one layer x period Fourier-power heatmap of
// the character-count centroids per corpus, side by side on a shared color scale. Heatmap
// drawing, colors and chrome follow heatmap-plane-panel.js
// (magma, ascending period columns, ticks at periods 2/4/8/16, system sans, #bbb axes, #888
// ticks, #555 labels). Hovering a cell shows its layer, period and power. SVGs are drawn at
// their true pixel size and redrawn on resize.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or
// is fetched from config.src:
//   { vmax, panels: [{ name, sub, n_layers, periods: [...ascending], power: L x B }] }

const MAX_W = 270;
const HM_H = 230;
const HM_M = { top: 4, right: 4, bottom: 34, left: 28 };

const CSS = `
.fhm { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.fhm .fh-bottom { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 18px; padding: 10px 6px 2px; font-size: 11px; color: #777; }
.fhm .fh-legend { display: flex; align-items: center; gap: 6px; }
.fhm .fh-legend canvas { display: block; border: 1px solid #e2e2e2; }
.fhm .fh-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 560px) { .fhm .fh-cols { grid-template-columns: minmax(0, 1fr); } }
.fhm .fh-col { display: flex; flex-direction: column; align-items: center; min-width: 0; }
.fhm .fh-name { font-size: 12.5px; color: #222; font-weight: 600; }
.fhm .fh-sub { font-size: 11px; color: #666; margin-bottom: 4px; text-align: center; }
.fhm svg { display: block; }
.fhm .fh-axis { stroke: #bbb; stroke-width: 1; }
.fhm .fh-tick { fill: #888; font-size: 10px; }
.fhm .fh-axislabel { fill: #555; font-size: 11px; }
.fhm .fh-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -140%); z-index: 3; }
`;

const MAGMA = [[0.001,0.000,0.014],[0.040,0.031,0.134],[0.113,0.065,0.277],[0.212,0.062,0.419],[0.317,0.072,0.485],[0.415,0.110,0.505],[0.513,0.148,0.508],[0.614,0.182,0.499],[0.716,0.215,0.475],[0.817,0.256,0.436],[0.904,0.320,0.388],[0.961,0.418,0.360],[0.987,0.536,0.382],[0.996,0.654,0.446],[0.997,0.770,0.535],[0.992,0.884,0.640],[0.987,0.991,0.750]];
function magma(t) {
  t = Math.min(Math.max(t, 0), 1) * (MAGMA.length - 1);
  const i = Math.floor(t), f = t - i;
  const a = MAGMA[i], b = MAGMA[Math.min(i + 1, MAGMA.length - 1)];
  return `rgb(${[0, 1, 2].map(j => Math.round(255 * (a[j] + (b[j] - a[j]) * f))).join(",")})`;
}

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { vmax, panels } = data;

  if (!document.querySelector("style[data-fhm]")) {
    const style = document.createElement("style");
    style.dataset.fhm = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("fhm");
  el.innerHTML = `
    <div class="fh-cols">${panels.map(p => `
      <div class="fh-col">
        <div class="fh-name">${p.name}</div>
        <div class="fh-sub">${p.sub}</div>
        <div class="fh-heat"></div>
      </div>`).join("")}
    </div>
    <div class="fh-bottom">
      <div class="fh-legend">normalized Fourier power: 0<canvas width="110" height="10"></canvas>${Math.round(vmax)}</div>
      <div>hover a cell for its value</div>
    </div>
    <div class="fh-tip"></div>`;
  const g = el.querySelector(".fh-legend canvas").getContext("2d");
  for (let x = 0; x < 110; x++) { g.fillStyle = magma(x / 109); g.fillRect(x, 0, 1, 10); }
  const tip = el.querySelector(".fh-tip");

  function showTip(text, svg, x, y) {
    tip.textContent = text;
    tip.style.opacity = 1;
    const fb = el.getBoundingClientRect(), sb = svg.getBoundingClientRect(), half = tip.offsetWidth / 2;
    tip.style.left = `${Math.min(Math.max(sb.left - fb.left + x, half + 2), fb.width - half - 2)}px`;
    tip.style.top = `${sb.top - fb.top + y}px`;
  }
  const hideTip = () => { tip.style.opacity = 0; };

  const draws = panels.map((p, pi) => () => {
    const holder = el.querySelectorAll(".fh-heat")[pi];
    holder.innerHTML = "";
    const W = Math.min(holder.parentElement.clientWidth, MAX_W);
    if (!W) return;
    const svg = svgEl("svg", { width: W, height: HM_H }, holder);
    const nB = p.periods.length, nL = p.n_layers;
    const iw = W - HM_M.left - HM_M.right, ih = HM_H - HM_M.top - HM_M.bottom;
    const cw = iw / nB, ch = ih / nL;
    for (let L = 0; L < nL; L++) for (let b = 0; b < nB; b++) {
      svgEl("rect", { x: (HM_M.left + b * cw).toFixed(2), y: (HM_M.top + (nL - 1 - L) * ch).toFixed(2),
                      width: (cw + 0.4).toFixed(2), height: (ch + 0.4).toFixed(2), "shape-rendering": "crispEdges",
                      fill: magma(p.power[L][b] / vmax) }, svg);
    }
    svgEl("line", { class: "fh-axis", x1: HM_M.left, x2: HM_M.left + iw, y1: HM_M.top + ih, y2: HM_M.top + ih }, svg);
    for (const P of [2, 4, 8, 16]) {
      const b = p.periods.findIndex(q => Math.abs(q - P) < 1e-6);
      const x = HM_M.left + (b + 0.5) * cw;
      svgEl("line", { class: "fh-axis", x1: x, x2: x, y1: HM_M.top + ih, y2: HM_M.top + ih + 3 }, svg);
      svgEl("text", { class: "fh-tick", x, y: HM_M.top + ih + 13, "text-anchor": "middle" }, svg).textContent = P;
    }
    for (let L = 0; L < nL; L += 10) {
      const y = HM_M.top + (nL - 1 - L + 0.5) * ch;
      svgEl("text", { class: "fh-tick", x: HM_M.left - 4, y, "text-anchor": "end", "dominant-baseline": "middle" }, svg).textContent = L;
    }
    svgEl("text", { class: "fh-axislabel", x: HM_M.left + iw / 2, y: HM_H - 4, "text-anchor": "middle" }, svg).textContent = "period (characters)";
    svgEl("text", { class: "fh-axislabel", transform: `translate(9,${HM_M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg).textContent = "layer";

    const hover = svgEl("rect", { width: cw, height: ch, fill: "none", stroke: "#ffffff", "stroke-width": 1.5,
                                  "stroke-dasharray": "2 2", opacity: 0, "pointer-events": "none" }, svg);
    svg.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const b = Math.floor((x - HM_M.left) / cw), L = nL - 1 - Math.floor((y - HM_M.top) / ch);
      if (b < 0 || b >= nB || L < 0 || L >= nL) { hover.setAttribute("opacity", 0); hideTip(); return; }
      const P = p.periods[b];
      hover.setAttribute("x", HM_M.left + b * cw); hover.setAttribute("y", HM_M.top + (nL - 1 - L) * ch);
      hover.setAttribute("opacity", 1);
      showTip(`layer ${L}, period ${Number.isInteger(P) ? P : P.toFixed(1)}: power ${p.power[L][b].toFixed(2)}`, svg, x, y);
    });
    svg.addEventListener("pointerleave", () => { hover.setAttribute("opacity", 0); hideTip(); });
  });

  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draws.forEach(d => d()); } }).observe(el);
  draws.forEach(d => d());
}
