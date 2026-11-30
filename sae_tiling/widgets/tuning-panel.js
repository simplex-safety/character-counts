// tuning-panel.js — dependency-free SVG figure: for each latent, p(latent fires) against character
// count, one line per document width (viridis, narrow -> wide). A band that sits at the same count
// for every width is count-coded; one that moves with the width is coded by distance to the line
// end. Chrome follows the blog's tuning-curve widgets
// (sae_tiling/widgets/doc-tiling-panel.js): system sans, #bbb axes, #888 ticks, #555 labels,
// legend under a #eee rule. SVGs are drawn at their true pixel size and redrawn on resize.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { curve_widths: [...], pool, latents: [{ latent, widths: [{ count: [[c, p]...] }] }] }

const H = 200;
const M = { top: 8, right: 8, bottom: 32, left: 34 };
const X_MAX = 400;

const CSS = `
.wct { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.wct .wc-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 560px) { .wct .wc-cols { grid-template-columns: minmax(0, 1fr); } }
.wct .wc-col { min-width: 0; }
.wct .wc-name { font-size: 12.5px; color: #222; font-weight: 600; text-align: center; margin-bottom: 2px; }
.wct svg { display: block; }
.wct .wc-axis { stroke: #bbb; stroke-width: 1; }
.wct .wc-grid { stroke: #f0f0f0; stroke-width: 1; }
.wct .wc-tick { fill: #888; font-size: 10px; }
.wct .wc-axislabel { fill: #555; font-size: 11px; }
.wct .wc-controls { display: flex; justify-content: center; align-items: center; flex-wrap: wrap; gap: 8px 16px; margin-top: 10px; padding: 8px 6px 0; border-top: 1px solid #eee; font-size: 11px; color: #777; }
.wct .wc-legend { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.wct .wc-legend span { display: inline-flex; align-items: center; gap: 3px; }
.wct .wc-legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; }
.wct .wc-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -140%); z-index: 3; }
`;

// viridis, sampled over [0, 0.85] so the widest line stays readable on white
const VIRIDIS = [[0.267,0.005,0.329],[0.283,0.141,0.458],[0.254,0.265,0.530],[0.207,0.372,0.553],[0.164,0.471,0.558],[0.128,0.567,0.551],[0.135,0.659,0.518],[0.267,0.749,0.441],[0.478,0.821,0.318],[0.741,0.873,0.150]];
function viridis(t) {
  t = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.floor(t), f = t - i, a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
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
  const { curve_widths: CW, latents } = data;
  const colors = CW.map((_, k) => viridis(0.85 * k / (CW.length - 1)));

  if (!document.querySelector("style[data-wct]")) {
    const style = document.createElement("style");
    style.dataset.wct = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("wct");
  el.innerHTML = `
    <div class="wc-cols">${latents.map(L => `
      <div class="wc-col"><div class="wc-name">latent ${L.latent}</div><div class="wc-plot"></div></div>`).join("")}
    </div>
    <div class="wc-controls">
      <div class="wc-legend">document width: ${CW.map((w, k) => `<span><i style="background:${colors[k]}"></i>${w}</span>`).join("")}</div>
    </div>
    <div class="wc-tip"></div>`;
  const tip = el.querySelector(".wc-tip");

  function draw(L, holder) {
    holder.innerHTML = "";
    const W = holder.clientWidth;
    if (!W) return;
    const svg = svgEl("svg", { width: W, height: H }, holder);
    const iw = W - M.left - M.right, ih = H - M.top - M.bottom;
    const sx = x => M.left + x / X_MAX * iw, sy = p => M.top + (1 - p) * ih;
    for (const p of [0.5, 1]) svgEl("line", { class: "wc-grid", x1: M.left, x2: M.left + iw, y1: sy(p), y2: sy(p) }, svg);
    svgEl("line", { class: "wc-axis", x1: M.left, x2: M.left + iw, y1: sy(0), y2: sy(0) }, svg);
    svgEl("line", { class: "wc-axis", x1: M.left, x2: M.left, y1: M.top, y2: sy(0) }, svg);
    for (const x of [0, 100, 200, 300, 400]) {
      svgEl("line", { class: "wc-axis", x1: sx(x), x2: sx(x), y1: sy(0), y2: sy(0) + 3 }, svg);
      svgEl("text", { class: "wc-tick", x: sx(x), y: sy(0) + 13, "text-anchor": "middle" }, svg).textContent = x;
    }
    for (const p of [0, 0.5, 1])
      svgEl("text", { class: "wc-tick", x: M.left - 4, y: sy(p), "text-anchor": "end", "dominant-baseline": "middle" }, svg).textContent = p;
    svgEl("text", { class: "wc-axislabel", x: M.left + iw / 2, y: H - 3, "text-anchor": "middle" }, svg).textContent = "character count";
    svgEl("text", { class: "wc-axislabel", transform: `translate(10,${M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg).textContent = "p(fires)";

    const paths = L.widths.map((wd, k) => svgEl("path", {
      d: wd.count.map(([x, p], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(p).toFixed(1)}`).join(""),
      fill: "none", stroke: colors[k], "stroke-width": 1.5, "stroke-linejoin": "round" }, svg));

    // hover: nearest line at the pointer's x, highlighted, with its value
    svg.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const x = Math.round((mx - M.left) / iw * X_MAX);
      let best = -1, bd = 14, bp = null;
      L.widths.forEach((wd, k) => {
        const pt = wd.count.find(([xx]) => xx === x);
        if (pt && Math.abs(sy(pt[1]) - my) < bd) { bd = Math.abs(sy(pt[1]) - my); best = k; bp = pt; }
      });
      paths.forEach((p, k) => { p.setAttribute("stroke-width", k === best ? 2.6 : 1.5); p.setAttribute("opacity", best < 0 || k === best ? 1 : 0.35); });
      if (best < 0) { tip.style.opacity = 0; return; }
      tip.textContent = `width ${CW[best]}, count ${bp[0]}: p = ${bp[1].toFixed(2)}`;
      const fb = el.getBoundingClientRect(), half = tip.offsetWidth / 2;
      tip.style.left = `${Math.min(Math.max(r.left - fb.left + sx(bp[0]), half + 2), fb.width - half - 2)}px`;
      tip.style.top = `${r.top - fb.top + sy(bp[1])}px`;
      tip.style.opacity = 1;
    });
    svg.addEventListener("pointerleave", () => {
      paths.forEach(p => { p.setAttribute("stroke-width", 1.5); p.setAttribute("opacity", 1); });
      tip.style.opacity = 0;
    });
  }

  const holders = [...el.querySelectorAll(".wc-plot")];
  const drawAll = () => latents.forEach((L, i) => draw(L, holders[i]));
  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; drawAll(); } }).observe(el);
  drawAll();
}
