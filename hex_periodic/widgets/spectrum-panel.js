// spectrum-panel.js — dependency-free SVG line chart of the Fourier spectrum of
// character-count centroids at one layer, one line per corpus (hex vs prose).
// x: frequency bin k = 1..N/2 (linear in frequency, axis starting at k = 0), labeled by
// period N/k in characters;
// y: normalized Fourier power at that frequency, in the units of the paper's heatmaps
// (centroids centered and divided by their Frobenius norm before the FFT; log by default,
// with a button to switch to linear).
// Chrome follows the blog's tuning-curve widgets (sae_tiling/widgets/doc-tiling-panel.js):
// system sans, axes #bbb, ticks #888 10px, labels #555 11px. The SVG is drawn at its
// true pixel width and redrawn on resize (no viewBox scaling).
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block
// fetch) or is fetched from config.src:
//   { layer, n_counts, count_range, k: [...], period: [...],
//     series: [{ key, label, power: [...] }, ...] }

const COLORS = { hex: "#e0700f", prose: "#3b73b9" };
const PERIOD_TICKS = [32, 16, 8, 4, 2];
const HEIGHT = 300;
const M = { top: 12, right: 14, bottom: 42, left: 52 };

const CSS = `
.fspec { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.fspec .fs-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 18px; padding: 4px 6px 6px; font-size: 12px; }
.fspec .fs-legend { display: flex; flex-wrap: wrap; gap: 4px 16px; color: #555; }
.fspec .fs-legend span { display: inline-flex; align-items: center; gap: 6px; }
.fspec .fs-legend i { display: inline-block; width: 16px; height: 3px; border-radius: 2px; }
.fspec .fs-scale { display: flex; align-items: center; gap: 6px; color: #888; }
.fspec .fs-scale button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #555; }
.fspec .fs-scale button:hover { background: #f2f2f2; }
.fspec .fs-scale button.fs-on { color: #111; border-color: #999; background: #f4f4f4; }
.fspec .fs-plot { position: relative; }
.fspec svg { display: block; }
.fspec .fs-axis { stroke: #bbb; stroke-width: 1; }
.fspec .fs-grid { stroke: #eee; stroke-width: 1; }
.fspec .fs-tick { fill: #888; font-size: 10px; }
.fspec .fs-axislabel { fill: #555; font-size: 11px; }
.fspec .fs-guide { stroke: #999; stroke-width: 1; stroke-dasharray: 3 3; }
.fspec .fs-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; line-height: 1.45; padding: 4px 7px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; z-index: 3; }
`;

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const fmt = v => v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toPrecision(2);

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { k, period, series } = data;
  const kMax = k[k.length - 1];

  if (!document.querySelector("style[data-fspec]")) {
    const style = document.createElement("style");
    style.dataset.fspec = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("fspec");
  el.innerHTML = `
    <div class="fs-top">
      <div class="fs-legend">${series.map(s => `<span><i style="background:${COLORS[s.key]}"></i>${s.label}</span>`).join("")}</div>
      <div class="fs-scale">y-axis: <button data-s="linear">linear</button><button data-s="log">log</button></div>
    </div>
    <div class="fs-plot"><div class="fs-tip"></div></div>`;
  const plot = el.querySelector(".fs-plot");
  const tip = el.querySelector(".fs-tip");
  let scale = "log";   // default y-axis scale
  const buttons = [...el.querySelectorAll(".fs-scale button")];
  buttons.forEach(b => b.addEventListener("click", () => { scale = b.dataset.s; draw(); }));

  // log-scale range: a little beyond the smallest and largest power in either series
  const all = series.flatMap(s => s.power);
  const minP = Math.min(...all.filter(v => v > 0)), maxP = Math.max(...all);
  const logLo = Math.log10(minP) - 0.2, logHi = Math.log10(maxP) + 0.15;

  let svg = null;
  function draw() {
    buttons.forEach(b => b.classList.toggle("fs-on", b.dataset.s === scale));
    const W = plot.clientWidth;
    if (!W) return;
    svg?.remove();
    svg = svgEl("svg", { width: W, height: HEIGHT });
    plot.prepend(svg);
    const iw = W - M.left - M.right, ih = HEIGHT - M.top - M.bottom;
    const x = kk => M.left + kk / kMax * iw;
    let y, yTicks;
    if (scale === "log") {
      y = v => M.top + ih * (1 - (Math.log10(Math.max(v, 10 ** logLo)) - logLo) / (logHi - logLo));
      yTicks = [];
      for (let e = Math.ceil(logLo); e <= Math.floor(logHi); e++) yTicks.push(10 ** e);
    } else {
      // "nice" step (1, 2, 2.5 or 5 x 10^n) giving at most 6 intervals
      const mag = 10 ** Math.floor(Math.log10(maxP));
      const step = [0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5].map(m => m * mag).find(s => maxP / s <= 6);
      const top = Math.ceil(maxP / step) * step;
      y = v => M.top + ih * (1 - v / top);
      yTicks = [];
      for (let v = 0; v <= top + 1e-9; v += step) yTicks.push(v);
    }

    // gridlines + y ticks
    for (const v of yTicks) {
      svgEl("line", { class: "fs-grid", x1: M.left, x2: M.left + iw, y1: y(v), y2: y(v) }, svg);
      svgEl("text", { class: "fs-tick", x: M.left - 6, y: y(v), "text-anchor": "end", "dominant-baseline": "middle" }, svg)
        .textContent = `${+v.toPrecision(3)}`;
    }
    // x ticks at the bins whose period is a power of two
    for (const P of PERIOD_TICKS) {
      const kk = data.n_counts / P;
      svgEl("line", { class: "fs-axis", x1: x(kk), x2: x(kk), y1: M.top + ih, y2: M.top + ih + 4 }, svg);
      svgEl("text", { class: "fs-tick", x: x(kk), y: M.top + ih + 15, "text-anchor": "middle" }, svg).textContent = P;
    }
    svgEl("line", { class: "fs-axis", x1: M.left, x2: M.left + iw, y1: M.top + ih, y2: M.top + ih }, svg);
    svgEl("line", { class: "fs-axis", x1: M.left, x2: M.left, y1: M.top, y2: M.top + ih }, svg);
    svgEl("text", { class: "fs-axislabel", x: M.left + iw / 2, y: HEIGHT - 6, "text-anchor": "middle" }, svg)
      .textContent = "period of oscillation (characters)";
    svgEl("text", { class: "fs-axislabel", transform: `translate(13,${M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg)
      .textContent = "normalized Fourier power";

    // guide under the curves
    const guide = svgEl("line", { class: "fs-guide", y1: M.top, y2: M.top + ih, opacity: 0 }, svg);
    // curves + dots (prose first so hex draws on top)
    for (const s of [...series].reverse()) {
      const c = COLORS[s.key];
      svgEl("path", { d: s.power.map((v, i) => `${i ? "L" : "M"}${x(k[i]).toFixed(1)},${y(v).toFixed(1)}`).join(""),
                      fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      s.power.forEach((v, i) => svgEl("circle", { cx: x(k[i]), cy: y(v), r: 2.6, fill: c }, svg));
    }

    // hover: nearest bin -> guide + tooltip with both powers
    const hit = svgEl("rect", { x: M.left, y: M.top, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect();
      const px = e.clientX - r.left;
      const i = Math.min(Math.max(Math.round((px - M.left) / iw * kMax) - 1, 0), kMax - 1);
      guide.setAttribute("x1", x(k[i])); guide.setAttribute("x2", x(k[i])); guide.setAttribute("opacity", 1);
      const P = period[i];
      tip.innerHTML = `period ${Number.isInteger(P) ? P : P.toFixed(1)} chars (k = ${k[i]})<br>` +
        series.map(s => `<span style="color:${COLORS[s.key]}">&#9679;</span> ${s.key}: ${fmt(s.power[i])}`).join("<br>");
      tip.style.opacity = 1;
      const tw = tip.offsetWidth;
      const left = x(k[i]) + 10 + tw > W ? x(k[i]) - 10 - tw : x(k[i]) + 10;
      tip.style.left = `${left}px`; tip.style.top = `${M.top + 4}px`;
    });
    hit.addEventListener("pointerleave", () => { guide.setAttribute("opacity", 0); tip.style.opacity = 0; });
  }

  let lastW = 0;
  new ResizeObserver(() => { if (plot.clientWidth !== lastW) { lastW = plot.clientWidth; draw(); } }).observe(plot);
  draw();
}
