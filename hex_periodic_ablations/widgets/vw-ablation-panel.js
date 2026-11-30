// vw-ablation-panel.js — dependency-free SVG line chart: P(newline) at every character count of hex
// lines whose width varies from line to line, one line per ablation condition. Adapted from
// ablation-panel.js (same chrome: system sans, axes #bbb, ticks #888
// 10px, labels #555 11px, value labels at the last count spaced so they never collide, rounded
// shadowed chips under a #eee rule to show/hide each condition), with the log/linear y-axis toggle of
// hex_periodic/widgets/spectrum-panel.js (log by default). Faint vertical lines mark the
// counts where a line can end. The SVG is drawn at its true pixel width and redrawn on resize.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { widths: [...], ablation_layers: [a, b], counts: [...], n: [...],
//     series: [{ key, label, color, dashed, on, mean: [...], sem: [...] }] }

const HEIGHT = 300;
const M = { top: 12, right: 50, bottom: 40, left: 50 };
const LABEL_GAP = 13;    // min vertical distance between value labels, px

const CSS = `
.vwabl { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.vwabl svg { display: block; }
.vwabl .va-top { display: flex; justify-content: flex-end; align-items: center; padding: 2px 6px 6px; font-size: 12px; }
.vwabl .va-scale { display: flex; align-items: center; gap: 6px; color: #888; }
.vwabl .va-scale button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #555; }
.vwabl .va-scale button:hover { background: #f2f2f2; }
.vwabl .va-scale button.va-sel { color: #111; border-color: #999; background: #f4f4f4; }
.vwabl .va-axis { stroke: #bbb; stroke-width: 1; }
.vwabl .va-grid { stroke: #eee; stroke-width: 1; }
.vwabl .va-end { stroke: #e2e2e2; stroke-width: 1; }
.vwabl .va-tick { fill: #888; font-size: 10px; }
.vwabl .va-axislabel { fill: #555; font-size: 11px; }
.vwabl .va-val { font-size: 11px; font-weight: 600; }
.vwabl .va-guide { stroke: #999; stroke-width: 1; stroke-dasharray: 3 3; }
.vwabl .va-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; line-height: 1.45; padding: 4px 7px; border-radius: 4px; white-space: nowrap; max-width: calc(100% - 8px); overflow-wrap: anywhere; opacity: 0; transition: opacity 0.08s; z-index: 3; }
.vwabl .va-tip.va-wrap { white-space: normal; }
.vwabl .va-controls { padding: 10px 6px 2px; margin-top: 6px; border-top: 1px solid #eee; }
.vwabl .va-caption { color: #888; font-size: 12px; margin-bottom: 7px; }
.vwabl .va-chips { display: flex; flex-wrap: wrap; gap: 6px; }
/* constant border-width and font-weight across states so toggling never resizes a chip */
.vwabl .va-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 5px 10px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #999; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.vwabl .va-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.vwabl .va-chip:active { transform: translateY(1px); }
.vwabl .va-chip .va-sw { width: 16px; height: 3px; border-radius: 2px; flex: 0 0 auto; opacity: 0.35; }
.vwabl .va-chip.va-on { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.14); }
.vwabl .va-chip.va-on .va-sw { opacity: 1; }
`;

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const swatchBg = s => s.dashed
  ? `repeating-linear-gradient(90deg, ${s.color} 0 5px, transparent 5px 8px)` : s.color;
const fmt = v => v >= 0.1 ? v.toFixed(2) : v >= 0.01 ? v.toFixed(3) : v.toPrecision(2);

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { widths, counts, series } = data;
  const N = counts.length, cMax = counts[N - 1];
  const on = new Set(series.filter(s => s.on).map(s => s.key));
  let scale = "log";

  // log axis range: from just below the smallest value of any series to 1
  const minP = Math.min(...series.flatMap(s => s.mean).filter(v => v > 0));
  const logLo = Math.floor(Math.log10(minP) * 4) / 4 - 0.1, logHi = 0;

  if (!document.querySelector("style[data-vwabl]")) {
    const style = document.createElement("style");
    style.dataset.vwabl = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("vwabl");
  el.innerHTML = `
    <div class="va-top"><div class="va-scale">y-axis: <button data-s="log">log</button><button data-s="linear">linear</button></div></div>
    <div class="va-plot"></div>
    <div class="va-tip"></div>
    <div class="va-controls">
      <div class="va-caption">subspace ablated at layers ${data.ablation_layers[0]}–${data.ablation_layers[1]} (click to show or hide):</div>
      <div class="va-chips">${series.map(s => `
        <span class="va-chip${on.has(s.key) ? " va-on" : ""}" data-k="${s.key}"><span class="va-sw" style="background:${swatchBg(s)}"></span>${s.label}</span>`).join("")}
      </div>
    </div>`;
  const plot = el.querySelector(".va-plot");
  const tip = el.querySelector(".va-tip");
  const buttons = [...el.querySelectorAll(".va-scale button")];
  buttons.forEach(b => b.addEventListener("click", () => { scale = b.dataset.s; draw(); }));
  el.querySelectorAll(".va-chip").forEach(chip => chip.addEventListener("click", () => {
    const k = chip.dataset.k;
    on.has(k) ? on.delete(k) : on.add(k);
    chip.classList.toggle("va-on", on.has(k));
    draw();
  }));

  function draw() {
    buttons.forEach(b => b.classList.toggle("va-sel", b.dataset.s === scale));
    const Wpx = plot.clientWidth;
    if (!Wpx) return;
    plot.innerHTML = "";
    const svg = svgEl("svg", { width: Wpx, height: HEIGHT }, plot);
    const iw = Wpx - M.left - M.right, ih = HEIGHT - M.top - M.bottom;
    const x = c => M.left + (c - 0.5) / cMax * iw;
    let y, yTicks;
    if (scale === "log") {
      y = v => M.top + ih * (1 - (Math.log10(Math.max(v, 10 ** logLo)) - logLo) / (logHi - logLo));
      yTicks = [];
      for (let e = Math.ceil(logLo); e <= logHi; e++) yTicks.push(10 ** e);
    } else {
      y = v => M.top + ih * (1 - v);
      yTicks = [0, 0.25, 0.5, 0.75, 1];
    }

    for (const v of yTicks) {
      svgEl("line", { class: "va-grid", x1: M.left, x2: M.left + iw, y1: y(v), y2: y(v) }, svg);
      svgEl("text", { class: "va-tick", x: M.left - 6, y: y(v), "text-anchor": "end", "dominant-baseline": "middle" }, svg)
        .textContent = `${+v.toPrecision(3)}`;
    }
    for (const w of widths)                                   // counts where a line can end
      svgEl("line", { class: "va-end", x1: x(w), x2: x(w), y1: M.top, y2: M.top + ih }, svg);
    for (let c = 8; c <= cMax; c += 8) {
      svgEl("line", { class: "va-axis", x1: x(c), x2: x(c), y1: M.top + ih, y2: M.top + ih + 4 }, svg);
      svgEl("text", { class: "va-tick", x: x(c), y: M.top + ih + 15, "text-anchor": "middle" }, svg).textContent = c;
    }
    svgEl("line", { class: "va-axis", x1: M.left, x2: M.left + iw, y1: M.top + ih, y2: M.top + ih }, svg);
    svgEl("line", { class: "va-axis", x1: M.left, x2: M.left, y1: M.top, y2: M.top + ih }, svg);
    svgEl("text", { class: "va-axislabel", x: M.left + iw / 2, y: HEIGHT - 5, "text-anchor": "middle" }, svg)
      .textContent = `characters on line (each line ends at one of ${widths[0]}, ${widths[1]}, …, ${widths[widths.length - 1]})`;
    svgEl("text", { class: "va-axislabel", transform: `translate(12,${M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg)
      .textContent = "P(newline)";

    const guide = svgEl("line", { class: "va-guide", y1: M.top, y2: M.top + ih, opacity: 0 }, svg);
    const shown = series.filter(s => on.has(s.key));
    // draw in data order (later series on top): the dashed control lies over "nothing", which shows
    // through its gaps where the two coincide
    for (const s of shown) {
      svgEl("path", { d: s.mean.map((v, i) => `${i ? "L" : "M"}${x(counts[i]).toFixed(1)},${y(v).toFixed(1)}`).join(""),
                      fill: "none", stroke: s.color, "stroke-width": s.dashed ? 1.6 : 2, "stroke-linejoin": "round",
                      "stroke-dasharray": s.dashed ? "5 3" : "none" }, svg);
    }

    // value labels at the last count: sort by value, push apart to LABEL_GAP, keep inside the plot
    const labels = shown.map(s => ({ s, text: fmt(s.mean[N - 1]), ty: y(s.mean[N - 1]) })).sort((a, b) => a.ty - b.ty);
    for (let i = 1; i < labels.length; i++) labels[i].ty = Math.max(labels[i].ty, labels[i - 1].ty + LABEL_GAP);
    const overflow = labels.length ? labels[labels.length - 1].ty - (M.top + ih) : 0;
    if (overflow > 0) labels.forEach(l => { l.ty -= overflow; });
    for (let i = labels.length - 2; i >= 0; i--) labels[i].ty = Math.min(labels[i].ty, labels[i + 1].ty - LABEL_GAP);
    labels.forEach(l => { l.ty = Math.max(l.ty, M.top + 5); });
    for (const l of labels) {
      svgEl("text", { class: "va-val", x: x(cMax) + 8, y: l.ty, "dominant-baseline": "middle",
                      fill: l.s.dashed ? "#777" : l.s.color }, svg).textContent = l.text;
    }

    // hover: nearest count -> guide, a dot on each shown line, and a tooltip with every shown series
    const dots = shown.map(s => svgEl("circle", { r: 3.2, fill: s.color, stroke: "#fff", "stroke-width": 1.5, opacity: 0 }, svg));
    const hit = svgEl("rect", { x: M.left, y: M.top, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", e => {
      if (!shown.length) return;
      const r = svg.getBoundingClientRect();
      const i = Math.min(Math.max(Math.floor((e.clientX - r.left - M.left) / iw * cMax), 0), N - 1);
      guide.setAttribute("x1", x(counts[i])); guide.setAttribute("x2", x(counts[i])); guide.setAttribute("opacity", 1);
      shown.forEach((s, j) => { dots[j].setAttribute("cx", x(counts[i])); dots[j].setAttribute("cy", y(s.mean[i])); dots[j].setAttribute("opacity", 1); });
      const end = widths.includes(counts[i]) ? " (a line can end here)" : "";
      tip.innerHTML = `${counts[i]} characters on line${end}<br>` + shown.map(s =>
        `<span style="color:${s.color}">&#9679;</span> ${s.label}: ${fmt(s.mean[i])} ± ${fmt(s.sem[i])}`).join("<br>");
      tip.style.opacity = 1;
      tip.classList.remove("va-wrap");
      if (tip.scrollWidth > Wpx - 8) tip.classList.add("va-wrap");      // too wide for the figure: let it wrap
      const tw = tip.offsetWidth;
      let left = x(counts[i]) + 12 + tw > Wpx ? x(counts[i]) - 12 - tw : x(counts[i]) + 12;
      left = Math.max(4, Math.min(left, Wpx - tw - 4));
      tip.style.left = `${left}px`;
      tip.style.top = `${M.top + 34}px`;
    });
    hit.addEventListener("pointerleave", () => {
      guide.setAttribute("opacity", 0); tip.style.opacity = 0;
      dots.forEach(d => d.setAttribute("opacity", 0));
    });
  }

  let lastW = 0;
  new ResizeObserver(() => { if (plot.clientWidth !== lastW) { lastW = plot.clientWidth; draw(); } }).observe(plot);
  draw();
}
