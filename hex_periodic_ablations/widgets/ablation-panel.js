// ablation-panel.js — dependency-free SVG line chart: P(newline) at the last character positions
// of fixed-width hex lines, one line per ablation condition, with value labels at the last
// position (spaced so they never collide) and chips to show/hide each condition.
// Chrome follows the blog's tuning-curve widgets (sae_tiling/widgets/doc-tiling-panel.js):
// system sans, axes #bbb, ticks #888 10px, labels #555 11px, rounded shadowed chips under a #eee
// rule. The SVG is drawn at its true pixel width and redrawn on resize (no viewBox scaling).
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { width, counts: [...], series: [{ key, label, color, dashed, mean: [...], sem: [...],
//                                      group?, group_label?, thin? }] }
// Series sharing a `group` share one chip (labeled group_label) and one value label at the last
// position (their range); `thin` series are drawn with lighter strokes. The tooltip lists every series.

const HEIGHT = 290;
const M = { top: 14, right: 58, bottom: 40, left: 46 };
const LABEL_GAP = 13;    // min vertical distance between value labels, px

const CSS = `
.pabl { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.pabl svg { display: block; }
.pabl .pa-axis { stroke: #bbb; stroke-width: 1; }
.pabl .pa-grid { stroke: #eee; stroke-width: 1; }
.pabl .pa-tick { fill: #888; font-size: 10px; }
.pabl .pa-axislabel { fill: #555; font-size: 11px; }
.pabl .pa-val { font-size: 11px; font-weight: 600; }
.pabl .pa-guide { stroke: #999; stroke-width: 1; stroke-dasharray: 3 3; }
.pabl .pa-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; line-height: 1.45; padding: 4px 7px; border-radius: 4px; white-space: nowrap; max-width: calc(100% - 8px); overflow-wrap: anywhere; opacity: 0; transition: opacity 0.08s; z-index: 3; }
.pabl .pa-tip.pa-wrap { white-space: normal; }
.pabl .pa-controls { padding: 10px 6px 2px; margin-top: 6px; border-top: 1px solid #eee; }
.pabl .pa-caption { color: #888; font-size: 12px; margin-bottom: 7px; }
.pabl .pa-chips { display: flex; flex-wrap: wrap; gap: 6px; }
/* constant border-width and font-weight across states so toggling never resizes a chip */
.pabl .pa-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 5px 10px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #999; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.pabl .pa-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.pabl .pa-chip:active { transform: translateY(1px); }
.pabl .pa-chip .pa-sw { width: 16px; height: 3px; border-radius: 2px; flex: 0 0 auto; opacity: 0.35; }
.pabl .pa-chip.pa-on { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.14); }
.pabl .pa-chip.pa-on .pa-sw { opacity: 1; }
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

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { width: W, counts, series } = data;
  const N = counts.length;
  const chipId = s => s.group ?? s.key;
  const chips = [];                                    // one per group (or ungrouped series), in data order
  for (const s of series) if (!chips.some(c => c.id === chipId(s))) chips.push({ id: chipId(s), s, label: s.group_label ?? s.label });
  const on = new Set(chips.map(c => c.id));

  if (!document.querySelector("style[data-pabl]")) {
    const style = document.createElement("style");
    style.dataset.pabl = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("pabl");
  el.innerHTML = `
    <div class="pa-plot"></div>
    <div class="pa-tip"></div>
    <div class="pa-controls">
      <div class="pa-caption">subspace ablated at layers ${data.ablation_layers[0]}–${data.ablation_layers[1]} (click to show or hide):</div>
      <div class="pa-chips">${chips.map(c => `
        <span class="pa-chip pa-on" data-k="${c.id}"><span class="pa-sw" style="background:${swatchBg(c.s)}"></span>${c.label}</span>`).join("")}
      </div>
    </div>`;
  const plot = el.querySelector(".pa-plot");
  const tip = el.querySelector(".pa-tip");
  el.querySelectorAll(".pa-chip").forEach(chip => chip.addEventListener("click", () => {
    const k = chip.dataset.k;
    on.has(k) ? on.delete(k) : on.add(k);
    chip.classList.toggle("pa-on", on.has(k));
    draw();
  }));

  function draw() {
    const Wpx = plot.clientWidth;
    if (!Wpx) return;
    plot.innerHTML = "";
    const svg = svgEl("svg", { width: Wpx, height: HEIGHT }, plot);
    const iw = Wpx - M.left - M.right, ih = HEIGHT - M.top - M.bottom;
    const x = i => M.left + (i + 0.5) / N * iw;
    const y = v => M.top + ih * (1 - v);

    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svgEl("line", { class: "pa-grid", x1: M.left, x2: M.left + iw, y1: y(v), y2: y(v) }, svg);
      svgEl("text", { class: "pa-tick", x: M.left - 6, y: y(v), "text-anchor": "end", "dominant-baseline": "middle" }, svg).textContent = v;
    }
    counts.forEach((c, i) => {
      svgEl("line", { class: "pa-axis", x1: x(i), x2: x(i), y1: M.top + ih, y2: M.top + ih + 4 }, svg);
      svgEl("text", { class: "pa-tick", x: x(i), y: M.top + ih + 15, "text-anchor": "middle" }, svg).textContent = c;
    });
    svgEl("line", { class: "pa-axis", x1: M.left, x2: M.left + iw, y1: M.top + ih, y2: M.top + ih }, svg);
    svgEl("line", { class: "pa-axis", x1: M.left, x2: M.left, y1: M.top, y2: M.top + ih }, svg);
    svgEl("text", { class: "pa-axislabel", x: M.left + iw / 2, y: HEIGHT - 5, "text-anchor": "middle" }, svg)
      .textContent = `characters on line (width ${W})`;
    svgEl("text", { class: "pa-axislabel", transform: `translate(12,${M.top + ih / 2}) rotate(-90)`, "text-anchor": "middle" }, svg)
      .textContent = "P(newline)";

    const guide = svgEl("line", { class: "pa-guide", y1: M.top, y2: M.top + ih, opacity: 0 }, svg);
    const shown = series.filter(s => on.has(chipId(s)));
    // draw in data order (later series on top)
    for (const s of shown) {
      svgEl("path", { d: s.mean.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(""),
                      fill: "none", stroke: s.color, "stroke-width": s.thin ? 1.3 : 2.2, "stroke-linejoin": "round",
                      "stroke-dasharray": s.dashed ? "6 4" : "none", opacity: s.thin ? 0.85 : 1 }, svg);
      s.mean.forEach((v, i) => svgEl("circle", { cx: x(i), cy: y(v), r: s.thin ? 2.2 : 3.2, fill: s.color }, svg));
    }

    // value labels at the last count, one per chip (a group shows its range): sort by value, push apart
    // to LABEL_GAP, keep inside the plot
    const labels = chips.filter(c => on.has(c.id)).map(c => {
      const vals = series.filter(s => chipId(s) === c.id).map(s => s.mean[N - 1]);
      const lo = Math.min(...vals), hi = Math.max(...vals), mid = vals.reduce((a, b) => a + b, 0) / vals.length;
      return { s: c.s, text: vals.length > 1 ? `${lo.toFixed(2)}–${hi.toFixed(2)}` : lo.toFixed(2), ty: y(mid) };
    }).sort((a, b) => a.ty - b.ty);
    for (let i = 1; i < labels.length; i++) labels[i].ty = Math.max(labels[i].ty, labels[i - 1].ty + LABEL_GAP);
    const overflow = labels.length ? labels[labels.length - 1].ty - (M.top + ih) : 0;
    if (overflow > 0) labels.forEach(l => { l.ty -= overflow; });
    for (let i = labels.length - 2; i >= 0; i--) labels[i].ty = Math.min(labels[i].ty, labels[i + 1].ty - LABEL_GAP);
    for (const l of labels) {
      svgEl("text", { class: "pa-val", x: x(N - 1) + 10, y: l.ty, "dominant-baseline": "middle", fill: l.s.color }, svg)
        .textContent = l.text;
    }

    // hover: nearest count -> guide + tooltip with every shown series
    const hit = svgEl("rect", { x: M.left, y: M.top, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", e => {
      if (!shown.length) return;
      const r = svg.getBoundingClientRect();
      const i = Math.min(Math.max(Math.floor((e.clientX - r.left - M.left) / iw * N), 0), N - 1);
      guide.setAttribute("x1", x(i)); guide.setAttribute("x2", x(i)); guide.setAttribute("opacity", 1);
      tip.innerHTML = `${counts[i]} characters on line<br>` + shown.map(s =>
        `<span style="color:${s.dashed ? "#bbb" : s.color}">&#9679;</span> ${s.label}: ${s.mean[i].toFixed(3)} ± ${s.sem[i].toFixed(3)}`).join("<br>");
      tip.style.opacity = 1;
      tip.classList.remove("pa-wrap");
      if (tip.scrollWidth > Wpx - 8) tip.classList.add("pa-wrap");      // too wide for the figure: let it wrap
      const tw = tip.offsetWidth;
      let left = x(i) + 12 + tw > Wpx ? x(i) - 12 - tw : x(i) + 12;   // beside the guide, flipped near the right edge
      left = Math.max(4, Math.min(left, Wpx - tw - 4));                // and always inside the figure
      tip.style.left = `${left}px`;
      tip.style.top = `${M.top + 6}px`;
    });
    hit.addEventListener("pointerleave", () => { guide.setAttribute("opacity", 0); tip.style.opacity = 0; });
  }

  let lastW = 0;
  new ResizeObserver(() => { if (plot.clientWidth !== lastW) { lastW = plot.clientWidth; draw(); } }).observe(plot);
  draw();
}
