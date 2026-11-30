// vw-factors-panel.js — the variable-width ablation for several line-width factors X (lines end at
// 2X, ..., 8X): one stacked SVG panel per X with P(newline) against the character count, and a summary
// panel with the mean log-odds jump into a line end per X. Chrome and chips as in vw-ablation-panel.js
// (system sans, axes #bbb, ticks #888 10px, labels #555 11px, rounded shadowed chips under a #eee rule,
// log/linear y toggle, log by default). The panels share one y-axis, and their x-axes are scaled by X
// so that the line ends n*X line up vertically across panels; each panel's ticks show its own counts.
// One set of chips drives every panel. SVGs are drawn at their true pixel width, redrawn on resize.
//
// Data comes inline via config.data (standalone builds; an embedding sandbox may block fetch) or is
// fetched from config.src:
//   { ablation_layers: [a, b], series: [{ key, label, color, dashed, on }],
//     panels: [{ factor, widths: [...], counts: [...], series: { key: { mean, sem, jump } } }] }

const PANEL_H = 128;
const PM = { top: 20, right: 14, bottom: 20, left: 50 };       // curve panels
const SUM_ROW = 24;
const SM = { top: 4, right: 14, bottom: 36, left: 50 };       // summary panel
const U_MAX = 8.3;                                             // x domain in units of X

const CSS = `
.vwfac { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.vwfac svg { display: block; }
.vwfac .vf-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 14px; padding: 2px 6px 4px; font-size: 12px; }
.vwfac .vf-head { color: #555; }
.vwfac .vf-scale { display: flex; align-items: center; gap: 6px; color: #888; }
.vwfac .vf-scale button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #555; }
.vwfac .vf-scale button:hover { background: #f2f2f2; }
.vwfac .vf-scale button.vf-sel { color: #111; border-color: #999; background: #f4f4f4; }
.vwfac .vf-axis { stroke: #bbb; stroke-width: 1; }
.vwfac .vf-grid { stroke: #eee; stroke-width: 1; }
.vwfac .vf-end { stroke: #e2e2e2; stroke-width: 1; }
.vwfac .vf-tick { fill: #888; font-size: 10px; }
.vwfac .vf-axislabel { fill: #555; font-size: 11px; }
.vwfac .vf-ptitle { fill: #555; font-size: 11px; font-weight: 600; }
.vwfac .vf-guide { stroke: #999; stroke-width: 1; stroke-dasharray: 3 3; }
.vwfac .vf-sep { border-top: 1px solid #eee; margin: 8px 0 2px; }
.vwfac .vf-stitle { color: #555; font-size: 11px; font-weight: 600; padding: 6px 6px 0 54px; }
.vwfac .vf-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; line-height: 1.45; padding: 4px 7px; border-radius: 4px; white-space: nowrap; max-width: calc(100% - 8px); overflow-wrap: anywhere; opacity: 0; transition: opacity 0.08s; z-index: 3; }
.vwfac .vf-tip.vf-wrap { white-space: normal; }
.vwfac .vf-controls { padding: 10px 6px 2px; margin-top: 6px; border-top: 1px solid #eee; }
.vwfac .vf-caption { color: #888; font-size: 12px; margin-bottom: 7px; }
.vwfac .vf-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.vwfac .vf-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 5px 10px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #999; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.vwfac .vf-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.vwfac .vf-chip:active { transform: translateY(1px); }
.vwfac .vf-chip .vf-sw { width: 16px; height: 3px; border-radius: 2px; flex: 0 0 auto; opacity: 0.35; }
.vwfac .vf-chip.vf-on { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.14); }
.vwfac .vf-chip.vf-on .vf-sw { opacity: 1; }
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
  const { series, panels } = data;
  const on = new Set(series.filter(s => s.on).map(s => s.key));
  let scale = "log";

  // shared log range: just below the smallest value anywhere, up to 1
  const minP = Math.min(...panels.flatMap(p => Object.values(p.series).flatMap(s => s.mean)).filter(v => v > 0));
  const logLo = Math.floor(Math.log10(minP) * 4) / 4 - 0.1, logHi = 0;
  const jumpMax = Math.ceil(Math.max(...panels.flatMap(p => Object.values(p.series).map(s => s.jump))) * 2) / 2;

  if (!document.querySelector("style[data-vwfac]")) {
    const style = document.createElement("style");
    style.dataset.vwfac = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("vwfac");
  el.innerHTML = `
    <div class="vf-top"><div class="vf-head">P(newline) at each character count</div>
      <div class="vf-scale">y-axis: <button data-s="log">log</button><button data-s="linear">linear</button></div></div>
    ${panels.map((p, j) => `<div class="vf-panel" data-j="${j}"></div>`).join("")}
    <div class="vf-sep"></div>
    <div class="vf-stitle">how sharp the peaks are: mean jump in log-odds into a line end (at 2X to 7X)</div>
    <div class="vf-summary"></div>
    <div class="vf-tip"></div>
    <div class="vf-controls">
      <div class="vf-caption">subspace ablated at layers ${data.ablation_layers[0]}–${data.ablation_layers[1]}, the same for every panel (click to show or hide):</div>
      <div class="vf-chips">${series.map(s => `
        <span class="vf-chip${on.has(s.key) ? " vf-on" : ""}" data-k="${s.key}"><span class="vf-sw" style="background:${swatchBg(s)}"></span>${s.label}</span>`).join("")}
      </div>
    </div>`;
  const panelDivs = [...el.querySelectorAll(".vf-panel")];
  const summaryDiv = el.querySelector(".vf-summary");
  const tip = el.querySelector(".vf-tip");
  const buttons = [...el.querySelectorAll(".vf-scale button")];
  buttons.forEach(b => b.addEventListener("click", () => { scale = b.dataset.s; draw(); }));
  el.querySelectorAll(".vf-chip").forEach(chip => chip.addEventListener("click", () => {
    const k = chip.dataset.k;
    on.has(k) ? on.delete(k) : on.add(k);
    chip.classList.toggle("vf-on", on.has(k));
    draw();
  }));

  function showTip(html, xInFig, yInFig, Wpx) {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    tip.classList.remove("vf-wrap");
    if (tip.scrollWidth > Wpx - 8) tip.classList.add("vf-wrap");
    const tw = tip.offsetWidth;
    let left = xInFig + 12 + tw > Wpx ? xInFig - 12 - tw : xInFig + 12;
    tip.style.left = `${Math.max(4, Math.min(left, Wpx - tw - 4))}px`;
    tip.style.top = `${yInFig}px`;
  }
  const hideTip = () => { tip.style.opacity = 0; };

  function draw() {
    buttons.forEach(b => b.classList.toggle("vf-sel", b.dataset.s === scale));
    const Wpx = el.clientWidth;
    if (!Wpx) return;
    const shown = series.filter(s => on.has(s.key));

    // ── one curve panel per factor ──
    panels.forEach((P, j) => {
      const div = panelDivs[j];
      div.innerHTML = "";
      const last = j === panels.length - 1;
      const H = PANEL_H + (last ? 16 : 0);
      const svg = svgEl("svg", { width: Wpx, height: H }, div);
      const iw = Wpx - PM.left - PM.right, ih = PANEL_H - PM.top - PM.bottom;
      const X = P.factor, N = P.counts.length;
      const x = c => PM.left + (c / X) / U_MAX * iw;
      let y, yTicks;
      if (scale === "log") {
        y = v => PM.top + ih * (1 - (Math.log10(Math.max(v, 10 ** logLo)) - logLo) / (logHi - logLo));
        yTicks = [];
        for (let e = Math.ceil(logLo); e <= logHi; e++) yTicks.push(10 ** e);
      } else {
        y = v => PM.top + ih * (1 - v);
        yTicks = [0, 0.5, 1];
      }
      for (const v of yTicks) {
        svgEl("line", { class: "vf-grid", x1: PM.left, x2: PM.left + iw, y1: y(v), y2: y(v) }, svg);
        svgEl("text", { class: "vf-tick", x: PM.left - 6, y: y(v), "text-anchor": "end", "dominant-baseline": "middle" }, svg)
          .textContent = `${+v.toPrecision(3)}`;
      }
      for (const w of P.widths) {
        svgEl("line", { class: "vf-end", x1: x(w), x2: x(w), y1: PM.top, y2: PM.top + ih }, svg);
        svgEl("line", { class: "vf-axis", x1: x(w), x2: x(w), y1: PM.top + ih, y2: PM.top + ih + 4 }, svg);
        svgEl("text", { class: "vf-tick", x: x(w), y: PM.top + ih + 14, "text-anchor": "middle" }, svg).textContent = w;
      }
      svgEl("line", { class: "vf-axis", x1: PM.left, x2: PM.left + iw, y1: PM.top + ih, y2: PM.top + ih }, svg);
      svgEl("line", { class: "vf-axis", x1: PM.left, x2: PM.left, y1: PM.top, y2: PM.top + ih }, svg);
      svgEl("text", { class: "vf-ptitle", x: PM.left + 4, y: 11 }, svg)
        .textContent = `lines end at multiples of ${X} (${P.widths[0]}, ${P.widths[1]}, …, ${P.widths[P.widths.length - 1]})`;
      if (last)
        svgEl("text", { class: "vf-axislabel", x: PM.left + iw / 2, y: H - 3, "text-anchor": "middle" }, svg)
          .textContent = "characters on line (panels aligned at their line ends)";

      const guide = svgEl("line", { class: "vf-guide", y1: PM.top, y2: PM.top + ih, opacity: 0 }, svg);
      for (const s of shown) {
        const m = P.series[s.key].mean;
        svgEl("path", { d: m.map((v, i) => `${i ? "L" : "M"}${x(P.counts[i]).toFixed(1)},${y(v).toFixed(1)}`).join(""),
                        fill: "none", stroke: s.color, "stroke-width": s.dashed ? 1.5 : 1.8, "stroke-linejoin": "round",
                        "stroke-dasharray": s.dashed ? "5 3" : "none" }, svg);
      }
      const dots = shown.map(s => svgEl("circle", { r: 3, fill: s.color, stroke: "#fff", "stroke-width": 1.5, opacity: 0 }, svg));
      const hit = svgEl("rect", { x: PM.left, y: PM.top, width: iw, height: ih, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", e => {
        if (!shown.length) return;
        const r = svg.getBoundingClientRect();
        const c = Math.min(Math.max(Math.round((e.clientX - r.left - PM.left) / iw * U_MAX * X), 1), N);
        const i = c - 1;
        guide.setAttribute("x1", x(c)); guide.setAttribute("x2", x(c)); guide.setAttribute("opacity", 1);
        shown.forEach((s, k) => { dots[k].setAttribute("cx", x(c)); dots[k].setAttribute("cy", y(P.series[s.key].mean[i])); dots[k].setAttribute("opacity", 1); });
        const end = P.widths.includes(c) ? " (a line can end here)" : "";
        showTip(`multiples of ${X}: ${c} characters on line${end}<br>` + shown.map(s =>
          `<span style="color:${s.color}">&#9679;</span> ${s.label}: ${fmt(P.series[s.key].mean[i])} ± ${fmt(P.series[s.key].sem[i])}`).join("<br>"),
          x(c), div.offsetTop + PM.top + ih + 6, Wpx);
      });
      hit.addEventListener("pointerleave", () => { guide.setAttribute("opacity", 0); dots.forEach(d => d.setAttribute("opacity", 0)); hideTip(); });
    });

    // ── summary: mean log-odds jump into a line end, per factor ──
    summaryDiv.innerHTML = "";
    const SH = SM.top + panels.length * SUM_ROW + SM.bottom;
    const svg = svgEl("svg", { width: Wpx, height: SH }, summaryDiv);
    const iw = Wpx - SM.left - SM.right;
    const x = v => SM.left + Math.max(v, 0) / jumpMax * iw;
    const rowY = j => SM.top + (j + 0.5) * SUM_ROW;
    for (let v = 0; v <= jumpMax + 1e-9; v += 0.5) {
      svgEl("line", { class: "vf-grid", x1: x(v), x2: x(v), y1: SM.top, y2: SM.top + panels.length * SUM_ROW }, svg);
      if (Math.abs(v - Math.round(v)) < 1e-9)
        svgEl("text", { class: "vf-tick", x: x(v), y: SM.top + panels.length * SUM_ROW + 14, "text-anchor": "middle" }, svg).textContent = v;
    }
    svgEl("line", { class: "vf-axis", x1: SM.left, x2: SM.left + iw, y1: SM.top + panels.length * SUM_ROW, y2: SM.top + panels.length * SUM_ROW }, svg);
    svgEl("text", { class: "vf-axislabel", x: SM.left + iw / 2, y: SH - 4, "text-anchor": "middle" }, svg)
      .textContent = "log-odds at the line end minus one character earlier";
    panels.forEach((P, j) => {
      svgEl("text", { class: "vf-tick", x: SM.left - 8, y: rowY(j), "text-anchor": "end", "dominant-baseline": "middle" }, svg)
        .textContent = `X = ${P.factor}`;
      const vals = shown.map(s => P.series[s.key].jump);
      if (vals.length > 1)
        svgEl("line", { stroke: "#ddd", "stroke-width": 2, x1: x(Math.min(...vals)), x2: x(Math.max(...vals)), y1: rowY(j), y2: rowY(j) }, svg);
      // draw in reverse data order so "nothing" sits on top of the control it overlaps
      for (const s of [...shown].reverse()) {
        const v = P.series[s.key].jump;
        svgEl("circle", s.dashed
          ? { cx: x(v), cy: rowY(j), r: 6, fill: "#fff", stroke: s.color, "stroke-width": 2 }
          : { cx: x(v), cy: rowY(j), r: 4.5, fill: s.color }, svg);
      }
      const hit = svgEl("rect", { x: 0, y: rowY(j) - SUM_ROW / 2, width: Wpx, height: SUM_ROW, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", e => {
        if (!shown.length) return;
        const r = svg.getBoundingClientRect();
        showTip(`lines end at multiples of ${P.factor}: mean log-odds jump<br>` + shown.map(s =>
          `<span style="color:${s.color}">&#9679;</span> ${s.label}: ${P.series[s.key].jump.toFixed(2)}`).join("<br>"),
          e.clientX - r.left, summaryDiv.offsetTop + rowY(j) + 12, Wpx);
      });
      hit.addEventListener("pointerleave", hideTip);
    });
  }

  let lastW = 0;
  new ResizeObserver(() => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; draw(); } }).observe(el);
  draw();
}
