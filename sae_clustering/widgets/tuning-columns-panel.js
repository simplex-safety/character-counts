// tuning-columns-panel.js — curves-only widget for the manual-vs-community comparison.
// Top: p(latent fires | character count) tuning curves for every latent in the union
// of the two sets (SVG, short). Bottom: latent chips in three labeled columns —
// community only (left), in both sets (middle), reference set only (right) — each column
// ordered by preferred character count. Clicking a chip or a curve highlights that
// latent everywhere. Curves and chips are colored by set membership. Styling matches
// the char-count-document and char-count-tiling figures (system sans, gray axes,
// rounded chips with a soft shadow). No Three.js, no centroids.
//
// Data: the gemma-2-9b-tiling-sets.json written by tiling_sets.py (each latent
// has id, set ∈ {both, manual, community}, color, p, preferred, nmi, freq).

const SET_COLOR = { community: "#eb6834", both: "#1baf7a", manual: "#2a78d6" };
const SET_LABEL = { community: "community only", both: "in both sets", manual: "reference set only" };
const ORDER = ["community", "both", "manual"];

const CSS = `
.tc { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.tc .tc-curves { width: 100%; height: 200px; }
.tc .tc-curves svg { width: 100%; height: 100%; display: block; }
.tc path.tc-curve { fill: none; cursor: pointer; stroke-linejoin: round; }
.tc .tc-axis { stroke: #bbb; stroke-width: 1; }
.tc .tc-tick { fill: #888; font-size: 10px; }
.tc .tc-axislabel { fill: #555; font-size: 11px; }
.tc .tc-controls { padding: 10px 6px 4px; margin-top: 6px; border-top: 1px solid #eee; }
.tc .tc-btns { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 12px; margin-bottom: 8px; }
.tc .tc-caption { color: #888; }
.tc .tc-btns button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #333; }
.tc .tc-btns button:hover { background: #f2f2f2; }
/* minmax(0, ...) so the columns always fit the frame width (no horizontal scrollbar in a fixed-size embed) */
.tc .tc-cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 3fr) minmax(0, 1fr); gap: 0 1.4rem; align-items: start; }
.tc .tc-colhead { display: flex; align-items: center; gap: 7px; font-size: 12px; color: #555; padding-bottom: 6px; border-bottom: 1px solid #eee; margin-bottom: 6px; }
.tc .tc-colhead .tc-sw { opacity: 1; }
.tc .tc-colhead .tc-n { color: #888; margin-left: auto; }
.tc .tc-chips { display: flex; flex-wrap: wrap; gap: 6px; }
/* constant border-width and font-weight across states so selecting never resizes a chip */
.tc .tc-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 6px 11px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #555; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.tc .tc-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.tc .tc-chip:active { transform: translateY(1px); }
.tc .tc-sw { width: 12px; height: 12px; border-radius: 2px; flex: 0 0 auto; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.15); opacity: 0.5; }
.tc .tc-chip.tc-sel { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.18); }
.tc .tc-chip.tc-sel .tc-sw { opacity: 1; }
.tc .tc-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity .08s; left: 50%; top: 8px; transform: translate(-50%, 0); z-index: 3; }
@media (max-width: 600px) { .tc .tc-cols { grid-template-columns: 1fr; gap: 1rem; } }
`;

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { char_counts, latents } = data;
  if (!document.querySelector("style[data-tuning-columns]")) {
    const style = document.createElement("style");
    style.dataset.tuningColumns = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }
  el.classList.add("tc");
  el.innerHTML = `
    <div class="tc-curves"></div>
    <div class="tc-tip"></div>
    <div class="tc-controls">
      <div class="tc-btns">
        <span class="tc-caption">latents (click a latent or a curve to highlight it):</span>
        <button class="tc-clear">Clear selection</button>
      </div>
      <div class="tc-cols"></div>
    </div>`;

  const cMin = Math.min(...char_counts), cMax = Math.max(...char_counts);
  let selected = null;       // index into latents
  const colorOf = L => SET_COLOR[L.set];

  // ---- curves ----
  const curvesDiv = el.querySelector(".tc-curves");
  const tip = el.querySelector(".tc-tip");
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  curvesDiv.appendChild(svg);
  const mk = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  let paths = [];
  const tipText = L => `latent ${L.id} · ${SET_LABEL[L.set]} · preferred count ${L.preferred} · NMI ${L.nmi.toFixed(2)} · freq ${L.freq.toFixed(3)}`;
  const showTip = L => { tip.textContent = tipText(L); tip.style.opacity = 1; };
  const hideTip = () => { tip.style.opacity = 0; };

  function buildCurves() {
    const VW = Math.max(curvesDiv.clientWidth, 200), VH = Math.max(curvesDiv.clientHeight, 120);
    const ml = 46, mr = 12, mt = 10, mb = 36;
    const sx = c => ml + (c - cMin) / (cMax - cMin) * (VW - ml - mr);
    const sy = p => (VH - mb) - p * (VH - mb - mt);
    svg.setAttribute("viewBox", `0 0 ${VW} ${VH}`);
    svg.textContent = "";
    svg.appendChild(mk("line", { class: "tc-axis", x1: ml, y1: VH - mb, x2: VW - mr, y2: VH - mb }));
    svg.appendChild(mk("line", { class: "tc-axis", x1: ml, y1: mt, x2: ml, y2: VH - mb }));
    for (let p = 0; p <= 1.0001; p += 0.5) {
      const y = sy(p);
      svg.appendChild(mk("line", { class: "tc-axis", x1: ml - 4, y1: y, x2: ml, y2: y }));
      const t = mk("text", { class: "tc-tick", x: ml - 7, y: y + 3, "text-anchor": "end" }); t.textContent = p.toFixed(1); svg.appendChild(t);
    }
    const xstep = [10, 20, 40, 50, 100].find(s => (cMax - cMin) / s * 34 <= VW - ml - mr) ?? 100;
    for (let c = Math.ceil(cMin / xstep) * xstep; c <= cMax; c += xstep) {
      const x = sx(c);
      svg.appendChild(mk("line", { class: "tc-axis", x1: x, y1: VH - mb, x2: x, y2: VH - mb + 4 }));
      const t = mk("text", { class: "tc-tick", x, y: VH - mb + 16, "text-anchor": "middle" }); t.textContent = c; svg.appendChild(t);
    }
    const xl = mk("text", { class: "tc-axislabel", x: (ml + VW - mr) / 2, y: VH - 3, "text-anchor": "middle" });
    xl.textContent = "Character count since line start"; svg.appendChild(xl);
    const yl = mk("text", { class: "tc-axislabel", x: 12, y: (mt + VH - mb) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(mt + VH - mb) / 2})` });
    yl.textContent = "p(latent fires | char count)"; svg.appendChild(yl);
    paths = latents.map((L, i) => {
      const d = char_counts.map((c, k) => `${k ? "L" : "M"}${sx(c).toFixed(1)} ${sy(L.p[k]).toFixed(1)}`).join(" ");
      const path = mk("path", { class: "tc-curve", d });
      path.addEventListener("click", () => toggle(i));
      path.addEventListener("pointerenter", () => showTip(L));
      path.addEventListener("pointerleave", hideTip);
      svg.appendChild(path);
      return path;
    });
    styleCurves();
  }
  function styleCurves() {
    const any = selected !== null;
    paths.forEach((path, i) => {
      const sel = i === selected;
      path.setAttribute("stroke", colorOf(latents[i]));
      path.setAttribute("stroke-opacity", any ? (sel ? 1 : 0.13) : 0.85);
      path.setAttribute("stroke-width", sel ? 2.6 : (any ? 1.1 : 1.5));
      if (sel) svg.appendChild(path);   // draw the selected curve on top
    });
  }
  let lastW = 0;
  new ResizeObserver(() => { const w = curvesDiv.clientWidth; if (Math.abs(w - lastW) < 2) return; lastW = w; buildCurves(); }).observe(curvesDiv);

  // ---- three labeled chip columns ----
  const cols = el.querySelector(".tc-cols");
  const chips = new Array(latents.length);
  for (const set of ORDER) {
    const members = latents.map((L, i) => [L, i]).filter(([L]) => L.set === set).sort((a, b) => a[0].preferred - b[0].preferred);
    const col = document.createElement("div"); col.className = "tc-col";
    col.innerHTML = `<div class="tc-colhead"><span class="tc-sw" style="background:${SET_COLOR[set]}"></span>${SET_LABEL[set]}<span class="tc-n">${members.length}</span></div><div class="tc-chips"></div>`;
    const wrap = col.querySelector(".tc-chips");
    for (const [L, i] of members) {
      const chip = document.createElement("span"); chip.className = "tc-chip";
      chip.innerHTML = `<span class="tc-sw" style="background:${SET_COLOR[set]}"></span>latent ${L.id}`;
      chip.title = tipText(L);
      chip.addEventListener("click", () => toggle(i));
      wrap.appendChild(chip); chips[i] = chip;
    }
    cols.appendChild(col);
  }
  function styleChips() {
    chips.forEach((chip, i) => {
      chip.classList.toggle("tc-sel", i === selected);
      chip.style.borderColor = i === selected ? colorOf(latents[i]) : "";
    });
  }

  el.querySelector(".tc-clear").addEventListener("click", () => { selected = null; update(); });
  function toggle(i) { selected = (selected === i) ? null : i; update(); }
  function update() { styleChips(); styleCurves(); }
  update();
}
