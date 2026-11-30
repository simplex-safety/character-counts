// tiling-grid-panel.js — dependency-free SVG widget for the L0-vs-dictionary-size
// tuning-curve grid figure. Renders a 2x3 grid of small-multiple panels (rows = SAE
// dictionary size, the `width` field in the data; columns
// = low/medium/high average L0), each showing p(latent fires | character count)
// tuning curves for the character-count-tiling latents of one gemma-scope SAE.
//
// Interactivity is deliberately subtle: one curve per panel is selected — black and
// slightly thicker, while the panel's other curves fade to grey. Each panel starts
// with its `highlight` latent selected (chosen so the two highlighted latents in a
// column have similar receptive fields across the two dictionary sizes); clicking a curve
// moves the selection, and clicking the selected curve again or the panel background
// clears it (all curves black). Hovering shows the latent id.
//
// Layout: always the 2x3 grid (the comparison is across rows and columns), with each
// panel's SVG redrawn at its true pixel size whenever the figure's width changes, so
// text stays at its nominal size and only the plot area shrinks. Narrow panels get a
// two-line title and sparser x ticks; one shared x-axis label sits below the grid.
//
// Host page provides nothing; data comes inline via config.data (standalone builds,
// where the host sandbox may forbid fetch) or is fetched from config.src.

const CSS = `
.tiling-grid { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; position: relative; }
.tiling-grid .tg-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px 10px; }
.tiling-grid svg { display: block; overflow: visible; }
.tiling-grid path.tg-curve { fill: none; cursor: pointer; }
.tiling-grid .tg-axis { stroke: #bbb; stroke-width: 1; }
.tiling-grid .tg-tick { fill: #888; font-size: 10px; }
.tiling-grid .tg-axislabel { fill: #555; font-size: 11px; }
.tiling-grid .tg-title { fill: #333; font-size: 12px; font-weight: 600; }
.tiling-grid .tg-nlat { fill: #888; font-size: 10.5px; }
.tiling-grid .tg-xlabel { text-align: center; color: #555; font-size: 11px; margin-top: 2px; }
.tiling-grid .tg-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
`;

const INK = "#1a1a1a";     // default / selected curve color
const FADED = "#c9c9c9";   // non-selected curves when a selection is active

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { count_range, panels } = data;   // panels: 2x3 nested array

  if (!document.querySelector("style[data-tiling-grid]")) {
    const style = document.createElement("style");
    style.dataset.tilingGrid = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("tiling-grid");
  el.innerHTML = `<div class="tg-grid"></div><div class="tg-xlabel">Character count since line start</div><div class="tg-tip"></div>`;
  const grid = el.querySelector(".tg-grid");
  const tip = el.querySelector(".tg-tip");

  const [cMin, cMax] = count_range;
  const svgNS = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

  // per-panel selected latent index (null = none); kept across re-renders
  const selection = panels.map(row => row.map(P => {
    const i = P.latents.findIndex(L => L.id === P.highlight);
    return i < 0 ? null : i;
  }));

  function render() {
    grid.textContent = "";
    // all panels share one width (equal grid columns), measured from the first cell
    const GAP = 10;
    const VW = Math.max(Math.floor((grid.clientWidth - 2 * GAP) / 3), 90);
    const narrow = VW < 290;   // full one-line title no longer fits
    // Identical plot-area size in every panel (SVG height varies only by the
    // bottom-row tick margin); edge-only tick labels (left column gets y ticks,
    // bottom row gets x ticks).
    const ml = 38, mr = 6, mt = narrow ? 40 : 24, mbBottom = 20, mbInner = 8;
    const PW = VW - ml - mr;
    const PH = Math.round(Math.min(Math.max(PW * 0.6, 80), 175));
    const xticks = PW < 130 ? [40, 80, 120] : [20, 60, 100, 140];

    panels.forEach((row, r) => row.forEach((P, c) => {
      const bottom = r === panels.length - 1, left = c === 0;
      const mb = bottom ? mbBottom : mbInner;
      const VH = mt + PH + mb;
      const sx = v => ml + (v - cMin) / (cMax - cMin) * PW;
      const sy = p => (VH - mb) - p * PH;
      const svg = mk("svg", { width: VW, height: VH, viewBox: `0 0 ${VW} ${VH}` });

      svg.appendChild(mk("line", { class: "tg-axis", x1: ml, y1: VH - mb, x2: VW - mr, y2: VH - mb }));
      svg.appendChild(mk("line", { class: "tg-axis", x1: ml, y1: mt, x2: ml, y2: VH - mb }));
      for (let p = 0; p <= 1.0001; p += 0.5) {
        const y = sy(p);
        svg.appendChild(mk("line", { class: "tg-axis", x1: ml - 3, y1: y, x2: ml, y2: y }));
        if (left) {
          const t = mk("text", { class: "tg-tick", x: ml - 6, y: y + 3, "text-anchor": "end" });
          t.textContent = p.toFixed(1); svg.appendChild(t);
        }
      }
      for (const v of xticks) {
        const x = sx(v);
        svg.appendChild(mk("line", { class: "tg-axis", x1: x, y1: VH - mb, x2: x, y2: VH - mb + 3 }));
        if (bottom) {
          const t = mk("text", { class: "tg-tick", x, y: VH - mb + 14, "text-anchor": "middle" });
          t.textContent = v; svg.appendChild(t);
        }
      }
      if (left) {
        const yl = mk("text", { class: "tg-axislabel", x: 9, y: mt + PH / 2, "text-anchor": "middle",
                                transform: `rotate(-90 9 ${mt + PH / 2})`, style: PH < 100 ? "font-size:10px" : "" });
        yl.textContent = "p(fires | count)"; svg.appendChild(yl);
      }

      const title = mk("text", { class: "tg-title", x: narrow ? 0 : ml, y: 14 });
      title.textContent = narrow ? `${P.width}, L0 = ${P.l0}` : `dictionary size ${P.width}, L0 = ${P.l0}`;
      svg.appendChild(title);
      const nl = narrow ? mk("text", { class: "tg-nlat", x: 0, y: 27 })
                        : mk("text", { class: "tg-nlat", x: VW - mr, y: 14, "text-anchor": "end" });
      nl.textContent = `${P.latents.length} latents`; svg.appendChild(nl);

      // ---- per-panel selection: click a curve to grey out the panel's others ----
      // Visible curves live in one group and invisible wide "hit" copies (the actual
      // click/hover targets, since a ~1.4px stroke is too thin to hit) in a group above,
      // so re-stacking the selected visible curve never covers the hit paths.
      const curveG = mk("g", {}), hitG = mk("g", {});
      svg.appendChild(curveG); svg.appendChild(hitG);
      const paths = P.latents.map(L => {
        const d = P.char_counts.map((v, k) => `${k ? "L" : "M"}${sx(v).toFixed(1)} ${sy(L.p[k]).toFixed(1)}`).join(" ");
        const path = mk("path", { class: "tg-curve", d, "pointer-events": "none" });
        curveG.appendChild(path);
        const hit = mk("path", { class: "tg-curve", d, stroke: "transparent", "stroke-width": 6 });
        hitG.appendChild(hit);
        return { path, hit };
      });
      function style() {
        const selected = selection[r][c];
        paths.forEach(({ path }, i) => {
          const sel = i === selected;
          path.setAttribute("stroke", selected === null || sel ? INK : FADED);
          path.setAttribute("stroke-width", sel ? 2.4 : 1.4);
          path.setAttribute("stroke-opacity", selected === null ? 0.75 : 1);
          if (sel) curveG.appendChild(path);   // re-append so the selected curve draws on top
        });
      }
      style();

      P.latents.forEach((L, i) => {
        const hit = paths[i].hit;
        hit.addEventListener("click", ev => {
          ev.stopPropagation();
          selection[r][c] = selection[r][c] === i ? null : i;
          style();
        });
        hit.addEventListener("pointerenter", () => {
          tip.textContent = `latent ${L.id}`;
          tip.style.opacity = 1;
        });
        hit.addEventListener("pointermove", ev => {
          const box = el.getBoundingClientRect();
          tip.style.left = `${ev.clientX - box.left}px`;
          tip.style.top = `${ev.clientY - box.top}px`;
        });
        hit.addEventListener("pointerleave", () => { tip.style.opacity = 0; });
      });
      svg.addEventListener("click", () => { selection[r][c] = null; style(); });

      grid.appendChild(svg);
    }));
  }

  // redraw only when the width changes (the height follows from it)
  let lastW = 0;
  new ResizeObserver(() => {
    const w = grid.clientWidth;
    if (!w || Math.abs(w - lastW) < 1) return;
    lastW = w; render();
  }).observe(grid);
}
