// doc-tiling-panel.js — dependency-free widget for the "tiling latents on a real
// document" figure. Two stacked panes sharing one x-axis:
//
// Top (SVG): p(latent fires | character count) tuning curves, one per latent —
// the same curves as the char-count-tiling figure, in the same colors.
// Bottom: a single fixed-width document rendered in a monospace font, sized so
// that character column c of the text sits exactly under x = c on the plot above.
// Each token is a <span>; selecting a latent tints the tokens where it fires
// (opacity proportional to activation). With nothing selected, every token is
// tinted by whichever latent fires most strongly on it — the "tiling" view.
//
// The alignment is deliberate but slightly imperfect: a tuning-curve value at
// count c describes tokens whose text *ends* at column c (count = characters up
// to and including the token), so a token's colored span sits just left of the
// x-position where its count is plotted.
//
// Host page provides nothing; data comes inline via config.data (standalone
// builds, where the host sandbox may forbid fetch) or is fetched from config.src.

const CSS = `
.char-doc { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #2a2a2a; }
.char-doc .cd-plot svg { display: block; }
.char-doc .cd-axis { stroke: #bbb; stroke-width: 1; }
.char-doc .cd-tick { fill: #888; font-size: 10px; }
.char-doc .cd-axislabel { fill: #555; font-size: 11px; }
.char-doc path.cd-curve { fill: none; cursor: pointer; }
.char-doc .cd-guide { stroke: #999; stroke-width: 1; stroke-dasharray: 3 3; opacity: 0; }
.char-doc .cd-docwrap { position: relative; }
.char-doc .cd-doc { font-family: 'SF Mono', 'Menlo', 'Consolas', 'DejaVu Sans Mono', monospace; white-space: pre; line-height: 1.45; color: #333; }
.char-doc .cd-doc span { border-radius: 2px; }
.char-doc .cd-doc span:hover { outline: 1px solid rgba(0,0,0,0.35); }
.char-doc .cd-tip { position: absolute; pointer-events: none; background: rgba(20,20,20,0.85); color: #fff; font-size: 11px; padding: 3px 6px; border-radius: 4px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.char-doc .cd-controls { padding: 12px 6px 4px; margin-top: 10px; border-top: 1px solid #eee; }
.char-doc .cd-btns { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 12px; margin-bottom: 8px; }
.char-doc .cd-caption { color: #888; }
.char-doc .cd-btns button { font: inherit; font-size: 12px; padding: 3px 9px; border: 1px solid #ccc; border-radius: 5px; background: #fff; cursor: pointer; color: #333; }
.char-doc .cd-btns button:hover { background: #f2f2f2; }
.char-doc .cd-chips { display: flex; flex-wrap: wrap; gap: 6px; }
/* constant border-width and font-weight across states so selecting never resizes a chip */
.char-doc .cd-chip { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 6px 11px; border: 2px solid #d8d8d8; border-radius: 4px; background: #fff; cursor: pointer; color: #555; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,0.08); transition: box-shadow .12s ease, border-color .12s ease, transform .04s ease; }
.char-doc .cd-chip:hover { box-shadow: 0 2px 7px rgba(0,0,0,0.16); border-color: #b0b0b0; }
.char-doc .cd-chip:active { transform: translateY(1px); }
.char-doc .cd-chip .cd-sw { width: 12px; height: 12px; border-radius: 2px; flex: 0 0 auto; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.15); opacity: 0.5; }
.char-doc .cd-chip.cd-sel { color: #111; box-shadow: 0 2px 8px rgba(0,0,0,0.18); }
.char-doc .cd-chip.cd-sel .cd-sw { opacity: 1; }
`;

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const { doc_width, char_counts, latents, tokens, token_counts } = data;
  const n = latents.length;
  const nTok = tokens.length;

  if (!document.querySelector("style[data-char-doc]")) {
    const style = document.createElement("style");
    style.dataset.charDoc = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("char-doc");
  el.innerHTML = `
    <div class="cd-plot"></div>
    <div class="cd-docwrap">
      <div class="cd-doc"></div>
      <div class="cd-tip"></div>
    </div>
    <div class="cd-controls">
      <div class="cd-btns">
        <span class="cd-caption">latents (click to highlight one; none selected &rarr; each token colored by its strongest latent):</span>
        <button class="cd-clear">Clear selection</button>
      </div>
      <div class="cd-chips"></div>
    </div>`;

  const plotDiv = el.querySelector(".cd-plot");
  const docDiv = el.querySelector(".cd-doc");
  const tip = el.querySelector(".cd-tip");
  const docWrap = el.querySelector(".cd-docwrap");
  const css = (c, a) => a === undefined ? `rgb(${c[0]},${c[1]},${c[2]})` : `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  // per-latent token -> activation maps, plus each latent's max activation on the doc
  const actMaps = latents.map(L => new Map(L.fires));
  const maxActs = latents.map(L => Math.max(...L.fires.map(f => f[1]), 1e-9));
  // per-token winner (strongest activation across all latents) for the tiling view
  const winner = new Array(nTok).fill(-1), winnerAct = new Array(nTok).fill(0);
  latents.forEach((L, i) => {
    for (const [t, a] of L.fires) if (a > winnerAct[t]) { winnerAct[t] = a; winner[t] = i; }
  });

  // ---- shared state ----
  // data.highlight (a latent id) pre-selects that latent on load
  let selected = data.highlight != null ? latents.findIndex(L => L.id === data.highlight) : null;
  if (selected === -1) selected = null;

  // ============================ DOCUMENT ============================
  // One <span> per token (split across lines if the token contains a newline),
  // built once; only backgrounds change on selection. Character columns align
  // with the plot because both use the same measured monospace advance.
  const tokenSpans = Array.from({ length: nTok }, () => []);
  {
    let line = document.createElement("div");
    docDiv.appendChild(line);
    for (let t = 0; t < nTok; t++) {
      const parts = tokens[t].split("\n");
      for (let j = 0; j < parts.length; j++) {
        if (j > 0) { line = document.createElement("div"); docDiv.appendChild(line); }
        if (parts[j].length === 0) continue;
        const span = document.createElement("span");
        span.textContent = parts[j];
        span.dataset.t = t;
        line.appendChild(span);
        tokenSpans[t].push(span);
      }
    }
  }

  // measured advance of one monospace character at the current font size
  function measureCharW() {
    const probe = document.createElement("span");
    probe.textContent = "0".repeat(50);
    probe.style.visibility = "hidden";
    docDiv.firstChild.appendChild(probe);
    const w = probe.getBoundingClientRect().width / 50;
    probe.remove();
    return w;
  }

  // ============================ TOP PLOT (SVG) ============================
  const GUT = 40;                      // left gutter for y-axis ticks; document is padded to match
  const H = 150, mt = 10, mb = 34;     // deliberately short plot
  const svgNS = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  let paths = [], guide = null;

  function buildPlot(charW) {
    const W = GUT + doc_width * charW + 14;   // right pad so the last tick label isn't clipped
    const sx = c => GUT + c * charW;   // count c = right edge of character column c
    const sy = p => (H - mb) - p * (H - mb - mt);
    plotDiv.innerHTML = "";
    const svg = mk("svg", { width: W, height: H });

    svg.appendChild(mk("line", { class: "cd-axis", x1: GUT, y1: H - mb, x2: sx(doc_width), y2: H - mb }));
    svg.appendChild(mk("line", { class: "cd-axis", x1: GUT, y1: mt, x2: GUT, y2: H - mb }));
    for (const p of [0, 0.5, 1]) {
      const y = sy(p);
      svg.appendChild(mk("line", { class: "cd-axis", x1: GUT - 4, y1: y, x2: GUT, y2: y }));
      const t = mk("text", { class: "cd-tick", x: GUT - 7, y: y + 3, "text-anchor": "end" }); t.textContent = p.toFixed(1); svg.appendChild(t);
    }
    for (let c = 0; c <= doc_width; c += 25) {
      const x = sx(c);
      svg.appendChild(mk("line", { class: "cd-axis", x1: x, y1: H - mb, x2: x, y2: H - mb + 4 }));
      const t = mk("text", { class: "cd-tick", x, y: H - mb + 15, "text-anchor": "middle" }); t.textContent = c; svg.appendChild(t);
    }
    const xl = mk("text", { class: "cd-axislabel", x: sx(doc_width / 2), y: H - 4, "text-anchor": "middle" });
    xl.textContent = "Character count since line start"; svg.appendChild(xl);
    const yl = mk("text", { class: "cd-axislabel", x: 10, y: (mt + H - mb) / 2, "text-anchor": "middle", transform: `rotate(-90 10 ${(mt + H - mb) / 2})` });
    yl.textContent = "p(fires)"; svg.appendChild(yl);

    paths = latents.map((L, i) => {
      const d = char_counts.map((c, k) => `${k ? "L" : "M"}${sx(c).toFixed(1)} ${sy(L.p[k]).toFixed(1)}`).join(" ");
      const path = mk("path", { class: "cd-curve", d, stroke: css(L.color) });
      path.addEventListener("click", () => toggle(i));
      svg.appendChild(path);
      return path;
    });

    guide = mk("line", { class: "cd-guide", x1: 0, y1: mt, x2: 0, y2: H - mb });
    svg.appendChild(guide);
    plotDiv.appendChild(svg);
    return sx;
  }

  function stylePlot() {
    const any = selected !== null;
    paths.forEach((path, i) => {
      path.setAttribute("stroke-opacity", any ? (i === selected ? 1 : 0.1) : 0.85);
      path.setAttribute("stroke-width", i === selected ? 2.4 : (any ? 1.1 : 1.4));
    });
  }

  // ---- token backgrounds driven by state ----
  function styleTokens() {
    for (let t = 0; t < nTok; t++) {
      let bg = "";
      if (selected !== null) {
        const a = actMaps[selected].get(t);
        if (a !== undefined) bg = css(latents[selected].color, 0.18 + 0.62 * a / maxActs[selected]);
      } else if (winner[t] >= 0) {
        bg = css(latents[winner[t]].color, 0.15 + 0.5 * winnerAct[t] / maxActs[winner[t]]);
      }
      for (const s of tokenSpans[t]) s.style.background = bg;
    }
  }

  // ---- hover: tooltip + vertical guide at the token's count on the plot ----
  let sx = null;
  docDiv.addEventListener("pointerover", e => {
    const t = e.target.dataset?.t;
    if (t === undefined) return;
    const ti = +t;
    const shown = selected !== null ? selected : winner[ti];
    let txt = `count = ${token_counts[ti]}`;
    if (shown >= 0) {
      const a = actMaps[shown].get(ti);
      txt += ` &middot; latent ${latents[shown].id} ${a !== undefined ? `a=${a}` : "silent"}`;
    }
    const r = docWrap.getBoundingClientRect(), rs = e.target.getBoundingClientRect();
    tip.innerHTML = txt;
    tip.style.left = (rs.left + rs.width / 2 - r.left) + "px";
    tip.style.top = (rs.top - r.top) + "px";
    tip.style.opacity = 1;
    if (sx && guide) { const x = sx(token_counts[ti]); guide.setAttribute("x1", x); guide.setAttribute("x2", x); guide.style.opacity = 1; }
  });
  docDiv.addEventListener("pointerout", () => { tip.style.opacity = 0; if (guide) guide.style.opacity = 0; });

  // ============================ CONTROL PANEL ============================
  const chipsWrap = el.querySelector(".cd-chips");
  const chips = latents.map((L, i) => {
    const chip = document.createElement("span"); chip.className = "cd-chip";
    chip.innerHTML = `<span class="cd-sw" style="background:${css(L.color)}"></span>latent ${L.id}`;
    chip.addEventListener("click", () => toggle(i));
    chipsWrap.appendChild(chip); return chip;
  });
  function styleChips() {
    chips.forEach((c, i) => {
      const sel = i === selected;
      c.classList.toggle("cd-sel", sel);
      c.style.borderColor = sel ? css(latents[i].color) : "";
    });
  }
  el.querySelector(".cd-clear").addEventListener("click", () => { selected = null; update(); });

  function toggle(i) { selected = (selected === i) ? null : i; update(); }
  function update() { styleChips(); stylePlot(); styleTokens(); }

  // ---- layout: pick the font size so doc_width characters fill the available
  // width, then rebuild the plot with the measured advance so columns align ----
  let lastW = 0;
  function layout() {
    const avail = el.clientWidth;
    if (!avail || avail === lastW) return;
    lastW = avail;
    docDiv.style.paddingLeft = GUT + "px";
    // binary-search-free sizing: measure the advance ratio once at 100px, solve for font size
    docDiv.style.fontSize = "100px";
    const ratio = measureCharW() / 100;
    // config.minFontSize (default 7) floors the text size; below the floor the figure
    // overflows its container horizontally. The blog build passes 0 so it always fits.
    const fs = Math.min(15, Math.max(config.minFontSize ?? 7, (avail - GUT - 14) / doc_width / ratio));
    docDiv.style.fontSize = (Math.floor(fs * 100) / 100) + "px";   // round down so rounding never overflows
    sx = buildPlot(measureCharW());
    stylePlot();
  }
  new ResizeObserver(layout).observe(el);
  layout(); update();
}
