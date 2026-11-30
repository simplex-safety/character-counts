// wrapped-widths-panel.js — dependency-free widget for the pedagogical
// "documents wrapped to different widths" figure. Three side-by-side panels,
// each a different Gutenberg paragraph wrapped to a different fixed line width,
// rendered in a monospace font. Each gemma-2-9b token is a <span> on a white
// background with a thin hairline marking its boundaries; hovering a token shows
// its character count since the start of the line (measured at the end of the
// token, matching the activation harvests). Each panel's wrap width is marked by
// a dashed vertical rule at the right edge and a downward-opening bracket with a
// "document width X" label along the top, both in the same accent color.
//
// A slider below the panels highlights every token with a given character count
// across all three documents — the equivalence class of tokens that a count
// centroid averages over. Clicking a token jumps the slider to its count.
// Newline tokens render as a muted ↵ at the end of each line with count "n/a",
// and are excluded from the classes (the harvests exclude them from centroids).
// If the data carries per-token newline probabilities (panel.nl_probs — the
// probability the model assigned to that token itself being a newline, given
// the context before it; harvested by wrapped_widths.py), a checkbox tints every
// token's background white→red with that probability and appends it to the
// hover tooltip. ↵ tokens light up where the model predicted the break.
//
// Host page provides nothing; data comes inline via config.data (standalone
// builds, where the host sandbox may forbid fetch) or is fetched from config.src.

// Design tokens of the site that hosts the figure: Commit Mono carries all
// small meta text there (kicker, bylines, buttons) and is the site's code
// face, so both the documents and the figure chrome use it; the width
// indicators take the Result-post tag red, the count highlight the Editorial
// tag blue, and inks are the site's black at its muted/faint alphas. The host
// HTML loads Commit Mono from the same fontsource CSS as the site template;
// the stack falls back to system mono.
const FONT_MONO = "'Commit Mono', ui-monospace, 'SF Mono', Menlo, Monaco, monospace";
const ACCENT = "rgba(204,59,46,0.75)";  // --tag-result #cc3b2e
const HL = "47,111,206";                // --tag-editorial #2f6fce (rgb triple)
const PROB = "204,59,46";               // newline-prob fill: white -> result red, alpha = p

const CSS = `
.wrap-widths { font-family: ${FONT_MONO}; color: #1a1a1a; }
.wrap-widths .ww-panels { position: relative; display: flex; gap: 36px; align-items: flex-start; justify-content: center; }
.wrap-widths .ww-meas { margin-bottom: 5px; }
.wrap-widths .ww-meas svg { display: block; }
.wrap-widths .ww-docwrap { position: relative; }
.wrap-widths .ww-doc { white-space: pre; line-height: 1.55; color: #1a1a1a; }
.wrap-widths .ww-doc span { border-radius: 1px; background: #fff; box-shadow: inset 0 0 0 0.5px rgba(0,0,0,0.14); }
.wrap-widths .ww-doc span.ww-hl { box-shadow: inset 0 0 0 1.5px rgba(${HL},0.95); background: rgba(${HL},0.08); }
.wrap-widths .ww-doc span:hover { box-shadow: inset 0 0 0 1px rgba(0,0,0,0.5); cursor: pointer; }
.wrap-widths .ww-doc span.ww-nl { color: rgba(0,0,0,0.3); }
.wrap-widths .ww-doc span.ww-nl:hover { cursor: default; }
.wrap-widths .ww-rule { position: absolute; top: 0; bottom: 0; width: 0; border-left: 1.5px dashed ${ACCENT}; pointer-events: none; }
.wrap-widths .ww-tip { position: absolute; pointer-events: none; background: rgba(26,26,26,0.88); color: #fff; font-size: 11px; padding: 3px 7px; white-space: nowrap; opacity: 0; transition: opacity 0.08s; transform: translate(-50%, -130%); z-index: 3; }
.wrap-widths .ww-controls { display: flex; align-items: center; gap: 9px; margin-top: 14px; font-size: 12px; letter-spacing: 0.02em; color: rgba(0,0,0,0.5); }
.wrap-widths .ww-readout { min-width: 2.5em; font-size: 12px; font-variant-numeric: tabular-nums; }
.wrap-widths .ww-readout b { color: rgb(${HL}); font-weight: 700; }
.wrap-widths .ww-nlp { display: flex; align-items: center; gap: 7px; margin-left: 26px; cursor: pointer; }
.wrap-widths .ww-nlp input { accent-color: rgb(${PROB}); margin: 0; width: 12px; height: 12px; cursor: pointer; }
/* hairline track + small square thumb, after the site's squared, flat controls */
.wrap-widths input[type=range] { -webkit-appearance: none; appearance: none; width: 300px; height: 11px; margin: 0; padding: 0; background: transparent; cursor: pointer; }
.wrap-widths input[type=range]::-webkit-slider-runnable-track { height: 1px; background: rgba(0,0,0,0.3); }
.wrap-widths input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 9px; height: 9px; border-radius: 0; background: rgb(${HL}); margin-top: -4px; }
.wrap-widths input[type=range]::-moz-range-track { height: 1px; background: rgba(0,0,0,0.3); }
.wrap-widths input[type=range]::-moz-range-thumb { width: 9px; height: 9px; border: none; border-radius: 0; background: rgb(${HL}); }
`;

export async function mount(el, config) {
  const data = config.data ?? await fetch(config.src).then(r => r.json());
  const panels = data.panels;

  if (!document.querySelector("style[data-wrap-widths]")) {
    const style = document.createElement("style");
    style.dataset.wrapWidths = "";
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  el.classList.add("wrap-widths");
  el.innerHTML = `
    <div class="ww-panels"><div class="ww-tip"></div></div>
    <div class="ww-controls">
      <span>character count</span>
      <input type="range" min="1" step="1">
      <span class="ww-readout"></span>
      <label class="ww-nlp"><input type="checkbox"> <span class="ww-nlp-text"></span></label>
    </div>`;

  const panelsDiv = el.querySelector(".ww-panels");
  const tip = el.querySelector(".ww-tip");

  // ---- build the panels: one <span> per token (split across lines if the token
  // contains a newline), tagged with its character count for the tooltip ----
  // count -> spans across all panels: the equivalence class of tokens a count
  // centroid averages over. Newline-containing tokens are left out (no dataset.c,
  // no tooltip, no highlight) because the harvests exclude them from the centroids.
  const countSpans = new Map();
  const probSpans = [];   // every span (↵ included) with a newline prob attached
  const docDivs = [], ruleDivs = [], measDivs = [];
  for (const p of panels) {
    const panel = document.createElement("div");
    panel.innerHTML = `
      <div class="ww-meas"></div>
      <div class="ww-docwrap"><div class="ww-doc"></div><div class="ww-rule"></div></div>`;
    panelsDiv.appendChild(panel);
    const doc = panel.querySelector(".ww-doc");
    let line = document.createElement("div");
    doc.appendChild(line);
    p.tokens.forEach((tok, t) => {
      const parts = tok.split("\n");
      parts.forEach((part, j) => {
        if (j > 0) {
          // the newline itself: a muted return symbol at the end of the line,
          // count "n/a" on hover, never part of a highlight class
          const nl = document.createElement("span");
          nl.textContent = "↵";
          nl.className = "ww-nl";
          nl.dataset.nl = "1";
          if (p.nl_probs) { nl.dataset.p = p.nl_probs[t]; probSpans.push(nl); }
          line.appendChild(nl);
          line = document.createElement("div");
          doc.appendChild(line);
        }
        if (part.length === 0) return;
        const span = document.createElement("span");
        span.textContent = part;
        if (p.nl_probs) { span.dataset.p = p.nl_probs[t]; probSpans.push(span); }
        line.appendChild(span);
        if (parts.length === 1) {
          const c = p.token_counts[t];
          span.dataset.c = c;
          if (!countSpans.has(c)) countSpans.set(c, []);
          countSpans.get(c).push(span);
        }
      });
    });
    docDivs.push(doc);
    ruleDivs.push(panel.querySelector(".ww-rule"));
    measDivs.push(panel.querySelector(".ww-meas"));
  }

  // ---- count highlight: slider + clear button; clicking a token jumps to its count ----
  const slider = el.querySelector("input[type=range]");
  const readout = el.querySelector(".ww-readout");
  const maxCount = Math.max(...panels.flatMap(p => p.token_counts));
  slider.max = maxCount;
  let hlCount = Math.min(15, maxCount);   // highlighted on load so the idea is visible
  slider.value = hlCount;

  function styleHighlight() {
    for (const [c, spans] of countSpans)
      for (const s of spans) s.classList.toggle("ww-hl", c === hlCount);
    readout.innerHTML = `<b>${hlCount}</b>`;
  }
  slider.addEventListener("input", () => { hlCount = +slider.value; styleHighlight(); });

  // ---- newline-prob overlay: token backgrounds fill white -> red, alpha = p ----
  const nlpBox = el.querySelector(".ww-nlp input");
  el.querySelector(".ww-nlp-text").textContent = `show ${data.model_label || data.model.split("/").pop()} newline probs`;
  if (!panels[0].nl_probs) el.querySelector(".ww-nlp").style.display = "none";
  function styleProbs() {
    const on = nlpBox.checked;
    for (const s of probSpans) s.style.background = on ? `rgba(${PROB},${s.dataset.p})` : "";
  }
  nlpBox.addEventListener("change", styleProbs);

  panelsDiv.addEventListener("click", e => {
    const c = e.target.dataset?.c;
    if (c === undefined) return;
    hlCount = +c;
    slider.value = hlCount;
    styleHighlight();
  });
  styleHighlight();

  // top width indicator: a downward-opening bracket spanning the document width
  // (same color as the right-edge rule) with a "document width X" label above it
  function buildMeasure(measDiv, width, charW) {
    const w = width * charW;
    const H = 27, y = 20, cap = 5;
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("width", w);
    svg.setAttribute("height", H);
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", `M0.75 ${y + cap} L0.75 ${y} L${(w - 0.75).toFixed(2)} ${y} L${(w - 0.75).toFixed(2)} ${y + cap}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", ACCENT);
    path.setAttribute("stroke-width", "1.5");
    svg.appendChild(path);
    const label = document.createElementNS(svgNS, "text");
    label.setAttribute("x", w / 2);
    label.setAttribute("y", y - 6);
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("fill", ACCENT);
    label.setAttribute("font-family", FONT_MONO);
    label.setAttribute("font-size", "11");
    label.setAttribute("letter-spacing", "0.05em");
    label.textContent = `document width ${width}`;
    svg.appendChild(label);
    measDiv.innerHTML = "";
    measDiv.appendChild(svg);
    // a narrow panel (width 20) is thinner than the label at full size — the
    // svg clips overflow, so step the label's font down until it fits
    const tl = label.getComputedTextLength();
    if (tl > w - 4) label.setAttribute("font-size", (11 * (w - 4) / tl).toFixed(2));
  }

  // ---- hover: tooltip with the token's character count on its line ----
  panelsDiv.addEventListener("pointerover", e => {
    const d = e.target.dataset ?? {};
    if (d.c === undefined && !d.nl) return;
    const r = panelsDiv.getBoundingClientRect(), rs = e.target.getBoundingClientRect();
    let txt = `character count: ${d.nl ? "n/a" : d.c}`;
    if (nlpBox.checked && d.p !== undefined) txt += `; p(↵) = ${(+d.p).toFixed(2)}`;
    tip.textContent = txt;
    // the tip is centered on the token, so on the rightmost tokens it would
    // extend past the container edge and an iframe host clips it — clamp it
    const half = tip.offsetWidth / 2;
    const cx = rs.left + rs.width / 2 - r.left;
    tip.style.left = Math.max(half + 2, Math.min(r.width - half - 2, cx)) + "px";
    tip.style.top = (rs.top - r.top) + "px";
    tip.style.opacity = 1;
  });
  panelsDiv.addEventListener("pointerout", () => { tip.style.opacity = 0; });

  // measured advance of one monospace character at the current font size
  function measureCharW() {
    const probe = document.createElement("span");
    probe.textContent = "0".repeat(50);
    probe.style.visibility = "hidden";
    docDivs[0].firstChild.appendChild(probe);
    const w = probe.getBoundingClientRect().width / 50;
    probe.remove();
    return w;
  }

  // ---- layout: pick one shared font size so the three panels' character
  // columns fill the available width, then place each width rule at exactly
  // width * charW (documents are ASCII, one character per monospace column) ----
  // each panel is one column wider than its wrap width: the ↵ glyph sits just
  // past the dashed rule. Budgeting it (plus stroke slack) keeps the rightmost
  // rule and ↵ inside the container — an iframe host clips anything wider.
  const totalCols = panels.reduce((s, p) => s + p.width + 1, 0);
  const maxCols = Math.max(...panels.map(p => p.width + 1));
  const GAPS = 36 * (panels.length - 1);
  let lastW = 0;
  function layout() {
    const avail = el.clientWidth;
    if (!avail || avail === lastW) return;
    lastW = avail;
    // measure the advance ratio once at 100px, solve for font size, then
    // correct downward against the true advance at that size — hinting makes
    // small-size advances slightly wider than the linear prediction, and even
    // a few px of overflow gets clipped by an iframe host
    for (const d of docDivs) d.style.fontSize = "100px";
    const ratio = measureCharW() / 100;
    // below ~6px the text is illegible anyway: stack the panels vertically
    // (phone-width hosts) and size against the widest single panel instead
    let cols = totalCols, gaps = GAPS;
    if ((avail - GAPS - 8) / totalCols / ratio < 6) {
      panelsDiv.style.flexWrap = "wrap";
      cols = maxCols;
      gaps = 0;
    } else panelsDiv.style.flexWrap = "";
    let fs = Math.min(14, Math.max(5, (avail - gaps - 8) / cols / ratio));
    for (const d of docDivs) d.style.fontSize = fs.toFixed(2) + "px";
    let charW = measureCharW();
    while (fs > 5 && cols * charW + gaps + 8 > avail) {
      fs -= 0.1;
      for (const d of docDivs) d.style.fontSize = fs.toFixed(2) + "px";
      charW = measureCharW();
    }
    panels.forEach((p, i) => {
      ruleDivs[i].style.left = (p.width * charW) + "px";
      buildMeasure(measDivs[i], p.width, charW);
    });
  }
  new ResizeObserver(layout).observe(el);
  layout();
  // Commit Mono loads async and has a different advance than the fallback
  // mono — re-solve the font size and re-place the rules once fonts settle.
  document.fonts?.ready.then(() => { lastW = 0; layout(); });
}
