# Interactive figure: the predictive states (c, L, U) of the toy task (left, "Theory") against the toy
# model's layer 1 activations (right, "Activations"), with a bar of five steps (raw activations; colored
# by the latest token's length; (c, L, U) centroids; colored by lines seen; (c, w) centroids) and a Free
# explore mode (points, view, coloring).
#
# The step figure (data/toy_chart_steps.html) was built by Adam Shai on the page shell of
# final_widgets.py, with the numbers of data/data_toy_chart.json; this script adds the Free explore
# button and controls to it.
#
# Blog figure: figures/toy_chart_steps_free_explore.html (figure 22, \label{fig:toy-activations})
#
# Inputs:
#   data/toy_chart_steps.html    the step figure (data inlined)
# Output:
#   figures/toy_chart_steps_free_explore.html
#
# Usage (from the repo root): uv run --project linewrap_theory linewrap_theory/fig_toy_steps.py [input.html [output.html]]
# CPU only. Takes about a second.
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "toy_chart_steps.html")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "figures", "toy_chart_steps_free_explore.html")

CSS = r"""
<style>
.fe-corner{position:absolute;top:9px;right:12px;z-index:4}
.fe-corner .fe-pill{padding:2px}
.fe-corner .fe-pill button{font-size:12px;padding:3px 10px}
.fe-pill{background:#edf2ff;box-shadow:inset 0 0 0 1px rgba(47,85,200,.30)}
.fe-pill button{color:#2f55c8;font-weight:600;display:inline-flex;align-items:center;gap:6px}
.fe-pill button:hover{background:rgba(255,255,255,.75)}
.fe-pill svg{width:13px;height:13px;flex:0 0 auto}
.pg-top .fe-free{flex:1 1 auto;display:none;flex-wrap:wrap;align-items:center;justify-content:center;gap:6px 14px;min-height:40px}
.pg-top.free{align-items:center}
.pg-top.free .fe-steps{display:none}
.pg-top.free .fe-free{display:flex}
.fe-free .pg-ctl{gap:7px}
.pg-top .fe-free .pg-seg{flex:0 0 auto;display:inline-flex}
.pg-top .fe-free .pg-seg button{flex:0 0 auto;white-space:nowrap;padding:6px 8px;font-size:12px}
@media (max-width:760px){.pg-top{flex-wrap:wrap}.pg-top.free{flex:0 0 auto}.pg-top .fe-pill{flex:0 0 auto;margin:8px auto 0}}
</style>
"""

JS = r"""
<script>
(() => {
  // ---- Free explore: the same dots, positions and colors as the steps, chosen freely ----------------------------
  const POSX = Object.assign({}, POS, { rawF: G.raw.M }), THPX = Object.assign({}, THP, { rawF: G.raw.T });
  const colNL = mk(i => PG.viridis(nlMap(G.raw.nl[i])));                 // each raw dot's own lines seen
  // U - L in 8 steps (Kyle 2026-11-25): grey for 0 (the width is known), then viridis from yellow-green (1) to deep
  // purple (7, the largest value in this sample); the ramp stops short of viridis's palest yellow so 1 stays visible
  const ULC8 = [[0.800, 0.800, 0.839], [0.741, 0.875, 0.149], [0.373, 0.784, 0.376], [0.133, 0.659, 0.518], [0.149, 0.518, 0.553], [0.208, 0.373, 0.553], [0.267, 0.204, 0.494], [0.267, 0.004, 0.329]], UL_TOP = ULC8.length - 1;
  const ulOf = i => G.raw.U[i] - G.raw.L[i], ulMax = (() => { let m = 0; for (let i = 0; i < G.raw.n; i++) m = Math.max(m, ulOf(i)); return m; })();
  const colUL8 = mk(i => ULC8[Math.min(ulOf(i), UL_TOP)]);
  const FE = { pts: "raw", view: "pca", color: "eric" };
  let free = false, shown = null;                                          // shown: the position set on screen
  const posKey = () => FE.pts === "raw" ? (FE.view === "fit" ? "rawF" : "raw") : FE.pts + (FE.view === "fit" ? "F" : "");
  const CLU = "(<i>c</i>, <i>L</i>, <i>U</i>)", CW = "(<i>c</i>, <i>w</i>)";

  stepSeg.el.classList.add("fe-steps");
  const row = document.createElement("div"); row.className = "fe-free"; topBar.appendChild(row);
  const ctlBox = name => { const b = document.createElement("div"); b.className = "pg-ctl";      // name null: no label (PCA / Fit to theory reads alone)
    if (name) { const s = document.createElement("span"); s.className = "pg-name"; s.textContent = name; b.appendChild(s); } row.appendChild(b); return b; };
  const segs = {
    pts: PG.seg(ctlBox("Points"), [{ value: "raw", label: "<span>Raw</span>" }, { value: "lu", label: `<span>${CLU} averages</span>` }, { value: "w", label: `<span>${CW} averages</span>` }],
                FE.pts, v => { FE.pts = v; apply(); }, "Points"),
    view: PG.seg(ctlBox(null), [{ value: "pca", label: "PCA" }, { value: "fit", label: "Fit to theory" }], FE.view, v => { FE.view = v; apply(); }, "View"),
    color: PG.seg(ctlBox("Color"), [{ value: "eric", label: "Position × <i>w</i>" }, { value: "tok", label: "Last token" }, { value: "nl", label: "Lines seen" },
                         { value: "ul", label: "<span><i>U</i> \u2212 <i>L</i></span>" }],
                  FE.color, v => { FE.color = v; apply(); }, "Color"),
  };
  { const b = segs.color.el.querySelector('button[data-v="ul"]'); if (b) b.title = "U \u2212 L, the width still uncertain; not shown for the (c, w) averages, which pool over it"; }
  const pill = document.createElement("div"); pill.className = "pg-seg fe-pill";
  const pb = document.createElement("button"); pb.type = "button"; pb.setAttribute("aria-pressed", "false");
  const ICON = { free: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M2 4h12M2 8h12M2 12h12"/><circle cx="5" cy="4" r="1.6" fill="#edf2ff"/><circle cx="11" cy="8" r="1.6" fill="#edf2ff"/><circle cx="7" cy="12" r="1.6" fill="#edf2ff"/></svg>',
                 back: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 8H3M7 4L3 8l4 4"/></svg>' };
  const label = on => { pb.innerHTML = on ? `${ICON.back}<span>Back to steps</span>` : `${ICON.free}<span>Free explore</span>`; };
  label(false);
  pill.appendChild(pb);
  // the pill sits in the top-right corner of the activations panel; on phones, where titles run the full width, on its own line under the bar
  const corner = document.createElement("div"); corner.className = "fe-corner"; views[1].stage.el.appendChild(corner);
  const narrow = matchMedia("(max-width: 760px)");
  const place = () => (narrow.matches ? topBar : corner).appendChild(pill);
  place(); narrow.addEventListener("change", place);
  function drawKey(ck) {
    if (ck === "ul") { keyBox.innerHTML = "";
      key = PG.catKey(keyBox, "<i>U</i> \u2212 <i>L</i>", ULC8.map((color, k) => ({ label: k === UL_TOP && ulMax > UL_TOP ? `\u2265 ${k}` : String(k), color })));
      MARK = i => key.mark(Math.min(ulOf(i), UL_TOP)); return; }
    if (ck !== "nlRaw") { drawKey2(ck); return; }
    keyBox.innerHTML = "";
    key = PG.viridisKey(keyBox, "Lines seen", Object.assign({ ticks: [1, 3, 5, 7, 9], labels: [1, 3, 5, 7, "9+"], map: nlMap }, BARSIZE));
    MARK = i => key.mark(G.raw.nl[i]);
  }
  function apply() {
    // U - L only where each dot has one: raw dots and (c, L, U) averages; a (c, w) average pools several values
    segs.color.enableValue("ul", FE.pts !== "w");
    if (FE.pts === "w" && FE.color === "ul") { FE.color = "eric"; segs.color.set("eric"); }
    const pk = posKey();
    if (pk !== shown) { stops.forEach(f => f()); stops = [RL.retarget(POSX[pk], 1300), LL.retarget(THPX[pk], 1300)]; shown = pk; }
    const ck = FE.color === "nl" ? (FE.pts === "raw" ? "nlRaw" : FE.pts === "lu" ? "nlLU" : "nlW") : FE.color;
    views.forEach(v => v.layers.raw.setColor(ck === "nlRaw" ? colNL : ck === "ul" ? colUL8 : COL[ck])); drawKey(ck);
    views[0].stage.items[0].innerHTML = head2("Theory", (FE.pts === "w" ? STEPS[4] : STEPS[0]).th);
    const what = FE.pts === "raw" ? (FE.view === "fit" ? "raw activations" : "raw activations, top 3 PCs")
      : `each dot moved to the average of its ${FE.pts === "lu" ? CLU : CW} group`;
    views[1].stage.setState([1, 0]); views[1].stage.items[0].innerHTML = head2("Activations", what);
    const fit = FE.view === "fit", r2 = FE.pts === "lu" ? R2LU : FE.pts === "w" ? R2W : null;
    const say = !fit ? "view: PCA of activations"
      : r2 ? `view: rotated and scaled to match the theory · <b>R² ${r2}</b>` : `view: placed by the ${CLU} averages’ fit`;
    views[1].stage.readout.innerHTML = say; views[1].stage.readout.style.display = "";
    views[1].frame.setOpacity(fit ? 1 : 0);
    notes.forEach(n => n.lab.setOpacity(0));
    views.forEach(v => v.V.dirty = true);
  }
  function enter() {
    const s = STEPS[curStep];
    FE.pts = s.pos.startsWith("lu") ? "lu" : s.pos.startsWith("w") ? "w" : "raw";
    FE.view = "fit";                      // free explore always opens fitted to the theory (Kyle 2026-11-25)
    FE.color = s.color === "nlLU" || s.color === "nlW" ? "nl" : s.color;
    segs.pts.set(FE.pts); segs.view.set(FE.view); segs.color.set(FE.color);
    free = true; shown = s.pos; topBar.classList.add("free"); label(true); apply();
  }
  function settle(i) {                    // after go(i): move the dots and camera back to step i if free mode moved them
    const s = STEPS[i];
    if (shown !== s.pos) { stops.push(RL.retarget(POS[s.pos], 1300)); stops.push(LL.retarget(THP[s.pos], 1300)); }
    views.forEach(v => { const V = v.V, to = camFor(i, V); if (!to) return; V.moved = s.cam === "edge" || !!TUNE.cams[i];
      if (V.flyTo) V.flyTo(to, 900); else V.setView(to, true); });
    shown = null;
  }
  function leave() {
    free = false; topBar.classList.remove("free"); label(false);
    const i = curStep; stepSeg.set(String(i)); go(i); settle(i);
  }
  pb.addEventListener("click", () => free ? leave() : enter());
  // the page can still drive the figure: a { figstep: n } message (handled first by the figure) ends free mode
  window.addEventListener("message", e => { const n = e.data && +e.data.figstep; if (!n || !free) return;
    free = false; topBar.classList.remove("free"); label(false); settle(curStep); });
  window.__freeExplore = { enter, leave, state: () => ({ free, shown, ...FE, step: curStep }) };
})();
</script>
"""

html = open(SRC, encoding="utf-8").read()
html = re.sub(r'<script async data-explicit-opt-in="true"[^>]*feedback\.js"></script>\s*$', "", html.rstrip()) + "\n"   # preview host's script
for name in ("function go(", "const STEPS", "const POS", "const THP", "const COL", "let curStep", "const stepSeg", "function camFor(", "function drawKey2("):
    assert name in html, f"input is not the expected step figure: {name} missing"
assert html.count("</head>") == 1 and html.count("</body>") == 1
# label edits to the step figure, each checked against its text: the fit is described as in figure 25, to two
# decimals; step 2's subtitle no longer says "same view" while the view turns; step 5's Theory subtitle says what
# L = U = w means; and the color map's legend has its full name
LABEL_EDITS = [
    ("same dots, same view, turned edge-on<br>", "same dots, rotated so the sheets are seen edge-on<br>", 1),
    ("view: best match to the theory \\u00b7", "view: rotated and scaled to match the theory \\u00b7", 3),
    ("R2LU = D.groups.cLU.r2.rigid.toFixed(3), R2W = D.groups.cW.r2.rigid.toFixed(3)",
     "R2LU = D.groups.cLU.r2.rigid.toFixed(2), R2W = D.groups.cW.r2.rigid.toFixed(2)", 1),
    ("predictive states once the bounds meet: (<i>c</i>, <i>w</i>), drawn at <i>L</i> = <i>U</i> = <i>w</i>",
     "predictive states once the width is known (<i>L</i> = <i>U</i> = <i>w</i>)", 1),
    ('"Place in line × width", KEYSIZE', '"Position in line × width", KEYSIZE', 1),
]
for old, new, n in LABEL_EDITS:
    assert html.count(old) == n, f"label edit: expected {n} of {old!r}, found {html.count(old)}"
    html = html.replace(old, new)
html = html.replace("</head>", CSS + "</head>", 1).replace("</body>", JS + "</body>", 1)
open(OUT, "w", encoding="utf-8").write(html)
print(f"wrote {os.path.basename(OUT)} ({len(html) / 1e6:.2f} MB)")
