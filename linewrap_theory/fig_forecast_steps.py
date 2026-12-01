# Interactive figure: the coordinate embedding (left, seen from above: position in line c to the
# right, width w up) and the forecast embedding (right) of the (c, w) states of the toy task (token
# lengths 2-8, widths 20-150), with a bar of five steps:
#
#   1 Next-newline        the next-newline forecast embedding (D = 32), every state colored by characters remaining r
#   2 Same r, same point  the lines r = 48, 16 and 4 stand out; each collapses to a single point
#   3 One line            one line of text (w = 96) stands out; its states bunch up while many characters remain
#   4 All-newline         the all-newline forecast embedding (D = 32): the same lines of constant r pull apart by width
#   5 Colored by width    the same embedding colored by position in line and width; hovering lights every state with its r
#
# Free explore (the tinted button at the top right of the forecast panel) swaps the steps for controls
# in the same row: the embedding vector (next-newline or all-newline), the horizon D, and the coloring.
# Motion between steps only guides the eye.
#
# Blog figure: figures/final_forecast_steps.html (figure 24)
#
# Inputs:
#   data/data_forecast.json    from make_figure_data.py
#   widgets/pgviz.js, widgets/eric_color.js
# Output:
#   figures/final_forecast_steps.html    standalone figure, widget and data inlined
#
# URL parameters: step=1..5, free=1, wl=<width> (the line of step 3), az=, el= (the forecast panel's
# turn), cs=<point size>, dl=, dr= (how faint the states that are not highlighted are).
#
# Usage (from the repo root): uv run --project linewrap_theory linewrap_theory/fig_forecast_steps.py
# CPU only. Takes about a second.
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_widgets as W     # noqa: E402  (page shell, CSS, shared helpers)

NAME = "final_forecast_steps.html"

CSS_EXTRA = """
.pg{max-width:1080px}
.pg-hint{display:none}
.pg-top{flex:0 0 46px;display:flex;align-items:flex-end;margin-top:10px}
.pg-top .pg-seg{flex:1 1 auto;display:flex}
.pg-top .pg-seg button{flex:1 1 0;display:flex;align-items:center;justify-content:center;gap:7px}
.pg-top .pg-seg button .n{display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;
  background:rgba(0,0,0,.07);color:var(--muted);font-size:11px;font-weight:600}
.pg-top .pg-seg button[aria-pressed=true] .n{background:#1d1d1f;color:#fff}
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
.fe-free .pg-slider input[type=range]{width:100px}
.fs-key{position:absolute;left:12px;bottom:12px;z-index:3;pointer-events:none}
.fs-note{position:absolute;right:16px;bottom:12px;z-index:3;font-size:11.5px;color:var(--faint);pointer-events:none}
.fs-pill{position:absolute;font-size:12px;color:var(--ink);background:rgba(255,255,255,.95);border-radius:8px;padding:2px 7px;
  box-shadow:0 0 0 1px var(--rule),0 1px 3px rgba(0,0,0,.06);white-space:nowrap;pointer-events:none;transition:opacity .25s}
.fs-pill.c{transform:translate(-50%,-50%)}
.fs-pill.up{transform:translate(-50%,calc(-100% - 8px))}
.fs-pill.rt{transform:translate(10px,-50%)}
.fs-pill.lf{transform:translate(calc(-100% - 10px),-50%)}
.fs-pill.dn{transform:translate(-50%,10px)}
.fs-pill.dr{transform:translate(8px,8px)}
.fs-axis{position:absolute;transform:translate(-50%,-50%);font-size:12px;color:var(--muted);white-space:nowrap;pointer-events:none}
.fs-axis.lf{transform:translate(calc(-100% - 6px),-50%)}
@media (max-width:760px){.fs-note{display:none}.pg-top{flex:0 0 auto;flex-wrap:wrap}.pg-top .pg-seg{flex-wrap:wrap}.pg-top .fe-pill{flex:0 0 auto;margin:8px auto 0}}
"""

SCRIPT = r"""
const D = PG.payload("data"), N = D.N, S = 0.42;
const sc = a => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] * S; return o; };
const c = PG.u8(D.c), w = PG.u8(D.w), r = Array.from(c, (cc, i) => w[i] - cc);
const REG = sc(PG.q16(D.register, N));
const STAT = {}; for (const m of ["next_nl", "marg_nl"]) STAT[m] = { D: D.stats[m].D, emb: D.stats[m].emb.map(p => sc(PG.q16(p, N))) };
const kOf = (m, d) => Math.max(0, STAT[m].D.indexOf(d));
let wMin = Infinity, wMax = -Infinity, cMin = Infinity;
for (let i = 0; i < N; i++) { wMin = Math.min(wMin, w[i]); wMax = Math.max(wMax, w[i]); cMin = Math.min(cMin, c[i]); }
const colOf = f => { const o = new Float32Array(N * 3); for (let i = 0; i < N; i++) o.set(f(i), i * 3); return o; };
const COL = { rem: colOf(i => PG.viridis(PG.logRem(r[i]))), eric: PG.ericArray(c, w) };
const group = f => { const m = new Map(); for (let i = 0; i < N; i++) { const k = f(i); if (!m.has(k)) m.set(k, []); m.get(k).push(i); } return m; };
const byR = group(i => r[i]), byW = group(i => w[i]);
const NAME = { next_nl: "next-newline", marg_nl: "all-newline" };
const head = (b, s) => `<b>${b}</b><span>${s}</span>`;

// the highlighted states: three lines of constant r (step 2 and 4), and one line of text, a single width (step 3)
const R_LINES = [48, 16, 4], W_LINE = qnum("wl", 96);
const byWidth = idx => idx.slice().sort((a, b) => w[a] - w[b]);
const midOf = idx => byWidth(idx)[Math.floor(idx.length / 2)];
const atWidth = (idx, ww) => idx.reduce((b, i) => Math.abs(w[i] - ww) < Math.abs(w[b] - ww) ? i : b, idx[0]);
const LABEL_W = { 48: 122, 16: 94, 4: 66 };                      // where each r line's label sits on the plane
const lineR = R_LINES.flatMap(v => byR.get(v) || []);
const lineW = (byW.get(W_LINE) || []).slice().sort((a, b) => c[a] - c[b]);

// two panels: the coordinate embedding seen from above (c to the right, w up) and the forecast embedding
const sL = stage([["Coordinate embedding", "each (<i>c</i>, <i>w</i>) state at its coordinates"]], null);
const sR = stage([["Forecast embedding", ""]], null);
sL.setState([1]); sR.setState([1]);
const note = document.createElement("div"); note.className = "fs-note"; note.textContent = "motion between steps only guides the eye"; sR.el.appendChild(note);
const TOP = { az: -Math.PI / 2, el: Math.PI / 2 - 1e-3 }, SIDE = { az: qnum("az", -1.0), el: qnum("el", 0.5) };
const SIZE = 0.0085 * qnum("cs", 1), SIZE_L = SIZE * 1.45;
// how much of the states that are not highlighted still shows: a soft fill on the plane, faint dots in the embedding
const DIM = { L: qnum("dl", 0.3), R: qnum("dr", 0.18) };
const VL = new PG.Viewer(sL.el, { az: TOP.az, el: TOP.el, padBottom: 96 });
const LL = VL.points({ n: N, A: REG, color: COL.rem, size: SIZE_L, t: 1 });
// frame the plane together with room for its axis words: a quarter of its width on the left, a tenth of its height on top
{
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) { x0 = Math.min(x0, REG[3 * i]); x1 = Math.max(x1, REG[3 * i]); y0 = Math.min(y0, REG[3 * i + 1]); y1 = Math.max(y1, REG[3 * i + 1]); }
  const room = new Float32Array([x0 - 0.25 * (x1 - x0), (y0 + y1) / 2, 0, (x0 + x1) / 2, y1 + 0.1 * (y1 - y0), 0]);
  VL.fitHome([REG, room], Object.assign({ margin: 1.22 }, TOP));
}
const VR = new PG.Viewer(sR.el, { az: SIDE.az, el: SIDE.el, padBottom: 30 });
let curP = STAT.next_nl.emb[kOf("next_nl", 32)];
const RL = VR.points({ n: N, A: curP, color: COL.rem, size: SIZE, t: 1 });
const place = (L, P) => { L.A.set(P); L.B.set(P); L.g.attributes.position.needsUpdate = true; L.g.attributes.pB.needsUpdate = true; L.setT(1); };

// the coordinate plane's axes, as words beside its edges
{
  const near = (cc, ww) => { let b = 0, bd = Infinity; for (let i = 0; i < N; i++) { const d = (c[i] - cc) ** 2 + (w[i] - ww) ** 2; if (d < bd) { bd = d; b = i; } } return [REG[b * 3], REG[b * 3 + 1], REG[b * 3 + 2]]; };
  const top = near(wMax / 2, wMax), side = near(cMin, (wMin + wMax) / 2), lo = near(cMin, wMin), d = 0.06 * Math.abs(top[1] - lo[1]);
  VL.label([top[0], top[1] + d, top[2]], "position in line <i>c</i> →", "fs-axis");
  VL.label([side[0] - d * 0.4, side[1], side[2]], "width <i>w</i> ↑", "fs-axis lf");
}
// labels on the highlighted states; each follows its state through every move
const pill = (V, L, i, html, cls) => V.label(() => L.pos(i), html, "fs-pill " + cls);
const LAB = {};
for (const v of R_LINES) {
  const idx = byR.get(v); if (!idx) continue;
  LAB["L" + v] = pill(VL, LL, atWidth(idx, LABEL_W[v] ?? 96), `<i>r</i> = ${v}`, "c");
  LAB["R" + v] = pill(VR, RL, midOf(idx), `<i>r</i> = ${v}`, "rt");
}
{
  const r16 = byWidth(byR.get(16));
  LAB.wide = pill(VR, RL, r16[r16.length - 1], "<i>r</i> = 16, wide", "rt");
  LAB.narrow = pill(VR, RL, r16[0], "<i>r</i> = 16, narrow", "dr");
}
if (lineW.length) {
  LAB.Lw = pill(VL, LL, lineW[Math.floor(lineW.length / 2)], `one line, <i>w</i> = ${W_LINE}`, "up");
  LAB.start = pill(VR, RL, lineW[0], "start of line", "rt");
  LAB.end = pill(VR, RL, lineW[lineW.length - 1], "end of line", "lf");
}
Object.values(LAB).forEach(l => l.setOpacity(0));

// the color key, bottom left of the coordinate panel
const keyEl = document.createElement("div"); keyEl.className = "fs-key"; sL.el.appendChild(keyEl);
let key = null;
function drawKey(cl) {
  keyEl.innerHTML = "";
  key = cl === "eric" ? PG.ericKey(keyEl, "Position in line × width", { w: 92, h: 52 })
      : PG.viridisKey(keyEl, "Characters remaining <i>r</i>", { w: 150 });
}

function hilite(L, idx, dim) { L.highlight(idx); if (idx && idx.length) L.mat.uniforms.uDim.value = dim; }
// what is on screen: the forecast shown, its horizon, the coloring, the highlighted states and the labels
const cur = { stat: "next_nl", k: kOf("next_nl", 32), color: null };
let stops = [], free = false, stepNow = 0;
function show(stat, k, color, hl, labs, ms) {
  const P = STAT[stat].emb[k], moved = P !== curP;
  if (moved) { stops.forEach(f => f()); stops = []; if (ms) stops.push(RL.retarget(P, ms)); else place(RL, P); curP = P; }
  if (color !== cur.color) { LL.setColor(COL[color]); RL.setColor(COL[color]); drawKey(color); }
  Object.assign(cur, { stat, k, color });
  const idx = hl === "r" ? lineR : hl === "w" ? lineW : null;          // after any move or recoloring: the highlight copies both
  hilite(LL, idx, DIM.L); hilite(RL, idx, DIM.R);
  for (const [id, lab] of Object.entries(LAB)) lab.setOpacity(labs.includes(id) ? 1 : 0);
  sR.items[0].innerHTML = head("Forecast embedding", `${NAME[stat]} forecast, horizon <i>D</i> = ${STAT[stat].D[k]}`);
  return moved;
}
// the forecast panel's framing for an embedding, from the steps' angle (or the reader's, in free explore)
function frame(P, ms, angle) {
  const v = VR.fitHome([P], Object.assign({ margin: 1.14 }, angle || SIDE), false);
  if (ms) VR.flyTo(v, ms); else VR.setView(v, true);
  VR.moved = false;
}

const STEPS = [
  { label: "Next-newline", stat: "next_nl", color: "rem", hl: null, labels: [] },
  { label: "Fixed <i>r</i>", stat: "next_nl", color: "rem", hl: "r", labels: ["L48", "L16", "L4", "R48", "R16", "R4"] },
  { label: "Fixed <i>w</i>", stat: "next_nl", color: "rem", hl: "w", labels: ["Lw", "start", "end"] },
  { label: "All-newline", stat: "marg_nl", color: "rem", hl: "r", labels: ["L48", "L16", "L4", "wide", "narrow"] },
  { label: "Colored by width", stat: "marg_nl", color: "eric", hl: null, labels: [] },
];
const app = document.getElementById("app"), stagesEl = document.getElementById("stages"), ctlEl = document.getElementById("controls");
const topBar = document.createElement("div"); topBar.className = "pg-top"; stagesEl.after(topBar);
ctlEl.style.display = "none";
const step0 = Math.min(STEPS.length, Math.max(1, qnum("step", 1))) - 1;
const stepSeg = PG.seg(topBar, STEPS.map((s, i) => ({ value: String(i), label: `<span class="n">${i + 1}</span><span>${s.label}</span>` })),
  String(step0), v => go(+v), "Step");
stepSeg.el.classList.add("fe-steps");
// Free explore, as on the toy figure: a tinted button at the top right of the forecast panel (under the bar on phones); in
// free explore it reads "Back to steps" and the controls take the steps' place in the bar, so the figure keeps its height
const feRow = document.createElement("div"); feRow.className = "fe-free"; topBar.appendChild(feRow);
const feBox = name => { const b = document.createElement("div"); b.className = "pg-ctl";
  if (name) { const s = document.createElement("span"); s.className = "pg-name"; s.textContent = name; b.appendChild(s); } feRow.appendChild(b); return b; };
const fePill = document.createElement("div"); fePill.className = "pg-seg fe-pill";
const feBtn = document.createElement("button"); feBtn.type = "button"; feBtn.setAttribute("aria-pressed", "false"); fePill.appendChild(feBtn);
const FE_ICON = { free: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M2 4h12M2 8h12M2 12h12"/><circle cx="5" cy="4" r="1.6" fill="#edf2ff"/><circle cx="11" cy="8" r="1.6" fill="#edf2ff"/><circle cx="7" cy="12" r="1.6" fill="#edf2ff"/></svg>',
                  back: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 8H3M7 4L3 8l4 4"/></svg>' };
const feLabel = on => { feBtn.innerHTML = on ? `${FE_ICON.back}<span>Back to steps</span>` : `${FE_ICON.free}<span>Free explore</span>`; };
feLabel(false);
const feCorner = document.createElement("div"); feCorner.className = "fe-corner"; sR.el.appendChild(feCorner);
const feNarrow = matchMedia("(max-width: 760px)");
const placePill = () => (feNarrow.matches ? topBar : feCorner).appendChild(fePill);
placePill(); feNarrow.addEventListener("change", placePill);
feBtn.addEventListener("click", () => free ? leaveFree() : enterFree());

function go(i, first) {
  free = false; stepNow = i; topBar.classList.remove("free"); feLabel(false); stopSweep();
  const s = STEPS[i], k = kOf(s.stat, 32);
  const moved = show(s.stat, k, s.color, s.hl, s.labels, first ? 0 : 1300);
  if (first || moved || VR.moved) frame(STAT[s.stat].emb[k], first ? 0 : 900);
  if (VL.moved && !first) { VL.flyTo(() => VL.home, 700); VL.moved = false; }
}

// free explore: the published widget's controls on the same two panels
let fe = null, built = false, segStat = null, segColor = null, dsl = null, dval = null, playB = null, sweep = null;
function stopSweep() { if (sweep) { clearInterval(sweep); sweep = null; if (playB) playB.classList.remove("on"); } }
function freeShow(ms, reframe) {
  if (!free) return;
  show(fe.stat, fe.k, fe.color, null, [], ms);
  if (reframe) frame(STAT[fe.stat].emb[fe.k], 900, { az: VR.az, el: VR.el });
}
function setK(k, ms) { fe.k = k; dsl.set(k); dval.innerHTML = `<i>D</i> = ${STAT[fe.stat].D[k]}`; freeShow(ms, false); }
function buildControls() {
  built = true;
  segStat = PG.seg(feBox("Embedding vector"), [{ value: "next_nl", label: "Next-newline" }, { value: "marg_nl", label: "All-newline" }], fe.stat, v => {
    stopSweep(); const d = STAT[fe.stat].D[fe.k]; fe.stat = v; const L = STAT[v].D;
    fe.k = L.includes(d) ? L.indexOf(d) : kOf(v, 32);
    dsl.input.max = L.length - 1; dsl.set(fe.k); dval.innerHTML = `<i>D</i> = ${L[fe.k]}`;
    freeShow(1100, true);
  });
  const box = feBox(null);                         // no "Horizon" label: play, slider and "D = 32" read alone, and the row fits 920 px
  playB = PG.playButton(box, () => {
    if (sweep) return stopSweep();
    const L = STAT[fe.stat].D; if (fe.k >= L.length - 1) setK(0, 250);
    playB.classList.add("on");
    sweep = setInterval(() => { if (fe.k >= STAT[fe.stat].D.length - 1) return stopSweep(); setK(fe.k + 1, 170); }, 190);
  });
  playB.setAttribute("aria-label", "Sweep through the horizons");
  dsl = PG.slider(box, { min: 0, max: STAT[fe.stat].D.length - 1, step: 1, value: fe.k, aria: "Forecast horizon D" }, v => { stopSweep(); setK(v, 240); });
  dval = document.createElement("span"); dval.className = "pg-dval"; box.appendChild(dval);
  segColor = PG.seg(feBox("Color"), [{ value: "rem", label: "Characters remaining" }, { value: "eric", label: "Position × <i>w</i>" }],
    fe.color, v => { fe.color = v; freeShow(0, false); });
}
function enterFree() {
  const s = STEPS[stepNow];
  fe = { stat: s.stat, k: kOf(s.stat, 32), color: s.color };
  free = true; topBar.classList.add("free"); feLabel(true);
  if (!built) buildControls();
  segStat.set(fe.stat); segColor.set(fe.color);
  dsl.input.max = STAT[fe.stat].D.length - 1; dsl.set(fe.k); dval.innerHTML = `<i>D</i> = ${STAT[fe.stat].D[fe.k]}`;
  freeShow(0, false);
}
function leaveFree() { stepSeg.set(String(stepNow)); go(stepNow); }      // back to the step you left

// hover: the state's numbers, a ring on the same state in the other panel; in free explore and in step 5 (Kyle 2026-11-30)
// every state with its r lights too. The other steps keep their own highlights, so hovering leaves them alone
const lightsR = () => free || stepNow === 4;
const ringL = ring(VL), ringR = ring(VR);
const VIEWS = [{ V: VL, L: LL, ring: ringL }, { V: VR, L: RL, ring: ringR }];
VIEWS.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { v.V._hideTip(); if (key) key.mark(null); VIEWS.forEach(u => u.ring.show(null)); if (lightsR()) VIEWS.forEach(u => hilite(u.L, null)); return; }
    const i = hit.i;
    v.V.showTip(`<i>c</i> = ${c[i]} · <i>w</i> = ${w[i]} · <b><i>r</i> = ${r[i]}</b>` +
      (lightsR() ? `<br><span style="opacity:.72">lit: every state with <i>r</i> = ${r[i]}</span>` : ""), x, y);
    if (key) cur.color === "eric" ? key.mark(c[i], w[i]) : key.mark(r[i]);
    VIEWS.forEach(u => u.ring.show(u === v ? null : u.L.pos(i)));
    if (lightsR()) { const grp = byR.get(r[i]); VIEWS.forEach(u => hilite(u.L, grp, u.L === LL ? DIM.L : DIM.R)); }
  };
});

go(step0, true);
if (PG.query.has("free")) enterFree();
"""

if __name__ == "__main__":
    assert not W.VARIANT, "built for the default 2-8 toy only"
    W.CSS = W.CSS + CSS_EXTRA
    data = json.load(open(os.path.join(W.DATADIR, "data_forecast.json")))
    W.page(NAME, "Coordinate and forecast embeddings, step by step", SCRIPT, data, default_layout="split", has_morph=False)
