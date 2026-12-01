# Interactive figure: theory (left) against a model's (c, w) centroids (right), colored by position in
# line and width, with a bar of five steps:
#
#   1 Toy, layer 1           the coordinate embedding against the toy's layer 1 centroids
#   2 Toy, layer 2           the all-newline forecast embedding (D = 32, token lengths 2-8) against layer 2
#   3 Gemma, layer 10        the coordinate embedding against Gemma-2-9B's layer 10 centroids
#   4 Gemma, layer 15        the all-newline forecast embedding (D = 32, token lengths 1-15 at their empirical
#                            frequencies) against layer 15
#   5 Gemma against the toy  Gemma's layer 15 centroids exactly as in step 4, with the toy's layer 2 centroids
#                            fitted onto them in place of the theory (both panels are "Activations")
#
# Free explore (the tinted button at the top right of the activations panel) shows each model's earlier
# layer (left) and later layer (right) side by side, with a Theory / Activations switch on the panels; for
# "Gemma against the toy" the switch reads Toy model / Gemma-2-9B and the toy is fitted onto Gemma at both
# layers. Each fit's R² is shown with the activations. Motion between steps only guides the eye.
#
# Steps 1 and 3 see the coordinate plane from one fixed angle; step 2 is turned into step 4's orientation
# (the toy's forecast embedding rotated, without scaling, onto Gemma's on the cells both have; turning the
# whole scene changes no fit). A panel moves between two steps only when it shows the same thing in both.
#
# Blog figure: figures/final_theory_layers_steps.html (figure 25, \label{fig:theory-vs-centroids})
#
# Inputs:
#   data/data_theory_layers.json          from make_figure_data.py (positions and fits of steps 1-4)
#   data/data_theory_layers_steps.json    from make_figure_data.py (step 2's orientation, the toy fitted onto Gemma)
#   widgets/pgviz.js, widgets/eric_color.js
# Output:
#   figures/final_theory_layers_steps.html    standalone figure, widget and data inlined
#
# URL parameters: step=1..5, free=1, model=toy|gemma|gtoy and show=theory|activations (toy|gemma for
# gtoy) with free=1, cs=<point size>.
#
# Usage (from the repo root): uv run --project linewrap_theory linewrap_theory/fig_theory_vs_centroids.py
# CPU only. Takes about a second.
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_widgets as W     # noqa: E402  (page shell, CSS, shared helpers)

NAME = "final_theory_layers_steps.html"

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
.pg-top .fe-free .pg-seg button{flex:0 0 auto;white-space:nowrap;padding:6px 10px;font-size:12px}
.pg-stage .pg-canvas,.pg-stage .pg-overlay{transition:opacity .18s}
.pg-stage.ls-fading .pg-canvas,.pg-stage.ls-fading .pg-overlay{opacity:0}
.pg-readout{top:auto;bottom:12px;right:12px;max-width:44%;white-space:normal;text-align:right;line-height:1.35;border-radius:12px}
.pg-readout.ls-left{right:auto;left:12px;text-align:left;max-width:38%}   /* step 5: clear of the note on the right */
.pg-readout b{white-space:nowrap}
.pg-stages{position:relative}
.ls-showtoggle{z-index:6}
.ls-showtoggle .pg-seg{box-shadow:0 2px 10px rgba(0,0,0,.13),0 0 0 1px rgba(0,0,0,.06)}
.ls-free .fs-key{bottom:62px}                  /* clear of the Theory / Activations switch */
.ls-free .pg-readout.ls-left{max-width:44%}   /* Free explore's note is short */
.ls-haspill .pg-state{right:140px}             /* titles wrap clear of the Free explore button */
.ls-haspill .pg-state>div:not(.pg-frametoggle){right:0;white-space:normal}
.fs-key{position:absolute;left:12px;bottom:12px;z-index:3;pointer-events:none}
.fs-note{position:absolute;right:16px;bottom:12px;z-index:3;font-size:11.5px;color:var(--faint);pointer-events:none}
.fs-pill{position:absolute;font-size:12px;color:var(--ink);background:rgba(255,255,255,.95);border-radius:8px;padding:2px 7px;
  box-shadow:0 0 0 1px var(--rule),0 1px 3px rgba(0,0,0,.06);white-space:nowrap;pointer-events:none;transition:opacity .25s}
.fs-pill.up{transform:translate(-50%,calc(-100% - 8px))}
.fs-pill.rt{transform:translate(10px,-50%)}
.fs-pill.lf{transform:translate(calc(-100% - 10px),-50%)}
.fs-pill.dn{transform:translate(-50%,10px)}
.fs-pill.dr{transform:translate(8px,8px)}
@media (max-width:760px){.ls-free .fs-key{bottom:12px}.ls-haspill .pg-state{right:auto}.ls-haspill .pg-state>div:not(.pg-frametoggle){right:auto;white-space:nowrap}.fs-note{display:none}.pg-top{flex:0 0 auto;flex-wrap:wrap}.pg-top .pg-seg{flex-wrap:wrap}.pg-top .fe-pill{flex:0 0 auto;margin:8px auto 0}}
"""

SCRIPT = r"""
const D = PG.payload("data");
const STG = ["early", "mid"];
// per model: its cells (the same cells, in the same order, at both layers) and, per layer, the theory (T) and aligned
// model (M) positions, centred on the theory and scaled to the same size, as on the published page
const P = {};
const rot = (X, R) => { for (let i = 0; i < X.length; i += 3) { const x = X[i], y = X[i + 1], z = X[i + 2];
  X[i] = R[0] * x + R[1] * y + R[2] * z; X[i + 1] = R[3] * x + R[4] * y + R[5] * z; X[i + 2] = R[6] * x + R[7] * y + R[8] * z; } };
for (const pair of ["toy", "gemma"]) {
  const g0 = D[pair].early, n = g0.N, c = PG.u8(g0.c), w = PG.u8(g0.w), at = new Map();
  for (let i = 0; i < n; i++) at.set(c[i] * 1000 + w[i], i);
  const pos = {};
  for (const stg of STG) {
    const g = D[pair][stg], T = PG.q16(g.theory, n), M = PG.q16(g.model, n), m = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) m[d] += T[i * 3 + d] / n;
    let rr = 0; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) rr += (T[i * 3 + d] - m[d]) ** 2; rr = Math.sqrt(rr / n);
    const s = 0.36 / rr; for (let i = 0; i < n * 3; i++) { T[i] = (T[i] - m[i % 3]) * s; M[i] = (M[i] - m[i % 3]) * s; }
    pos[stg] = { T, M, g, m, s };
  }
  P[pair] = { n, c, w, at, pos, col: PG.ericArray(c, w) };
}
// step 2 in step 4's orientation: the toy's layer-2 scene turned (no scaling) so its forecast embedding lies like Gemma's
rot(P.toy.pos.mid.T, D.orient.toyMid); rot(P.toy.pos.mid.M, D.orient.toyMid);
// "Gemma against the toy" (step 5, and Free explore at both layers): Gemma's cells that the toy also has, the toy's
// centroids fitted onto Gemma's positions as steps 3 and 4 show them (computed by the builder), so in Gemma's frame: Gemma
// stays put and the toy comes to it. T holds the fitted toy, M Gemma's own centroids
{
  const gq = P.gemma, gi = PG.u16(D.gtoy.gi), n = gi.length, c = Uint8Array.from(gi, j => gq.c[j]), w = Uint8Array.from(gi, j => gq.w[j]), at = new Map();
  for (let i = 0; i < n; i++) at.set(c[i] * 1000 + w[i], i);
  const pos = {};
  for (const stg of STG) {
    const q = gq.pos[stg], A = PG.q16(D.gtoy[stg].A, n), M = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i++) A[i] = (A[i] - q.m[i % 3]) * q.s;
    for (let i = 0; i < n; i++) M.set(q.M.subarray(gi[i] * 3, gi[i] * 3 + 3), i * 3);
    pos[stg] = { T: A, M, g: q.g, r2: D.gtoy[stg].r2 };
  }
  P.gtoy = { n, c, w, at, pos, col: PG.ericArray(c, w) };
}
// which model's points each panel shows: "Gemma against the toy" keeps Gemma's own points on the right
const sideOf = (pair, side) => pair === "gtoy" && side === "R" ? "gemma" : pair;
const layerNo = g => g.label.split("layer ")[1];
// the words the panels use, in the steps and in Free explore alike
const centroidsSub = (model, stg) => `${model === "gemma" ? "Gemma-2-9B" : "toy model"}, layer ${layerNo(D[model][stg])}: (<i>c</i>, <i>w</i>) centroids`;
const theorySub = (model, stg) => stg === "early" ? D[model].early.theorySub
  : `all-newline forecast embedding, <i>D</i> = 32 · ${model === "gemma" ? "empirical token lengths 1–15" : "token lengths 2–8"}`;
const fitText = (target, r2) => `rotated and scaled to match ${target} · <b>R² ${r2.toFixed(2)}</b>`;
const theoryFit = (model, stg) => fitText("the theory", stg === "early" ? D[model].early.r2.reg : D[model].mid.r2.fc);
// each step's view: the coordinate plane (steps 1 and 3) from the angle in Kyle's screenshot of 2026-11-30, the forecast
// embeddings (steps 2, 4 and 5) from step 4's angle; Free explore starts each panel from the same angles
const FLAT = { az: -1.146, el: 0.925 }, FORECAST = { az: -0.72, el: 0.34 };
const CAM = { toy: { early: FLAT, mid: FORECAST }, gemma: { early: FLAT, mid: FORECAST }, gtoy: { early: FLAT, mid: FORECAST } };
const SIZE = 0.009 * qnum("cs", 1);

const sL = stage([["Theory", ""]], ""), sR = stage([["Activations", ""]], "");
sL.setState([1]); sR.setState([1]); sL.readout.classList.add("ls-left");
const note = document.createElement("div"); note.className = "fs-note"; note.textContent = "motion between steps only guides the eye"; sL.el.appendChild(note);
const VL = new PG.Viewer(sL.el, Object.assign({ padBottom: 30 }, CAM.toy.early)), VR = new PG.Viewer(sR.el, Object.assign({ padBottom: 100 }, CAM.toy.early));
VL.link(VR, true);                                // one turn for both panels in the steps; each keeps its own framing
const LAY = { L: {}, R: {} };                     // per panel, one point layer per model ("gtoy" on the right: Free explore only)
for (const pair of ["toy", "gemma", "gtoy"]) {
  LAY.L[pair] = VL.points({ n: P[pair].n, A: P[pair].pos.early.T, color: P[pair].col, size: SIZE, t: 1 });
  LAY.R[pair] = VR.points({ n: P[pair].n, A: P[pair].pos.early.M, color: P[pair].col, size: SIZE, t: 1 });
}
for (const side of ["L", "R"]) for (const p in LAY[side]) LAY[side][p].setVisible(p === "toy");
// labels on the toy's triangle, at three of its cells: the widest line's first and last characters, and the narrowest line
const LAB = [];
{
  const q = P.toy; let wMax = 0, wMin = 1e9; for (let i = 0; i < q.n; i++) { wMax = Math.max(wMax, q.w[i]); wMin = Math.min(wMin, q.w[i]); }
  const pickCell = (f, better) => { let b = -1; for (let i = 0; i < q.n; i++) if (f(i) && (b < 0 || better(i, b))) b = i; return b; };
  const start = pickCell(i => q.w[i] === wMax, (i, b) => q.c[i] < q.c[b]), end = pickCell(i => q.w[i] === wMax, (i, b) => q.c[i] > q.c[b]);
  const narrow = pickCell(i => q.w[i] === wMin, (i, b) => Math.abs(q.c[i] - wMin / 2) < Math.abs(q.c[b] - wMin / 2));
  for (const [V, side] of [[VL, "L"], [VR, "R"]]) for (const [i, html, cls] of [[start, "wide, start of line", "up"], [end, "wide, end of line", "lf"], [narrow, "narrow", "dn"]]) {
    const lab = V.label(() => LAY[side].toy.pos(i), html, "fs-pill " + cls); lab.setOpacity(0); lab.pref = cls; lab.V = V; LAB.push(lab);
  }
}
// each label goes on the first side (its preferred one, then right, left, above, below) that keeps it inside its panel
// and clear of the labels already placed there; run when a step's camera has arrived, and on resize
function placeLabels() {
  const placed = [];
  for (const lab of LAB) {
    if (lab.opacity < 0.5 || lab.el.style.display === "none") continue;
    const box = lab.V.stage.getBoundingClientRect();
    for (const side of [lab.pref, "rt", "lf", "up", "dn", "dr"]) {
      lab.el.className = "fs-pill " + side;
      const r = lab.el.getBoundingClientRect();
      const inside = r.left > box.left + 4 && r.right < box.right - 4 && r.top > box.top + 70 && r.bottom < box.bottom - 4;
      if (inside && !placed.some(q => r.left < q.right && q.left < r.right && r.top < q.bottom && q.top < r.bottom)) break;
    }
    placed.push(lab.el.getBoundingClientRect());
  }
}
let placeTimer = 0; const placeSoon = ms => { clearTimeout(placeTimer); placeTimer = setTimeout(placeLabels, ms); };
addEventListener("resize", () => placeSoon(200));
// the color key, bottom left of the activations panel
const keyEl = document.createElement("div"); keyEl.className = "fs-key"; sR.el.appendChild(keyEl);
const key = PG.ericKey(keyEl, "Position in line × width", { w: 96, h: 54 });

// what is on screen
const cur = { pair: "toy", stg: "early" };
let stops = [];
function retargetFrom(L, from, to, start, tgt, ms) {           // the new points start where the same cells were
  const S = new Float32Array(tgt), F = P[from], Q = P[to];
  // a cell the old set lacks starts at its nearest cell there, so it moves in with the rest instead of appearing at its end
  // (Kyle 2026-11-30: from step 5 back to step 4, Gemma's c = 10 column, which the toy does not have, popped in as a line)
  const near = (c, w) => { for (let d = 1; d <= 8; d++) for (const [dc, dw] of [[d, 0], [-d, 0], [0, d], [0, -d]]) {
    const i = F.at.get((c + dc) * 1000 + (w + dw)); if (i !== undefined) return i; } };
  for (let j = 0; j < Q.n; j++) { const i = F.at.get(Q.c[j] * 1000 + Q.w[j]) ?? near(Q.c[j], Q.w[j]); if (i !== undefined) S.set(start.pos(i), j * 3); }
  L.A.set(S); L.B.set(tgt); L.g.attributes.position.needsUpdate = true; L.g.attributes.pB.needsUpdate = true; L.setT(0);
  return PG.tween(ms, p => L.setT(p));
}
// a panel moves between two steps only when it shows the same thing in both: the same task's theory (or the toy fitted
// into its frame) on the left, the same model's centroids on the right (Kyle 2026-11-30: toy layer 2 to Gemma layer 10 made
// no sense as motion). Otherwise it fades and cuts. So 1<->2 and 3<->4 move, 2<->3 fades, and 4<->5 keeps Gemma still on
// the right while the left morphs from Gemma's theory into the toy
const SRC = { L: { toy: "toy task", gemma: "Gemma task", gtoy: "Gemma task" }, R: { toy: "toy centroids", gemma: "Gemma centroids" } };
const fadeTok = { L: 0, R: 0 };
function place(L, P3) { L.A.set(P3); L.B.set(P3); L.g.attributes.position.needsUpdate = true; L.g.attributes.pB.needsUpdate = true; L.setT(1); }
function show(pair, stg, ms) {
  const a = CAM[pair][stg];
  stops.forEach(f => f()); stops = [];
  for (const side of ["L", "R"]) {
    const V = side === "L" ? VL : VR, st = side === "L" ? sL : sR;
    const pb = sideOf(pair, side), pa = sideOf(cur.pair, side), q = P[pb];
    const tgt = side === "L" ? q.pos[stg].T : q.pos[stg].M, La = LAY[side][pa], Lb = LAY[side][pb];
    // each panel framed on its own points; the toy fitted into Gemma's frame keeps the frame Gemma's theory had
    const frameOn = side === "L" && pb === "gtoy" ? P.gemma.pos[stg].T : tgt;
    const view = V.fitHome([frameOn], Object.assign({ margin: 1.08 }, a), false);
    const swap = () => { for (const p in LAY[side]) LAY[side][p].setVisible(p === pb); };
    const tok = ++fadeTok[side];
    if (!ms) { place(Lb, tgt); swap(); V.setView(view, true); st.el.classList.remove("ls-fading"); }
    else if (SRC[side][pb] === SRC[side][pa]) {                 // the same thing: it moves (or stays, if nothing changed)
      stops.push(pb === pa ? Lb.retarget(tgt, ms) : retargetFrom(Lb, pa, pb, La, tgt, ms));
      swap(); V.flyTo(view, 900); st.el.classList.remove("ls-fading");
    } else {                                                    // something else: a quick fade and a cut
      st.el.classList.add("ls-fading");
      setTimeout(() => { if (tok !== fadeTok[side]) return; place(Lb, tgt); swap(); V.setView(view, true); V.moved = false; st.el.classList.remove("ls-fading"); }, 200);
    }
    V.moved = false;
  }
  Object.assign(cur, { pair, stg });
  // titles and the fits: Gemma's (or the toy's) fit to the theory on the right; in "Gemma against the toy" also the toy's
  // fit onto Gemma, on the left. Step 5 compares two models, so both panels are "Activations" (Kyle 2026-11-30)
  const mR = sideOf(pair, "R");
  sL.items[0].innerHTML = pair === "gtoy" ? `<b>Activations</b><span>${centroidsSub("toy", stg)}</span>` : `<b>Theory</b><span>${theorySub(pair, stg)}</span>`;
  sR.items[0].innerHTML = `<b>Activations</b><span>${centroidsSub(mR, stg)}</span>`;
  sR.readout.style.display = ""; sR.readout.innerHTML = theoryFit(mR, stg);
  sL.readout.style.display = pair === "gtoy" ? "" : "none";
  if (pair === "gtoy") sL.readout.innerHTML = fitText("Gemma", P.gtoy.pos[stg].r2);
}

const STEPS = [
  { label: "Toy, layer 1", pair: "toy", stg: "early", labels: true },
  { label: "Toy, layer 2", pair: "toy", stg: "mid", labels: true },
  { label: "Gemma, layer 10", pair: "gemma", stg: "early" },
  { label: "Gemma, layer 15", pair: "gemma", stg: "mid" },
  { label: "Gemma against the toy", pair: "gtoy", stg: "mid" },
];
const app = document.getElementById("app"), stagesEl = document.getElementById("stages"), ctlEl = document.getElementById("controls");
const topBar = document.createElement("div"); topBar.className = "pg-top"; stagesEl.after(topBar);
ctlEl.style.display = "none";
const step0 = Math.min(STEPS.length, Math.max(1, qnum("step", 1))) - 1;
const stepSeg = PG.seg(topBar, STEPS.map((s, i) => ({ value: String(i), label: `<span class="n">${i + 1}</span><span>${s.label}</span>` })),
  String(step0), v => go(+v), "Step");
stepSeg.el.classList.add("fe-steps");
// Free explore, as on figures 22 and 24: a tinted button at the top right of the activations panel (under the bar on
// phones); in Free explore it reads "Back to steps" and the controls take the steps' place in the bar, so the figure keeps
// its height
const feRow = document.createElement("div"); feRow.className = "fe-free"; topBar.appendChild(feRow);
const feBox = name => { const b = document.createElement("div"); b.className = "pg-ctl";
  if (name) { const s = document.createElement("span"); s.className = "pg-name"; s.textContent = name; b.appendChild(s); } feRow.appendChild(b); return b; };
const fePill = document.createElement("div"); fePill.className = "pg-seg fe-pill";
const feBtn = document.createElement("button"); feBtn.type = "button"; feBtn.setAttribute("aria-pressed", "false"); fePill.appendChild(feBtn);
const FE_ICON = { free: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M2 4h12M2 8h12M2 12h12"/><circle cx="5" cy="4" r="1.6" fill="#edf2ff"/><circle cx="11" cy="8" r="1.6" fill="#edf2ff"/><circle cx="7" cy="12" r="1.6" fill="#edf2ff"/></svg>',
                  back: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 8H3M7 4L3 8l4 4"/></svg>' };
const feLabel = on => { feBtn.innerHTML = on ? `${FE_ICON.back}<span>Back to steps</span>` : `${FE_ICON.free}<span>Free explore</span>`; };
feLabel(false);
const feCorner = document.createElement("div"); feCorner.className = "fe-corner"; sR.el.appendChild(feCorner); sR.el.classList.add("ls-haspill");
const feNarrow = matchMedia("(max-width: 760px)");
const placePill = () => (feNarrow.matches ? topBar : feCorner).appendChild(fePill);
placePill(); feNarrow.addEventListener("change", placePill);
// Free explore's Theory / Activations switch: on the panels, centred at the bottom, so it is clearly there to be used
// (Kyle 2026-11-30); in the bar on phones, where the panels stack
const showWrap = document.createElement("div"); showWrap.style.display = "none";
const placeShow = () => { if (feNarrow.matches) { showWrap.className = "pg-ctl"; feRow.appendChild(showWrap); }
  else { showWrap.className = "pg-frametoggle ls-showtoggle"; stagesEl.appendChild(showWrap); } };
placeShow(); feNarrow.addEventListener("change", placeShow);
feBtn.addEventListener("click", () => free ? leaveFree() : enterFree());

let free = false, stepNow = step0, fadeAllTok = 0, peers = null;
function fadeBoth(fn) {                          // both panels fade out, change, and fade back in
  const t = ++fadeAllTok; sL.el.classList.add("ls-fading"); sR.el.classList.add("ls-fading");
  setTimeout(() => { if (t !== fadeAllTok) return; fn(); sL.el.classList.remove("ls-fading"); sR.el.classList.remove("ls-fading"); }, 200);
}
function go(i, first) {
  const wasFree = free;
  free = false; stepNow = i; topBar.classList.remove("free"); feLabel(false); note.style.display = ""; showWrap.style.display = "none";
  for (const st of [sL, sR]) st.el.classList.remove("ls-free");
  if (peers) { VL.peers = peers.L; VR.peers = peers.R; peers = null; }    // the steps turn both panels together again
  const s = STEPS[i];
  const labels = () => { LAB.forEach(l => l.setOpacity(s.labels ? 1 : 0)); if (s.labels) placeSoon(first || wasFree ? 300 : 1000); };
  if (wasFree) { fadeBoth(() => { show(s.pair, s.stg, 0); labels(); }); return; }
  show(s.pair, s.stg, first ? 0 : 1300); labels();
}

// Free explore: the side-by-side page (make_layers_split.py) on the same two panels. Left the early layer, right the
// later one; Show switches both panels between the theory and the activations (with "Gemma against the toy": between the
// toy's centroids, fitted onto Gemma's, and Gemma's own)
// with "Gemma against the toy" the switch names the models as the subtitles do, so no two buttons in the bar read the same
const FREE_STG = { L: "early", R: "mid" }, SHOW_WORDS = { toy: ["Theory", "Activations"], gemma: ["Theory", "Activations"], gtoy: ["Toy model", "Gemma-2-9B"] };
let fe = null, segModel = null, segShow = null;
function freeTitles() {
  for (const side of ["L", "R"]) {
    const st = side === "L" ? sL : sR, stg = FREE_STG[side], m = fe.pair, where = side === "L" ? "Earlier layer" : "Later layer";
    let head = "Activations", sub, fit;
    if (m === "gtoy") { sub = centroidsSub(fe.show ? "gemma" : "toy", stg); fit = fe.show ? theoryFit("gemma", stg) : fitText("Gemma", P.gtoy.pos[stg].r2); }
    else if (fe.show) { sub = centroidsSub(m, stg); fit = theoryFit(m, stg); }
    else { head = "Theory"; sub = theorySub(m, stg); fit = null; }
    st.items[0].innerHTML = `<b>${where} · ${head}</b><span>${sub}</span>`;      // where in the model, then what is shown
    st.readout.style.display = fit ? "" : "none"; if (fit) st.readout.innerHTML = fit;
  }
}
function freeShow(morph) {
  stops.forEach(f => f()); stops = [];
  for (const side of ["L", "R"]) {
    const V = side === "L" ? VL : VR, stg = FREE_STG[side], q = P[fe.pair].pos[stg], tgt = fe.show ? q.M : q.T, Lb = LAY[side][fe.pair];
    ++fadeTok[side];                                           // cancels a step's pending fade
    if (morph) { stops.push(Lb.retarget(tgt, 1300)); continue; }
    place(Lb, tgt); for (const p in LAY[side]) LAY[side][p].setVisible(p === fe.pair);
    // framed on both ends of the switch, so switching never reframes
    V.setView(V.fitHome([q.T, q.M], Object.assign({ margin: 1.08 }, CAM[fe.pair][stg]), false), true); V.moved = false;
  }
  freeTitles();
}
function showWords() {
  segShow.el.querySelectorAll("button").forEach((b, i) => { b.innerHTML = SHOW_WORDS[fe.pair][i]; });
  segShow.el.setAttribute("aria-label", fe.pair === "gtoy" ? "Show the toy model's or Gemma-2-9B's centroids, in both panels" : "Show the theory or the activations, in both panels");
}
function enterFree(first) {
  const s = STEPS[stepNow], QM = first ? PG.query.get("model") : null, QS = first ? PG.query.get("show") : null;
  const pair = ["toy", "gemma", "gtoy"].includes(QM) ? QM : s.pair;
  // opens on the activations; with "Gemma against the toy", on the toy fitted onto Gemma (as in step 5)
  fe = { pair, show: QS ? +["activations", "gemma"].includes(QS) : +(pair !== "gtoy") };
  free = true; topBar.classList.add("free"); feLabel(true); note.style.display = "none"; showWrap.style.display = "";
  for (const st of [sL, sR]) st.el.classList.add("ls-free");
  LAB.forEach(l => l.setOpacity(0));
  if (!peers) { peers = { L: VL.peers, R: VR.peers }; VL.peers = []; VR.peers = []; }   // each panel its own camera
  if (!segModel) {
    segModel = PG.seg(feBox("Model"), [{ value: "toy", label: "Toy" }, { value: "gemma", label: "Gemma" }, { value: "gtoy", label: "Gemma against the toy" }],
      fe.pair, v => { fe.pair = v; showWords(); fadeBoth(() => freeShow(false)); }, "Model");
    segShow = PG.seg(showWrap, [{ value: "0", label: "Theory" }, { value: "1", label: "Activations" }],
      String(fe.show), v => { fe.show = +v; freeShow(true); }, "Show the theory or the activations, in both panels");
  }
  segModel.set(fe.pair); segShow.set(String(fe.show)); showWords();
  if (first) freeShow(false); else fadeBoth(() => freeShow(false));
}
function leaveFree() { stepSeg.set(String(stepNow)); go(stepNow); }      // back to the step you left

// hover: the cell's numbers, and a ring on the same cell in the other panel
const rings = { L: ring(VL), R: ring(VR) };
const shownIn = side => free ? fe.pair : sideOf(cur.pair, side);          // which model's points a panel shows
for (const [V, side, other] of [[VL, "L", "R"], [VR, "R", "L"]]) {
  V.onHover = (hit, x, y) => {
    if (!hit) { V._hideTip(); if (key) key.mark(null); rings.L.show(null); rings.R.show(null); return; }
    const q = P[shownIn(side)], i = hit.i, k = q.c[i] * 1000 + q.w[i];
    V.showTip(`<i>c</i> = ${q.c[i]} · <i>w</i> = ${q.w[i]} · <i>r</i> = ${q.w[i] - q.c[i]}`, x, y);
    key.mark(q.c[i], q.w[i]);
    const op = shownIn(other), j = P[op].at.get(k);
    rings[side].show(null); rings[other].show(j === undefined ? null : LAY[other][op].pos(j));
  };
}

go(step0, true);
if (PG.query.has("free")) enterFree(true);
"""


if __name__ == "__main__":
    lay = json.load(open(os.path.join(W.DATADIR, "data_theory_layers.json")))
    extra = json.load(open(os.path.join(W.DATADIR, "data_theory_layers_steps.json")))
    data = dict(lay, orient=extra["orient"], gtoy=extra["gtoy"])
    W.CSS = W.CSS + CSS_EXTRA
    W.page(NAME, "Theory vs model, step by step", SCRIPT, data, default_layout="split", has_morph=False)
