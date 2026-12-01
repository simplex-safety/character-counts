# Shared page shell of the interactive figures in this directory, and the page script of figure 23
# (Gemma-2-9B layer 10, raw-activation PCs against centroid PCs).
#
# page() writes one self-contained HTML file to figures/: the CSS and layout below, pgviz.js
# (widgets/pgviz.js; points, cameras, hover and labels on three.js r128), the progress x width
# colormap (widgets/eric_color.js), the page's script and its data, all inlined. The figure scripts
# (fig_*.py) import this module; it builds nothing by itself.
#
# It also holds the page scripts of earlier versions of the figures, which the post no longer uses.
#
# URL parameters understood by every page: cs=, as=, ao= (point sizes and opacity), layout=split|morph|hybrid,
# debug=1 (camera state for headless checks).
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from widget_common import eric_color_js  # noqa: E402

PGVIZ = open(os.path.join(HERE, "widgets", "pgviz.js")).read()
# variants (Kyle 2026-10-21): --variant tok1_8 builds the same pages on the 1-8 toy, from and into final/tok1_8/
# (make_figure_data.py --variant writes its data_*.json; only the default is shipped); RELABEL fixes the few strings naming the task
VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else ""
OUTDIR = os.path.join(HERE, "figures")          # pages
DATADIR = os.path.join(HERE, "data")            # their payloads (make_figure_data.py)
_TASK18 = {"Toy model · 2–8 task": "Toy model · 1–8 task", "against the 2–8 task": "against the 1–8 task"}
_NOTE = ("<h1>Final widgets · round 3</h1>",
         "<h1>Final widgets · {name}</h1>\n<p><b>Variant:</b> the toy trained on token lengths 1–8 ({spec}) against the 1–8 theory, "
         "in place of the 2–8 toy; the Gemma panels are unchanged.</p>")
RELABEL = {"tok1_8": {**_TASK18, _NOTE[0]: _NOTE[1].format(name="1–8 toy", spec="run 26f44379, same d = 8 architecture")},
           "tok1_8_d16": {**_TASK18, _NOTE[0]: _NOTE[1].format(name="1–8 toy, d = 16", spec="run f25151cc, d = 16, 4 layers, 2 heads; "
                          "early layer = layer 1 (mid), the residual stream between block 1's attention and its MLP, where its register sits"),
                          "Toy model · layer 1": "Toy model · layer 1 (mid)", "toy model's layer-1 activations": "toy model's layer-1 (mid) activations", "layer 1, fit onto": "layer 1 (mid), fit onto", "layer 1, own top-3": "layer 1 (mid), own top-3",
                          "(toy layer 1, Gemma layer 10)": "(toy layer 1 (mid), Gemma layer 10)"},
           "fit3": {_NOTE[0]: "<h1>Final widgets · 3-PC fits</h1>\n<p><b>Variant:</b> the 2–8 toy as published, but every model-to-target "
                    "fit uses 3 numbers per cell on both sides (the top-3 PCs, and the theory's top 3) instead of 6.</p>"},
           "tok1_8_long": {**_TASK18, _NOTE[0]: _NOTE[1].format(name="1–8 toy, d = 8, 200k steps",
                                                               spec="run 7e8c9dec, d = 8, trained 200k steps instead of 45k; early layer = "
                                                                    "layer 1 (mid), between block 1's attention and its MLP, where its register sits"),
                           "Toy model · layer 1": "Toy model · layer 1 (mid)", "toy model's layer-1 activations": "toy model's layer-1 (mid) activations", "layer 1, fit onto": "layer 1 (mid), fit onto", "layer 1, own top-3": "layer 1 (mid), own top-3",
                           "(toy layer 1, Gemma layer 10)": "(toy layer 1 (mid), Gemma layer 10)"}
           }.get(VARIANT, {})


def relabel(text):
    for a, b in RELABEL.items():
        text = text.replace(a, b)
    return text
THREE = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"

CSS = r"""
:root{--ink:#1d1d1f;--muted:#6e6e73;--faint:#a1a1a6;--rule:#e6e6eb;--chip:#f3f3f6;
  --ui:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#fff;color:var(--ink);font-family:var(--ui);-webkit-font-smoothing:antialiased}
.pg{max-width:1120px;margin:0 auto;padding:10px 12px 14px;height:100vh;max-height:860px;min-height:500px;display:flex;flex-direction:column}
.pg-stages{display:flex;gap:12px;flex:1 1 auto;min-height:0}
/* the blog sizes embeds by measuring them with the frame collapsed to 0 px (embed-fit.js); a page that fills
   its frame (100vh) has no natural height then, so it gets one while it is being measured. Unchanged in Notion */
@media (max-height:120px){.pg{height:720px}}
.pg-stage{position:relative;flex:1 1 0;min-width:0;min-height:300px;border-radius:16px;
  background:radial-gradient(120% 100% at 50% 0%,#ffffff 0%,#fbfbfd 70%,#f5f5f8 100%);overflow:hidden}
.pg-stage::after{content:"";position:absolute;inset:0;border-radius:16px;box-shadow:inset 0 0 0 1px var(--rule);pointer-events:none;z-index:4}
.pg-canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:none;outline:none;z-index:1}
.pg-canvas.dragging{cursor:grabbing}
.pg-overlay{position:absolute;inset:0;pointer-events:none;overflow:hidden;z-index:2}
.pg-label{position:absolute;transform:translate(-50%,-50%);font-size:11.5px;color:var(--muted);white-space:nowrap;
  font-variant-numeric:tabular-nums}
.pg-axis{position:absolute;transform:translate(-50%,-50%);font-size:13px;color:var(--ink);font-style:italic;
  font-family:"STIX Two Text","Times New Roman",Times,serif;white-space:nowrap}
.ready .pg-label,.ready .pg-axis{transition:opacity .25s}
.pg-state{position:absolute;left:18px;top:15px;pointer-events:none;z-index:3}
.pg-state>div:not(.pg-frametoggle){position:absolute;left:0;top:0;white-space:nowrap}
.ready .pg-state>div:not(.pg-frametoggle){transition:opacity .2s}
.pg-state>div>b{display:block;font-size:14px;font-weight:650;letter-spacing:-0.01em}
.pg-state>div>span{display:block;font-size:12px;color:var(--muted);margin-top:2px}
.pg-readout{position:absolute;right:14px;top:13px;background:rgba(243,243,246,.92);border-radius:999px;padding:6px 12px;
  font-size:12px;color:var(--ink);font-variant-numeric:tabular-nums;pointer-events:none;backdrop-filter:blur(6px);z-index:3}
.pg-readout b{font-weight:650}
.pg-corner{position:absolute;left:14px;bottom:12px;pointer-events:none;z-index:3}
.pg-hint{position:absolute;right:16px;bottom:13px;font-size:11px;color:var(--faint);transition:opacity .8s;pointer-events:none;z-index:3}
.touched .pg-hint{opacity:0}
.pg-tip{position:absolute;left:0;top:0;pointer-events:none;background:rgba(29,29,31,.93);color:#fff;font-size:12px;line-height:1.35;
  padding:6px 9px;border-radius:8px;white-space:nowrap;font-variant-numeric:tabular-nums;
  box-shadow:0 4px 14px rgba(0,0,0,.18);z-index:6}
.pg-tip i{font-family:"STIX Two Text","Times New Roman",Times,serif;font-size:13px}
.pg-key{background:rgba(255,255,255,.86);border-radius:10px;padding:7px 9px 6px;box-shadow:0 0 0 1px var(--rule);backdrop-filter:blur(6px)}
.pg-key-t{font-size:10.5px;font-weight:650;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:5px}
.pg-key-plot{position:relative;line-height:0}
.pg-key-dot{position:absolute;width:9px;height:9px;margin:-4.5px 0 0 -4.5px;border-radius:50%;border:2px solid #1d1d1f;background:#fff0;box-shadow:0 0 0 1.5px #fff}
.pg-key-ax{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-top:4px;gap:10px}
.pg-key-ax i,.pg-key-t i{font-family:"STIX Two Text","Times New Roman",Times,serif;font-size:12px;text-transform:none}
.pg-bar{position:relative;height:9px;border-radius:5px}
.pg-bar-ticks{position:relative;height:14px;font-size:10px;color:var(--muted)}
.pg-bar-ticks span{position:absolute;top:3px;transform:translateX(-50%);font-variant-numeric:tabular-nums}
.pg-bar-mark{position:absolute;top:-3px;width:3px;height:15px;margin-left:-1.5px;background:#1d1d1f;border-radius:2px;box-shadow:0 0 0 1.5px #fff}
.pg-ringwrap{position:absolute;transform:translate(-50%,-50%);pointer-events:none}
.pg-ring{width:18px;height:18px;border-radius:50%;border:2px solid #1d1d1f;box-shadow:0 0 0 2px rgba(255,255,255,.9)}
.pg-controls{flex:0 0 auto;display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;justify-content:center;margin-top:12px}
.pg-ctl{display:flex;align-items:center;gap:10px}
.pg-ctl>.pg-name{font-size:11px;font-weight:650;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.pg-seg{display:inline-flex;background:var(--chip);border-radius:11px;padding:3px;gap:2px}
.pg-seg button{border:0;background:transparent;font:inherit;font-size:13px;color:var(--ink);padding:6px 13px;border-radius:8px;cursor:pointer;white-space:nowrap;
  transition:background .15s,box-shadow .15s}
.pg-seg button:hover{background:rgba(255,255,255,.55)}
.pg-seg button[aria-pressed=true]{background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.12),0 0 0 .5px rgba(0,0,0,.05);font-weight:600}
.pg-seg button i{font-family:"STIX Two Text","Times New Roman",Times,serif;font-size:14px}
.pg-seg.off{opacity:.4}
.pg-seg button.off{opacity:.35;cursor:default}
.pg-frametoggle{position:absolute;left:50%;bottom:14px;transform:translateX(-50%);z-index:5;pointer-events:auto}
/* layer slider in the visual language of the post's other figures (Eric's layer-panel.js; Kyle 2026-10-22): bold
   "Layer N" label with tabular digits, a thin track with a tick per layer, a black round thumb, orange marks */
.pg-layer{display:flex;align-items:center;gap:10px;font-size:13px;color:#2a2a2a}
.pg-layer .lp-label{font-weight:600;white-space:nowrap;min-width:4.6em;text-align:right;font-variant-numeric:tabular-nums}
.pg-layer .lp-wrap{position:relative;width:260px;max-width:52vw;height:18px}
.pg-layer input{-webkit-appearance:none;appearance:none;position:relative;width:100%;height:100%;margin:0;background:transparent;cursor:pointer;z-index:1}
.pg-layer input::-webkit-slider-runnable-track{height:2px;background:#ccc}
.pg-layer input::-webkit-slider-thumb{-webkit-appearance:none;width:12px;height:12px;margin-top:-5px;border-radius:50%;background:#111}
.pg-layer input::-moz-range-track{height:2px;background:#ccc}
.pg-layer input::-moz-range-thumb{width:12px;height:12px;border:none;border-radius:50%;background:#111}
.pg-layer input:focus-visible{outline:2px solid rgba(0,0,0,.25);outline-offset:3px;border-radius:4px}
.pg-layer .lp-t{position:absolute;top:12px;width:1px;height:4px;background:#bbb;pointer-events:none}
.pg-layer .lp-marker{position:absolute;top:1px;width:3px;height:14px;background:rgba(255,136,0,.55);border-radius:1px;pointer-events:none}
.pg-frametoggle .pg-seg{background:rgba(234,234,239,.92);backdrop-filter:blur(8px);box-shadow:0 1px 6px rgba(0,0,0,.06)}
.pg-cat{display:flex;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--ink)}
.pg-cat-i{display:inline-flex;align-items:center;gap:5px;padding:1px 4px 1px 2px;border-radius:6px}
.pg-cat-i.on{box-shadow:0 0 0 1.5px #1d1d1f}
.pg-cat-sw{width:11px;height:11px;border-radius:50%;box-shadow:inset 0 0 0 .5px rgba(0,0,0,.15)}
.pg-slider{display:flex;align-items:center;gap:11px;font-size:13px;color:var(--ink)}
.pg-slider.off{opacity:.4}
.pg-slider .pg-end{white-space:nowrap}
.pg-slider input[type=range]{-webkit-appearance:none;appearance:none;width:210px;height:4px;border-radius:2px;outline:none;margin:0;
  background:linear-gradient(90deg,#1d1d1f var(--fill,0%),var(--rule) var(--fill,0%))}
.pg-slider input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;cursor:pointer;
  box-shadow:0 1px 4px rgba(0,0,0,.28),0 0 0 .5px rgba(0,0,0,.12)}
.pg-slider input[type=range]::-moz-range-thumb{width:20px;height:20px;border:0;border-radius:50%;background:#fff;cursor:pointer;
  box-shadow:0 1px 4px rgba(0,0,0,.28),0 0 0 .5px rgba(0,0,0,.12)}
.pg-dval{min-width:58px;font-variant-numeric:tabular-nums;font-size:13px}
.pg-dval i{font-family:"STIX Two Text","Times New Roman",Times,serif;font-size:14px}
.pg-keyctl{order:99}
.compact .pg-hint{display:none}

@media (max-width:760px){.pg-readout{top:auto;bottom:10px;right:10px}.pg-stage.has-toggle .pg-readout{bottom:58px}}
.pg-keyctl .pg-key{display:flex;align-items:center;gap:10px;padding:5px 10px;box-shadow:none;background:transparent}
.pg-keyctl .pg-key-t{margin:0}
.pg-keyctl .pg-key-ax{display:none}
.pg-play{width:30px;height:30px;border-radius:50%;border:0;background:var(--chip);color:var(--ink);cursor:pointer;display:grid;place-items:center}
.pg-play:hover{background:#e9e9ee}
.pg-play.on{background:#1d1d1f;color:#fff}
.pg-tunectl{order:98;position:relative}
.pg-tune summary{list-style:none;cursor:pointer;font-size:12.5px;color:var(--muted);padding:6px 12px;border-radius:999px;background:var(--chip);
  display:flex;align-items:center;gap:6px;user-select:none}
.pg-tune summary::-webkit-details-marker{display:none}
.pg-tune summary:hover,.pg-tune[open] summary{color:var(--ink);background:#e9e9ee}
.pg-tune-panel{position:absolute;bottom:calc(100% + 8px);right:0;background:#fff;border-radius:12px;padding:8px 14px 10px;z-index:30;width:290px;
  box-shadow:0 10px 30px rgba(0,0,0,.16),0 0 0 1px var(--rule)}
.pg-tune-h{font-size:10.5px;font-weight:650;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin:8px 0 3px}
.pg-tune-s{display:flex;align-items:center;gap:8px;font-size:12px;margin:2px 0}
.pg-tune-s span{width:54px;color:var(--muted)}
.pg-tune-s input{flex:1;min-width:0;accent-color:#1d1d1f}
.pg-tune-s output{width:44px;text-align:right;font-variant-numeric:tabular-nums}
.pg-tune-url{margin-top:8px;font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);user-select:all}
@media (max-width:760px){.pg{height:auto;max-height:none}.pg-stages{flex-direction:column;flex:none}.pg-stage{flex:none;height:420px}
  .pg-slider input[type=range]{width:170px}.pg-hint{display:none}.pg-tune-panel{right:auto;left:50%;transform:translateX(-50%)}}
"""


def page(name, title, script, data, default_layout="hybrid", has_morph=True):
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<script src="{THREE}"></script>
<style>{CSS}</style></head>
<body><div class="pg" id="app"><div class="pg-stages" id="stages"></div><div class="pg-controls" id="controls"></div></div>
<script id="data" type="application/json">{json.dumps(data, separators=(",", ":"))}</script>
<script>
{eric_color_js()}
{PGVIZ}
</script>
<script>
const DEFAULT_LAYOUT = "{default_layout}", HAS_MORPH = {"true" if has_morph else "false"};
{COMMON}
{script}
PG.settle();
</script>
</body></html>"""
    os.makedirs(OUTDIR, exist_ok=True); path = os.path.join(OUTDIR, name)
    with open(path, "w") as f:
        f.write(relabel(body))
    print(f"wrote {name} ({os.path.getsize(path) / 1e6:.2f} MB)")


# shared page helpers: layout, stages, control rows, the blend control, the point-size popover, notes
COMMON = r"""
const LQ = PG.query.get("layout");
let LAYOUT = ["hybrid", "morph", "split"].includes(LQ) ? LQ : DEFAULT_LAYOUT;
if (LAYOUT === "hybrid" && !HAS_MORPH) LAYOUT = "split";
const TWO = LAYOUT !== "morph", HYB = LAYOUT === "hybrid";
const COMPACT = TWO || matchMedia("(max-width: 760px)").matches;
if (COMPACT) document.documentElement.classList.add("compact");
const qnum = (k, d) => PG.query.has(k) ? +PG.query.get(k) : d;
setTimeout(() => document.body.classList.add("ready"), 400);      // no fades while the page settles
if (PG.query.has("debug")) setTimeout(() => {                    // camera state for headless checks (?debug=1, --dump-dom)
  const pre = document.createElement("pre"); pre.id = "dbg"; document.body.appendChild(pre);
  pre.textContent = JSON.stringify((window.__viewers || []).map(V => ({ az: V.az, el: V.el, zoom: V.zoom, dist: V.dist, target: V.target.toArray(),
    W: V.W, H: V.H, aspect: V.camera.aspect, home: V.home.zoom, moved: V.moved, layers: V.layers.map(L => [L.n, L.visible, L.t]) })));
}, +(PG.query.get("debug")) > 1 ? +PG.query.get("debug") : 3000);
if (PG.query.has("hover")) setTimeout(() => {
  const [fx, fy] = PG.query.get("hover").split(",").map(Number), V = window.__viewers[+(PG.query.get("hv") || 0)];
  const r = V.canvas.getBoundingClientRect(), hit = V.pick(fx * r.width, fy * r.height, 40);
  if (hit) { const p = hit.layer.pos(hit.i), s = V.project(p[0], p[1], p[2]);
    V.canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: r.left + s[0], clientY: r.top + s[1], bubbles: true })); }
}, 2500);
function stage(states, readout, hint = "Drag to rotate · click, then scroll to zoom · double-click to reset") {
  const el = document.createElement("div"); el.className = "pg-stage"; document.getElementById("stages").appendChild(el);
  const st = document.createElement("div"); st.className = "pg-state"; el.appendChild(st);
  const items = states.map(([b, s]) => { const d = document.createElement("div"); d.innerHTML = `<b>${b}</b><span>${s}</span>`; st.appendChild(d); return d; });
  let ro = null; if (readout !== null && readout !== undefined) { ro = document.createElement("div"); ro.className = "pg-readout"; ro.innerHTML = readout; el.appendChild(ro); }
  const corner = document.createElement("div"); corner.className = "pg-corner"; el.appendChild(corner);
  const h = document.createElement("div"); h.className = "pg-hint"; h.textContent = hint; el.appendChild(h);
  return { el, corner, readout: ro, items, setState(w) { items.forEach((d, i) => d.style.opacity = Math.max(0, Math.min(1, w[i] ?? 0))); } };
}
function ctl(name) {
  const box = document.createElement("div"); box.className = "pg-ctl";
  if (name) { const s = document.createElement("span"); s.className = "pg-name"; s.textContent = name; box.appendChild(s); }
  document.getElementById("controls").appendChild(box); return box;
}
function keyHost(st) {
  if (!COMPACT) return st.corner;
  const box = ctl(null); box.classList.add("pg-keyctl"); return box;
}
const KEYSIZE = COMPACT ? { w: 92, h: 52 } : {}, BARSIZE = COMPACT ? { w: 150 } : {};
function onVisible(el, fn) {                    // run once when at least half the widget is on screen
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: 0.5 });
  io.observe(el);
}
function ring(viewer) {                          // a hollow marker that follows a 3-D point
  let p = null; const lab = viewer.label(() => p, '<div class="pg-ring"></div>', "pg-ringwrap"); lab.setOpacity(0);
  return { show(q) { p = q; lab.setOpacity(q ? 1 : 0); viewer.dirty = true; } };
}
// a two-way toggle that plays the transition between each point's two positions (Kyle 2026-10-17: no slider,
// so nobody parks on an in-between blend, which means nothing). One panel: the intro plays A -> B once. Side by
// side + morph: the intro plays A -> B, holds, and comes back, so the left panel rests on A.
function roundTrip(apply, from, onBack) {
  if (PG.FREEZE !== null) { apply(PG.ease(PG.FREEZE)); return () => {}; }
  const up = 1500 * (1 - from) + 150, hold = 1300, down = 1500, t0 = performance.now(); let stopped = false, back = false;
  (function step() {                             // performance.now() only (see PG.tween: rAF's clock lags in iframes)
    if (stopped) return; const e = Math.max(0, performance.now() - t0);
    if (e < up) apply(from + (1 - from) * PG.ease(e / up));
    else if (e < up + hold) apply(1);
    else if (e < up + hold + down) { if (!back) { back = true; if (onBack) onBack(); } apply(1 - PG.ease((e - up - hold) / down)); }
    else { apply(0); return; }
    requestAnimationFrame(step);
  })();
  return () => { stopped = true; };
}
// a segmented control at the bottom centre of the pane it changes (Kyle 2026-10-17); camera fits keep that strip clear
const PAD = 60;
function frameToggle(st, opts, value, onChange, aria) {
  const box = document.createElement("div"); box.className = "pg-frametoggle"; st.el.appendChild(box);
  return PG.seg(box, opts, value, onChange, aria);
}
function morphToggle(o) {                        // o: { set(t), labels: [A, B], stage, introEl, aria }
  let T = 0, stop = null;
  const apply = t => { T = t; o.set(t); };
  const halt = () => { if (stop) { stop(); stop = null; } };
  const to = (b, ms = 1300) => { halt(); const a = T; if (a !== b) stop = PG.tween(ms * Math.abs(b - a) + 150, p => apply(a + (b - a) * p)); };
  const opts = [{ value: "A", label: o.labels[0] }, { value: "B", label: o.labels[1] }], pick = v => to(v === "B" ? 1 : 0);
  const seg = o.stage ? frameToggle(o.stage, opts, "A", pick, o.aria) : PG.seg(ctl(null), opts, "A", pick, o.aria);
  if (PG.query.has("t")) { const t = +PG.query.get("t"); seg.set(t >= 0.5 ? "B" : "A"); apply(t); }          // (fractions: debug only)
  else onVisible(o.introEl, () => setTimeout(() => {
    halt(); seg.set("B");
    if (HYB) stop = roundTrip(apply, T, () => seg.set("A")); else to(1, 1700);
  }, 500));
  return { get t() { return T; }, seg };
}
// point-size popover (Kyle 2026-10-06: "I just want to be able to play around with them"); groups:
// [{ name, key, size, setSize(mult), alpha?, akey?, setAlpha?(a) }]; values start from the URL and the panel shows the fragment
function tuner(groups) {
  const box = ctl(null); box.classList.add("pg-tunectl");
  const det = document.createElement("details"); det.className = "pg-tune";
  det.innerHTML = '<summary><svg width="13" height="13" viewBox="0 0 16 16"><circle cx="4" cy="8" r="2" fill="currentColor"/><circle cx="11" cy="8" r="4" fill="currentColor"/></svg>Points</summary>';
  const panel = document.createElement("div"); panel.className = "pg-tune-panel"; det.appendChild(panel); box.appendChild(det);
  const url = document.createElement("div"); url.className = "pg-tune-url"; const vals = {};
  const show = () => { url.textContent = Object.entries(vals).map(([k, v]) => `${k}=${v}`).join("&"); };
  for (const g of groups) {
    const h = document.createElement("div"); h.className = "pg-tune-h"; h.textContent = g.name; panel.appendChild(h);
    const mk = (label, min, max, val, txt, key, store, on) => {
      const r = document.createElement("label"); r.className = "pg-tune-s"; r.innerHTML = `<span>${label}</span>`;
      const inp = document.createElement("input"); inp.type = "range"; inp.min = min; inp.max = max; inp.step = 0.01; inp.value = val;
      const out = document.createElement("output");
      const upd = () => { const v = +inp.value; out.textContent = txt(v); vals[key] = store(v); show(); on(v); };
      inp.addEventListener("input", upd); r.append(inp, out); panel.appendChild(r); upd();
    };
    mk("Size", -2.3, 1.6, Math.log2(g.size), v => "×" + Math.pow(2, v).toFixed(2), g.key, v => +Math.pow(2, v).toFixed(2), v => g.setSize(Math.pow(2, v)));
    if (g.setAlpha) mk("Opacity", 0.02, 1, g.alpha, v => v.toFixed(2), g.akey, v => +v.toFixed(2), v => g.setAlpha(v));
  }
  panel.appendChild(url);
  document.addEventListener("pointerdown", e => { if (!det.contains(e.target)) det.open = false; });
}
const fmt = x => (Math.round(x * 100) / 100).toFixed(2);
const F32 = a => new Float32Array(a.flat());
"""

# ---------------------------------------------------------------- W1: register chart vs toy model
TOY = r"""
const D = PG.payload("data");
// chart units (characters) -> world: the cube [0, 150]^3 maps to [-0.5, 0.5]^3
const toW = (arr) => { const o = new Float32Array(arr.length); for (let i = 0; i < arr.length; i++) o[i] = (arr[i] - 75) / 150; return o; };
const G = {};
for (const [k, g] of [["cLU", D.groups.cLU], ["cW", D.groups.cW], ["raw", D.raw]]) {
  const n = g.N, c = PG.u8(g.lab.c), w = PG.u8(g.width);
  G[k] = { n, T: toW(PG.q16(g.theory, n)), M: toW(PG.q16(g.model, n)), c, w, L: g.lab.L && PG.u8(g.lab.L), U: g.lab.U && PG.u8(g.lab.U),
           ww: g.lab.w && PG.u8(g.lab.w), col: PG.ericArray(c, w), r2: g.r2 || D.groups.cLU.r2 };
}
G.raw.P = toW(PG.q16(D.raw.pcs, G.raw.n));      // the raw activations' own top-3 PCs (align toggle)
const NAMES = { raw: "Raw activations", cLU: "(<i>c</i>, <i>L</i>, <i>U</i>) centroids", cW: "(<i>c</i>, <i>w</i>) centroids" };   // as the text names them; raw first (Kyle 2026-11-05)
const SIZE = { cLU: 0.0078, cW: 0.0092, raw: 0.0066 };
// extra colorings (Kyle 2026-10-17): U - L, the width still uncertain (cells and raw activations; the (c, w) cells
// average over it), and lines seen, which the paper names as the source of the extra sheets: per cell the mean of
// min(lines seen, 9) from the harvest's label sums, per raw activation its own count (capped the same way to colour)
const ULC = [[0.80, 0.80, 0.84], [0.96, 0.56, 0.16], [0.82, 0.13, 0.27], [0.40, 0.20, 0.62]];
for (const k of ["cLU", "raw"]) {
  const g = G[k], col = new Float32Array(g.n * 3);
  for (let i = 0; i < g.n; i++) col.set(ULC[Math.min(g.U[i] - g.L[i], 3)], i * 3);
  g.colUL = col;
}
G.raw.nl = PG.u8(D.raw.lab.n);
// (not for the (c, w) cells: each averages over all lines, and its mean lines seen is its width again, R² 0.985)
G.cLU.nl = Array.from(PG.u8(D.groups.cLU.lab.lines), v => v / 20);
const nlMap = v => (Math.min(v, 9) - 3) / 6;     // lines seen 3 .. 9+ (skip-warmup starts at 3)
for (const k of ["cLU", "raw"]) { const g = G[k], col = new Float32Array(g.n * 3); for (let i = 0; i < g.n; i++) col.set(PG.viridis(nlMap(g.nl[i])), i * 3); g.colNL = col; }
const COLORS = { eric: "Progress × width", ul: "<i>U</i> − <i>L</i>", nl: "Lines seen" };
const colorOK = (cl, k) => cl === "eric" || (cl === "ul" && !!G[k].colUL) || (cl === "nl" && !!G[k].colNL);
let color = PG.query.get("color") || "eric";
const CS = qnum("cs", 1), AS = qnum("as", 1), AO = qnum("ao", 0.85);
// three decimals (Kyle 2026-11-07): the (c, w) centroids' linear fit, 0.997, read "1.00" at two
const R2 = k => `Rigid fit <b>R² ${G[k].r2.rigid.toFixed(3)}</b> · linear <b>${G[k].r2.linear.toFixed(3)}</b>`;
let cur = PG.query.get("show") || "raw";            // opens on the raw activations, unaligned (Kyle 2026-11-05)

function chartFrame(V) {                         // returns { setOpacity } for the axes and ticks (not the floor)
  const lo = -0.5, hi = 0.5, tk = [0, 50, 100, 150], s = [];
  V.floor([lo, lo], [hi, hi], lo, 6);
  s.push(lo, lo, lo, hi, lo, lo, hi, lo, lo, hi, hi, lo, lo, lo, lo, lo, lo, hi);           // c edge, L edge, U edge
  const parts = [V.lines(s, 0xb9b9c2)];
  for (const t of tk) {
    const u = (t - 75) / 150;
    parts.push(V.label([u, lo - 0.06, lo], t));
    if (t) parts.push(V.label([hi + 0.06, u, lo], t), V.label([lo - 0.05, lo - 0.05, u], t));   // c = 0 marks the corner
  }
  parts.push(V.label([0, lo - 0.16, lo], "c", "pg-axis"), V.label([hi + 0.17, 0, lo], "L", "pg-axis"), V.label([lo - 0.13, lo - 0.13, 0.07], "U", "pg-axis"));
  return { setOpacity: a => { parts.forEach(p => p.setOpacity(a)); V.dirty = true; } };
}
const BOX = (() => { const lo = -0.5, hi = 0.5, pts = [];
  for (const x of [lo, hi]) for (const y of [lo, hi]) for (const z of [lo, hi]) pts.push([x, y, z]);
  for (const t of [0, 50, 100, 150]) { const u = (t - 75) / 150; pts.push([u, lo - 0.09, lo], [hi + 0.09, u, lo], [lo - 0.08, lo - 0.08, u]); }
  pts.push([0, lo - 0.19, lo], [hi + 0.2, 0, lo], [lo - 0.17, lo - 0.17, 0.07]); return F32(pts); })();
function makeViewer(st, t0) {                    // (the right pane keeps the toggle strip clear for the align toggle)
  const V = new PG.Viewer(st.el, { az: -0.72, el: 0.36, padBottom: !TWO || HYB || t0 ? PAD : 0 });
  const frame = chartFrame(V); V.fitHome([BOX], { margin: 1.02 });
  const layers = {};
  for (const k of Object.keys(G)) {
    const raw = k === "raw";
    layers[k] = V.points({ n: G[k].n, A: G[k].T, B: G[k].M, color: G[k].col, size: SIZE[k] * (raw ? AS : CS), t: t0, alpha: raw ? AO : 1 });
    if (raw) layers[k].mat.depthWrite = AO > 0.95;
    layers[k].setVisible(k === cur);
  }
  return { V, layers, ring: ring(V), frame };
}
function tipFor(k, i) {
  const g = G[k];
  if (k === "cW") return `<i>c</i> = ${g.c[i]} · <i>w</i> = ${g.ww[i]}`;
  const lines = k === "raw" ? ` · ${g.nl[i]} lines seen` : ` · ${g.nl[i] >= 8.95 ? "9+" : g.nl[i].toFixed(1)} lines seen on average`;
  return `<i>c</i> = ${g.c[i]} · <i>L</i> = ${g.L[i]} · <i>U</i> = ${g.U[i]}` + lines;
}
const TH = ["Register values", "the predictive generator's reachable (<i>c</i>, <i>L</i>, <i>U</i>), in characters"];
// titles say what is drawn (Kyle 2026-11-07): the left panel's far end always shows exactly what the right panel shows
// (for the raw activations it follows the align toggle), so both carry the same title, and the subtitle says how the
// points are placed (kept short: the R² readout sits beside it)
const what = k => k === "raw" ? "activations" : "centroids", cap = s => s[0].toUpperCase() + s.slice(1);
const FITSUB = "layer 1, fit onto the register values", PCSUB = `layer 1, own top-3 PCs · ${(100 * D.raw.share3).toFixed(1)}% of variance`;
const RFIT = k => [cap(what(k)), FITSUB], RPCS = k => [cap(what(k)), PCSUB];
const LEFT2 = k => (k === "raw" && alignT < 0.5 ? RPCS : RFIT)(k);        // (alignT is declared below; read at call time)
const head = ([b, sub]) => `<b>${b}</b><span>${sub}</span>`;
let morph = null;
const views = [];
if (TWO) {
  const sA = stage(HYB ? [TH, RFIT(cur)] : [TH], null), sB = stage([RFIT(cur), RPCS(cur)], R2(cur)); sA.setState([1, 0]); sB.setState([1, 0]);
  views.push(makeViewer(sA, 0), makeViewer(sB, 1)); views[0].V.link(views[1].V);
  views[0].stage = sA; views[1].stage = sB;

} else {
  const s = stage([TH, RFIT(cur)], R2(cur)); const v = makeViewer(s, 0); v.stage = s; views.push(v); s.setState([1, 0]);

}
let key = null; const keyBox = keyHost(views[0].stage);
function drawKey() {
  keyBox.innerHTML = "";
  key = color === "ul" ? PG.catKey(keyBox, "Color: <i>U</i> − <i>L</i>", ["0", "1", "2", "≥ 3"].map((label, i) => ({ label, color: ULC[i] })))
      : color === "nl" ? PG.viridisKey(keyBox, cur === "raw" ? "Color: lines seen" : "Color: mean lines seen", Object.assign({ ticks: [3, 5, 7, 9], labels: [3, 5, 7, "9+"], map: nlMap }, BARSIZE))
      : PG.ericKey(keyBox, "Color: progress × width", KEYSIZE);
}
const colorFor = k => color === "ul" && G[k].colUL ? G[k].colUL : color === "nl" && G[k].colNL ? G[k].colNL : G[k].col;
function applyColor() { views.forEach(v => { for (const k in v.layers) v.layers[k].setColor(colorFor(k)); }); drawKey(); }
drawKey();
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { views.forEach(u => u.ring.show(null)); v.V._hideTip(); key.mark(null); return; }
    const k = cur, i = hit.i; v.V.showTip(tipFor(k, i), x, y);
    if (color === "ul") key.mark(Math.min(G[k].U[i] - G[k].L[i], 3)); else if (color === "nl") key.mark(G[k].nl[i]); else key.mark(G[k].c[i], G[k].w[i]);
    views.forEach(u => u.ring.show(u === v ? null : u.layers[k].pos(i)));
  };
});
// align toggle on the right pane, raw activations only (Kyle 2026-10-19): the raw layer there runs from the
// activations' own top-3 PCs (t = 0; no chart fit, only turned and scaled to face and fill like the fitted cloud) to
// the rigid fit (t = 1). The chart axes fade out with it, since PC coordinates have no units.
let alignSeg = null, alignT = 1;
function paintRight() {
  if (!alignSeg) return;
  const r = views[1], raw = cur === "raw", t = raw ? alignT : 1;
  r.frame.setOpacity(t); r.stage.setState(t < 0.5 ? [0, 1] : [1, 0]);
  r.stage.readout.innerHTML = t < 0.5 ? "No fit" : R2(cur);
  const li = views[0].stage.items, lh = LEFT2(cur).join("|");                  // the left panel's far end says the same
  if (li.length > 1 && li[1].dataset.h !== lh) { li[1].innerHTML = head(LEFT2(cur)); li[1].dataset.h = lh; }
  leftFrame(morph ? morph.t : 0);
  alignSeg.el.parentElement.style.display = raw ? "" : "none"; r.stage.el.classList.toggle("has-toggle", raw);
}
// the left panel's chart axes are in register units: they fade as its far end becomes the unaligned cloud (no units)
function leftFrame(mt) { const u = cur === "raw" && alignSeg ? 1 - alignT : 0; views[0].frame.setOpacity(1 - mt * u); }
let colorSeg = null;
function show(k) {
  cur = k; views.forEach(v => { for (const kk in v.layers) v.layers[kk].setVisible(kk === k); });
  const li = views[0].stage.items; if (li.length > 1) li[1].innerHTML = head(LEFT2(k));          // the titles follow the points shown
  if (TWO) { const ri = views[1].stage.items; ri[0].innerHTML = head(RFIT(k)); ri[1].innerHTML = head(RPCS(k)); }
  if (morph) { const b = morph.seg.el.querySelector('button[data-v="B"]'); if (b) b.innerHTML = cap(what(k)); }
  views.forEach(v => { if (v.stage.readout) v.stage.readout.innerHTML = R2(k); }); paintRight();
  for (const cl in COLORS) colorSeg.enableValue(cl, colorOK(cl, k));
  if (!colorOK(color, k)) { color = "eric"; colorSeg.set("eric"); applyColor(); } else if (color === "nl") drawKey();
}
PG.seg(ctl(null), Object.keys(NAMES).map(k => ({ value: k, label: NAMES[k] })), cur, show, "Points");
colorSeg = PG.seg(ctl("Color"), Object.keys(COLORS).map(k => ({ value: k, label: COLORS[k] })), color, v => { color = v; applyColor(); });
if (color !== "eric") applyColor();
show(cur);
if (!TWO || HYB) {
  const left = views[0];
  morph = morphToggle({ set: t => { Object.values(left.layers).forEach(L => L.setT(t)); left.stage.setState(t < 0.5 ? [1, 0] : [0, 1]); leftFrame(t); },
                        labels: ["Register values", cap(what(cur))], aria: "Show the register values or the activations shown on the right", stage: left.stage, introEl: left.stage.el });
}
if (TWO) {
  const L = views[1].layers.raw; L.A.set(G.raw.P); L.g.attributes.position.needsUpdate = true;
  // the left panel's far end follows the right panel exactly (Kyle 2026-11-07): own PCs when unaligned, the fit when aligned
  const LB = views[0].layers.raw, syncLeft = () => {
    const P = G.raw.P, M = G.raw.M, t = alignT; for (let k = 0; k < LB.B.length; k++) LB.B[k] = P[k] + (M[k] - P[k]) * t;
    LB.g.attributes.pB.needsUpdate = true; views[0].V.dirty = true; };
  let stop = null;
  const apply = t => { alignT = t; L.setT(t); syncLeft(); paintRight(); };
  alignSeg = frameToggle(views[1].stage, [{ value: "A", label: "Unaligned" }, { value: "B", label: "Aligned" }], "B", v => {
    if (stop) stop(); const a = alignT, b = v === "B" ? 1 : 0;
    stop = PG.tween(1300 * Math.abs(b - a) + 150, p => apply(a + (b - a) * p));
  }, "Show the raw activations in their own top-3 PCs or rigidly fit onto the register values");
  if (PG.query.get("align") !== "1") { alignSeg.set("A"); apply(0); } else paintRight();
}
tuner([{ name: "Centroids", key: "cs", size: CS, setSize: m => views.forEach(v => { v.layers.cLU.setSize(SIZE.cLU * m); v.layers.cW.setSize(SIZE.cW * m); }) },
       { name: "Raw activations", key: "as", size: AS, setSize: m => views.forEach(v => v.layers.raw.setSize(SIZE.raw * m)),
         akey: "ao", alpha: AO, setAlpha: a => views.forEach(v => { v.layers.raw.setAlpha(a); v.layers.raw.mat.depthWrite = a > 0.95; }) }]);
"""

# ---------------------------------------------------------------- W2: Gemma L10 frames
GEMMA = r"""
const D = PG.payload("data");
const S = 0.36;                                   // frame units -> world
const sc = a => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] * S; return o; };
const C = { n: D.cen.N, A: sc(PG.q16(D.cen.A, D.cen.N)), B: sc(PG.q16(D.cen.B, D.cen.N)), c: PG.u8(D.cen.c), w: PG.u8(D.cen.w) };
const Rw = { n: D.raw.N, A: sc(PG.q16(D.raw.A, D.raw.N)), B: sc(PG.q16(D.raw.B, D.raw.N)), c: PG.u8(D.raw.c), w: PG.u8(D.raw.w) };
C.col = PG.ericArray(C.c, C.w); Rw.col = PG.ericArray(Rw.c, Rw.w);
const SIZE = { cen: 0.013, raw: 0.009 };
const CS = qnum("cs", 1), AS = qnum("as", 1), AO = qnum("ao", 0.3);
const pct = x => (100 * x).toFixed(1) + "%";
const SA = ["Top-3 PCs of the raw activations", `these axes hold ${pct(D.share.raw_in_raw)} of the raw variance`];
const SB = ["Top-3 PCs of the (<i>c</i>, <i>w</i>) centroids", `these axes hold ${pct(D.share.cen_in_cen)} of the centroids' variance`];
let showRaw = PG.query.get("raw") !== "0";
function makeViewer(st, t0) {
  const V = new PG.Viewer(st.el, { az: -0.72, el: 0.34, padBottom: TWO ? 0 : PAD });
  V.fitHome(TWO ? (t0 ? [C.B, Rw.B] : [C.A, Rw.A]) : [C.A, Rw.A, C.B, Rw.B], { q: 0.996, margin: 1.1 });
  V.floor([-0.95, -0.95], [0.95, 0.95], -0.62, 8);
  const raw = V.points({ n: Rw.n, A: Rw.A, B: Rw.B, color: Rw.col, size: SIZE.raw * AS, t: t0, alpha: AO, hover: false, order: 1 });
  raw.mat.depthWrite = false;
  const cen = V.points({ n: C.n, A: C.A, B: C.B, color: C.col, size: SIZE.cen * CS, t: t0, order: 2 });
  raw.setVisible(showRaw);
  return { V, raw, cen, ring: ring(V) };
}
const views = [];
if (TWO) {
  const sA = stage([SA], null), sB = stage([SB], null); sA.setState([1]); sB.setState([1]);
  views.push(makeViewer(sA, 0), makeViewer(sB, 1)); views[0].V.link(views[1].V, true); views[0].stage = sA; views[1].stage = sB;
} else {
  const s = stage([SA, SB], null); const v = makeViewer(s, 0); v.stage = s; views.push(v); s.setState([1, 0]);
}
const key = PG.ericKey(keyHost(views[0].stage), "Color: progress × width", KEYSIZE);
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { v.V._hideTip(); key.mark(null); views.forEach(u => u.ring.show(null)); return; }
    const i = hit.i; v.V.showTip(`<i>c</i> = ${C.c[i]} · <i>w</i> = ${C.w[i]} · <i>r</i> = ${C.w[i] - C.c[i]}`, x, y); key.mark(C.c[i], C.w[i]);
    views.forEach(u => u.ring.show(u === v ? null : u.cen.pos(i)));
  };
});
let T = 0, stopT = null;
function setT(t) { T = t; const v = views[0]; v.raw.setT(t); v.cen.setT(t); v.stage.setState(t < 0.5 ? [1, 0] : [0, 1]); }
if (!TWO) {
  const seg = frameToggle(views[0].stage, [{ value: "A", label: "Raw-activation PCs" }, { value: "B", label: "Centroid PCs" }], "A",
    f => { if (stopT) stopT(); const a = T, b = f === "B" ? 1 : 0; stopT = PG.tween(1500, p => setT(a + (b - a) * p)); });
  if (PG.query.has("frame")) { const f = PG.query.get("frame") === "B" ? 1 : 0; seg.set(f ? "B" : "A"); setT(f); }
  else onVisible(views[0].stage.el, () => setTimeout(() => { seg.set("B"); stopT = PG.tween(1900, p => setT(p)); }, 700));
}
PG.seg(ctl("Raw activations"), [{ value: "on", label: "Show" }, { value: "off", label: "Hide" }], showRaw ? "on" : "off",
  v => { showRaw = v === "on"; views.forEach(u => u.raw.setVisible(showRaw)); });
// no point-size/opacity popover here (Kyle 2026-11-24: "get rid of the points selectors"); ?cs= ?as= ?ao= still apply
"""

# ---------------------------------------------------------------- W3: register plane vs forecast embedding
FORECAST = r"""
const D = PG.payload("data"), N = D.N;
const S = 0.42;
const sc = a => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] * S; return o; };
const c = PG.u8(D.c), w = PG.u8(D.w), r = Array.from(c, (cc, i) => w[i] - cc);
const REG = sc(PG.q16(D.register, N));
const STAT = {}; for (const m of ["next_nl", "marg_nl"]) STAT[m] = { D: D.stats[m].D, emb: D.stats[m].emb.map(p => sc(PG.q16(p, N))) };
const COLR = new Float32Array(N * 3), COLE = PG.ericArray(c, w);
for (let i = 0; i < N; i++) { const v = PG.viridis(PG.logRem(r[i])); COLR[i * 3] = v[0]; COLR[i * 3 + 1] = v[1]; COLR[i * 3 + 2] = v[2]; }
const byR = new Map(); r.forEach((v, i) => { if (!byR.has(v)) byR.set(v, []); byR.get(v).push(i); });
const SIZE = 0.0085, CS = qnum("cs", 1);
// opens on the all-newline forecast at D = 32 (formerly "marginal"; renamed 2026-11-24 to match the post, "s" dropped 2026-11-25); ?stat=next
const st = { stat: PG.query.get("stat") === "next" ? "next_nl" : "marg_nl", k: 0, color: null };
st.color = PG.query.get("color") || (st.stat === "marg_nl" ? "eric" : "rem");
st.k = Math.max(0, STAT[st.stat].D.indexOf(+(PG.query.get("D") || (st.stat === "next_nl" ? 8 : 32))));
const E = () => STAT[st.stat].emb[st.k];
const NAME = { next_nl: "Next-newline forecast embedding", marg_nl: "All-newline forecast embedding" };
const sub = () => `forecast horizon <i>D</i> = ${STAT[st.stat].D[st.k]} · top-3 principal components`;
const REGL = ["Coordinate embedding", "each (<i>c</i>, <i>w</i>) state at its coordinates"];
// one panel: which end is shown (opens on the plane and folds it once in view)
const INTRO = !TWO && !PG.query.get("view");
let view = INTRO ? "reg" : (PG.query.get("view") || "emb");
const EL2 = 0.5;                                  // shared elevation of the two-panel layouts
const elFor = v => v === "reg" ? 0.78 : 0.42;     // one panel: the plane from higher up, embeddings lower
// every embedding of a statistic shares one orientation (chained alignment in the export) and one framing,
// so moving along the D ladder moves the points, not the camera
const embFit = (V, o = {}) => Object.assign({ q: 1, margin: 1.03 }, o);
function makeViewer(stg, A, B, t, el) {
  const V = new PG.Viewer(stg.el, { az: -1.0, el, padBottom: !TWO || HYB ? PAD : 0 });
  V.floor([-0.9, -0.9], [0.9, 0.9], -0.62, 8);
  const L = V.points({ n: N, A, B, color: st.color === "eric" ? COLE : COLR, size: SIZE * CS, t });
  return { V, L, ring: ring(V) };   // ring: marks the hovered cell in the other panel
}
const views = [];
let mainStage = null, regLabels = [];
function regAxisLabels(V) {
  // the plane is the triangle c < w: label its w = 150 edge (runs along c) and its c = 0 edge (runs along w)
  const at = (cc, ww) => { let b = 0, bd = Infinity; for (let i = 0; i < N; i++) { const d = (c[i] - cc) ** 2 + (w[i] - ww) ** 2; if (d < bd) { bd = d; b = i; } } return [REG[b * 3], REG[b * 3 + 1], REG[b * 3 + 2]]; };
  const top = at(76, 150), side = at(2, 85), mid = at(40, 100);
  const out = (p, k) => [p[0] + (p[0] - mid[0]) * k, p[1] + (p[1] - mid[1]) * k, p[2]];
  return [V.label(out(top, 0.55), "position in line&nbsp; <i>c</i>", "pg-label"),
          V.label(out(side, 0.75), "line width&nbsp; <i>w</i>", "pg-label")];
}
if (TWO) {
  const sA = stage(HYB ? [REGL, [NAME[st.stat], sub()]] : [REGL], null), sB = stage([[NAME[st.stat], sub()]], null); sA.setState([1, 0]); sB.setState([1]);
  const a = makeViewer(sA, REG, HYB ? E() : REG, HYB ? 0 : 1, EL2), b = makeViewer(sB, E(), E(), 1, EL2);
  a.stage = sA; b.stage = sB; views.push(a, b); a.V.link(b.V, true);
  a.V.fitHome([REG], { el: EL2 }); b.V.fitHome(STAT[st.stat].emb, embFit(b.V, { el: EL2 }));
  regLabels = regAxisLabels(a.V); mainStage = sB;
} else {
  const s = stage([REGL, [NAME[st.stat], sub()]], null);
  const P0 = view === "reg" ? REG : E(), v = makeViewer(s, P0, P0, 1, elFor(view)); v.stage = s; views.push(v);
  v.V.fitHome(view === "reg" ? [REG] : STAT[st.stat].emb, view === "reg" ? { el: elFor(view) } : embFit(v.V, { el: elFor(view) }));
  regLabels = regAxisLabels(v.V); mainStage = s;
}
const mainV = views[views.length - 1];
let key = null, keyBox = keyHost(views[0].stage);
function drawKey() { keyBox.innerHTML = ""; key = st.color === "eric" ? PG.ericKey(keyBox, "Color: progress × width", KEYSIZE) : PG.viridisKey(keyBox, "Color: characters remaining <i>r</i>", BARSIZE); }
drawKey();
function stateLabel() {
  for (const v of views) { const it = v.stage.items; if (it.length > 1 || v.stage === mainStage) it[it.length - 1].innerHTML = `<b>${NAME[st.stat]}</b><span>${sub()}</span>`; }
  if (!TWO) { mainStage.setState(view === "reg" ? [1, 0] : [0, 1]); regLabels.forEach(l => l.setOpacity(view === "reg" ? 1 : 0)); }
}
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { v.V._hideTip(); key.mark(null); views.forEach(u => { u.L.highlight(null); u.ring.show(null); }); return; }
    const i = hit.i; v.V.showTip(`<i>c</i> = ${c[i]} · <i>w</i> = ${w[i]} · <b><i>r</i> = ${r[i]}</b><br><span style="opacity:.72">lit: every state with <i>r</i> = ${r[i]}</span>`, x, y);
    st.color === "eric" ? key.mark(c[i], w[i]) : key.mark(r[i]);
    const grp = byR.get(r[i]); views.forEach(u => { u.L.highlight(grp); u.ring.show(u === v ? null : u.L.pos(i)); });
  };
});
// side by side + morph: the left panel's camera follows the blend from its own framing to the right panel's
let MC = null;
function leftCam(t) {
  const a = views[0].V.home, b = views[1].V.home, at = a.target.toArray(), bt = b.target.toArray();
  return { zoom: a.zoom * Math.pow(b.zoom / a.zoom, t), target: at.map((x, i) => x + (bt[i] - x) * t) };
}
let stopT = null, stopC = null, stopR = null, stopB = null, stopL = null;
// apply a change of statistic / horizon (or, one panel, of the shown end)
function update(ms, reframe) {
  stateLabel();
  if (!TWO) {
    if (stopT) stopT(); if (stopC) stopC();
    const V = mainV.V, P = view === "reg" ? REG : E();
    stopT = mainV.L.retarget(P, ms);
    if (reframe) {
      V.fitHome(view === "reg" ? [REG] : STAT[st.stat].emb, view === "reg" ? { az: V.az, el: elFor(view) } : embFit(V, { az: V.az, el: elFor(view) }), false);
      stopC = V.flyTo(() => V.home, ms); V.moved = false;
    }
    return;
  }
  const R = views[1];
  if (stopR) stopR(); stopR = R.L.retarget(E(), ms);
  if (reframe) { R.V.fitHome(STAT[st.stat].emb, embFit(R.V, { az: R.V.az, el: R.V.el }), false); R.V.flyTo(() => ({ zoom: R.V.home.zoom, target: R.V.home.target }), ms); R.V.moved = false; }
  if (HYB) {
    const Lv = views[0]; if (stopB) stopB(); stopB = Lv.L.setB(E(), ms);
    if (reframe && !Lv.V.moved) { if (stopL) stopL(); stopL = Lv.V.flyTo(() => leftCam(MC ? MC.t : 0), ms); }
  }
}
let dsl = null, dval = null, segStat = null, viewSeg = null;
function setView(v, ms) { view = v; if (viewSeg) viewSeg.set(v); segStat.enable(v === "emb"); dsl.enable(v === "emb"); update(ms, true); }
if (!TWO) viewSeg = frameToggle(mainStage, [{ value: "reg", label: "Coordinate embedding" }, { value: "emb", label: "Forecast embedding" }], view, v => setView(v, 1300),
                                "Show the coordinate embedding or the forecast embedding");
if (HYB) {
  const Lv = views[0];
  MC = morphToggle({ set: t => {
      Lv.L.setT(t); Lv.stage.setState(t < 0.5 ? [1, 0] : [0, 1]);
      regLabels.forEach(l => l.setOpacity(Math.max(0, 1 - 2.5 * t)));
      if (!Lv.V.moved && !Lv.V.flying) Lv.V.setView(leftCam(t), true);
    }, labels: ["Coordinate embedding", "Forecast embedding"], aria: "Show the coordinate embedding or the forecast embedding", stage: Lv.stage, introEl: Lv.stage.el });
}
const PRESET = { next_nl: { D: 8, color: "rem" }, marg_nl: { D: 32, color: "eric" } };
let colorSeg = null, colorPicked = !!PG.query.get("color");
function setColor(v) { st.color = v; if (colorSeg) colorSeg.set(v); views.forEach(u => u.L.setColor(v === "eric" ? COLE : COLR)); drawKey(); }
segStat = PG.seg(ctl("Statistic"), [{ value: "next_nl", label: "Next-newline" }, { value: "marg_nl", label: "All-newline" }], st.stat, v => {
  stopSweep(); st.stat = v; const L = STAT[v].D; st.k = Math.max(0, L.indexOf(PRESET[v].D));
  dsl.input.max = L.length - 1; dsl.set(st.k); dval.innerHTML = `<i>D</i> = ${L[st.k]}`;
  if (!colorPicked) setColor(PRESET[v].color);
  update(1100, true);
});
let sweep = null;                               // the sweep: step through every horizon of the ladder
const stopSweep = () => { if (sweep) { clearInterval(sweep); sweep = null; playB.classList.remove("on"); } };
const setK = (k, ms) => { st.k = k; dsl.set(k); dval.innerHTML = `<i>D</i> = ${STAT[st.stat].D[k]}`; update(ms, false); };
let playB = null;
{
  const box = ctl("Horizon");
  playB = PG.playButton(box, () => {
    if (sweep) return stopSweep();
    const L = STAT[st.stat].D; if (st.k >= L.length - 1) setK(0, 250);
    playB.classList.add("on");
    sweep = setInterval(() => { if (st.k >= STAT[st.stat].D.length - 1) return stopSweep(); setK(st.k + 1, 170); }, 190);
  });
  playB.setAttribute("aria-label", "Sweep through the horizons");
  dsl = PG.slider(box, { min: 0, max: STAT[st.stat].D.length - 1, step: 1, value: st.k, aria: "Forecast horizon D" }, v => { stopSweep(); setK(v, 240); });
  dval = document.createElement("span"); dval.className = "pg-dval"; dval.innerHTML = `<i>D</i> = ${STAT[st.stat].D[st.k]}`; box.appendChild(dval);
}
colorSeg = PG.seg(ctl("Color"), [{ value: "rem", label: "Characters remaining" }, { value: "eric", label: "Progress × width" }], st.color, v => {
  colorPicked = true; setColor(v);
});
if (!TWO) { segStat.enable(view === "emb"); dsl.enable(view === "emb"); }
// no point-size popover here (Kyle 2026-11-24: "get rid of the points selectors"); ?cs= still scales the cells
stateLabel();
if (INTRO) onVisible(mainV.stage.el, () => setTimeout(() => setView("emb", 1700), 800));   // fold the plane once in view
"""

# ---------------------------------------------------------------- W4: theory vs model
THEORY = r"""
const D = PG.payload("data");
const PAIRS = { toy: D.toy, gemma: D.gemma };
const CAM = { toy: { az: 0.82, el: 1.50 }, gemma: { az: -0.72, el: 0.34 } };
const SIZE = 0.009, CS = qnum("cs", 1);
const P = {};
for (const k in PAIRS) {
  const g = PAIRS[k], n = g.N, T = PG.q16(g.theory, n), M = PG.q16(g.model, n);
  let m = [0, 0, 0]; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) m[d] += T[i * 3 + d] / n;
  let rr = 0; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) rr += (T[i * 3 + d] - m[d]) ** 2; rr = Math.sqrt(rr / n);
  const s = 0.36 / rr; for (let i = 0; i < n * 3; i++) { T[i] = (T[i] - m[i % 3]) * s; M[i] = (M[i] - m[i % 3]) * s; }
  const c = PG.u8(g.c), w = PG.u8(g.w);
  P[k] = { n, T, M, c, w, col: PG.ericArray(c, w), label: g.label, theoryLabel: g.theoryLabel };
}
let cur = PG.query.get("model") === "gemma" ? "gemma" : "toy";
const SUBT = "marginal forecast embedding, <i>D</i> = 32, top-3 PCs";
const SUBM = "(<i>c</i>, <i>w</i>) centroids, aligned to the theory";
function makeViewer(stg, t0) {
  const V = new PG.Viewer(stg.el, { az: CAM[cur].az, el: CAM[cur].el, padBottom: !TWO || HYB ? PAD : 0 });
  V.fitHome([P[cur].T, P[cur].M], CAM[cur]);
  V.floor([-0.85, -0.85], [0.85, 0.85], -0.55, 8);
  const L = {}; for (const k in P) { L[k] = V.points({ n: P[k].n, A: P[k].T, B: P[k].M, color: P[k].col, size: SIZE * CS, t: t0 }); L[k].setVisible(k === cur); }
  return { V, L, ring: ring(V) };
}
const views = [];
if (TWO) {
  const sA = stage(HYB ? [[P[cur].theoryLabel, SUBT], [P[cur].label, SUBM]] : [[P[cur].theoryLabel, SUBT]], null), sB = stage([[P[cur].label, SUBM]], null); sA.setState([1, 0]); sB.setState([1]);
  const a = makeViewer(sA, 0), b = makeViewer(sB, 1); a.stage = sA; b.stage = sB; views.push(a, b); a.V.link(b.V);
} else {
  const s = stage([[P[cur].theoryLabel, SUBT], [P[cur].label, SUBM]], null); const v = makeViewer(s, 0); v.stage = s; views.push(v); s.setState([1, 0]);
}
const key = PG.ericKey(keyHost(views[0].stage), "Color: progress × width", KEYSIZE);
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { v.V._hideTip(); key.mark(null); views.forEach(u => u.ring.show(null)); return; }
    const g = P[cur], i = hit.i; v.V.showTip(`<i>c</i> = ${g.c[i]} · <i>w</i> = ${g.w[i]} · <i>r</i> = ${g.w[i] - g.c[i]}`, x, y); key.mark(g.c[i], g.w[i]);
    views.forEach(u => u.ring.show(u === v ? null : u.L[cur].pos(i)));
  };
});
function relabel() {
  views.forEach((v, vi) => {
    const items = v.stage.items;
    if (items.length > 1) { items[0].innerHTML = `<b>${P[cur].theoryLabel}</b><span>${SUBT}</span>`; items[1].innerHTML = `<b>${P[cur].label}</b><span>${SUBM}</span>`; }
    else items[0].innerHTML = vi === 0 ? `<b>${P[cur].theoryLabel}</b><span>${SUBT}</span>` : `<b>${P[cur].label}</b><span>${SUBM}</span>`;
  });
}
// switching pairs cuts instantly to the other pair's own view (Kyle 2026-10-06: no camera flight, no fade)
PG.seg(ctl(null), [{ value: "toy", label: "Toy model · 2–8 task" }, { value: "gemma", label: "Gemma-2-9B · 1–15 task" }], cur, k => {
  views.forEach(v => { v.V._hideTip(); v.ring.show(null); }); key.mark(null);
  cur = k; views.forEach(v => { for (const kk in P) v.L[kk].setVisible(kk === k); v.V.fitHome([P[k].T, P[k].M], CAM[k]); }); relabel();
});
if (!TWO || HYB) {
  const left = views[0];
  morphToggle({ set: t => { for (const k in P) left.L[k].setT(t); left.stage.setState(t < 0.5 ? [1, 0] : [0, 1]); },
                labels: ["Theory", "Activations"], aria: "Show the theory or the activations", stage: left.stage, introEl: left.stage.el });
}
tuner([{ name: "Centroids", key: "cs", size: CS, setSize: m => views.forEach(v => { for (const k in P) v.L[k].setSize(SIZE * m); }) }]);
relabel();
"""

# ---------------------------------------------------------------- layer explorer (L2.post / L3.mid / L3.post)
HOOKS = r"""
// Kyle 2026-10-21: the toys' activations at every residual point (L0.mid ... L3.post) against the register plane
// or the task's marginal forecast embedding (D = 4 or 32). Each hook ships its top-6 centroid PCs once plus, per
// target, the similarity transform that aligns them; hover a cell to light every cell with the same r.
const D = PG.payload("data");
// frame on the central 97% of the points: the D = 4 forecast piles most cells (long lines left) on one spot and
// flings the cells near the line end far out, so a full-extent fit shrinks everything else to a sliver
const SIZE = 0.009, CS = qnum("cs", 1), CAM = { az: -0.72, el: 0.40, q: 0.97 };
const RUNS = Object.keys(D.runs);
const pick = (k, ok, d) => ok.includes(PG.query.get(k)) ? PG.query.get(k) : d;
const st = { run: pick("run", RUNS, RUNS[0]), hook: pick("hook", D.hooks, "L1.mid"), target: pick("target", D.targets, "reg"),
             color: PG.query.get("color") === "eric" ? "eric" : "rem" };
const R = {};
for (const run of RUNS) {
  const g = D.runs[run], n = g.N, c = PG.u8(g.c), w = PG.u8(g.w), r = Array.from(c, (cc, i) => w[i] - cc);
  const COLR = new Float32Array(n * 3); for (let i = 0; i < n; i++) COLR.set(PG.viridis(PG.logRem(r[i])), i * 3);
  const byR = new Map(); r.forEach((v, i) => { if (!byR.has(v)) byR.set(v, []); byR.get(v).push(i); });
  R[run] = { n, c, w, r, byR, COLR, COLE: PG.ericArray(c, w), label: g.label, task: g.task, X: {} };
}
function q16k(p, n) {                            // {lo, scale, b} with k = lo.length columns -> Float32Array(n * k)
  const k = p.lo.length, q = PG.u16(p.b), out = new Float32Array(n * k);
  for (let i = 0; i < n * k; i++) out[i] = p.lo[i % k] + q[i] * p.scale[i % k];
  return out;
}
function positions(run, tg, hook) {              // target and aligned model, centred and scaled by the target's rms radius
  const g = D.runs[run], n = g.N, T = PG.q16(g.theory[tg], n), f = g.hooks[hook].fit[tg], M = new Float32Array(n * 3);
  const X = R[run].X[hook] || (R[run].X[hook] = q16k(g.hooks[hook].X, n));
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    let v = 0; for (let j = 0; j < 6; j++) v += f.R[k][j] * (X[i * 6 + j] - f.mx[j]);
    M[i * 3 + k] = f.s * v + f.my[k];
  }
  const m = [0, 0, 0]; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) m[d] += T[i * 3 + d] / n;
  let rr = 0; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) rr += (T[i * 3 + d] - m[d]) ** 2; rr = Math.sqrt(rr / n);
  const s = 0.36 / rr; for (let i = 0; i < n * 3; i++) { T[i] = (T[i] - m[i % 3]) * s; M[i] = (M[i] - m[i % 3]) * s; }
  return { T, M };
}
const TL = () => st.target === "reg" ? ["Theory · register embedding", "each (<i>c</i>, <i>w</i>) cell at its register values"]
  : [`Theory · ${R[st.run].task}`, `marginal forecast embedding, <i>D</i> = ${st.target}, top-3 PCs`];
const ML = () => [`${R[st.run].label} · ${st.hook}`, `(<i>c</i>, <i>w</i>) centroids, aligned to the ${st.target === "reg" ? "register embedding" : "theory"}`];
const RO = () => { const r2 = D.runs[st.run].hooks[st.hook].r2;
  return `R² reg <b>${fmt(r2.reg)}</b> · <i>D</i>4 <b>${fmt(r2["4"])}</b> · <i>D</i>32 <b>${fmt(r2["32"])}</b>`; };   // short: clears the subtitle at blog width
function makeViewer(stg, t0) {
  const V = new PG.Viewer(stg.el, { az: CAM.az, el: CAM.el, padBottom: !TWO || HYB ? PAD : 0 });
  V.floor([-0.85, -0.85], [0.85, 0.85], -0.55, 8);
  const L = {};
  for (const run of RUNS) {
    const p = positions(run, st.target, st.hook);
    L[run] = V.points({ n: R[run].n, A: p.T, B: p.M, color: st.color === "eric" ? R[run].COLE : R[run].COLR, size: SIZE * CS, t: t0 });
    L[run].setVisible(run === st.run);
  }
  V.fitHome([L[st.run].A, L[st.run].B], CAM);
  return { V, L, ring: ring(V) };
}
const views = [];
if (TWO) {
  const sA = stage(HYB ? [TL(), ML()] : [TL()], null), sB = stage([ML()], RO()); sA.setState([1, 0]); sB.setState([1]);
  const a = makeViewer(sA, 0), b = makeViewer(sB, 1); a.stage = sA; b.stage = sB; views.push(a, b); a.V.link(b.V);
} else {
  const s = stage([TL(), ML()], RO()); const v = makeViewer(s, 0); v.stage = s; views.push(v); s.setState([1, 0]);
}
function relabel() {
  const html = ([b, sub]) => `<b>${b}</b><span>${sub}</span>`;
  views.forEach((v, vi) => {
    const it = v.stage.items;
    if (it.length > 1) { it[0].innerHTML = html(TL()); it[1].innerHTML = html(ML()); } else it[0].innerHTML = html(vi === 0 ? TL() : ML());
    if (v.stage.readout) v.stage.readout.innerHTML = RO();
  });
}
let key = null; const keyBox = keyHost(views[0].stage);
function drawKey() { keyBox.innerHTML = ""; key = st.color === "eric" ? PG.ericKey(keyBox, "Color: progress × width", KEYSIZE) : PG.viridisKey(keyBox, "Color: characters remaining <i>r</i>", BARSIZE); }
drawKey();
function clearHover() { views.forEach(v => { v.V._hideTip(); v.ring.show(null); for (const run of RUNS) v.L[run].highlight(null); }); key.mark(null); }
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { clearHover(); return; }
    const g = R[st.run], i = hit.i;
    v.V.showTip(`<i>c</i> = ${g.c[i]} · <i>w</i> = ${g.w[i]} · <i>r</i> = ${g.r[i]}`, x, y);
    st.color === "eric" ? key.mark(g.c[i], g.w[i]) : key.mark(g.r[i]);
    const grp = g.byR.get(g.r[i]); views.forEach(u => { u.L[st.run].highlight(grp); u.ring.show(u === v ? null : u.L[st.run].pos(i)); });
  };
});
// a layer switch moves the activations to the new layer's aligned positions (the target stays); a model or
// target switch cuts to the new pair's own view
function setPositions(animate) {
  const p = positions(st.run, st.target, st.hook);
  views.forEach(v => {
    const L = v.L[st.run];
    if (animate) { L.setB(p.M, 600); return; }
    L.A.set(p.T); L.B.set(p.M); L.g.attributes.position.needsUpdate = true; L.g.attributes.pB.needsUpdate = true;
    v.V.dirty = true; v.V.fitHome([p.T, p.M], CAM);
  });
}
PG.seg(ctl(null), RUNS.map(run => ({ value: run, label: R[run].label })), st.run, v => {
  clearHover(); st.run = v; views.forEach(u => { for (const run of RUNS) u.L[run].setVisible(run === v); }); setPositions(false); relabel(); });
PG.seg(ctl("Layer"), D.hooks.map(h => ({ value: h, label: h })), st.hook, v => { clearHover(); st.hook = v; setPositions(true); relabel(); });
PG.seg(ctl("Target"), [{ value: "reg", label: "Register embedding" }, { value: "4", label: "Forecast <i>D</i> = 4" }, { value: "32", label: "Forecast <i>D</i> = 32" }],
  st.target, v => { clearHover(); st.target = v; setPositions(false); relabel(); });
PG.seg(ctl("Color"), [{ value: "rem", label: "Characters remaining" }, { value: "eric", label: "Progress × width" }], st.color, v => {
  st.color = v; views.forEach(u => { for (const run of RUNS) u.L[run].setColor(v === "eric" ? R[run].COLE : R[run].COLR); }); drawKey(); });
if (!TWO || HYB) {
  const left = views[0];
  morphToggle({ set: t => { for (const run of RUNS) left.L[run].setT(t); left.stage.setState(t < 0.5 ? [1, 0] : [0, 1]); },
                labels: ["Theory", "Activations"], aria: "Show the theory or the activations", stage: left.stage, introEl: left.stage.el });
}
tuner([{ name: "Centroids", key: "cs", size: CS, setSize: m => views.forEach(v => { for (const run of RUNS) v.L[run].setSize(SIZE * m); }) }]);
relabel();
"""

# ---------------------------------------------------------------- W4b: theory vs model, early and middle layers
LAYERS = r"""
const D = PG.payload("data");
const STAGE = { early: "Early layer", mid: "Middle layer" };
// the register plane is seen from a little above (it is flat); the forecast views keep the fig. 4 cameras
const CAM = { toy: { early: { az: -1.0, el: 0.55 }, mid: { az: 0.82, el: 1.50 } }, gemma: { early: { az: -1.0, el: 0.55 }, mid: { az: -0.72, el: 0.34 } },
              cross: { early: { az: -1.0, el: 0.55 }, mid: { az: -0.72, el: 0.34 } } };
const SIZE = 0.009, CS = qnum("cs", 1);
// a third view when the page carries it (Kyle 2026-10-26, local prototype): Gemma-2-9B's centroids aligned onto the toy's,
// no theory; the toy takes the theory's slot (its own top-3 PCs) and Gemma stays on the right, as in its other view
const PAIRS = ["toy", "gemma"].concat(D.cross ? ["cross"] : []);
const P = {}; let morph = null;
for (const pair of PAIRS) for (const stg of ["early", "mid"]) {
  const g = D[pair][stg], n = g.N, T = PG.q16(g.theory, n), M = PG.q16(g.model, n);
  let m = [0, 0, 0]; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) m[d] += T[i * 3 + d] / n;
  let rr = 0; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) rr += (T[i * 3 + d] - m[d]) ** 2; rr = Math.sqrt(rr / n);
  const sc = 0.36 / rr; for (let i = 0; i < n * 3; i++) { T[i] = (T[i] - m[i % 3]) * sc; M[i] = (M[i] - m[i % 3]) * sc; }
  const c = PG.u8(g.c), w = PG.u8(g.w);
  P[pair + "/" + stg] = { pair, stg, n, T, M, c, w, col: PG.ericArray(c, w), g };
}
// opens on Gemma-2-9B at layer 15 against the forecast embedding (Kyle 2026-10-22: this widget replaces the theory-vs-model one)
const QM = PG.query.get("model");
let pair = PAIRS.includes(QM) ? QM : "gemma", stg = PG.query.get("stage") === "early" ? "early" : "mid";
const K = () => pair + "/" + stg;
const fitChip = k => { const r = P[k].g.r2, b = (x, on) => on ? `<b>${x.toFixed(2)}</b>` : x.toFixed(2);
  if (P[k].pair === "cross") return `fit R² · ${b(r.cross, true)}`;
  return `fit R² · coordinates ${b(r.reg, P[k].stg === "early")} · forecast ${b(r.fc, P[k].stg === "mid")}`; };
// each fit's R² at the bottom right of the right pane (Kyle 2026-10-26: reported, with the caption saying they are
// not a claim that one geometry is a linear image of the other); pages built without showFit hide them unless ?fit=1
const FIT = PG.query.has("fit") || D.showFit ? fitChip : () => null;
function makeViewer(stgEl, t0) {
  const V = new PG.Viewer(stgEl.el, Object.assign({ padBottom: !TWO || HYB ? PAD : 0 }, CAM[pair][stg]));
  V.fitHome([P[K()].T, P[K()].M], CAM[pair][stg]);
  V.floor([-0.85, -0.85], [0.85, 0.85], -0.55, 8);
  const L = {}; for (const k in P) { L[k] = V.points({ n: P[k].n, A: P[k].T, B: P[k].M, color: P[k].col, size: SIZE * CS, t: t0 }); L[k].setVisible(k === K()); }
  return { V, L, ring: ring(V) };
}
const views = [];
if (TWO) {
  const sA = stage(HYB ? [["", ""], ["", ""]] : [["", ""]], null), sB = stage([["", ""]], FIT(K())); sA.setState([1, 0]); sB.setState([1]);
  if (sB.readout) Object.assign(sB.readout.style, { top: "auto", bottom: "12px" });   // clear of the long subtitles, as on phones
  const a = makeViewer(sA, 0), b = makeViewer(sB, 1); a.stage = sA; b.stage = sB; views.push(a, b); a.V.link(b.V);
} else {
  const s = stage([["", ""], ["", ""]], FIT(K())); const v = makeViewer(s, 0); v.stage = s; views.push(v); s.setState([1, 0]);
}
const key = PG.ericKey(keyHost(views[0].stage), "Color: progress × width", KEYSIZE);
views.forEach(v => {
  v.V.onHover = (hit, x, y) => {
    if (!hit) { v.V._hideTip(); key.mark(null); views.forEach(u => u.ring.show(null)); return; }
    const q = P[K()], i = hit.i; v.V.showTip(`<i>c</i> = ${q.c[i]} · <i>w</i> = ${q.w[i]} · <i>r</i> = ${q.w[i] - q.c[i]}`, x, y); key.mark(q.c[i], q.w[i]);
    views.forEach(u => u.ring.show(u === v ? null : u.L[K()].pos(i)));
  };
});
// the titles say where the points come from, theory or the model (Kyle 2026-11-24): "Theory · <task or embedding>" and
// "Activations · <model>, layer <n>", subtitles on one line (a second line ran into the top of the cloud); the
// Gemma-2-9B-vs-toy view compares two models, so it keeps their names
function relabel() {
  const g = P[K()].g, cross = pair === "cross";
  const th = `<b>${g.theoryLabel}</b><span>${g.theorySub}</span>`;
  const mo = cross ? `<b>${g.label}</b><span>${g.modelSub}</span>` : `<b>Activations · ${g.label.replace(" · layer", ", layer")}</b><span>${g.modelSub}</span>`;
  views.forEach((v, vi) => {
    const items = v.stage.items;
    if (items.length > 1) { items[0].innerHTML = th; items[1].innerHTML = mo; }
    else items[0].innerHTML = vi === 0 ? th : mo;
    if (v.stage.readout) v.stage.readout.innerHTML = fitChip(K());
  });
  if (morph) {                                  // the left toggle names the two positions it moves between
    const x = pair === "cross" ? ["Toy model", "Gemma-2-9B"] : ["Theory", "Activations"];
    morph.seg.el.querySelectorAll("button").forEach((b, i) => { b.innerHTML = x[i]; });
    morph.seg.el.setAttribute("aria-label", `Show the ${x[0]} positions or the ${x[1]} positions`);
  }
}
function show() {                                // instant cut to the chosen model and layer, each in its own view
  views.forEach(v => { v.V._hideTip(); v.ring.show(null); }); key.mark(null);
  views.forEach(v => { for (const k in P) v.L[k].setVisible(k === K()); v.V.fitHome([P[K()].T, P[K()].M], CAM[pair][stg]); }); relabel();
}
PG.seg(ctl(null), [{ value: "gemma", label: "Gemma-2-9B · 1–15 task" }, { value: "toy", label: "Toy model · 2–8 task" }]
  .concat(D.cross ? [{ value: "cross", label: "Gemma-2-9B vs toy" }] : []), pair, v => { pair = v; show(); lay.build(); });
// the layer is picked on a slider in the visual language of the post's other figures (Eric's layer-panel; Kyle
// 2026-10-22): a tick for every layer of the model, orange marks on the two layers shown here, and it snaps to them
const NLAYERS = { toy: 4, gemma: 42, cross: 42 };                 // toy vs Gemma: on Gemma's layers
const stopOf = k => { if (P[k].g.stop) return P[k].g.stop;
  const s = P[k].g.label.split("· layer ")[1] || ""; return { num: parseInt(s, 10), text: "Layer " + s }; };
const lay = (() => {
  const box = ctl(null); box.classList.add("pg-layer");
  const lab = document.createElement("span"); lab.className = "lp-label";
  const wrap = document.createElement("div"); wrap.className = "lp-wrap";
  const input = document.createElement("input"); input.type = "range"; input.step = 1; input.setAttribute("aria-label", "Layer");
  wrap.appendChild(input); box.append(lab, wrap);
  const at = p => `${p * 100}% + ${(0.5 - p) * 12}px`;             // centre of the 12 px thumb at fraction p of the track
  let stops = [];
  function sync() { const cur = stops.find(x => x.s === stg); input.value = cur.num; lab.textContent = cur.text; }
  function go(s) { if (s !== stg) { stg = s; show(); } sync(); }
  function build() {
    wrap.querySelectorAll(".lp-t, .lp-marker").forEach(e => e.remove());
    const n = NLAYERS[pair]; input.min = 0; input.max = n - 1;
    for (let i = 0; i < n; i++) { const t = document.createElement("div"); t.className = "lp-t"; t.style.left = `calc(${at(i / (n - 1))} - 0.5px)`; wrap.appendChild(t); }
    stops = ["early", "mid"].map(s => Object.assign({ s }, stopOf(pair + "/" + s)));
    for (const x of stops) { const m = document.createElement("div"); m.className = "lp-marker"; m.style.left = `calc(${at(x.num / (n - 1))} - 1.5px)`; wrap.appendChild(m); }
    sync();
  }
  input.addEventListener("input", () => { const v = +input.value; go(stops.reduce((a, b) => Math.abs(b.num - v) < Math.abs(a.num - v) ? b : a).s); });
  input.addEventListener("keydown", e => {                       // arrows step between the two marked layers
    const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (!d) return;
    e.preventDefault(); const i = stops.findIndex(x => x.s === stg); go(stops[Math.max(0, Math.min(stops.length - 1, i + d))].s);
  });
  return { build };
})();
lay.build();
if (!TWO || HYB) {
  const left = views[0];
  morph = morphToggle({ set: t => { for (const k in P) left.L[k].setT(t); left.stage.setState(t < 0.5 ? [1, 0] : [0, 1]); },
                        labels: ["Theory", "Activations"], aria: "Show the theory or the activations", stage: left.stage, introEl: left.stage.el });
}
// no point-size popover here (Kyle 2026-11-24: "get rid of the points selectors"); ?cs= still scales the centroids
relabel();
"""

INDEX = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Final widgets</title>
<style>
:root{--ink:#1d1d1f;--muted:#6e6e73;--rule:#e6e6eb;--chip:#f3f3f6}
body{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:#fff;
  max-width:1160px;margin:28px auto 80px;padding:0 16px;-webkit-font-smoothing:antialiased}
h1{font-size:24px;letter-spacing:-.02em;margin:0 0 6px}
h2{font-size:18px;margin:52px 0 6px;letter-spacing:-.01em}
p{color:#4a4a4f;line-height:1.55;font-size:14.5px;max-width:860px;margin:6px 0}
.note{color:var(--muted);font-size:13px}
.bar{position:sticky;top:0;z-index:5;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);padding:10px 0;margin-top:14px;
  display:flex;align-items:center;gap:12px;border-bottom:1px solid var(--rule)}
.bar span{font-size:11px;font-weight:650;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.seg{display:inline-flex;background:var(--chip);border-radius:11px;padding:3px;gap:2px}
.seg button{border:0;background:transparent;font:inherit;font-size:13px;color:var(--ink);padding:6px 13px;border-radius:8px;cursor:pointer}
.seg button[aria-pressed=true]{background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.12);font-weight:600}
.open{margin-left:auto;font-size:12.5px}
iframe{width:100%;height:720px;border:0;display:block;margin-top:10px}
a{color:#0066cc;text-decoration:none}a:hover{text-decoration:underline}
code{font-size:12.5px;background:#f3f3f6;padding:1px 5px;border-radius:4px}
ul{color:#4a4a4f;font-size:14px;line-height:1.55;max-width:860px;padding-left:20px}
</style></head><body>
<h1>Final widgets · round 3</h1>
<p>Four widgets for the predictive-geometry section (plus 4b, the early/middle-layer prototype), one per point the paper makes,
in one visual language: flat disc points, the progress × width key, hover that pins the cell on the key and rings it in every panel.
Same numbers and analysis as the working widgets; only the UI is new.</p>
<ul><li><b>Side by side + morph</b> (default): the right panel always shows the model (or the forecast embedding); the left
rests on theory. A two-way toggle plays the transition to the right panel's state and back, so there is no lingering on
in-between blends; on scroll-in the left panel plays there and back once by itself.</li>
<li><b>One panel</b>: the same toggle on a single panel. <b>Side by side</b>: both ends, no animation; the Gemma frames use only this.</li>
<li><b>Forecast horizon</b>: every horizon in the data (27 next-newline, 34 marginal), one orientation and one on-screen size
throughout; drag the slider or press ▶ to sweep through them.</li>
<li><b>Points</b> (in each widget's controls): centroid and activation sizes and activation opacity, with the URL fragment
that reproduces the setting. No explanatory text inside the widgets; that goes in the Notion captions.</li></ul>
<div class="bar"><span>Layout</span><div class="seg" id="lay"></div><span class="note" style="text-transform:none;letter-spacing:0;font-weight:400">
drag to rotate · click, then scroll to zoom · double-click to reset</span></div>
__SECTIONS__
<script>
const L = [["hybrid", "Side by side + morph"], ["morph", "One panel"], ["split", "Side by side"]];
let cur = (location.hash || "#hybrid").slice(1); if (!L.some(l => l[0] === cur)) cur = "hybrid";
const box = document.getElementById("lay");
function apply() {
  box.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === cur)));
  document.querySelectorAll("iframe[data-f]").forEach(f => { const u = f.dataset.f + "?layout=" + cur; if (!f.src.endsWith(u)) f.src = u; });
  document.querySelectorAll("a[data-f]").forEach(a => a.href = a.dataset.f + "?layout=" + cur);
  history.replaceState(null, "", "#" + cur);
}
for (const [v, t] of L) { const b = document.createElement("button"); b.dataset.v = v; b.textContent = t; b.onclick = () => { cur = v; apply(); }; box.appendChild(b); }
apply();
</script>
</body></html>"""

SECTIONS = [
    ("final_toy_chart.html", "1 · Do models represent the sufficient statistic?",
     "Register values against the toy model's layer-1 activations, rigidly fit onto them (rigid R² 0.92, linear 0.99), for "
     "(c, L, U) cells, (c, w) cells or raw activations."),
    ("final_gemma_frames.html", "2 · Gemma's structure only appears in the centroid frame",
     "Gemma-2-9B layer 10, the same centroids and activations in two coordinate systems: the top-3 PCs of the raw activations "
     "(the centroids are a knot; 7.6% of the raw variance) and of the centroids (a curved sheet; 85.4%). Side by side in every "
     "layout choice except “One panel”, which keeps the old animated version for comparison."),
    ("final_forecast.html", "3 · What determines the arrangement: from registers to forecasts",
     "Register embedding against the forecast embedding. Next newline (D = 8, by characters remaining): cells collapse by r; hover "
     "lights every cell with the same r. Marginal (D = 32, progress × width): equal-r cells pull apart and width structure returns. "
     "All horizons now share one orientation, and the camera stays put while you move along the D ladder."),
    ("final_theory_layers.html", "4b · Theory vs model, early and middle layers",
     "Kyle's early/middle idea: early layers against the register embedding (toy layer 1, Gemma layer 10), middle layers against the "
     "forecast embedding (toy layer 2, Gemma layer 15), picked on the layer slider__CROSS__. The right pane gives each fit's R² "
     "(register / forecast): __LAYER_R2__."),
    ("final_theory_model.html", "4 · Theory vs model",
     "The theory's marginal forecast embedding (D = 32, own top-3 PCs) against the model centroids aligned onto it: the toy "
     "(layer 2) against the 2–8 task, Gemma-2-9B (layer 15) against the 1–15 empirical task. One scale per pair; the toy opens on "
     "the paper's fig. 4 camera."),
]


def index():
    secs = [f'<h2>{t}</h2><p>{d} <a class="open" data-f="{f}" href="{f}">open alone ↗</a></p>'
            f'<iframe data-f="{f}" loading="lazy" title="{t}"></iframe>' for f, t, d in SECTIONS]
    with open(os.path.join(OUTDIR, "final_index.html"), "w") as fh:
        fh.write(relabel(INDEX.replace("__SECTIONS__", "\n".join(secs))))
    print("wrote final_index.html")
