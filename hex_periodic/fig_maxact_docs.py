# A 2x3 grid of max-activating Pile documents, one per latent of the hex periodic Leiden
# community, with every token shaded by how strongly that latent fires on it. Shows what the
# community's latents respond to: long runs of hex characters (hashes, UUIDs, hex dumps), with
# each latent firing at a particular phase of the 8-character cycle.
#
# Blog figure: figures/hex-periodic-community-maxact-docs-gemma-2-9b-layer11-l0118.html
#
# Each panel is one (latent, document) pair given by --docs. The defaults are the six panels of
# the blog figure: latents 6776, 9384, 11147, 6369, 1032, 4436 of community 224 (Leiden
# resolution 116.6, seed 2), each with one document chosen by hand from that latent's 50
# max-activating documents. A panel shows the document's harvested 1024-token prefix from its
# first token (BOS dropped); --best-window instead shows the --window-tokens stretch with the
# most activation (restricted to hex-looking stretches where one exists). Shading is the
# latent's activation divided by its maximum over the document.
#
# Input:   data/community/top_docs_<tag>.json   (harvest_top_docs.py; verbatim Pile documents,
#          not committed)
# Output:  figures/hex-periodic-community-maxact-docs-gemma-2-9b-layer11-l0118<suffix>.html,
#          self-contained (inline data, no fetch). It contains the text of the six documents.
#
# --font embeds a Commit Mono .woff2 file as base64. The published figure embeds
# commit-mono-latin-400-normal.woff2 from the npm package @fontsource/commit-mono 5.3.0; with
# that file the output is byte-identical to the published figure. Without --font the page
# uses the system monospace font and differs only by the missing @font-face rule.
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_maxact_docs.py
#   uv run hex_periodic/fig_maxact_docs.py --font path/to/commit-mono-latin-400-normal.woff2
# CPU only, a few seconds.

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--tag", default="c224_top50", help="data/community/top_docs_<tag>.json")
p.add_argument("--docs", nargs="+", metavar="LATENT:DOCID",
               default=["6776:14009", "9384:252842", "11147:198927", "6369:317806", "1032:295628", "4436:24195"],
               help="panels in grid order, e.g. 6369:317806 1032:295628 (Pile doc id; shard looked up in the harvest)")
p.add_argument("--min-hex", type=float, default=0.6, help="hex-looking stretch: min fraction of chars in [0-9a-fA-F]")
p.add_argument("--min-letters", type=float, default=0.1, help="min fraction of chars in [a-fA-F] (excludes pure digit runs)")
p.add_argument("--min-digits", type=float, default=0.2, help="min fraction of digit chars (excludes DNA / base64)")
p.add_argument("--max-char-frac", type=float, default=0.35, help="max fraction taken by any single character (excludes 0000 / FFFF padding)")
p.add_argument("--window-tokens", type=int, default=1024, help="tokens shown per panel (1024 = the whole harvested prefix)")
p.add_argument("--best-window", action="store_true",
               help="show the highest-activation --window-tokens stretch instead of the document from its first token")
p.add_argument("--font-px", type=float, default=11, help="MAX monospace font size; each panel shrinks its text so its longest line fits")
p.add_argument("--min-font-px", type=float, default=5, help="floor for the fitted font size; below it the panel scrolls horizontally")
p.add_argument("--min-col-px", type=int, default=290, help="min panel width; the grid drops columns below it")
p.add_argument("--font", default=None, help="Commit Mono .woff2 file to embed (default: none, system monospace)")
p.add_argument("--out-suffix", default="")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
data = json.load(open(HERE / "data" / "community" / f"top_docs_{args.tag}.json"))
lat_index = {l["id"]: i for i, l in enumerate(data["latents"])}

latents, doc_keys = [], []
for spec in args.docs:
    lid, did = (int(v) for v in spec.split(":"))
    keys = [k for k in data["docs"] if k.endswith(f":{did}")]
    assert len(keys) == 1, f"doc {did}: found {keys}"
    latents.append(lid); doc_keys.append(keys[0])
# rank of each document in its latent's list of top documents
doc_ranks = []
for lid, key in zip(latents, doc_keys):
    ranks = [k for k, dref in enumerate(data["latents"][lat_index[lid]]["docs"]) if dref["key"] == key]
    assert ranks, f"doc {key} is not among latent {lid}'s harvested top docs"
    doc_ranks.append(ranks[0])

def hex_stats(doc, lo=1, hi=None):
    text = "".join(doc["tokens"][lo:hi])
    n = max(len(text), 1)
    return (sum(ch in "0123456789abcdefABCDEF" for ch in text) / n,
            sum(ch in "abcdefABCDEF" for ch in text) / n,
            sum(ch.isdigit() for ch in text) / n,
            max(text.count(ch) for ch in set(text)) / n if text else 1.0)

def looks_hex(stats):
    h, a, d, m = stats
    return h >= args.min_hex and a >= args.min_letters and d >= args.min_digits and m <= args.max_char_frac

assert len(doc_ranks) == len(latents)
print(f"latents {latents}, doc ranks {doc_ranks}")

panels = []
for lid, dr in zip(latents, doc_ranks):
    j = lat_index[lid]
    lat = data["latents"][j]
    dref = lat["docs"][dr]
    doc = data["docs"][dref["key"]]
    T = doc["n_tokens"]
    acts = np.zeros(T)
    for i, v in doc["acts"].get(str(j), []):
        acts[i] = v
    # window: the --window-tokens stretch with the largest summed activation, among stretches
    # whose text is hex-looking (so a zero-padded region of an otherwise hex document is not
    # chosen); falls back to the best stretch overall. Used only with --best-window.
    W = min(args.window_tokens, T)
    csum = np.concatenate([[0.0], np.cumsum(acts)])
    win_act = csum[W:] - csum[:-W] if T > W else np.array([acts.sum()])
    ok = np.array([looks_hex(hex_stats(doc, max(s0, 1), s0 + W)) for s0 in range(len(win_act))])
    start = int(np.argmax(np.where(ok, win_act, -1.0))) if ok.any() else int(np.argmax(win_act))
    if not args.best_window:
        start = 0
    end = start + W
    amax = acts.max()
    toks = []
    for i in range(start, end):
        t = doc["tokens"][i]
        if i == 0:
            continue  # BOS
        a = acts[i] / amax if amax > 0 else 0.0
        toks.append((t, a, acts[i]))
    shown = "".join(t for t, _, _ in toks).replace("\r", "")
    max_line = max(len(line) + 1 for line in shown.split("\n"))  # +1 for the ↵ glyph
    panels.append({
        "max_line": max_line,
        "latent": lid, "leiden_id": lat["leiden_id"], "score": lat["score"],
        "doc": f"Pile shard {doc['rank']} doc {doc['doc_id']}", "n_tokens": T,
        "fires": doc["fire_counts_recomputed"][j], "window": [start, end], "amax": float(amax),
        "tokens": toks,
    })
    h, a, d, m = hex_stats(doc, max(start, 1), end)
    print(f"latent {lid}: rank {dr} {panels[-1]['doc']}, {T} tokens, fires on {panels[-1]['fires']}, longest line {max_line} chars, "
          f"window {start}-{end} (hex-looking: {bool(ok.any())}), max act {amax:.1f}; window hex {h:.2f} a-f {a:.2f} digits {d:.2f} top-char {m:.2f}")

# ── HTML ──────────────────────────────────────────────────────────────────────────
def render_tokens(toks):
    out = []
    for t, a, raw in toks:
        s = html.escape(t.replace("\r", "")).replace("\n", "↵\n")
        if a > 0:
            # red-orange tint (#eb6834), alpha from a light floor so weak firings stay visible
            style = f"background:rgba(235,104,52,{0.12 + 0.83 * a:.2f});"
            out.append(f'<span class="tk" style="{style}" data-a="{raw:.1f}">{s}</span>')
        else:
            out.append(f'<span class="tk" data-a="0">{s}</span>')
    return "".join(out)

panel_html = "\n".join(f"""
<div class="hp-panel" data-latent="{pn['latent']}" data-maxline="{pn['max_line']}">
  <div class="hp-kicker">latent {pn['latent']}</div>
  <div class="hp-doc">{render_tokens(pn['tokens'])}</div>
</div>""" for pn in panels)

font_face = ""
if args.font is not None:
    b64 = base64.b64encode(Path(args.font).read_bytes()).decode()
    font_face = ("@font-face{font-family:'Commit Mono';font-style:normal;font-weight:400;font-display:swap;"
                 f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}")

page = f"""<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">
<style>
body{{margin:0}}
{font_face}
.hp {{ --ink:#080808; --ink-muted:#424242; --ink-faint:#6f6f6f; --border:#e5e3df;
      --font-ui:"Source Sans 3",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
      --font-mono:"Commit Mono",ui-monospace,"SF Mono",Menlo,Monaco,monospace;
      font-family:var(--font-ui); color:var(--ink); max-width:1100px; margin:0 auto; position:relative; font-variant-numeric:tabular-nums; }}
.hp-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, {args.min_col_px}px), 1fr)); gap:14px 8px; }}
.hp-panel {{ min-width:0; display:flex; flex-direction:column; }}
.hp-kicker {{ font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:var(--ink-muted); padding:0 1px 4px; }}
.hp-doc {{ font-family:var(--font-mono); font-size:{args.font_px}px; line-height:1.5; white-space:pre; overflow-x:auto;
          padding:7px 9px 8px; color:var(--ink-muted); flex:1; border:1px solid var(--border); border-radius:3px; background:#fff; }}
.hp-probe {{ position:absolute; visibility:hidden; white-space:pre; font-family:var(--font-mono); font-size:10px; }}
.tk {{ border-radius:2px; }}
.tk:hover {{ outline:1px solid var(--ink); }}
.hp-tip {{ position:absolute; pointer-events:none; background:var(--ink); color:#fff; font-size:11.5px; font-family:var(--font-ui);
          padding:3px 7px; border-radius:3px; white-space:nowrap; opacity:0; transition:opacity .08s; z-index:3; }}
</style>
<figure class="hp" style="margin:0 auto">
  <div class="hp-grid">{panel_html}
  </div>
  <div class="hp-tip" id="hp-tip"></div>
</figure>
<script>
(() => {{
  // Fit: never soft-wrap a document line; instead use ONE font size for all panels, the
  // largest at which every panel's longest real line fits its box (down to a floor, then
  // the widest panel scrolls horizontally).
  const FONT_MAX = {args.font_px}, FONT_MIN = {args.min_font_px};
  const probe = document.createElement('span'); probe.className = 'hp-probe'; probe.textContent = '0'.repeat(100);
  document.querySelector('.hp').appendChild(probe);
  const fit = () => {{
    const charW10 = probe.getBoundingClientRect().width / 100;          // char width at 10px
    let fs = FONT_MAX;                                                  // one size for all panels
    document.querySelectorAll('.hp-panel').forEach(panel => {{
      const doc = panel.querySelector('.hp-doc');
      const cs = getComputedStyle(doc);
      const avail = doc.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      fs = Math.min(fs, avail / (+panel.dataset.maxline * charW10 / 10));
    }});
    fs = Math.max(FONT_MIN, fs).toFixed(2) + 'px';
    document.querySelectorAll('.hp-doc').forEach(doc => doc.style.fontSize = fs);
  }};
  fit();
  new ResizeObserver(fit).observe(document.querySelector('.hp'));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
  window.addEventListener('load', fit);

  const tip = document.getElementById('hp-tip');
  document.querySelectorAll('.hp-panel').forEach(panel => {{
    const lat = panel.dataset.latent;
    panel.querySelector('.hp-doc').addEventListener('mousemove', e => {{
      const sp = e.target.closest('.tk');
      if (!sp) {{ tip.style.opacity = 0; return; }}
      tip.textContent = `latent ${{lat}}: ${{sp.dataset.a}}`;
      tip.style.opacity = 1;
      const r = document.querySelector('.hp').getBoundingClientRect();
      tip.style.left = (e.clientX - r.left + 12) + 'px';
      tip.style.top = (e.clientY - r.top + 14) + 'px';
    }});
    panel.querySelector('.hp-doc').addEventListener('mouseleave', () => tip.style.opacity = 0);
  }});
}})();
</script>
"""
stem = data["model"].split("/")[-1]
name = f"hex-periodic-community-maxact-docs-{stem}-layer{data['layer']}-l0{data['sae'].rsplit('_', 1)[-1]}{args.out_suffix}.html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / name).write_text(page)
print(f"wrote {HERE / 'figures' / name} ({len(page) / 1e3:.0f} KB)")
