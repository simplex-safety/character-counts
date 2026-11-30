# Builds the grid of tuning curves across SAE dictionary size and sparsity.
#
# What it does: collects the tuning curves p(latent fires | character count) of the latents
# that tiling.py selected for six Gemma Scope SAEs at layer 11 of gemma-2-9b, and lays them
# out as a 2x3 grid: rows = dictionary size (16k / 131k), columns = low / medium / high
# average L0 (16k: 10, 60, 255; 131k: 9, 49, 162). Each panel starts with one latent
# highlighted. The 16k highlights are fixed by hand (2444, 8584, 14616); each 131k highlight
# is the latent of that SAE whose tuning curve has the highest Pearson correlation with the
# 16k highlight of the same column. No selection or statistics are recomputed here.
#
# Blog figure:
#   figures/tiling-l0-width-grid-gemma-2-9b.html
#
# Inputs (each written by tiling.py; see README.md for the six commands):
#   data/width_16k_l0_{10,60,255}_c10to150w160/gemma-2-9b-tiling.json
#   data/width_131k_l0_{9,49,162}_c10to150w160/gemma-2-9b-tiling.json
#   widgets/tiling-grid-panel.js
#
# Outputs:
#   data/gemma-2-9b-tiling-grid.json             the tuning curves of all six panels
#   figures/tiling-l0-width-grid-gemma-2-9b.html self-contained figure
#
# Usage (from the repo root; CPU only, about a second):
#   uv run sae_tiling/fig_l0_width_grid.py

import json
from pathlib import Path

import numpy as np

# rows = SAE width, columns = low / medium / high average L0 (approximately matched
# between the two widths: 10~9, 60~49, 255~162), all from the counts-10-150
# (_c10to150w160) tiling runs. Each panel default-highlights one latent: the 16k highlights
# are hand-picked; each 131k highlight is then auto-matched below as the latent whose
# tuning curve best correlates with its column's 16k highlight, so the two latents in
# a column have similar receptive fields across the two SAE widths.
TAG = "c10to150w160"
GRID = [
    [("16k", 10, 2444), ("16k", 60, 8584), ("16k", 255, 14616)],
    [("131k", 9, None), ("131k", 49, None), ("131k", 162, None)],
]

HERE = Path(__file__).resolve().parent
src_root = HERE / "data"

panels = []
for row in GRID:
    panel_row = []
    for width, l0, highlight in row:
        run = json.load(open(src_root / f"width_{width}_l0_{l0}_{TAG}" / "gemma-2-9b-tiling.json"))
        assert run["sae"] == f"layer_11/width_{width}/average_l0_{l0}"
        panel_row.append({
            "width": width,
            "l0": l0,
            "sae": run["sae"],
            "highlight": highlight,
            "char_counts": run["char_counts"],
            "latents": [{"id": L["id"], "p": L["p"]} for L in run["latents"]],
        })
    panels.append(panel_row)

# Auto-match each 131k highlight to its column's 16k highlight by tuning-curve
# correlation (both runs share the same char-count grid).
for top, bot in zip(panels[0], panels[1]):
    assert top["highlight"] is not None and bot["char_counts"] == top["char_counts"]
    p_top = np.array(next(L["p"] for L in top["latents"] if L["id"] == top["highlight"]))
    corrs = [np.corrcoef(p_top, L["p"])[0, 1] for L in bot["latents"]]
    best = int(np.argmax(corrs))
    bot["highlight"] = bot["latents"][best]["id"]
    print(f"column L0={top['l0']}/{bot['l0']}: 16k latent {top['highlight']} ~ "
          f"131k latent {bot['highlight']} (r={corrs[best]:.3f})")

count_min = min(min(P["char_counts"]) for row in panels for P in row)
count_max = max(max(P["char_counts"]) for row in panels for P in row)

data = {
    "model": "google/gemma-2-9b",
    "layer": 11,
    "count_range": [count_min, count_max],
    "panels": panels,
}
with open(HERE / "data" / "gemma-2-9b-tiling-grid.json", "w") as f:
    json.dump(data, f, separators=(",", ":"))

for row in panels:
    for P in row:
        print(f"width {P['width']:>4}, L0 = {P['l0']:>3}: {len(P['latents'])} latents")

# ---- self-contained figure: widget source and data inline in one HTML file (`export`
# declarations are legal in an inline module script). body/figure margins are zeroed so an
# embed has no dead space below the figure. overflow is hidden so the embed is never
# scrollable: when an iframe is sized to the document's integer scrollHeight (which still
# counts hidden overflow), a fractional-pixel remainder or the tooltip poking past the edge
# would otherwise leave a scrollable frame that catches the wheel while scrolling the host
# page.
panel_js = (HERE / "widgets" / "tiling-grid-panel.js").read_text()
figure_name = "tiling-l0-width-grid-gemma-2-9b"
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json
FIGURE_HTML = f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
"""
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / f"{figure_name}.html").write_text(FIGURE_HTML)
print(f"Wrote {HERE / 'data' / 'gemma-2-9b-tiling-grid.json'} and {HERE / 'figures' / (figure_name + '.html')}")
