# Builds the figure comparing SAE tilings across sparsity.
#
# What it does: for three Gemma Scope SAEs at layer 11 of gemma-2-9b with 16k latents and
# average L0 10 / 60 / 255, collects what tiling.py computed for each (centroids in PCs 1-3,
# centroids of the reconstruction from the selected latents only, decoder bias and decoder
# directions, tuning curves) into one three-column figure. No selection or statistics are
# recomputed here. The three runs must come from the same harvest corpus and give exactly
# the same rounded centroid projections, count grid and explained variance ratios; this is
# asserted, because the figure draws one set of centroids and shares one camera across the
# three 3D panes.
#
# Blog figure:
#   figures/tiling-across-sparsity-gemma-2-9b-16k-l0-10-60-255.html
#
# Inputs (each written by tiling.py; see README.md for the three commands):
#   data/width_16k_l0_{10,60,255}_c10to150w160/gemma-2-9b-tiling.json
#   widgets/tiling-sparsity-panel.js
#
# Outputs:
#   data/gemma-2-9b-tiling-sparsity.json    the aggregated data
#   figures/tiling-across-sparsity-gemma-2-9b-16k-l0-10-60-255.html   self-contained figure
#
# Usage (from the repo root; CPU only, about a second):
#   uv run sae_tiling/fig_across_sparsity.py

import json
from pathlib import Path

TAG = "c10to150w160"
SAES = [("16k", 10), ("16k", 60), ("16k", 255)]

HERE = Path(__file__).resolve().parent
src_root = HERE / "data"

runs = [json.load(open(src_root / f"width_{w}_l0_{l0}_{TAG}" / "gemma-2-9b-tiling.json")) for w, l0 in SAES]
for (w, l0), run in zip(SAES, runs):
    assert run["sae"] == f"layer_11/width_{w}/average_l0_{l0}"
    assert run["proj"] == runs[0]["proj"] and run["char_counts"] == runs[0]["char_counts"] and run["evr"] == runs[0]["evr"]

data = {
    "model": "google/gemma-2-9b",
    "layer": 11,
    "char_counts": runs[0]["char_counts"],
    "proj": runs[0]["proj"],
    "evr": runs[0]["evr"],
    "panels": [{
        "width": w,
        "l0": l0,
        "sae": run["sae"],
        "proj_recon": run["proj_recon"],
        "b_dec": run["b_dec"],
        "latents": [{"id": L["id"], "color": L["color"], "p": L["p"], "dir": L["dir"]} for L in run["latents"]],
    } for (w, l0), run in zip(SAES, runs)],
}
for P in data["panels"]:
    print(f"{P['sae']}: {len(P['latents'])} latents")

data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / "gemma-2-9b-tiling-sparsity.json").write_text(data_json)

# Self-contained figure: widget source spliced into one inline module, data passed as a
# literal. Zero margins and no overflow so an embed has no dead space and never scrolls.
panel_js = (HERE / "widgets" / "tiling-sparsity-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
figure_name = "tiling-across-sparsity-gemma-2-9b-16k-l0-" + "-".join(str(l0) for _, l0 in SAES) + ".html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote {HERE / 'data' / 'gemma-2-9b-tiling-sparsity.json'} and {HERE / 'figures' / figure_name}")
