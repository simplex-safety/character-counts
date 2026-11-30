# Builds the blog appendix figure periodic-ablation-newline-gemma-2-9b-width48.html: Gemma-2-9B's
# probability of predicting the newline at the last positions of width-48 hex lines, when subspaces
# of its residual stream are ablated at layers 6-36:
#   nothing; the period-8/4 planes (k = 8, 16; 4d); the period-8/4 frequency bands (k = 7-9, 15-17;
#   12d); and three 12d subspaces of other count-dependent directions (DFT coefficients of the
#   centroids at other frequencies) with the bands projected out, shown as thin lines under one chip.
# Every subspace has the prose top-10 PCs projected out, and all series come from one run of
# run_fixed_width.py (positions from line 3 on). x = character count 45-48, value labels at count 48.
#
# Quoted numbers that can be read off the JSON this script writes: 0.99 without ablation, 0.84 with
# the planes ablated (0.12 at count 47), 0.49 with the bands ablated, 0.50-0.53 for the three other
# 12d subspaces.
#
# Input:   data/fixed_width/curves_orth_prose.json   (run_fixed_width.py)
#          widgets/ablation-panel.js
# Outputs: data/gemma-2-9b-width48.json   data
#          figures/periodic-ablation-newline-gemma-2-9b-width48.html   standalone (widget + data inline)
#
# Usage, from the repo root. CPU only; under a second.
#   uv run hex_periodic_ablations/fig_fixed_width.py

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "fixed_width" / "curves_orth_prose.json"
COUNT_MIN = 45
MAX_W = 680
ORTH = "other count-dependent 12d subspaces (3 sets)"
SERIES = [   # (key in curves_orth_prose.json, label, color, dashed, group, thin)
    ("clean",       "nothing",                       "#0b0b0b", False, None,   False),
    ("planes4",     "period-8 & period-4 planes (4d)", "#4a3aa7", False, None,   False),
    ("bands12",     "period-8 & period-4 bands (12d)", "#c2307a", False, None,   False),
    ("offA12_orth", "other 12d (k 10–12, 19–21)",   "#e08a2c", False, "orth", True),
    ("offB12_orth", "other 12d (k 5, 6, 10, 11, 13, 14)", "#e08a2c", False, "orth", True),
    ("offC12_orth", "other 12d (k 19, 21–23, 25, 26)", "#e08a2c", False, "orth", True),
]

src = json.load(open(SRC))
assert src["protect"] == "prose"
W, counts = src["width"], src["counts"]
idx = [counts.index(c) for c in range(COUNT_MIN, W + 1)]
data = {"width": W, "ablation_layers": src["ablation_layers"], "counts": list(range(COUNT_MIN, W + 1)),
        "series": [{"key": k, "label": lab, "color": col, "dashed": dash,
                    **({"group": grp, "group_label": ORTH} if grp else {}), **({"thin": True} if thin else {}),
                    "mean": [round(src["curves"][k]["mean"][i], 4) for i in idx],
                    "sem": [round(src["curves"][k]["sem"][i], 4) for i in idx]}
                   for k, lab, col, dash, grp, thin in SERIES]}
for s in data["series"]:
    print(f"{s['label']:38s} " + "  ".join(f"{c}: {m:.3f}" for c, m in zip(data["counts"], s["mean"])))
json_name = "gemma-2-9b-width48.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone HTML: the widget source and the data are spliced inline, so the page needs no fetch();
# zero margins and no scrolling, for embedding
PANEL_JS = (HERE / "widgets" / "ablation-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "periodic-ablation-newline-gemma-2-9b-width48.html"
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name} and figures/{figure_name} in {HERE}")
