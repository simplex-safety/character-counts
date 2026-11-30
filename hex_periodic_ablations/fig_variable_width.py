# Builds the blog figure periodic-ablation-variable-width-gemma-2-9b.html: Gemma-2-9B's probability
# of predicting a newline at every character count of hex lines whose width varies from line to line
# (16, 24, ..., 64, drawn independently per line), with subspaces of its residual stream ablated at
# layers 6-36. The subspaces are planes fitted to the hex centroids with the prose top-10 PCs
# projected out (run_variable_width.py).
#   nothing; period-8 & period-4 planes (4d); period-8 plane; period-4 plane; random 4d (control)
# Tokens on lines 3 onward. Mean and standard error per character count are over tokens.
#
# Input:   data/variable_width/results.npz   (run_variable_width.py)
#          widgets/vw-ablation-panel.js
# Outputs: data/gemma-2-9b-variable-width.json   data
#          figures/periodic-ablation-variable-width-gemma-2-9b.html   standalone (widget + data inline)
#
# Usage, from the repo root. CPU only; a few seconds.
#   uv run hex_periodic_ablations/fig_variable_width.py

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = np.load(HERE / "data" / "variable_width" / "results.npz")
MAX_W = 680
SERIES = [   # (key in results.npz, label, color, dashed, shown at load)
    ("clean",          "nothing",                         "#0b0b0b", False, True),
    ("periodic4_perp", "period-8 & period-4 planes (4d)", "#4a3aa7", False, True),
    ("period8_perp",   "period-8 plane (2d)",             "#2f8fb0", False, False),
    ("period4_perp",   "period-4 plane (2d)",             "#3f9a5a", False, False),
    ("random4_perp",   "random 4d subspace",              "#9a9a9a", True,  True),
]

widths = R["widths"].tolist()
use = R["line"] >= 3
counts = list(range(1, max(widths) + 1))
masks = [use & (R["count"] == c) for c in counts]
data = {"widths": widths, "ablation_layers": [int(R["layers"][0]), int(R["layers"][-1])],
        "n_docs": int(R["doc"].max()) + 1, "counts": counts,
        "n": [int(m.sum()) for m in masks],
        "series": [{"key": k, "label": lab, "color": col, "dashed": dash, "on": on,
                    "mean": [float(f"{R['p_' + k][m].mean():.4g}") for m in masks],
                    "sem": [float(f"{R['p_' + k][m].std() / np.sqrt(m.sum()):.3g}") for m in masks]}
                   for k, lab, col, dash, on in SERIES]}
for s in data["series"]:
    print(f"{s['label']:34s} " + "  ".join(f"{w}: {s['mean'][w - 1]:.3f}" for w in widths))
print("tokens per count: min", min(data["n"]), "max", max(data["n"]))
json_name = "gemma-2-9b-variable-width.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone HTML: the widget source and the data are spliced inline, so the page needs no fetch();
# zero margins and no scrolling, for embedding
PANEL_JS = (HERE / "widgets" / "vw-ablation-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "periodic-ablation-variable-width-gemma-2-9b.html"
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name} and figures/{figure_name} in {HERE}")
