# Builds the blog appendix figure periodic-ablation-variable-width-factors-gemma-2-9b.html: the
# variable-width ablation for four line-width factors X (lines end at 2X, 3X, ..., 8X; X = 7, 8, 9,
# 10), one panel per X, plus a summary panel of the mean log-odds jump into a line end. The ablated
# subspaces are the same for every X: the period-8 and period-4 planes fitted on the fixed-width hex
# centroids, prose top-10 PCs projected out, layers 6-36 (run_variable_width.py).
#   nothing; period-8 & period-4 planes (4d); period-8 plane; period-4 plane (no random control is drawn here;
#   Figure 13, fig_variable_width.py, has one)
# Tokens on lines 3 onward. Mean and standard error per count are over tokens.
# Log-odds jump at a line end w: logit(mean P at w) - logit(mean P at w - 1), averaged over the line
# ends 2X..7X (8X is left out: there the line always ends).
#
# Quoted numbers that come from the "jump" values this script writes: the log-odds rise at a line end
# of about 2.5 (2.6 in the factors paragraph) without ablation and about 0.1 with both planes ablated
# at X = 8, and about 1 without ablation at X = 7, 9, 10.
#
# Inputs:  data/variable_width/results.npz (X = 8) and results_factor<X>.npz (X = 7, 9, 10), from
#          run_variable_width.py --pc-pools 50 --pc-draws 10 --pc-docs 1600, with --factor X for X = 7, 9, 10
#          (the random controls in them are not used here)
#          widgets/vw-factors-panel.js
# Outputs: data/gemma-2-9b-variable-width-factors.json   data
#          figures/periodic-ablation-variable-width-factors-gemma-2-9b.html   standalone (widget + data inline)
#
# Usage, from the repo root. CPU only; a few seconds.
#   uv run hex_periodic_ablations/fig_variable_width_factors.py

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "variable_width"
FACTORS = [7, 8, 9, 10]
MAX_W = 680
SERIES = [   # (key in results*.npz, label, color, dashed, shown at load) -- as in fig_variable_width.py
    ("clean",          "nothing",                         "#0b0b0b", False, True),
    ("periodic4_perp", "period-8 & period-4 planes (4d)", "#4a3aa7", False, True),
    ("period8_perp",   "period-8 plane (2d)",             "#2f8fb0", False, False),
    ("period4_perp",   "period-4 plane (2d)",             "#3f9a5a", False, False),
]
logit = lambda p: np.log(p / (1 - p))

panels = []
for X in FACTORS:
    R = np.load(SRC / ("results.npz" if X == 8 else f"results_factor{X}.npz"))
    widths = R["widths"].tolist()
    assert widths == [X * m for m in range(2, 9)]
    use = R["line"] >= 3
    counts = list(range(1, max(widths) + 1))
    masks = [use & (R["count"] == c) for c in counts]
    panel = {"factor": X, "widths": widths, "counts": counts, "n_docs": int(R["doc"].max()) + 1, "series": {}}
    for k, *_ in SERIES:
        p = R["p_" + k]
        mean = np.array([p[m].mean() for m in masks])
        jump = [logit(mean[w - 1]) - logit(mean[w - 2]) for w in widths[:-1]]
        panel["series"][k] = {"mean": [float(f"{v:.4g}") for v in mean],
                              "sem": [float(f"{p[m].std() / np.sqrt(m.sum()):.3g}") for m in masks],
                              "jump": round(float(np.mean(jump)), 3)}
    panels.append(panel)
    print(f"X = {X:2d}: mean log-odds jump at 2X..7X  " +
          "  ".join(f"{k}: {panel['series'][k]['jump']:.2f}" for k, *_ in SERIES))

data = {"ablation_layers": [6, 36], "series": [{"key": k, "label": lab, "color": col, "dashed": dash, "on": on}
                                               for k, lab, col, dash, on in SERIES], "panels": panels}
json_name = "gemma-2-9b-variable-width-factors.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone HTML: the widget source and the data are spliced inline, so the page needs no fetch();
# zero margins and no scrolling, for embedding
PANEL_JS = (HERE / "widgets" / "vw-factors-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "periodic-ablation-variable-width-factors-gemma-2-9b.html"
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name} and figures/{figure_name} in {HERE}")
