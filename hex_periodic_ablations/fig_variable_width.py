# Builds the blog figure periodic-ablation-variable-width-gemma-2-9b.html: Gemma-2-9B's probability
# of predicting a newline at every character count of hex lines whose width varies from line to line
# (16, 24, ..., 64, drawn independently per line), with subspaces of its residual stream ablated at
# layers 6-36. The subspaces are planes fitted to the hex centroids with the prose top-10 PCs
# projected out (run_variable_width.py).
#   nothing; period-8 & period-4 planes (4d); period-8 plane; period-4 plane; and the control named by
#   --controls, drawn dashed. Default: rawpc4_top50, a random 4d subspace inside the top 50 raw PCs with
#   the prose PCs and both planes projected out, raw PCs of 1,600 other documents (run_variable_width.py
#   --pc-pools 50 --pc-draws 10 --pc-docs 1600). For a
#   name without _s<s>, the line summarises all its draws in the results file: --summary mean (default), at
#   every count the mean over the draws of their mean P(newline), with the standard error over the draws
#   (the spread between random subspaces) in place of the standard error over tokens; or --summary
#   representative, the one draw whose peak over midway is closest to the median over the draws (ties: the
#   lowest draw). Peak over midway: the mean over the possible line ends w but the last of
#   ln P(w) - ln P(w + 4), from the mean P(newline) by character count; how much of the periodic pattern is
#   left. Every draw's value is saved with the data ("draws"). random4_perp (the earlier control) or a single
#   draw (rawpc4_top50_s3) can be named instead.
# Tokens on lines 3 onward. Mean and standard error per character count are over tokens.
#
# Input:   data/variable_width/results.npz   (run_variable_width.py; --results for another file)
#          widgets/vw-ablation-panel.js
# Outputs: data/gemma-2-9b-variable-width.json   data
#          figures/periodic-ablation-variable-width-gemma-2-9b.html   standalone (widget + data inline)
#          (--name gives other names to both, for trial versions)
#
# Usage, from the repo root. CPU only; a few seconds.
#   uv run hex_periodic_ablations/fig_variable_width.py

import argparse
import json
import re
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results.npz", help="file in data/variable_width/ (run_variable_width.py)")
parser.add_argument("--controls", nargs="+", default=["rawpc4_top50"], help="control conditions drawn as dashed lines")
parser.add_argument("--summary", choices=["mean", "representative"], default="mean",
                    help="how a family of random draws becomes one line")
parser.add_argument("--name", default=None, help="suffix for the output names (trial versions)")
args = parser.parse_args()

HERE = Path(__file__).resolve().parent
R = np.load(HERE / "data" / "variable_width" / args.results)
MAX_W = 680
widths = R["widths"].tolist()
use = R["line"] >= 3
counts = list(range(1, max(widths) + 1))
masks = [use & (R["count"] == c) for c in counts]
half = (widths[1] - widths[0]) // 2


def peak_over_midway(key):
    m = [R["p_" + key][mask].mean() for mask in masks]
    return float(np.mean([np.log(m[w - 1] / m[w + half - 1]) for w in widths[:-1]]))


SERIES = [   # (key in results.npz, label, color, dashed, shown at load)
    ("clean",          "nothing",                         "#0b0b0b", False, True),
    ("periodic4_perp", "period-8 & period-4 planes (4d)", "#4a3aa7", False, True),
    ("period8_perp",   "period-8 plane (2d)",             "#2f8fb0", False, False),
    ("period4_perp",   "period-4 plane (2d)",             "#3f9a5a", False, False),
]
CONTROL_COLORS = ["#9a9a9a", "#c0398a", "#eb6834", "#1baf7a"]
families = {}                # control family -> its draws, every draw's peak over midway, how the line is made
runs = [str(r) for r in R["runs"]]
for i, key in enumerate(args.controls):
    m = re.fullmatch(r"(rawpc4|tokpc4)_top(\d+)(?:_s(\d+))?", key)
    if key == "random4_perp":
        shown, label = key, "random 4d subspace"
    else:
        label = f"random 4d in the top {m[2]} {'raw' if m[1] == 'rawpc4' else 'token'} PCs"   # details: in the post's caption
        shown = key
        if m[3] is None:     # one representative draw of the family
            draws = sorted((r for r in runs if re.fullmatch(re.escape(key) + r"_s\d+", r)), key=lambda r: int(r.rsplit("_s", 1)[1]))
            assert draws, f"no draws of {key} in {args.results}"
            score = {d: peak_over_midway(d) for d in draws}
            median = float(np.median(list(score.values())))
            families[key] = {"draws": draws, "peak_over_midway": score, "median": median, "summary": args.summary}
            if args.summary == "representative":
                shown = min(draws, key=lambda d: (abs(score[d] - median), int(d.rsplit("_s", 1)[1])))
                families[key]["shown"] = shown
            print(f"{key}: peak over midway of its {len(draws)} draws " + ", ".join(f"{v:.2f}" for v in score.values())
                  + f"; median {median:.2f}; line: " + (f"{shown} ({score[shown]:.2f})" if args.summary == "representative"
                                                        else f"mean over the {len(draws)} draws"))
    SERIES.append((shown, label, CONTROL_COLORS[i % len(CONTROL_COLORS)], True, i == 0))

def line(key):                # mean and standard error by count: over tokens, or over the draws of a family
    if key in families and args.summary == "mean":
        per_draw = np.array([[R["p_" + d][m].mean() for m in masks] for d in families[key]["draws"]])
        return per_draw.mean(0), per_draw.std(0, ddof=1) / np.sqrt(len(per_draw))
    return (np.array([R["p_" + key][m].mean() for m in masks]),
            np.array([R["p_" + key][m].std() / np.sqrt(m.sum()) for m in masks]))


data = {"widths": widths, "ablation_layers": [int(R["layers"][0]), int(R["layers"][-1])],
        "n_docs": int(R["doc"].max()) + 1, "counts": counts,
        "n": [int(m.sum()) for m in masks],
        "series": [{"key": k, "label": lab, "color": col, "dashed": dash, "on": on,
                    "mean": [float(f"{v:.4g}") for v in line(k)[0]],
                    "sem": [float(f"{v:.3g}") for v in line(k)[1]]}
                   for k, lab, col, dash, on in SERIES],
        **({"controls": families} if families else {})}
for s in data["series"]:
    print(f"{s['label']:34s} " + "  ".join(f"{w}: {s['mean'][w - 1]:.3f}" for w in widths))
print("tokens per count: min", min(data["n"]), "max", max(data["n"]))
json_name = "gemma-2-9b-variable-width" + (f"-{args.name}" if args.name else "") + ".json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone HTML: the widget source and the data are spliced inline, so the page needs no fetch();
# zero margins and no scrolling, for embedding
PANEL_JS = (HERE / "widgets" / "vw-ablation-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "periodic-ablation-variable-width-gemma-2-9b" + (f"-{args.name}" if args.name else "") + ".html"
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name} and figures/{figure_name} in {HERE}")
