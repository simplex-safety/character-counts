# Character-count centroids on the synthetic hex corpus, PCs 1-3 and 4-6, with a layer slider.
#
# Blog figures:
#   figures/hex-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to80.html   (model key gemma-2-9b)
#   figures/hex-count-centroids-by-layer-qwen3-8b-pc1-6-c10to80.html     (model key qwen3-8b)
#
# No model is run here. The input is the per-layer PCA written by harvest_hex_pca.py:
# lines of random hex digits, exactly W characters each, W = 20..80, 20 documents per width
# x 30 lines (each document all-lowercase or all-uppercase), tokens from the third newline
# on, centroids for character counts 10-80, PCA(6) per layer, signs aligned across layers.
# This script copies the counts and projections, sets the layer shown on load, and inlines
# the data and the widget (widgets/layer-panel.js: centroids joined by a line in count order,
# no highlighted layer band on the slider) into one HTML file.
#
# Input:   data/pca/hex_<model_key>/<hf model name>-hex.json   (harvest_hex_pca.py <model_key>)
# Outputs: data/<model_key>-hex-c10to80.json   counts + per-layer 6-PC projections
#          figures/hex-count-centroids-by-layer-<model_key>-pc1-6-c10to80.html   widget + data inline
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_centroids_by_layer.py [model_key]   (default gemma-2-9b)
# CPU only, under a second.

import json
import sys
from pathlib import Path

import yaml

MODEL_KEY = sys.argv[1] if len(sys.argv) > 1 else "gemma-2-9b"
HERE = Path(__file__).resolve().parent
with open(HERE.parent / "models.yaml") as f:
    HF_NAME = yaml.safe_load(f)[MODEL_KEY]["hf_name"]
SRC = HERE / "data" / "pca" / f"hex_{MODEL_KEY}" / f"{HF_NAME.split('/')[-1]}-hex.json"   # e.g. Qwen3-8B-Base-hex.json
# layer shown on load: 12 for gemma-2-9b (the layer of the Fourier spectrum and periodic planes
# figures); 17 for qwen3-8b (the layer with the most period-4 power, see fig_heatmap_and_plane.py)
INITIAL_LAYER = {"gemma-2-9b": 12, "qwen3-8b": 17}.get(MODEL_KEY)
MAX_W = 920             # same width as the prose centroids-by-layer figure

src = json.load(open(SRC))
data = {"model": src["model"], "charset": "hex", "highlight": None, "initial": INITIAL_LAYER,
        "counts": src["counts"], "layers": src["layers"]}
assert data["counts"] == sorted(data["counts"])        # the count-order line assumes sorted rows
assert all(len(L["proj"][0]) == 6 for L in data["layers"])
json_name = f"{MODEL_KEY}-hex-c10to80.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))
print(f"{src['model']}: {len(data['layers'])} layers, counts {data['counts'][0]}-{data['counts'][-1]}")

# standalone figure: the widget source and the data are spliced inline (no fetch); zero
# margins so an embed has no dead space
LAYER_PANEL_JS = (HERE / "widgets" / "layer-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in LAYER_PANEL_JS and "</script" not in data_json
figure_name = f"hex-count-centroids-by-layer-{MODEL_KEY}-pc1-6-c10to80.html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{LAYER_PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name}, figures/{figure_name} in {HERE}")
