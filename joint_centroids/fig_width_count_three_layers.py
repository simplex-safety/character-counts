# Interactive figure: the joint (character count x document width) centroids of gemma-2-9b at
# three fixed layers (8, 11 and 15) side by side, each pane rotatable.
#
# Blog figure: figures/joint-width-char-centroids-gemma-2-9b-layers-8-11-15-c10to150-w160.html
#
# The projections are copied from the data of the layer-slider figure (widths 20-160, counts
# 10 to min(width, 150), 300 documents of 25 lines per width, tokens from the third newline
# on, per-layer PCA(3) sign-aligned across layers), so each pane shows what the slider figure
# shows at that layer. Nothing is recomputed here; this script selects three layers and sets
# the initial camera of each pane.
#
# Inputs:
#   data/gemma-2-9b-joint-width-char-pc1-3.json    from fig_width_count_by_layer.py
#   widgets/three-layer-panel.js
# Outputs:
#   data/three-layers.json    the three selected layers
#   figures/joint-width-char-centroids-gemma-2-9b-layers-8-11-15-c10to150-w160.html
#                             standalone figure, widget and data inlined
#
# Usage (from the repo root): uv run joint_centroids/fig_width_count_three_layers.py
# CPU only. Takes about a second.

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "gemma-2-9b-joint-width-char-pc1-3.json"
LAYERS = [8, 11, 15]
# initial camera [elevation, azimuth] per layer, in degrees: the face of the layer-8 sheet, the side
# of the layer-11 shell (the slider figure's default view), the arc of the layer-15 surface
VIEWS = {8: [50, 60], 11: [18, -110], 15: [50, 120]}
MAX_W = 900

d = json.loads(SRC.read_text())
data = {"model": d["model"], "counts": d["counts"], "widths": d["widths"],
        "panes": [{"layer": l, "view": VIEWS[l], **d["layers"][l]} for l in LAYERS]}
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / "three-layers.json").write_text(data_json)

panel_js = (HERE / "widgets" / "three-layer-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
fig_name = f"joint-width-char-centroids-gemma-2-9b-layers-{'-'.join(map(str, LAYERS))}-c10to150-w160.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote {fig_name} ({len(data_json) / 1e6:.2f} MB data)")
