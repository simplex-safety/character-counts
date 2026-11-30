# Interactive figure: the joint (character count x document width) centroids of gemma-2-9b
# in their top three principal components, with a slider over the 42 layers.
#
# Blog figure: figures/joint-width-char-centroids-by-layer-gemma-2-9b-pc1-3-c10to150-w160.html
#
# Per layer: PCA(3) (randomized solver, random_state 0) fit on the 11,366 centroids (widths
# 20-160, counts 10 to min(width, 150), 300 documents of 25 lines per width, tokens from the
# third newline on), each centroid weighted equally. Each PC is sign-flipped where needed to
# correlate positively with the same PC of the previous layer. The projections are quantized
# to uint16 per PC for the widget. Colours are computed in the widget: hue from
# count / width (blue at the start of the line, red at the end), lightness from width (wide
# documents darker). The slider marks layers 11-14 and opens at layer 11.
#
# Inputs:
#   data/centroids_gemma-2-9b.npz    from harvest_width_count.py
#   widgets/joint-slider-panel.js
# Outputs:
#   data/gemma-2-9b-joint-width-char-pc1-3.json    projections (also read by
#                                                  fig_width_count_three_layers.py)
#   figures/joint-width-char-centroids-by-layer-gemma-2-9b-pc1-3-c10to150-w160.html
#                                                  standalone figure, widget and data inlined
#
# Usage (from the repo root): uv run joint_centroids/fig_width_count_by_layer.py
# CPU only. Loads the 6.8 GB centroid array into memory; about 2 minutes.

import base64
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

STEM = "gemma-2-9b"
HIGHLIGHT_LAYER = [11, 14]      # band marked on the slider
INITIAL_LAYER = 11
HERE = Path(__file__).resolve().parent

d = np.load(HERE / "data" / f"centroids_{STEM}.npz")
centroids = d["centroids"]          # (n_layers, n_cells, d_model)
counts = d["cell_counts"]
widths = d["cell_widths"]
n_layers = centroids.shape[0]
print(f"{n_layers} layers, {len(counts)} (count, width) cells, "
      f"tokens/cell min {d['cell_n'].min()}, median {int(np.median(d['cell_n']))}")

# per-layer PCA(3), sign-aligned across layers (as in make_hero_video.py)
layers_out = []
prev = None
for l in tqdm(range(n_layers), desc="PCA per layer"):
    pca = PCA(n_components=3, svd_solver="randomized", random_state=0)
    proj = pca.fit_transform(centroids[l].astype(np.float64))
    if prev is not None:
        proj *= np.where((proj * prev).sum(axis=0) < 0, -1.0, 1.0)
    prev = proj
    # uint16 quantization per PC, base64-encoded (decoded in joint-slider-panel.js)
    lo = np.round(proj.min(axis=0), 3)
    hi = np.round(proj.max(axis=0), 3)
    q = np.clip(np.round((proj - lo) / np.maximum(hi - lo, 1e-6) * 65535), 0, 65535).astype("<u2")
    layers_out.append({
        "lo": lo.tolist(), "hi": hi.tolist(),
        "b64": base64.b64encode(q.tobytes()).decode(),
        "evr": [round(v, 4) for v in pca.explained_variance_ratio_.tolist()],
    })

data = {
    "model": str(d["hf_name"]),
    "highlight": HIGHLIGHT_LAYER,
    "initial": INITIAL_LAYER,
    "counts": counts.tolist(),
    "widths": widths.tolist(),
    "layers": layers_out,
}
data_json = json.dumps(data, separators=(",", ":"))
json_path = HERE / "data" / f"{STEM}-joint-width-char-pc1-3.json"
json_path.write_text(data_json)

panel_js = (HERE / "widgets" / "joint-slider-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json

# Zero margins so the embedded figure has no dead space below it.
fig_name = f"joint-width-char-centroids-by-layer-{STEM}-pc1-3-c10to150-w160.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:760px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"{fig_name}: {len(data_json) / 1e6:.1f} MB of inlined data")
