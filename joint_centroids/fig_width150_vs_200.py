# Interactive figure: character count centroids (counts 10-150) of gemma-2-9b computed on the
# same paragraphs wrapped at width 150 and at width 200, drawn as two curves in a shared
# 3D projection, with a slider over the 42 layers.
#
# Blog figure: figures/count-centroids-width150-vs-width200-gemma-2-9b-c10to150.html
#
# Per layer: PCA(3) (randomized solver, random_state 0) fit on the 282 centroids of both
# widths stacked (141 counts x 2 widths), each PC sign-flipped where needed to correlate
# positively with the same PC of the previous layer, quantized to uint16 per PC for the
# widget. The widget draws width 150 in blue and width 200 in orange, both darkening with
# count, and opens at layer 14.
#
# The script also prints, per layer, the distance between the two curves at counts 50, 100,
# 130, 140 and 150 in the full residual space, divided by the arc length of the width-200
# curve (the sum of distances between its consecutive centroids).
#
# Inputs:
#   data/centroids_width150_vs_200_gemma-2-9b.npz    from harvest_width150_vs_200.py
#   widgets/mixing-panel.js
# Outputs:
#   data/centroid-mixing.json    projections
#   figures/count-centroids-width150-vs-width200-gemma-2-9b-c10to150.html
#                                standalone figure, widget and data inlined
#
# Usage (from the repo root): uv run joint_centroids/fig_width150_vs_200.py
# CPU only. A few seconds.

import base64
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
INITIAL_LAYER = 14
MAX_W = 760

d = np.load(HERE / "data" / "centroids_width150_vs_200_gemma-2-9b.npz")
centroids = d["centroids"].astype(np.float64)    # (n_layers, 2, n_counts, d_model)
widths, counts = d["widths"].tolist(), d["counts"].tolist()
n_layers, _, n_c, _ = centroids.shape
print(f"tokens per centroid: min {d['cell_n'].min()}, median {int(np.median(d['cell_n']))}")

print("distance between curves / length of width-200 curve, at counts 50, 100, 130, 140, 150")
layers_out, prev = [], None
for l in range(n_layers):
    X = centroids[l].reshape(2 * n_c, -1)
    a, b = centroids[l, 0], centroids[l, 1]
    length = np.linalg.norm(np.diff(b, axis=0), axis=1).sum()
    gap = np.linalg.norm(a - b, axis=1) / length
    print(f"  L{l:2d}  " + "  ".join(f"{gap[counts.index(c)]:.3f}" for c in (50, 100, 130, 140, 150)))

    pca = PCA(n_components=3, svd_solver="randomized", random_state=0)
    proj = pca.fit_transform(X)
    if prev is not None:
        proj *= np.where((proj * prev).sum(axis=0) < 0, -1.0, 1.0)
    prev = proj
    lo, hi = np.round(proj.min(axis=0), 3), np.round(proj.max(axis=0), 3)
    q = np.clip(np.round((proj - lo) / np.maximum(hi - lo, 1e-6) * 65535), 0, 65535).astype("<u2")
    layers_out.append({"lo": lo.tolist(), "hi": hi.tolist(), "b64": base64.b64encode(q.tobytes()).decode(),
                       "evr": [round(v, 4) for v in pca.explained_variance_ratio_.tolist()]})

data = {"model": str(d["hf_name"]), "counts": counts, "widths": widths, "initial": INITIAL_LAYER, "layers": layers_out}
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / "centroid-mixing.json").write_text(data_json)

panel_js = (HERE / "widgets" / "mixing-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
fig_name = "count-centroids-width150-vs-width200-gemma-2-9b-c10to150.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote {fig_name} ({len(data_json) / 1e3:.0f} KB data)")
