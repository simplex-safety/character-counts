# gemma-2-9b character-count centroids on exact-width hex documents at one layer (default
# 12), projected onto the period-8 plane (left) and the period-4 plane (right). Two SVG
# panels; centroids joined in count order, colored by count mod P (toggle: by count).
#
# Blog figure: figures/hex-periodic-planes-gemma-2-9b-layer12.html
#
# No model is run here. Data: the hex centroids saved by harvest_fourier.py -- hex lines of
# exactly W characters, W = 20..99, 20 sequences per width; centroids for counts 12-75.
#
# Period-P plane: center the centroids across counts, fit them by least squares to
# [cos(2 pi c / P), sin(2 pi c / P)] (no intercept), and orthonormalize the two coefficient
# vectors (QR). QR signs are fixed so that R has a positive diagonal: the first basis vector
# is then the cos direction, so residue 0 (mod P) sits near the +x axis and counts advance
# counterclockwise. The share of the centroids' variance inside each plane is stored and
# shown by the widget.
#
# Input:   data/fourier/hex/google--gemma-2-9b/data.npz
#          (harvest_fourier.py --model gemma-2-9b --corpus hex)
# Outputs: data/hex-periodic-planes-gemma-2-9b-layer<L>.json   counts + per-plane 2D projections
#          figures/hex-periodic-planes-gemma-2-9b-layer<L>.html   widget + data inline
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_periodic_planes.py [layer]   (default 12)
# CPU only, a few seconds.

import json
import sys
from pathlib import Path

import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz"
MAX_W = 680

d = np.load(SRC)
counts = d["counts"].astype(float)
assert counts.tolist() == list(range(12, 76))
X = d["mean_activations"][LAYER].astype(np.float64)        # (64 counts, d_model)
Xc = X - X.mean(axis=0)

planes = []
for P in [8, 4]:
    A = np.stack([np.cos(2 * np.pi * counts / P), np.sin(2 * np.pi * counts / P)], axis=1)   # (64, 2)
    B = np.linalg.lstsq(A, Xc, rcond=None)[0]                # (2, d_model): cos and sin coefficient vectors
    Q, R = np.linalg.qr(B.T)                                 # Q: (d_model, 2) orthonormal
    Q = Q * np.sign(np.diag(R))                              # positive diagonal: Q[:, 0] along the cos vector
    Y = Xc @ Q                                               # (64, 2)
    frac = (Y ** 2).sum() / (Xc ** 2).sum()
    print(f"layer {LAYER}, period-{P} plane: {frac:.1%} of centroid variance")
    planes.append({"period": P, "var_frac": round(frac, 4), "proj": [[round(v, 3) for v in row] for row in Y.tolist()]})

data = {"model": "google/gemma-2-9b", "layer": LAYER, "counts": [int(c) for c in counts], "planes": planes}
json_name = f"hex-periodic-planes-gemma-2-9b-layer{LAYER}.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone figure: the widget source and the data are spliced inline (no fetch); zero
# margins and no scrolling inside an embed
PANEL_JS = (HERE / "widgets" / "plane-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = f"hex-periodic-planes-gemma-2-9b-layer{LAYER}.html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name}, figures/{figure_name} in {HERE}")
