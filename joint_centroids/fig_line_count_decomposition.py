# Interactive figure: the joint (character count x line number) centroids of gemma-2-9b next
# to the two marginal sets of centroids and their sum, with a layer slider. Four panes, each
# in its own top three principal components at each layer:
#   top left      mu_c          count centroids (tokens at count c, any line)
#   top right     mu_l          line centroids (tokens on line l, any count)
#   bottom left   mu_c + mu_l   their sum minus the grand mean, per (c, l) cell
#   bottom right  mu_{c,l}      the joint centroids
#
# Blog figure: figures/joint-line-char-decomposition-gemma-2-9b-30lines.html, and the
# fraction of variance it reports per layer.
#
# Same centroids as line_count.py (30-line documents, counts 10-150, lines 1-30, 4,230
# cells). The marginals are means of the joint centroids weighted by the number of tokens in
# each cell: mu_c over the 30 lines at count c, mu_l over the 141 counts on line l. They are
# therefore the count-only and line-only centroids of the same tokens, which are the tokens
# with count 10-150. g is the token-weighted mean of all cells, and the sum for cell (c, l)
# is mu_c + mu_l - g.
#
# Reported fraction of variance, per layer:
#   1 - sum((mu_{c,l} - sum_{c,l})^2) / sum((mu_{c,l} - mean of mu_{c,l} over cells)^2)
# over all cells and all residual dimensions, with every cell weighted equally.
#
# Each pane has its own PCA(3) (randomized solver, random_state 0), sign-flipped per PC to
# correlate positively with the previous layer. The sum pane is then multiplied by the
# orthogonal matrix that best maps its three coordinates onto those of the joint pane at the
# same layer (scipy.linalg.orthogonal_procrustes), so the two bottom panes are seen from the
# same direction. That matrix is orthogonal but its determinant is not constrained, so it
# may include a reflection. Distances within the pane are unchanged.
#
# Inputs:
#   data/centroids_gemma-2-9b-30lines.npz    from line_count.py
#   widgets/decomposition-panel.js
# Outputs:
#   data/gemma-2-9b-linechar-decomposition-30lines.json    projections and fractions
#   figures/joint-line-char-decomposition-gemma-2-9b-30lines.html
#                                                          standalone figure, widget and
#                                                          data inlined
#
# Usage (from the repo root): uv run joint_centroids/fig_line_count_decomposition.py
# CPU only. Loads the 2.55 GB centroid array into memory; about 2 minutes.

import base64
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from tqdm import tqdm

STEM = "gemma-2-9b"
LINES_PER_DOC = 30
HIGHLIGHT_LAYER = [11, 14]
INITIAL_LAYER = 11
HERE = Path(__file__).resolve().parent

d = np.load(HERE / "data" / f"centroids_{STEM}-{LINES_PER_DOC}lines.npz")
centroids = d["centroids"]                 # (n_layers, n_cells, d_model)
cc, cl, n = d["cell_counts"], d["cell_lines"], d["cell_n"].astype(np.float64)
n_layers = centroids.shape[0]
counts, lines = np.unique(cc), np.unique(cl)
ci = np.searchsorted(counts, cc)           # cell -> row of mu_c
li = np.searchsorted(lines, cl)            # cell -> row of mu_l


def quantize(proj, evr):
    # uint16 per PC, base64 (decoded in decomposition-panel.js)
    lo = np.round(proj.min(axis=0), 3)
    hi = np.round(proj.max(axis=0), 3)
    q = np.clip(np.round((proj - lo) / np.maximum(hi - lo, 1e-6) * 65535), 0, 65535).astype("<u2")
    return {"lo": lo.tolist(), "hi": hi.tolist(), "b64": base64.b64encode(q.tobytes()).decode(),
            "evr": [round(v, 4) for v in evr]}


out = {"count": [], "line": [], "sum": [], "joint": []}
r2s = []
prev = {}
for l in tqdm(range(n_layers), desc="marginals + PCA per layer"):
    mu = centroids[l].astype(np.float64)
    weighted = n[:, None] * mu
    mu_c = np.zeros((len(counts), mu.shape[1]))
    mu_l = np.zeros((len(lines), mu.shape[1]))
    np.add.at(mu_c, ci, weighted)
    np.add.at(mu_l, li, weighted)
    mu_c /= np.bincount(ci, weights=n)[:, None]
    mu_l /= np.bincount(li, weights=n)[:, None]
    g = weighted.sum(axis=0) / n.sum()
    additive = mu_c[ci] + mu_l[li] - g
    r2s.append(1 - ((mu - additive) ** 2).sum() / ((mu - mu.mean(axis=0)) ** 2).sum())

    projs = {}
    for key, X in (("count", mu_c), ("line", mu_l), ("sum", additive), ("joint", mu)):
        pca = PCA(n_components=3, svd_solver="randomized", random_state=0)
        proj = pca.fit_transform(X)
        if key in prev:
            proj *= np.where((proj * prev[key]).sum(axis=0) < 0, -1.0, 1.0)
        prev[key] = proj
        projs[key] = (proj, pca.explained_variance_ratio_.tolist())
    # view the sum from the joint pane's direction
    R, _ = orthogonal_procrustes(projs["sum"][0], projs["joint"][0])
    projs["sum"] = (projs["sum"][0] @ R, projs["sum"][1])
    for key, (proj, evr) in projs.items():
        out[key].append(quantize(proj, evr))

print("sum vs joint R² by layer: " + "  ".join(f"L{l}:{r:.3f}" for l, r in enumerate(r2s)))

data = {
    "model": str(d["hf_name"]),
    "highlight": HIGHLIGHT_LAYER,
    "initial": INITIAL_LAYER,
    "count_range": [int(counts[0]), int(counts[-1])],
    "line_range": [int(lines[0]), int(lines[-1])],
    "r2": [round(float(r), 4) for r in r2s],
    # per pane: the (count, line) of each point (null = not a grouping variable)
    "panes": [
        {"key": "count", "c": counts.tolist(), "l": None, "layers": out["count"]},
        {"key": "line", "c": None, "l": lines.tolist(), "layers": out["line"]},
        {"key": "sum", "c": cc.tolist(), "l": cl.tolist(), "layers": out["sum"]},
        {"key": "joint", "c": cc.tolist(), "l": cl.tolist(), "layers": out["joint"]},
    ],
}
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / f"{STEM}-linechar-decomposition-{LINES_PER_DOC}lines.json").write_text(data_json)

panel_js = (HERE / "widgets" / "decomposition-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
fig_name = f"joint-line-char-decomposition-{STEM}-{LINES_PER_DOC}lines.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:900px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"{fig_name}: {len(data_json) / 1e6:.1f} MB of inlined data")
