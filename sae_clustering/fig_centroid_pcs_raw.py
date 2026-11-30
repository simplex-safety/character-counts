# Centroid PCs vs raw activations: the blog appendix figure
# figures/centroid-pcs-raw-activations-gemma-2-9b-layer11.html.
#
# A ground-truth version of the community point clouds: instead of PCA on activations
# projected onto the span of the Leiden community's SAE decoder directions, raw
# activations are viewed in the 3D subspace given by PCA on the character count centroids.
#
# All at gemma-2-9b layer 11 (output of block 11 = Gemma Scope layer_11 SAE input):
#   1. centroids by character count 10-150 on the synthetic prose corpus (widths 20-160,
#      20 docs per width, tokens from the third newline on; both document halves of the
#      centroid harvest summed), SVD of the centroids minus their unweighted mean -> PCs 1-3
#   2. raw synthetic-prose activations projected onto those PCs: 6,000 of the 60,000
#      harvested tokens (the harvest kept tokens where any union latent fires, which is
#      99.9% of valid tokens)
#   3. raw Pile activations projected onto those PCs: 6,000 of the harvested tokens where
#      at least one latent of the best-IoU Leiden community has activation > 0
# Everything is centered on the mean of the centroids before projecting. The 6,000 points
# per panel are drawn without replacement with numpy Generator seed 0 (synthetic first).
#
# Inputs (no model run needed; the tokenizer is loaded for token strings in tooltips):
#   prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz
#       (prose_character_count/harvest_centroids.py)
#   sae_clustering/data/raw_{synthetic,pile}.npz and .json    (harvest_raw.py)
#   widgets/centroid-pcs-panel.js
# Outputs:
#   data/centroid-pcs-raw-activations-gemma-2-9b-layer11.json   the figure data
#   figures/centroid-pcs-raw-activations-gemma-2-9b-layer11.html
#
# Usage (run from the repo root):
#   uv run sae_clustering/fig_centroid_pcs_raw.py
#
# CPU only, about two minutes (most of it reading the 434 MB harvest files).

import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
LAYER = 11
N_POINTS = 6000          # per raw panel, as in the 2x2 community point-cloud figure
COUNT_MAX = 160          # color scale 0-160+ (same as the 2x2 figure)
rng = np.random.default_rng(0)

# ── 1. centroids and their PCA ──────────────────────────────────────────────────
z = np.load(HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
assert list(z["count_range"]) == [10, 150] and list(z["widths"]) == [20, 160]
sums = z["sums"][:, LAYER].sum(0)                     # (151, d): both document halves combined
counts = z["counts"].sum(0)                           # (151,)
cc = np.arange(10, 151)
assert (counts[cc] > 0).all()
centroids = sums[cc] / counts[cc, None]               # (141, d)
mu = centroids.mean(0)
U, S, Vt = np.linalg.svd(centroids - mu, full_matrices=False)
pcs = Vt[:3]                                          # (3, d), orthonormal rows
centroid_evr = (S ** 2 / (S ** 2).sum())[:3]
centroid_xyz = (centroids - mu) @ pcs.T
print(f"centroid PCs 1-3 explain {centroid_evr.round(3)} (total {centroid_evr.sum():.3f}) of centroid variance")

# ── 2./3. raw activations, projected onto the centroid PCs ───────────────────────
# token strings for hover tooltips, from the tokenizer's vocabulary (piece -> id)
vocab = AutoTokenizer.from_pretrained("google/gemma-2-9b").get_vocab()
id_to_piece = {i: p.replace("▁", " ").replace("<0x0A>", "\n") for p, i in vocab.items()}

raw = {}
for corpus in ["synthetic", "pile"]:
    r = np.load(HERE / "data" / f"raw_{corpus}.npz")
    meta = json.load(open(HERE / "data" / f"raw_{corpus}.json"))
    assert meta["layer"] == LAYER and list(r["latents"]) == meta["union"]
    if corpus == "pile":
        # keep tokens where a latent of the Leiden community fires
        cols = [meta["union"].index(l) for l in meta["community"]]
        keep = np.nonzero((r["codes"][:, cols] > 0).any(1))[0]
    else:
        # synthetic: the harvest kept tokens where any union latent fires, which is 99.9% of
        # valid tokens (715,786 of 716,342), so this is effectively every token after line 3
        keep = np.arange(len(r["count"]))
    idx = np.sort(rng.choice(keep, size=N_POINTS, replace=False))
    X = r["resid"][idx].astype(np.float32)
    xyz = (X - mu) @ pcs.T
    # share of this sample's own variance that lies in the centroid PC 1-3 subspace
    Xc = X - X.mean(0)
    frac_in_subspace = ((Xc @ pcs.T) ** 2).sum() / (Xc ** 2).sum()
    count = np.where(r["pre_newline"][idx], -1, r["count"][idx])     # -1 = unknown (before first newline)
    raw[corpus] = {"xyz": xyz, "count": count, "token": [id_to_piece.get(int(t), "?") for t in r["token_id"][idx]],
                   "frac": float(frac_in_subspace), "axis_var": ((Xc @ pcs.T) ** 2).sum(0) / (Xc ** 2).sum(),
                   "n_pool": len(keep)}
    print(f"{corpus}: {len(keep):,} eligible tokens, sampled {N_POINTS:,}; "
          f"{100 * frac_in_subspace:.2f}% of raw variance lies in centroid PCs 1-3")

# ── figure data ─────────────────────────────────────────────────────────────────
r3 = lambda A: [[round(float(v), 2) for v in p] for p in A]
panels = [
    {"label": "Centroids, synthetic prose",
     "sub": "character counts 10–150",
     "pos": r3(centroid_xyz), "count": cc.tolist(), "token": None, "size": 2.2, "line": True,
     "axis_pct": (100 * centroid_evr).round(1).tolist(), "n": len(cc)},
    {"label": "Raw activations, synthetic prose",
     "sub": "all tokens after line 3",
     "pos": r3(raw["synthetic"]["xyz"]), "count": raw["synthetic"]["count"].tolist(), "token": raw["synthetic"]["token"],
     "size": 1, "line": False, "axis_pct": (100 * raw["synthetic"]["axis_var"]).round(2).tolist(), "n": N_POINTS},
    {"label": "Raw activations, The Pile",
     "sub": "tokens where a community latent fires",
     "pos": r3(raw["pile"]["xyz"]), "count": raw["pile"]["count"].tolist(), "token": raw["pile"]["token"],
     "size": 1, "line": False, "axis_pct": (100 * raw["pile"]["axis_var"]).round(2).tolist(), "n": N_POINTS},
]
data = {"model": "google/gemma-2-9b", "layer": LAYER, "count_max": COUNT_MAX, "panels": panels}
stem = f"centroid-pcs-raw-activations-gemma-2-9b-layer{LAYER}"
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / f"{stem}.json").write_text(data_json)

panel_js = (HERE / "widgets" / "centroid-pcs-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
FONT = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">'
(HERE / "figures" / f"{stem}.html").write_text(f"""<!doctype html><meta charset="utf-8">
{FONT}
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote data/{stem}.json, figures/{stem}.html")
