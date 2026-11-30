# Per-count statistics for the UNION of two sets of SAE latents of gemma-2-9b layer 11 /
# width 16k / average_l0_118:
#   manual     the reference set of latents that tile the character count manifold
#              (three-criteria conjunction, sae_tiling/data/<ref-run>/gemma-2-9b-tiling.json)
#   community  the best-IoU community from a sweep.py result file: the record with the
#              highest max_iou, ties broken toward the smaller community
# Every latent in the union gets a tuning curve p(latent fires | character count), a
# decoder direction in the centroid PC basis, and a membership label (both / manual /
# community). Reconstruction centroids are computed for the manual, community and union
# sets.
#
# Produces data/gemma-2-9b-tiling-sets.json, the data of the blog figure of tuning curves
# by membership (fig_tuning_columns.py) and the source of the latent sets for
# project_community.py. The quoted community size (21 latents, 17 of them in the
# reference set) is printed.
#
# Reuses the cached per-count harvest of the reference tiling run (harvest.npz: firing
# counts, latent-activation sums and residual sums per character count), so no GPU
# forward pass is needed; the SAE loads on CPU for decoder directions and
# reconstructions. The per-count statistics, PCA, sign alignment and JSON layout follow
# sae_tiling/tiling.py, with one extra field per latent ("set") and proj_recon as a dict
# keyed by set.
#
# Inputs:
#   sae_tiling/data/<ref-run>/gemma-2-9b-tiling.json, harvest.npz      (sae_tiling/tiling.py)
#   sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json   (sweep.py)
#   prose_character_count/data/gemma-2-9b-double-c10to150-w160.json    PC sign alignment
#       (prose_character_count/centroids_by_layer.py)
# Output: sae_clustering/data/gemma-2-9b-tiling-sets.json
#
# Usage (run from the repo root):
#   uv run sae_clustering/tiling_sets.py
#
# CPU only, about a minute (the SAE weights are loaded on CPU).

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from sklearn.decomposition import PCA

p = argparse.ArgumentParser()
p.add_argument("--layer", type=int, default=11)
p.add_argument("--l0", type=int, default=118)
p.add_argument("--ref-run", default="width_16k_l0_118_c10to150w160")
p.add_argument("--sweep", default="sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json",
               help="sweep.py result file, relative to the repo root")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
HF_NAME = "google/gemma-2-9b"
SAE_ID = f"layer_{args.layer}/width_16k/average_l0_{args.l0}"
stem = HF_NAME.split("/")[-1]
torch.set_grad_enabled(False)

ref_dir = HERE.parent / "sae_tiling" / "data" / args.ref_run
tiling = json.load(open(ref_dir / f"{stem}-tiling.json"))
assert tiling["sae"] == SAE_ID
manual = sorted(l["id"] for l in tiling["latents"])
sweep = json.load(open(HERE.parent / args.sweep))
assert sorted(sweep["config"]["reference_latents"]) == manual
best = max(sweep["records"], key=lambda r: (r["max_iou"], -r["best_size"]))
community = sorted(best["best_community"])
union = sorted(set(manual) | set(community))
sets = {"manual": manual, "community": community, "union": union}
membership = {l: ("both" if l in manual and l in community else "manual" if l in manual else "community") for l in union}
print(f"manual {len(manual)}, community {len(community)} (IoU {best['max_iou']:.3f}), union {len(union)}: "
      f"both {sum(v == 'both' for v in membership.values())}, manual-only {sum(v == 'manual' for v in membership.values())}, "
      f"community-only {sum(v == 'community' for v in membership.values())}")

cache = np.load(ref_dir / "harvest.npz")
fire_sums, latent_sums, resid_sums, counts = cache["fire_sums"], cache["latent_sums"], cache["resid_sums"], cache["counts"]
MIN_COUNT, MAX_COUNT = (int(v) for v in cache["count_range"])

from sae_lens import SAE
sae = SAE.from_pretrained("gemma-scope-9b-pt-res", SAE_ID, device="cpu")
sae.eval()

# ---- per-count statistics (identical to sae_tiling/tiling.py) ----
char_counts = [c for c in range(MIN_COUNT, MAX_COUNT + 1) if counts[c] > 0]
fires = fire_sums[char_counts]
n_c = counts[char_counts][:, None].astype(np.float64)
p_active = fires / n_c
latent_frequency = fires.sum(axis=0) / counts.sum()
joint = np.stack([n_c - fires, fires], axis=2) / n_c.sum()
p_c = joint.sum(axis=2)[:, :, None]
p_f = joint.sum(axis=0)[None, :, :]
mi = np.where(joint > 0, joint * np.log2(joint / (p_c * p_f + 1e-30) + 1e-30), 0).sum(axis=(0, 2))
h_f = -np.where(p_f > 0, p_f * np.log2(p_f + 1e-30), 0).sum(axis=2)[0]
nmi = mi / np.maximum(h_f, 1e-10)

mean_resid = resid_sums[char_counts] / counts[char_counts, None]
pca = PCA(n_components=6).fit(mean_resid)
proj = pca.transform(mean_resid)
align_ref = HERE.parent / "prose_character_count" / "data" / f"{stem}-double-c10to150-w160.json"
if align_ref.exists():
    sl = json.loads(align_ref.read_text())
    sl_proj = dict(zip(sl["counts"], sl["layers"][args.layer]["proj"]))
    shared = [i for i, c in enumerate(char_counts) if c in sl_proj]
    ref = np.array([sl_proj[char_counts[i]] for i in shared])
    flip = np.where((proj[shared] * ref).sum(axis=0) < 0, -1.0, 1.0)
    proj *= flip
    pca.components_ *= flip[:, None]
    print(f"aligned PC signs to the centroids-by-layer figure, layer {args.layer}: flips {flip.astype(int).tolist()}")

W = sae.W_dec.detach().float().numpy()
W_unit = W / np.linalg.norm(W, axis=1, keepdims=True)
pc_projection = np.linalg.norm(W_unit @ pca.components_.T, axis=1)

# order the union by preferred count so the rainbow runs along the spiral
p_sel = p_active[:, union]
p_norm = p_sel / np.maximum(p_sel.sum(axis=0, keepdims=True), 1e-12)
preferred = (np.array(char_counts)[:, None] * p_norm).sum(axis=0)
order = np.argsort(preferred)
indices = [union[i] for i in order]
preferred = preferred[order]
for l, pref in zip(indices, preferred):
    print(f"latent {l:5d}  {membership[l]:9s}  preferred={pref:6.1f}  NMI={nmi[l]:.4f}  freq={latent_frequency[l]:.4f}  PC1-6proj={pc_projection[l]:.4f}")

hsv = colormaps["hsv"]
colors = [[int(255 * v) for v in hsv(0.9 * i / max(len(indices) - 1, 1))[:3]] for i in range(len(indices))]
b_dec_pca = pca.transform(sae.b_dec.detach().float().numpy()[None, :])[0, :3]
decoder_dirs = [W[l] @ pca.components_[:3].T for l in indices]

# reconstruction centroids for each set: decode the mean latent vector with all
# other latents ablated (affine decode, so this equals the mean per-token reconstruction)
latent_mean = latent_sums[char_counts] / counts[char_counts, None]
proj_recon = {}
for name, S in sets.items():
    f_masked = np.zeros_like(latent_mean)
    f_masked[:, S] = latent_mean[:, S]
    recon = sae.decode(torch.tensor(f_masked, dtype=torch.float32)).numpy()
    proj_recon[name] = [[round(float(v), 3) for v in row] for row in pca.transform(recon)[:, :3].tolist()]

data = {
    "model": HF_NAME, "layer": args.layer, "sae": SAE_ID,
    "sets": {"manual": manual, "community": community},
    "community_source": {"sweep": args.sweep, "metric": sweep["config"]["metric"], "algo": sweep["config"]["community_algo"],
                         "max_iou": best["max_iou"], "edge_budget": best["edge_budget"],
                         "resolution": best["resolution"], "seed": best["seed"]},
    "recon_default": "community",
    "char_counts": char_counts,
    "proj": [[round(v, 3) for v in row[:3]] for row in proj.tolist()],
    "proj_recon": proj_recon,
    "evr": [round(v, 4) for v in pca.explained_variance_ratio_[:3].tolist()],
    "b_dec": [round(float(v), 3) for v in b_dec_pca],
    "latents": [{
        "id": int(l), "set": membership[l], "color": colors[i],
        "p": [round(float(v), 4) for v in p_active[:, l]],
        "dir": [round(float(v), 4) for v in decoder_dirs[i]],
        "nmi": round(float(nmi[l]), 4), "freq": round(float(latent_frequency[l]), 5),
        "pc_proj": round(float(pc_projection[l]), 4), "preferred": round(float(preferred[i]), 1),
    } for i, l in enumerate(indices)],
}
json_name = f"{stem}-tiling-sets.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote data/{json_name}")
