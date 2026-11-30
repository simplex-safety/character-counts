# Point clouds of raw gemma-2-9b layer-11 activations for ONE set of SAE latents (default:
# the best-IoU Leiden community), following the visualization pipeline of Bhalla et al.
# 2026 as closely as their paper + released code allow:
#
#   tokens     those where at least one atom of the set fires, with their support-size
#              conventions: an atom counts only if it fires on >= --min-fire tokens, and an
#              activation counts only if it is >= the --pct-th percentile of that atom's
#              nonzero activations (drops ReLU tails)
#   centering  activations are centered before projection; two variants are kept:
#              "selected" = mean of the selected tokens (what their code does with the set
#              it is handed) and "background" = mean over every valid token of the corpus
#   subspace   span of the set's decoder rows: U, s, Vt = svd(D_S), basis = Vt[s > 1e-8]
#              (uncentered; find_support_greedy in their subspace_capture.py)
#   panels     PCA(X)            raw activations, their "ground truth" panel
#              PCA(P_D X)        coordinates X_c @ basis.T, then PCA — their headline view
#              PCA(Z_S D_S)      partial code reconstruction (Engels et al.), for contrast
#              centroid basis    our per-character-count centroid PCs applied to X_c
#   checks     PCA spectrum of the codes Z_S on the selected tokens (their "sharp spectral
#              gap" validation of a community), spectrum of the projected coordinates,
#              singular values of D_S, and least-squares coefficients on the atoms vs the
#              SAE's own codes (how much encoder thresholding changes the picture)
#
# Produces data/gemma-2-9b-bhalla-projection-community.json, from which
# fig_pointclouds_2x2.py takes the "projection" and "reconstruction" panels with the
# "selected" centering for the blog's 2x2 community point-cloud figure. The quoted
# share of variance inside the decoder span (span_variance_fraction, 1.6% on The Pile)
# and the numbers of selected tokens are in the JSON and printed. PCA is fit on all
# selected tokens; --n-plot of them (numpy Generator seed 0) are written out.
#
# The raw-activation PCA (PCA(n_components=20) on 3584 features) uses sklearn's
# randomized solver with no fixed seed, so the "groundtruth" coordinates change by a few
# thousandths between runs. The "projection" and "reconstruction" panels are the same in
# every run.
#
# Inputs:
#   data/raw_{pile,synthetic}.npz, data/sae_subset.npz      (harvest_raw.py, which stores
#       the union of the manual and community sets, so either set can be chosen here)
#   data/gemma-2-9b-tiling-sets.json                         (tiling_sets.py)
#   sae_tiling/data/<ref-run>/harvest.npz                    centroid basis (sae_tiling/tiling.py)
#   prose_character_count/data/gemma-2-9b-double-c10to150-w160.json   PC sign alignment
#       (prose_character_count/centroids_by_layer.py)
# Output: data/gemma-2-9b-bhalla-projection-<set>.json
#
# Usage (run from the repo root):
#   uv run sae_clustering/project_community.py
#
# CPU only, 1 to 8 minutes.

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--set", choices=["community", "manual", "union"], default="community")
p.add_argument("--min-fire", type=int, default=30, help="atom must fire on >= this many harvested tokens")
p.add_argument("--pct-th", type=float, default=10.0, help="per-atom percentile of nonzero activations below which a firing is ignored")
p.add_argument("--n-plot", type=int, default=6000)
p.add_argument("--ref-run", default="width_16k_l0_118_c10to150w160")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b")

sub = np.load(HERE / "data" / "sae_subset.npz")
union = sub["latents"].tolist()
W_union, b_dec = sub["W_dec"].astype(np.float64), sub["b_dec"].astype(np.float64)
tiling = json.load(open(HERE / "data" / "gemma-2-9b-tiling-sets.json"))
sets = {"manual": tiling["sets"]["manual"], "community": tiling["sets"]["community"], "union": union}
S = sorted(sets[args.set])
cols = [union.index(l) for l in S]
D_S = W_union[cols]                                             # (|S|, d_model) decoder rows
latent_color = {L["id"]: L["color"] for L in tiling["latents"]}
latent_set = {L["id"]: L["set"] for L in tiling["latents"]}
latent_pref = {L["id"]: L["preferred"] for L in tiling["latents"]}

# span(D_S): orthonormal basis from the uncentered SVD of the decoder rows
_, sv, Vt = np.linalg.svd(D_S, full_matrices=False)
basis = Vt[sv > 1e-8]                                           # (r, d_model)
print(f"set {args.set}: {len(S)} atoms, span rank {len(basis)}, decoder-row singular values "
      f"{np.round(sv[:5], 3).tolist()} ... {np.round(sv[-3:], 3).tolist()}")

# our centroid basis (synthetic per-count means, counts 10-150), sign-aligned to the centroids-by-layer figure
cache = np.load(HERE.parent / "sae_tiling" / "data" / args.ref_run / "harvest.npz")
lo, hi = (int(v) for v in cache["count_range"])
cc = [c for c in range(lo, hi + 1) if cache["counts"][c] > 0]
mean_resid = cache["resid_sums"][cc] / cache["counts"][cc, None]
cent_pca = PCA(n_components=6).fit(mean_resid)
cent_proj = cent_pca.transform(mean_resid)
sl = json.loads((HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-double-c10to150-w160.json").read_text())
sl_proj = dict(zip(sl["counts"], sl["layers"][tiling["layer"]]["proj"]))
shared = [i for i, c in enumerate(cc) if c in sl_proj]
flip = np.where((cent_proj[shared] * np.array([sl_proj[cc[i]] for i in shared])).sum(axis=0) < 0, -1.0, 1.0)
cent_pca.components_ *= flip[:, None]

PANELS = ["groundtruth", "projection", "reconstruction", "centroid"]
out = {"model": tiling["model"], "layer": tiling["layer"], "sae": tiling["sae"], "set_name": args.set, "set": S,
       "min_fire": args.min_fire, "pct_th": args.pct_th, "decoder_singular_values": np.round(sv, 4).tolist(),
       "latent_color": {str(k): v for k, v in latent_color.items()}, "latent_set": {str(k): v for k, v in latent_set.items()},
       "latent_pref": {str(k): v for k, v in latent_pref.items()}, "panels": PANELS, "corpora": {}}

for corpus in ["pile", "synthetic"]:
    d = np.load(HERE / "data" / f"raw_{corpus}.npz")
    assert d["latents"].tolist() == union
    X_all = d["resid"].astype(np.float64)
    Z_all = d["codes"][:, cols].astype(np.float64)              # (N, |S|) codes of the set's atoms
    bg_mean = d["bg_mean"].astype(np.float64)

    # ---- token selection with their support conventions ----
    n_fire = (Z_all > 0).sum(axis=0)
    alive = n_fire >= args.min_fire
    th = np.array([np.percentile(Z_all[Z_all[:, j] > 0, j], args.pct_th) if alive[j] else np.inf for j in range(len(S))])
    keep = (Z_all >= th[None, :]).any(axis=1)
    X, Z = X_all[keep], Z_all[keep]
    print(f"{corpus}: {len(S) - alive.sum()} atoms below min-fire; {keep.sum()}/{len(keep)} harvested tokens kept "
          f"(any atom >= its {args.pct_th:.0f}th-percentile activation)")
    top = np.array(S)[Z.argmax(axis=1)]
    plot_idx = np.sort(rng.choice(len(X), size=min(args.n_plot, len(X)), replace=False))

    # ---- spectra that do not depend on centering choice ----
    codes_evr = PCA().fit(Z).explained_variance_ratio_                            # their spectral-gap check
    recon = Z @ D_S                                                               # Engels-style partial reconstruction
    recon_pca = PCA(n_components=4).fit(recon)

    # least-squares coefficients on the atoms vs the SAE's codes (thresholding cost)
    C = (X - b_dec) @ np.linalg.pinv(D_S)                                         # (n, |S|) unconstrained coefficients
    per_atom_r = np.array([np.corrcoef(Z[:, j], C[:, j])[0, 1] if Z[:, j].std() > 0 else np.nan for j in range(len(S))])
    ls_stats = {"median_corr_codes_vs_ls": float(np.nanmedian(per_atom_r)),
                "frac_ls_negative_where_code_zero": float((C[Z == 0] < 0).mean()),
                "rel_err_codes_vs_ls": float(np.linalg.norm(Z - C) / np.linalg.norm(C))}
    print(f"   codes spectrum (top 5 evr) {np.round(codes_evr[:5], 3).tolist()}; codes vs least-squares coeffs: "
          f"median per-atom corr {ls_stats['median_corr_codes_vs_ls']:.2f}, rel err {ls_stats['rel_err_codes_vs_ls']:.2f}")

    entry = {"n_harvested": int(len(keep)), "n_selected": int(keep.sum()), "n_plot": int(len(plot_idx)),
             "count": d["count"][keep][plot_idx].tolist(), "pre_newline": d["pre_newline"][keep][plot_idx].astype(int).tolist(),
             "width": d["width"][keep][plot_idx].tolist(), "top": top[plot_idx].tolist(),
             "token": [tokenizer.decode([int(t)]) for t in d["token_id"][keep][plot_idx]],
             "codes_evr": np.round(codes_evr, 4).tolist(), "ls_vs_codes": ls_stats, "centering": {}}

    for centering in ["selected", "background"]:
        mu = X.mean(axis=0) if centering == "selected" else bg_mean
        Xc = X - mu
        A = Xc @ basis.T                                                          # (n, r) coordinates in span(D_S)
        proj_pca = PCA().fit(A)
        raw_pca = PCA(n_components=20).fit(Xc)
        coords = {"groundtruth": raw_pca.transform(Xc)[plot_idx, :4],
                  "projection": proj_pca.transform(A)[plot_idx, :4],
                  "reconstruction": recon_pca.transform(recon)[plot_idx, :4],
                  "centroid": (Xc @ cent_pca.components_.T)[plot_idx, :4]}
        evr = {"groundtruth": raw_pca.explained_variance_ratio_[:4],
               "projection": proj_pca.explained_variance_ratio_[:4],
               "reconstruction": recon_pca.explained_variance_ratio_[:4],
               "centroid": (Xc @ cent_pca.components_.T).var(axis=0)[:4] / Xc.var(axis=0).sum()}
        print(f"   [{centering:10s}] projection evr {np.round(proj_pca.explained_variance_ratio_[:4], 3).tolist()}  "
              f"raw evr {np.round(raw_pca.explained_variance_ratio_[:4], 3).tolist()}  "
              f"span(D_S) holds {A.var(axis=0).sum() / Xc.var(axis=0).sum():.3f} of selected-token variance")
        entry["centering"][centering] = {
            "coords": {k: np.round(v, 3).tolist() for k, v in coords.items()},
            "evr": {k: np.round(v, 4).tolist() for k, v in evr.items()},
            "projection_spectrum": np.round(proj_pca.explained_variance_ratio_, 4).tolist(),
            "raw_spectrum": np.round(raw_pca.explained_variance_ratio_, 4).tolist(),
            "span_variance_fraction": float(A.var(axis=0).sum() / Xc.var(axis=0).sum()),
        }
    out["corpora"][corpus] = entry

data_json = json.dumps(out, separators=(",", ":"))
(HERE / "data" / f"gemma-2-9b-bhalla-projection-{args.set}.json").write_text(data_json)
print(f"wrote data/gemma-2-9b-bhalla-projection-{args.set}.json")
