# Community-detection resolution sweep on a graph of SAE latents, scored against the
# reference set of 20 latents that tile the character count manifold.
#
# Produces the data behind figures/leiden-core-3Medges-1000M-main.png (one run per edge
# weight), the appendix numbers at a 100k edge budget and for the pseudolikelihood
# couplings, the Louvain comparison (--algo louvain), and the community used by
# tiling_sets.py, harvest_raw.py and the point-cloud figures (the best record of the
# default run, --metric ising).
#
# For gemma-2-9b layer 11 / width 16k / average_l0_118, builds a dense latent-latent
# weight matrix (16384 x 16384, zero diagonal, nonnegative) using --metric:
#   npmi     log(p_ij/(p_i p_j)) / -log(p_ij), zero unless c_ij >= --min-cooc, negative
#            values set to zero
#   pmi      log(p_ij/(p_i p_j)), zero unless c_ij >= --min-cooc, negative values set to
#            zero
#   jaccard  c_ij / (f_i + f_j - c_ij), zero unless c_ij >= --min-cooc
#   ising    |J| from mean-field inverse Ising: s_i = 2*fires_i - 1, C = cov(s)
#            = 4 (p_ij - p_i p_j) with p_ii = p_i, restricted to latents with at least
#            --ising-min-fire firings, ridge of --ising-ridge * mean(diag C) added to
#            the diagonal, J = -C^-1. A pairwise-counts substitute for the estimator of
#            Bhalla et al. 2026 ("Do SAEs capture concept manifolds?", arXiv:2604.28119).
#   plm      |J| from that paper's released estimator (per-latent L1 pseudolikelihood),
#            precomputed by plm_ising.py; pass the J file via --plm-j (--ckpt ignored)
#   cosine   cosine similarity of unit-normalized SAE decoder rows, negative values set
#            to zero (--ckpt ignored)
# Here c_ij and f_i are the co-firing and firing counts of the co-activation harvest,
# p_ij = c_ij / N and p_i = f_i / N with N the number of harvested tokens.
#
# Graphs are parameterized by EDGE BUDGET (keep the top-K weighted pairs: threshold at
# the K-th largest upper-triangle value and keep every pair >= it) rather than a raw
# threshold, so graphs are comparable across weights; the implied threshold per budget
# is recorded. For each (budget, resolution, seed) it runs community detection and
# records the max intersection-over-union between any community and the reference set.
#   leiden   leidenalg.find_partition(G, RBConfigurationVertexPartition, weights,
#            resolution_parameter, n_iterations=-1, seed) on an igraph graph
#   louvain  networkx.community.louvain_communities(G, weight, resolution, seed)
# Resolutions: --res-points values log-spaced from --res-min to --res-max (default 121
# values from 1 to 1e4). Seeds: --seeds (default 0 1 2).
#
# Inputs:
#   sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_<ckpt>/
#       (cooccurrence/run_shards.py + merge.py; not needed for cosine and plm)
#   sae_tiling/data/<ref-run>/gemma-2-9b-tiling.json   reference set (sae_tiling/tiling.py)
#   sae_clustering/data/plm/J_*.npz and .json          (plm_ising.py; --metric plm only)
# Output: sae_clustering/data/sweeps/sweep_{metric}_{ckpt}{out-tag}[_leiden].json, where
# {ckpt} is "decoder" for cosine and "fit{N}_alpha{a}" for plm.
#
# Usage (run from the repo root):
#   uv run sae_clustering/sweep.py                    # mean-field Ising, Leiden
#   uv run sae_clustering/sweep.py --metric npmi      # also: pmi, jaccard, cosine
#   uv run sae_clustering/sweep.py --metric plm \
#       --plm-j sae_clustering/data/plm/J_layer11_l0118_fit500k_alpha0.01.npz
#   uv run sae_clustering/sweep.py --algo louvain --edge-budgets 3000000 1000000 300000 100000
#
# CPU only (the cosine weight loads the SAE on CPU). With 48 workers, the 363 Leiden runs
# at the 3M budget took 1,948-3,886 s wall per co-activation or cosine weight (about 51
# CPU-hours for mean-field Ising) and 101-199 s at the 100k budget.

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--metric", default="ising",
               choices=["npmi", "pmi", "jaccard", "ising", "plm", "cosine"])
p.add_argument("--plm-j", default=None,
               help="path to a J_*.npz from plm_ising.py (required for --metric plm)")
p.add_argument("--ckpt", default="1000M", help="checkpoint label: 1M, 10M, 100M, 1000M")
p.add_argument("--layer", type=int, default=11)
p.add_argument("--l0", type=int, default=118)
p.add_argument("--ref-run", default="width_16k_l0_118_c10to150w160",
               help="subdir of sae_tiling/data holding the reference gemma-2-9b-tiling.json")
p.add_argument("--out-tag", default="_c10to150w160ref",
               help="suffix on the results filename, to keep sweeps against different "
                    "references separate")
p.add_argument("--edge-budgets", type=int, nargs="+",
               default=[3_000_000, 100_000],
               help="graph variants: keep the top-K weighted latent pairs")
p.add_argument("--min-cooc", type=int, default=10, help="floor for npmi/pmi/jaccard")
p.add_argument("--ising-min-fire", type=int, default=100,
               help="restrict Ising inversion to latents with >= this many firings")
p.add_argument("--ising-ridge", type=float, default=1e-4,
               help="ridge on the covariance, as a fraction of mean diagonal")
p.add_argument("--algo", choices=["louvain", "leiden"], default="leiden",
               help="community detection: leidenalg Leiden (default) or networkx Louvain "
                    "(RBConfiguration = same resolution-modularity objective). Leiden "
                    "results get a _leiden suffix on the output filename.")
p.add_argument("--res-min", type=float, default=1.0)
p.add_argument("--res-max", type=float, default=1e4)
p.add_argument("--res-points", type=int, default=121, help="log-spaced resolutions")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--workers", type=int, default=48)
args = p.parse_args()

HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "sweeps"
out_dir.mkdir(parents=True, exist_ok=True)

# Reference tiling latents (three-criteria conjunction set, layer 11 / 16k / l0 118)
tiling = json.load(open(HERE.parent / "sae_tiling" / "data" / args.ref_run / "gemma-2-9b-tiling.json"))
assert tiling["sae"] == f"layer_{args.layer}/width_16k/average_l0_{args.l0}"
REF = frozenset(l["id"] for l in tiling["latents"])
print(f"{len(REF)} reference tiling latents: {sorted(REF)}")

# ── Similarity matrix (dense, 16384 x 16384, zero diagonal, nonnegative) ────────

if args.metric == "cosine":
    from sae_lens import SAE
    sae = SAE.from_pretrained("gemma-scope-9b-pt-res",
                              f"layer_{args.layer}/width_16k/average_l0_{args.l0}")
    W = sae.W_dec.detach().float().numpy()
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    sim = np.clip(W @ W.T, 0.0, None).astype(np.float64)
    n_latents = sim.shape[0]
    ckpt_label, n_tokens, source = "decoder", None, "decoder weights (checkpoint-free)"
elif args.metric == "plm":
    # |J| from the L1 pseudolikelihood estimator, precomputed by plm_ising.py. Already
    # restricted to active latents; L1 makes it sparse.
    from scipy.sparse import load_npz
    assert args.plm_j, "--metric plm requires --plm-j"
    stats = json.load(open(Path(args.plm_j).with_suffix(".json")))
    sim = np.abs(load_npz(args.plm_j).toarray()).astype(np.float64)
    n_latents = sim.shape[0]
    n_tokens = stats["fit_tokens"]
    ckpt_label = Path(args.plm_j).stem.split(f"_l0{args.l0}_", 1)[-1]
    source = os.path.relpath(args.plm_j, HERE.parent)
    print(f"plm: {n_tokens:,} fit tokens, {int((sim > 0).sum()) // 2:,} nonzero pairs")
else:
    ckpt_dir = HERE / "cooccurrence" / "results" / "gemma-2-9b_16k" / \
        f"layer_{args.layer:02d}_l0_{args.l0}" / f"ckpt_{args.ckpt}"
    meta = json.load(open(ckpt_dir / "metadata.json"))
    n_tokens = meta["num_tokens"]
    cooc = np.load(ckpt_dir / "cooccurrence_counts.npy").astype(np.float64)
    fire = np.load(ckpt_dir / "latent_firing_counts.npy").astype(np.float64)
    n_latents = len(fire)
    ckpt_label, source = args.ckpt, str(ckpt_dir.relative_to(HERE.parent))
    print(f"{ckpt_dir.name}: {n_tokens:,} tokens")

    if args.metric in ("npmi", "pmi"):
        p_i = fire / n_tokens
        p_ij = cooc / n_tokens
        p_prod = np.outer(p_i, p_i)
        valid = (cooc >= args.min_cooc) & (p_ij > 0) & (p_prod > 0)
        sim = np.zeros_like(p_ij)
        sim[valid] = np.log(p_ij[valid] / p_prod[valid])
        if args.metric == "npmi":
            denom = -np.log(np.clip(p_ij, 1e-30, None))
            m = valid & (denom > 0)
            sim[m] = sim[m] / denom[m]
            sim[~m] = 0.0
        np.clip(sim, 0.0, None, out=sim)
    elif args.metric == "jaccard":
        union = fire[:, None] + fire[None, :] - cooc
        sim = np.where(cooc >= args.min_cooc, cooc / np.clip(union, 1, None), 0.0)
    elif args.metric == "ising":
        # mean-field inverse Ising on s = 2*fires - 1: C = cov(s) = 4*(p_ij - p_i p_j),
        # J = -C^-1 off-diagonal; edge strength |J|. Restricted to alive latents.
        alive = fire >= args.ising_min_fire
        print(f"ising: {alive.sum()} / {n_latents} latents with >= {args.ising_min_fire} firings")
        p_i = fire / n_tokens
        pij = cooc / n_tokens
        np.fill_diagonal(pij, p_i)  # diagonal was zeroed on save; p_ii = p_i
        C = 4.0 * (pij[np.ix_(alive, alive)] - np.outer(p_i[alive], p_i[alive]))
        C[np.diag_indices_from(C)] += args.ising_ridge * np.mean(np.diag(C))
        J = -np.linalg.inv(C)
        sim = np.zeros((n_latents, n_latents))
        sim[np.ix_(alive, alive)] = np.abs(J)
    del cooc

np.fill_diagonal(sim, 0.0)

# ── Edge budgets -> implied thresholds ──────────────────────────────────────────

iu_r, iu_c = np.triu_indices(n_latents, 1)
vals = sim[iu_r, iu_c]
n_pos = int((vals > 0).sum())
budgets = []
for k in args.edge_budgets:
    if n_pos < k:
        print(f"budget {k:,}: only {n_pos:,} positive pairs available, using all")
        budgets.append((k, 0.0))
    else:
        budgets.append((k, float(np.partition(vals, -k)[-k])))

resolutions = np.logspace(np.log10(args.res_min), np.log10(args.res_max), args.res_points)

# ── Community-detection sweep, one graph per budget ─────────────────────────────

G = None  # set per budget; shared with fork()ed workers copy-on-write

def one_run(job):
    resolution, seed = job
    t0 = time.time()
    if args.algo == "leiden":
        import leidenalg
        part = leidenalg.find_partition(
            G, leidenalg.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=resolution, n_iterations=-1, seed=seed)
        comms = [frozenset(m) for m in part]
    else:
        comms = nx.community.louvain_communities(G, weight="weight",
                                                 resolution=resolution, seed=seed)
    best_iou, best = 0.0, frozenset()
    for c in comms:
        iou = len(c & REF) / len(c | REF)
        if iou > best_iou:
            best_iou, best = iou, c
    return {
        "resolution": resolution, "seed": seed,
        "max_iou": best_iou,
        "best_size": len(best),
        "best_intersection": len(best & REF),
        "best_community": sorted(best),
        "n_communities": len(comms),
        "seconds": time.time() - t0,
    }

records = []
for budget, thresh in budgets:
    keep = vals >= thresh if thresh > 0 else vals > 0
    if args.algo == "leiden":
        import igraph as ig
        G = ig.Graph(n_latents, list(zip(iu_r[keep].tolist(), iu_c[keep].tolist())))
        G.es["weight"] = vals[keep].tolist()
        n_edges = G.ecount()
        ref_edges = sum(1 for a in REF for b in REF
                        if a < b and G.get_eid(a, b, error=False) >= 0)
    else:
        G = nx.Graph()
        G.add_nodes_from(range(n_latents))
        G.add_weighted_edges_from(zip(iu_r[keep].tolist(), iu_c[keep].tolist(), vals[keep].tolist()))
        n_edges = G.number_of_edges()
        ref_edges = sum(1 for a in REF for b in REF if a < b and G.has_edge(a, b))
    print(f"budget {budget:,} (threshold {thresh:.6g}): {n_edges:,} edges "
          f"({ref_edges}/{len(REF)*(len(REF)-1)//2} within reference set)", flush=True)

    jobs = [(r, s) for r in resolutions for s in args.seeds]
    t0 = time.time()
    with Pool(args.workers) as pool:
        for rec in pool.imap_unordered(one_run, jobs):
            rec["edge_budget"] = budget
            rec["threshold"] = thresh
            records.append(rec)
    print(f"  {len(jobs)} runs in {time.time()-t0:.0f}s", flush=True)

out = {
    "config": {
        "metric": args.metric, "ckpt": ckpt_label,
        "layer": args.layer, "l0": args.l0,
        "n_tokens": n_tokens, "min_cooc": args.min_cooc,
        "ising_min_fire": args.ising_min_fire, "ising_ridge": args.ising_ridge,
        "plm_j": args.plm_j,
        "edge_budgets": args.edge_budgets,
        "budget_thresholds": {str(k): t for k, t in budgets},
        "resolutions": resolutions.tolist(), "seeds": args.seeds,
        "reference_latents": sorted(REF), "source": source,
        "community_algo": ("leidenalg RBConfigurationVertexPartition, weighted"
                           if args.algo == "leiden"
                           else f"networkx {nx.__version__} louvain_communities, weighted"),
    },
    "records": records,
}
algo_suffix = "_leiden" if args.algo == "leiden" else ""
out_path = out_dir / f"sweep_{args.metric}_{ckpt_label}{args.out_tag}{algo_suffix}.json"
with open(out_path, "w") as f:
    json.dump(out, f)
print(f"saved {len(records)} records to {out_path}")
