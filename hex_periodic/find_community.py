# Find the Leiden community of Gemma Scope SAE latents (gemma-2-9b, layer 11, 16k, L0 118)
# whose members fire periodically in character count on hex strings.
#
# Steps, as implemented:
#   1. Graph. From the co-activation counts of the 1B-token Pile harvest, build mean-field
#      Ising couplings: keep latents that fire on at least --ising-min-fire tokens, form
#      C = 4 (p_ij - p_i p_j) with p_ii = p_i, add --ising-ridge x mean(diag C) to the diagonal,
#      J = -inv(C), edge weight |J|. Keep the --edge-budget (3,000,000) largest weights
#      (threshold at the K-th largest value, ties kept).
#   2. Partition. Leiden (RBConfigurationVertexPartition, weighted, n_iterations=-1) at
#      --resolution and --seed. The whole partition is saved, not one community.
#   3. Hex periodicity score per latent, from the hex tiling harvest (p(fire | count), counts
#      10-80, all 16,384 latents): the fraction of the mean-removed tuning curve's variance
#      explained by a least-squares fit of period-8 and period-4 sinusoids, set to zero for
#      latents whose peak p(fire | count) is below --min-peak-p. A latent is "periodic" if its
#      score is at least --periodic-threshold.
#   4. Communities with at least --min-size members are ranked by the number of periodic
#      members, then by mean score. The top one is the hex periodic community.
# As a check, the script also reports the overlap of every community with the prose
# character-count community (the best-IoU record of the Leiden sweep in sae_clustering).
#
# Blog numbers and figures this produces:
#   - defaults (resolution 116.6, seed 2): the top community (Leiden id 224) has 14 latents.
#     harvest_top_docs.py and fig_maxact_docs.py (the max-activating documents figure) use it.
#   - "this community has 14 latents at a Leiden resolution of 116": the same 14 latents come
#     out at the sweep grid value, --resolution 116.59144011798317 --out-tag _res116p59.
#   - "at a resolution of 200, this new community splits into 4":
#     --resolution 199.52623149688787 --out-tag "" (the 14 latents fall into 4 communities).
#
# Inputs:
#   ../sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/
#       {cooccurrence_counts.npy, latent_firing_counts.npy, metadata.json}
#       (sae_clustering/cooccurrence/{run_shards,harvest,merge}.py)
#   ../sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json
#       (sae_clustering/sweep.py: the mean-field Ising Leiden sweep; only its best-IoU record is used)
#   data/hex_tiling/layer11_width_16k_l0_118/{harvest.npz, gemma-2-9b-tiling.json}  (hex_tiling.py)
# Outputs (data/community/):
#   leiden_partition<tag>.npz   membership (16384,) and the run configuration
#   communities<tag>.json       ranked communities with per-latent hex scores
#
# Usage (from the repo root):
#   uv run hex_periodic/find_community.py
# CPU only. Inverts a 16,384 x 16,384 matrix and runs Leiden once (single-threaded, most of
# the time): 15 to 30 minutes and about 13 GB of RAM.

import argparse
import json
from collections import Counter
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--layer", type=int, default=11)
p.add_argument("--l0", type=int, default=118)
p.add_argument("--ckpt", default="1000M")
p.add_argument("--edge-budget", type=int, default=3_000_000)
p.add_argument("--resolution", type=float, default=116.6)
p.add_argument("--seed", type=int, default=2)
p.add_argument("--sweep", default="sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json",
               help="Leiden sweep JSON, relative to the repo root; its best-IoU record is the prose count community")
p.add_argument("--ising-min-fire", type=int, default=100)
p.add_argument("--ising-ridge", type=float, default=1e-4)
p.add_argument("--periods", type=float, nargs="+", default=[8, 4])
p.add_argument("--min-peak-p", type=float, default=0.1)
p.add_argument("--periodic-threshold", type=float, default=0.2,
               help="a latent counts as periodic if its score is >= this")
p.add_argument("--min-size", type=int, default=3)
p.add_argument("--skip-leiden", action="store_true", help="reuse data/community/leiden_partition<tag>.npz")
p.add_argument("--out-tag", default="_res117", help="suffix on the output filenames (change it with --resolution or --seed)")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
repo = HERE.parent
hex_dir = HERE / "data" / "hex_tiling" / f"layer{args.layer}_width_16k_l0_{args.l0}"
out_dir = HERE / "data" / "community"
out_dir.mkdir(parents=True, exist_ok=True)

# ── The prose count community: best-IoU record of the sweep (ties -> smaller community) ──
sweep = json.load(open(repo / args.sweep))
recs = [r for r in sweep["records"] if r["edge_budget"] == args.edge_budget]
best = max(recs, key=lambda r: (r["max_iou"], -r["best_size"]))
resolution = args.resolution
seed = args.seed
count_community = set(best["best_community"])
print(f"ising {args.ckpt}, {args.edge_budget:,} edges, Leiden res {resolution:.4g}, seed {seed} "
      f"(sweep max IoU {best['max_iou']:.3f}, {best['best_size']} latents)")

if args.skip_leiden:
    membership = np.load(out_dir / f"leiden_partition{args.out_tag}.npz")["membership"]
else:
    # ── Mean-field Ising |J| graph ──────────────────────────────────────────────────
    ckpt_dir = (repo / "sae_clustering" / "cooccurrence" / "results" / "gemma-2-9b_16k"
                / f"layer_{args.layer:02d}_l0_{args.l0}" / f"ckpt_{args.ckpt}")
    n_tokens = json.load(open(ckpt_dir / "metadata.json"))["num_tokens"]
    cooc = np.load(ckpt_dir / "cooccurrence_counts.npy").astype(np.float64)
    fire = np.load(ckpt_dir / "latent_firing_counts.npy").astype(np.float64)
    n_latents = len(fire)
    alive = fire >= args.ising_min_fire
    p_i = fire / n_tokens
    pij = cooc / n_tokens
    np.fill_diagonal(pij, p_i)
    C = 4.0 * (pij[np.ix_(alive, alive)] - np.outer(p_i[alive], p_i[alive]))
    C[np.diag_indices_from(C)] += args.ising_ridge * np.mean(np.diag(C))
    J = -np.linalg.inv(C)
    sim = np.zeros((n_latents, n_latents))
    sim[np.ix_(alive, alive)] = np.abs(J)
    del cooc, C, J
    np.fill_diagonal(sim, 0.0)

    iu_r, iu_c = np.triu_indices(n_latents, 1)
    vals = sim[iu_r, iu_c]
    thresh = float(np.partition(vals, -args.edge_budget)[-args.edge_budget])
    keep = vals >= thresh
    G = ig.Graph(n_latents, list(zip(iu_r[keep].tolist(), iu_c[keep].tolist())))
    G.es["weight"] = vals[keep].tolist()
    print(f"graph: {G.ecount():,} edges (threshold {thresh:.6g}; sweep recorded "
          f"{sweep['config']['budget_thresholds'][str(args.edge_budget)]:.6g})")

    part = leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                    resolution_parameter=resolution, n_iterations=-1, seed=seed)
    membership = np.array(part.membership)
    np.savez(out_dir / f"leiden_partition{args.out_tag}.npz", membership=membership, resolution=resolution, seed=seed,
             edge_budget=args.edge_budget, threshold=thresh, ckpt=args.ckpt, layer=args.layer, l0=args.l0)

n_latents = len(membership)
communities = [np.nonzero(membership == k)[0] for k in range(membership.max() + 1)]
print(f"{len(communities)} communities (the sweep's best record has {best['n_communities']})")

# The community of this partition closest to the prose count community
ious = [len(set(c) & count_community) / len(set(c) | count_community) for c in communities]
k_count = int(np.argmax(ious))
print(f"count community: IoU {ious[k_count]:.3f} vs the sweep's best community "
      f"(size {len(communities[k_count])})")

# ── Hex periodicity score per latent, from the cached exact-width hex harvest ─────
z = np.load(hex_dir / "harvest.npz")
lo, hi = (int(v) for v in z["count_range"])
counts = z["counts"][lo:hi + 1]
c = np.arange(lo, hi + 1)
p_fire = z["fire_sums"][lo:hi + 1] / counts[:, None]            # (C, 16384) p(fire | count) on hex
peak = p_fire.max(0)
pc = p_fire - p_fire.mean(0)
X = np.concatenate([np.stack([np.cos(2 * np.pi * c / T), np.sin(2 * np.pi * c / T)], 1) for T in args.periods], 1)
fit = X @ np.linalg.lstsq(X, pc, rcond=None)[0]
score = (fit ** 2).sum(0) / np.maximum((pc ** 2).sum(0), 1e-12)
score[peak < args.min_peak_p] = 0.0
periodic = score >= args.periodic_threshold
print(f"{periodic.sum()} latents with periodic score >= {args.periodic_threshold} "
      f"(periods {args.periods}, peak p >= {args.min_peak_p})")

hex_set = set(l["id"] for l in json.load(open(hex_dir / "gemma-2-9b-tiling.json"))["latents"])

ranked = []
for k, members in enumerate(communities):
    if len(members) < args.min_size:
        continue
    ranked.append({
        "community": int(k), "size": int(len(members)),
        "n_periodic": int(periodic[members].sum()),
        "mean_score": float(score[members].mean()),
        "n_fire_hex": int((peak[members] >= args.min_peak_p).sum()),
        "hex_tiling_overlap": int(len(set(members.tolist()) & hex_set)),
        "count_community_overlap": int(len(set(members.tolist()) & count_community)),
        "members": [int(l) for l in members[np.argsort(-score[members])]],
        "scores": [round(float(score[l]), 4) for l in members[np.argsort(-score[members])]],
        "peak_p": [round(float(peak[l]), 4) for l in members[np.argsort(-score[members])]],
    })
for r in ranked:
    r["hex_tiling_iou"] = round(r["hex_tiling_overlap"] / len(set(r["members"]) | hex_set), 4)
ranked.sort(key=lambda r: (-r["n_periodic"], -r["mean_score"]))

# Alternative ranking: overlap with the hex tiling set selected by hex_tiling.py
print(f"\ncommunities by overlap with the {len(hex_set)}-latent hex tiling set:")
print(f"{'comm':>5} {'size':>4} {'hexTile':>7} {'IoU':>6} {'nper':>4} {'mean':>6} {'countC':>6}  members (score-sorted)")
for r in sorted(ranked, key=lambda r: (-r["hex_tiling_overlap"], -r["hex_tiling_iou"]))[:12]:
    print(f"{r['community']:5d} {r['size']:4d} {r['hex_tiling_overlap']:7d} {r['hex_tiling_iou']:6.3f} {r['n_periodic']:4d} "
          f"{r['mean_score']:6.3f} {r['count_community_overlap']:6d}  {r['members'][:24]}{'...' if r['size'] > 24 else ''}")
in_hex = sorted(hex_set)
print("\nhex tiling latents by community:")
for k, n in Counter(int(membership[l]) for l in in_hex).most_common():
    print(f"  community {k:5d} (size {len(communities[k]):4d}): {n:2d} hex-tiling latents {sorted(l for l in in_hex if membership[l] == k)}")

print(f"\ntop communities by number of periodic members (then mean score):")
print(f"{'comm':>5} {'size':>4} {'nper':>4} {'mean':>6} {'nhex':>4} {'hexTile':>7} {'countC':>6}  members (score-sorted)")
for r in ranked[:15]:
    print(f"{r['community']:5d} {r['size']:4d} {r['n_periodic']:4d} {r['mean_score']:6.3f} {r['n_fire_hex']:4d} "
          f"{r['hex_tiling_overlap']:7d} {r['count_community_overlap']:6d}  {r['members'][:24]}{'...' if r['size'] > 24 else ''}")

# where do the highest-scoring individual latents live?
print("\ntop-30 periodic latents and their community:")
for l in np.argsort(-score)[:30]:
    print(f"  latent {l:5d}  score {score[l]:.3f}  peak {peak[l]:.2f}  community {membership[l]}  (size {len(communities[membership[l]])})")

json.dump({
    "config": {"layer": args.layer, "l0": args.l0, "ckpt": args.ckpt, "edge_budget": args.edge_budget,
               "resolution": resolution, "seed": seed, "periods": args.periods, "min_peak_p": args.min_peak_p,
               "periodic_threshold": args.periodic_threshold, "sweep": args.sweep,
               "score": "fraction of mean-removed hex p(fire|count) variance (counts %d-%d) explained by sinusoids at the given periods" % (lo, hi)},
    "count_community": {"community": k_count, "members": sorted(int(l) for l in communities[k_count])},
    "communities": ranked,
}, open(out_dir / f"communities{args.out_tag}.json", "w"), indent=1)
print(f"\nsaved {out_dir / f'communities{args.out_tag}.json'}")
