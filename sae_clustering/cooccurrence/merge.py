# Merges the per-rank checkpoints written by harvest.py into combined co-activation
# statistics. These are the statistics that sweep.py turns into PMI, NPMI, Jaccard and
# mean-field Ising edge weights (figures/leiden-core-3Medges-1000M-main.png), and whose
# top_docs.npz is read by hex_periodic.
#
# For every (layer, l0) and checkpoint label found under results/<shard-subdir>/rank_*/,
# sums counts across ranks and writes:
#   results/gemma-2-9b_16k/layer_{L:02d}_l0_{X}/ckpt_{label}/
#       cooccurrence_counts.npy    (16384, 16384) uint32, diagonal zeroed
#       latent_firing_counts.npy   (16384,) uint32
#       activation_sums.npy / activation_sumsq.npy   (16384,) float64
#       l0_histogram.npy           (4096,) int64
#       top_docs.npz               doc_ids (16384, 50) int64, doc_ranks (16384, 50) int8,
#                                  fire_counts (16384, 50) int32  (doc id is the index
#                                  into dataset.shard(num_shards, rank=doc_rank))
#       metadata.json
#
# A merge only happens when EVERY rank has the checkpoint (partial merges would
# silently undercount). A checkpoint that already has a metadata.json is skipped.
#
# Inputs: sae_clustering/cooccurrence/results/<shard-subdir>/rank_*/ (harvest.py via
# run_shards.py).
# Outputs: sae_clustering/cooccurrence/results/gemma-2-9b_16k/...
#
# Usage (run from the repo root):
#   uv run sae_clustering/cooccurrence/merge.py
#
# CPU only. The runtime was not logged; per SAE and checkpoint it reads and sums one
# (16384, 16384) uint32 matrix per rank (1 GB each) into an int64 accumulator (2 GB).

import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--shard-subdir", default="shards",
               help="subdirectory of results/ holding the per-rank partials to merge")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
root = HERE / "results"
shard_root = root / args.shard_subdir
out_root = root / "gemma-2-9b_16k"

rank_dirs = sorted(shard_root.glob("rank_*"))
assert rank_dirs, f"no rank dirs under {shard_root}"
print(f"{len(rank_dirs)} ranks: {[d.name for d in rank_dirs]}")

sae_dirs = sorted(d.name for d in rank_dirs[0].glob("layer_*_l0_*"))
for sae_dir in sae_dirs:
    labels = sorted(d.name for d in (rank_dirs[0] / sae_dir).glob("ckpt_*"))
    for label in labels:
        ckpts = [r / sae_dir / label for r in rank_dirs]
        missing = [c for c in ckpts if not (c / "meta.json").exists()]
        if missing:
            print(f"SKIP {sae_dir}/{label}: missing in {[c.parts[-3] for c in missing]}")
            continue

        out_dir = out_root / sae_dir / label
        if (out_dir / "metadata.json").exists():
            print(f"skip {sae_dir}/{label}: already merged")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)

        cooc = np.zeros((16384, 16384), dtype=np.int64)
        firing = np.zeros(16384, dtype=np.int64)
        act_sum = np.zeros(16384, dtype=np.float64)
        act_sumsq = np.zeros(16384, dtype=np.float64)
        l0_hist = np.zeros(4096, dtype=np.int64)
        top_ids, top_vals, top_ranks = [], [], []
        n_tokens, n_docs, metas = 0, 0, []
        for rank, c in enumerate(ckpts):
            cooc += np.load(c / "cooccurrence_counts.npy")
            firing += np.load(c / "latent_firing_counts.npy")
            act_sum += np.load(c / "activation_sums.npy")
            act_sumsq += np.load(c / "activation_sumsq.npy")
            l0_hist += np.load(c / "l0_histogram.npy")
            td = np.load(c / "top_docs.npz")
            top_ids.append(td["doc_ids"].astype(np.int64))
            top_vals.append(td["fire_counts"].astype(np.int32))
            top_ranks.append(np.full_like(td["fire_counts"], rank, dtype=np.int8))
            meta = json.loads((c / "meta.json").read_text())
            n_tokens += meta["n_valid_tokens"]
            n_docs += meta["n_docs_processed"]
            metas.append(meta)

        assert cooc.max() < 2**32 and firing.max() < 2**32

        # merge top docs: concat the per-rank top-k lists, re-take top-k per latent
        k = top_vals[0].shape[1]
        vals = np.concatenate(top_vals, axis=1)     # (16384, k * n_ranks)
        ids = np.concatenate(top_ids, axis=1)
        ranks = np.concatenate(top_ranks, axis=1)
        order = np.argsort(-vals, axis=1)[:, :k]
        rows = np.arange(16384)[:, None]
        merged_vals, merged_ids, merged_ranks = vals[rows, order], ids[rows, order], ranks[rows, order]

        np.save(out_dir / "cooccurrence_counts.npy", cooc.astype(np.uint32))
        np.save(out_dir / "latent_firing_counts.npy", firing.astype(np.uint32))
        np.save(out_dir / "activation_sums.npy", act_sum)
        np.save(out_dir / "activation_sumsq.npy", act_sumsq)
        np.save(out_dir / "l0_histogram.npy", l0_hist)
        np.savez(out_dir / "top_docs.npz", doc_ids=merged_ids, doc_ranks=merged_ranks,
                 fire_counts=merged_vals)

        meta0 = metas[0]
        with open(out_dir / "metadata.json", "w") as f:
            json.dump({
                "model": meta0["model"], "sae_release": meta0["sae_release"],
                "sae_id": meta0["sae_id"],
                "num_tokens": n_tokens, "n_docs_processed": n_docs,
                "n_latents": 16384,
                "num_shards": meta0["num_shards"], "seq_len": meta0["seq_len"],
                "dataset": meta0["dataset"], "dataset_split": meta0["dataset_split"],
                "dataset_revision": meta0["dataset_revision"],
                "cooccurrence": meta0["cooccurrence"],
                "doc_id": "top_docs doc_ids index into dataset.shard(num_shards, rank=doc_ranks) "
                          "streaming order at the pinned revision; fire_counts==0 slots are unused",
                "per_rank_tokens": [m["n_valid_tokens"] for m in metas],
            }, f, indent=2)
        print(f"merged {sae_dir}/{label}: {n_tokens:,} tokens")

print("done")
