# Permutation null (labels shuffled over all kept cells, cell vector and weight moving together) in the
# full residual space, per stream and half, via the weighted Gram matrix of the centred cell means:
# a label shuffle leaves the total unchanged, and the between-group sum of squares of a grouping is
# sum_g (w_g^T G w_g) / W_g with w_g the weights of the cells labelled g.  Same halves, kept cells and
# 1000 draws as the permutation null of variance_by_grouping.py (computed there in a rank-384 basis).
#
# Usage (from the repo root):  uv run tracing_steering/permutation_null.py --gpu 0

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from config import (CELL_FLOOR, CELL_WIDTHS, GROUPINGS, N_GROUPS, N_HALVES, N_NULL,  # noqa: E402
                    NULL_PCT, R_MAX, SEED, cells_cache_dir)
from variance_by_grouping import grouping_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    cdir = cells_cache_dir("gemma")
    meta = json.load(open(cdir / "meta.json"))
    L, n_cells, d = meta["n_layers"], meta["n_cells"], meta["d"]
    counts = np.load(cdir / "counts.npy")
    sums = np.load(cdir / "sums.npy", mmap_mode="r")
    sums_raw = np.load(cdir / "sums_rawlast.npy", mmap_mode="r")
    k_all = np.concatenate([np.full(K, K) for K in CELL_WIDTHS])
    c_all = np.concatenate([np.arange(1, K + 1) for K in CELL_WIDTHS])
    halves = [np.random.default_rng([SEED, 991, h]).permutation(N_GROUPS)[:N_GROUPS // 2]
              for h in range(N_HALVES)]
    w_halves = np.stack([counts[hg].sum(0) for hg in halves])
    keep = (k_all - c_all < R_MAX) & (w_halves >= CELL_FLOOR).all(0)
    kidx = np.flatnonzero(keep)
    C = len(kidx)
    labs = grouping_labels(k_all[keep], c_all[keep])
    n_g = {g: labs[g].max() + 1 for g in GROUPINGS}

    streams = list(range(L + 1)) + ["raw"]
    obs = np.full((len(streams), len(GROUPINGS), N_HALVES), np.nan)
    thr = np.full_like(obs, np.nan)
    for si, s in enumerate(streams):
        X = np.asarray(sums_raw if s == "raw" else sums[s], dtype=np.float64) \
            .reshape(N_GROUPS, n_cells, d)
        for h, hg in enumerate(halves):
            w = w_halves[h, keep].astype(np.float64)
            M = X[hg].sum(0)[kidx] / w[:, None]
            mbar = (w @ M) / w.sum()
            P = torch.tensor(M - mbar, device="cuda")
            G = P @ P.T                                               # (C, C)
            wt = torch.tensor(w, device="cuda")
            total = float((wt * torch.diagonal(G)).sum())
            rng = np.random.default_rng([SEED, 5, si, h])
            for gi, g in enumerate(GROUPINGS):
                lab = labs[g]

                def between(lab_draws):                               # (B, C) int labels
                    B = lab_draws.shape[0]
                    Z = torch.zeros((B, n_g[g], C), device="cuda", dtype=torch.float64)
                    Z.scatter_(1, torch.tensor(lab_draws, device="cuda")[:, None, :],
                               wt.expand(B, 1, C).clone())
                    Wg = Z.sum(2)
                    q = ((Z @ G) * Z).sum(2)                         # (B, n_g)
                    return (q / Wg.clamp_min(1e-12)).sum(1)
                obs[si, gi, h] = float(between(lab[None])[0]) / total
                draws = []
                for st in range(0, N_NULL, 100):
                    idx = np.argsort(rng.random((100, C)), axis=1)
                    draws.append(between(lab[idx]).cpu().numpy())
                thr[si, gi, h] = np.percentile(np.concatenate(draws) / total, NULL_PCT)
        print(f"stream {s!s:>3}: obs " + " ".join(f"{g}={obs[si, i].mean():.3f}" for i, g in
              enumerate(GROUPINGS)) + " | perm99 " + " ".join(
              f"{g}={thr[si, i].mean():.3f}" for i, g in enumerate(GROUPINGS)), flush=True)
    (HERE / "data" / "results").mkdir(parents=True, exist_ok=True)
    np.savez(HERE / "data" / "results" / "perm_null_full.npz", obs=obs, thr=thr,
             streams=np.array([str(s) for s in streams]), groupings=np.array(GROUPINGS))
    print("wrote", HERE / "data" / "results" / "perm_null_full.npz")


if __name__ == "__main__":
    main()
