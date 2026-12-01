# Token-weighted variance-explained-by-grouping statistic, per layer, with two nulls.
#
# For each residual stream and each half-sample of passages (N_HALVES random halves of
# the passage groups → error bars), restricted to cells with 0 ≤ k − c < 40 that clear
# CELL_FLOOR tokens in every half:
#
#   * project the token-weighted, weighted-centered cell means onto their top
#     BASIS_RANK principal directions (observed values and nulls share the basis);
#   * for each grouping (count c, width k, chars remaining k − c, sanity k + c) compute
#     the share of total cell-mean variance explained by the grouping
#     (between-group / total, token-weighted);
#   * permutation null: NULL_PCT percentile of N_NULL size-matched label permutations;
#   * count-preserving null: NULL_PCT percentile of N_NULL draws replacing each cell's
#     vector by another width's cell at the SAME character count (count structure is
#     preserved exactly; weights stay with the cell).
#
# Writes tracing_steering/data/cache/<model>-cells/results_cells.npz (+ .json summary).
#
# Usage (from the repo root):  uv run tracing_steering/variance_by_grouping.py --model gemma --gpu 0

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from config import (BASIS_RANK, CELL_FLOOR, CELL_WIDTHS, GROUPINGS, MODELS,  # noqa: E402
                    N_GROUPS, N_HALVES, N_NULL, NULL_PCT, R_MAX, SEED, cells_cache_dir)

CHUNK = 200      # null draws per GPU chunk


def grouping_labels(k_arr, c_arr):
    vals = {"count": c_arr, "width": k_arr, "rem": k_arr - c_arr, "sanity": k_arr + c_arr}
    out = {}
    for name, v in vals.items():
        _, lab = np.unique(v, return_inverse=True)
        out[name] = lab
    return out


def frac_observed(P, w, lab, n_g):
    """Share of total variance explained by the grouping (P is weighted-centered)."""
    import torch
    S = torch.zeros((n_g, P.shape[1]), dtype=P.dtype, device=P.device)
    W = torch.zeros(n_g, dtype=P.dtype, device=P.device)
    S.index_add_(0, lab, w[:, None] * P)
    W.index_add_(0, lab, w)
    gm = S / W[:, None].clamp_min(1e-12)
    between = (W * (gm ** 2).sum(1)).sum()
    total = (w * (P ** 2).sum(1)).sum()
    return float(between / total)


def frac_draws(P_draws, w_draws, Ow, w_total):
    """Fractions for a chunk of null draws.

    P_draws (B, C, r): cell vectors per draw; w_draws (B, C): weights per draw;
    Ow (n_g, C): one-hot labels.  Recomputes the weighted mean and total per draw
    (exact for both null types).
    """
    import torch
    WP = w_draws[:, :, None] * P_draws                      # (B, C, r)
    Sg = torch.einsum("gc,bcr->bgr", Ow, WP)                # group weighted sums
    Wg = torch.einsum("gc,bc->bg", Ow, w_draws)             # group weights
    mbar = WP.sum(1) / w_total                              # (B, r)
    gm = Sg / Wg[:, :, None].clamp_min(1e-12)
    between = (Wg * ((gm - mbar[:, None, :]) ** 2).sum(-1)).sum(1)
    total = (w_draws[:, :, None] * ((P_draws - mbar[:, None, :]) ** 2)).sum((1, 2))
    return (between / total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch

    cdir = cells_cache_dir(args.model + (f"-{args.tag}" if args.tag else ""))
    meta = json.load(open(cdir / "meta.json"))
    L, n_cells, d = meta["n_layers"], meta["n_cells"], meta["d"]
    S_streams = L + 1
    counts = np.load(cdir / "counts.npy")                   # (G, C_all)
    sums = np.load(cdir / "sums.npy", mmap_mode="r")        # (S, G*C_all, d)

    k_all = np.concatenate([np.full(K, K) for K in CELL_WIDTHS])
    c_all = np.concatenate([np.arange(1, K + 1) for K in CELL_WIDTHS])

    halves = [np.random.default_rng([SEED, 991, h]).permutation(N_GROUPS)[:N_GROUPS // 2]
              for h in range(N_HALVES)]
    w_halves = np.stack([counts[hg].sum(0) for hg in halves])          # (H, C_all)
    keep = (k_all - c_all < R_MAX) & (w_halves >= CELL_FLOOR).all(0)
    C = int(keep.sum())
    k_arr, c_arr = k_all[keep], c_all[keep]
    labs_np = grouping_labels(k_arr, c_arr)
    n_g = {g: labs_np[g].max() + 1 for g in GROUPINGS}
    print(f"[{args.model}] {C} restricted cells kept "
          f"(of {int((k_all - c_all < R_MAX).sum())}; floor {CELL_FLOOR}/half); "
          f"min {int(w_halves[:, keep].min())} median {int(np.median(w_halves[:, keep]))} "
          f"tokens/cell/half", flush=True)

    # count-preserving swap partners: same c, different k, padded matrix
    partners, plen = np.zeros((C, len(CELL_WIDTHS)), dtype=np.int64), np.zeros(C, np.int64)
    by_c = {}
    for i in range(C):
        by_c.setdefault(c_arr[i], []).append(i)
    for i in range(C):
        ps = [j for j in by_c[c_arr[i]] if k_arr[j] != k_arr[i]] or [i]
        partners[i, :len(ps)], plen[i] = ps, len(ps)

    labs = {g: torch.tensor(labs_np[g], device="cuda") for g in GROUPINGS}
    Ohot = {g: torch.zeros((n_g[g], C), device="cuda")
            .index_put_((labs[g], torch.arange(C, device="cuda")),
                        torch.ones(C, device="cuda")) for g in GROUPINGS}

    obs = np.full((S_streams, len(GROUPINGS), N_HALVES), np.nan)
    perm99 = np.full_like(obs, np.nan)
    cp99 = np.full_like(obs, np.nan)
    t0 = time.time()
    for s in range(S_streams):
        X = torch.from_numpy(np.ascontiguousarray(sums[s])).cuda() \
            .reshape(N_GROUPS, n_cells, d)
        for h, hg in enumerate(halves):
            w_np = w_halves[h, keep].astype(np.float64)
            w = torch.tensor(w_np, device="cuda", dtype=torch.float64)
            M = (X[torch.tensor(hg, device="cuda")].sum(0)[torch.tensor(
                np.flatnonzero(keep), device="cuda")].double() / w[:, None])
            mbar = (w @ M) / w.sum()
            A = torch.sqrt(w)[:, None] * (M - mbar)
            r = min(BASIS_RANK, C - 1)
            V = torch.linalg.svd(A, full_matrices=False).Vh[:r].T       # (d, r)
            P = ((M - mbar) @ V).float()                                # (C, r)
            wf = w.float()
            w_total = wf.sum()
            for gi, g in enumerate(GROUPINGS):
                obs[s, gi, h] = frac_observed(P, wf, labs[g], n_g[g])
                rng = np.random.default_rng([SEED, 5, s, h, gi])
                # permutation null: labels shuffled ⇔ (P, w) rows co-permuted
                fr = []
                for st in range(0, N_NULL, CHUNK):
                    B = min(CHUNK, N_NULL - st)
                    idx = np.argsort(rng.random((B, C)), axis=1)
                    idx_t = torch.tensor(idx, device="cuda")
                    fr.append(frac_draws(P[idx_t], wf[idx_t], Ohot[g], w_total))
                perm99[s, gi, h] = float(np.percentile(
                    torch.cat(fr).cpu().numpy(), NULL_PCT))
                # count-preserving null: vectors swapped within count, weights fixed
                fr = []
                for st in range(0, N_NULL, CHUNK):
                    B = min(CHUNK, N_NULL - st)
                    pick = (rng.random((B, C)) * plen).astype(np.int64)
                    idx = partners[np.arange(C)[None, :], pick]
                    idx_t = torch.tensor(idx, device="cuda")
                    fr.append(frac_draws(P[idx_t], wf.expand(B, C), Ohot[g], w_total))
                cp99[s, gi, h] = float(np.percentile(
                    torch.cat(fr).cpu().numpy(), NULL_PCT))
        del X
        torch.cuda.empty_cache()
        print(f"[{args.model}] stream {s}/{L}  "
              + "  ".join(f"{g}={obs[s, i].mean():.4f}" for i, g in enumerate(GROUPINGS))
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    np.savez(cdir / "results_cells.npz", obs=obs, perm99=perm99, cp99=cp99,
             groupings=np.array(GROUPINGS), n_cells_used=C)
    m = obs[1:].mean(2)                                     # blocks × groupings
    p = perm99[1:].mean(2)
    gi_rem, gi_cnt = GROUPINGS.index("rem"), GROUPINGS.index("count")
    clears = np.flatnonzero(m[:, gi_rem] > p[:, gi_rem])
    crosses = np.flatnonzero(m[:, gi_rem] > m[:, gi_cnt])
    summary = {
        "n_cells_used": C,
        "n_halves": N_HALVES, "n_null": N_NULL,
        "rem_first_clears_perm": int(clears.min()) if len(clears) else None,
        "rem_crosses_count": int(crosses.min()) if len(crosses) else None,
        "rem_peak": {"layer": int(m[:, gi_rem].argmax()),
                     "frac": float(m[:, gi_rem].max())},
        "count_layer0": float(m[0, gi_cnt]),
    }
    json.dump(summary, open(cdir / "results_cells.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print(f"[{args.model}] cells stats done in {time.time() - t0:.0f}s → {cdir}",
          flush=True)


if __name__ == "__main__":
    main()
