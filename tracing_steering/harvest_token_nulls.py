# Pass 2: the exact token-level count-preserving null (the null the paper's text describes), with real
# 99th percentiles, in the full residual space (d = 3584).
#
# For every stream and every half-sample of variance_by_grouping.py, the tokens of the kept cells
# (0 <= k - c < 40, >= 100 tokens per cell in every half) are pooled by character count c.  One null draw
# reassigns each pool's tokens to that pool's cells uniformly at random, keeping every cell's token
# count fixed (the design is untouched; only which tokens sit at which width changes).  From the
# reassigned cell sums: between-group sum of squares for each grouping (count c, width k, remaining
# k - c, sanity k + c), divided by the observed total (so the count grouping reproduces the observed
# value exactly: its pools never change) and by the draw's own total.  1000 draws per (stream, half).
#
# Checks written to the output: observed cell sums against pass 1 (harvest_cells.py).
#
# Streams: 0..42 as in hidden_states (42 is post final RMSNorm) plus "raw" (the pre-norm output of the
# last block, captured with a hook).  Captures 8 streams per forward pass (bf16, lossless for the
# model's bf16 activations).
#
# --pool rem runs the mirror null instead: tokens reassigned among the cells with the same number of
# characters remaining (k - c), cell sizes fixed; for the remaining grouping the threshold then equals the
# observed value.  Output: data/results/token_nulls_rem.npz.
#
# Usage (from the repo root):  uv run tracing_steering/harvest_token_nulls.py --gpu 0 [--pool rem]

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from harvest_probe_activations import token_labels  # noqa: E402
from collect_cells import cell_index_map  # noqa: E402
from config import (CELL_FLOOR, CELL_WIDTHS, DOCS_CELLS_PATH, GROUPINGS, MODELS, N_GROUPS,  # noqa: E402
                    N_HALVES, N_NULL, NULL_PCT, R_MAX, SEED, cells_cache_dir)
from variance_by_grouping import grouping_labels  # noqa: E402

STREAMS_PER_PASS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--streams", default="all", help="'all' or comma list, e.g. 1,13,raw")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pool", default="count", choices=["count", "rem"])
    args = ap.parse_args()

    from harvest_width_count_means import load_model_generic
    import torch

    cfg = MODELS["gemma"]
    cdir = cells_cache_dir("gemma")
    meta = json.load(open(cdir / "meta.json"))
    L, n_cells, d = meta["n_layers"], meta["n_cells"], meta["d"]
    counts = np.load(cdir / "counts.npy")
    sums1 = np.load(cdir / "sums.npy", mmap_mode="r")

    k_all = np.concatenate([np.full(K, K) for K in CELL_WIDTHS])
    c_all = np.concatenate([np.arange(1, K + 1) for K in CELL_WIDTHS])
    halves = [np.random.default_rng([SEED, 991, h]).permutation(N_GROUPS)[:N_GROUPS // 2]
              for h in range(N_HALVES)]
    w_halves = np.stack([counts[hg].sum(0) for hg in halves])
    keep = (k_all - c_all < R_MAX) & (w_halves >= CELL_FLOOR).all(0)
    kidx = np.flatnonzero(keep)
    C = len(kidx)
    kmap = -np.ones(n_cells, dtype=np.int64)
    kmap[kidx] = np.arange(C)
    k_arr, c_arr = k_all[keep], c_all[keep]
    labs = grouping_labels(k_arr, c_arr)
    pool_of_cell = labs[args.pool]
    n_g = {g: labs[g].max() + 1 for g in GROUPINGS}

    # ---- documents -> selected tokens (kept restricted cells), in a fixed global order ----
    docs = [json.loads(l) for l in open(DOCS_CELLS_PATH)]
    n_pass = max(dd["passage"] for dd in docs) + 1
    group_of = np.random.default_rng([SEED, 424242]).permutation(n_pass) % N_GROUPS
    offs, _ = cell_index_map()
    model, tok = load_model_generic(cfg["id"], args.gpu)
    device = "cuda"
    enc_all, sel_tok, sel_cell, doc_group = [], [], [], []
    for dd in docs:
        e = tok(dd["text"], return_offsets_mapping=True)
        ti, cs = token_labels(dd["text"], dd["K"], e["offset_mapping"])
        cell = kmap[offs[dd["K"]] + (cs.astype(np.int64) - 1)]
        m = cell >= 0
        enc_all.append(e["input_ids"])
        sel_tok.append(ti[m])
        sel_cell.append(cell[m])
        doc_group.append(group_of[dd["passage"]])
    n_sel = np.array([len(t) for t in sel_tok])
    start = np.concatenate([[0], np.cumsum(n_sel)])
    N = int(start[-1])
    tok_cell = np.concatenate(sel_cell)
    tok_group = np.concatenate([np.full(n, g) for n, g in zip(n_sel, doc_group)])
    print(f"{len(docs)} docs, {N} tokens in {C} kept cells", flush=True)

    all_streams = list(range(L + 1)) + ["raw"]
    streams = all_streams if args.streams == "all" else \
        [s if s == "raw" else int(s) for s in args.streams.split(",")]

    # per-half canonical layout: tokens sorted by (pool, cell); cells in (pool, cell) order
    layout = []
    for h, hg in enumerate(halves):
        idx = np.flatnonzero(np.isin(tok_group, hg))
        cell = tok_cell[idx]
        order = np.lexsort((cell, pool_of_cell[cell]))
        idx, cell = idx[order], cell[order]
        cell_seq = np.lexsort((np.arange(C), pool_of_cell))          # cells sorted by (pool, cell)
        lengths = np.bincount(cell, minlength=C)[cell_seq]
        assert np.array_equal(lengths, w_halves[h, keep][cell_seq]), "cell sizes differ from pass 1"
        assert np.array_equal(np.repeat(cell_seq, lengths), cell), "layout mismatch"
        crow = np.concatenate([[0], np.cumsum(lengths)])
        onehots = {}
        for g in GROUPINGS:
            O = np.zeros((n_g[g], C))
            O[labs[g][cell_seq], np.arange(C)] = 1
            onehots[g] = torch.tensor(O, device=device)
        layout.append({"idx": torch.tensor(idx, device=device),
                       "pool": torch.tensor(pool_of_cell[cell].astype(np.float64), device=device),
                       "crow": torch.tensor(crow, device=device),
                       "w": torch.tensor(lengths.astype(np.float64), device=device),
                       "cell_seq": cell_seq, "onehots": onehots, "n": len(idx)})

    shape = (len(streams), len(GROUPINGS), N_HALVES)
    res = {k: np.full(shape, np.nan) for k in
           ["obs", "thr_obsnorm", "thr_ownnorm", "mean_obsnorm", "mean_ownnorm", "sd_obsnorm"]}
    check_sum = np.full((len(streams), N_HALVES), np.nan)

    def stats(S, w, onehots, tot_ref):
        """S (C, d) float64 cell sums, w (C,) -> {g: between SS}, total SS."""
        S_tot = S.sum(0)
        grand = (S_tot @ S_tot) / w.sum()
        total = ((S * S).sum(1) / w).sum() - grand
        out = {}
        for g, O in onehots.items():
            Sg = O @ S
            Wg = O @ w
            out[g] = ((Sg * Sg).sum(1) / Wg).sum() - grand
        return out, total

    captured = {}

    def last_block_hook(_module, _inp, output):
        captured["raw"] = output[0] if isinstance(output, tuple) else output

    hook = model.model.layers[L - 1].register_forward_hook(last_block_hook)
    order_docs = sorted(range(len(docs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    for cst in range(0, len(streams), STREAMS_PER_PASS):
        chunk = streams[cst:cst + STREAMS_PER_PASS]
        bufs = {s: torch.empty((N, d), dtype=torch.bfloat16, device=device) for s in chunk}
        for bst in range(0, len(docs), args.batch):
            sel = order_docs[bst:bst + args.batch]
            B = len(sel)
            T = max(len(enc_all[i]) for i in sel)
            ids = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((B, T), dtype=torch.long)
            for b, i in enumerate(sel):
                ids[b, :len(enc_all[i])] = torch.tensor(enc_all[i])
                attn[b, :len(enc_all[i])] = 1
            bb = torch.cat([torch.full((n_sel[i],), b, dtype=torch.long)
                            for b, i in enumerate(sel)]).to(device)
            tt = torch.cat([torch.tensor(sel_tok[i]) for i in sel]).to(device)
            dst = torch.cat([torch.arange(start[i], start[i + 1]) for i in sel]).to(device)
            with torch.no_grad():
                o = model.model(input_ids=ids.to(device), attention_mask=attn.to(device),
                                output_hidden_states=True)
                for s in chunk:
                    hs = captured["raw"] if s == "raw" else o.hidden_states[s]
                    bufs[s][dst] = hs[bb, tt].to(torch.bfloat16)
            captured.pop("raw", None)
            del o
        print(f"captured streams {chunk} ({time.time() - t0:.0f}s)", flush=True)

        for s in chunk:
            si = streams.index(s)
            for h in range(N_HALVES):
                lay = layout[h]
                X = bufs[s][lay["idx"]].float()                       # (n_h, d) canonical order
                w = lay["w"]
                ones = torch.ones(lay["n"], device=device)
                A = torch.sparse_csr_tensor(lay["crow"], torch.arange(lay["n"], device=device),
                                            ones, size=(C, lay["n"]))
                S_obs = torch.sparse.mm(A, X).double()
                if s != "raw":
                    ref = np.asarray(sums1[s], dtype=np.float64).reshape(N_GROUPS, n_cells, d)
                    ref = ref[halves[h]].sum(0)[kidx][lay["cell_seq"]]
                    check_sum[si, h] = float(np.abs(S_obs.cpu().numpy() - ref).max()
                                             / np.abs(ref).max())
                ob, tot_obs = stats(S_obs, w, lay["onehots"], None)
                for gi, g in enumerate(GROUPINGS):
                    res["obs"][si, gi, h] = float(ob[g] / tot_obs)
                gen = torch.Generator(device=device).manual_seed(int(SEED) + 1000 * si + h)
                b_draws = {g: [] for g in GROUPINGS}
                t_draws = []
                for _ in range(args.n_null):
                    key = lay["pool"] + torch.rand(lay["n"], generator=gen, device=device,
                                                   dtype=torch.float64)
                    perm = torch.argsort(key)
                    A = torch.sparse_csr_tensor(lay["crow"], perm, ones, size=(C, lay["n"]))
                    S = torch.sparse.mm(A, X).double()
                    bt, tt_ = stats(S, w, lay["onehots"], None)
                    for g in GROUPINGS:
                        b_draws[g].append(float(bt[g]))
                    t_draws.append(float(tt_))
                t_draws = np.array(t_draws)
                for gi, g in enumerate(GROUPINGS):
                    bd = np.array(b_draws[g])
                    res["thr_obsnorm"][si, gi, h] = np.percentile(bd / float(tot_obs), NULL_PCT)
                    res["thr_ownnorm"][si, gi, h] = np.percentile(bd / t_draws, NULL_PCT)
                    res["mean_obsnorm"][si, gi, h] = (bd / float(tot_obs)).mean()
                    res["mean_ownnorm"][si, gi, h] = (bd / t_draws).mean()
                    res["sd_obsnorm"][si, gi, h] = (bd / float(tot_obs)).std()
                del X
            del bufs[s]
            torch.cuda.empty_cache()
            o_ = res["obs"][si].mean(1)
            th = res["thr_obsnorm"][si].mean(1)
            print(f"stream {s!s:>3}: obs " + " ".join(f"{g}={o_[i]:.3f}" for i, g in
                  enumerate(GROUPINGS)) + " | token-null thr99 " + " ".join(
                  f"{g}={th[i]:.3f}" for i, g in enumerate(GROUPINGS))
                  + f" | sum check {np.nanmax(check_sum[si]):.1e} ({time.time() - t0:.0f}s)",
                  flush=True)
        (HERE / "data" / "results").mkdir(parents=True, exist_ok=True)
        out = HERE / "data" / "results" / ("token_nulls.npz" if args.pool == "count"
                                           else f"token_nulls_{args.pool}.npz")
        np.savez(out, streams=np.array([str(s) for s in streams]), groupings=np.array(GROUPINGS),
                 check_sum=check_sum, n_null=args.n_null, **res)
    hook.remove()
    print(f"done ({time.time() - t0:.0f}s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
