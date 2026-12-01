# Accumulate per-(k, c) cell sums of the residual stream, split by passage group.
#
# Per model, writes tracing_steering/data/cache/<model>-cells/
#     sums.npy     fp32 (S, N_GROUPS * n_cells, d)   S = n_layers + 1 streams
#                  (float64 accumulation on GPU, cast on save)
#     counts.npy   int64 (N_GROUPS, n_cells) tokens per cell per passage group
#     meta.json    shapes / cell grid
#
# Cells are (width k, count c) with c = 1..k over the CELL_WIDTHS grid.  Sums over
# disjoint passage groups add, so cell means for any half-sample of passages are exact.
# Token labels are those of harvest_probe_activations.py (line ≥ 2, no newline in token, c ≤ k).
# harvest_cells.py, which imports cell_index_map from here, is the version the figure used.
#
# Usage (from the repo root):  uv run tracing_steering/collect_cells.py --model gemma --gpu 0
#         [--limit 200 --tag smoke]

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from harvest_probe_activations import token_labels  # noqa: E402
from config import (CELL_WIDTHS, DOCS_CELLS_PATH, MODELS, N_GROUPS, SEED,  # noqa: E402
                    cells_cache_dir)


def cell_index_map():
    """(k, c) → cell id over the CELL_WIDTHS grid; returns (offsets dict, n_cells)."""
    offs, tot = {}, 0
    for K in CELL_WIDTHS:
        offs[K] = tot
        tot += K
    return offs, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    from harvest_width_count_means import load_model_generic
    import torch

    cfg = MODELS[args.model]
    out = cells_cache_dir(args.model + (f"-{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(l) for l in open(DOCS_CELLS_PATH)]
    if args.limit:
        docs = docs[:args.limit]
    n_docs = len(docs)
    offs, n_cells = cell_index_map()

    # passage → group (seeded permutation, near-uniform sizes)
    n_pass = max(d["passage"] for d in docs) + 1
    rng = np.random.default_rng([SEED, 424242])
    group_of = rng.permutation(n_pass) % N_GROUPS

    model, tok = load_model_generic(cfg["id"], args.gpu)
    device = "cuda"
    L = cfg["n_layers"]
    d = model.config.hidden_size
    S = L + 1

    # ── tokenize + label (CPU) ──
    enc_all, flat_all = [], []
    counts = np.zeros((N_GROUPS, n_cells), dtype=np.int64)
    for doc in docs:
        e = tok(doc["text"], return_offsets_mapping=True)
        ti, cs = token_labels(doc["text"], doc["K"], e["offset_mapping"])
        g = group_of[doc["passage"]]
        cid = offs[doc["K"]] + (cs.astype(np.int64) - 1)
        np.add.at(counts[g], cid, 1)
        enc_all.append(e["input_ids"])
        flat_all.append((ti, g * n_cells + cid))
    n_tok = int(sum(len(t) for t, _ in flat_all))
    print(f"[{args.model}] {n_docs} docs → {n_tok} labeled tokens, "
          f"{n_cells} cells × {N_GROUPS} groups", flush=True)

    acc = torch.zeros((S, N_GROUPS * n_cells, d), dtype=torch.float64, device=device)
    order = sorted(range(n_docs), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    for bst in range(0, n_docs, args.batch):
        sel = order[bst:bst + args.batch]
        B = len(sel)
        T = max(len(enc_all[i]) for i in sel)
        ids = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((B, T), dtype=torch.long)
        for b, i in enumerate(sel):
            ids[b, :len(enc_all[i])] = torch.tensor(enc_all[i])
            attn[b, :len(enc_all[i])] = 1
        bb = torch.cat([torch.full((len(flat_all[i][0]),), b, dtype=torch.long)
                        for b, i in enumerate(sel)]).to(device)
        tt = torch.cat([torch.tensor(flat_all[i][0]) for i in sel]).to(device)
        fi = torch.cat([torch.tensor(flat_all[i][1]) for i in sel]).to(device)
        with torch.no_grad():
            # base transformer only — the LM head's full-vocab logits are unused and
            # cost several GB at long sequence lengths
            o = model.model(input_ids=ids.to(device), attention_mask=attn.to(device),
                            output_hidden_states=True)
            for s in range(S):
                acc[s].index_add_(0, fi, o.hidden_states[s][bb, tt].double())
        del o
        if (bst // args.batch) % 40 == 0:
            print(f"[{args.model}] {bst + B}/{n_docs}  ({time.time() - t0:.0f}s)",
                  flush=True)

    sums = np.lib.format.open_memmap(out / "sums.npy", mode="w+", dtype=np.float32,
                                     shape=(S, N_GROUPS * n_cells, d))
    for s in range(S):
        sums[s] = acc[s].float().cpu().numpy()
    sums.flush()
    np.save(out / "counts.npy", counts)
    json.dump({"n_cells": n_cells, "d": d, "n_layers": L, "model_id": cfg["id"],
               "n_docs": n_docs, "n_tokens": n_tok, "widths": CELL_WIDTHS,
               "n_groups": N_GROUPS},
              open(out / "meta.json", "w"), indent=1)
    print(f"[{args.model}] done in {time.time() - t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
