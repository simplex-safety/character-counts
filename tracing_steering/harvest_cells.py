# Pass 1: per-(width k, count c) cell sums of Gemma-2-9B's residual stream, split by passage group.
#
# A copy of collect_cells.py (Marmik Chaudhari's pass 1) with the same documents, labels, passage
# groups, accumulation and output layout (so variance_by_grouping.py runs unchanged on the output), plus
# two additions:
#
#   sumsq.npy        float64 (S, N_GROUPS * n_cells)  sum of squared norms ||x||^2 of the tokens in
#                    each cell, per stream: gives the within-cell (token-level) variance, i.e. how
#                    noisy each cell mean is.
#   sums_rawlast.npy float32 (N_GROUPS * n_cells, d)  cell sums of the RAW output of the last decoder
#                    block.  In this transformers version hidden_states[-1] is overwritten with the
#                    output of the final RMSNorm (utils/output_capturing.py, tie_last_hidden_states),
#                    so stream S-1 of sums.npy is post-norm; this file holds the pre-norm residual.
#   sumsq_rawlast.npy float64 (N_GROUPS * n_cells,)
#
# Outputs go to tracing_steering/data/cache/gemma-cells/ (config.cells_cache_dir).
#
# Usage (from the repo root):  uv run tracing_steering/harvest_cells.py --gpu 0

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
from config import DOCS_CELLS_PATH, MODELS, N_GROUPS, SEED, cells_cache_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma", choices=list(MODELS))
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

    # passage -> group: identical to Marmik's (seeded permutation, near-uniform sizes)
    n_pass = max(d["passage"] for d in docs) + 1
    rng = np.random.default_rng([SEED, 424242])
    group_of = rng.permutation(n_pass) % N_GROUPS

    model, tok = load_model_generic(cfg["id"], args.gpu)
    device = "cuda"
    L = cfg["n_layers"]
    d = model.config.hidden_size
    S = L + 1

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
    print(f"[{args.model}] {n_docs} docs -> {n_tok} labeled tokens, "
          f"{n_cells} cells x {N_GROUPS} groups", flush=True)

    acc = torch.zeros((S, N_GROUPS * n_cells, d), dtype=torch.float64, device=device)
    acc_sq = torch.zeros((S, N_GROUPS * n_cells), dtype=torch.float64, device=device)
    acc_raw = torch.zeros((N_GROUPS * n_cells, d), dtype=torch.float64, device=device)
    acc_raw_sq = torch.zeros((N_GROUPS * n_cells,), dtype=torch.float64, device=device)

    captured = {}

    def last_block_hook(_module, _inp, output):
        captured["raw"] = output[0] if isinstance(output, tuple) else output
    hook = model.model.layers[L - 1].register_forward_hook(last_block_hook)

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
            o = model.model(input_ids=ids.to(device), attention_mask=attn.to(device),
                            output_hidden_states=True)
            for s in range(S):
                x = o.hidden_states[s][bb, tt].double()
                acc[s].index_add_(0, fi, x)
                acc_sq[s].index_add_(0, fi, (x * x).sum(1))
            x = captured.pop("raw")[bb, tt].double()
            acc_raw.index_add_(0, fi, x)
            acc_raw_sq.index_add_(0, fi, (x * x).sum(1))
        del o
        if (bst // args.batch) % 40 == 0:
            print(f"[{args.model}] {bst + B}/{n_docs}  ({time.time() - t0:.0f}s)", flush=True)
    hook.remove()

    sums = np.lib.format.open_memmap(out / "sums.npy", mode="w+", dtype=np.float32,
                                     shape=(S, N_GROUPS * n_cells, d))
    for s in range(S):
        sums[s] = acc[s].float().cpu().numpy()
    sums.flush()
    np.save(out / "counts.npy", counts)
    np.save(out / "sumsq.npy", acc_sq.cpu().numpy())
    np.save(out / "sums_rawlast.npy", acc_raw.float().cpu().numpy())
    np.save(out / "sumsq_rawlast.npy", acc_raw_sq.cpu().numpy())
    json.dump({"n_cells": n_cells, "d": d, "n_layers": L, "model_id": cfg["id"],
               "n_docs": n_docs, "n_tokens": n_tok, "widths": list(map(int, sorted(offs))),
               "n_groups": N_GROUPS, "note": "stream S-1 is post final RMSNorm; "
               "sums_rawlast.npy is the raw last-block output"},
              open(out / "meta.json", "w"), indent=1)
    print(f"[{args.model}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
