# Collect the residual stream at every labeled token for the blog layer-probe figure.
#
# Per model, reads data/docs.jsonl and writes tracing_steering/data/cache/<model>/
#     acts.mm      fp16 memmap of shape (L+1, n_tokens, d)
#                  stream 0 = embedding output, stream l = residual after block l-1
#     labels.npz   c, K, r, doc_id, passage per token  (+ per-doc bookkeeping)
#     meta.json    shapes / model id
#
# A token is labeled iff it contains no newline, sits on a line ≥ 2 (a newline precedes
# it, so chars-since-newline is defined) and c ≤ K (drops the rare longer-than-K
# single-word line).  c = chars through the END of the token since the last newline,
# exact via fast-tokenizer offset mappings.
#
# data/docs.jsonl holds the 768 probe documents (each of the 256 passages wrapped at one width drawn from
# each of the bands 20-63, 64-107 and 108-150). The script that built it is not in this repository
# (README, "Setup as implemented").
#
# Usage (from the repo root):  uv run tracing_steering/harvest_probe_activations.py --model gemma --gpu 0
#         [--limit 20 --tag smoke]

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from config import DOCS_PATH, MODELS, cache_dir  # noqa: E402


def token_labels(text: str, K: int, offsets) -> tuple[np.ndarray, np.ndarray]:
    """(token_indices, c) of every labeled token in one document."""
    nl_pos = np.array([i for i, ch in enumerate(text) if ch == "\n"], dtype=np.int64)
    idx, cs = [], []
    for t, (st, en) in enumerate(offsets):
        if en <= st or "\n" in text[st:en]:
            continue
        j = np.searchsorted(nl_pos, st) - 1        # last newline strictly before st
        if j < 0:
            continue                               # first line: c undefined
        c = en - (nl_pos[j] + 1)
        if c > K:
            continue                               # longer-than-K single-word line
        idx.append(t)
        cs.append(c)
    return np.array(idx, dtype=np.int64), np.array(cs, dtype=np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None, help="suffix for output dir (smoke runs)")
    args = ap.parse_args()

    from harvest_width_count_means import load_model_generic
    import torch

    cfg = MODELS[args.model]
    out = cache_dir(args.model + (f"-{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(l) for l in open(DOCS_PATH)]
    if args.limit:
        docs = docs[:args.limit]
    n_docs = len(docs)

    model, tok = load_model_generic(cfg["id"], args.gpu)
    device = "cuda"
    L = cfg["n_layers"]
    d = model.config.hidden_size

    # ── tokenize + label (CPU) ──
    enc_all, tokidx_all, c_all = [], [], []
    for doc in docs:
        e = tok(doc["text"], return_offsets_mapping=True)
        ti, cs = token_labels(doc["text"], doc["K"], e["offset_mapping"])
        enc_all.append(e["input_ids"])
        tokidx_all.append(ti)
        c_all.append(cs)
    n_per_doc = np.array([len(ti) for ti in tokidx_all])
    tok_start = np.concatenate([[0], np.cumsum(n_per_doc)])
    n_tok = int(tok_start[-1])
    print(f"[{args.model}] {n_docs} docs → {n_tok} labeled tokens "
          f"(median {int(np.median(n_per_doc))}/doc)", flush=True)

    c = np.concatenate(c_all).astype(np.int16)
    K = np.concatenate([np.full(n, doc["K"], dtype=np.int16)
                        for n, doc in zip(n_per_doc, docs)])
    doc_id = np.concatenate([np.full(n, doc["doc_id"], dtype=np.int32)
                             for n, doc in zip(n_per_doc, docs)])
    passage = np.concatenate([np.full(n, doc["passage"], dtype=np.int16)
                              for n, doc in zip(n_per_doc, docs)])
    np.savez(out / "labels.npz", c=c, K=K, r=(K - c).astype(np.int16),
             doc_id=doc_id, passage=passage, n_per_doc=n_per_doc)

    mm = np.memmap(out / "acts.mm", dtype=np.float16, mode="w+",
                   shape=(L + 1, n_tok, d))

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
        with torch.no_grad():
            o = model(input_ids=ids.to(device), attention_mask=attn.to(device),
                      output_hidden_states=True)
        hs = o.hidden_states                                   # (L+1) × [B,T,d]
        for b, i in enumerate(sel):
            ti = torch.tensor(tokidx_all[i], device=device)
            g = torch.stack([hs[l][b, ti] for l in range(L + 1)])    # [L+1, n_i, d]
            mm[:, tok_start[i]:tok_start[i + 1]] = g.to(torch.float16).cpu().numpy()
        del o, hs
        if (bst // args.batch) % 10 == 0:
            print(f"[{args.model}] {bst + B}/{n_docs}  ({time.time() - t0:.0f}s)",
                  flush=True)
    mm.flush()
    json.dump({"n_tokens": n_tok, "d": d, "n_layers": L, "model_id": cfg["id"],
               "n_docs": n_docs},
              open(out / "meta.json", "w"), indent=1)
    print(f"[{args.model}] done in {time.time() - t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
