# Toy-model activations for the figures: runs the toy (toy_model/4847f627: 4 layers, d_model = 8, trained
# on token lengths 2-8 and widths 20-150) on fresh documents of its process and records, at the residual
# stream after blocks 1 and 2 (layers 1 and 2), the activation sums of every
#
#   cLU   (c, L, U) predictive state      (character count and the bounds on the width)
#   cW    (c, w) pair                     (character count and the true document width)
#
# each split by line band min(line index, 3) (0 = first line ... 3 = fourth line and later), so later steps
# can leave out the first one, two or three lines exactly, and by two independent halves of the seeds; plus a
# uniform sample of about 100,000 raw activations (float16) with their labels (c, w, L, U, line index, the
# Bayes-optimal P(newline)). 8 seeds x 8,192 documents = 65,536 documents of 512 tokens.
#
# Output: data/cache_rawcent_4847f627.npz
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/harvest_toy_centroids.py [run id] [--device=cpu|cuda|mps]
# Runs on a CPU in minutes (the model is small); a GPU is faster.
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from local_extract import gen, load_run, load_process  # noqa: E402

SEEDS = (9501, 9502, 9503, 9504, 9505, 9506, 9507, 9508)  # even idx -> half 0
NDOCS = 8192
LAYERS = (1, 2)
RUNS = tuple(a for a in sys.argv[1:] if not a.startswith("--")) or ("4847f627",)   # run ids on the command line override
# --hook1=<TL hook> / --hook2=<TL hook> put another residual point in the layer-1 / layer-2 slot (Kyle 2026-10-21: the d16 1-8 toy's
# register sits at blocks.1.hook_resid_mid); --tag=<t> then names the cache cache_rawcent_<run>_<t>.npz
OPT = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
RAW_PER_BATCH = 391          # 391 * 32 batches * 8 seeds ~= 100k raw pts/run


def bayes_pnl_map(prior, token_chars):
    # P(next token does not fit | room rm) under uniform token lengths: the share of lengths > rm
    # (for 2-8 this is the old clip((8 - rm) / 7, 0, 1) exactly; general so the 1-8 run works too)
    tc = np.asarray(token_chars)
    tail = lambda rm: (tc[None, :] > np.asarray(rm)[:, None]).mean(1)  # noqa: E731
    cache = {}

    def get(codes):
        out = np.empty(len(codes))
        for i, cd in enumerate(codes):
            v = cache.get(int(cd))
            if v is None:
                c0 = int(cd) // 1_000_000
                L0 = (int(cd) // 1000) % 1000
                U0 = int(cd) % 1000
                ws = np.arange(L0, U0 + 1)
                pw = prior[ws]
                pw = pw / max(pw.sum(), 1e-30)
                v = float((pw * tail(ws - c0)).sum())
                cache[int(cd)] = v
            out[i] = v
        return out
    return get


class Agg:
    """Per-grouping accumulator: growable rows + sorted segment-reduce.

    Keys here are band-extended: base_key * 4 + band.
    Label sums: [L, U, min(n,9), Bayes P(NL), w].
    """

    def __init__(self, dms, cap0):
        self.k2i = {}
        self.cap = cap0
        self.cnt = np.zeros(cap0, np.int64)
        self.lsum = np.zeros((cap0, 5), np.float64)
        self.asum = {l: np.zeros((cap0, dm), np.float32)
                     for l, dm in dms.items()}

    def _grow(self):
        old = self.cap
        self.cap = old * 2
        self.cnt = np.concatenate([self.cnt, np.zeros(old, np.int64)])
        self.lsum = np.vstack([self.lsum, np.zeros((old, 5))])
        for l in self.asum:
            self.asum[l] = np.vstack(
                [self.asum[l], np.zeros((old, self.asum[l].shape[1]), np.float32)])

    def add(self, keys, acts, labs):
        if len(keys) == 0:
            return
        u, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        while len(self.k2i) + len(u) > self.cap:
            self._grow()
        order = np.argsort(inv, kind="stable")
        starts = np.zeros(len(u), np.int64)
        starts[1:] = np.cumsum(cnt)[:-1]
        gids = np.empty(len(u), np.int64)
        k2i = self.k2i
        for t in range(len(u)):
            k = int(u[t])
            i = k2i.get(k)
            if i is None:
                i = len(k2i)
                k2i[k] = i
            gids[t] = i
        self.cnt[gids] += cnt
        self.lsum[gids] += np.add.reduceat(labs[order], starts, axis=0)
        for l, A in acts.items():
            self.asum[l][gids] += np.add.reduceat(
                A[order].astype(np.float32), starts, axis=0)

    def dump(self, tag, z):
        G = len(self.k2i)
        keys = np.empty(G, np.int64)
        for k, i in self.k2i.items():
            keys[i] = k
        o = np.argsort(keys)
        z[f"{tag}_key"] = keys[o]
        z[f"{tag}_cnt"] = self.cnt[:G][o]
        z[f"{tag}_lab"] = self.lsum[:G][o]
        for l in self.asum:
            z[f"{tag}_a{l}"] = self.asum[l][:G][o]


for run in RUNS:
    out = os.path.join(HERE, "data", f"cache_rawcent_{run}" + (f"_{OPT['tag']}" if "tag" in OPT else "") + ".npz")
    if os.path.exists(out):
        print(f"[{run}] cache exists, skipping", flush=True)
        continue
    pcd = load_process(run)
    prior = np.zeros(200)
    for wm, wt in zip(pcd["w_maxes"],
                      pcd["weights"] or [1.0 / len(pcd["w_maxes"])] * len(pcd["w_maxes"])):
        prior[wm] += wt
    pnl_of = bayes_pnl_map(prior, pcd["token_chars"])
    model, cfg = load_run(run)
    dev = next(model.parameters()).device
    NL = pcd["newline"]
    hooks = {l: OPT.get(f"hook{l}", f"blocks.{l}.hook_resid_post") for l in LAYERS}
    filt = lambda nm: nm in hooks.values()  # noqa: E731
    dm = int(cfg["d_model"])
    dms = {l: dm for l in LAYERS}
    halves = {h: {"cLU": Agg(dms, 131072), "cW": Agg(dms, 32768)}
              for h in (0, 1)}
    raw = {k: [] for k in ("c", "w", "L", "U", "n", "p", "a1", "a2")}
    for si, seed in enumerate(SEEDS):
        d = gen(run, NDOCS, pcd["seq_len"], seed)
        inputs = torch.tensor(d["inputs"], dtype=torch.long)
        B, W = inputs.shape
        H = halves[si % 2]
        for s in range(0, B, 256):
            ib = inputs[s:s + 256].to(dev)
            with torch.no_grad():
                _, cache = model.run_with_cache(ib, names_filter=filt)
            m = d["labels"][s:s + 256, :W - 1] != NL
            acts = {l: cache[hooks[l]][:, 1:W, :].float().cpu().numpy()[m]
                    for l in LAYERS}
            del cache
            if dev.type == "mps":
                torch.mps.empty_cache()
            cc = d["c"][s:s + 256, :W - 1][m].astype(np.int64)
            LL = d["L"][s:s + 256, :W - 1][m].astype(np.int64)
            UU = d["U"][s:s + 256, :W - 1][m].astype(np.int64)
            li = d["line_idx"][s:s + 256, :W - 1][m].astype(np.int64)
            nn = np.minimum(li, 9)
            bb = np.minimum(li, 3)
            ww = np.broadcast_to(d["width"][s:s + 256, None],
                                 m.shape)[m].astype(np.int64)
            cell = (cc * 1000 + LL) * 1000 + UU
            ucell, icell = np.unique(cell, return_inverse=True)
            pnl = pnl_of(ucell)[icell]
            labs = np.stack([LL, UU, nn, pnl, ww], 1).astype(np.float64)
            H["cLU"].add(cell * 4 + bb, acts, labs)
            H["cW"].add((cc * 256 + ww) * 4 + bb, acts, labs)
            rng = np.random.default_rng(seed * 100_000 + s)
            k = len(cc)
            take = min(RAW_PER_BATCH, k)
            sel = rng.choice(k, take, replace=False)
            raw["c"].append(cc[sel].astype(np.uint8))
            raw["w"].append(ww[sel].astype(np.uint8))
            raw["L"].append(LL[sel].astype(np.uint8))
            raw["U"].append(UU[sel].astype(np.uint8))
            raw["n"].append(np.minimum(li[sel], 255).astype(np.uint8))
            raw["p"].append(pnl[sel].astype(np.float16))
            raw["a1"].append(acts[1][sel].astype(np.float16))
            raw["a2"].append(acts[2][sel].astype(np.float16))
        print(f"[{run}] seed {seed} folded into half {si % 2}", flush=True)
    z = {"layers": np.array([f"L{h.split('.')[1]}{h.split('_')[-1]}" for h in (hooks[l] for l in LAYERS)]),
         "d_model": np.array([dm])}
    for k in ("c", "w", "L", "U", "n", "p"):
        z[f"raw_{k}"] = np.concatenate(raw[k])
    z["raw_a1"] = np.concatenate(raw["a1"], axis=0)
    z["raw_a2"] = np.concatenate(raw["a2"], axis=0)
    for h in (0, 1):
        for g in ("cLU", "cW"):
            halves[h][g].dump(f"h{h}_{g}", z)
    np.savez_compressed(out, **z)
    print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)", flush=True)
    del model, halves
    if dev.type == "mps":
        torch.mps.empty_cache()
print("COLLECT DONE", flush=True)
