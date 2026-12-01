# Helpers for the toy's activations, used by harvest_toy_centroids.py: generating documents of a toy's
# process (training/linewrap_sampler.py, make_inputs_labels), labelling every position with its (c, L, U)
# predictive state, running the standalone checkpoint (local_model.py) and binning positions into cells.
#
# Pipeline: make_inputs_labels (seed) -> the (c, L, U) recursion over the emitted tokens -> model forward,
# caching the residual stream and the RMSNorm output the next sublayer reads -> bin the positions that are
# not newlines into (c, L, U) cells -> cell means.
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "training"))
from linewrap_sampler import make_inputs_labels  # noqa: E402
from local_model import load_checkpoint  # noqa: E402

EXPORT = os.path.join(HERE, "toy_model")


def load_process(run):
    p = json.load(open(os.path.join(EXPORT, run, "process.json")))
    return dict(token_chars=list(p["token_chars"]), w_maxes=list(p["w_maxes"]),
                weights=list(p["component_weights"]), bos=p["bos_token"],
                eos=p["eos_token"], seq_len=p["sequence_len"],
                newline=len(p["token_chars"]))


def belief_LU(emit, char_in_line, token_chars, wmin, wmax, newline):
    """Exact (L, U) interval per emitted position from the observed token stream
    (matches scratchpads/linewrap_interval_predictor.py): a fitting token raises
    L to the new position; a newline enters pending; the deferred token lowers
    U to t_of + c_k - 1. Returns (L, U) int arrays shaped like emit."""
    B, T = emit.shape
    tc = np.asarray(token_chars)
    L = np.full(B, wmin, np.int64); U = np.full(B, wmax, np.int64)
    mode = np.zeros(B, np.int64)               # 0 normal, 1 pending
    t_of = np.zeros(B, np.int64); prev_t = np.zeros(B, np.int64)
    Lo = np.empty((B, T), np.int64); Uo = np.empty((B, T), np.int64)
    for p in range(T):
        tok = emit[:, p]; c = char_in_line[:, p]
        is_nl = tok == newline
        pend = (mode == 1) & ~is_nl            # deferred token opens the line
        fit = (mode == 0) & ~is_nl             # normal fitting token
        if pend.any():
            ck = tc[tok[pend]]
            U[pend] = np.minimum(U[pend], t_of[pend] + ck - 1)
            mode[pend] = 0
        if fit.any():
            L[fit] = np.maximum(L[fit], c[fit])
        if is_nl.any():
            mode[is_nl] = 1; t_of[is_nl] = prev_t[is_nl]
        Lo[:, p] = L; Uo[:, p] = U
        prev_t = np.where(is_nl, prev_t, c)    # remember the overflow position
    return Lo, Uo


def gen(run, n_docs, seq_len, seed):
    """Generate docs + per-emitted-position (c, L, U, width, line_idx)."""
    pc = load_process(run)
    rng = np.random.default_rng(seed)
    inputs, labels, feats = make_inputs_labels(
        rng, n_docs, seq_len, pc["w_maxes"], pc["token_chars"],
        pc["weights"], pc["bos"], pc["eos"])
    c = feats["char_in_line"]
    L, U = belief_LU(labels, c, pc["token_chars"], min(pc["w_maxes"]),
                     max(pc["w_maxes"]), pc["newline"])
    return dict(inputs=inputs, labels=labels, c=c, L=L, U=U,
                width=feats["width"], line_idx=feats["line_idx"], pc=pc)


def pick_device(device):
    env = os.environ.get("DEVICE")             # DEVICE=cpu forces reliable CPU path
    if env:
        return env
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return device


def load_run(run, device="auto"):
    return load_checkpoint(os.path.join(EXPORT, run, "cfg.json"),
                           os.path.join(EXPORT, run, "weights.pt"),
                           pick_device(device))


def merge(a, b):
    """Combine two extract() results into their pooled cell means (so a 'full'
    estimate = merge(halfA, halfB) without a second forward pass)."""
    acc = {}
    for e in (a, b):
        for i in range(len(e["c"])):
            key = int(e["c"][i]) * 1_000_000 + int(e["L"][i]) * 1000 + int(e["U"][i])
            n = int(e["count"][i])
            v = acc.get(key)
            if v is None:
                acc[key] = [n, e["resid_mean"][i] * n, e["normed_mean"][i] * n,
                            float(e["norm_mean"][i]) * n]
            else:
                v[0] += n; v[1] += e["resid_mean"][i] * n
                v[2] += e["normed_mean"][i] * n; v[3] += float(e["norm_mean"][i]) * n
    keys = np.array(sorted(acc), np.int64)
    n = np.array([acc[int(k)][0] for k in keys])
    return dict(c=keys // 1_000_000, L=(keys // 1000) % 1000, U=keys % 1000, count=n,
                resid_mean=np.array([acc[int(k)][1] / acc[int(k)][0] for k in keys]),
                normed_mean=np.array([acc[int(k)][2] / acc[int(k)][0] for k in keys]),
                norm_mean=np.array([acc[int(k)][3] / acc[int(k)][0] for k in keys]),
                d_model=a["d_model"])


def slice_docs(d, lo, hi):
    """Subset the per-doc arrays (for split-half convergence tests)."""
    return {**d, **{k: d[k][lo:hi] for k in
                    ("inputs", "labels", "c", "L", "U", "width", "line_idx")}}


# --- cell groupings: an int64 code per position + a decoder back to labels ---
# (both fields kept < 1000 so three pack into one int64; line count gets one
# base-10 digit, saturating at 9 = "9 or more")
GROUPINGS = {
    "clu": (lambda cc, Lc, Uc, wc, nc: (cc.astype(np.int64) * 1000 + Lc) * 1000 + Uc,
            lambda z: dict(c=z // 1_000_000, L=(z // 1000) % 1000, U=z % 1000)),
    "wc":  (lambda cc, Lc, Uc, wc, nc: wc.astype(np.int64) * 1000 + cc,
            lambda z: dict(w=z // 1000, c=z % 1000)),
    "clun": (lambda cc, Lc, Uc, wc, nc:
             ((cc.astype(np.int64) * 1000 + Lc) * 1000 + Uc) * 10 + np.minimum(nc, 9),
             lambda z: dict(c=z // 10_000_000, L=(z // 10_000) % 1000,
                            U=(z // 10) % 1000, n=z % 10)),
}
CAP = 1_048_576                    # >> reachable cell count (clun splits ~80k by line)


def _new_acc(dm):
    return dict(dm=dm, code2id={}, count=np.zeros(CAP, np.int64),
                sr=np.zeros((CAP, dm)), sn=np.zeros((CAP, dm)), srn=np.zeros(CAP))


def _scatter(acc, code, rk, nk, rnk):
    """Add one chunk's positions to an accumulator via chunk-local bincount then
    a vectorized scatter into persistent global rows (no per-cell numpy adds)."""
    dm = acc["dm"]
    u, inv = np.unique(code, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u))
    sr = np.stack([np.bincount(inv, rk[:, j], len(u)) for j in range(dm)], 1)
    sn = np.stack([np.bincount(inv, nk[:, j], len(u)) for j in range(dm)], 1)
    srn = np.bincount(inv, rnk, len(u))
    c2i = acc["code2id"]; gids = np.empty(len(u), np.int64)
    for t in range(len(u)):
        xi = int(u[t]); gid = c2i.get(xi)
        if gid is None:
            gid = len(c2i); c2i[xi] = gid
        gids[t] = gid
    assert len(c2i) < CAP, "raise CAP: more cells than expected"
    acc["count"][gids] += cnt; acc["sr"][gids] += sr
    acc["sn"][gids] += sn; acc["srn"][gids] += srn


def _finalize(acc):
    """Trim + sort by code; return additive sufficient statistics (sums)."""
    G = len(acc["code2id"]); codes = np.empty(G, np.int64)
    for xi, gid in acc["code2id"].items():
        codes[gid] = xi
    o = np.argsort(codes)
    return dict(code=codes[o], count=acc["count"][:G][o], sum_resid=acc["sr"][:G][o],
                sum_normed=acc["sn"][:G][o], sum_norm=acc["srn"][:G][o], d_model=acc["dm"])


def extract(d, model, cfg, layer=1, chunk=256, groups=("clu",)):
    """Forward the docs; per grouping accumulate additive cell sums of resid_post,
    the paired RMSNorm read, and ‖resid‖. Non-newline positions only (aligned:
    activation at input pos 1+p <-> emitted token p). Returns {group: sums-dict}."""
    dm = cfg["d_model"]; NL = d["pc"]["newline"]
    resid_hook = f"blocks.{layer}.hook_resid_post"
    norm_hook = (f"blocks.{layer+1}.ln1.hook_normalized"
                 if layer + 1 < cfg["n_layers"] else "ln_final.hook_normalized")
    filt = lambda n: n in (resid_hook, norm_hook)  # noqa: E731
    dev = next(model.parameters()).device
    inputs = torch.tensor(d["inputs"], dtype=torch.long)
    B, W = inputs.shape                            # W input positions (BOS + toks)
    accs = {g: _new_acc(dm) for g in groups}
    nchunk = (B + chunk - 1) // chunk
    for ci, s in enumerate(range(0, B, chunk)):
        if os.environ.get("VERBOSE") and ci % 16 == 0:
            print(f"    chunk {ci}/{nchunk}", flush=True)
        ib = inputs[s:s+chunk].to(dev)
        with torch.no_grad():
            _, cache = model.run_with_cache(ib, names_filter=filt)
        r = cache[resid_hook][:, 1:W, :].float().cpu().numpy()   # (b, W-1, dm)
        nm = cache[norm_hook][:, 1:W, :].float().cpu().numpy()
        del cache                                  # MPS run_with_cache caches pile
        if dev.type == "mps":                      # up in unified memory and slow
            torch.mps.empty_cache()                # every later call — clear them
        rn = np.linalg.norm(r, axis=-1)            # ‖resid‖ per position
        k = d["labels"][s:s+chunk, :W-1] != NL     # non-newline emitted positions
        cc = d["c"][s:s+chunk, :W-1][k]
        Lc = d["L"][s:s+chunk, :W-1][k]; Uc = d["U"][s:s+chunk, :W-1][k]
        wc = np.broadcast_to(d["width"][s:s+chunk, None], k.shape)[k]  # width is per-doc
        nc = d["line_idx"][s:s+chunk, :W-1][k]     # running newline count (0 = line 1)
        rk = r[k]; nk = nm[k]; rnk = rn[k]
        for g in groups:
            _scatter(accs[g], GROUPINGS[g][0](cc, Lc, Uc, wc, nc), rk, nk, rnk)
    return {g: _finalize(accs[g]) for g in groups}


def to_means(agg, grouping="clu"):
    """Convert a sums-dict (from extract/store) to per-cell means + decoded labels."""
    n = agg["count"]
    return dict(**GROUPINGS[grouping][1](agg["code"]), code=agg["code"], count=n,
                resid_mean=agg["sum_resid"] / n[:, None],
                normed_mean=agg["sum_normed"] / n[:, None],
                norm_mean=agg["sum_norm"] / n, d_model=int(agg["d_model"]))
