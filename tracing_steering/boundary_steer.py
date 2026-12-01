# Boundary-aligned counterfactual count sweep (Qwen3-8B-Base, multilingual prose).
#
# In this directory only two pieces of this module are used, by blog_count_steer.py and
# run_count_steering.py: the read selection (build_read_batches) and the newline readout (pnl_at).
# Its own sweep, described below, is not part of the post.
#
# Question: when we inject a donor language's count-state corresponding to "the line would
# overflow now," does the (English) recipient start predicting a newline at the width boundary?
#
# Patch = additive **donor count-delta** in the donor's condition-centered count subspace (no raw
# activations, so language/content offsets are NOT injected — only the count *direction*):
#
#     v_{D,l,t}(Δ) = U_{D,l} U_{D,l}ᵀ ( μ_{D,l}(c_t + Δ) − μ_{D,l}(c_t) )
#     h'_{l,t}     = h_{l,t} + α · v_{D,l,t}(Δ)
#
#   • D ∈ {English, French, Arabic, random};   U_{D,l} = rank-r donor count subspace at layer l
#   • c_t = recipient token's TRUE char-count;  Δ = k_injected − c_final (same Δ across the window
#     ⇒ consistent local count trajectory)
#   • patched at the last `window` recipient tokens before the prediction, layers {12,14,16,20}
#     together, with steering strength α.
#
# Readout at the final token:  P_NL = Σ_{v∈newline tokens} P(v).  Averaged across prompts in
# logit space:  display σ( E_i[ logit P_NL,i(x) ] ).
#
# x-axis = counterfactual *projected line length*  x = k_injected + ℓ_next, where ℓ_next is the
# char length of the recipient's clean next non-newline token.  The width boundary "next word no
# longer fits" is then exactly x = W (not raw k), so we sweep x on a grid and set per-prompt
# k_injected = x − ℓ_next,i  (aligns every prompt's boundary at W).
#
# Methodology: count + line-width + next-token-length linebreak mechanism (Anthropic linebreaks);
# condition-centered low-rank count subspace substitution (rank-6 intervention); causal-mediation
# indirect effect measured in logit space (Meng 2022 / Vig 2020).  Controls: norm-matched random
# direction; bootstrap CIs over prompts; no extrapolation beyond cached k.
#
# Usage (one recipient per process so they fan out across GPUs):
#   uv run tracing_steering/boundary_steer.py --gpu 0 --recipient english

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import patch_common as pc  # noqa: E402

REPO = Path(__file__).resolve().parent
WXK_ROOT = Path("cache/qwen3-8b-base/multilingual-simple-wxk")   # width-conditioned means μ(k|W)
OUT_ROOT = Path("figures/qwen3-8b-base/multilingual-simple/boundary-steer")
KMAX = 160
LANGS = ["english", "translated_fr", "translated_ar"]
LAYERS = [8, 9, 10, 11, 12, 13, 14]                   # patch band 8..14
WIDTHS = [30, 60, 90, 120]                            # W=150 dropped (boundary > cached k-range)
RANK = 6
SKIP_LINES = 3                                        # lines 1-3 = clean context (NOT patched);
READ_LINES = (4, 5, 6)                                # read mid-line tokens of the next 2-3 lines
READ_FRAC = 0.45                                      # mid-line read token ≈ this fraction of W


def load_wxk_geometry(conds, W, layers, rank=RANK):
    """Per (cond, layer) width-conditioned geometry from μ(k|W): {U[d,r], alpha[d], means{k:v}}.
    Subspace fit on the in-width count means (k from ~3..W)."""
    import torch
    geo = {L: {} for L in layers}
    for c in conds:
        d = torch.load(WXK_ROOT / c / f"W{W}.pt", weights_only=False)
        ks = [int(k) for k in d["k_values"]]
        for L in layers:
            ma = d["mean_acts"][L].float()                       # [K, d]
            means = {k: ma[i] for i, k in enumerate(ks)}
            fit = [k for k in ks if 3 <= k <= W]
            M = torch.stack([means[k] for k in fit])
            alpha = M.mean(0)
            _, _, Vh = torch.linalg.svd(M - alpha, full_matrices=False)
            geo[L][c] = {"U": Vh[:rank].T.contiguous(), "alpha": alpha, "means": means}
    return geo


def load_combined_geometry(conds, W, layers, rank=RANK):
    """Width-conditioned subspace+means μ(k|W) for k<W, then for the overflow region k≥W (which
    width-W lines never reach, so μ(k|W) doesn't exist) splice in the POOLED condition-centered
    means μ(k) from the all36 cache — those exist (wide lines reach high counts) and are the right
    'count past this width' state to substitute.  Subspace U_W stays width-conditioned."""
    import torch
    geo = {L: {} for L in layers}
    for c in conds:
        dw = torch.load(WXK_ROOT / c / f"W{W}.pt", weights_only=False)
        ksw = [int(k) for k in dw["k_values"]]
        for L in layers:
            maw = dw["mean_acts"][L].float()
            means = {k: maw[i] for i, k in enumerate(ksw) if k < W}     # width-conditioned, k<W
            fit = [k for k in means if 3 <= k < W]
            M = torch.stack([means[k] for k in fit]); alpha = M.mean(0)
            _, _, Vh = torch.linalg.svd(M - alpha, full_matrices=False)
            U = Vh[:rank].T.contiguous()
            for k, v in pc.load_means(pc.CACHE_ALL36, c, L).items():     # pooled, splice k≥W
                if W <= k <= KMAX:
                    means[k] = v
            geo[L][c] = {"U": U, "alpha": alpha, "means": means}
    return geo


def logit(p, eps=1e-5):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ─────────────────────────── eval data ───────────────────────────

def build_read_batches(tok, cond, W, n_proses, window, read_frac=READ_FRAC, seed=42, bs=16,
                       max_tokens=512):
    """Per prose wrapped at width W: read at the natural break-decision token of each of the
    next 2-3 lines (READ_LINES, after the SKIP_LINES clean context lines): for each such line we
    take its **mid-line** content token (true count ≈ READ_FRAC·W) — count ≪ W, so the boundary
    sweep keeps Δ>0 throughout (k_inj rises up through W) and avoids the Δ=0 artifact you get at a
    break token.  Lines 1-3 are never patched.  Each read token is one row (its own sequence copy
    ⇒ independent window patch, no cross-position contamination):
        (ids[B,T], attn[B,T], tpos[B], win_idx[B,window], win_cnt[B,window], ell_next[B]).
    win_idx = the `window` content tokens ending at t (all within t's line); ell_next = char length
    of the next non-newline token (the next word on the same line).
    """
    import torch
    from common import CONDITION_META, char_counts_from_offsets, read_examples, wrap_text
    proses = read_examples(REPO / pc.DATA_DIR / f"{cond}.txt")
    rng = np.random.default_rng(seed); rng.shuffle(proses)
    break_ids = set(pc.break_token_ids(tok))
    pad = tok.pad_token_id
    rows = []
    used = 0
    target_c = max(8, round(read_frac * W))
    for p in proses:
        if used >= n_proses:
            break
        s = wrap_text(p, W, CONDITION_META[cond]["wrap"])
        if not (s.strip() and "\n" in s):
            continue
        enc = tok(s, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
        ids = enc["input_ids"]; offs = enc["offset_mapping"]
        lab = np.asarray(char_counts_from_offsets(s, offs, KMAX, skip_lines=SKIP_LINES))
        used += 1
        best = {}                                              # line_idx -> (dist, t, ell)
        for i in range(window - 1, len(ids) - 1):
            if lab[i] < 0:
                continue
            wlab = lab[i - window + 1:i + 1]
            if not ((wlab >= 0).all() and np.all(np.diff(wlab) > 0)):
                continue
            j = i + 1                                          # next non-newline token (same line)
            while j < len(ids) and (ids[j] in break_ids or offs[j][1] <= offs[j][0]):
                j += 1
            if j >= len(ids):
                continue
            ell = offs[j][1] - offs[j][0]
            if ell <= 0:
                continue
            line_idx = s.count("\n", 0, offs[i][0]) + 1
            if line_idx not in READ_LINES:
                continue
            dist = abs(lab[i] - target_c)
            if line_idx not in best or dist < best[line_idx][0]:
                best[line_idx] = (dist, i, int(ell))
        for _line, (_d, t, ell) in best.items():
            win_idx = list(range(t - window + 1, t + 1))
            rows.append((ids, t, win_idx, [int(lab[q]) for q in win_idx], int(ell)))
    batches = []
    for st in range(0, len(rows), bs):
        chunk = rows[st:st + bs]
        ml = max(len(x[0]) for x in chunk)
        B = len(chunk)
        idt = torch.full((B, ml), pad, dtype=torch.long)
        attn = torch.zeros((B, ml), dtype=torch.long)
        tpos = torch.zeros(B, dtype=torch.long)
        widx = torch.zeros(B, window, dtype=torch.long)
        wcnt = torch.zeros(B, window, dtype=torch.long)
        ell = torch.zeros(B, dtype=torch.long)
        for b, (ids, t, wi, wc, el) in enumerate(chunk):
            idt[b, :len(ids)] = torch.tensor(ids); attn[b, :len(ids)] = 1
            tpos[b] = t; widx[b] = torch.tensor(wi); wcnt[b] = torch.tensor(wc); ell[b] = el
        batches.append((idt, attn, tpos, widx, wcnt, ell))
    return batches


# ─────────────────────────── geometry tables ───────────────────────────

def proj_table(geo_layer, cond, device):
    """[KMAX+1, d] table P[k] = U_c U_cᵀ μ_c(k) (count-subspace projection of the per-k mean),
    + a bool availability mask.  donor count-delta = P[c+Δ] − P[c]."""
    import torch
    g = geo_layer[cond]
    U, m = g["U"].to(device), g["means"]
    d = U.shape[0]
    P = torch.zeros(KMAX + 1, d, device=device); av = torch.zeros(KMAX + 1, dtype=torch.bool, device=device)
    for k, mu in m.items():
        if 0 <= k <= KMAX:
            P[k] = U @ (U.T @ mu.to(device)); av[k] = True
    return P, av


# ─────────────────────────── readout ───────────────────────────

def pnl_at(model, ids, attn, tpos, break_ids, device):
    import torch
    with torch.no_grad():
        out = model(input_ids=ids.to(device), attention_mask=attn.to(device))
    B = ids.shape[0]
    lg = out.logits[torch.arange(B, device=device), tpos.to(device)].float()
    return lg.softmax(-1)[:, break_ids].sum(1)                 # [B] P_NL


# ─────────────────────────── main run ───────────────────────────

def run(model, tok, gpu, recipient, donors, widths, layers, alpha, window, n_proses,
        x_pad_lo, x_pad_hi, x_step, n_boot, seed, read_frac=READ_FRAC):
    import torch
    device = "cuda"
    break_ids = pc.break_token_ids(tok)
    rng = np.random.default_rng(seed)
    dmodel = model.config.hidden_size
    zero_d = torch.zeros(dmodel, device=device)
    patchers = {L: pc.Patcher() for L in layers}
    handles = [model.model.layers[L].register_forward_hook(patchers[L].hook) for L in layers]
    res = {"recipient": recipient, "layers": layers, "alpha": alpha, "window": window,
           "rank": RANK, "donors": donors + ["random"], "skip_lines": SKIP_LINES, "data": {}}
    try:
        for W in widths:
            t0 = time.time()
            # combined geometry: width-conditioned subspace + μ(k|W) for k<W, pooled μ(k) for k≥W.
            # Replacement patch h' = h − U_D U_Dᵀ(h − μ_D(k_inj)); per-donor U, α, projection table.
            geo = load_combined_geometry(LANGS, W, layers, RANK)
            Ptab = {D: {L: proj_table(geo[L], D, device) for L in layers} for D in LANGS}
            U_g = {D: {L: geo[L][D]["U"].to(device) for L in layers} for D in LANGS}
            alpha_g = {D: {L: geo[L][D]["alpha"].to(device) for L in layers} for D in LANGS}
            UUa = {D: {L: U_g[D][L] @ (U_g[D][L].T @ alpha_g[D][L]) for L in layers} for D in LANGS}
            # random control = replacement into a fixed random rank-r subspace (recipient's means)
            Urand, Prand = {}, {}
            for L in layers:
                g = torch.Generator().manual_seed(seed + 101 * L)
                Q, _ = torch.linalg.qr(torch.randn(dmodel, RANK, generator=g))
                Urand[L] = Q.to(device)
                Pr = torch.zeros(KMAX + 1, dmodel, device=device)
                avr = torch.zeros(KMAX + 1, dtype=torch.bool, device=device)
                for k, v in geo[L][recipient]["means"].items():
                    if 0 <= k <= KMAX:
                        vv = v.to(device); Pr[k] = Urand[L] @ (Urand[L].T @ vv); avr[k] = True
                Prand[L] = (Pr, avr)
            batches = build_read_batches(tok, recipient, W, n_proses, window, read_frac)
            nseq = sum(b[0].shape[0] for b in batches)
            if nseq < 8:
                print(f"[{recipient}] W{W}: only {nseq} proses, skipping", flush=True); continue
            # x = projected line length; clamp so k_injected = x-ℓ_next stays ≥~10 and ≤ cached KMAX
            xgrid = [x for x in range(W - x_pad_lo, W + x_pad_hi + 1, x_step)
                     if 12 <= x <= KMAX + 11]
            # clean P_NL (per prose) at read token
            clean_pnl = torch.cat([pnl_at(model, b[0], b[1], b[2], break_ids, device).cpu()
                                   for b in batches]).numpy()
            wd = {"x": xgrid, "clean_pnl": float(sigmoid(np.mean(logit(clean_pnl)))),
                  "n_seq": int(nseq), "by_donor": {}}
            for donor in donors + ["random"]:
                is_rand = donor == "random"
                av_np = (Prand[layers[0]][1] if is_rand else Ptab[donor][layers[0]][1]).cpu().numpy()
                z_by_x = []                                    # per x: array of per-prose logit P_NL
                for x in xgrid:
                    pnl_rows = []
                    for (ids, attn, tpos, widx, wcnt, ell) in batches:
                        B, T = ids.shape
                        # per-prose k_injected = x - ell_next ; same Δ across the window
                        delta = (x - ell.numpy()) - wcnt[:, -1].numpy()
                        tgt = wcnt.numpy() + delta[:, None]     # [B,window] target counts
                        wmask = torch.zeros(B, T, dtype=torch.bool, device=device)
                        any_valid = np.zeros(B, dtype=bool)
                        wbuf = {L: torch.zeros(B, T, dmodel, device=device) for L in layers}
                        for b in range(B):
                            for wj in range(window):
                                tk = int(tgt[b, wj])
                                if not (0 <= tk <= KMAX and av_np[tk]):    # target count must exist
                                    continue
                                wmask[b, widx[b, wj]] = True; any_valid[b] = True
                                for L in layers:
                                    # replacement: set count-subspace component to μ(tk)
                                    wbuf[L][b, widx[b, wj]] = (Prand[L][0][tk] if is_rand
                                                               else Ptab[donor][L][0][tk] - UUa[donor][L])
                        for L in layers:
                            pm = patchers[L]
                            pm.U = Urand[L] if is_rand else U_g[donor][L]
                            pm.alpha = zero_d if is_rand else alpha_g[donor][L]
                            pm.w = wbuf[L]; pm.mask = wmask; pm.on = True
                        pn = pnl_at(model, ids, attn, tpos, break_ids, device).cpu().numpy()
                        for pm in patchers.values():
                            pm.on = False
                        pn[~any_valid] = np.nan                 # no valid target ⇒ no patch ⇒ skip
                        pnl_rows.append(pn)
                    z_by_x.append(logit(np.concatenate(pnl_rows)))      # [N] per-prose logit
                Z = np.array(z_by_x)                            # [n_x, N]
                meanz = np.nanmean(Z, axis=1)
                arith = np.nanmean(sigmoid(Z), axis=1)          # arithmetic mean P_NL (not saturated)
                # bootstrap CI over proses
                N = Z.shape[1]
                boot = np.array([np.nanmean(Z[:, rng.integers(0, N, N)], axis=1)
                                 for _ in range(n_boot)])       # [n_boot, n_x]
                lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
                wd["by_donor"][donor] = {
                    "pnl": sigmoid(meanz).tolist(), "z": meanz.tolist(),
                    "pnl_arith": arith.tolist(),
                    "ci_lo": sigmoid(lo).tolist(), "ci_hi": sigmoid(hi).tolist(),
                    "n_valid": [int(np.isfinite(Z[i]).sum()) for i in range(Z.shape[0])]}
            res["data"][str(W)] = wd
            print(f"[{recipient}] W{W}: n={nseq} clean_PNL={wd['clean_pnl']:.3f} "
                  f"x∈[{xgrid[0]},{xgrid[-1]}] ({time.time()-t0:.0f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--recipient", default="english")
    ap.add_argument("--donors", default=",".join(LANGS))
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--read-frac", type=float, default=READ_FRAC)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-proses", type=int, default=96)
    ap.add_argument("--x-pad-lo", type=int, default=36)        # x from W-36 ...
    ap.add_argument("--x-pad-hi", type=int, default=30)        # ... to W+30 (overflow via pooled μ(k≥W))
    ap.add_argument("--x-step", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")                       # suffix for window/alpha scans
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    model, tok = pc.load_model(args.gpu)
    print(f"model loaded gpu {args.gpu}; recipient={args.recipient} alpha={args.alpha} "
          f"window={args.window}", flush=True)
    res = run(model, tok, args.gpu, args.recipient, args.donors.split(","),
              [int(w) for w in args.widths.split(",")], [int(L) for L in args.layers.split(",")],
              args.alpha, args.window, args.n_proses, args.x_pad_lo, args.x_pad_hi,
              args.x_step, args.n_boot, args.seed, args.read_frac)
    suf = (f"_{args.tag}" if args.tag else "")
    out = OUT_ROOT / f"bsteer_{args.recipient}{suf}.json"
    out.write_text(json.dumps(res, default=float)); print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
