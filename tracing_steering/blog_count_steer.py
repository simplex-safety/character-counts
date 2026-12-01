# Blog/paper headline figure (F2) — width-conditioned count steering, patched-count sweep.
#
# Recipient = English wrapped at W_R = 90, read at mid-line content tokens of lines 4-6 (true
# count ≈ 40, clean = continue).  x-axis = the **patched character count c_D** (v2 / Anthropic
# "Patched Line Count" convention), swept on a coarse grid to 130.  Arms:
#
#   • W60 / W90 / W120 — the width-conditioned sheet state μ(c_D | W_D); for c_D ≥ W_D (a state a
#     width-W_D line never reaches) the pooled μ̄(c_D) is spliced in, exactly as in
#     boundary_steer.load_combined_geometry (§5) — spliced points are flagged in the output.
#   • pooled — width-aggregate μ̄(c_D) (absolute count, no width conditioning).
#   • random — the same pooled targets injected through a norm-comparable random rank-r subspace.
#
# Patch is **additive**, α = 1, in the
# shared rank-8 joint (W,c) sheet subspace U_L (fit on stacked {μ(c|W)} over the width grid):
#
#     h ← h + α · U_L U_Lᵀ ( μ_arm(c_tgt) − μ_ref(c_true) )
#
# at the last `window` content tokens (earlier window tokens keep their own count offsets), where
# μ_ref = μ(c | W_R) for the sheet arms (the recipient's own state) and μ̄(c) for pooled/random.
#
# Also collects (with --do-refs) the clean reference curves: P(newline) at every word-end content
# token of documents truly wrapped at W ∈ {60, 90, 120}, binned by char count — the "true width-W
# docs" ceilings — plus the decision-window ceiling scalar used by the normalized-effect metric.
#
# The figures of this directory come from run_count_steering.py, which imports this module and runs the
# same experiment (its unmasked variant reproduces this module's run). This module's own entry point:
#
#   uv run tracing_steering/blog_count_steer.py --gpu 0 --model-key gemma --configs "10-14" --do-refs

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
from boundary_steer import KMAX, build_read_batches, logit, pnl_at, sigmoid  # noqa: E402
from harvest_width_count_means import load_model_generic, parse_layers  # noqa: E402

COND = "english"
RANK = 8
C_LO = 3
W_R = 90
ARM_WIDTHS = [60, 90, 120]
FIT_WIDTHS = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130]      # sheet-subspace fit (as v2)
POOL_WIDTHS = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
REF_WIDTHS = [60, 90, 120]
SKIP_LINES = 3

MODELS = {
    "qwen":  {"id": "Qwen/Qwen3-8B-Base", "label": "Qwen3-8B-Base",
              "wxk": "tracing_steering/data/cache/qwen3-8b-base/width_count_means",
              "blog": "qwen"},
    "gemma": {"id": "google/gemma-2-9b", "label": "Gemma-2-9b",
              "wxk": "tracing_steering/data/cache/gemma-2-9b/width_count_means",
              "blog": "gemma"},
}
OUT_ROOT = Path("tracing_steering/data/results/blog_count_steer")


# ─────────────────────────── geometry ───────────────────────────

def load_geometry(wxk_root, layers, arm_widths=None):
    """Per layer: shared sheet subspace U [d,r], per-arm mean tables (with pooled splice past the
    donor boundary + a spliced flag), pooled means, and the recipient-sheet reference means."""
    import torch
    arm_widths = arm_widths or ARM_WIDTHS
    cond_dir = Path(wxk_root) / COND
    need = sorted(set(FIT_WIDTHS) | set(POOL_WIDTHS) | set(arm_widths) | {W_R})
    wfiles = {W: torch.load(cond_dir / f"W{W}.pt", weights_only=False) for W in need}
    d = wfiles[need[0]]["mean_acts"][layers[0]].shape[1]
    geo = {}
    for L in layers:
        # sheet subspace on the stacked width grid
        sheet = []
        per_width = {}
        for W in need:
            dw = wfiles[W]
            ks = [int(k) for k in dw["k_values"]]
            ma = dw["mean_acts"][L].float()
            per_width[W] = {k: ma[i] for i, k in enumerate(ks) if C_LO <= k < W}
            if W in FIT_WIDTHS:
                sheet.extend(per_width[W].values())
        M = torch.stack(sheet)
        U = torch.linalg.svd(M - M.mean(0), full_matrices=False)[2][:RANK].T.contiguous()
        # pooled width-aggregate μ̄(c)
        sumv = torch.zeros(KMAX + 1, d)
        cnt = torch.zeros(KMAX + 1)
        for W in POOL_WIDTHS:
            dw = wfiles[W]
            ks = [int(k) for k in dw["k_values"]]
            ma = dw["mean_acts"][L].float()
            cw = torch.tensor(dw["counts"], dtype=torch.float)
            for i, k in enumerate(ks):
                if 0 <= k <= KMAX:
                    sumv[k] += cw[i] * ma[i]
                    cnt[k] += cw[i]
        pooled = {k: sumv[k] / cnt[k] for k in range(C_LO, KMAX + 1) if cnt[k] > 0}
        # arm tables: native sheet below W_D, pooled splice at/above W_D
        arms = {}
        for W in arm_widths:
            means = dict(per_width[W])
            spliced = {k: False for k in means}
            for k, v in pooled.items():
                if k >= W:
                    means[k] = v
                    spliced[k] = True
            arms[W] = {"means": means, "spliced": spliced}
        geo[L] = {"U": U, "arms": arms, "pooled": pooled, "ref": per_width[W_R]}
    return geo


def proj_table(U, means, device):
    """[KMAX+1, d] table P[c] = U Uᵀ μ(c) + availability mask."""
    import torch
    d = U.shape[0]
    P = torch.zeros(KMAX + 1, d, device=device)
    av = torch.zeros(KMAX + 1, dtype=torch.bool, device=device)
    for c, mu in means.items():
        c = int(c)
        if 0 <= c <= KMAX:
            P[c] = U @ (U.T @ mu.to(device))
            av[c] = True
    return P, av


# ─────────────────────────── steering sweep ───────────────────────────

def eval_arm_add(model, batches, break_ids, layers, patchers, Ptgt, avtgt, Pref, avref,
                 cgrid, alpha, dmodel, device, c_max=None):
    """Additive per-position delta UUᵀ(μ_arm(c_tgt) − μ_ref(c_true)) at the window tokens.
    Returns Z [n_c, N] per-row logit P_NL (NaN where either mean is unavailable at the last
    window token).  Counts above c_max (impossible for the arm's width) are NaN rows with no
    forward pass."""
    import torch
    n_total = sum(b[0].shape[0] for b in batches)
    z_rows = []
    for c in cgrid:
        if c_max is not None and c > c_max:
            z_rows.append(np.full(n_total, np.nan))
            continue
        rows = []
        for (ids, attn, tpos, widx, wcnt, _ell) in batches:
            B, T = ids.shape
            true_t = wcnt.to(device)                                     # [B,window]
            tgt = wcnt.numpy() + (c - wcnt[:, -1].numpy())[:, None]
            tgt_t = torch.tensor(tgt, device=device)
            valid = (tgt_t >= 0) & (tgt_t <= KMAX) & (true_t >= 0) & (true_t <= KMAX)
            tgt_c = tgt_t.clamp(0, KMAX)
            true_c = true_t.clamp(0, KMAX)
            for L in layers:
                v = valid & avtgt[L][tgt_c] & avref[L][true_c]
                delta = alpha * (Ptgt[L][tgt_c] - Pref[L][true_c])       # [B,window,d]
                delta = torch.where(v.unsqueeze(-1), delta, torch.zeros_like(delta))
                wbuf = torch.zeros(B, T, dmodel, device=device)
                widx_d = widx.to(device)
                wbuf.scatter_(1, widx_d.unsqueeze(-1).expand(-1, -1, dmodel), delta)
                wmask = torch.zeros(B, T, dtype=torch.bool, device=device)
                wmask.scatter_(1, widx_d, v)
                pm = patchers[L]
                pm.U = None                                              # additive mode
                pm.w = wbuf
                pm.mask = wmask
                pm.on = True
            lastvalid = (valid & avtgt[layers[0]][tgt_c]
                         & avref[layers[0]][true_c])[:, -1].cpu().numpy()
            pn = pnl_at(model, ids, attn, tpos, break_ids, device).cpu().numpy()
            for pm in patchers.values():
                pm.on = False
            pn[~lastvalid] = np.nan
            rows.append(pn)
        z_rows.append(logit(np.concatenate(rows)))
    return np.array(z_rows)                                              # [n_c, N]


def run_config(model, tok, cfg, layers, tag, cgrid, alpha, window, n_proses, n_boot, seed,
               read_frac, rows_out=None, arm_widths=None):
    import torch
    device = "cuda"
    arm_widths = arm_widths or ARM_WIDTHS
    break_ids = pc.break_token_ids(tok)
    rng = np.random.default_rng(seed)
    dmodel = model.config.hidden_size
    geo = load_geometry(cfg["wxk"], layers, arm_widths)
    U_g = {L: geo[L]["U"].to(device) for L in layers}
    tabs = {}                                                            # arm -> (Ptgt, avtgt, Pref, avref, spliced)
    for W in arm_widths:
        Pt = {L: proj_table(U_g[L], geo[L]["arms"][W]["means"], device) for L in layers}
        Pr = {L: proj_table(U_g[L], geo[L]["ref"], device) for L in layers}
        spl = geo[layers[0]]["arms"][W]["spliced"]
        tabs[f"W{W}"] = ({L: Pt[L][0] for L in layers}, {L: Pt[L][1] for L in layers},
                         {L: Pr[L][0] for L in layers}, {L: Pr[L][1] for L in layers},
                         {int(k): bool(v) for k, v in spl.items()})
    Ppool = {L: proj_table(U_g[L], geo[L]["pooled"], device) for L in layers}
    tabs["pooled"] = ({L: Ppool[L][0] for L in layers}, {L: Ppool[L][1] for L in layers},
                      {L: Ppool[L][0] for L in layers}, {L: Ppool[L][1] for L in layers},
                      {})
    Urand = {}
    for L in layers:
        g = torch.Generator().manual_seed(seed + 101 * L)
        Q, _ = torch.linalg.qr(torch.randn(dmodel, RANK, generator=g))
        Urand[L] = Q[:, :RANK].contiguous().to(device)
    Prand = {L: proj_table(Urand[L], geo[L]["pooled"], device) for L in layers}
    tabs["random"] = ({L: Prand[L][0] for L in layers}, {L: Prand[L][1] for L in layers},
                      {L: Prand[L][0] for L in layers}, {L: Prand[L][1] for L in layers},
                      {})

    patchers = {L: pc.Patcher() for L in layers}
    handles = [model.model.layers[L].register_forward_hook(patchers[L].hook) for L in layers]
    res = {"model": cfg["label"], "recipient": COND, "W_R": W_R, "layers": layers, "tag": tag,
           "rank": RANK, "alpha": alpha, "window": window, "operator": "add",
           "arm_widths": list(arm_widths), "c": list(cgrid),
           "axis": "patched character count c_D", "data": {}}
    rows = {}
    try:
        batches = build_read_batches(tok, COND, W_R, n_proses, window, read_frac)
        nseq = sum(b[0].shape[0] for b in batches)
        ells = np.concatenate([b[5].numpy() for b in batches])
        true_c = np.concatenate([b[4][:, -1].numpy() for b in batches])
        res["n_seq"] = int(nseq)
        res["ell_next"] = {"mean": float(ells.mean()), "std": float(ells.std())}
        clean = torch.cat([pnl_at(model, b[0], b[1], b[2], break_ids, device).cpu()
                           for b in batches]).numpy()
        cz = logit(clean)
        cboot = np.array([np.mean(cz[rng.integers(0, len(cz), len(cz))]) for _ in range(n_boot)])
        res["clean_pnl"] = float(np.mean(clean))
        res["clean_ci"] = [float(sigmoid(np.percentile(cboot, 2.5))),
                           float(sigmoid(np.percentile(cboot, 97.5)))]
        for arm, (Ptgt, avtgt, Pref, avref, spl) in tabs.items():
            t0 = time.time()
            c_max = int(arm[1:]) - 1 if arm.startswith("W") else None   # counts ≥ W′ impossible
            Z = eval_arm_add(model, batches, break_ids, layers, patchers, Ptgt, avtgt,
                             Pref, avref, cgrid, alpha, dmodel, device, c_max=c_max)
            P = sigmoid(Z)
            rows[f"P_{arm}"] = P.astype(np.float32)
            arith = np.nanmean(P, axis=1)
            N = Z.shape[1]
            boot = np.array([np.nanmean(P[:, rng.integers(0, N, N)], axis=1)
                             for _ in range(n_boot)])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            res["data"][arm] = {
                "pnl": arith.tolist(),
                "ci_lo": lo.tolist(), "ci_hi": hi.tolist(),
                "z": np.nanmean(Z, axis=1).tolist(),
                "n_valid": [int(np.isfinite(Z[i]).sum()) for i in range(Z.shape[0])],
                "spliced": [bool(spl.get(int(c), False)) for c in cgrid]}
            print(f"  [{tag} {arm}] peak {np.nanmax(arith):.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
        if rows_out is not None:
            spliced = {f"spliced_{a}": np.array(res["data"][a]["spliced"], dtype=bool)
                       for a in res["data"]}
            np.savez_compressed(rows_out, c=np.array(list(cgrid)), ell=ells,
                                true_c=true_c, clean=clean.astype(np.float32),
                                **rows, **spliced)
            print(f"  wrote {rows_out}", flush=True)
    finally:
        for h in handles:
            h.remove()
    return res


# ─────────────────────────── reference curves ───────────────────────────

def collect_refs(model, tok, widths, n_proses, seed, bin_w, n_boot, device="cuda", bs=8,
                 max_tokens=512, rows_out=None):
    """Clean P(newline) at every post-skip word-end content token of docs wrapped at W, binned
    by char count (bootstrap over documents), plus the decision-window ceiling scalar (mean P_NL
    over reads whose next word overflows W, within 12 chars of the boundary)."""
    import torch
    from common import CONDITION_META, char_counts_from_offsets, read_examples, wrap_text
    REPO = Path(__file__).resolve().parent
    proses = read_examples(REPO / pc.DATA_DIR / f"{COND}.txt")
    rng = np.random.default_rng(seed)
    rng.shuffle(proses)
    break_ids = pc.break_token_ids(tok)
    bset = set(break_ids)
    pad = tok.pad_token_id
    out = {}
    rowdump = {}
    for W in widths:
        docs = []                                                        # per doc: (ids, pos, c, ell)
        for p in proses:
            if len(docs) >= n_proses:
                break
            s = wrap_text(p, W, CONDITION_META[COND]["wrap"])
            if not (s.strip() and "\n" in s):
                continue
            enc = tok(s, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            lab = np.asarray(char_counts_from_offsets(s, offs, KMAX, skip_lines=SKIP_LINES))
            pos, cs, els = [], [], []
            for i in range(len(ids) - 1):
                if lab[i] < 0:
                    continue
                e = offs[i][1]
                if e < len(s) and s[e] not in " \n":                     # keep word-end tokens only
                    continue
                j = i + 1                                                # next word's char length
                while j < len(ids) and (ids[j] in bset or offs[j][1] <= offs[j][0]):
                    j += 1
                if j >= len(ids):
                    continue
                ell = offs[j][1] - offs[j][0]
                if ell <= 0:
                    continue
                pos.append(i)
                cs.append(int(lab[i]))
                els.append(int(ell))
            if pos:
                docs.append((ids, pos, cs, els))
        rec = []                                                         # (doc, c, ell, p)
        for st in range(0, len(docs), bs):
            chunk = docs[st:st + bs]
            ml = max(len(x[0]) for x in chunk)
            B = len(chunk)
            idt = torch.full((B, ml), pad, dtype=torch.long)
            attn = torch.zeros((B, ml), dtype=torch.long)
            for b, (ids, _p, _c, _e) in enumerate(chunk):
                idt[b, :len(ids)] = torch.tensor(ids)
                attn[b, :len(ids)] = 1
            with torch.no_grad():
                lg = model(input_ids=idt.to(device), attention_mask=attn.to(device)).logits
            for b, (ids, pos, cs, els) in enumerate(chunk):
                pr = lg[b, torch.tensor(pos, device=device)].float().softmax(-1)[:, break_ids]
                pr = pr.sum(1).cpu().numpy()
                for c, ell, p in zip(cs, els, pr):
                    rec.append((st + b, c, ell, float(p)))
        doc_i = np.array([r[0] for r in rec])
        c_arr = np.array([r[1] for r in rec])
        ell_arr = np.array([r[2] for r in rec])
        p_arr = np.array([r[3] for r in rec])
        rowdump[f"W{W}_doc"] = doc_i
        rowdump[f"W{W}_c"] = c_arr
        rowdump[f"W{W}_ell"] = ell_arr
        rowdump[f"W{W}_p"] = p_arr.astype(np.float32)
        centers = sorted({(c // bin_w) * bin_w + bin_w // 2 for c in c_arr})
        binof = (c_arr // bin_w) * bin_w + bin_w // 2
        uniq = np.unique(doc_i)
        n_docs_u, n_bins = len(uniq), len(centers)
        S = np.zeros((n_docs_u, n_bins))                                 # per-doc bin sums/counts
        C = np.zeros((n_docs_u, n_bins))
        drow = {d: i for i, d in enumerate(uniq)}
        for di, ct, p in zip(doc_i, binof, p_arr):
            j = centers.index(int(ct))
            S[drow[di], j] += p
            C[drow[di], j] += 1
        tot_c = C.sum(0)
        with np.errstate(invalid="ignore"):
            mean_curve = np.where(tot_c >= 5, S.sum(0) / np.maximum(tot_c, 1), np.nan).tolist()
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_docs_u, n_docs_u)
            sc, cc = S[idx].sum(0), C[idx].sum(0)
            with np.errstate(invalid="ignore"):
                boot.append(np.where(cc >= 5, sc / np.maximum(cc, 1), np.nan))
        boot = np.array(boot)
        lo = np.nanpercentile(boot, 2.5, axis=0)
        hi = np.nanpercentile(boot, 97.5, axis=0)
        over = (c_arr + ell_arr > W) & (c_arr >= W - 12)
        mid = (c_arr > W * 0.3) & (c_arr < W * 0.6)
        out[str(W)] = {"centers": [int(c) for c in centers], "pnl": mean_curve,
                       "ci_lo": lo.tolist(), "ci_hi": hi.tolist(),
                       "ceiling": float(p_arr[over].mean()),
                       "clean_mid": float(p_arr[mid].mean()),
                       "n_docs": int(len(uniq)), "n_reads": int(len(rec))}
        print(f"  [refs W{W}] ceiling {out[str(W)]['ceiling']:.3f} "
              f"mid {out[str(W)]['clean_mid']:.4f} reads {len(rec)}", flush=True)
    if rows_out is not None:
        np.savez_compressed(rows_out, **rowdump)
        print(f"  wrote {rows_out}", flush=True)
    return out


# ─────────────────────────── main ───────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model-key", required=True, choices=list(MODELS))
    ap.add_argument("--configs", required=True,
                    help="semicolon list of layer specs, e.g. '10-14;7;9;16'")
    ap.add_argument("--do-refs", action="store_true")
    ap.add_argument("--save-rows", action="store_true",
                    help="also dump per-read P matrices (rows_{tag}.npz / refs_rows.npz)")
    ap.add_argument("--arm-widths", default=",".join(map(str, ARM_WIDTHS)),
                    help="donor widths for the sheet arms, e.g. '30,40,...,120'")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-proses", type=int, default=96)
    ap.add_argument("--read-frac", type=float, default=0.45)
    ap.add_argument("--c-lo", type=int, default=21)
    ap.add_argument("--c-hi", type=int, default=129)
    ap.add_argument("--c-step", type=int, default=3)
    ap.add_argument("--c-extra", default="",
                    help="extra counts, comma list of values/ranges, e.g. '55-59,85-89,115-119'")
    ap.add_argument("--bin-w", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = MODELS[args.model_key]
    out_dir = OUT_ROOT / cfg["blog"] / "count_steer" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cgrid = list(range(args.c_lo, args.c_hi + 1, args.c_step))
    if 130 not in cgrid:
        cgrid.append(130)
    for part in filter(None, args.c_extra.split(",")):
        if "-" in part:
            lo, hi = part.split("-")
            cgrid.extend(range(int(lo), int(hi) + 1))
        else:
            cgrid.append(int(part))
    cgrid = sorted(set(cgrid))

    model, tok = load_model_generic(cfg["id"], args.gpu)
    print(f"{cfg['label']} loaded on gpu {args.gpu}", flush=True)

    if args.do_refs:
        t0 = time.time()
        refs = collect_refs(model, tok, REF_WIDTHS, args.n_proses, args.seed, args.bin_w,
                            args.n_boot,
                            rows_out=(out_dir / "refs_rows.npz") if args.save_rows else None)
        (out_dir / "refs.json").write_text(json.dumps(
            {"model": cfg["label"], "widths": REF_WIDTHS, "refs": refs}, default=float))
        print(f"wrote {out_dir / 'refs.json'} ({time.time()-t0:.0f}s)", flush=True)

    for spec in args.configs.split(";"):
        spec = spec.strip()
        if not spec:
            continue
        layers = parse_layers(spec)
        tag = f"L{spec}"
        t0 = time.time()
        res = run_config(model, tok, cfg, layers, tag, cgrid, args.alpha, args.window,
                         args.n_proses, args.n_boot, args.seed, args.read_frac,
                         rows_out=(out_dir / f"rows_{tag}.npz") if args.save_rows else None,
                         arm_widths=[int(w) for w in args.arm_widths.split(",")])
        out = out_dir / f"steer_{tag}.json"
        out.write_text(json.dumps(res, default=float))
        print(f"wrote {out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
