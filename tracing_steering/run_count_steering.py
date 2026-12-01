# Width-conditioned count steering in Gemma-2-9B, with the model's attention to newline tokens
# optionally masked out.
#
# Same experiment as blog_count_steer.py (Gemma-2-9B, English wrapped at width 90, additive rank-8 sheet
# patch at layers 10-14, arms w' = 30..120 + pooled + norm-matched random), plus one knob: at a chosen
# set of layers, queries are forbidden from attending to any *previous* newline token (a token attends to
# itself as usual). Newline tokens = every token whose decoded text starts with "\n" (the same set used
# for the P(newline) readout).
#
# The question it answers: the w' = 120 arm shows a secondary bump where the injected count reaches the
# documents' true width (c* ~ 90, r* = 30). If that bump comes from the model still reading the width
# evidence at previous newline tokens, it should shrink when the read token cannot attend to them.
#
# Two mask scopes (--mask-scope):
#   read     "prefill, then mask": every context token is processed with normal attention; only the
#            query at the READ position (the token whose P(newline) we record) is forbidden from
#            attending to newline keys.  Cuts the direct newline -> read-token pathway and nothing
#            else.
#   all      every query at the masked layers is forbidden from attending to earlier newline tokens
#            (a token still attends to itself), so the context representations change too.
#
# Mask layers (--mask-layers):
#   none     unmasked: the reproduction of blog_count_steer.py's run
#   0-41     all layers
#   10-41    from the first patched layer on: the early count computation is intact
#   15-41    only after the patched band
#
# Implementation: a pre-hook on the top-level model records the batch's newline positions; a pre-
# hook on each masked layer's self_attn edits the attention mask it receives (bool sdpa mask, float
# eager mask, or None = build one).  For the read scope the read positions are recorded by a thin
# wrapper around boundary_steer.pnl_at().  The steering code of blog_count_steer.py is otherwise
# imported unchanged.  The true-width reference curves under the read scope are collected one read
# position per sequence (collect_refs_single_read), so they have exactly the same semantics as the
# steered reads.
#
# Needs data/english.txt and the width-conditioned means of harvest_width_count_means.py.
# Writes data/results/<tag>/.
#
# Usage (from the repo root), the two variants the post shows:
#   uv run tracing_steering/run_count_steering.py --gpu 0 --mask-scope all  --mask-layers none --tag none
#   uv run tracing_steering/run_count_steering.py --gpu 0 --tag none --mask-scope all --only-random-nm
#   uv run tracing_steering/run_count_steering.py --gpu 0 --mask-scope read --mask-layers 0-41 --tag rd_all

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import blog_count_steer as bcs  # noqa: E402
import boundary_steer as bst  # noqa: E402
import patch_common as pc  # noqa: E402
from harvest_width_count_means import load_model_generic  # noqa: E402

# the prose corpus (README, "Data")
assert (HERE / "data" / "english.txt").exists(), "tracing_steering/data/english.txt is missing (README, Data)"

MODEL_ID = "google/gemma-2-9b"
WXK_ROOT = HERE / "data" / "cache" / "gemma-2-9b" / "width_count_means"
BAND = [10, 11, 12, 13, 14]
ARM_WIDTHS = [30, 40, 50, 60, 70, 80, 90, 100, 110, 120]


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec in ("none", ""):
        return []
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted({L for L in out if 0 <= L < n_layers})


class NewlineAttentionMasker:
    """Forbid attention to previous newline tokens at the given decoder layers."""

    def __init__(self, model, break_ids, layers, device, scope="all", which="all"):
        import torch
        assert scope in ("all", "read")
        assert which in ("all", "last", "older")             # which newline keys to hide (read scope)
        self.scope = scope
        self.which = which
        self.enabled = False
        self.layers = list(layers)
        self.state = None                                   # (is_nl [B,T] bool, pad [B,T] bool)
        self.read_pos = None                                # [B] long, read scope only
        self.n_calls = 0
        lookup = torch.zeros(model.config.vocab_size, dtype=torch.bool, device=device)
        lookup[torch.tensor(break_ids, device=device)] = True
        self.lookup = lookup
        self.handles = [model.register_forward_pre_hook(self._top_hook, with_kwargs=True)]
        for L in self.layers:
            attn = model.model.layers[L].self_attn
            self.handles.append(attn.register_forward_pre_hook(self._attn_hook, with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()

    def _top_hook(self, module, args, kwargs):
        if not self.enabled:
            return None
        import torch
        ids = kwargs.get("input_ids", args[0] if args else None)
        pad = kwargs.get("attention_mask")
        is_nl = self.lookup[ids]
        pad = pad.bool() if pad is not None else torch.ones_like(is_nl)
        self.state = (is_nl, pad)
        return None

    def _blocked(self, T, device):
        """[B,1,T,T] bool: True where query i must NOT see key j (j a newline, j != i).
        scope 'all': every query row; scope 'read': only the row of the read position."""
        import torch
        is_nl, _pad = self.state
        B = is_nl.shape[0]
        eye = torch.eye(T, dtype=torch.bool, device=device)
        if self.scope == "all":
            return (is_nl[:, None, :] & ~eye[None]).unsqueeze(1)
        if self.read_pos is None:
            raise RuntimeError("read-scope masking needs the read positions (masker.read_pos)")
        rp = self.read_pos.to(device)
        rows = torch.zeros(B, T, dtype=torch.bool, device=device)
        rows[torch.arange(B, device=device), rp] = True
        keys = is_nl
        if self.which != "all":                              # most recent newline before the read
            pos = torch.arange(T, device=device)
            before = is_nl & (pos[None, :] < rp[:, None])
            last = torch.where(before, pos[None, :], torch.full_like(before, -1, dtype=torch.long)).max(1).values
            is_last = pos[None, :] == last[:, None]
            keys = is_last if self.which == "last" else (is_nl & ~is_last)
        return (rows[:, :, None] & keys[:, None, :] & ~eye[None]).unsqueeze(1)

    def _attn_hook(self, module, args, kwargs):
        if not self.enabled or self.state is None:
            return None
        import torch
        am = kwargs.get("attention_mask", None)
        hs = kwargs.get("hidden_states", args[0] if args else None)
        B, T = hs.shape[:2]
        blocked = self._blocked(T, hs.device)
        if am is None:                                      # sdpa causal skip — build the mask
            is_nl, pad = self.state
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=hs.device))
            allowed = causal[None, None] & pad[:, None, None, :] & ~blocked
            kwargs["attention_mask"] = allowed
        elif am.dtype == torch.bool:
            kwargs["attention_mask"] = am & ~blocked
        else:                                               # additive float mask (eager)
            kwargs["attention_mask"] = am.masked_fill(blocked, torch.finfo(am.dtype).min)
        self.n_calls += 1
        return args, kwargs


def install_pnl_at_wrapper(masker):
    """Record the read positions for the read-scope mask around every pnl_at() call.  Both
    boundary_steer.pnl_at and the name blog_count_steer imported are replaced."""
    orig = bst.pnl_at

    def pnl_at_masked(model, ids, attn, tpos, break_ids, device):
        masker.read_pos = tpos
        try:
            return orig(model, ids, attn, tpos, break_ids, device)
        finally:
            masker.read_pos = None
    bst.pnl_at = pnl_at_masked
    bcs.pnl_at = pnl_at_masked
    return pnl_at_masked


def collect_refs_single_read(model, tok, widths, n_proses, seed, bin_w, n_boot, pnl_at,
                             device="cuda", bs=16, max_tokens=512, lines=(4, 5, 6), rows_out=None):
    """Clean P(newline) of documents truly wrapped at W, read ONE position per sequence (every
    word-end content token on `lines`, each as its own row) so the read-scope mask applies exactly
    as in the steering runs.  Same document order / summary fields as blog_count_steer.collect_refs
    (curve binned by char count with a document bootstrap, decision-window ceiling, clean_mid)."""
    import torch
    from common import CONDITION_META, char_counts_from_offsets, read_examples, wrap_text
    proses = read_examples(HERE / pc.DATA_DIR / f"{bcs.COND}.txt")
    rng = np.random.default_rng(seed)
    rng.shuffle(proses)
    break_ids = pc.break_token_ids(tok)
    bset = set(break_ids)
    pad = tok.pad_token_id
    out, rowdump = {}, {}
    for W in widths:
        rows = []                                                        # (doc, ids, pos, c, ell)
        n_docs = 0
        for p in proses:
            if n_docs >= n_proses:
                break
            s = wrap_text(p, W, CONDITION_META[bcs.COND]["wrap"])
            if not (s.strip() and "\n" in s):
                continue
            enc = tok(s, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            lab = np.asarray(char_counts_from_offsets(s, offs, bst.KMAX, skip_lines=bcs.SKIP_LINES))
            found = False
            for i in range(len(ids) - 1):
                if lab[i] < 0:
                    continue
                e = offs[i][1]
                if e < len(s) and s[e] not in " \n":                     # word-end tokens only
                    continue
                if (s.count("\n", 0, offs[i][0]) + 1) not in lines:
                    continue
                j = i + 1
                while j < len(ids) and (ids[j] in bset or offs[j][1] <= offs[j][0]):
                    j += 1
                if j >= len(ids):
                    continue
                ell = offs[j][1] - offs[j][0]
                if ell <= 0:
                    continue
                rows.append((n_docs, ids, i, int(lab[i]), int(ell)))
                found = True
            if found:
                n_docs += 1
        rec = []
        for st in range(0, len(rows), bs):
            chunk = rows[st:st + bs]
            ml = max(len(r[1]) for r in chunk)
            B = len(chunk)
            idt = torch.full((B, ml), pad, dtype=torch.long)
            attn = torch.zeros((B, ml), dtype=torch.long)
            tpos = torch.zeros(B, dtype=torch.long)
            for b, (_d, ids, pos, _c, _e) in enumerate(chunk):
                idt[b, :len(ids)] = torch.tensor(ids)
                attn[b, :len(ids)] = 1
                tpos[b] = pos
            pn = pnl_at(model, idt, attn, tpos, break_ids, device).cpu().numpy()
            for (d, _ids, _pos, c, ell), pv in zip(chunk, pn):
                rec.append((d, c, ell, float(pv)))
        doc_i = np.array([r[0] for r in rec])
        c_arr = np.array([r[1] for r in rec])
        ell_arr = np.array([r[2] for r in rec])
        p_arr = np.array([r[3] for r in rec])
        rowdump[f"W{W}_doc"], rowdump[f"W{W}_c"] = doc_i, c_arr
        rowdump[f"W{W}_ell"], rowdump[f"W{W}_p"] = ell_arr, p_arr.astype(np.float32)
        centers = sorted({(c // bin_w) * bin_w + bin_w // 2 for c in c_arr})
        binof = (c_arr // bin_w) * bin_w + bin_w // 2
        uniq = np.unique(doc_i)
        S = np.zeros((len(uniq), len(centers)))
        C = np.zeros_like(S)
        drow = {d: i for i, d in enumerate(uniq)}
        for di, ct, pv in zip(doc_i, binof, p_arr):
            S[drow[di], centers.index(int(ct))] += pv
            C[drow[di], centers.index(int(ct))] += 1
        tot_c = C.sum(0)
        with np.errstate(invalid="ignore"):
            mean_curve = np.where(tot_c >= 5, S.sum(0) / np.maximum(tot_c, 1), np.nan).tolist()
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(uniq), len(uniq))
            sc, cc = S[idx].sum(0), C[idx].sum(0)
            with np.errstate(invalid="ignore"):
                boot.append(np.where(cc >= 5, sc / np.maximum(cc, 1), np.nan))
        boot = np.array(boot)
        over = (c_arr + ell_arr > W) & (c_arr >= W - 12)
        mid = (c_arr > W * 0.3) & (c_arr < W * 0.6)
        out[str(W)] = {"centers": [int(c) for c in centers], "pnl": mean_curve,
                       "ci_lo": np.nanpercentile(boot, 2.5, axis=0).tolist(),
                       "ci_hi": np.nanpercentile(boot, 97.5, axis=0).tolist(),
                       "ceiling": float(p_arr[over].mean()) if over.any() else float("nan"),
                       "clean_mid": float(p_arr[mid].mean()) if mid.any() else float("nan"),
                       "n_docs": int(len(uniq)), "n_reads": int(len(rec)), "lines": list(lines),
                       "single_read": True}
        print(f"  [refs W{W} single-read] ceiling {out[str(W)]['ceiling']:.3f} "
              f"mid {out[str(W)]['clean_mid']:.4f} reads {len(rec)}", flush=True)
    if rows_out is not None:
        np.savez_compressed(rows_out, **rowdump)
    return out


def eval_arm_add_normmatched(model, batches, break_ids, layers, patchers, Ptgt, avtgt, Pref, avref,
                             cgrid, alpha, dmodel, device, dirs):
    """blog_count_steer.eval_arm_add with the per-token delta replaced by a FIXED random unit
    direction (one per layer) scaled to the delta's norm: a norm-matched random control.  The
    'random' arm of blog_count_steer.py projects the pooled targets onto a random rank-8 subspace
    instead, which keeps only 2-4% of the vector's length, so it is not norm-matched."""
    import torch
    KMAX = bst.KMAX
    n_total = sum(b[0].shape[0] for b in batches)
    z_rows = []
    for c in cgrid:
        rows = []
        for (ids, attn, tpos, widx, wcnt, _ell) in batches:
            B, T = ids.shape
            true_t = wcnt.to(device)
            tgt = wcnt.numpy() + (c - wcnt[:, -1].numpy())[:, None]
            tgt_t = torch.tensor(tgt, device=device)
            valid = (tgt_t >= 0) & (tgt_t <= KMAX) & (true_t >= 0) & (true_t <= KMAX)
            tgt_c = tgt_t.clamp(0, KMAX)
            true_c = true_t.clamp(0, KMAX)
            for L in layers:
                v = valid & avtgt[L][tgt_c] & avref[L][true_c]
                delta = alpha * (Ptgt[L][tgt_c] - Pref[L][true_c])       # [B,window,d]
                delta = dirs[L][None, None, :] * delta.norm(dim=-1, keepdim=True)
                delta = torch.where(v.unsqueeze(-1), delta, torch.zeros_like(delta))
                wbuf = torch.zeros(B, T, dmodel, device=device)
                widx_d = widx.to(device)
                wbuf.scatter_(1, widx_d.unsqueeze(-1).expand(-1, -1, dmodel), delta)
                wmask = torch.zeros(B, T, dtype=torch.bool, device=device)
                wmask.scatter_(1, widx_d, v)
                pm = patchers[L]
                pm.U = None
                pm.w = wbuf
                pm.mask = wmask
                pm.on = True
            lastvalid = (valid & avtgt[layers[0]][tgt_c]
                         & avref[layers[0]][true_c])[:, -1].cpu().numpy()
            pn = bst.pnl_at(model, ids, attn, tpos, break_ids, device).cpu().numpy()
            for pm in patchers.values():
                pm.on = False
            pn[~lastvalid] = np.nan
            rows.append(pn)
        z_rows.append(bst.logit(np.concatenate(rows)))
    return np.array(z_rows)


def add_random_nm_arm(model, tok, cfg, layers, tag, cgrid, alpha, window, n_proses, n_boot, seed,
                      read_frac, out_dir):
    """Compute the norm-matched random arm under the current mask and append it to an existing
    results/<tag>/{steer_<tag>.json, rows_<tag>.npz} (arm name 'random_nm')."""
    import torch
    device = "cuda"
    break_ids = pc.break_token_ids(tok)
    rng = np.random.default_rng(seed)
    dmodel = model.config.hidden_size
    geo = bcs.load_geometry(cfg["wxk"], layers, [bcs.W_R])
    U_g = {L: geo[L]["U"].to(device) for L in layers}
    Ppool = {L: bcs.proj_table(U_g[L], geo[L]["pooled"], device) for L in layers}
    dirs = {}
    for L in layers:
        g = torch.Generator().manual_seed(seed + 7919 * L)
        r = torch.randn(dmodel, generator=g)
        dirs[L] = (r / r.norm()).to(device)
    patchers = {L: pc.Patcher() for L in layers}
    handles = [model.model.layers[L].register_forward_hook(patchers[L].hook) for L in layers]
    try:
        batches = bst.build_read_batches(tok, bcs.COND, bcs.W_R, n_proses, window, read_frac)
        true_c = np.concatenate([b[4][:, -1].numpy() for b in batches])
        rows_path = out_dir / f"rows_{tag}.npz"
        json_path = out_dir / f"steer_{tag}.json"
        old = dict(np.load(rows_path))
        assert np.array_equal(old["true_c"], true_c), "read set differs from the saved run"
        assert np.array_equal(old["c"], np.array(list(cgrid))), "c grid differs from the saved run"
        t0 = time.time()
        Z = eval_arm_add_normmatched(model, batches, break_ids, layers, patchers,
                                     {L: Ppool[L][0] for L in layers}, {L: Ppool[L][1] for L in layers},
                                     {L: Ppool[L][0] for L in layers}, {L: Ppool[L][1] for L in layers},
                                     cgrid, alpha, dmodel, device, dirs)
        P = bst.sigmoid(Z)
        arith = np.nanmean(P, axis=1)
        N = Z.shape[1]
        boot = np.array([np.nanmean(P[:, rng.integers(0, N, N)], axis=1) for _ in range(n_boot)])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        res = json.loads(json_path.read_text())
        res["data"]["random_nm"] = {
            "pnl": arith.tolist(), "ci_lo": lo.tolist(), "ci_hi": hi.tolist(),
            "z": np.nanmean(Z, axis=1).tolist(),
            "n_valid": [int(np.isfinite(Z[i]).sum()) for i in range(Z.shape[0])],
            "spliced": [False] * len(cgrid),
            "note": "fixed random unit direction per layer, scaled to the pooled delta's norm"}
        json_path.write_text(json.dumps(res, default=float))
        old["P_random_nm"] = P.astype(np.float32)
        old["spliced_random_nm"] = np.zeros(len(cgrid), dtype=bool)
        np.savez_compressed(rows_path, **old)
        print(f"  [{tag} random_nm] peak {np.nanmax(arith):.3f} ({time.time()-t0:.0f}s); "
              f"appended to {json_path.name} and {rows_path.name}", flush=True)
    finally:
        for h in handles:
            h.remove()


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--mask-layers", default="none",
                    help="'none', or layer spec like '0-41', '10-41', '15-41', '10-14'")
    ap.add_argument("--mask-scope", required=True, choices=["all", "read"],
                    help="all = every query; read = only the read position's query (prefill unmasked)")
    ap.add_argument("--mask-newlines", default="all", choices=["all", "last", "older"],
                    help="read scope only: hide all newline keys, only the most recent newline before "
                         "the read position, or only the older ones")
    ap.add_argument("--tag", required=True, help="data/results/<tag>/")
    ap.add_argument("--layers", default="10-14", help="patched (steered) layers")
    ap.add_argument("--arm-widths", default=",".join(map(str, ARM_WIDTHS)))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-proses", type=int, default=96)
    ap.add_argument("--read-frac", type=float, default=0.45)
    ap.add_argument("--c-lo", type=int, default=3)
    ap.add_argument("--c-hi", type=int, default=129)
    ap.add_argument("--c-step", type=int, default=3)
    ap.add_argument("--bin-w", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-refs", action="store_true")
    ap.add_argument("--no-pooled-random", action="store_true",
                    help="drop the pooled / random arms (saves ~40%% of the forward passes)")
    ap.add_argument("--attn-impl", default=None, help="e.g. eager / sdpa (default: library default)")
    ap.add_argument("--only-random-nm", action="store_true",
                    help="append the norm-matched random arm to an existing data/results/<tag>/ run")
    args = ap.parse_args()

    out_dir = HERE / "data" / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cgrid = list(range(args.c_lo, args.c_hi + 1, args.c_step))
    if 130 not in cgrid:
        cgrid.append(130)
    cgrid = sorted(set(cgrid))

    model, tok = load_model_generic(MODEL_ID, args.gpu)
    if args.attn_impl:
        model.config._attn_implementation = args.attn_impl
    import torch
    import transformers
    device = "cuda"
    n_layers = model.config.num_hidden_layers
    mask_layers = parse_layers(args.mask_layers, n_layers)
    break_ids = pc.break_token_ids(tok)
    masker = NewlineAttentionMasker(model, break_ids, mask_layers, device, scope=args.mask_scope,
                                    which=args.mask_newlines)
    masker.enabled = bool(mask_layers)
    pnl_at = install_pnl_at_wrapper(masker)
    print(f"Gemma-2-9b loaded on gpu {args.gpu}; attn={model.config._attn_implementation}; "
          f"newline attention masked at layers {mask_layers or 'none'} (scope {args.mask_scope}); "
          f"{len(break_ids)} newline-initial vocab tokens", flush=True)

    meta = {"model": MODEL_ID, "tag": args.tag, "mask_layers": mask_layers,
            "mask_spec": args.mask_layers, "mask_scope": args.mask_scope,
            "mask_newlines": args.mask_newlines, "steer_layers": args.layers,
            "attn_implementation": model.config._attn_implementation,
            "transformers": transformers.__version__, "torch": torch.__version__,
            "wxk_cache": str(WXK_ROOT), "n_break_ids": len(break_ids),
            "code_rev": git_rev(HERE), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not args.only_random_nm:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    cfg = {"id": MODEL_ID, "label": "Gemma-2-9b", "wxk": str(WXK_ROOT), "blog": "gemma"}

    if args.only_random_nm:
        layers = parse_layers(args.layers, n_layers)
        add_random_nm_arm(model, tok, cfg, layers, f"L{args.layers}", cgrid, args.alpha, args.window,
                          args.n_proses, args.n_boot, args.seed, args.read_frac, out_dir)
        return

    if not args.skip_refs:
        t0 = time.time()
        if args.mask_scope == "read" and mask_layers:
            refs = collect_refs_single_read(model, tok, bcs.REF_WIDTHS, args.n_proses, args.seed,
                                            args.bin_w, args.n_boot, pnl_at,
                                            rows_out=out_dir / "refs_rows.npz")
        else:
            refs = bcs.collect_refs(model, tok, bcs.REF_WIDTHS, args.n_proses, args.seed,
                                    args.bin_w, args.n_boot, rows_out=out_dir / "refs_rows.npz")
        (out_dir / "refs.json").write_text(json.dumps(
            {"model": cfg["label"], "widths": bcs.REF_WIDTHS, "mask_layers": mask_layers,
             "mask_scope": args.mask_scope, "refs": refs}, default=float))
        print(f"refs done ({time.time()-t0:.0f}s); masker calls so far {masker.n_calls}",
              flush=True)

    layers = parse_layers(args.layers, n_layers)
    tag = f"L{args.layers}"
    arm_widths = [int(w) for w in args.arm_widths.split(",")]
    t0 = time.time()
    if args.no_pooled_random:
        # monkeypatch: run_config always adds pooled+random; drop them by wrapping eval
        _orig = bcs.eval_arm_add

        def _skip(model_, batches, break_ids_, layers_, patchers, Ptgt, avtgt, Pref, avref,
                  cgrid_, alpha, dmodel, device_, c_max=None):
            if c_max is None:                                   # pooled / random arms
                n_total = sum(b[0].shape[0] for b in batches)
                return np.full((len(cgrid_), n_total), np.nan)
            return _orig(model_, batches, break_ids_, layers_, patchers, Ptgt, avtgt, Pref,
                         avref, cgrid_, alpha, dmodel, device_, c_max=c_max)
        bcs.eval_arm_add = _skip
    res = bcs.run_config(model, tok, cfg, layers, tag, cgrid, args.alpha, args.window,
                         args.n_proses, args.n_boot, args.seed, args.read_frac,
                         rows_out=out_dir / f"rows_{tag}.npz", arm_widths=arm_widths)
    res["mask_layers"] = mask_layers
    res["mask_spec"] = args.mask_layers
    res["mask_scope"] = args.mask_scope
    res["mask_newlines"] = args.mask_newlines
    (out_dir / f"steer_{tag}.json").write_text(json.dumps(res, default=float))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["masker_calls"] = masker.n_calls
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out_dir / f'steer_{tag}.json'} ({time.time()-t0:.0f}s); "
          f"masker attn-hook calls {masker.n_calls}", flush=True)


if __name__ == "__main__":
    main()
