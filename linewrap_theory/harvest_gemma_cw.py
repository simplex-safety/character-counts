# Harvest the (c, w) centroids of gemma-2-9b on the documents of make_gemma_corpus.py, under several rules for
# which positions are included, all on identical documents. The documents of each width file are split between
# --num-shards shards by index (document i goes to shard i % num_shards), and each shard takes its first
# --docs-per-width of them; the two shards are two independent halves of the data.
#
# Blog figure built from the output: figure 23 (prep_gemma_frames.py, extract_gemma_frames.py,
# fig_gemma_frames.py), from the condition eric2 at layer 10.
#
# Grouping: each document is one forward pass with BOS first, in batches of --batch-size, right-padded with an
# attention mask. c is the number of characters since the last newline, the current token included, and the
# line index counts the newlines before the token (the first line is line 0); tokens containing a newline are
# never accumulated. A token is a candidate when c >= --min-c, line >= --min-line and c <= w, and the
# conditions (--conds) select among the candidates:
#   eric2  line >= 2 (the figures)      eric3  line >= 3      line5  line >= 5
#   pin3, pin2, pin1                    line >= 3, 2 or 1, at positions whose width interval is pinned (U = L)
#   full                                every candidate (with --min-c 0 --min-line 0, every position)
# Variants: "all" = every selected position; "cap" = the first --cap positions per cell and condition, with the
# documents in random order (an equal-count control). Activations are the outputs of model.model.layers[i]
# (residual stream after block i), summed in float32 on the GPU. Two other groupings of the same positions are
# summed as well: (L + U, c), by the width interval's midpoint, and (wbar, c), by the mean length of the lines
# before the token's own.
#
# Inputs: data/gemma_corpus/width_*.txt (make_gemma_corpus.py).
# Output: data/gemma_cw_harvest/s<shard>/
#   cells.npz                        the occupied (w, c) cells, their counts per condition and variant, and per
#                                    cell the mean line index, U - L, pending flag and position
#   <cond>_<variant>_L<layer>.npy    activation sums (n_cells, d_model), float32
#   cells_mid.npz, cells_wbar.npz, <cond>_mid_L<layer>.npy, <cond>_wbar_L<layer>.npy   the same for the
#                                    (L + U, c) and (wbar, c) groupings
#   meta.json
# --dry-run stops after the CPU pass and prints the cell-count quantiles.
#
# Usage (from the repo root), as run for figure 23 (the original run also harvested layers 11-17 and the other
# conditions, with --cap 160):
#   uv run linewrap_theory/harvest_gemma_cw.py --shard 0 --docs-per-width 1000 --layers 10 --conds eric2
#   uv run linewrap_theory/harvest_gemma_cw.py --shard 1 --docs-per-width 1000 --layers 10 --conds eric2
# One GPU per shard; runtime not recorded.
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import observer_states as R
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=str(HERE / "data" / "gemma_corpus"))
ap.add_argument("--docs-per-width", type=int, default=500)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=2)
ap.add_argument("--layers", default="10,11,12,13,14,15,16,17")
ap.add_argument("--min-c", type=int, default=10); ap.add_argument("--min-line", type=int, default=1)
ap.add_argument("--conds", default="eric3,eric2,pin3,pin2,pin1,line5")
ap.add_argument("--cap", type=int, default=100)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--out", default=str(HERE / "data" / "gemma_cw_harvest"))
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
LAYERS = [int(x) for x in args.layers.split(",")]
CONDS = [c for c in args.conds.split(",") if c]
VARS = ["all", "cap"]
W0, NC = 20, 146          # dense cell id = (w - W0) * NC + c
NW = 146 - W0
HF = "google/gemma-2-9b"
t0 = time.time()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(HF)

def cond_masks(c, dlu, line):
    return {"eric3": line >= 3, "eric2": line >= 2, "pin3": (line >= 3) & (dlu == 0),
            "pin2": (line >= 2) & (dlu == 0), "pin1": (line >= 1) & (dlu == 0), "line5": line >= 5,
            "full": np.ones_like(line, bool)}

# ---------------------------------------------------------------- pass 1 (CPU)
docs = []   # (ids int32, pos int32, cell int32, bits uint16, diag arrays)
files = sorted(Path(args.data_dir).glob("width_*.txt"))
n_docs = 0
for f in files:
    w = int(f.stem.split("_")[1])
    raw = [d.strip() for d in f.read_text().split("\n\n=====\n\n")]
    raw = [d for d in raw if d]
    mine = [d for i, d in enumerate(raw) if i % args.num_shards == args.shard][:args.docs_per_width]
    for doc in mine:
        doc = doc + "\n"
        enc = tok(doc, add_special_tokens=False, return_offsets_mapping=True)
        ids = np.asarray(enc["input_ids"], np.int32); offs = enc["offset_mapping"]
        c_a, L_a, U_a, p_a = R.observer_states(doc, 20, 145)
        is_nl = np.array(["\n" in doc[s:e] for s, e in offs]); ends = np.array([e for _, e in offs])
        pos = np.arange(len(ids)); pool = ~is_nl & (ends > 0)
        e_idx = ends[pool] - 1; line = np.cumsum(is_nl)[pool]
        c, L, U, P = c_a[e_idx], L_a[e_idx], U_a[e_idx], p_a[e_idx]
        keep = (c >= args.min_c) & (line >= args.min_line) & (c <= w)
        c, L, U, P, line, pp = c[keep], L[keep], U[keep], P[keep], line[keep], pos[pool][keep]
        dlu = U - L
        m = cond_masks(c, dlu, line)
        bits = np.zeros(len(c), np.uint16)
        for k, name in enumerate(CONDS):
            bits |= (m[name].astype(np.uint16) << k)            # "all" variant bits 0..5
        cell = ((w - W0) * NC + c).astype(np.int32)
        llen = np.array([len(x) for x in doc.split("\n")[:-1]], dtype=np.float64)     # line lengths of this document
        cum = np.r_[0.0, np.cumsum(llen)]
        wbar = np.where(line >= 1, cum[np.minimum(line, len(llen))] / np.maximum(line, 1), W0)   # mean width of lines 0..line-1
        wbar_r = np.clip(np.round(wbar), W0, 145).astype(np.int64)
        extra = {"mid": ((L + U - 2 * W0) * NC + c).astype(np.int32), "wbar": ((wbar_r - W0) * NC + c).astype(np.int32)}
        docs.append([ids, pp.astype(np.int32), cell, bits, np.c_[line, dlu, P].astype(np.int16), extra])
        n_docs += 1
print(f"pass 1: {n_docs:,} documents, {sum(len(d[1]) for d in docs):,} candidate positions, {time.time()-t0:.0f}s", flush=True)

# cap variant: first-come per (condition, cell) in random document order -> bits 8..13
rng = np.random.default_rng(11 + args.shard)
cnt = np.zeros((len(CONDS), NW * NC), np.int64)
for di in rng.permutation(len(docs)):
    ids, pp, cell, bits, dg, extra = docs[di]
    for k in range(len(CONDS)):
        sel = np.flatnonzero((bits >> k) & 1)
        if sel.size == 0: continue
        cs = cell[sel]; o = np.argsort(cs, kind="stable"); s_ = cs[o]
        first = np.r_[True, s_[1:] != s_[:-1]]
        gstart = np.maximum.accumulate(np.where(first, np.arange(s_.size), 0))
        rank = np.arange(s_.size) - gstart
        acc = rank < (args.cap - cnt[k, s_])
        accepted = sel[o[acc]]
        np.add.at(cnt[k], cs[o[acc]], 1)
        bits[accepted] |= np.uint16(1 << (8 + k))
# counts + diagnostics per condition/variant
cells_all = np.arange(NW * NC)
n = np.zeros((len(CONDS), len(VARS), NW * NC), np.int64)
sum_line = np.zeros_like(n, dtype=np.float64); sum_dlu = np.zeros_like(sum_line); sum_pend = np.zeros_like(sum_line); sum_pos = np.zeros_like(sum_line)
for ids, pp, cell, bits, dg, extra in docs:
    for k in range(len(CONDS)):
        for v, sh in enumerate((k, 8 + k)):
            s = np.flatnonzero((bits >> sh) & 1)
            if s.size == 0: continue
            np.add.at(n[k, v], cell[s], 1); np.add.at(sum_line[k, v], cell[s], dg[s, 0])
            np.add.at(sum_dlu[k, v], cell[s], dg[s, 1]); np.add.at(sum_pend[k, v], cell[s], dg[s, 2]); np.add.at(sum_pos[k, v], cell[s], pp[s])
EXTRA = ["mid", "wbar"]; NMR = (2 * 146 - 2 * W0) * NC
nm = {e: np.zeros((len(CONDS), NMR), np.int64) for e in EXTRA}
m_line, m_dlu, m_pend, m_w, m_w2 = ({e: np.zeros((len(CONDS), NMR)) for e in EXTRA} for _ in range(5))
for ids, pp, cell, bits, dg, extra in docs:
    wdoc = float(cell[0] // NC + W0) if cell.size else 0.0
    for k in range(len(CONDS)):
        s_ = np.flatnonzero((bits >> k) & 1)
        if s_.size == 0: continue
        for e in EXTRA:
            ce = extra[e][s_]
            np.add.at(nm[e][k], ce, 1); np.add.at(m_line[e][k], ce, dg[s_, 0]); np.add.at(m_dlu[e][k], ce, dg[s_, 1]); np.add.at(m_pend[e][k], ce, dg[s_, 2])
            np.add.at(m_w[e][k], ce, wdoc); np.add.at(m_w2[e][k], ce, wdoc ** 2)
occm = {e: nm[e].sum(0) > 0 for e in EXTRA}; cells_m = {e: np.arange(NMR)[occm[e]] for e in EXTRA}
for e in EXTRA: print(f"{cells_m[e].size:,} occupied {e} cells")
occ = (n[:, 0].sum(0) > 0)
cells = cells_all[occ]
print(f"{cells.size:,} occupied (w,c) cells; per-condition cell-count quantiles (all | cap):")
for k, name in enumerate(CONDS):
    for v, vn in enumerate(VARS):
        nn = n[k, v][occ]; nz = nn[nn > 0]
        q = np.percentile(nz, [10, 25, 50, 75, 90]).astype(int) if nz.size else []
        print(f"  {name:6s} {vn:4s} cells>0 {nz.size:6,}  >=64 {(nz>=64).sum():6,}  >=128 {(nz>=128).sum():6,}  positions {nn.sum():10,}  q10/25/50/75/90 {q}", flush=True)
out = Path(args.out) / f"s{args.shard}"
out.mkdir(parents=True, exist_ok=True)
meta = dict(conds=CONDS, vars=VARS, layers=LAYERS, W0=W0, NC=NC, min_c=args.min_c, min_line=args.min_line, cap=args.cap,
            docs_per_width=args.docs_per_width, shard=args.shard, num_shards=args.num_shards, n_docs=n_docs)
for e in EXTRA:
    o_, nn_ = occm[e], np.maximum(nm[e][:, occm[e]], 1); coord = cells_m[e] // NC + (2 * W0 if e == "mid" else W0)
    np.savez(out / f"cells_{e}.npz", cells=cells_m[e], coord=coord, c=cells_m[e] % NC, n=nm[e][:, o_], mean_line=m_line[e][:, o_] / nn_, mean_dlu=m_dlu[e][:, o_] / nn_,
             frac_pend=m_pend[e][:, o_] / nn_, mean_w=m_w[e][:, o_] / nn_, sd_w=np.sqrt(np.maximum(m_w2[e][:, o_] / nn_ - (m_w[e][:, o_] / nn_) ** 2, 0)))
np.savez(out / "cells.npz", cells=cells, w=cells // NC + W0, c=cells % NC, n=n[:, :, occ],
         mean_line=sum_line[:, :, occ] / np.maximum(n[:, :, occ], 1), mean_dlu=sum_dlu[:, :, occ] / np.maximum(n[:, :, occ], 1),
         frac_pend=sum_pend[:, :, occ] / np.maximum(n[:, :, occ], 1), mean_pos=sum_pos[:, :, occ] / np.maximum(n[:, :, occ], 1))
json.dump(meta, open(out / "meta.json", "w"), indent=1)
if args.dry_run: sys.exit(0)

# ---------------------------------------------------------------- pass 2 (GPU)
import torch
from transformers import AutoModelForCausalLM
dev = args.device
model = AutoModelForCausalLM.from_pretrained(HF, device_map={"": dev}, torch_dtype=torch.bfloat16).eval()
keep_n = max(LAYERS) + 1
model.model.layers = model.model.layers[:keep_n]; model.config.num_hidden_layers = keep_n
decoder = model.get_decoder(); D = model.config.hidden_size
sel_t = {"t": None}; acts = {}
def mk(l):
    def fn(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        acts[l] = h.reshape(-1, D).index_select(0, sel_t["t"]).float()
    return fn
hooks = [model.model.layers[l].register_forward_hook(mk(l)) for l in LAYERS]
# dense-row accumulators over occupied cells only
row_of = np.full(NW * NC, -1, np.int64); row_of[cells] = np.arange(cells.size)
row_of_t = torch.as_tensor(row_of, device=dev)
acc = {(k, v): {l: torch.zeros((cells.size, D), dtype=torch.float32, device=dev) for l in LAYERS} for k in range(len(CONDS)) for v in range(len(VARS))}
acc_n = {(k, v): torch.zeros(cells.size, dtype=torch.float64, device=dev) for k in range(len(CONDS)) for v in range(len(VARS))}
rowm_of_t = {}; accm = {}; accm_n = {}
for e in EXTRA:
    r_ = np.full(NMR, -1, np.int64); r_[cells_m[e]] = np.arange(cells_m[e].size); rowm_of_t[e] = torch.as_tensor(r_, device=dev)
    accm[e] = {k: {l: torch.zeros((cells_m[e].size, D), dtype=torch.float32, device=dev) for l in LAYERS} for k in range(len(CONDS))}
    accm_n[e] = {k: torch.zeros(cells_m[e].size, dtype=torch.float64, device=dev) for k in range(len(CONDS))}
print(f"accumulators {(sum(a.numel()*4 for d in acc.values() for a in d.values()) + sum(a.numel()*4 for ee in accm.values() for d in ee.values() for a in d.values()))/1e9:.1f} GB on {dev}; model truncated to {keep_n} blocks", flush=True)
order = np.argsort([len(d[0]) for d in docs], kind="stable"); pad = tok.pad_token_id or 0
BOS = tok.bos_token_id
from tqdm import tqdm
for s0 in tqdm(range(0, len(order), args.batch_size), mininterval=30):
    batch = [docs[i] for i in order[s0:s0 + args.batch_size]]
    T = max(len(b[0]) for b in batch) + 1
    inp = np.full((len(batch), T), pad, np.int64); att = np.zeros((len(batch), T), np.int64); flat = []
    for bi, (ids, pp, cell, bits, dg, extra) in enumerate(batch):
        inp[bi, 0] = BOS; inp[bi, 1:len(ids) + 1] = ids; att[bi, :len(ids) + 1] = 1
        flat.append(bi * T + pp + 1)
    sel_t["t"] = torch.as_tensor(np.concatenate(flat), device=dev, dtype=torch.long)
    with torch.no_grad():
        decoder(torch.as_tensor(inp, device=dev), attention_mask=torch.as_tensor(att, device=dev), use_cache=False)
    cell_b = torch.as_tensor(np.concatenate([b[2] for b in batch]), device=dev, dtype=torch.long)
    bits_b = torch.as_tensor(np.concatenate([b[3] for b in batch]).astype(np.int32), device=dev)
    rows_all = row_of_t[cell_b]
    for e in EXTRA:
        rowsm_all = rowm_of_t[e][torch.as_tensor(np.concatenate([b[5][e] for b in batch]), device=dev, dtype=torch.long)]
        for k in range(len(CONDS)):
            mm = ((bits_b >> k) & 1).bool()
            if bool(mm.any()):
                rm = rowsm_all[mm]
                for l in LAYERS: accm[e][k][l].index_add_(0, rm, acts[l][mm])
                accm_n[e][k].index_add_(0, rm, torch.ones(rm.numel(), dtype=torch.float64, device=dev))
    for k in range(len(CONDS)):
        for v, sh in enumerate((k, 8 + k)):
            m = ((bits_b >> sh) & 1).bool()
            if not bool(m.any()): continue
            rows = rows_all[m]
            for l in LAYERS:
                acc[(k, v)][l].index_add_(0, rows, acts[l][m])
            acc_n[(k, v)].index_add_(0, rows, torch.ones(rows.numel(), dtype=torch.float64, device=dev))
    acts.clear()
for h in hooks: h.remove()
for e in EXTRA:
    for k, name in enumerate(CONDS):
        gotm = accm_n[e][k].cpu().numpy().astype(np.int64)
        if np.abs(gotm - nm[e][k][occm[e]]).sum(): print(f"WARNING {name}/{e}: count mismatch {np.abs(gotm - nm[e][k][occm[e]]).sum()}")
        for l in LAYERS: np.save(out / f"{name}_{e}_L{l}.npy", accm[e][k][l].cpu().numpy())
for k, name in enumerate(CONDS):
    for v, vn in enumerate(VARS):
        got = acc_n[(k, v)].cpu().numpy().astype(np.int64); exp = n[k, v][occ]
        if np.abs(got - exp).sum(): print(f"WARNING {name}/{vn}: count mismatch {np.abs(got-exp).sum()}")
        for l in LAYERS:
            np.save(out / f"{name}_{vn}_L{l}.npy", acc[(k, v)][l].cpu().numpy())
print(f"DONE shard {args.shard} in {time.time()-t0:.0f}s", flush=True)
