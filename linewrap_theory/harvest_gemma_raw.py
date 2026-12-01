# Sample raw (not averaged) residual stream activations of gemma-2-9b at one layer: --sample positions drawn
# uniformly without replacement (seed --seed) from the first --docs-per-width documents of every width of
# make_gemma_corpus.py, under the figures' position rule (line >= --min-line, c >= --min-c, c <= w; tokens
# containing a newline are left out), with each position's labels. With a fixed seed and document order, every
# layer gets the same positions.
#
# Blog figure built from the output: figure 23 (prep_gemma_frames.py, extract_gemma_frames.py,
# fig_gemma_frames.py).
#
# Each document is one forward pass with BOS first, in batches of --batch-size, right-padded with an attention
# mask; the activation is the output of model.model.layers[layer], stored as float16.
#
# Inputs: data/gemma_corpus/width_*.txt (make_gemma_corpus.py).
# Output: data/raw_L<layer>.npz (with other --min-c / --min-line: data/raw_full_L<layer>.npz)
#   acts (n, 3584) float16, and per position w, c, line, L, U, pend, tok (token id), tok_len (characters),
#   doc, pos
#
# Usage (from the repo root), as run for figure 23:
#   uv run linewrap_theory/harvest_gemma_raw.py --layer 10
# One GPU; runtime not recorded.
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import observer_states as R
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=str(HERE / "data" / "gemma_corpus")); ap.add_argument("--docs-per-width", type=int, default=60)
ap.add_argument("--layer", type=int, default=10); ap.add_argument("--min-c", type=int, default=10); ap.add_argument("--min-line", type=int, default=2); ap.add_argument("--sample", type=int, default=60000); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
HF = "google/gemma-2-9b"; LAYER = args.layer; MINC = args.min_c; MINLINE = args.min_line
if args.out is None: args.out = str(HERE / "data" / (f"raw_L{LAYER}.npz" if (MINC, MINLINE) == (10, 2) else f"raw_full_L{LAYER}.npz"))
tok = AutoTokenizer.from_pretrained(HF); t0 = time.time()
docs = []; cand = 0
for f in sorted(Path(args.data_dir).glob("width_*.txt")):
    w = int(f.stem.split("_")[1]); raw = [d.strip() for d in f.read_text().split("\n\n=====\n\n")]; raw = [d for d in raw if d][:args.docs_per_width]
    for di, doc in enumerate(raw):
        doc = doc + "\n"; enc = tok(doc, add_special_tokens=False, return_offsets_mapping=True)
        ids = np.asarray(enc["input_ids"], np.int32); offs = enc["offset_mapping"]
        c_a, L_a, U_a, p_a = R.observer_states(doc, 20, 145)
        is_nl = np.array(["\n" in doc[s:e] for s, e in offs]); ends = np.array([e for _, e in offs]); starts = np.array([s for s, _ in offs])
        pos = np.arange(len(ids)); pool = ~is_nl & (ends > 0); e_idx = ends[pool] - 1; line = np.cumsum(is_nl)[pool]
        c, L, U, P = c_a[e_idx], L_a[e_idx], U_a[e_idx], p_a[e_idx]
        keep = (c >= MINC) & (line >= MINLINE) & (c <= w)
        pp = pos[pool][keep]; tl = (ends[pool] - starts[pool])[keep]
        meta = np.c_[np.full(keep.sum(), w), c[keep], line[keep], L[keep], U[keep], P[keep].astype(int), ids[pp], tl, np.full(keep.sum(), len(docs)), pp].astype(np.int32)
        docs.append((ids, meta)); cand += keep.sum()
print(f"pass 1: {len(docs):,} docs, {cand:,} candidate positions, {time.time()-t0:.0f}s", flush=True)
# uniform sample of positions
rng = np.random.default_rng(args.seed); take = np.sort(rng.choice(cand, min(args.sample, cand), replace=False))
offsets = np.r_[0, np.cumsum([m.shape[0] for _, m in docs])]
sel_per_doc = []
for di in range(len(docs)):
    s = take[(take >= offsets[di]) & (take < offsets[di + 1])] - offsets[di]; sel_per_doc.append(s)
META = np.concatenate([docs[di][1][sel_per_doc[di]] for di in range(len(docs)) if sel_per_doc[di].size]); N = META.shape[0]
print(f"sampled {N:,} positions from {sum(1 for s in sel_per_doc if s.size):,} docs", flush=True)
dev = args.device
model = AutoModelForCausalLM.from_pretrained(HF, device_map={"": dev}, torch_dtype=torch.bfloat16).eval()
model.model.layers = model.model.layers[:LAYER + 1]; model.config.num_hidden_layers = LAYER + 1; decoder = model.get_decoder(); D = model.config.hidden_size
sel_t = {"t": None}; got = {}
def hook(mod, inp, outp):
    h = outp[0] if isinstance(outp, tuple) else outp; got["a"] = h.reshape(-1, D).index_select(0, sel_t["t"]).float().cpu().numpy()
model.model.layers[LAYER].register_forward_hook(hook)
ACT = np.zeros((N, D), np.float16); order = [di for di in np.argsort([len(d[0]) for d in docs]) if sel_per_doc[di].size]; pad = tok.pad_token_id or 0; BOS = tok.bos_token_id
row = 0; rows_of = {}
for di in range(len(docs)):
    if sel_per_doc[di].size: rows_of[di] = np.arange(row, row + sel_per_doc[di].size); row += sel_per_doc[di].size
assert row == N
for s0 in range(0, len(order), args.batch_size):
    batch = order[s0:s0 + args.batch_size]; T = max(len(docs[di][0]) for di in batch) + 1
    inp = np.full((len(batch), T), pad, np.int64); att = np.zeros((len(batch), T), np.int64); flat = []; rws = []
    for bi, di in enumerate(batch):
        ids = docs[di][0]; inp[bi, 0] = BOS; inp[bi, 1:len(ids) + 1] = ids; att[bi, :len(ids) + 1] = 1
        pp = docs[di][1][sel_per_doc[di], 9]; flat.append(bi * T + pp + 1); rws.append(rows_of[di])
    sel_t["t"] = torch.as_tensor(np.concatenate(flat), device=dev, dtype=torch.long)
    with torch.no_grad(): decoder(torch.as_tensor(inp, device=dev), attention_mask=torch.as_tensor(att, device=dev), use_cache=False)
    ACT[np.concatenate(rws)] = got["a"].astype(np.float16)
    if (s0 // args.batch_size) % 50 == 0: print(f"  batch {s0//args.batch_size}/{len(order)//args.batch_size}  {time.time()-t0:.0f}s", flush=True)
np.savez(args.out, acts=ACT, w=META[:, 0], c=META[:, 1], line=META[:, 2], L=META[:, 3], U=META[:, 4], pend=META[:, 5], tok=META[:, 6], tok_len=META[:, 7], doc=META[:, 8], pos=META[:, 9])
print(f"DONE {N:,} x {D} -> {args.out}  {time.time()-t0:.0f}s", flush=True)
