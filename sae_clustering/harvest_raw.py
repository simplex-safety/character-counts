# Harvest raw gemma-2-9b layer-11 residual-stream activations at tokens where any latent
# of the character-count latent sets fires, on two corpora:
#   synthetic  Gutenberg paragraphs wrapped to fixed widths 20-160 (the same generator
#              and seed as sae_tiling/tiling.py, whose default stops at width 159: its
#              2,800 documents are the first 2,800 of the 2,820 here)
#   pile       monology/pile-uncopyrighted, streamed unsharded from its start, docs
#              tokenized individually and truncated to --seq-len (same conventions as
#              cooccurrence/harvest.py)
#
# Produces the activation samples behind the 2x2 community point-cloud figure
# (project_community.py, fig_pointclouds_2x2.py) and the appendix figure comparing
# centroids with raw activations (fig_centroid_pcs_raw.py).
#
# The latent set that gates the harvest is the UNION of the manually identified reference
# latents (sae_tiling/data/<ref-run>/gemma-2-9b-tiling.json) and the best-IoU community
# from a sweep.py result file (the record with the highest max_iou, ties -> smaller
# community). Storing the union means the downstream projection script can restrict to
# either set without re-harvesting.
#
# Setup as implemented: the model runs in bfloat16, truncated to blocks 0..layer, with a
# hook on the output of block `layer`; the SAE runs in float32 on the activations cast
# to float32. For a uniform random subsample of --cap firing tokens per corpus
# (reservoir sampling, numpy Generator seed 0) it stores the raw residual vector
# (float16), the activations of every union latent, the character count since the last
# newline, the token id, the document index, and (synthetic) the document's wrap width.
# It also saves the union latents' decoder rows and b_dec so every projection variant
# can be computed offline, and the BACKGROUND mean residual over all valid tokens
# scanned (firing or not).
#   synthetic  valid tokens are those after the third newline of each document,
#              excluding newline tokens; all 2,820 documents are scanned
#   pile       valid tokens exclude padding and special tokens (including BOS); the
#              scan stops after --pile-tokens valid tokens
#
# Inputs:
#   sae_tiling/data/<ref-run>/gemma-2-9b-tiling.json                    (sae_tiling/tiling.py)
#   sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json   (sweep.py)
# Outputs: sae_clustering/data/raw_{corpus}.npz, raw_{corpus}.json, sae_subset.npz
#
# Usage (run from the repo root):
#   uv run sae_clustering/harvest_raw.py --corpus synthetic --device cuda:0
#   uv run sae_clustering/harvest_raw.py --corpus pile --device cuda:0
#
# Needs a GPU. After model load the harvest took 51 s (synthetic) and 67 s (pile).

import argparse
import json
import random
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from sae_lens import SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--corpus", choices=["synthetic", "pile"], required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--layer", type=int, default=11)
p.add_argument("--l0", type=int, default=118)
p.add_argument("--ref-run", default="width_16k_l0_118_c10to150w160",
               help="subdir of sae_tiling/data with the manual (reference) tiling json")
p.add_argument("--sweep", default="sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json",
               help="sweep.py result file, relative to the repo root; its best-IoU record defines the community set")
p.add_argument("--cap", type=int, default=60000, help="firing tokens kept per corpus (reservoir sample)")
p.add_argument("--pile-tokens", type=int, default=3_000_000, help="valid Pile tokens to scan")
p.add_argument("--seq-len", type=int, default=1024)
p.add_argument("--batch-size", type=int, default=16)
args = p.parse_args()

HERE = Path(__file__).resolve().parent
out_dir = HERE / "data"
out_dir.mkdir(exist_ok=True)
HF_NAME = "google/gemma-2-9b"
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_ID = f"layer_{args.layer}/width_16k/average_l0_{args.l0}"
DEVICE = args.device
torch.set_grad_enabled(False)
random.seed(0)
np.random.seed(0)
rng = np.random.default_rng(0)

# ── the two latent sets and their union ─────────────────────────────────────────
tiling = json.load(open(HERE.parent / "sae_tiling" / "data" / args.ref_run / "gemma-2-9b-tiling.json"))
assert tiling["sae"] == SAE_ID, tiling["sae"]
manual = sorted(l["id"] for l in tiling["latents"])
sweep = json.load(open(HERE.parent / args.sweep))
assert sorted(sweep["config"]["reference_latents"]) == manual
best = max(sweep["records"], key=lambda r: (r["max_iou"], -r["best_size"]))
community = sorted(best["best_community"])
union = sorted(set(manual) | set(community))
print(f"manual {len(manual)}, community {len(community)} (IoU {best['max_iou']:.3f}, budget "
      f"{best['edge_budget']:,}, res {best['resolution']:.1f}, seed {best['seed']}), union {len(union)}")
union_t = torch.tensor(union, device=DEVICE)

# ── model truncated at the SAE layer + hook, SAE ────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(HF_NAME, dtype=torch.bfloat16, device_map={"": DEVICE})
model.eval()
model.model.layers = torch.nn.ModuleList(model.model.layers[: args.layer + 1])
torch.cuda.empty_cache()
base = model.model
captured = {}
base.layers[args.layer].register_forward_hook(
    lambda m, i, o: captured.__setitem__("resid", (o[0] if isinstance(o, tuple) else o).detach()))

sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=DEVICE)
sae.eval()
d_model = sae.cfg.d_in
np.savez(out_dir / "sae_subset.npz", latents=np.array(union),
         W_dec=sae.W_dec.detach()[union_t].float().cpu().numpy(),
         W_enc=sae.W_enc.detach()[:, union_t].float().cpu().numpy().T,
         b_enc=sae.b_enc.detach()[union_t].float().cpu().numpy(),
         threshold=sae.threshold.detach()[union_t].float().cpu().numpy(),
         b_dec=sae.b_dec.detach().float().cpu().numpy())

newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}
decode_cache = {}

# ── reservoir over firing tokens ────────────────────────────────────────────────
CAP = args.cap
res_resid = np.zeros((CAP, d_model), dtype=np.float16)
res_codes = np.zeros((CAP, len(union)), dtype=np.float16)
res_count = np.zeros(CAP, dtype=np.int32)      # chars since last newline (-1 if unknown)
res_tok = np.zeros(CAP, dtype=np.int32)
res_doc = np.zeros(CAP, dtype=np.int32)
res_width = np.full(CAP, -1, dtype=np.int32)   # synthetic wrap width
res_prenl = np.zeros(CAP, dtype=bool)          # pile: no newline yet in this doc
n_seen = 0                                     # firing tokens seen so far
bg_sum = torch.zeros(d_model, dtype=torch.float64, device=DEVICE)   # sum of resid over ALL valid tokens

def reservoir_add(resid, codes, count, tok, doc, width, prenl):
    """Vectorized reservoir step for one batch of m firing tokens."""
    global n_seen
    m = len(tok)
    idx = np.arange(n_seen, n_seen + m)
    slot = np.where(idx < CAP, idx, rng.integers(0, idx + 1))  # j ~ U{0..n}
    keep = slot < CAP
    # later duplicates of the same slot within a batch must win, as in sequential reservoir
    order = np.arange(m)[keep]
    s = slot[keep]
    res_resid[s] = resid[order]; res_codes[s] = codes[order]; res_count[s] = count[order]
    res_tok[s] = tok[order]; res_doc[s] = doc[order]; res_width[s] = width[order]; res_prenl[s] = prenl[order]
    n_seen += m

def walk_counts(token_ids):
    """Character count since the last newline for every token position, plus a flag for
    positions before the first newline (count then runs from the document start)."""
    counts = np.zeros(len(token_ids), dtype=np.int32)
    prenl = np.zeros(len(token_ids), dtype=bool)
    char_count, seen_nl = 0, False
    for i, tid in enumerate(token_ids):
        if tid not in decode_cache:
            decode_cache[tid] = tokenizer.decode([tid])
        d = decode_cache[tid]
        if "\n" in d:
            char_count = len(d.rsplit("\n", 1)[1]); seen_nl = True
        else:
            char_count += len(d)
        counts[i] = char_count; prenl[i] = not seen_nl
    return counts, prenl

t0 = time.time()
n_scanned = 0
if args.corpus == "synthetic":
    # Same generator as sae_tiling/tiling.py (seed 0, 20 docs per width, 10-50 lines), with
    # widths 20-160: the documents behind the tiling figure plus 20 documents of width 160.
    WIDTHS = list(range(20, 161))
    DOCS_PER_WIDTH, MIN_LINES, MAX_LINES = 20, 10, 50
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)
    max_word_lens = [max(len(w) for w in q.split()) for q in paragraphs]
    para_lens = [len(q) for q in paragraphs]
    documents = []  # (width, text)
    order = list(range(len(paragraphs)))
    for width in tqdm(WIDTHS, desc="Wrapping paragraphs"):
        random.shuffle(order)
        n = 0
        for i in order:
            if max_word_lens[i] > width or para_lens[i] < MIN_LINES * width // 2:
                continue
            lines = textwrap.wrap(paragraphs[i], width=width)
            if len(lines) >= MIN_LINES:
                documents.append((width, "\n".join(lines[:MAX_LINES]) + "\n"))
                n += 1
                if n >= DOCS_PER_WIDTH:
                    break
    print(f"{len(documents)} documents")

    for di, (width, doc) in enumerate(tqdm(documents, desc="harvest")):
        token_ids = tokenizer.encode(doc, add_special_tokens=True)
        ids_t = torch.tensor([token_ids], device=DEVICE)
        base(input_ids=ids_t)
        acts = captured["resid"][0]                          # (T, d_model)
        codes = sae.encode(acts.float())[:, union_t]         # (T, |union|)
        counts, _ = walk_counts(token_ids)
        nl = [i for i, t in enumerate(token_ids) if t in newline_token_ids]
        if len(nl) < 3:
            continue
        valid = torch.zeros(len(token_ids), dtype=torch.bool, device=DEVICE)
        valid[nl[2] + 1:] = True                              # from the third newline on, as in the tiling harvest
        valid[torch.tensor([i for i in nl], device=DEVICE)] = False   # exclude the newline tokens themselves
        fire = (codes > 0).any(dim=1) & valid
        n_scanned += int(valid.sum())
        bg_sum += acts[valid].double().sum(dim=0)
        idx = fire.nonzero().squeeze(1)
        if len(idx) == 0:
            continue
        ic = idx.cpu().numpy()
        reservoir_add(acts[idx].to(torch.float16).cpu().numpy(), codes[idx].to(torch.float16).cpu().numpy(),
                      counts[ic], np.array(token_ids, dtype=np.int32)[ic], np.full(len(ic), di, dtype=np.int32),
                      np.full(len(ic), width, dtype=np.int32), np.zeros(len(ic), dtype=bool))
    meta_extra = {"widths": [20, 160], "docs_per_width": DOCS_PER_WIDTH, "n_docs": len(documents),
                  "note": "valid positions start after the third newline of each document"}
else:
    dataset_sha = HfApi().dataset_info("monology/pile-uncopyrighted").sha
    dataset = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True, revision=dataset_sha)
    special_ids = torch.tensor(sorted(set(tokenizer.all_special_ids)), device=DEVICE)
    DOC_BUFFER = 16 * args.batch_size
    doc_stream = iter(dataset)
    n_docs, t_log, done = 0, time.time(), False
    while not done:
        buffer = []
        for doc in doc_stream:
            if doc["text"] and doc["text"].strip():
                buffer.append(doc["text"])
            if len(buffer) >= DOC_BUFFER:
                break
        if not buffer:
            break
        buffer.sort(key=len)
        for start in range(0, len(buffer), args.batch_size):
            batch = buffer[start:start + args.batch_size]
            tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.seq_len)
            input_ids = tokens["input_ids"].to(DEVICE)
            attention_mask = tokens["attention_mask"].to(DEVICE)
            valid = attention_mask.bool() & ~torch.isin(input_ids, special_ids)   # (B, S)
            base(input_ids=input_ids, attention_mask=attention_mask)
            acts = captured["resid"]                                             # (B, S, d_model)
            codes = sae.encode(acts.float())[:, :, union_t]                      # (B, S, |union|)
            fire = (codes > 0).any(dim=2) & valid
            n_scanned += int(valid.sum())
            bg_sum += acts[valid].double().sum(dim=0)
            bi, si = fire.nonzero(as_tuple=True)
            if len(bi):
                ids_np = input_ids.cpu().numpy()
                am_np = attention_mask.cpu().numpy().astype(bool)
                cnt_all = np.zeros(ids_np.shape, dtype=np.int32)
                pre_all = np.zeros(ids_np.shape, dtype=bool)
                for b in range(ids_np.shape[0]):
                    pos = np.where(am_np[b] & ~np.isin(ids_np[b], special_ids.cpu().numpy()))[0]
                    c, pr = walk_counts(ids_np[b, pos].tolist())
                    cnt_all[b, pos] = c; pre_all[b, pos] = pr
                bn, sn = bi.cpu().numpy(), si.cpu().numpy()
                reservoir_add(acts[bi, si].to(torch.float16).cpu().numpy(), codes[bi, si].to(torch.float16).cpu().numpy(),
                              cnt_all[bn, sn], ids_np[bn, sn].astype(np.int32),
                              (n_docs + start + bn).astype(np.int32), np.full(len(bn), -1, dtype=np.int32), pre_all[bn, sn])
            if time.time() - t_log > 60:
                print(f"{n_scanned:,}/{args.pile_tokens:,} valid tokens, {n_seen:,} firing, "
                      f"{n_scanned / (time.time() - t0):,.0f} tok/s", flush=True)
                t_log = time.time()
            if n_scanned >= args.pile_tokens:
                done = True
                break
        n_docs += len(buffer)
    meta_extra = {"dataset": "monology/pile-uncopyrighted", "dataset_revision": dataset_sha,
                  "seq_len": args.seq_len, "n_docs": n_docs,
                  "note": "count = chars since last newline; pre_newline marks tokens before the doc's first newline"}

n_kept = min(n_seen, CAP)
np.savez(out_dir / f"raw_{args.corpus}.npz",
         resid=res_resid[:n_kept], codes=res_codes[:n_kept], count=res_count[:n_kept],
         token_id=res_tok[:n_kept], doc_id=res_doc[:n_kept], width=res_width[:n_kept],
         pre_newline=res_prenl[:n_kept], latents=np.array(union),
         bg_mean=(bg_sum / max(n_scanned, 1)).float().cpu().numpy(), bg_n=np.array(n_scanned))
json.dump({"corpus": args.corpus, "model": HF_NAME, "sae": SAE_ID, "layer": args.layer,
           "manual": manual, "community": community, "union": union,
           "community_source": {"sweep": args.sweep, "max_iou": best["max_iou"], "edge_budget": best["edge_budget"],
                                "resolution": best["resolution"], "seed": best["seed"]},
           "n_tokens_scanned": n_scanned, "n_firing_tokens": n_seen, "n_kept": n_kept, "cap": CAP,
           "seconds": time.time() - t0, **meta_extra},
          open(out_dir / f"raw_{args.corpus}.json", "w"), indent=2)
print(f"{args.corpus}: scanned {n_scanned:,} tokens, {n_seen:,} firing ({n_seen / max(n_scanned, 1):.1%}), "
      f"kept {n_kept:,} in {time.time() - t0:.0f}s")
