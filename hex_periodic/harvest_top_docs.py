# Per-token activations of the hex periodic community's latents on each latent's
# max-activating Pile documents (gemma-2-9b, layer 11, Gemma Scope 16k SAE, L0 118).
#
# Feeds the blog's max-activating documents figure (fig_maxact_docs.py).
#
# The community comes from find_community.py (data/community/communities<found-tag>.json;
# --community picks a rank in that list, default the top one: Leiden id 224, 14 latents).
# Max-activating documents come from the 1B-token co-activation harvest's top_docs.npz: per
# latent the 50 Pile documents with the most firing tokens, stored as (shard rank, index in
# that shard's streaming order). The needed documents are re-fetched by streaming
# monology/pile-uncopyrighted at the pinned revision, tokenized as in the co-activation
# harvest (BOS + truncation to 1024 tokens), run through gemma-2-9b (bfloat16) to block 11,
# and encoded with the SAE in float32. For every document the script stores the decoded
# tokens, the character count since the last newline at each token, and the activations of
# all community latents (sparse: nonzero entries only; special tokens zeroed).
#
# Inputs:
#   data/community/{communities<found-tag>.json, leiden_partition<found-tag>.npz}   (find_community.py)
#   ../sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/
#       {top_docs.npz, metadata.json}   (sae_clustering/cooccurrence/{run_shards,harvest,merge}.py)
#   data/hex_tiling/layer11_width_16k_l0_118/harvest.npz   (hex_tiling.py; hex tuning curves)
# Output:
#   data/community/top_docs_<tag>.json   (17 MB for the defaults; verbatim Pile documents,
#   not committed)
#
# Usage (from the repo root):
#   uv run hex_periodic/harvest_top_docs.py --device cuda:0
# Needs one GPU and network access to stream The Pile. Streaming the four shards up to the
# last needed document takes about 9 minutes; the 312 documents then take seconds.

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sae_lens import SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--community", type=int, default=0, help="rank in data/community/communities<found-tag>.json")
p.add_argument("--docs-per-latent", type=int, default=50)
p.add_argument("--seq-len", type=int, default=1024)
p.add_argument("--found-tag", default="_res117", help="suffix of communities<tag>.json / leiden_partition<tag>.npz to read")
p.add_argument("--tag", default="c224_top50",
               help="output name: data/community/top_docs_<tag>.json (change it with --community or --found-tag)")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
DEVICE = args.device
HF_NAME = "google/gemma-2-9b"
torch.set_grad_enabled(False)

found = json.load(open(HERE / "data" / "community" / f"communities{args.found_tag}.json"))
cfg = found["config"]
LAYER, L0 = cfg["layer"], cfg["l0"]
SAE_ID = f"layer_{LAYER}/width_16k/average_l0_{L0}"
membership = np.load(HERE / "data" / "community" / f"leiden_partition{args.found_tag}.npz")["membership"]
score_of = {l: (s, pp) for c in found["communities"] for l, s, pp in zip(c["members"], c["scores"], c["peak_p"])}
comm = found["communities"][args.community]
tag = args.tag
latents = [int(l) for l in comm["members"]]
comm["scores"] = [score_of.get(l, (None, None))[0] for l in latents]
comm["peak_p"] = [score_of.get(l, (None, None))[1] for l in latents]
comm["leiden_ids"] = [int(membership[l]) for l in latents]
print(f"{tag} (Leiden id {comm['community']}): {len(latents)} latents {latents}; communities {comm['leiden_ids']}")

# ── Which documents: top docs per latent from the co-activation harvest ─────────
ckpt_dir = (HERE.parent / "sae_clustering" / "cooccurrence" / "results" / "gemma-2-9b_16k"
            / f"layer_{LAYER:02d}_l0_{L0}" / f"ckpt_{cfg['ckpt']}")
meta = json.load(open(ckpt_dir / "metadata.json"))
td = np.load(ckpt_dir / "top_docs.npz")
doc_ids, doc_ranks, fire_counts = td["doc_ids"], td["doc_ranks"], td["fire_counts"]
wanted = {}  # (rank, doc_id) -> None (filled with text)
per_latent_docs = {}
for l in latents:
    order = np.argsort(-fire_counts[l])
    rows = [(int(doc_ranks[l, k]), int(doc_ids[l, k]), int(fire_counts[l, k]))
            for k in order if fire_counts[l, k] > 0][: args.docs_per_latent]
    per_latent_docs[l] = rows
    for r, d, _ in rows:
        wanted[(r, d)] = None
print(f"{len(wanted)} distinct documents to fetch across {meta['num_shards']} shards")

# ── Fetch them by streaming each shard to its largest needed index ───────────────
dataset = load_dataset(meta["dataset"], split=meta["dataset_split"], streaming=True,
                       revision=meta["dataset_revision"])
for rank in range(meta["num_shards"]):
    need = {d for (r, d) in wanted if r == rank}
    if not need:
        continue
    stop = max(need)
    t0 = time.time()
    for idx, doc in enumerate(dataset.shard(num_shards=meta["num_shards"], index=rank)):
        if idx in need:
            wanted[(rank, idx)] = doc["text"]
        if idx >= stop:
            break
    print(f"shard {rank}: streamed {stop + 1:,} docs in {time.time() - t0:.0f}s, got {len(need)} texts", flush=True)
assert all(v is not None for v in wanted.values())

# ── Model + SAE ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
model.eval()
model.model.layers = torch.nn.ModuleList(model.model.layers[: LAYER + 1])
torch.cuda.empty_cache()
base = model.model
captured = {}
base.layers[LAYER].register_forward_hook(
    lambda m, i, o: captured.__setitem__("acts", (o[0] if isinstance(o, tuple) else o).detach()))
sae = SAE.from_pretrained("gemma-scope-9b-pt-res", SAE_ID, device=DEVICE)
sae.eval()
special_ids = set(tokenizer.all_special_ids)
lat_t = torch.tensor(latents, device=DEVICE)

# ── Run every document once ─────────────────────────────────────────────────────
docs_out = {}
for (rank, idx), text in tqdm(sorted(wanted.items())):
    enc = tokenizer(text, truncation=True, max_length=args.seq_len)  # BOS added, as in the co-activation harvest
    token_ids = enc["input_ids"]
    base(input_ids=torch.tensor([token_ids], device=DEVICE))
    acts = sae.encode(captured["acts"][0].float())[:, lat_t]             # (T, n_community)
    acts[[i for i, t in enumerate(token_ids) if t in special_ids]] = 0.0   # harvest zeroed specials
    acts = acts.cpu().numpy()

    tokens = [tokenizer.decode([t]) for t in token_ids]
    # character count since the last newline, AFTER consuming this token (as in the tiling harvests)
    char_counts, cc = [], 0
    for tok in tokens:
        if "\n" in tok:
            cc = len(tok.rsplit("\n", 1)[1])
        else:
            cc += len(tok)
        char_counts.append(cc)
    char_counts[0] = -1  # BOS

    nz = np.nonzero(acts)
    docs_out[f"{rank}:{idx}"] = {
        "rank": rank, "doc_id": idx, "n_tokens": len(token_ids),
        "tokens": tokens, "char_counts": char_counts,
        # sparse activations: per community latent (by position in `latents`), [token_idx, value]
        "acts": {int(j): [[int(i), round(float(acts[i, j]), 2)] for i in nz[0][nz[1] == j]]
                 for j in range(len(latents)) if (nz[1] == j).any()},
        "fire_counts_recomputed": [int((acts[:, j] > 0).sum()) for j in range(len(latents))],
    }

# hex tuning curves of the community latents
z = np.load(HERE / "data" / "hex_tiling" / f"layer{LAYER}_width_16k_l0_{L0}" / "harvest.npz")
lo, hi = (int(v) for v in z["count_range"])
p_fire = z["fire_sums"][lo:hi + 1] / z["counts"][lo:hi + 1, None]
mean_act = z["latent_sums"][lo:hi + 1] / np.maximum(z["fire_sums"][lo:hi + 1], 1)

out = {
    "model": HF_NAME, "layer": LAYER, "sae": SAE_ID,
    "community": {"rank": args.community, "leiden_id": comm["community"],
                  "resolution": cfg["resolution"], "seed": cfg["seed"], "edge_budget": cfg["edge_budget"]},
    "hex_counts": list(range(lo, hi + 1)),
    "latents": [{
        "id": l, "score": comm["scores"][i], "peak_p": comm["peak_p"][i], "leiden_id": comm["leiden_ids"][i],
        "hex_p_fire": [round(float(v), 4) for v in p_fire[:, l]],
        "hex_mean_act": [round(float(v), 3) for v in mean_act[:, l]],
        "docs": [{"key": f"{r}:{d}", "fire_count_recorded": fc} for r, d, fc in per_latent_docs[l]],
    } for i, l in enumerate(latents)],
    "docs": docs_out,
}
out_path = HERE / "data" / "community" / f"top_docs_{tag}.json"
json.dump(out, open(out_path, "w"), separators=(",", ":"))
print(f"saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
# consistency check against the harvest's recorded fire counts
for l in latents[:5]:
    j = latents.index(l)
    print(f"latent {l}: recorded vs recomputed fire counts",
          [(fc, docs_out[f'{r}:{d}']['fire_counts_recomputed'][j]) for r, d, fc in per_latent_docs[l]])
