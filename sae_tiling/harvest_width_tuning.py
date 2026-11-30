# Records how often each latent of a Gemma Scope SAE fires at every (document width,
# character count) cell, for gemma-2-9b on wrapped prose with widths 20-400.
#
# What it does: Project Gutenberg paragraphs are wrapped with textwrap to every width in
# [--width-min, --width-max) (default 20-400), --docs-per-width documents each (default 30,
# 10-50 lines per document). Each document is run through gemma-2-9b and the residual stream
# after block --layer (default 11) is encoded with the SAE (default 16k latents, average L0
# 118). Walking the tokens from the third newline token on, every non-newline token is
# assigned the character count of its line up to and including that token, and counts in
# [--min-count, --max-count] (default 10-400) are kept. For each (width, count) cell the
# script accumulates the number of tokens and the number of tokens on which each of the
# d_sae latents is active (activation > 0).
#
# The full table (widths x counts x latents) stays on the GPU. From it the script computes,
# for every latent, I(F; X) / H(F) for binary firing F and X = character count, X = characters
# remaining (width - count), and X = coarse (count, width) bins. The saved file keeps the
# marginal tables for all latents and the full (width, count) table for a candidate subset:
# the selected latents of the tiling run for this SAE, plus the top 300 latents by the joint
# score and the top 150 by each of the count and characters-remaining scores (among latents
# with at least --min-fires firings).
#
# Blog figures: none directly. fig_width_tuning.py reads the saved table to make
#   figures/tuning-curves-by-width-gemma-2-9b-layer11-l0118-774-8998-922.html
#   figures/width-count-heatmaps-gemma-2-9b-layer11-l0118-774-8998-922.png
#
# Inputs:
#   data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json   from tiling.py (the selected
#                                                               latents of the tiling run)
#   google/gemma-2-9b, gemma-scope-9b-pt-res and agentlans/project-gutenberg-top100 from the
#   Hugging Face hub
#
# Outputs:
#   data/width_tuning/layer<L>_width_<w>_l0_<l0>/harvest.npz
#       pos_counts (widths x counts) tokens per cell; cand_ids, cand_fine (candidates x widths
#       x counts) firing counts for the candidate latents; fire_count, fire_rem, fire_coarse
#       marginal firing counts for all latents; layer, sae_id, widths, count_range
#
# Usage (from the repo root):
#   uv run sae_tiling/tiling.py                 # first: writes the tiling run read here
#   uv run sae_tiling/harvest_width_tuning.py
# Needs a GPU: about 10 minutes of forward passes for the default 11,430 documents plus model
# loading, and about 10 GB of GPU memory for the firing table in addition to the model.

import argparse
import json
import random
import textwrap
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--layer", type=int, default=11, help="gemma-scope-9b-pt-res layer (resid_post)")
p.add_argument("--sae-width", default="16k")
p.add_argument("--l0", type=int, default=118, help="gemma-scope SAE average L0")
p.add_argument("--tiling-tag", default="c10to150w160", help="tag of the tiling.py run supplying the canonical set")
p.add_argument("--width-min", type=int, default=20)
p.add_argument("--width-max", type=int, default=401, help="exclusive")
p.add_argument("--docs-per-width", type=int, default=30)
p.add_argument("--min-count", type=int, default=10)
p.add_argument("--max-count", type=int, default=400)
p.add_argument("--count-bin", type=int, default=10, help="count bin size for the coarse joint NMI")
p.add_argument("--width-bin", type=int, default=20, help="width bin size for the coarse joint NMI")
p.add_argument("--min-fires", type=int, default=1000, help="firing floor for relaxed-set eligibility")
p.add_argument("--joint-nmi-threshold", type=float, default=0.2, help="relaxed set: joint NMI I(F;C,W)/H(F) above this")
p.add_argument("--tag", default="")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
DEVICE = args.device
HF_NAME = "google/gemma-2-9b"
LAYER = args.layer
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_ID = f"layer_{LAYER}/width_{args.sae_width}/average_l0_{args.l0}"
WIDTHS = list(range(args.width_min, args.width_max))
MIN_COUNT, MAX_COUNT = args.min_count, args.max_count
MIN_LINES_PER_DOC = 10
MAX_LINES_PER_DOC = 50
n_widths = len(WIDTHS)
n_counts = MAX_COUNT + 1          # tables are indexed by raw count 0..MAX_COUNT

torch.set_grad_enabled(False)
random.seed(0)
np.random.seed(0)

stem = HF_NAME.split("/")[-1]
run_name = f"layer{LAYER}_width_{args.sae_width}_l0_{args.l0}" + (f"_{args.tag}" if args.tag else "")
out_dir = HERE / "data" / "width_tuning" / run_name
out_dir.mkdir(parents=True, exist_ok=True)
cache_path = out_dir / "harvest.npz"

# Canonical set: the tiling run at this layer / SAE (layer 11 dirs have no prefix).
tiling_dir = ("" if LAYER == 11 else f"layer{LAYER}_") + f"width_{args.sae_width}_l0_{args.l0}_{args.tiling_tag}"
tiling = json.loads((HERE / "data" / tiling_dir / f"{stem}-tiling.json").read_text())
assert tiling["sae"] == SAE_ID, (tiling["sae"], SAE_ID)
canonical = [L["id"] for L in tiling["latents"]]            # preferred-count order
print(f"{len(canonical)} canonical latents from data/{tiling_dir}: {canonical}")

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from nnsight import LanguageModel
from sae_lens import SAE
from tqdm import tqdm

sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=DEVICE)
sae.eval()
d_sae, d_model = sae.cfg.d_sae, sae.cfg.d_in
print(f"SAE {SAE_ID}: d_in={d_model}, d_sae={d_sae}")

tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
hf_model.eval()
model = LanguageModel(hf_model, tokenizer=tokenizer)
newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

# Wrap Gutenberg paragraphs to every width; each document is tagged with its width.
# Same corpus / filters / shuffle logic as tiling.py.
ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
random.shuffle(paragraphs)
max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]
para_lens = [len(p) for p in paragraphs]

docs = []
order = list(range(len(paragraphs)))
for width in tqdm(WIDTHS, desc="Wrapping paragraphs"):
    random.shuffle(order)
    n = 0
    for i in order:
        if max_word_lens[i] > width or para_lens[i] < MIN_LINES_PER_DOC * width // 2:
            continue
        lines = textwrap.wrap(paragraphs[i], width=width)
        if len(lines) >= MIN_LINES_PER_DOC:
            docs.append((width, "\n".join(lines[:MAX_LINES_PER_DOC]) + "\n"))
            n += 1
            if n >= args.docs_per_width:
                break
    if n < args.docs_per_width:
        print(f"width {width}: only {n}/{args.docs_per_width} docs")
print(f"{len(docs)} documents across {n_widths} widths")

# fire_fine[wi, c, l] = number of token positions at (width, count) where latent l fires.
# Kept on the GPU as int32 (n_widths x n_counts x d_sae, ~10 GB for 381 x 401 x 16k).
fire_fine = torch.zeros((n_widths, n_counts, d_sae), dtype=torch.int32, device=DEVICE)
pos_counts = np.zeros((n_widths, n_counts), dtype=np.int64)
decode_cache = {}

for width, doc in tqdm(docs, desc="Harvesting"):
    wi = width - args.width_min
    token_ids = tokenizer.encode(doc, add_special_tokens=True)
    with model.trace(torch.tensor([token_ids], device=DEVICE)):
        acts = model.model.layers[LAYER].output[0].detach().save()
    acts = acts.reshape(-1, d_model)
    latents = sae.encode(acts.float())

    newline_positions = [i for i, tid in enumerate(token_ids) if tid in newline_token_ids]
    if len(newline_positions) < 3:
        continue

    # walk tokens from the third newline, tracking character count within the line
    positions, position_counts = [], []
    char_count = 0
    for idx in range(newline_positions[2], len(token_ids)):
        tid = token_ids[idx]
        if tid not in decode_cache:
            decode_cache[tid] = tokenizer.decode([tid])
        decoded = decode_cache[tid]
        if "\n" in decoded:
            char_count = len(decoded.rsplit("\n", 1)[1])
        else:
            char_count += len(decoded)
            if MIN_COUNT <= char_count <= MAX_COUNT:
                positions.append(idx)
                position_counts.append(char_count)
    if not positions:
        continue
    pos_t = torch.tensor(positions, device=DEVICE)
    cnt_t = torch.tensor(position_counts, device=DEVICE)
    fire_fine[wi].index_add_(0, cnt_t, (latents[pos_t] > 0).int())
    np.add.at(pos_counts[wi], position_counts, 1)
print(f"{pos_counts.sum()} token positions; {(pos_counts > 0).sum()} (width, count) cells populated")

# Reduce the fine table to the marginals that all-latent scoring needs (small enough
# to live on the CPU), keeping the fine table alive to extract candidate heatmaps below.
fire_count = fire_fine.sum(dim=0).cpu().numpy().astype(np.int64)                     # (n_counts, d_sae)

n_rem = args.width_max                                                                # R = width - count in [0, width_max)
fire_rem_t = torch.zeros((n_rem, d_sae), dtype=torch.int64, device=DEVICE)
c_all = torch.arange(n_counts, device=DEVICE)
for wi, width in enumerate(WIDTHS):
    valid = c_all <= width
    fire_rem_t.index_add_(0, (width - c_all)[valid], fire_fine[wi, valid].long())
fire_rem = fire_rem_t.cpu().numpy()                                                    # (n_rem, d_sae)

cbin = torch.tensor(np.arange(n_counts) // args.count_bin, device=DEVICE)
wbin = torch.tensor((np.array(WIDTHS) - args.width_min) // args.width_bin, device=DEVICE)
n_cbins, n_wbins = int(cbin.max()) + 1, int(wbin.max()) + 1
tmp = torch.zeros((n_widths, n_cbins, d_sae), dtype=torch.int64, device=DEVICE)
tmp.index_add_(1, cbin, fire_fine.long())
fire_coarse_t = torch.zeros((n_wbins, n_cbins, d_sae), dtype=torch.int64, device=DEVICE)
fire_coarse_t.index_add_(0, wbin, tmp)
fire_coarse = fire_coarse_t.cpu().numpy()                                              # (n_wbins, n_cbins, d_sae)
del tmp, fire_coarse_t, fire_rem_t

# ---- scores for every latent, from the marginal tables ----
# Token-count marginals matching each firing table.
counts_arr = np.arange(n_counts)
widths_arr = np.array(WIDTHS)
n_count = pos_counts.sum(axis=0)                                                          # (n_counts,)
n_rem = np.zeros(args.width_max, dtype=np.int64)
for wi, width in enumerate(WIDTHS):
    valid = counts_arr <= width
    np.add.at(n_rem, (width - counts_arr)[valid], pos_counts[wi, valid])
n_coarse = np.zeros(fire_coarse.shape[:2], dtype=np.int64)
for wi, width in enumerate(WIDTHS):
    np.add.at(n_coarse[(width - args.width_min) // args.width_bin], counts_arr // args.count_bin, pos_counts[wi])


def nmi(fire, n):
    """Normalized mutual information I(X; F) / H(F) per latent, for binary firing F and a
    discrete variable X. fire: (..., d_sae) firing counts per X cell; n: (...) token counts
    per X cell. Plug-in estimate over the empirical p(x)."""
    fire = fire.reshape(-1, fire.shape[-1]).astype(np.float64)
    n = n.reshape(-1).astype(np.float64)
    N = n.sum()
    p1 = fire / N                                   # p(x, fires)
    p0 = (n[:, None] - fire) / N                    # p(x, silent)
    px = n[:, None] / N
    pf1 = p1.sum(axis=0, keepdims=True)
    pf0 = p0.sum(axis=0, keepdims=True)
    mi = (np.where(p1 > 0, p1 * np.log2(p1 / (px * pf1 + 1e-300) + 1e-300), 0).sum(axis=0)
          + np.where(p0 > 0, p0 * np.log2(p0 / (px * pf0 + 1e-300) + 1e-300), 0).sum(axis=0))
    hf = -(np.where(pf1 > 0, pf1 * np.log2(pf1 + 1e-300), 0) + np.where(pf0 > 0, pf0 * np.log2(pf0 + 1e-300), 0))[0]
    return mi / np.maximum(hf, 1e-10)


nmi_count = nmi(fire_count, n_count)                                    # I(F; C)/H(F), fine counts
nmi_rem = nmi(fire_rem, n_rem)                                          # I(F; R)/H(F), fine remaining
nmi_joint = nmi(fire_coarse, n_coarse)                                  # I(F; C, W)/H(F), coarse bins
nmi_count_coarse = nmi(fire_coarse.sum(axis=0), n_coarse.sum(axis=0))   # I(F; C)/H(F), same coarse count bins
width_index = np.maximum(nmi_joint - nmi_count_coarse, 0)               # I(F; W | C)/H(F)
total_fires = fire_count.sum(axis=0)
eligible = total_fires >= args.min_fires

# Preferred count (firing-probability-weighted mean count) for ordering / reporting.
p_count = fire_count / np.maximum(n_count, 1)[:, None]
p_norm = p_count / np.maximum(p_count.sum(axis=0, keepdims=True), 1e-12)
preferred = (counts_arr[:, None] * p_norm).sum(axis=0)

# Relaxed set: eligible latents above the joint-NMI threshold and outside the canonical
# set, ordered by width index (count-like first, chars-remaining-like last). Rankings are
# over eligible latents only: rarely-firing latents have badly inflated plug-in NMI.
# The relaxed set is only printed; it does not affect the saved file.
elig_ids = np.where(eligible)[0]
rank_joint = elig_ids[np.argsort(nmi_joint[elig_ids])[::-1]]
above = [int(l) for l in rank_joint if nmi_joint[l] > args.joint_nmi_threshold]
relaxed = sorted([l for l in above if l not in set(canonical)], key=lambda l: width_index[l])
print(f"{eligible.sum()} latents fire >= {args.min_fires} times; {len(above)} have joint NMI > {args.joint_nmi_threshold}, "
      f"of which {len(above) - len(relaxed)} are canonical")
for name, ids in [("canonical", canonical), ("relaxed", relaxed)]:
    print(f"--- {name} ---")
    for l in ids:
        print(f"latent {l:5d}  NMI_count={nmi_count[l]:.3f}  NMI_rem={nmi_rem[l]:.3f}  NMI_joint={nmi_joint[l]:.3f}  "
              f"width_index={width_index[l]:.3f}  fires={int(total_fires[l])}  preferred={preferred[l]:.0f}")

# ---- fine (width, count) tables: saved for a few hundred candidate latents ----
rank_count = elig_ids[np.argsort(nmi_count[elig_ids])[::-1]]
rank_rem = elig_ids[np.argsort(nmi_rem[elig_ids])[::-1]]
cand = set(canonical) | set(int(l) for l in rank_joint[:300]) | set(int(l) for l in rank_count[:150]) | set(int(l) for l in rank_rem[:150])
cand_ids = np.array(sorted(cand))
cand_fine = fire_fine[:, :, torch.tensor(cand_ids, device=DEVICE)].permute(2, 0, 1).cpu().numpy()
assert cand_fine.max() < 65536
cand_fine = cand_fine.astype(np.uint16)                                # (n_cand, n_widths, n_counts)
del fire_fine
np.savez_compressed(cache_path, fire_count=fire_count, fire_rem=fire_rem, fire_coarse=fire_coarse,
                    pos_counts=pos_counts, cand_ids=cand_ids, cand_fine=cand_fine,
                    layer=LAYER, sae_id=SAE_ID, widths=widths_arr, count_range=np.array([MIN_COUNT, MAX_COUNT]))
print(f"saved harvest ({len(cand_ids)} candidate latents) to {cache_path}")
