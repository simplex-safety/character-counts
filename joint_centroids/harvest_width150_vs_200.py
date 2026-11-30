# Harvest character count centroids of gemma-2-9b on two sets of documents that differ only
# in line width: the same paragraphs wrapped at width 150 and at width 200. At width 150 the
# tokens at count 150 sit at the end of their line (0 characters remaining); at width 200
# every count 10-150 is at least 50 characters from the nominal line end.
#
# Blog figure built from the output: the width-150-versus-200 figure (fig_width150_vs_200.py).
#
# Corpus (generated here, not saved): paragraphs of the Hugging Face dataset
# agentlans/project-gutenberg-top100 (en, train) with more than 50 words, shuffled once with
# random.seed(0). The first DOCS paragraphs in that order that have no word longer than 150
# characters and that textwrap.wrap splits into at least LINES_PER_DOC lines at width 200
# (and so also at width 150) are used. Each is wrapped at width 150 and at width 200 and cut
# to its first LINES_PER_DOC lines (2,000 documents of 10 lines per width, 4,000 in all). A
# width-200 document therefore holds about a third more of its paragraph than the width-150
# document.
#
# Grouping: each document is one forward pass with BOS first. The walk starts at the third
# newline token, so the first three lines are excluded and lines 4-10 are used. char_count is
# the number of characters since the last newline, the current token included. A token is
# accumulated into the cell (width, char_count) when MIN_COUNT <= char_count <= MAX_COUNT;
# tokens containing a newline are never accumulated. Activations are the outputs of
# model.model.layers[i] (residual stream after block i).
#
# Inputs: none (model and dataset are downloaded from the Hugging Face hub).
# Output: data/centroids_width150_vs_200_gemma-2-9b.npz (170 MB)
#   centroids  (n_layers, n_widths, n_counts, d_model)  mean activation per (width, count)
#   cell_n     (n_widths, n_counts)                     tokens averaged into each centroid
#   widths, counts
#
# Usage (from the repo root): uv run joint_centroids/harvest_width150_vs_200.py [device]
# Needs a GPU. About 5 minutes.

import random
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
HF_NAME = "google/gemma-2-9b"
WIDTHS = [150, 200]
DOCS = 2000
LINES_PER_DOC = 10
MIN_COUNT = 10
MAX_COUNT = 150

torch.set_grad_enabled(False)
HERE = Path(__file__).resolve().parent
stem = HF_NAME.split("/")[-1]

tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
model.eval()
n_layers = len(model.model.layers)
d_model = model.config.hidden_size
bos_id = tokenizer.bos_token_id
newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}
counts = np.arange(MIN_COUNT, MAX_COUNT + 1)

# ---- pass 1 (CPU): choose paragraphs, wrap at each width, tokenize, record qualifying positions
ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
random.seed(0)
random.shuffle(paragraphs)
chosen = [p for p in paragraphs
          if all(len(wd) <= min(WIDTHS) for wd in p.split())
          and len(textwrap.wrap(p, width=max(WIDTHS))) >= LINES_PER_DOC][:DOCS]
assert len(chosen) == DOCS, len(chosen)

decode_cache = {}
docs = []  # (token_ids, positions, flat cell index = width_idx * n_counts + count - MIN_COUNT)
for wi, width in enumerate(WIDTHS):
    for para in tqdm(chosen, desc=f"Pass 1: width {width}"):
        raw_doc = "\n".join(textwrap.wrap(para, width=width)[:LINES_PER_DOC])
        token_ids = [bos_id] + tokenizer.encode(raw_doc, add_special_tokens=False)
        newline_positions = [i for i, tid in enumerate(token_ids) if tid in newline_token_ids]
        positions, cells = [], []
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
                    cells.append(wi * len(counts) + char_count - MIN_COUNT)
        docs.append((np.array(token_ids), np.array(positions), np.array(cells)))
print(f"{len(docs)} documents")

# ---- pass 2 (GPU): forward hooks on every layer; accumulate per-cell sums on GPU
layer_acts = {}

def make_hook(layer_idx):
    def hook_fn(module, input, output):
        layer_acts[layer_idx] = (output[0] if isinstance(output, tuple) else output).detach()
    return hook_fn

hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(model.model.layers)]
n_cells = len(WIDTHS) * len(counts)
cell_sums = torch.zeros((n_layers, n_cells, d_model), dtype=torch.float32, device=DEVICE)
cell_n = np.zeros(n_cells, dtype=np.int64)
for token_ids, positions, cells in tqdm(docs, desc="Pass 2: harvest"):
    model(torch.tensor(token_ids[None, :], device=DEVICE))
    pos_t, cell_t = torch.tensor(positions, device=DEVICE), torch.tensor(cells, device=DEVICE)
    for l in range(n_layers):
        cell_sums[l].index_add_(0, cell_t, layer_acts[l].reshape(-1, d_model)[pos_t].float())
    np.add.at(cell_n, cells, 1)
    layer_acts.clear()
for h in hooks:
    h.remove()

assert cell_n.min() > 0, f"{(cell_n == 0).sum()} empty cells"
centroids = (cell_sums.double() / torch.tensor(cell_n, device=DEVICE)[None, :, None]).float().cpu().numpy()
np.savez(HERE / "data" / f"centroids_width150_vs_200_{stem}.npz",
         centroids=centroids.reshape(n_layers, len(WIDTHS), len(counts), d_model),
         cell_n=cell_n.reshape(len(WIDTHS), len(counts)),
         widths=np.array(WIDTHS), counts=counts, hf_name=HF_NAME)
print(f"saved: tokens per centroid min {cell_n.min()}, median {int(np.median(cell_n))}")
