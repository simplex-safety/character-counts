# Harvest joint (character count x document width) centroids of gemma-2-9b at every layer,
# saving the full mean activation vector of each (count, width) cell.
#
# Blog figures built from the output: the hero video (make_hero_video.py), the two index
# images (make_stills.py), the width x count figure across layers
# (fig_width_count_by_layer.py) and at three layers (fig_width_count_three_layers.py).
#
# Corpus (generated here, not saved): paragraphs of the Hugging Face dataset
# agentlans/project-gutenberg-top100 (en, train) with more than 50 words, shuffled once with
# random.seed(0). For each width 20-160 the paragraphs are scanned in that one order; a
# paragraph is used if it has no word longer than the width and textwrap.wrap gives at least
# LINES_PER_DOC lines, and it is cut to its first LINES_PER_DOC lines. The first
# DOCS_PER_WIDTH such paragraphs are kept (300 documents of 25 lines per width, 42,300 in all).
#
# Grouping: each document is one forward pass with BOS first. The walk starts at the third
# newline token, so the first three lines are excluded. char_count is the number of characters
# since the last newline, the current token included. A token is accumulated into the cell
# (char_count, width) when MIN_COUNT <= char_count <= min(width, MAX_COUNT); tokens containing
# a newline are never accumulated. Cells with count > width do not exist, which leaves 11,366
# cells. Activations are the outputs of model.model.layers[i] (residual stream after block i).
#
# Inputs: none (model and dataset are downloaded from the Hugging Face hub).
# Output: data/centroids_gemma-2-9b.npz (6.8 GB, float32)
#   centroids    (n_layers, n_cells, d_model)  mean activation per (count, width) cell
#   cell_counts  (n_cells,)  character count c of each cell
#   cell_widths  (n_cells,)  document width W of each cell
#   cell_n       (n_cells,)  number of tokens averaged into each cell
#
# Usage (from the repo root): uv run joint_centroids/harvest_width_count.py [device]
# Needs a GPU. About 35 minutes: 5 minutes of wrapping and tokenizing on CPU, then 27 minutes
# of forward passes. The per-cell sums take 6.8 GB of GPU memory in addition to the model.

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
WIDTHS = list(range(20, 161))
DOCS_PER_WIDTH = 300
LINES_PER_DOC = 25
SEQ_LEN = 2048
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

# joint cell index: cells ordered by (width, count), counts MIN_COUNT..min(width, MAX_COUNT)
cell_index = {}
cell_counts, cell_widths = [], []
for w in WIDTHS:
    for c in range(MIN_COUNT, min(w, MAX_COUNT) + 1):
        cell_index[(c, w)] = len(cell_counts)
        cell_counts.append(c)
        cell_widths.append(w)
n_cells = len(cell_counts)
print(f"{n_cells} joint (count, width) cells")

# ---- pass 1 (CPU only): wrap Gutenberg paragraphs into fixed-width documents,
# tokenize each, and record its qualifying token positions plus their joint cell
# index.
print("Loading agentlans/project-gutenberg-top100 (en, train)...")
ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
random.seed(0)
random.shuffle(paragraphs)
print(f"{len(paragraphs)} paragraphs with >50 words")

decode_cache = {}
docs = []  # (token_ids np.int64, positions np.int64, cell_idx np.int64)
for width in tqdm(WIDTHS, desc="Pass 1: wrap + tokenize + walk"):
    n_docs = 0
    for para in paragraphs:
        if any(len(wd) > width for wd in para.split()):
            continue
        lines = textwrap.wrap(para, width=width)
        if len(lines) < LINES_PER_DOC:
            continue
        raw_doc = "\n".join(lines[:LINES_PER_DOC])
        n_docs += 1

        tokens = tokenizer.encode(raw_doc, add_special_tokens=False)
        if len(tokens) > 10:
            token_ids = [bos_id] + tokens[:SEQ_LEN]
            newline_positions = [i for i, tid in enumerate(token_ids) if tid in newline_token_ids]
            if len(newline_positions) >= 3:
                positions, position_cells = [], []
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
                        if MIN_COUNT <= char_count <= min(width, MAX_COUNT):
                            positions.append(idx)
                            position_cells.append(cell_index[(char_count, width)])
                if positions:
                    docs.append((np.array(token_ids, dtype=np.int64),
                                 np.array(positions, dtype=np.int64),
                                 np.array(position_cells, dtype=np.int64)))

        if n_docs >= DOCS_PER_WIDTH:
            break
    if n_docs < DOCS_PER_WIDTH:
        print(f"width {width}: only {n_docs}/{DOCS_PER_WIDTH} docs")
print(f"{len(docs)} documents")

# ---- pass 2 (GPU): forward hooks on every layer; accumulate per-cell sums on GPU
layer_acts = {}  # layer_idx -> (1, seq, d_model) GPU tensor

def make_hook(layer_idx):
    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        layer_acts[layer_idx] = hidden.detach()
    return hook_fn

hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(model.model.layers)]

cell_sums = torch.zeros((n_layers, n_cells, d_model), dtype=torch.float32, device=DEVICE)
cell_n = np.zeros(n_cells, dtype=np.int64)

for token_ids, positions, position_cells in tqdm(docs, desc="Pass 2: harvest"):
    model(torch.tensor(token_ids[None, :], device=DEVICE))
    pos_t = torch.tensor(positions, device=DEVICE)
    cell_t = torch.tensor(position_cells, device=DEVICE)
    for l in range(n_layers):
        cell_sums[l].index_add_(0, cell_t, layer_acts[l].reshape(-1, d_model)[pos_t].float())
    np.add.at(cell_n, position_cells, 1)
    layer_acts.clear()

for h in hooks:
    h.remove()

assert cell_n.min() > 0, f"{(cell_n == 0).sum()} empty cells"
centroids = (cell_sums.double() / torch.tensor(cell_n, device=DEVICE)[None, :, None]).float().cpu().numpy()

out_path = HERE / "data" / f"centroids_{stem}.npz"
np.savez(
    out_path,
    centroids=centroids,
    cell_counts=np.array(cell_counts, dtype=np.int32),
    cell_widths=np.array(cell_widths, dtype=np.int32),
    cell_n=cell_n,
    hf_name=HF_NAME,
    min_count=MIN_COUNT,
    max_count=MAX_COUNT,
)
print(f"Saved {out_path}: centroids {centroids.shape}, "
      f"tokens/cell median {int(np.median(cell_n))}, min {int(cell_n.min())}")
