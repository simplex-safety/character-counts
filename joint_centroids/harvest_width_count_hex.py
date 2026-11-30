# Harvest joint (character count x document width) centroids of gemma-2-9b on documents of
# random hex characters, on the same grid of cells as harvest_width_count.py (which uses
# wrapped prose): widths 20-160, counts 10 to min(width, 150), all 42 layers, full mean
# activation vectors.
#
# Blog figure built from the output: the hex panel of the index image
# ls_joint_L11_hex_L14.png (make_stills.py). No other figure reads this file.
#
# Corpus (generated here, not saved): random.seed(0); for each width 20-160, DOCS_PER_WIDTH
# documents, each LINES_PER_DOC lines of exactly `width` random hex characters followed by a
# newline. Each document draws its alphabet first (lowercase or uppercase hex digits, with
# equal probability) and then its characters (100 documents of 25 lines per width, 14,100 in
# all).
#
# Grouping: as in harvest_width_count.py. Each document is one forward pass with BOS first;
# the walk starts at the third newline token, so the first three lines are excluded;
# char_count is the number of characters since the last newline, the current token included;
# a token is accumulated into the cell (char_count, width) when
# MIN_COUNT <= char_count <= min(width, MAX_COUNT). Activations are the outputs of
# model.model.layers[i] (residual stream after block i).
#
# make_stills.py derives count-only hex centroids from this file as the cell_n-weighted
# average over widths at each count.
#
# Inputs: none (the model is downloaded from the Hugging Face hub).
# Output: data/centroids_hex_gemma-2-9b.npz (6.8 GB, float32)
#   centroids    (n_layers, n_cells, d_model)  mean activation per (count, width) cell
#   cell_counts  (n_cells,)  character count c of each cell
#   cell_widths  (n_cells,)  document width W of each cell
#   cell_n       (n_cells,)  number of tokens averaged into each cell
#
# Usage (from the repo root): uv run joint_centroids/harvest_width_count_hex.py [device]
# Needs a GPU. About 25 minutes. The per-cell sums take 6.8 GB of GPU memory in addition to
# the model.

import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
HF_NAME = "google/gemma-2-9b"
WIDTHS = list(range(20, 161))
DOCS_PER_WIDTH = 100
LINES_PER_DOC = 25
MIN_COUNT = 10
MAX_COUNT = 150

torch.set_grad_enabled(False)
random.seed(0)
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

# ---- pass 1 (CPU only): generate exact-width hex documents, tokenize each, and
# record its qualifying token positions plus their joint cell index
decode_cache = {}
docs = []  # (token_ids np.int64, positions np.int64, cell_idx np.int64)
for width in tqdm(WIDTHS, desc="Pass 1: generate + tokenize + walk"):
    for _ in range(DOCS_PER_WIDTH):
        vocab = "0123456789abcdef" if random.randint(0, 1) else "0123456789ABCDEF"
        raw_doc = "".join(
            "".join(random.choice(vocab) for _ in range(width)) + "\n"
            for _ in range(LINES_PER_DOC)
        )

        tokens = tokenizer.encode(raw_doc, add_special_tokens=False)
        token_ids = [bos_id] + tokens
        newline_positions = [i for i, tid in enumerate(token_ids) if tid in newline_token_ids]
        if len(newline_positions) < 3:
            continue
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

out_path = HERE / "data" / f"centroids_hex_{stem}.npz"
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
