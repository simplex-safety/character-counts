# Character-count centroids on the synthetic hex corpus, PCA per layer, for one model.
#
# Feeds the blog's two hex centroids-by-layer figures (fig_centroids_by_layer.py), for model
# keys gemma-2-9b and qwen3-8b.
#
# Corpus: lines of random hex digits with a newline exactly every W characters, widths
# W = 20, 21, ..., 80, 20 documents per width x 30 lines each (1,220 documents), generated in
# this script with random.Random(0). Each document is all-lowercase or all-uppercase at random.
# Unlike wrapped prose (lines <= W), every line here is exactly W characters.
#
# Harvest: each document is tokenized without special tokens and cut at 2,048 tokens; BOS is
# prepended if the model uses one (models.yaml). The walk starts at the document's third
# newline token, so the tokens included are on line 4 onward. The character count of a token
# is the number of characters in its line up to and including the token; tokens containing a
# newline reset the count and are not included. Residual-stream activations (the output of
# every block, forward hooks, model in bfloat16) are summed per count at every layer, for
# counts 10-80. Per layer: PCA(6) on the 71 centroids, each PC's sign aligned to the previous
# layer, projections rounded to 2 decimals.
#
# Output: data/pca/hex_<model_key>/<hf model name>-hex.json   counts + per-layer 6-PC
#         projections and explained variance ratios
#
# Usage (from the repo root):
#   uv run hex_periodic/harvest_hex_pca.py [model_key] [device]   (defaults gemma-2-9b cuda:0)
#   e.g. uv run hex_periodic/harvest_hex_pca.py qwen3-8b cuda:0
# Needs one GPU: about 1.5 minutes for gemma-2-9b and 1 minute for qwen3-8b after model load.

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForImageTextToText

MODEL_KEY = sys.argv[1] if len(sys.argv) > 1 else "gemma-2-9b"
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
CHARSET = "hex"

HERE = Path(__file__).resolve().parent
with open(HERE.parent / "models.yaml") as f:
    config = yaml.safe_load(f)[MODEL_KEY]
HF_NAME = config["hf_name"]

WIDTHS = list(range(20, 81))   # every line is exactly W characters, W = 20..80
SEQS_PER_WIDTH = 20
LINES_PER_SEQ = 30
SEQ_LEN = 2048
MIN_COUNT, MAX_COUNT = 10, 80   # counts run to the max width; min matches the prose default
# single layer or [lo, hi] band, per model; written to the JSON as "highlight"
# (fig_centroids_by_layer.py does not use it)
HIGHLIGHT_LAYER = {"gemma-2-9b": [11, 14], "qwen3-14b": [15, 22], "gemma-4-31B": [15, 22]}.get(MODEL_KEY, [11, 14])

CHARS = ("0123456789abcdef", "0123456789ABCDEF")

torch.set_grad_enabled(False)

out_dir = HERE / "data" / "pca" / f"{CHARSET}_{MODEL_KEY}"
out_dir.mkdir(parents=True, exist_ok=True)
stem = HF_NAME.split("/")[-1]

if config.get("model_class") == "image_text_to_text":
    processor = AutoProcessor.from_pretrained(HF_NAME)
    tokenizer = processor.tokenizer
    hf_model = AutoModelForImageTextToText.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
else:
    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
hf_model.eval()
layers_module = hf_model
for attr in config["layer_path"].split("."):
    layers_module = getattr(layers_module, attr)
n_layers = len(layers_module)
d_model = getattr(hf_model.config, "hidden_size", None) or hf_model.config.text_config.hidden_size
use_bos = config["use_bos"]
print(f"{HF_NAME}: {n_layers} layers, d_model={d_model}, use_bos={use_bos}")

newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

# generate exact-width documents: every line is exactly W random charset chars
rng = random.Random(0)
documents = []
for width in WIDTHS:
    for _ in range(SEQS_PER_WIDTH):
        chars = rng.choice(CHARS)
        lines = ["".join(rng.choice(chars) for _ in range(width)) for _ in range(LINES_PER_SEQ)]
        documents.append("\n".join(lines) + "\n")
print(f"{len(documents)} documents ({CHARSET}, widths {WIDTHS[0]}-{WIDTHS[-1]})")

# accumulate per-count centroid sums across all layers; residual stream is
# captured with plain forward hooks (works for both causal-lm and
# image-text-to-text model classes)
layer_acts = {}

def make_hook(idx):
    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        layer_acts[idx] = hidden[0].detach()  # (seq, d_model) on device
    return hook

hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers_module)]

sums_t = torch.zeros((n_layers, MAX_COUNT + 1, d_model), dtype=torch.float32, device=DEVICE)
counts_arr = np.zeros(MAX_COUNT + 1, dtype=int)
decode_cache = {}

for doc in tqdm(documents, desc="Harvest"):
    token_ids = tokenizer.encode(doc, add_special_tokens=False)[:SEQ_LEN]
    if use_bos:
        token_ids = [tokenizer.bos_token_id] + token_ids
    newline_positions = [i for i, tid in enumerate(token_ids) if tid in newline_token_ids]
    if len(newline_positions) < 3:
        continue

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

    hf_model(torch.tensor([token_ids], device=DEVICE))

    pos_t = torch.tensor(positions, device=DEVICE)
    cnt_t = torch.tensor(position_counts, device=DEVICE)
    for l in range(n_layers):
        sums_t[l].index_add_(0, cnt_t, layer_acts[l][pos_t].float())
    np.add.at(counts_arr, position_counts, 1)
    layer_acts.clear()

for h in hooks:
    h.remove()

sums = sums_t.double().cpu().numpy()

# per-layer PCA on centroids, sign-aligned across layers
present = [c for c in range(MIN_COUNT, MAX_COUNT + 1) if counts_arr[c] > 0]
print(f"counts present: {present[0]}-{present[-1]} ({len(present)}), min samples {counts_arr[present].min()}")
layers_out = []
prev_proj = None
for l in range(n_layers):
    means = sums[l, present] / counts_arr[present, None]
    pca = PCA(n_components=6)
    proj = pca.fit_transform(means)
    if prev_proj is not None:
        proj *= np.where((proj * prev_proj).sum(axis=0) < 0, -1.0, 1.0)
    prev_proj = proj
    layers_out.append({
        "proj": [[round(v, 2) for v in row] for row in proj.tolist()],
        "evr": [round(v, 4) for v in pca.explained_variance_ratio_.tolist()],
    })

data = {
    "model": HF_NAME,
    "charset": CHARSET,
    "highlight": HIGHLIGHT_LAYER,
    "counts": present,
    "layers": layers_out,
}
with open(out_dir / f"{stem}-{CHARSET}.json", "w") as f:
    json.dump(data, f, separators=(",", ":"))
print(f"Wrote {stem}-{CHARSET}.json in {out_dir}")
