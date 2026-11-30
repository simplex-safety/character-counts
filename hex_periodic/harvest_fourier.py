# Character-count centroids at every layer and their Fourier power across counts, for one
# (model, corpus) pair. Corpora are generated in this script.
#
# Feeds every Fourier and periodic-plane figure of the blog (fig_fourier_spectrum.py,
# fig_periodic_planes.py, fig_heatmap_and_plane.py, fig_prose_overlap.py,
# fig_heatmaps_hex_vs_prose.py, fig_heatmaps_all_models.py, fig_heatmaps_digits_hex_letters.py)
# and the plane ablations in hex_periodic_ablations/.
#
# Corpora (all widths 20-99 step 1, 20 sequences per width, 1,600 documents; 80 widths is a
# multiple of 8 and 16, so width residues mod 8/16 are covered evenly):
#   hex        random hex digits, newline exactly every W chars, 30 lines per sequence; each
#              sequence all-lowercase or all-uppercase at random
#   digits     random base-10 digits, newline exactly every W chars, 30 lines per sequence
#              (one token per digit on gemma/qwen; llama/gpt2/pythia/olmo chunk digits in 3s,
#              leaving character counts non-contiguous, so the assert below fails)
#   letters1t  random English letters (one case per sequence), newline exactly every W chars,
#              30 lines per sequence, tokenized one character per token (a non-canonical
#              tokenization, forced by mapping each character to its single-token id); runs on
#              any model whose vocabulary has all single letters
#   prose      Project Gutenberg paragraphs (agentlans/project-gutenberg-top100, en, train;
#              paragraphs with more than 50 words) greedily wrapped to width W (lines <= W),
#              10-50 lines per sequence (same construction as
#              prose_character_count/harvest_centroids.py, with widths 20-99 here)
# hex, digits and letters1t use random.Random(0); prose uses random.seed(0).
#
# Method: each document is tokenized without special tokens and cut at --seq-len (2,048)
# tokens, or the model's max_position_embeddings if smaller (GPT-2: 1,024); BOS is prepended if
# the model uses one (models.yaml). The walk starts at the document's third newline token
# (tokens on line 4 onward) and tracks the character count since line start, counting a
# token's own characters; tokens containing a newline are not included. Residual-stream
# activations (the output of every block, via nnsight, model in bfloat16) are averaged per
# count over the contiguous range [min_count, max_count] (default 12-75, N = 64 counts, so FFT
# bins sit exactly on periods 2, 4, 8, 16, 32, 64, the same bins for every corpus).
# Per layer: centre the centroids across counts, divide by the Frobenius norm of the centred
# matrix, FFT along counts (numpy rfft, no 1/N factor), sum |F|^2 across d_model.
#
# Output: data/fourier/<corpus>/<org--model>/
#   data.npz        mean_activations float32 (layers, 64, d_model), counts, samples_per_count,
#                   freqs, power_raw, power_norm, frobenius
#   metadata.json   run configuration
#
# Usage (from the repo root):
#   uv run hex_periodic/harvest_fourier.py --model gemma-2-9b --corpus hex --device cuda:0
# Needs one GPU: 1-2.5 minutes for 8-9B models, about 7 minutes for gemma-2-27b and 9 minutes
# for gemma-4-31B on hex, after model load. prose needs the Hugging Face dataset.

import argparse
import gc
import json
import random
import string
import textwrap
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForImageTextToText
from nnsight import LanguageModel

HERE = Path(__file__).resolve().parent
with open(HERE.parent / "models.yaml") as f:
    MODEL_CONFIGS = yaml.safe_load(f)

WIDTHS = list(range(20, 100))   # 80 widths: multiple of 8/16 for even phase coverage
SEQS_PER_WIDTH = 20
LINES_PER_SEQ = 30          # hex/digits/letters1t
MIN_LINES_PER_DOC = 10      # prose
MAX_LINES_PER_DOC = 50

parser = argparse.ArgumentParser(description="Fourier heatmap harvest for one (model, corpus)")
parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
parser.add_argument("--corpus", required=True, choices=["hex", "digits", "letters1t", "prose"])
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--seq-len", type=int, default=2048)
parser.add_argument("--min-count", type=int, default=12,
                    help="Min char count. Default 12 with max 75 gives N=64 contiguous counts.")
parser.add_argument("--max-count", type=int, default=75)
parser.add_argument("--multi-gpu", action="store_true")
args = parser.parse_args()

config = MODEL_CONFIGS[args.model]
hf_name = config["hf_name"]
use_bos = config["use_bos"]

model_dir = HERE / "data" / "fourier" / args.corpus / hf_name.replace("/", "--")
model_dir.mkdir(parents=True, exist_ok=True)

torch.set_grad_enabled(False)

# -- Generate the corpus (seeded, so identical across models) --
if args.corpus in ("hex", "digits", "letters1t"):
    charsets = {"hex": ("0123456789abcdef", "0123456789ABCDEF"),
                "digits": ("0123456789", "0123456789"),
                "letters1t": (string.ascii_lowercase, string.ascii_uppercase)}[args.corpus]
    rng = random.Random(0)
    documents_text = []
    for width in WIDTHS:
        for _ in range(SEQS_PER_WIDTH):
            chars = rng.choice(charsets)
            lines = ["".join(rng.choice(chars) for _ in range(width)) for _ in range(LINES_PER_SEQ)]
            documents_text.append("\n".join(lines) + "\n")
else:
    from datasets import load_dataset
    random.seed(0)
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)
    max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]
    para_lens = [len(p) for p in paragraphs]
    documents_text = []
    order = list(range(len(paragraphs)))
    for width in tqdm(WIDTHS, desc="Wrapping paragraphs"):
        random.shuffle(order)
        n = 0
        for i in order:
            para = paragraphs[i]
            if max_word_lens[i] > width or para_lens[i] < MIN_LINES_PER_DOC * width // 2:
                continue
            lines = textwrap.wrap(para, width=width)
            if len(lines) >= MIN_LINES_PER_DOC:
                documents_text.append("\n".join(lines[:MAX_LINES_PER_DOC]) + "\n")
                n += 1
                if n >= SEQS_PER_WIDTH:
                    break
        if n < SEQS_PER_WIDTH:
            print(f"width {width}: only {n}/{SEQS_PER_WIDTH} docs")
print(f"{len(documents_text)} documents ({args.corpus})")

# -- Load model and tokenizer --
print(f"Loading model: {hf_name}...")
device_map = "auto" if args.multi_gpu else {"": args.device}
if config.get("model_class") == "image_text_to_text":
    hf_model = AutoModelForImageTextToText.from_pretrained(hf_name, device_map=device_map, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(hf_name)
    tokenizer = processor.tokenizer
else:
    hf_model = AutoModelForCausalLM.from_pretrained(hf_name, device_map=device_map, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
hf_model.eval()
model = LanguageModel(hf_model, tokenizer=tokenizer)

max_pos = getattr(hf_model.config, "max_position_embeddings", None)
if max_pos is None and hasattr(hf_model.config, "text_config"):
    max_pos = getattr(hf_model.config.text_config, "max_position_embeddings", None)
if max_pos is not None and args.seq_len > max_pos:
    print(f"  Capping seq_len from {args.seq_len} to {max_pos}")
    args.seq_len = max_pos

layers_module, layers_envoy = hf_model, model
for attr in config["layer_path"].split("."):
    layers_module = getattr(layers_module, attr)
    layers_envoy = getattr(layers_envoy, attr)
n_layers = len(layers_module)
d_model = getattr(hf_model.config, "hidden_size", None) or hf_model.config.text_config.hidden_size
print(f"  {n_layers} layers, d_model={d_model}, use_bos={use_bos}")

newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}
harvest_device = args.device if not args.multi_gpu else "cuda:0"

# letters1t: forced one-token-per-character map (non-canonical tokenization)
if args.corpus == "letters1t":
    char_to_id = {}
    for c in string.ascii_letters + "\n":
        ids = tokenizer.encode(c, add_special_tokens=False)
        assert len(ids) == 1 and tokenizer.decode(ids) == c, f"no single-token encoding for {c!r}: {ids}"
        char_to_id[c] = ids[0]

# -- Accumulate per-count sums at every layer --
sums_t = torch.zeros((n_layers, args.max_count + 1, d_model), dtype=torch.float32, device=harvest_device)
counts_arr = np.zeros(args.max_count + 1, dtype=int)
decode_cache = {}

for doc in tqdm(documents_text, desc=f"{args.model}/{args.corpus}"):
    if args.corpus == "letters1t":
        token_ids = [char_to_id[c] for c in doc][:args.seq_len]
    else:
        token_ids = tokenizer.encode(doc, add_special_tokens=False)[:args.seq_len]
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
            if args.min_count <= char_count <= args.max_count:
                positions.append(idx)
                position_counts.append(char_count)
    if not positions:
        continue

    acts = {}
    with model.trace(torch.tensor([token_ids], device=harvest_device)):
        for l in range(n_layers):
            acts[l] = layers_envoy[l].output[0].detach().save()

    cnt_t = torch.tensor(position_counts, device=harvest_device)
    for l in range(n_layers):
        flat = acts[l].reshape(-1, d_model)
        # with --multi-gpu, layer outputs live on different devices than the accumulator
        sel = flat[torch.tensor(positions, device=flat.device)].float()
        sums_t[l].index_add_(0, cnt_t, sel.to(harvest_device))
    np.add.at(counts_arr, position_counts, 1)

# -- Contiguous mean activations over [min_count, max_count] --
counts = list(range(args.min_count, args.max_count + 1))
missing = [c for c in counts if counts_arr[c] == 0]
assert not missing, f"missing counts: {missing}"
n_counts = len(counts)
sums = sums_t.double().cpu().numpy()
mean_activations = (sums[:, args.min_count:args.max_count + 1] /
                    counts_arr[args.min_count:args.max_count + 1, None]).astype(np.float32)

# -- Fourier analysis per layer (centre across counts, divide by the Frobenius norm, FFT) --
X_centered = mean_activations.astype(np.float64) - mean_activations.astype(np.float64).mean(axis=1, keepdims=True)
F_raw = np.fft.rfft(X_centered, axis=1)
power_raw = (np.abs(F_raw) ** 2).sum(axis=2)
frobenius = np.sqrt((X_centered ** 2).sum(axis=(1, 2)))
X_normalized = X_centered / np.where(frobenius > 0, frobenius, 1.0)[:, None, None]
power_norm = (np.abs(np.fft.rfft(X_normalized, axis=1)) ** 2).sum(axis=2)
freqs = np.fft.rfftfreq(n_counts, d=1.0)

np.savez(
    model_dir / "data.npz",
    mean_activations=mean_activations,
    counts=np.array(counts, dtype=np.int32),
    samples_per_count=counts_arr[args.min_count:args.max_count + 1],
    freqs=freqs.astype(np.float64),
    power_raw=power_raw.astype(np.float64),
    power_norm=power_norm.astype(np.float64),
    frobenius=frobenius.astype(np.float64),
)
metadata = {
    "model_key": args.model,
    "hf_name": hf_name,
    "family": config["family"],
    "n_layers": n_layers,
    "d_model": d_model,
    "corpus": args.corpus,
    "n_documents": len(documents_text),
    "seq_len": args.seq_len,
    "min_count": args.min_count,
    "max_count": args.max_count,
    "n_counts": n_counts,
    "widths": [WIDTHS[0], WIDTHS[-1]],
    "seqs_per_width": SEQS_PER_WIDTH,
}
with open(model_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Done! Results saved to {model_dir}")
del model, hf_model
gc.collect()
torch.cuda.empty_cache()
