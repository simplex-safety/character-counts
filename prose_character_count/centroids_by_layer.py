# Centroids of Gemma-2-9B residual-stream activations by character count, at every layer.
#
# What it does: builds a corpus of Project Gutenberg paragraphs wrapped to fixed line
# widths (widths 20-160, 20 documents per width, 10-50 lines per document), runs
# google/gemma-2-9b over each document, and averages the output of every decoder block
# over tokens grouped by the number of characters since the start of the line (counts
# 10-150; tokens on the first three lines and newline tokens are not counted). At each
# layer it fits a 6-component PCA to the per-count centroids, aligns the sign of each PC
# with the previous layer, negates PC3 for display, and writes the projections.
#
# Blog figure: the layer-slider figure of character count centroids (PCs 1-3 and 4-6),
#   figures/char-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to150-w160.html
#
# Inputs: model google/gemma-2-9b and dataset agentlans/project-gutenberg-top100 from the
#   Hugging Face hub; widgets/layer-panel.js (inlined into the HTML).
# Outputs:
#   data/gemma-2-9b-double-c10to150-w160.json   per-layer PC 1-6 projections and
#       explained-variance ratios (also read by sae_tiling and sae_clustering)
#   figures/char-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to150-w160.html
#       self-contained figure (widget and data inline)
#
# Usage (from the repo root):
#   uv run prose_character_count/centroids_by_layer.py [device]
#   uv run prose_character_count/centroids_by_layer.py [device] --extended
#   uv run prose_character_count/centroids_by_layer.py --skip-harvest
# --extended harvests counts 1-300 over widths 20-329 instead and writes only
#   data/gemma-2-9b-double-c1to300.json (no figure); sae_tiling reads that file to
#   align PC signs in its counts 1-300 run.
# --skip-harvest skips the model pass and the PCA and rebuilds the HTML from the
#   existing JSON.
#
# GPU: one GPU (default device cuda:0). The forward passes take about 2 minutes for the
# default (2,820 documents) and about 5 minutes with --extended (6,200 documents), plus
# model loading. --skip-harvest needs no GPU.

import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from nnsight import LanguageModel

SKIP_HARVEST = "--skip-harvest" in sys.argv
EXTENDED = "--extended" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DEVICE = args[0] if args else "cuda:0"
HF_NAME = "google/gemma-2-9b"
WIDTHS = list(range(20, 161))
DOCS_PER_WIDTH = 20
MIN_LINES_PER_DOC = 10
MAX_LINES_PER_DOC = 50
MIN_COUNT, MAX_COUNT = 10, 150
HIGHLIGHT_LAYER = [11, 14]      # single layer or [lo, hi] band
INITIAL_LAYER = 11              # layer shown on load
FLIP_PCS = [2]                  # display-orientation sign flips (PCA signs are
                                # arbitrary; PC3 flipped for the nicer layer-11 view)
TAG = "-c10to150-w160"
if EXTENDED:
    WIDTHS = list(range(20, 330))
    MIN_COUNT, MAX_COUNT = 1, 300
    TAG = "-c1to300"

torch.set_grad_enabled(False)
random.seed(0)

HERE = Path(__file__).resolve().parent
stem = HF_NAME.split("/")[-1]
json_path = HERE / "data" / f"{stem}-double{TAG}.json"

if SKIP_HARVEST:
    print(f"Skipping harvest; keeping the existing {json_path.name}")
    d = json.loads(json_path.read_text())
    d["highlight"] = HIGHLIGHT_LAYER
    d["initial"] = INITIAL_LAYER
    json_path.write_text(json.dumps(d, separators=(",", ":")))
else:
    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    hf_model.eval()
    model = LanguageModel(hf_model, tokenizer=tokenizer)
    n_layers = len(hf_model.model.layers)
    d_model = hf_model.config.hidden_size

    newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

    # Load Project Gutenberg paragraphs, keeping those longer than 50 words
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)

    # precompute cheap per-paragraph stats so the width loop can skip non-candidates
    # without re-splitting/wrapping: greedy wrap of C chars at width w yields fewer
    # than 2*C/w lines, so MIN_LINES_PER_DOC lines need at least that many chars
    max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]
    para_lens = [len(p) for p in paragraphs]

    # paragraphs may be reused across widths (each width wraps them differently);
    # docs must wrap to at least MIN_LINES_PER_DOC lines, truncated at MAX_LINES_PER_DOC.
    # reshuffle the scan order per width so different widths draw different paragraphs
    documents = []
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
                documents.append("\n".join(lines[:MAX_LINES_PER_DOC]) + "\n")
                n += 1
                if n >= DOCS_PER_WIDTH:
                    break
        if n < DOCS_PER_WIDTH:
            print(f"width {width}: only {n}/{DOCS_PER_WIDTH} docs")
    print(f"{len(documents)} documents")

    # Accumulate per-layer activation sums grouped by character count since line
    # start. Sums live on the GPU (one index_add_ per layer per doc) and move to
    # CPU once at the end; token decodes are memoized since tokens repeat heavily.
    sums_t = torch.zeros((n_layers, MAX_COUNT + 1, d_model), dtype=torch.float32, device=DEVICE)
    counts = np.zeros(MAX_COUNT + 1, dtype=int)
    decode_cache = {}

    for doc in tqdm(documents):
        token_ids = tokenizer.encode(doc, add_special_tokens=True)
        acts = {}
        with model.trace(torch.tensor([token_ids], device=DEVICE)):
            for l in range(n_layers):
                acts[l] = model.model.layers[l].output[0].detach().save()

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
        for l in range(n_layers):
            # saved tensor is (seq, d_model); reshape guards against a leading batch dim
            sums_t[l].index_add_(0, cnt_t, acts[l].reshape(-1, d_model)[pos_t].float())
        np.add.at(counts, position_counts, 1)

    sums = sums_t.double().cpu().numpy()

    # Per-layer mean activations and PCA. 2-decimal projections are finer than a
    # pixel at these magnitudes, and rounded JSON compresses better than binary.
    present = [c for c in range(MIN_COUNT, MAX_COUNT + 1) if counts[c] > 0]
    layers = []
    prev_proj = None
    for l in range(n_layers):
        means = sums[l, present] / counts[present, None]
        pca = PCA(n_components=6)
        proj = pca.fit_transform(means)
        # PCA signs are arbitrary, so without correction the structure can mirror
        # between adjacent layers. Flip each PC to agree (positive dot product over
        # the shared char-count groups) with the previous aligned layer.
        if prev_proj is not None:
            proj *= np.where((proj * prev_proj).sum(axis=0) < 0, -1.0, 1.0)
        prev_proj = proj
        # display orientation: flip the chosen PCs uniformly across all layers
        proj = proj * np.where(np.isin(np.arange(6), FLIP_PCS), -1.0, 1.0)
        proj = [[round(v, 2) for v in row] for row in proj.tolist()]
        evr = [round(v, 4) for v in pca.explained_variance_ratio_.tolist()]
        layers.append({"proj": proj, "evr": evr})

    data = {"model": HF_NAME, "highlight": HIGHLIGHT_LAYER, "initial": INITIAL_LAYER,
            "counts": present, "layers": layers}
    with open(json_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"Wrote {json_path}")

# Emit the self-contained figure: the widget source (widgets/layer-panel.js, a
# dependency-free module that imports Three.js from a CDN) and the data are spliced
# inline, so the HTML works where fetch() is blocked. body/figure margins are zeroed
# so an embed has no dead space below the figure. --extended has no figure.
if not EXTENDED:
    LAYER_PANEL_JS = (HERE / "widgets" / "layer-panel.js").read_text()
    figure_path = HERE / "figures" / f"char-count-centroids-by-layer-{stem}-pc1-6{TAG}.html"
    data_json = json_path.read_text()
    assert "</script" not in LAYER_PANEL_JS and "</script" not in data_json
    figure_path.write_text(f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:920px;margin:0 auto"></figure>
<script type="module">
{LAYER_PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
    print(f"Wrote {figure_path}")
