# Joint (character count x line number) centroids of gemma-2-9b at every layer: harvest and
# interactive figure in one script. The figure shows the centroids in their per-layer PCA(6)
# basis as a 2x2 grid of 3D panes (PC triples 1-3, 2-4, 3-5, 4-6) with a layer slider.
#
# Blog figure: figures/joint-line-char-gemma-2-9b-30lines-pc-triples.html
#
# Corpus (generated here, not saved): paragraphs of the Hugging Face dataset
# agentlans/project-gutenberg-top100 (en, train) with more than 50 words, shuffled once.
# random.seed(0) is called at the start of the script, before the model and the dataset are
# loaded. For each width 20-160 the paragraph order is shuffled again, and DOCS_PER_WIDTH
# documents are built by walking that order once (so no paragraph is used twice within a
# width), skipping paragraphs with a word longer than the width. A document takes
# consecutive paragraphs, joins them with single spaces and wraps them together with
# textwrap.wrap; paragraphs are added until their total length (counting one separator per
# paragraph) is at least LINES_PER_DOC x width characters and the joined text wraps to at
# least LINES_PER_DOC lines. The document is the first LINES_PER_DOC lines, each followed by
# a newline (200 documents of exactly 30 lines per width, 28,200 in all). Because every
# document has the same number of lines at every width, line number is independent of width.
# Character count is not: count c only occurs in documents of width >= c.
#
# Grouping: each document is one forward pass with BOS first. Every line is used, including
# the first three. char_count is the number of characters since the last newline, the current
# token included; line_no counts the newlines seen so far (saved and shown as 1-30). A token
# is accumulated into the cell (char_count, line_no) when MIN_COUNT <= char_count <=
# MAX_COUNT; tokens containing a newline are never accumulated. This gives 30 x 141 = 4,230
# cells. Cells with fewer than MIN_CELL_TOKENS tokens are dropped (none are). Activations are
# the outputs of model.model.layers[i] (residual stream after block i).
#
# Per layer: PCA(6) (randomized solver, random_state 0) fit on the centroids, each PC
# sign-flipped where needed to correlate positively with the same PC of the previous layer,
# quantized to uint16 per PC for the widget. Colours are computed in the widget: hue from
# character count (blue at 10, red at 150), lightness from line number (line 1 palest).
# The slider marks layers 11-14 and opens at layer 11.
#
# Inputs:
#   widgets/linechar-slider-panel.js
#   (model and dataset are downloaded from the Hugging Face hub)
# Outputs:
#   data/centroids_gemma-2-9b-30lines.npz    all-layer centroids, 2.55 GB (read by
#                                            fig_line_count_decomposition.py)
#   data/gemma-2-9b-linechar-30lines.json    PCA(6) projections, cell labels and token counts
#   figures/joint-line-char-gemma-2-9b-30lines-pc-triples.html
#                                            standalone figure, widget and data inlined
#
# Usage (from the repo root): uv run joint_centroids/line_count.py [device] [--skip-harvest]
# Needs a GPU; about 25 minutes (22 minutes of forward passes). The per-cell sums take
# 2.55 GB of GPU memory in addition to the model. With --skip-harvest the script only
# rebuilds the HTML from the existing JSON; that needs no GPU and takes a few seconds.

import base64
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
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DEVICE = args[0] if args else "cuda:0"
HF_NAME = "google/gemma-2-9b"
WIDTHS = list(range(20, 161))
DOCS_PER_WIDTH = 200
LINES_PER_DOC = 30              # line numbers 0..29 internally, shown as 1..30
MIN_COUNT, MAX_COUNT = 10, 150
MIN_CELL_TOKENS = 10            # drop (count, line) cells with fewer tokens
HIGHLIGHT_LAYER = [11, 14]      # band marked on the slider
INITIAL_LAYER = 11

torch.set_grad_enabled(False)
random.seed(0)

HERE = Path(__file__).resolve().parent
stem = HF_NAME.split("/")[-1]
json_path = HERE / "data" / f"{stem}-linechar-{LINES_PER_DOC}lines.json"

if SKIP_HARVEST:
    print(f"Skipping harvest; keeping existing {json_path.name}, rewriting the HTML file")
else:
    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    hf_model.eval()
    model = LanguageModel(hf_model, tokenizer=tokenizer)
    n_layers = len(hf_model.model.layers)
    d_model = hf_model.config.hidden_size
    bos_id = tokenizer.bos_token_id

    # Load Project Gutenberg paragraphs, keeping those longer than 50 words
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)
    max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]

    # Build documents: for each width, walk a freshly shuffled paragraph order,
    # skipping paragraphs with a word longer than the width, and join consecutive
    # paragraphs until the wrapped text reaches LINES_PER_DOC lines. Within a
    # width no paragraph is used twice; different widths draw independently.
    documents = []  # (width, text)
    order = list(range(len(paragraphs)))
    for width in tqdm(WIDTHS, desc="Building documents"):
        random.shuffle(order)
        candidates = (paragraphs[i] for i in order if max_word_lens[i] <= width)
        for _ in range(DOCS_PER_WIDTH):
            parts = []
            lines = []
            while len(lines) < LINES_PER_DOC:
                parts.append(next(candidates))
                if sum(len(p) + 1 for p in parts) >= LINES_PER_DOC * width:
                    lines = textwrap.wrap(" ".join(parts), width=width)
            documents.append((width, "\n".join(lines[:LINES_PER_DOC]) + "\n"))
    print(f"{len(documents)} documents")

    # (count, line#) group index
    cl_index = {}
    clc_all, cll_all = [], []
    for ln in range(LINES_PER_DOC):
        for c in range(MIN_COUNT, MAX_COUNT + 1):
            cl_index[(c, ln)] = len(clc_all)
            clc_all.append(c)
            cll_all.append(ln)
    n_cl = len(clc_all)
    print(f"{n_cl} (count, line#) groups")

    # ---- pass 1 (tokenizer only): walk every document from its start, tracking
    # character count since line start (the current token's characters included)
    # and line number; record qualifying positions with their group index.
    decode_cache = {}
    docs = []  # (token_ids, positions, cl_gidx)
    for width, doc in tqdm(documents, desc="Pass 1: tokenize + walk"):
        token_ids = [bos_id] + tokenizer.encode(doc, add_special_tokens=False)
        positions, position_cl = [], []
        char_count, line_no = 0, 0
        for idx in range(1, len(token_ids)):
            tid = token_ids[idx]
            if tid not in decode_cache:
                decode_cache[tid] = tokenizer.decode([tid])
            decoded = decode_cache[tid]
            if "\n" in decoded:
                char_count = len(decoded.rsplit("\n", 1)[1])
                line_no += decoded.count("\n")
            else:
                char_count += len(decoded)
                if MIN_COUNT <= char_count <= MAX_COUNT and line_no < LINES_PER_DOC:
                    positions.append(idx)
                    position_cl.append(cl_index[(char_count, line_no)])
        docs.append((np.array(token_ids, dtype=np.int64),
                     np.array(positions, dtype=np.int64),
                     np.array(position_cl, dtype=np.int64)))
    print(f"{sum(len(d[0]) for d in docs):,} tokens, {sum(len(d[1]) for d in docs):,} qualifying positions")

    # ---- pass 2 (GPU): accumulate (count, line#) sums at every layer
    cl_sums = torch.zeros((n_layers, n_cl, d_model), dtype=torch.float32, device=DEVICE)
    for token_ids, positions, position_cl in tqdm(docs, desc="Pass 2: harvest"):
        acts = {}
        with model.trace(torch.tensor(token_ids[None, :], device=DEVICE)):
            for l in range(n_layers):
                acts[l] = model.model.layers[l].output[0].detach().save()
        pos_t = torch.tensor(positions, device=DEVICE)
        cl_t = torch.tensor(position_cl, device=DEVICE)
        for l in range(n_layers):
            cl_sums[l].index_add_(0, cl_t, acts[l].reshape(-1, d_model)[pos_t].float())

    cl_n = np.zeros(n_cl, dtype=np.int64)
    for _, _, position_cl in docs:
        np.add.at(cl_n, position_cl, 1)
    cl_sums = cl_sums.cpu().numpy()

    # drop thin cells (fixed across layers, so the point set is layer-independent)
    cl_keep = cl_n >= MIN_CELL_TOKENS
    print(f"cl cells: {cl_keep.sum()}/{n_cl} kept (>= {MIN_CELL_TOKENS} tokens); "
          f"tokens per kept cell: min {cl_n[cl_keep].min()}, median {int(np.median(cl_n[cl_keep]))}")
    clc = [c for c, k in zip(clc_all, cl_keep) if k]
    cll = [ln + 1 for ln, k in zip(cll_all, cl_keep) if k]   # 1-based line numbers for display

    # save the full centroids (used by fig_line_count_decomposition.py)
    centroids = (cl_sums[:, cl_keep] / cl_n[None, cl_keep, None]).astype(np.float32)
    np.savez(HERE / "data" / f"centroids_{stem}-{LINES_PER_DOC}lines.npz", centroids=centroids,
             cell_counts=np.array(clc), cell_lines=np.array(cll), cell_n=cl_n[cl_keep], hf_name=HF_NAME)

    # ---- per-layer PCA(6) on the (count, line#) centroids, sign-aligned across layers
    layers_out = []
    prev_proj = None
    for l in tqdm(range(n_layers), desc="PCA per layer"):
        cl_means = centroids[l].astype(np.float64)
        pca = PCA(n_components=6, svd_solver="randomized", random_state=0)
        proj = pca.fit_transform(cl_means)
        if prev_proj is not None:
            proj *= np.where((proj * prev_proj).sum(axis=0) < 0, -1.0, 1.0)
        prev_proj = proj
        # uint16 quantization per PC, base64-encoded (decoded by linechar-slider-panel.js)
        lo = np.round(proj.min(axis=0), 3)
        hi = np.round(proj.max(axis=0), 3)
        q = np.clip(np.round((proj - lo) / np.maximum(hi - lo, 1e-6) * 65535), 0, 65535).astype("<u2")
        layers_out.append({
            "clo_lo": lo.tolist(), "clo_hi": hi.tolist(),
            "clo_b64": base64.b64encode(q.tobytes()).decode(),
            "clo_evr": [round(v, 4) for v in pca.explained_variance_ratio_.tolist()],
        })

    data = {
        "model": HF_NAME,
        "highlight": HIGHLIGHT_LAYER,
        "widths": [WIDTHS[0], WIDTHS[-1]],
        "docs_per_width": DOCS_PER_WIDTH,
        "lines_per_doc": LINES_PER_DOC,
        "clc": clc, "cll": cll,
        "cl_n": cl_n[cl_keep].tolist(),
        "layers": layers_out,
    }
    with open(json_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))

# ---- standalone figure (widget + data inlined)
panel_js = (HERE / "widgets" / "linechar-slider-panel.js").read_text()
full = json.loads(json_path.read_text())
full["highlight"] = HIGHLIGHT_LAYER
full["initial"] = INITIAL_LAYER
triples = {k: full[k] for k in ("model", "highlight", "initial", "clc", "cll", "layers")}
triples_json = json.dumps(triples, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in triples_json

fig_name = f"joint-line-char-{stem}-{LINES_PER_DOC}lines-pc-triples.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:900px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {triples_json} }});
</script>
""")
print(f"{fig_name}: {len(triples_json) / 1e6:.1f} MB of inlined data")
print(f"Wrote {json_path.name} in {HERE / 'data'} and {fig_name} in {HERE / 'figures'}")
