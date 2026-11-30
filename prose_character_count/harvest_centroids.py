# Full character-count centroid vectors for Gemma-2-9B at every layer, and the spectrum
# of the centroid covariance.
#
# What it does: builds the same corpus as centroids_by_layer.py (Project Gutenberg
# paragraphs wrapped to widths 20-160, 20 documents per width, same seed, same document
# construction, same token walk), runs google/gemma-2-9b over each document, and sums
# the output of every decoder block over tokens grouped by character count since the
# start of the line (counts 10-150). The sums are kept separately for even- and
# odd-indexed documents and saved in full (not projected). From the saved sums it then
# computes, at every layer, the eigenvalues of the centred centroid covariance (via the
# singular values of the centred centroid matrix), and the same for the split-half
# difference (A - B) / 2 of the two document halves, which estimates the sampling noise
# in the centroids (A + B) / 2.
#
# Blog figures: none directly. The spectrum JSON is the input of fig_variance_by_pc.py
# (appendix figure on centroid variance by principal component). The npz is read by
# scripts in sae_clustering, hex_periodic and hex_periodic_ablations.
#
# Inputs: model google/gemma-2-9b and dataset agentlans/project-gutenberg-top100 from the
#   Hugging Face hub. If data/gemma-2-9b-centroids-c10to150-w160.npz already exists it
#   is loaded and no model is run.
# Outputs:
#   data/gemma-2-9b-centroids-c10to150-w160.npz   sums (2 halves, layer, count, d_model)
#       as float32, token counts (2 halves, count), hf_name, count_range, widths
#   data/centroid-spectrum-gemma-2-9b-c10to150-w160.json   per-layer signal and noise
#       eigenvalues (140 each) and summary statistics (participation ratio, number of
#       PCs for 90 / 95 / 99% of the variance, number of PCs above the noise floor)
#
# Usage (from the repo root): uv run prose_character_count/harvest_centroids.py [device]
#
# GPU: one GPU (default device cuda:0) when the npz is absent; the forward passes over
# 2,820 documents take about 2 minutes, plus model loading. With the npz present the
# script needs no GPU (about 7 CPU-minutes; 25 seconds on a 104-core machine).

import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

args = [a for a in sys.argv[1:] if not a.startswith("--")]
DEVICE = args[0] if args else "cuda:0"
HF_NAME = "google/gemma-2-9b"
WIDTHS = list(range(20, 161))
DOCS_PER_WIDTH = 20
MIN_LINES_PER_DOC = 10
MAX_LINES_PER_DOC = 50
MIN_COUNT, MAX_COUNT = 10, 150

HERE = Path(__file__).resolve().parent
stem = HF_NAME.split("/")[-1]
npz_path = HERE / "data" / f"{stem}-centroids-c10to150-w160.npz"

if npz_path.exists():
    print(f"Loading saved centroid sums from {npz_path}")
    saved = np.load(npz_path)
    sums, counts = saved["sums"].astype(np.float64), saved["counts"]
else:
    from datasets import load_dataset
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from nnsight import LanguageModel

    torch.set_grad_enabled(False)
    random.seed(0)

    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    hf_model.eval()
    model = LanguageModel(hf_model, tokenizer=tokenizer)
    n_layers = len(hf_model.model.layers)
    d_model = hf_model.config.hidden_size

    newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

    # Corpus construction copied verbatim from centroids_by_layer.py so the centroids
    # are that script's centroids (same seed -> same paragraphs, same order).
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)
    max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]
    para_lens = [len(p) for p in paragraphs]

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

    # Per-layer activation sums by character count, kept separately for the two
    # document halves (doc index parity; documents are ordered by width, 20 per
    # width, so each width contributes 10 docs to each half).
    sums_t = torch.zeros((2, n_layers, MAX_COUNT + 1, d_model), dtype=torch.float32, device=DEVICE)
    counts = np.zeros((2, MAX_COUNT + 1), dtype=int)
    decode_cache = {}

    for doc_i, doc in enumerate(tqdm(documents)):
        half = doc_i % 2
        token_ids = tokenizer.encode(doc, add_special_tokens=True)
        acts = {}
        with model.trace(torch.tensor([token_ids], device=DEVICE)):
            for l in range(n_layers):
                acts[l] = model.model.layers[l].output[0].detach().save()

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
        pos_t = torch.tensor(positions, device=DEVICE)
        cnt_t = torch.tensor(position_counts, device=DEVICE)
        for l in range(n_layers):
            sums_t[half, l].index_add_(0, cnt_t, acts[l].reshape(-1, d_model)[pos_t].float())
        np.add.at(counts[half], position_counts, 1)

    sums = sums_t.double().cpu().numpy()
    np.savez(npz_path, sums=sums.astype(np.float32), counts=counts, hf_name=HF_NAME,
             count_range=np.array([MIN_COUNT, MAX_COUNT]), widths=np.array([WIDTHS[0], WIDTHS[-1]]))
    print(f"Saved {npz_path}")

n_layers = sums.shape[1]
present = [c for c in range(MIN_COUNT, MAX_COUNT + 1) if counts[:, c].min() > 0]
n = len(present)
print(f"{n} counts present ({present[0]}-{present[-1]}); tokens per count: "
      f"min {counts[:, present].sum(0).min()}, median {int(np.median(counts[:, present].sum(0)))}")

# Per-layer spectra. Eigenvalues of the (centered) centroid covariance come from the
# SVD of the centered centroid matrix: lambda_i = s_i^2 / (n - 1).
signal_eigs, noise_eigs = np.zeros((n_layers, n - 1)), np.zeros((n_layers, n - 1))
stats = {"layer": [], "participation_ratio": [], "n90": [], "n95": [], "n99": [], "n_above_noise": [],
         "total_variance": [], "noise_variance": []}
for l in range(n_layers):
    half_means = sums[:, l, present] / counts[:, present, None]        # (2, n, d)
    means = sums[:, l, present].sum(0) / counts[:, present].sum(0)[:, None]  # (n, d) full centroids
    diff = (half_means[0] - half_means[1]) / 2                          # noise realization of the mean
    s_sig = np.linalg.svd(means - means.mean(0), compute_uv=False)
    s_noise = np.linalg.svd(diff - diff.mean(0), compute_uv=False)
    lam, lam_noise = s_sig[: n - 1] ** 2 / (n - 1), s_noise[: n - 1] ** 2 / (n - 1)
    signal_eigs[l], noise_eigs[l] = lam, lam_noise
    cum = np.cumsum(lam) / lam.sum()
    stats["layer"].append(l)
    stats["participation_ratio"].append(float(lam.sum() ** 2 / (lam ** 2).sum()))
    stats["n90"].append(int(np.searchsorted(cum, 0.90) + 1))
    stats["n95"].append(int(np.searchsorted(cum, 0.95) + 1))
    stats["n99"].append(int(np.searchsorted(cum, 0.99) + 1))
    stats["n_above_noise"].append(int((lam > lam_noise[0]).sum()))
    stats["total_variance"].append(float(lam.sum()))
    stats["noise_variance"].append(float(lam_noise.sum()))

print(f"{'layer':>5} {'PR':>6} {'n90':>4} {'n95':>4} {'n99':>4} {'>noise':>6} {'noise/total var':>16}")
for i in range(n_layers):
    print(f"{i:>5} {stats['participation_ratio'][i]:>6.2f} {stats['n90'][i]:>4} {stats['n95'][i]:>4} "
          f"{stats['n99'][i]:>4} {stats['n_above_noise'][i]:>6} "
          f"{stats['noise_variance'][i] / stats['total_variance'][i]:>16.3f}")

spectrum_path = HERE / "data" / f"centroid-spectrum-{stem}-c10to150-w160.json"
with open(spectrum_path, "w") as f:
    json.dump({"model": HF_NAME, "counts": present, "stats": stats,
               "signal_eigenvalues": signal_eigs.tolist(), "noise_eigenvalues": noise_eigs.tolist()}, f)
print(f"Wrote {spectrum_path}")
