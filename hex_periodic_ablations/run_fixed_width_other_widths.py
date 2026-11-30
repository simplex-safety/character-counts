# Multi-width companion to run_fixed_width_unprojected.py: same conditions, same ablation and same
# measurement on Gemma-2-9B, but hex documents of many line widths (each document has one fixed
# width), with P(newline) binned by characters REMAINING until the line end
# (rel = width - current count; rel = 0 is the position that should predict the
# newline). This lets curves be averaged across widths. Only positions on line 3
# onward are measured (lines 1-2 are width-inference transients).
#
# Quoted numbers that come from this script: on line widths 30-80 (in steps of 5), ablating both
# planes with the prose subspace projected out (periodic4_perp) lowers the probability of a newline
# at the end of the line (rel = 0) from 0.96 to 0.81.
#
# Documents: line widths 30, 35, ..., 80; 6 documents per width (66 documents), each of 30 lines of
# random lowercase hex characters followed by a newline. All documents come from the global random
# module after random.seed(11), generated in order of width.
#
# Inputs:
#   hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz           (hex_periodic/harvest_fourier.py)
#   prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz   (prose_character_count/harvest_centroids.py)
# Output:
#   data/fixed_width/curves_widths.json   per condition: mean, standard error and token count at
#                                         rel = 0..11, pooled over widths, and the mean per width
#
# Usage, from the repo root. Needs a GPU; about 80 s of forward passes once the model is loaded.
#   uv run hex_periodic_ablations/run_fixed_width_other_widths.py

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from nnsight import LanguageModel

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--widths", type=int, nargs="+", default=list(range(30, 81, 5)))
parser.add_argument("--n-docs", type=int, default=6, help="docs per width")
parser.add_argument("--n-lines", type=int, default=30)
parser.add_argument("--max-rel", type=int, default=11, help="record rel = 0..max_rel chars before line end")
parser.add_argument("--poly-degree", type=int, default=5)
args = parser.parse_args()
DEVICE = args.device

torch.set_grad_enabled(False)
random.seed(11)

HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "fixed_width"
out_dir.mkdir(parents=True, exist_ok=True)
# Hex character-count centroids from hex_periodic/harvest_fourier.py, i.e. the same centroids behind
# the blog's Fourier heatmaps and period-8/4 plane panels (widths 20-99, counts 12-75, all 42 layers;
# index L = output of block L, same as the hooks below). All subspaces are fit from these.
cent = np.load(HERE.parent / "hex_periodic" / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz")
hex_centroids = cent["mean_activations"].astype(np.float64)  # (42, 64, 3584)
char_counts = cent["counts"].astype(float)                    # 12..75
layers_all = list(range(hex_centroids.shape[0]))
d_model = hex_centroids.shape[2]
# Prose character-count centroids from the main prose corpus (Gutenberg, widths 20-160,
# counts 10-150; prose_character_count/harvest_centroids.py). Their top-10 PCs at each layer
# span the prose count representation, which the *_perp conditions are orthogonalized against.
pz = np.load(HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
prose_centroids = (pz["sums"].sum(0)[:, 10:151] / pz["counts"].sum(0)[None, 10:151, None]).astype(np.float64)  # (42, 141, 3584)

layeri, layerj = 6, 36
LAYERS = list(range(layeri, layerj + 1))

# ── Fit per-layer bases (identical to run_fixed_width_unprojected.py) ──
t = char_counts
t_std = (t - t.mean()) / t.std()
A_poly = np.stack([t_std**k for k in range(1, args.poly_degree + 1)], axis=1)

def fit_period_planes(Xc, periods):
    dirs = []
    for P in periods:
        A = np.stack([np.cos(2 * np.pi * t / P), np.sin(2 * np.pi * t / P)], axis=1)
        B, *_ = np.linalg.lstsq(A, Xc, rcond=None)
        dirs.append(B)
    Q, _ = np.linalg.qr(np.concatenate(dirs, axis=0).T)
    return Q.T

rng = np.random.default_rng(0)
hex_mean = {}  # layer -> centroid mean (ablation center)
cond_bases = {name: {} for name in
              ["period8", "period4", "periodic4", "hex_top5", "hex_top10", "random2", "random4",
               "random4_fixed", "period8_prot", "period4_prot", "periodic4_prot",
               "period8_perp", "period4_perp", "periodic4_perp", "random4_perp"]}

# one random 4d subspace shared by all layers (cross-layer-correlated control; see run_fixed_width_unprojected.py)
V_fixed = np.linalg.qr(np.random.default_rng(1).standard_normal((d_model, 4)))[0].T

for L in LAYERS:
    X = hex_centroids[layers_all.index(L)]
    Xc = X - X.mean(axis=0, keepdims=True)

    period8 = fit_period_planes(Xc, [8])
    period4 = fit_period_planes(Xc, [4])
    periodic4 = fit_period_planes(Xc, [8, 4])
    hex_pcs = np.linalg.svd(Xc, full_matrices=False)[2]  # PCA directions of the centroids
    hex_mean[L] = X.mean(axis=0)

    B_poly, *_ = np.linalg.lstsq(A_poly, Xc, rcond=None)
    Q_smooth, _ = np.linalg.qr(B_poly.T)
    Q_smooth = Q_smooth.T

    Pc = prose_centroids[L] - prose_centroids[L].mean(axis=0, keepdims=True)
    prose_pcs = np.linalg.svd(Pc, full_matrices=False)[2][:10]  # top-10 prose centroid PCs

    def perp_prose(V):  # project out the prose top-10 span, re-orthonormalize
        V_perp = V - (V @ prose_pcs.T) @ prose_pcs
        Q, _ = np.linalg.qr(V_perp.T)
        return Q.T

    def protect(V):
        V_perp = V - (V @ Q_smooth.T) @ Q_smooth
        Q, _ = np.linalg.qr(V_perp.T)
        return Q.T

    cond_bases["period8"][L] = period8
    cond_bases["period4"][L] = period4
    cond_bases["periodic4"][L] = periodic4
    cond_bases["hex_top5"][L] = hex_pcs[:5]
    cond_bases["hex_top10"][L] = hex_pcs[:10]
    cond_bases["random2"][L] = np.linalg.qr(rng.standard_normal((d_model, 2)))[0].T
    random4 = np.linalg.qr(rng.standard_normal((d_model, 4)))[0].T
    cond_bases["random4"][L] = random4
    cond_bases["random4_fixed"][L] = V_fixed
    cond_bases["period8_prot"][L] = protect(period8)
    cond_bases["period4_prot"][L] = protect(period4)
    cond_bases["periodic4_prot"][L] = protect(periodic4)
    cond_bases["period8_perp"][L] = perp_prose(period8)
    cond_bases["period4_perp"][L] = perp_prose(period4)
    cond_bases["periodic4_perp"][L] = perp_prose(periodic4)
    cond_bases["random4_perp"][L] = perp_prose(random4)

# ── Load model ──
HF_NAME = "google/gemma-2-9b"
tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
hf_model.eval()
model = LanguageModel(hf_model, tokenizer=tokenizer)

newline_token_ids = sorted(tid for s, tid in tokenizer.get_vocab().items()
                           if '\n' in tokenizer.decode([tid]))

mean_t = {L: torch.tensor(hex_mean[L], dtype=torch.float32, device=DEVICE) for L in LAYERS}
basis_t = {name: {L: torch.tensor(cond_bases[name][L], dtype=torch.float32, device=DEVICE) for L in LAYERS}
           for name in cond_bases}

# ── Run ──
rels = list(range(args.max_rel + 1))  # chars remaining until line end; 0 = decision position
# acc[name][rel] pooled across widths; acc_w[name][W][rel] kept per width too
acc = {name: {r: [] for r in rels} for name in ["clean"] + list(cond_bases)}
acc_w = {name: {W: {r: [] for r in rels} for W in args.widths} for name in ["clean"] + list(cond_bases)}

jobs = [(W, d) for W in args.widths for d in range(args.n_docs)]
for W, d in tqdm(jobs):
    vocab = "0123456789abcdef"
    doc = "".join("".join(random.choice(vocab) for _ in range(W)) + "\n" for _ in range(args.n_lines))
    token_ids = tokenizer.encode(doc, add_special_tokens=True)
    S = len(token_ids)

    char_offset_at, off = [], 0
    is_newline = []
    for tid in token_ids:
        char_offset_at.append(off)
        s = tokenizer.decode([tid])
        is_newline.append(tid in newline_token_ids)
        if "\n" in s:
            off = len(s.rsplit("\n", 1)[1])
        else:
            off += len(s)
    cur_count = np.array(char_offset_at[1:] + [off])
    is_newline = np.array(is_newline)
    # measure from line 3 onward (positions after the 2nd newline), as in run_fixed_width_unprojected.py
    nl_pos = np.flatnonzero(is_newline)
    valid = (~is_newline) & (np.arange(S) > nl_pos[1])

    def record(name, probs):
        for i in np.where(valid)[0]:
            r = W - int(cur_count[i])
            if 0 <= r <= args.max_rel:
                acc[name][r].append(float(probs[i]))
                acc_w[name][W][r].append(float(probs[i]))

    with model.trace(torch.tensor([token_ids], device=DEVICE)):
        logits = model.output.logits.save()
    p = logits[0].softmax(dim=-1)[:, newline_token_ids].sum(-1).detach().cpu().float().numpy()
    record("clean", p)

    for name in cond_bases:
        with model.trace(torch.tensor([token_ids], device=DEVICE)):
            for L in LAYERS:
                h = model.model.layers[L].output[0]
                hf = h.float()
                Vk = basis_t[name][L]
                h_abl = hf - ((hf - mean_t[L]) @ Vk.T) @ Vk
                model.model.layers[L].output[0][:] = h_abl.to(h.dtype)
            logits = model.output.logits.save()
        p = logits[0].softmax(dim=-1)[:, newline_token_ids].sum(-1).detach().cpu().float().numpy()
        record(name, p)

# ── Save ──
curves = {}
for name in acc:
    curves[name] = {
        "mean": [float(np.mean(acc[name][r])) if acc[name][r] else None for r in rels],
        "sem": [float(np.std(acc[name][r]) / np.sqrt(len(acc[name][r]))) if acc[name][r] else None for r in rels],
        "n": [len(acc[name][r]) for r in rels],
        "per_width_mean": {str(W): [float(np.mean(acc_w[name][W][r])) if acc_w[name][W][r] else None for r in rels]
                           for W in args.widths},
    }
out = {"widths": args.widths, "n_docs_per_width": args.n_docs, "n_lines": args.n_lines,
       "ablation_layers": [layeri, layerj], "poly_degree": args.poly_degree,
       "rels": rels, "curves": curves}
json.dump(out, open(out_dir / "curves_widths.json", "w"))
print("saved", out_dir / "curves_widths.json")

print(f"\n{'rel':>4} " + " ".join(f"{n:>15}" for n in curves))
for j, r in enumerate(rels):
    print(f"{r:>4} " + " ".join(
        (f"{curves[n]['mean'][j]:>15.3f}" if curves[n]['mean'][j] is not None else f"{'-':>15}")
        for n in curves))
