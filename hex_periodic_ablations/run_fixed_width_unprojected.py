# Ablates subspaces of Gemma-2-9B's residual stream on hex documents with a fixed line width of 48
# and records the probability of a newline by character count. This script fits the period planes
# by least squares and ablates them both with and without the prose subspace projected out, together
# with the top PCs of the hex centroids and random controls. (The blog's fixed-width figure comes
# from run_fixed_width.py, which runs on the same documents.)
#
# Quoted numbers that come from this script (probability of a newline at character count 48):
#   0.72   period-8 and period-4 planes ablated without projecting out the prose subspace (periodic4)
#   0.07   top-10 PCs of the hex centroids ablated (hex_top10)
#
# Documents: 40 documents of 30 lines of exactly 48 random lowercase hex characters, each line
# followed by a newline, generated with the global random module after random.seed(11).
#
# Measurement: mean P(next token = newline) as a function of the current character count on the
# line (the position with count == width is the one that should predict the newline). P(newline) is
# the softmax mass (in the model's bfloat16) summed over every vocabulary entry whose decoding
# contains a newline. Only non-newline positions on line 3 onward are measured (lines 1-2 are
# width-inference transients). Mean and standard error are over tokens.
#
# Ablation: at the output of every block 6-36 and at every token, in one forward pass,
# h <- h - ((h - mu_L) V^T) V, with mu_L the mean of the hex centroids at that layer (float32
# arithmetic, cast back to bfloat16; nnsight in-place edit). Every subspace is fit per layer from the
# hex character-count centroids (counts 12-75, fixed-width hex documents of widths 20-99).
#
# Conditions:
#   clean                 no intervention
#   period8 / period4     the 2d cos-sin plane of that period alone (least squares on the centroids)
#   periodic4             joint period-[8,4] planes (4d)
#   hex_top5 / hex_top10  top PCs of the hex centroid structure (smooth ramp + periodic)
#   random2 / random4     random orthonormal controls, drawn separately at each layer
#   random4_fixed         one random 4d subspace used at every layer
#   period8_perp / period4_perp / periodic4_perp / random4_perp
#                         same bases with the top-10 PCs of the prose character-count
#                         centroids (widths 20-160, counts 10-150) projected
#                         out at each layer, re-orthonormalized: cannot touch the prose code
#   period8_prot / period4_prot / periodic4_prot
#                         same planes orthogonalized against a degree-5 polynomial fit
#                         of the centroid trajectory (protects the smooth structure),
#                         re-orthonormalized
#
# Inputs:
#   hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz           (hex_periodic/harvest_fourier.py)
#   prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz   (prose_character_count/harvest_centroids.py)
# Output:
#   data/fixed_width/curves.json   per condition: mean, standard error and token count at every
#                                  character count 1-48
#
# Usage, from the repo root. Needs a GPU; about 45 s of forward passes once the model is loaded.
#   uv run hex_periodic_ablations/run_fixed_width_unprojected.py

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
parser.add_argument("--width", type=int, default=48)
parser.add_argument("--n-docs", type=int, default=40)
parser.add_argument("--n-lines", type=int, default=30)
parser.add_argument("--poly-degree", type=int, default=5)
args = parser.parse_args()
DEVICE = args.device
W = args.width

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

# ── Fit per-layer bases ──
# Single-period planes (cos/sin least squares on centered centroids),
# a degree-`poly_degree` polynomial "smooth" basis, and protected (⊥-smooth) versions.
t = char_counts
t_std = (t - t.mean()) / t.std()
A_poly = np.stack([t_std**k for k in range(1, args.poly_degree + 1)], axis=1)  # centered X -> no constant term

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
prot_retained = {}  # layer -> fraction of periodic RMS retained by the protected basis
perp_retained = {}  # same for the prose-orthogonal basis

# control matched in cross-layer correlation: ONE random 4d subspace ablated at every
# layer (union = 4d), vs random4 which is fresh per layer (union ~ 124d). The periodic
# bases sit between these extremes (union ~ 18-33 effective dims).
V_fixed = np.linalg.qr(np.random.default_rng(1).standard_normal((d_model, 4)))[0].T

for L in LAYERS:
    X = hex_centroids[layers_all.index(L)]
    Xc = X - X.mean(axis=0, keepdims=True)

    period8 = fit_period_planes(Xc, [8])
    period4 = fit_period_planes(Xc, [4])
    periodic4 = fit_period_planes(Xc, [8, 4])
    hex_pcs = np.linalg.svd(Xc, full_matrices=False)[2]  # PCA directions of the centroids
    hex_mean[L] = X.mean(axis=0)

    # smooth polynomial span of the centroid trajectory
    B_poly, *_ = np.linalg.lstsq(A_poly, Xc, rcond=None)
    Q_smooth, _ = np.linalg.qr(B_poly.T)
    Q_smooth = Q_smooth.T  # (poly_degree, d_model)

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

    # how much of the centroid periodic signal does the protected basis still capture?
    rms = lambda V: np.sqrt(((Xc @ V.T) ** 2).sum(axis=1).mean())
    prot_retained[L] = float(rms(cond_bases["periodic4_prot"][L]) / rms(periodic4))
    perp_retained[L] = float(rms(cond_bases["periodic4_perp"][L]) / rms(periodic4))

print("periodic4_prot retained RMS fraction by layer:",
      {L: round(prot_retained[L], 3) for L in LAYERS[::5]})
print("periodic4_perp retained RMS fraction by layer:",
      {L: round(perp_retained[L], 3) for L in LAYERS[::5]}, flush=True)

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
offsets = list(range(1, W + 1))
acc = {name: {o: [] for o in offsets} for name in ["clean"] + list(cond_bases)}

for d in tqdm(range(args.n_docs)):
    vocab = "0123456789abcdef"
    doc = "".join("".join(random.choice(vocab) for _ in range(W)) + "\n" for _ in range(args.n_lines))
    token_ids = tokenizer.encode(doc, add_special_tokens=True)
    S = len(token_ids)

    # current character count on the line after consuming token i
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
    # measure from line 3 onward (positions after the 2nd newline): lines 1-2 are
    # width-inference transients, not asymptotic prediction
    nl_pos = np.flatnonzero(is_newline)
    valid = (~is_newline) & (np.arange(S) > nl_pos[1])  # includes the count==W decision position

    def record(name, probs):
        for i in np.where(valid)[0]:
            c = int(cur_count[i])
            if c in acc[name]:
                acc[name][c].append(float(probs[i]))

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
for name, byc in acc.items():
    curves[name] = {
        "mean": [float(np.mean(byc[o])) if byc[o] else None for o in offsets],
        "sem": [float(np.std(byc[o]) / np.sqrt(len(byc[o]))) if byc[o] else None for o in offsets],
        "n": [len(byc[o]) for o in offsets],
    }
out = {"width": W, "n_docs": args.n_docs, "n_lines": args.n_lines,
       "ablation_layers": [layeri, layerj], "poly_degree": args.poly_degree,
       "counts": offsets, "prot_retained_rms": prot_retained, "perp_retained_rms": perp_retained, "curves": curves}
json.dump(out, open(out_dir / "curves.json", "w"))
print("saved", out_dir / "curves.json")

print(f"\n{'count':>5} " + " ".join(f"{n:>15}" for n in curves))
for j, o in enumerate(offsets):
    if o >= W - 12:
        print(f"{o:>5} " + " ".join(
            (f"{curves[n]['mean'][j]:>15.3f}" if curves[n]['mean'][j] is not None else f"{'-':>15}")
            for n in curves))
