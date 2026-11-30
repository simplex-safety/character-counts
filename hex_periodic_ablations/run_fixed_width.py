# Ablates subspaces of Gemma-2-9B's residual stream on hex documents with a fixed line width of 48
# and records the probability of a newline by character count.
#
# Blog outputs that depend on this script: the data behind the appendix figure
# periodic-ablation-newline-gemma-2-9b-width48.html (built by fig_fixed_width.py) and the quoted
# probabilities of a newline at the end of the line: 0.99 without ablation; 0.84 with the period-8
# and period-4 planes ablated (0.12 at character count 47); 0.49 with the period-8 and period-4
# frequency bands ablated; 0.50-0.53 with three other 12d count-dependent subspaces ablated.
#
# Documents: 40 documents of 30 lines of exactly 48 random lowercase hex characters, each line
# followed by a newline, generated with the global random module after random.seed(11) (the same
# documents as run_fixed_width_unprojected.py).
#
# Subspaces, per layer, from the hex character-count centroids (counts 12-75, fixed-width hex
# documents of widths 20-99): take the discrete Fourier transform of the 64 centered centroids along
# the count axis; span(ks) = the real and imaginary parts of the coefficients at the frequencies ks,
# orthonormalized. Frequency k has period 64 / k, so k = 8 and k = 16 are periods 8 and 4.
# Protection (--protect prose, the default): the top-10 PCs of the prose character-count centroids
# (widths 20-160, counts 10-150) are projected out of every subspace, which is then
# re-orthonormalized.
#   planes4            k = 8, 16                       prose PCs removed (the period-8 and period-4 planes)
#   bands12            k = 7-9, 15-17                  prose PCs removed
#   offA12_orth        k = 10-12, 19-21                prose PCs and the prose-projected bands removed
#   offB12_orth        k = 5, 6, 10, 11, 13, 14        prose PCs and bands removed
#   offC12_orth        k = 19, 21, 22, 23, 25, 26      prose PCs and bands removed
#   k1_orth, k5_orth, k13_orth, k22_orth   single frequencies (2d), prose PCs and bands removed
#   tokpc2_{0,1,2}, tokpc12_{0,1}   random 2d / 12d subspaces inside the span of the layer's top-50
#                                   token PCs, prose PCs and bands removed
#   iso2_0             isotropic random 2d subspace, prose PCs and bands removed
# The blog figure shows clean, planes4, bands12 and the three off*12_orth sets. The other conditions
# are saved in the same file.
#
# Phase 1 (clean pass over the 40 documents): per-layer second-moment matrix of the token
# activations around the hex centroid mean (non-newline positions from line 3 on). Used to
#   - build the tokpc controls: random subspaces inside the span of each layer's top-50 token PCs
#   - measure each condition's activation share: tr(V C V^T) / tr(C), the share of the tokens'
#     (centered) activation energy that the ablation removes, averaged over layers 6-36
# Phase 2: ablations. At the output of every block 6-36 and at every token, in one forward pass,
# h <- h - ((h - mu_L) V^T) V, with mu_L the mean of the hex centroids at that layer (float32
# arithmetic, cast back to bfloat16; nnsight in-place edit).
#
# Measurement: probability that the next token contains a newline (softmax in the model's bfloat16,
# summed over every vocabulary entry whose decoding contains a newline), at every non-newline token
# from line 3 on, grouped by the character count on the line after that token. Mean and standard
# error are over tokens.
#
# --protect both also protects the span of a degree-5 polynomial fit of the hex centroids (in
# addition to the prose PCs) and writes curves_orth.json. No blog figure or quoted number uses it.
#
# Inputs:
#   hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz           (hex_periodic/harvest_fourier.py)
#   prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz   (prose_character_count/harvest_centroids.py)
# Output:
#   data/fixed_width/curves_orth_prose.json   per condition: mean, standard error and token count at
#                                             every character count 1-48; per condition and layer:
#                                             the subspace statistics printed below
#
# Usage, from the repo root. Needs a GPU; under a minute of forward passes once the model is loaded
# (covariance pass about 4 s, ablations about 45 s), plus 31 eigendecompositions of 3584 x 3584
# matrices on the CPU.
#   uv run hex_periodic_ablations/run_fixed_width.py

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
parser.add_argument("--protect", choices=["both", "prose"], default="prose")
args = parser.parse_args()
DEVICE = args.device
W = args.width
torch.set_grad_enabled(False)

HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "fixed_width"
out_dir.mkdir(parents=True, exist_ok=True)
cent = np.load(HERE.parent / "hex_periodic" / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz")
hex_centroids = cent["mean_activations"].astype(np.float64)
assert cent["counts"].tolist() == list(range(12, 76))
d_model = hex_centroids.shape[2]
pz = np.load(HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
prose_centroids = (pz["sums"].sum(0)[:, 10:151] / pz["counts"].sum(0)[None, 10:151, None]).astype(np.float64)
OUT_NAME = "curves_orth.json" if args.protect == "both" else "curves_orth_prose.json"
LAYERS = list(range(6, 37))
BANDS = [7, 8, 9, 15, 16, 17]
t = np.arange(12, 76).astype(float)
t_std = (t - t.mean()) / t.std()
A_poly = np.stack([t_std ** k for k in range(1, 6)], axis=1)

def orth(V):
    return np.linalg.qr(V.T)[0].T

def remove(V, S):  # project the span of S out of V; also return how much of V's energy survived
    R = V - (V @ S.T) @ S
    return orth(R), float((R ** 2).sum() / (V ** 2).sum())

# documents: same generator and seed as run_fixed_width_unprojected.py; built once and reused by both phases
random.seed(11)
docs = ["".join("".join(random.choice("0123456789abcdef") for _ in range(W)) + "\n" for _ in range(args.n_lines))
        for _ in range(args.n_docs)]

HF_NAME = "google/gemma-2-9b"
tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
hf_model.eval()
model = LanguageModel(hf_model, tokenizer=tokenizer)
newline_token_ids = sorted(tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid]))

def doc_tokens(doc):
    token_ids = tokenizer.encode(doc, add_special_tokens=True)
    S = len(token_ids)
    char_offset_at, off, is_newline = [], 0, []
    for tid in token_ids:
        char_offset_at.append(off)
        s = tokenizer.decode([tid])
        is_newline.append(tid in newline_token_ids)
        off = len(s.rsplit("\n", 1)[1]) if "\n" in s else off + len(s)
    cur_count = np.array(char_offset_at[1:] + [off])
    is_newline = np.array(is_newline)
    nl_pos = np.flatnonzero(is_newline)
    valid = (~is_newline) & (np.arange(S) > nl_pos[1])   # line 3 onward, as in run_fixed_width_unprojected.py
    return token_ids, cur_count, valid

hex_mean = {L: hex_centroids[L].mean(0) for L in LAYERS}
mean_t = {L: torch.tensor(hex_mean[L], dtype=torch.float32, device=DEVICE) for L in LAYERS}

# ── Phase 1: token second-moment matrices around the hex centroid mean ──
C = {L: torch.zeros((d_model, d_model), dtype=torch.float32, device=DEVICE) for L in LAYERS}
for doc in tqdm(docs, desc="token covariance"):
    token_ids, _, valid = doc_tokens(doc)
    acts = {}
    with model.trace(torch.tensor([token_ids], device=DEVICE)):
        for L in LAYERS:
            acts[L] = model.model.layers[L].output[0].detach().save()
    idx = torch.tensor(np.flatnonzero(valid), device=DEVICE)
    for L in LAYERS:
        hc = acts[L].reshape(-1, d_model)[idx].float() - mean_t[L]
        C[L] += hc.T @ hc
C = {L: C[L].double().cpu().numpy() for L in LAYERS}

# ── Bases ──
rng = np.random.default_rng(0)
SETS = {"planes4": [8, 16], "bands12": BANDS,
        "offA12_orth": [10, 11, 12, 19, 20, 21], "offB12_orth": [5, 6, 10, 11, 13, 14],
        "offC12_orth": [19, 21, 22, 23, 25, 26],
        "k1_orth": [1], "k5_orth": [5], "k13_orth": [13], "k22_orth": [22]}
RANDOM = {"tokpc2_0": 2, "tokpc2_1": 2, "tokpc2_2": 2, "tokpc12_0": 12, "tokpc12_1": 12, "iso2_0": 2}
CONDS = list(SETS) + list(RANDOM)
cond_bases = {n: {} for n in CONDS}
stats = {n: {"survived": [], "in_bands": [], "centroid_var_removed": [], "activation_share": []} for n in CONDS}
for L in LAYERS:
    Xc = hex_centroids[L] - hex_centroids[L].mean(0)
    F = np.fft.rfft(Xc, axis=0)
    Pc = prose_centroids[L] - prose_centroids[L].mean(0)
    prose_pcs = np.linalg.svd(Pc, full_matrices=False)[2][:10]
    if args.protect == "both":
        protect = orth(np.vstack([prose_pcs, orth(np.linalg.lstsq(A_poly, Xc, rcond=None)[0])]))
    else:
        protect = prose_pcs
    span = lambda ks: orth(np.concatenate([F[ks].real, F[ks].imag]))
    bands, _ = remove(span(BANDS), protect)
    protect_and_bands = orth(np.vstack([protect, bands]))
    evals, evecs = np.linalg.eigh(C[L])
    top_pcs = evecs[:, ::-1][:, :50].T                                  # (50, d) top token PCs
    for n in CONDS:
        if n in ("planes4", "bands12"):
            V, surv = remove(span(SETS[n]), protect)
        elif n in SETS:
            V, surv = remove(span(SETS[n]), protect_and_bands)
        elif n.startswith("tokpc"):
            V, surv = remove(orth(rng.standard_normal((RANDOM[n], 50)) @ top_pcs), protect_and_bands)
        else:
            V, surv = remove(orth(rng.standard_normal((RANDOM[n], d_model))), protect_and_bands)
        cond_bases[n][L] = V
        st = stats[n]
        st["survived"].append(surv)
        st["in_bands"].append(float((np.linalg.norm(V @ bands.T) ** 2) / V.shape[0]))
        st["centroid_var_removed"].append(float((np.linalg.norm(Xc @ V.T) ** 2) / (Xc ** 2).sum()))
        st["activation_share"].append(float(np.trace(V @ C[L] @ V.T) / np.trace(C[L])))

print(f"\n{'condition':>12} {'dim':>3} {'survived':>9} {'in bands':>9} {'centroid var':>13} {'activation':>11}   (means over layers 6-36)")
for n in CONDS:
    st = {k: np.mean(v) for k, v in stats[n].items()}
    print(f"{n:>12} {cond_bases[n][12].shape[0]:>3} {st['survived']:9.1%} {st['in_bands']:9.2%} "
          f"{st['centroid_var_removed']:13.2%} {st['activation_share']:11.3%}", flush=True)

# ── Phase 2: ablations ──
basis_t = {n: {L: torch.tensor(cond_bases[n][L], dtype=torch.float32, device=DEVICE) for L in LAYERS} for n in CONDS}
offsets = list(range(1, W + 1))
acc = {n: {o: [] for o in offsets} for n in ["clean"] + CONDS}
for doc in tqdm(docs, desc="ablations"):
    token_ids, cur_count, valid = doc_tokens(doc)

    def record(name, probs):
        for i in np.where(valid)[0]:
            c = int(cur_count[i])
            if c in acc[name]:
                acc[name][c].append(float(probs[i]))

    with model.trace(torch.tensor([token_ids], device=DEVICE)):
        logits = model.output.logits.save()
    record("clean", logits[0].softmax(dim=-1)[:, newline_token_ids].sum(-1).detach().cpu().float().numpy())
    for n in CONDS:
        with model.trace(torch.tensor([token_ids], device=DEVICE)):
            for L in LAYERS:
                h = model.model.layers[L].output[0]
                hf = h.float()
                Vk = basis_t[n][L]
                h_abl = hf - ((hf - mean_t[L]) @ Vk.T) @ Vk
                model.model.layers[L].output[0][:] = h_abl.to(h.dtype)
            logits = model.output.logits.save()
        record(n, logits[0].softmax(dim=-1)[:, newline_token_ids].sum(-1).detach().cpu().float().numpy())

curves = {n: {"mean": [float(np.mean(b[o])) if b[o] else None for o in offsets],
              "sem": [float(np.std(b[o]) / np.sqrt(len(b[o]))) if b[o] else None for o in offsets],
              "n": [len(b[o]) for o in offsets]} for n, b in acc.items()}
json.dump({"width": W, "n_docs": args.n_docs, "n_lines": args.n_lines, "ablation_layers": [LAYERS[0], LAYERS[-1]],
           "protect": args.protect, "sets": SETS, "random": RANDOM, "stats": stats, "counts": offsets, "curves": curves},
          open(out_dir / OUT_NAME, "w"))
print("saved", out_dir / OUT_NAME)
print(f"\n{'condition':>12} {'W-2':>7} {'W-1':>7} {'W':>7} {'activation share':>17}")
for n, cv in curves.items():
    a = f"{np.mean(stats[n]['activation_share']):17.3%}" if n in stats else ""
    print(f"{n:>12} {cv['mean'][W - 3]:7.3f} {cv['mean'][W - 2]:7.3f} {cv['mean'][W - 1]:7.3f}{a}")
