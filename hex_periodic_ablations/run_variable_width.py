# Ablates the periodic character-count planes of Gemma-2-9B on hex documents whose line width varies
# from line to line, and records the probability of a newline at every token.
#
# Blog outputs that depend on this script: the data behind
# periodic-ablation-variable-width-gemma-2-9b.html (factor 8) and
# periodic-ablation-variable-width-factors-gemma-2-9b.html (factors 7, 8, 9, 10), and the quoted
# log-odds rises at a line end (about 2.5 without ablation and about 0.1 with both planes ablated at
# factor 8; about 1 without ablation at factors 7, 9 and 10). fig_variable_width.py and
# fig_variable_width_factors.py compute the figures and those numbers from results*.npz.
#
# Documents: 200 documents of 30 lines of random lowercase hex characters, each line followed by a
# newline. Every line's width is drawn uniformly and independently from the multiples of --factor
# from 2x to 8x the factor (default 8: 16, 24, ..., 64). One random.Random(0) generates all documents;
# for each line it draws the width first and then the characters. Earlier lines tell the model that
# lines end at multiples of the factor, but not where the next line ends.
#
# Subspaces: fitted per layer from the hex character-count centroids (fixed-width hex documents,
# widths 20-99, counts 12-75). Period-P plane = least squares of the centered centroids on
# cos(2 pi c / P), sin(2 pi c / P), orthonormalized. Then the top-10 PCs of the prose character-count
# centroids (widths 20-160, counts 10-150) are projected out and the basis re-orthonormalized
# ("_perp"), so the ablation cannot touch the prose code.
#   periodic4_perp   period-8 and period-4 planes together (4d)
#   period8_perp     period-8 plane alone
#   period4_perp     period-4 plane alone
#   random4_perp     random 4d subspace per layer, the same draws as random4_perp in
#                    run_fixed_width_unprojected.py
# The subspaces stay the period-8/period-4 planes, whatever --factor is.
#
# Ablation: at the output of every block 6-36 and at every token, in one forward pass,
# h <- h - ((h - mu_L) V^T) V, with mu_L the mean of the hex centroids at that layer (float32
# arithmetic, cast back to bfloat16). PyTorch forward hooks.
#
# Measurement: probability that the next token contains a newline (softmax in float32, summed over
# every vocabulary entry whose decoding contains a newline), at every non-newline token, keyed by the
# character count on the line after that token. results*.npz keeps the tokens of every line; the
# summary and the figure scripts use lines 3 onward.
#
# Inputs:
#   hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz           (hex_periodic/harvest_fourier.py)
#   prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz   (prose_character_count/harvest_centroids.py)
# Outputs, in data/variable_width/:
#   results.npz, summary.json                        --factor 8 (default)
#   results_factor<k>.npz, summary_factor<k>.json    --factor k
# results*.npz holds one record per non-newline token (doc, line, count, width, newline_next) and one
# probability array per run (p_clean and p_<condition>).
#
# Usage, from the repo root. Needs a GPU; one to two minutes of forward passes per factor once the
# model is loaded.
#   uv run hex_periodic_ablations/run_variable_width.py
#   uv run hex_periodic_ablations/run_variable_width.py --factor 7      (also 9 and 10)

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--seed", type=int, default=0, help="document seed")
parser.add_argument("--n-docs", type=int, default=200)
parser.add_argument("--n-lines", type=int, default=30)
parser.add_argument("--factor", type=int, default=8, help="line widths are the multiples of this from 2x to 8x")
args = parser.parse_args()
torch.set_grad_enabled(False)

WIDTHS = [args.factor * m for m in range(2, 9)]   # factor 8: 16, 24, ..., 64
CHARACTERS = "0123456789abcdef"
LAYERS = list(range(6, 37))
HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "variable_width"
out_dir.mkdir(parents=True, exist_ok=True)
suffix = "" if args.factor == 8 else f"_factor{args.factor}"

# ── Subspaces (same fit as run_fixed_width_unprojected.py) ──
cent = np.load(HERE.parent / "hex_periodic" / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz")
hex_centroids = cent["mean_activations"].astype(np.float64)          # (42 layers, 64 counts, 3584)
t = cent["counts"].astype(float)                                      # 12..75
assert t.tolist() == list(range(12, 76))
d_model = hex_centroids.shape[2]
pz = np.load(HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
prose_centroids = (pz["sums"].sum(0)[:, 10:151] / pz["counts"].sum(0)[None, 10:151, None]).astype(np.float64)  # (42, 141, 3584)

CONDITIONS = ["periodic4_perp", "period8_perp", "period4_perp", "random4_perp"]
bases = {name: {} for name in CONDITIONS}
hex_mean = {}
perp_retained = {}
rng = np.random.default_rng(0)
for L in LAYERS:
    X = hex_centroids[L]
    Xc = X - X.mean(axis=0, keepdims=True)
    hex_mean[L] = X.mean(axis=0)

    planes = {}
    for name, periods in [("periodic4", [8, 4]), ("period8", [8]), ("period4", [4])]:
        dirs = []
        for P in periods:
            A = np.stack([np.cos(2 * np.pi * t / P), np.sin(2 * np.pi * t / P)], axis=1)
            B, *_ = np.linalg.lstsq(A, Xc, rcond=None)
            dirs.append(B)
        planes[name] = np.linalg.qr(np.concatenate(dirs, axis=0).T)[0].T
    # run_fixed_width_unprojected.py draws a random 2d and then a random 4d subspace from this
    # generator at every layer; drawing in the same order gives the same random 4d subspaces here
    rng.standard_normal((d_model, 2))
    planes["random4"] = np.linalg.qr(rng.standard_normal((d_model, 4)))[0].T

    Pc = prose_centroids[L] - prose_centroids[L].mean(axis=0, keepdims=True)
    prose_pcs = np.linalg.svd(Pc, full_matrices=False)[2][:10]
    for name in ["periodic4", "period8", "period4", "random4"]:
        V = planes[name] - (planes[name] @ prose_pcs.T) @ prose_pcs
        bases[name + "_perp"][L] = np.linalg.qr(V.T)[0].T
    rms = lambda V: np.sqrt(((Xc @ V.T) ** 2).sum(axis=1).mean())
    perp_retained[L] = float(rms(bases["periodic4_perp"][L]) / rms(planes["periodic4"]))
print("periodic4_perp keeps this fraction of the centroids' RMS in the unprojected planes:",
      {L: round(perp_retained[L], 3) for L in LAYERS[::5]}, flush=True)

# ── Documents (per document, per line: first the width, then the characters) ──
doc_rng = random.Random(args.seed)
documents = []
for _ in range(args.n_docs):
    line_widths, lines = [], []
    for _ in range(args.n_lines):
        width = doc_rng.choice(WIDTHS)
        line_widths.append(width)
        lines.append("".join(doc_rng.choice(CHARACTERS) for _ in range(width)) + "\n")
    documents.append({"text": "".join(lines), "line_widths": line_widths})

# ── Model ──
HF_NAME = "google/gemma-2-9b"
tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": args.device}, dtype=torch.bfloat16)
model.eval()
newline_token_ids = sorted(tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid]))
newline_set = set(newline_token_ids)

mean_t = {L: torch.tensor(hex_mean[L], dtype=torch.float32, device=args.device) for L in LAYERS}
basis_t = {name: {L: torch.tensor(bases[name][L], dtype=torch.float32, device=args.device) for L in LAYERS}
           for name in CONDITIONS}
active = {"name": None}            # condition being ablated in the current forward pass (None: nothing)


def make_hook(L):
    def hook(module, inputs, output):
        if active["name"] is None:
            return None
        h = output[0] if isinstance(output, tuple) else output
        hf = h.float()
        V = basis_t[active["name"]][L]
        h_abl = (hf - ((hf - mean_t[L]) @ V.T) @ V).to(h.dtype)
        return (h_abl,) + tuple(output[1:]) if isinstance(output, tuple) else h_abl
    return hook


for L in LAYERS:                   # output of block L, the same point as the centroids' layer L
    model.model.layers[L].register_forward_hook(make_hook(L))

# ── Run ──
RUNS = ["clean"] + CONDITIONS
rec = {"doc": [], "line": [], "count": [], "width": [], "newline_next": []}
p_runs = {name: [] for name in RUNS}
for d, document in enumerate(tqdm(documents)):
    token_ids = tokenizer.encode(document["text"], add_special_tokens=True)
    assert token_ids[0] == tokenizer.bos_token_id
    texts = [tokenizer.decode([tid]) for tid in token_ids[1:]]
    assert "".join(texts) == document["text"], f"document {d}: tokens do not spell out the document"

    # character count on the line after each token; a newline must be its own token and must come
    # exactly at the line's recorded width
    positions, line, count = [], 1, 0
    for i, s in enumerate(texts, start=1):
        if "\n" in s:
            assert s == "\n" and count == document["line_widths"][line - 1]
            line, count = line + 1, 0
        else:
            count += len(s)
            positions.append(i)
            rec["doc"].append(d)
            rec["line"].append(line)
            rec["count"].append(count)
            rec["width"].append(document["line_widths"][line - 1])
            rec["newline_next"].append(token_ids[i + 1] in newline_set)

    ids = torch.tensor([token_ids], device=args.device)
    pos = torch.tensor(positions, device=args.device)
    for name in RUNS:
        active["name"] = None if name == "clean" else name
        logits = model(ids).logits[0, pos]
        p_runs[name].append(logits.float().softmax(dim=-1)[:, newline_token_ids].sum(-1).cpu().numpy())
    active["name"] = None

rec = {k: np.array(v) for k, v in rec.items()}
P = {name: np.concatenate(p_runs[name]) for name in RUNS}
np.savez(out_dir / f"results{suffix}.npz", **rec, **{f"p_{name}": P[name] for name in RUNS},
         runs=np.array(RUNS), widths=np.array(WIDTHS), layers=np.array(LAYERS))

# ── Summary (lines 3 onward) ──
use = rec["line"] >= 3
counts = list(range(1, max(WIDTHS) + 1))
mean_by_count = {name: [float(P[name][use & (rec["count"] == c)].mean()) for c in counts] for name in RUNS}
other = use & ~np.isin(rec["count"], WIDTHS)
other_mean = {name: float(P[name][other].mean()) for name in RUNS}
logit = lambda p: np.log(p / (1 - p))
jump = {name: [float(logit(mean_by_count[name][w - 1]) - logit(mean_by_count[name][w - 2])) for w in WIDTHS]
        for name in RUNS}
newline_came = [float(rec["newline_next"][use & (rec["count"] == w)].mean()) for w in WIDTHS]
json.dump({"seed": args.seed, "n_docs": args.n_docs, "n_lines": args.n_lines, "factor": args.factor, "widths": WIDTHS,
           "ablation_layers": [LAYERS[0], LAYERS[-1]], "counts": counts, "mean_by_count": mean_by_count,
           "other_counts_mean": other_mean, "logodds_jump": jump, "newline_came": newline_came,
           "perp_retained_rms": perp_retained}, open(out_dir / f"summary{suffix}.json", "w"), indent=1)

print(f"\nP(newline next) at the counts where a line can end, lines 3+, ablated at layers {LAYERS[0]}-{LAYERS[-1]}")
print(f"{'':>16}" + "".join(f"{w:>8}" for w in WIDTHS) + f"{'other':>8}")
print(f"{'newline came':>16}" + "".join(f"{v:>8.3f}" for v in newline_came))
for name in RUNS:
    print(f"{name:>16}" + "".join(f"{mean_by_count[name][w - 1]:>8.3f}" for w in WIDTHS) + f"{other_mean[name]:>8.4f}")
print("\nlog-odds jump from the count before each line end to the line end")
for name in RUNS:
    print(f"{name:>16}" + "".join(f"{v:>8.2f}" for v in jump[name]))
